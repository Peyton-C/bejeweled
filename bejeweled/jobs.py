"""Whole jobs, from a source to a written file.

The command line and the MCP server both run these, so a setting resolves the same way
whichever asked: what was passed, then the config, then the default.
"""
from __future__ import annotations

import os
import re
import struct
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field

from pcmusic.markers import mark_title
from pcmusic.stems import Stem, StemSet

from . import __version__, config, fission
from .writers import engine_stem, ni_stem

BEAT_MODELS = ("beat-this", "phaseit")
DECODERS = ("auto", "constant")
FORMATS = ("ni-stem", "engine", "files")
PROVENANCE_MODES = ("excerpt", "full", "none")
FESTIVAL_PROVENANCE_START = 20.0
FESTIVAL_PROVENANCE_DURATION = 80.0


@dataclass
class Written:
    """What a job left behind: the stem file, or the folder of stems for `files`.

    `engine_stems` is the sidecar written into an Engine DJ library, for `engine`.
    """

    path: str
    stem_set: StemSet
    engine_stems: str | None = None


def safe(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "", name).strip()


def colors(spec: str | None, cfg: dict):
    """A palette asked for by name or as hex colours wins over the configured one."""
    if spec:
        return [c.strip() for c in spec.split(",")] if "," in spec else spec
    return config.palette_spec(cfg)


def _write_ni(stem_set: StemSet, out_dir: str, cfg: dict, merge, codec, palette,
              analyze: bool | None = None, *, parallel: bool = True) -> str:
    out_path = os.path.join(out_dir, f"{safe(stem_set.title)}.stem.mp4")
    write_ni(stem_set, out_path, cfg, merge=merge, codec=codec, palette=palette,
             parallel=parallel)
    after_write(stem_set, out_path, cfg, analyze)
    return out_path


def write_ni(stem_set: StemSet, out_path: str, cfg: dict, *, merge=None, codec=None,
             palette=None, names=None, find_cover: bool = True,
             parallel: bool = True) -> str:
    """Write the stem file, looking up cover art first when the set has none."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="bejeweled-cover-") as work:
        found = None
        if (find_cover and not stem_set.cover
                and cfg.get("metadata", {}).get("find_cover", True)):
            from . import artwork
            found = artwork.find(stem_set.artist, stem_set.title, work)
        stem_set.cover = found or stem_set.cover
        try:
            ni_stem.write(
                stem_set, out_path,
                codec=codec or cfg.get("output", {}).get("codec", "aac"),
                sample_rate=cfg.get("output", {}).get("sample_rate", 44100),
                merge=merge,
                colors=colors(palette, cfg),
                names=names,
                parallel=parallel,
            )
        finally:
            if found:
                stem_set.cover = None
    return out_path


# --------------------------------------------------------------------------- analyze

# Where bejeweled keeps the grids, sections, lyrics and provenance it writes to a file
BEJEWELED_MEAN = "bejeweled"
GRIDS_TAG = "grids"
GRIDS_KEPT = 8
SECTIONS_TAG = "sections"
LYRICS_TAG = "lyrics"
PROVENANCE_TAG = "provenance"
PROVENANCE_TAG_VERSION = 1


@dataclass
class Analyzed:
    """What `analyze_file` found and wrote."""

    path: str
    grid: object = None
    downbeat_found: bool = False
    off_grid: list = field(default_factory=list)
    drift: list = field(default_factory=list)
    grid_error: str | None = None
    grid_source: str = "mix"
    lyrics: str | None = None
    lyrics_error: str | None = None
    sections_source: str | None = None
    sections_error: str | None = None
    cues: list = field(default_factory=list)
    left_out: list = field(default_factory=list)
    mixxx: dict | None = None


def beat_options(cfg: dict, beat_model: str | None = None, decoder: str | None = None,
                 repair_gaps: bool | None = None) -> dict:
    """An explicit tracker or decoder can supersede incompatible saved defaults."""
    saved = cfg.get("analyze", {})
    model = saved.get("beat_model", "beat-this") if beat_model is None else beat_model
    if model not in BEAT_MODELS:
        raise ValueError("beat_model must be beat-this or phaseit")
    if repair_gaps is None and (beat_model == "beat-this" or decoder == "constant"):
        repair_gaps = False
    if decoder is None:
        decoder = "auto" if beat_model == "beat-this" else saved.get("decoder", "auto")
    if decoder not in DECODERS:
        raise ValueError("decoder must be auto or constant")
    if repair_gaps is None:
        repair_gaps = saved.get("repair_gaps", False)
    if not isinstance(repair_gaps, bool):
        raise ValueError("repair_gaps must be a boolean")
    if model != "phaseit" and (decoder != "auto" or repair_gaps):
        raise ValueError("constant decoding and gap repair require PhaseIt")
    if decoder != "auto" and repair_gaps:
        raise ValueError("gap repair requires PhaseIt with the auto decoder")
    return dict(beat_model=model, decoder=decoder, repair_gaps=repair_gaps)


def analysis_config(cfg: dict, args: dict) -> dict:
    """Share per-call analysis overrides across all writers without changing the config."""
    enabled = args.get("analyze")
    if enabled is None:
        enabled = cfg.get("analyze", {}).get("on_write", False)
    if not isinstance(enabled, bool):
        raise ValueError("analyze must be a boolean")
    options = {key: args.get(key) for key in ("beat_model", "decoder", "repair_gaps")}
    if not enabled:
        if any(value is not None for value in options.values()):
            raise ValueError("beat options require analysis on write, pass --analyze")
        return cfg
    settings = {**cfg.get("analyze", {}), **beat_options(cfg, **options)}
    return {**cfg, "analyze": settings}


# Writers encode in parallel. The first analysis can download weights, and
# pcmusic redirects process-wide stdout while the tracker runs.
_analysis_lock = threading.Lock()


def after_write(stem_set: StemSet, out_path: str, cfg: dict, analyze: bool | None) -> None:
    """Analyse a stem file just written, when asked to or the config says to.

    A new file is not in Mixxx's library yet, so only its tags are written, and Mixxx
    reads them when it imports the file.
    """
    if analyze is None:
        analyze = cfg.get("analyze", {}).get("on_write", False)
    if analyze:
        with _analysis_lock:
            stem_set.extra["analysis"] = analyze_file(out_path, cfg, mixxx=False)


def import_file(path: str, cfg: dict, *, grid: bool = True, sections: bool = True,
                mixxx_library: str | None = None, replace_grid: bool = False,
                replace_cues: bool = False) -> Analyzed:
    """Restore existing tags to Mixxx. Never run a tracker or write to the MP4."""
    from pcmusic import mp4tags, serato
    from pcmusic import sections as sec
    from . import ffmpeg as ff, mixxx as mx

    if not grid and not sections:
        raise ValueError("--no-grid and --no-sections leave nothing to import")
    if (replace_grid and not grid) or (replace_cues and not sections):
        raise ValueError("only replace the grid or cues you are importing")
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    if not path.lower().endswith((".mp4", ".m4a")):
        raise ValueError(f"expected an MP4 or M4A file: {path}")

    library = mx.open_library(mixxx_library, cfg)
    library.check_closed()
    info = ff.probe(ff.find_ffmpeg(), path)
    duration = float(info.get("format", {}).get("duration") or 0)
    if not 0 < duration < float("inf"):
        raise ValueError("missing track duration")
    tags = mp4tags.read_freeform(path, BEJEWELED_MEAN)
    result = Analyzed(path)
    if grid:
        history = tags.get(GRIDS_TAG, "").split()
        # Mixxx can remove the Serato tag when exporting metadata. The history
        # survives, with the most recent analysis on its last line.
        text = history[-1] if history else mp4tags.read_freeform(path, serato.MEAN).get(serato.BEATGRID)
        if text:
            try:
                found = serato.read_grid("".join(text.split()))
                # Mixxx's encoder takes unsigned frame numbers. Reject invalid
                # positions and unbounded beat maps before asking it to encode.
                if (not 0 <= found.beat_zero <= duration or min(found.tempos) <= 0
                        or found.beat_at(duration) - found.beat_at(0) > 1_000_000):
                    raise ValueError("invalid beat range")
            except (ValueError, ArithmeticError, IndexError, struct.error) as exc:
                raise ValueError(f"invalid embedded grid: {exc}") from exc
            result.grid = found
    if sections and tags.get(SECTIONS_TAG):
        try:
            result.cues = sec.from_sections_tag(tags[SECTIONS_TAG])
            for cue in result.cues:
                if (not isinstance(cue.label, str) or not cue.label or not 0 <= cue.start <= duration
                        or not re.fullmatch(r"#[0-9a-fA-F]{6}", cue.color)):
                    raise ValueError("invalid section cue")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"invalid embedded sections: {exc}") from exc
    if result.grid is None and not result.cues:
        raise ValueError(f"no requested grid or section tags in {path}")
    kept, result.left_out = sec.fit_cues(result.cues, mx.SECTION_CUES)
    mx.check_import(library, path, len(kept))
    result.mixxx = library.write(path, result.grid, duration, kept,
                                 replace_grid=replace_grid, replace_cues=replace_cues)
    if not result.mixxx["in_library"]:
        raise ValueError(f"add {path} to Mixxx first")
    return result


def analyze_file(path: str, cfg: dict, *, grid: bool = True, lyrics: str | None = None,
                 sections: bool = True, audio_sections: bool | None = None,
                 beat_model: str | None = None, decoder: str | None = None,
                 repair_gaps: bool | None = None, structure_model: str | None = None,
                 mixxx: bool | None = None, mixxx_library: str | None = None, replace_grid: bool = False,
                 replace_cues: bool = False, tempo: float | None = None,
                 phrases: bool = False, device: str | None = None) -> Analyzed:
    """Give an MP4 a beat grid as Serato tags, and with `mixxx` write it and the song's
    section cues into Mixxx's library.

    The grid follows tempo changes and drift unless decoding at a constant
    tempo. Pass `tempo` to double or halve the count. Sections come from Apple Music's
    lyrics (`lyrics` or the match in the configured folder), falling back to audio
    structure analysis on a stem file when no matching lyrics exist unless
    `audio_sections` is False, or using audio directly when `audio_sections` is True.
    Only tags are rewritten, the audio is never touched.
    """
    from pcmusic import gridfit, mp4tags, serato, tracking
    from pcmusic import lyrics as lyr
    from pcmusic import sections as sec

    from . import ffmpeg as ff
    from .sources.separate import read_tags

    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    if not path.lower().endswith((".mp4", ".m4a")):
        raise ValueError(f"{os.path.basename(path)} is not an MP4, and only MP4s carry these tags")
    if tempo not in (None, 1, 2, 0.5):
        raise ValueError("the grid is doubled or halved")
    if lyrics and audio_sections is True:
        raise ValueError("pass either lyrics or audio_sections, not both")

    if grid:
        options = beat_options(cfg, beat_model, decoder, repair_gaps)

    mixxx_cfg = cfg.get("mixxx", {})
    if mixxx is None:
        mixxx = mixxx_cfg.get("write", False)
    library = None
    if mixxx:
        from . import mixxx as mx
        library = mx.open_library(mixxx_library, cfg)
        # Before the work, so an open Mixxx costs nothing
        library.check_closed()

    ffmpeg = ff.find_ffmpeg()
    info = ff.probe(ffmpeg, path)
    duration = float(info.get("format", {}).get("duration") or 0)
    analyze_device = device or cfg.get("analyze", {}).get("device", "cpu")
    result = Analyzed(path)

    if grid:
        try:
            found = tracking.analyze(path, device=analyze_device, ffmpeg=ffmpeg,
                                     model=options["beat_model"], decoder=options["decoder"],
                                     repair_gaps=options["repair_gaps"])
            result.grid, result.downbeat_found = found.grid, found.downbeat_found
            result.off_grid = found.off_grid
            result.drift = found.drift
            result.grid_source = found.source
            if tempo in (2, 0.5):
                result.grid = gridfit.rescale(found.grid, tempo, duration)
                result.off_grid = gridfit.off_grid(found.beats, result.grid)
                result.drift = [{**s, "bpm": [round(b * tempo, 2) for b in s["bpm"]]}
                                for s in found.drift]
        except ValueError as e:
            result.grid_error = str(e)
        except RuntimeError as e:
            if "PhaseIt needs" in str(e):
                raise RuntimeError("PhaseIt needs Python 3.12, run uv sync --python 3.12 "
                                   "--extra phaseit") from e
            if "Beat This" in str(e) or "PhaseIt" in str(e):
                raise
            result.grid_error = str(e)

    if sections:
        if audio_sections is not True:
            tags = read_tags(info)
            result.lyrics = lyrics or lyr.find_saved(
                os.path.expanduser(cfg.get("lyrics", {}).get("folder", "")), tags["artist"], tags["title"])
            if result.lyrics:
                try:
                    found_lyrics = lyr.read_saved(result.lyrics, duration)
                    result.cues = sec.to_cues(sec.sections_of(found_lyrics), result.grid,
                                              duration, phrases=phrases)
                    result.sections_source = "lyrics"
                    # A song with no lyrics, or lyrics for another edit, keeps the ones it had
                    mp4tags.write_tags(path, mean=BEJEWELED_MEAN, freeform={
                        LYRICS_TAG: lyr.bejeweled_tag(found_lyrics),
                        SECTIONS_TAG: result.cues and sec.sections_tag(
                            result.cues, duration, on_grid=result.grid is not None)})
                except lyr.LyricsError as e:
                    result.lyrics_error = str(e)

        # Fall back to audio structure detection when no matching lyrics exist, unless
        # the caller explicitly passed --lyrics (so a bad lyrics file stays an error).
        use_audio = (audio_sections is True
                     or (audio_sections is None and result.sections_source is None
                         and not (lyrics and result.lyrics_error)))
        if use_audio:
            from pcmusic import structure

            model_name = structure_model or cfg.get("analyze", {}).get(
                "structure_model", structure.DEFAULT_MODEL)
            try:
                predicted = structure.analyze(path, model=model_name, device=analyze_device,
                                              ffmpeg=ffmpeg)
                result.cues = sec.to_cues(predicted, result.grid, duration, phrases=phrases)
                result.sections_source = "audio"
                if result.cues:
                    mp4tags.write_tags(path, mean=BEJEWELED_MEAN, freeform={
                        SECTIONS_TAG: sec.sections_tag(
                            result.cues, duration, on_grid=result.grid is not None)})
            except structure.StructureError as e:
                if audio_sections is True and "PyTorch" in str(e):
                    raise
                result.sections_error = str(e)

    held = mp4tags.read_freeform(path, serato.MEAN)
    # The grids bejeweled wrote before, which is how a lock it caused is told apart
    # from one set by hand. A file analysed again after Mixxx imported it holds a
    # newer grid than Mixxx's, so the last few are kept, not only the latest.
    written = mp4tags.read_freeform(path, BEJEWELED_MEAN).get(GRIDS_TAG, "").split()
    # A file analysed before the history was kept holds its grid only in the Serato tag
    current = "".join(held.get(serato.BEATGRID, "").split())
    ours = []
    for tag in dict.fromkeys(written + ([current] if current else [])):
        try:
            ours.append(serato.read_grid(tag).beat_times(duration))
        except (ValueError, struct.error, IndexError):
            continue

    tags = {}
    if result.grid is not None:
        tags[serato.BEATGRID] = serato.grid_tag(result.grid)
        # One line each, so the Serato base64 loses its line breaks
        latest = "".join(tags[serato.BEATGRID].split())
        history = [tag for tag in written if tag != latest][-(GRIDS_KEPT - 1):] + [latest]
        mp4tags.write_tags(path, freeform={GRIDS_TAG: "\n".join(history)},
                           mean=BEJEWELED_MEAN)
    existing = held.get(serato.MARKERS2)
    try:
        held_cues = serato.read_markers2(existing)[0] if existing else []
    except (ValueError, struct.error):
        existing, held_cues = None, []
    # Section cues stay out of the file. Mixxx imports a file's cues onto hotcues 1 to
    # 8, the ones set by hand, so they go into its library on 9 and up instead, and
    # any an earlier version put in the file come out. Cues set in Serato stay.
    others = [cue for cue in held_cues if not sec.is_section_label(cue.label)]
    if result.grid is not None or len(others) != len(held_cues):
        tags[serato.MARKERS2] = serato.markers2(
            others if len(others) != len(held_cues) else None,
            bpm_lock=True if result.grid is not None else None, existing=existing)
    if tags:
        mp4tags.write_tags(path, freeform=tags, mean=serato.MEAN)
    if result.grid is not None:
        bpm = f"{result.grid.bpm:.6f}".rstrip("0").rstrip(".")
        mp4tags.write_tags(path, freeform={"BPM": bpm}, bpm=round(result.grid.bpm))

    if library is not None:
        from . import mixxx as mx
        kept, result.left_out = sec.fit_cues(result.cues, mx.SECTION_CUES)
        result.mixxx = library.write(path, result.grid, duration, kept, ours=ours,
                                     replace_grid=replace_grid, replace_cues=replace_cues)
    return result


# --------------------------------------------------------------------------- detect

_MAX_EXCERPT_SECONDS = 1e9  # prevents int(round(seconds * rate)) OverflowError


def _is_stem_container(path: str) -> bool:
    """Whether `path` is a multi-stem MP4 container (`.stem.mp4`/`.stem.m4a`, or an
    MP4 carrying a Native Instruments `stem` box).
    """
    from pcmusic import stemfile

    lower = path.lower()
    if lower.endswith((".stem.mp4", ".stem.m4a")):
        return True
    if lower.endswith((".mp4", ".m4a")):
        try:
            return stemfile.manifest(path) is not None
        except (OSError, ValueError):
            return False
    return False


def _resolve_existing(raw: str | os.PathLike) -> str:
    path = os.path.abspath(os.path.expanduser(os.fspath(raw)))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    return path


def _validate_excerpt(start: float | None, duration: float | None) -> tuple[float | None, float | None]:
    import math

    if start is not None:
        if isinstance(start, bool):
            raise ValueError("start must be a finite number >= 0")
        try:
            start = float(start)
        except (TypeError, ValueError):
            raise ValueError("start must be a finite number >= 0") from None
        if not math.isfinite(start) or start < 0 or start > _MAX_EXCERPT_SECONDS:
            raise ValueError("start must be a finite number >= 0")
    if duration is not None:
        if isinstance(duration, bool):
            raise ValueError("duration must be a finite number > 0")
        try:
            duration = float(duration)
        except (TypeError, ValueError):
            raise ValueError("duration must be a finite number > 0") from None
        if not math.isfinite(duration) or duration <= 0 or duration > _MAX_EXCERPT_SECONDS:
            raise ValueError("duration must be a finite number > 0")
    return start, duration


def _validate_stream_index(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _check_excerpt_bounds(path: str, stream_list: list[dict], indices: list[int],
                          start: float | None) -> None:
    """Reject a `start` offset at or past the end of any selected stream."""
    if start is None or start <= 0:
        return
    durations = [stream_list[i]["duration"] for i in indices
                 if i < len(stream_list) and stream_list[i].get("duration")]
    if durations:
        shortest = min(durations)
        if start >= shortest:
            raise ValueError(
                f"start {start:g}s is at or past the end of "
                f"{os.path.basename(path)} ({shortest:.1f}s)"
            )


def detect_provenance(
    paths: str | os.PathLike | list[str] | tuple[str, ...],
    cfg: dict | None = None,
    *,
    references: str | os.PathLike | list[str] | tuple[str, ...] | None = None,
    streams: tuple[int, int] | list[int] | None = None,
    mix_stream: int | None = None,
    start: float | None = None,
    duration: float | None = None,
    write: bool = False,
    ffmpeg: str | None = None,
) -> dict:
    """Run stem separation detection via `pcmusic.provenance`.

    Read-only by default; pass `write=True` on a single MP4 file (with at most one
    reference mix) to store a compact provenance summary in its `bejeweled:provenance`
    MP4 tag.

    Dispatches by input shape:
    - one container with `streams=(a, b)` -> `analyze_muxed_pair`
    - one `.stem.mp4` (or MP4 with a NI stem box or five audio streams) -> `analyze_stem_file`
    - one single-stream candidate audio file + reference mix(es) -> `analyze_standalone`
    - two single-stream loose stem files (+ optional reference mix(es)) -> `analyze_paired`

    Returns the versioned `pcmusic.provenance` report dict for 0 or 1 reference mix.
    When multiple reference mixes are supplied (e.g. stereo and Atmos), scores each
    reference separately and returns `{"results": [...]}` in the order given rather
    than picking the highest separation score.
    """
    from pcmusic import audio, provenance
    from pcmusic.stems import NI_SLOTS

    from . import ffmpeg as ff

    _ = cfg
    if isinstance(paths, (str, os.PathLike)):
        raw_paths = [paths]
    else:
        raw_paths = list(paths)
    if not 1 <= len(raw_paths) <= 2:
        raise ValueError("pass a .stem.mp4, a candidate audio file with a reference mix, "
                         "or two stem files")
    resolved = [_resolve_existing(p) for p in raw_paths]

    if references is None:
        ref_list: list[str] = []
    elif isinstance(references, (str, os.PathLike)):
        ref_list = [_resolve_existing(references)]
    else:
        ref_list = [_resolve_existing(r) for r in references]

    start, duration = _validate_excerpt(start, duration)

    if write:
        if len(resolved) != 1 or not resolved[0].lower().endswith((".mp4", ".m4a")):
            raise ValueError("--write only writes provenance metadata to a single MP4 file")
        if len(ref_list) > 1:
            raise ValueError("--write takes at most one reference mix")

    if streams is not None:
        if len(resolved) != 1:
            raise ValueError("streams selects two audio streams from one container, "
                             "so pass a single file")
        pair = list(streams)
        if len(pair) != 2:
            raise ValueError("streams must be two audio stream indices")
        stream_a = _validate_stream_index(pair[0], "stream_a")
        stream_b = _validate_stream_index(pair[1], "stream_b")
        if stream_a == stream_b:
            raise ValueError("streams must name two distinct audio stream indices")
        if mix_stream is not None:
            mix_stream = _validate_stream_index(mix_stream, "mix_stream")
            if mix_stream in (stream_a, stream_b):
                raise ValueError("mix_stream must differ from streams")
            if ref_list:
                raise ValueError("pass either mix_stream or references, not both")
    elif mix_stream is not None:
        raise ValueError("mix_stream requires streams")

    # Reject stem containers in the two-file branch before invoking FFmpeg so a user
    # passing two .stem.mp4 files is not silently scored on their stream-0 mixdowns.
    if len(resolved) == 2:
        containers = [os.path.basename(p) for p in resolved if _is_stem_container(p)]
        if containers:
            raise ValueError(
                f"{', '.join(containers)} is a stem file; pass stem files one at a time "
                "(two files are compared as a loose stem pair)"
            )
    elif streams is None and not ref_list and not _is_stem_container(resolved[0]):
        # A five-stream MP4 without a stem box still needs probing; any other format
        # cannot be a multi-stem container, so fail fast before resolving FFmpeg.
        if not resolved[0].lower().endswith((".mp4", ".m4a")):
            raise ValueError(
                "standalone detection requires a reference mix, or pass a .stem.mp4 "
                "or two stem files"
            )

    ffmpeg_bin = ff.find_ffmpeg(ffmpeg)

    ref_streams = [audio.streams(ref, ffmpeg=ffmpeg_bin) for ref in ref_list]
    for ref, st in zip(ref_list, ref_streams):
        _check_excerpt_bounds(ref, st, [0], start)

    results = []
    if streams is not None:
        file_streams = audio.streams(resolved[0], ffmpeg=ffmpeg_bin)
        selected = [stream_a, stream_b] + ([mix_stream] if mix_stream is not None else [])
        for idx in selected:
            if idx >= len(file_streams):
                raise ValueError(
                    f"{os.path.basename(resolved[0])} has {len(file_streams)} audio "
                    f"stream(s), so stream {idx} does not exist"
                )
        _check_excerpt_bounds(resolved[0], file_streams, selected, start)
        pair_names = (f"stream {stream_a}", f"stream {stream_b}")
        if ref_list:
            for ref in ref_list:
                results.append(provenance.analyze_muxed_pair(
                    resolved[0], stream_a=stream_a, stream_b=stream_b,
                    reference_mix_path=ref, start=start, duration=duration,
                    names=pair_names, ffmpeg=ffmpeg_bin,
                ))
        else:
            results.append(provenance.analyze_muxed_pair(
                resolved[0], stream_a=stream_a, stream_b=stream_b,
                mix_stream=mix_stream, start=start, duration=duration,
                names=pair_names, ffmpeg=ffmpeg_bin,
            ))
    elif len(resolved) == 2:
        for p in resolved:
            st = audio.streams(p, ffmpeg=ffmpeg_bin)
            if len(st) != 1:
                raise ValueError(
                    f"{os.path.basename(p)} has {len(st)} audio streams; loose paired "
                    "detection takes single-stream files (use streams on a single "
                    "multi-stream file instead)"
                )
            _check_excerpt_bounds(p, st, [0], start)
        for ref in (ref_list or [None]):
            results.append(provenance.analyze_paired(
                resolved[0], resolved[1], mix_path=ref, start=start, duration=duration,
                ffmpeg=ffmpeg_bin,
            ))
    else:
        file_streams = audio.streams(resolved[0], ffmpeg=ffmpeg_bin)
        is_boxless_ni = (
            resolved[0].lower().endswith((".mp4", ".m4a"))
            and len(file_streams) == len(NI_SLOTS) + 1
        )
        if _is_stem_container(resolved[0]) or is_boxless_ni:
            _check_excerpt_bounds(resolved[0], file_streams, list(range(len(file_streams))), start)
            for ref in (ref_list or [None]):
                results.append(provenance.analyze_stem_file(
                    resolved[0], reference_mix_path=ref, start=start, duration=duration,
                    ffmpeg=ffmpeg_bin,
                ))
        elif len(file_streams) > 1:
            raise ValueError(
                f"{os.path.basename(resolved[0])} has {len(file_streams)} audio streams; "
                "specify two streams to compare them as a muxed pair"
            )
        else:
            if not ref_list:
                raise ValueError(
                    "standalone detection requires a reference mix, or pass a .stem.mp4 "
                    "or two stem files"
                )
            _check_excerpt_bounds(resolved[0], file_streams, [0], start)
            for ref in ref_list:
                results.append(provenance.analyze_standalone(
                    resolved[0], ref, start=start, duration=duration,
                    ffmpeg=ffmpeg_bin,
                ))

    docs = [provenance.check(r.to_dict()) for r in results]
    if write:
        scope = "full" if start is None and duration is None else "excerpt"
        write_provenance_tag(resolved[0], docs[0], subject="stems", scope=scope)
    return docs[0] if len(docs) == 1 else {"results": docs}


def _pcmusic_version() -> str:
    """Installed `pcmusic` version, including short VCS commit id when present."""
    import json
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        dist = distribution("pcmusic")
    except PackageNotFoundError:
        return "unknown"
    ver = dist.version
    raw = dist.read_text("direct_url.json")
    if raw:
        try:
            commit = (json.loads(raw).get("vcs_info") or {}).get("commit_id")
            if isinstance(commit, str) and commit:
                return f"{ver}+{commit[:7]}"
        except ValueError:
            pass
    return ver


def should_write_provenance(cfg: dict | None = None) -> bool:
    """Whether to store provenance verdicts in newly written MP4 files."""
    return bool((cfg or {}).get("metadata", {}).get("write_provenance", True))


def provenance_tag_data(doc: dict, *, subject: str = "stems",
                        scope: str | None = None) -> dict:
    """Compact, path-free provenance summary stored in the `bejeweled:provenance` MP4 tag."""
    mode = doc.get("mode")
    verdict = doc.get("verdict")
    data: dict = {
        "version": PROVENANCE_TAG_VERSION,
        "bejeweled": __version__,
        "pcmusic": _pcmusic_version(),
        "estimator": doc.get("estimator_version"),
        "subject": subject,
        "mode": mode,
        "scope": scope,
        "verdict": verdict,
        "reason_codes": list(doc.get("reason_codes") or []),
    }

    ref = doc.get("reference")
    if isinstance(ref, dict) and (
        ref.get("excerpt_start") is not None or ref.get("excerpt_duration") is not None
    ):
        data["excerpt"] = {
            "start": ref.get("excerpt_start"),
            "duration": ref.get("excerpt_duration"),
        }

    if subject == "input" and mode == "standalone":
        role_map = doc.get("role_mapping")
        if isinstance(role_map, dict) and role_map:
            data["part"] = next(iter(role_map))

    if mode == "paired":
        if (doc.get("confounders") or {}).get("unconfirmed_without_mix"):
            data["unconfirmed_without_mix"] = True
        standalone = (doc.get("measurements") or {}).get("standalone")
        if isinstance(standalone, dict) and standalone:
            data["parts"] = {
                name: {
                    "verdict": sub.get("verdict"),
                    "reason_codes": list(sub.get("reason_codes") or []),
                }
                for name, sub in standalone.items()
                if isinstance(sub, dict)
            }

    if verdict == "inconclusive":
        spans: list[dict] = []
        raw_sections = doc.get("sections") or []
        if mode == "standalone":
            selected = [s for s in raw_sections if s.get("verdict") == "likely_separated"]
        else:
            selected = list(raw_sections)
        for sec in selected:
            entry = {k: sec[k] for k in ("start", "end", "pair", "stem", "verdict")
                     if sec.get(k) is not None}
            if entry:
                spans.append(entry)
        if mode == "paired":
            standalone = (doc.get("measurements") or {}).get("standalone")
            if isinstance(standalone, dict):
                for name, sub in standalone.items():
                    if not isinstance(sub, dict):
                        continue
                    for sec in sub.get("sections") or []:
                        if sec.get("verdict") != "likely_separated":
                            continue
                        entry = {"stem": name}
                        for k in ("start", "end", "verdict"):
                            if sec.get(k) is not None:
                                entry[k] = sec[k]
                        spans.append(entry)
        if spans:
            data["sections"] = spans[:32]

    return data


def provenance_tag(doc: dict, *, subject: str = "stems",
                   scope: str | None = None) -> str:
    """Serialize `provenance_tag_data` as compact JSON for the MP4 freeform atom."""
    import json

    return json.dumps(
        provenance_tag_data(doc, subject=subject, scope=scope),
        ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )


def write_provenance_tag(path: str, doc: dict, *, subject: str = "stems",
                         scope: str | None = None) -> dict:
    """Write the compact provenance summary into `path`'s `bejeweled:provenance` tag."""
    import json
    from pcmusic import mp4tags

    data = provenance_tag_data(doc, subject=subject, scope=scope)
    mp4tags.write_tags(
        path,
        mean=BEJEWELED_MEAN,
        freeform={PROVENANCE_TAG: json.dumps(data, ensure_ascii=False,
                                             separators=(",", ":"), allow_nan=False)},
    )
    return data


def read_provenance_tag(path: str) -> dict | None:
    """Read the `bejeweled:provenance` MP4 tag from `path`, or None if absent/unreadable."""
    import json
    from pcmusic import mp4tags

    try:
        raw = mp4tags.read_freeform(path, BEJEWELED_MEAN).get(PROVENANCE_TAG)
    except (OSError, ValueError):
        return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def provenance_mode(mode: str | None, cfg: dict | None = None, *,
                    section: str, default: str) -> str:
    """Resolve a provenance check mode: explicit argument, `[section].provenance`, or default."""
    raw = (cfg or {}).get(section, {}).get("provenance", default) if mode is None else mode
    if not isinstance(raw, str) or raw not in PROVENANCE_MODES:
        raise ValueError(
            f"unknown provenance mode {raw!r}, expected one of {', '.join(PROVENANCE_MODES)}"
        )
    return raw


def festival_provenance_mode(mode: str | None, cfg: dict | None = None) -> str:
    """Resolve the post-rip provenance check mode: explicit, config, or 'excerpt'."""
    return provenance_mode(mode, cfg, section="festival", default="excerpt")


def combine_provenance_mode(mode: str | None, cfg: dict | None = None) -> str:
    """Resolve the pre-separation input provenance mode for `combine`: explicit, config, or 'excerpt'."""
    return provenance_mode(mode, cfg, section="combine", default="excerpt")


def convert_provenance_mode(mode: str | None, cfg: dict | None = None) -> str:
    """Resolve the provenance check mode for `convert`: explicit, `[local].provenance`, or 'none'."""
    return provenance_mode(mode, cfg, section="local", default="none")


def _excerpt_window(duration_seconds: float | None, mode: str) -> tuple[float | None, float | None]:
    """Return `(start, duration)` for `mode`: 80s from 0:20 for `excerpt` (clamped for
    short tracks), or `(None, None)` for `full`.
    """
    if mode != "excerpt":
        return None, None
    if duration_seconds is None or duration_seconds <= 0:
        return 0.0, FESTIVAL_PROVENANCE_DURATION
    if duration_seconds <= FESTIVAL_PROVENANCE_DURATION:
        return 0.0, None
    start = min(FESTIVAL_PROVENANCE_START, duration_seconds - FESTIVAL_PROVENANCE_DURATION)
    return start, FESTIVAL_PROVENANCE_DURATION


def _shift_provenance(doc: dict, offset_seconds: float) -> dict:
    """Shift reported section and alignment timestamps into the source timeline."""
    if not offset_seconds:
        return doc

    def shift_sections(sections):
        if not isinstance(sections, list):
            return
        for sec in sections:
            if not isinstance(sec, dict):
                continue
            if sec.get("start") is not None:
                sec["start"] = round(sec["start"] + offset_seconds, 3)
            if sec.get("end") is not None:
                sec["end"] = round(sec["end"] + offset_seconds, 3)

    def shift_alignment(alignment):
        if not isinstance(alignment, dict):
            return
        if "segments" in alignment:
            for seg in alignment["segments"]:
                if seg.get("start") is not None:
                    seg["start"] = round(seg["start"] + offset_seconds, 4)
                if seg.get("end") is not None:
                    seg["end"] = round(seg["end"] + offset_seconds, 4)
        else:
            for sub in alignment.values():
                if isinstance(sub, dict) and "segments" in sub:
                    shift_alignment(sub)

    shift_sections(doc.get("sections"))
    shift_alignment(doc.get("alignment"))
    nested = (doc.get("measurements") or {}).get("standalone")
    if isinstance(nested, dict):
        for sub in nested.values():
            if isinstance(sub, dict):
                shift_sections(sub.get("sections"))
                shift_alignment(sub.get("alignment"))
    return doc


def check_stem_provenance(
    path: str,
    mode: str = "excerpt",
    cfg: dict | None = None,
    *,
    stems: list[Stem] | None = None,
    master: str | None = None,
    ffmpeg: str | None = None,
) -> dict | None:
    """Run read-only provenance detection on a stem file or a folder of loose stems.

    Returns None when `mode == 'none'`.
    """
    if mode not in PROVENANCE_MODES:
        raise ValueError(
            f"unknown provenance mode {mode!r}, expected one of {', '.join(PROVENANCE_MODES)}"
        )
    if mode == "none":
        return None
    from pcmusic import audio, provenance

    from . import ffmpeg as ff

    ffmpeg_bin = ff.find_ffmpeg(ffmpeg)

    if stems is not None:
        # Loose stem folders (e.g. Festival `--format files` or `combine` folder inputs)
        # have no .stem.mp4 container. When both Lead and Vocals exist, Lead is lead
        # guitar/synth rather than lead vocals, so map it to "other" explicitly.
        durations = []
        for stem in stems:
            st = audio.streams(stem.path, ffmpeg=ffmpeg_bin)
            if st and st[0].get("duration"):
                durations.append(st[0]["duration"])
        start, duration = _excerpt_window(min(durations) if durations else None, mode)
        rate = provenance.RATE
        s_idx = max(0, int(round((start or 0.0) * rate)))
        e_idx = None if duration is None else s_idx + max(0, int(round(duration * rate)))
        has_vocals = any(s.name.lower() == "vocals" for s in stems)
        arrays = {}
        roles = {}
        for stem in stems:
            arr = audio.read(stem.path, rate=rate, channels=2, ffmpeg=ffmpeg_bin)
            arrays[stem.name] = arr[s_idx:e_idx]
            roles[stem.name] = ("other" if has_vocals and stem.name == "Lead"
                                else provenance.infer_role(stem.name))
        stream0_mix = None
        if master and os.path.isfile(master):
            mix_arr = audio.read(master, rate=rate, channels=2, ffmpeg=ffmpeg_bin)
            stream0_mix = mix_arr[s_idx:e_idx]
        abs_path = os.path.abspath(path)
        ref_info: dict = {"path": abs_path, "name": os.path.basename(abs_path), "kind": "files"}
        if start is not None or duration is not None:
            ref_info["excerpt_start"] = round(start or 0.0, 3)
            ref_info["excerpt_duration"] = round(duration, 3) if duration is not None else None
        res = provenance.detect_stem_set(
            arrays, rate, stream0_mix=stream0_mix, roles=roles, reference_info=ref_info,
        )
        doc = _shift_provenance(res.to_dict(), start or 0.0)
        return provenance.check(doc)

    file_streams = audio.streams(path, ffmpeg=ffmpeg_bin)
    durations = [s["duration"] for s in file_streams if s.get("duration")]
    start, duration = _excerpt_window(min(durations) if durations else None, mode)
    return detect_provenance(path, cfg, start=start, duration=duration, ffmpeg=ffmpeg_bin)


def check_festival_provenance(
    path: str,
    mode: str = "excerpt",
    cfg: dict | None = None,
    *,
    stems: list[Stem] | None = None,
    ffmpeg: str | None = None,
) -> dict | None:
    """Run read-only provenance detection on a freshly ripped Festival stem file or
    unpacked stems folder (`--format files`). Returns None when `mode == 'none'`.
    """
    mode = festival_provenance_mode(mode, cfg)
    return check_stem_provenance(path, mode, cfg, stems=stems, ffmpeg=ffmpeg)


def check_assembly_provenance(
    audio: dict,
    rate: int,
    mode: str = "excerpt",
    *,
    given: dict[str, str] | None = None,
) -> dict | None:
    """Run read-only provenance detection on already-aligned `combine assemble` inputs.

    Checks `instrumental` or `acapella` standalone against `mix` when one part is given,
    or runs paired detection on `acapella` and `instrumental` (anchored to `mix` when
    present). Returns None when `mode == 'none'`.
    """
    if mode not in PROVENANCE_MODES:
        raise ValueError(
            f"unknown provenance mode {mode!r}, expected one of {', '.join(PROVENANCE_MODES)}"
        )
    if mode == "none":
        return None
    from pcmusic import provenance

    total_seconds = min(len(arr) for arr in audio.values()) / rate
    start, duration = _excerpt_window(total_seconds, mode)
    s_idx = max(0, int(round((start or 0.0) * rate)))
    e_idx = None if duration is None else s_idx + max(0, int(round(duration * rate)))
    sliced = {name: arr[s_idx:e_idx] for name, arr in audio.items()}

    if "mix" in sliced:
        mix_path = (given or {}).get("mix")
        ref_info: dict = (
            {"path": mix_path, "name": os.path.basename(mix_path), "kind": "external"}
            if mix_path else {"kind": "external"}
        )
    else:
        ref_info = {"kind": "none"}
    if start is not None or duration is not None:
        ref_info["excerpt_start"] = round(start or 0.0, 3)
        ref_info["excerpt_duration"] = round(duration, 3) if duration is not None else None

    if "instrumental" in sliced and "acapella" in sliced:
        res = provenance.detect_paired(
            sliced["acapella"], sliced["instrumental"], rate,
            mix=sliced.get("mix"), muxed=False,
            names=("acapella", "instrumental"),
            roles={"acapella": "vocals", "instrumental": "other"},
            reference_info=ref_info,
        )
    else:
        part = "instrumental" if "instrumental" in sliced else "acapella"
        res = provenance.detect_standalone(
            sliced[part], sliced["mix"], rate,
            candidate_name=part, reference_info=ref_info,
        )

    doc = _shift_provenance(res.to_dict(), start or 0.0)
    return provenance.check(doc)


def _four_stems(stem_set: StemSet, folder: str) -> StemSet:
    """Refuse a multitrack where a combine needs one stem per slot."""
    if stem_set.extra.get("slots"):
        raise ValueError(f"{folder} is a multitrack, `bejeweled convert` it to a stem "
                         "file first and give that instead")
    return stem_set


def _format(fmt: str | None, cfg: dict) -> str:
    fmt = fmt or cfg.get("output", {}).get("format", "ni-stem")
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}, expected one of {', '.join(FORMATS)}")
    return fmt


def engine_target(fmt: str, cfg: dict, library: str | None, key: str | None):
    """The Engine DJ library and key an `engine` job writes with, or None for the rest.

    Resolved before the job starts, so a missing key or an open Engine costs nothing
    rather than a finished separation.
    """
    if fmt != "engine":
        return None
    from . import engine

    target = engine.Library(engine.find_library(library, cfg))
    target.check_closed()
    return target, engine.find_key(key, cfg)


# One writer at a time on a library, however many jobs are encoding for it
_library_lock = threading.Lock()


@contextmanager
def engine_encode(stem_set: StemSet, target, merge):
    """Encode Engine DJ's .stems sidecar concurrently with NI writing and analysis.

    `engine_stem.write` reads only the stem WAVs and takes ~11 s on one core, while
    registering the track in Engine's database needs the finished .stem.mp4. Starting
    the encode upfront hides it behind the NI encode and any post-write checks, and
    the `finally` block waits for the worker before callers clean up temp stems.
    """
    if not target:
        yield lambda _track_path: None
        return
    library, key = target
    pending = os.path.join(library.root, "Stems", f".{uuid.uuid4().hex}.pending")
    pool = ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(engine_stem.write, stem_set, pending, key, merge=merge)
    try:
        def finish(track_path: str) -> str:
            fut.result()
            with _library_lock, library.writing() as db:
                track = library.register(db, track_path, stem_set)
                final = library.stems_path(track)
                os.replace(pending, final)
                return final

        yield finish
    finally:
        try:
            fut.result()
        except BaseException:
            pass
        pool.shutdown(wait=True)
        if os.path.exists(pending):
            os.remove(pending)


def write_engine(stem_set: StemSet, track_path: str, target, merge) -> str:
    """Add the stem file to the library as a track, and write its stems beside it.

    The stem file is the track Engine plays, since its default stream is the mixdown,
    so the two cannot drift apart. The row and the stems go in together or not at all.
    """
    library, key = target
    # Encoded before the database is touched and under a name Engine never looks for.
    # The encode is all of the time, 11 s of one core for a four minute song, so jobs
    # run side by side spend it in parallel and hold the database only to add a row
    # and rename a file.
    pending = os.path.join(library.root, "Stems", f".{uuid.uuid4().hex}.pending")
    try:
        engine_stem.write(stem_set, pending, key, merge=merge)
        with _library_lock, library.writing() as db:
            track = library.register(db, track_path, stem_set)
            final = library.stems_path(track)
            os.replace(pending, final)
            return final
    finally:
        if os.path.exists(pending):
            os.remove(pending)


def stem_file_to_engine(path: str, cfg: dict, *, engine_library: str | None = None,
                        engine_key: str | None = None,
                        provenance: str | None = None) -> Written:
    """Give an existing NI stem file its Engine DJ stems.

    The stem file is left where it is and becomes the track Engine plays, so one
    already in the library only gains its stems.
    """
    import tempfile

    from .sources import local

    prov_mode = convert_provenance_mode(provenance, cfg)
    target = engine_target("engine", cfg, engine_library, engine_key)
    path = os.path.abspath(path)
    with tempfile.TemporaryDirectory(prefix="bejeweled-") as work:
        stem_set = local.from_stem_file(path, work)
        stems = write_engine(stem_set, path, target, None)
    if prov_mode != "none":
        stem_set.extra["provenance"] = check_stem_provenance(path, prov_mode, cfg)
        stem_set.extra["provenance_mode"] = prov_mode
    return Written(path, stem_set, stems)


def stem_file_to_files(path: str, out_dir: str | None = None,
                       parent: str | None = None, *,
                       cfg: dict | None = None,
                       provenance: str | None = None) -> Written:
    """Unpack an existing NI stem file into a folder of its four stems.

    The folder goes beside the stem file, or in `parent`, unless `out_dir` names it,
    under the name a rip gives its own, so `convert` reads it back the same way.
    """
    from .sources import local

    prov_mode = convert_provenance_mode(provenance, cfg)
    path = os.path.abspath(path)
    base = os.path.basename(path)[:-len(".stem.mp4")]
    out_dir = os.path.abspath(out_dir) if out_dir else os.path.join(
        parent or os.path.dirname(path), f"{base} - stems")
    stem_set = local.from_stem_file(path, out_dir)
    if prov_mode != "none":
        stem_set.extra["provenance"] = check_stem_provenance(path, prov_mode, cfg)
        stem_set.extra["provenance_mode"] = prov_mode
    return Written(out_dir, stem_set)


# -------------------------------------------------------------------------- festival

def _festival_suffix(cfg: dict, suffix: str | None, no_suffix: bool) -> str | None:
    from .sources import festival

    if no_suffix:
        return None
    return suffix or config.title_suffix(
        festival.SOURCE_NAME, festival.TITLE_MARKER, festival.MARK_TITLES_BY_DEFAULT, cfg)


def festival_output(track: dict, out_dir: str, cfg: dict, suffix: str | None = None,
                    no_suffix: bool = False) -> str:
    """The stem file `rip_festival` writes for this track, known before it is ripped."""
    marker = _festival_suffix(cfg, suffix, no_suffix)
    title = f"{track['title']} {marker}" if marker else track["title"]
    return os.path.join(os.path.abspath(out_dir), f"{safe(title)}.stem.mp4")


def rip_festival(track: dict, out_dir: str, cfg: dict, *, keys: str | None = None,
                 suffix: str | None = None, no_suffix: bool = False, cover: bool = True,
                 trim_countin: bool = True, fmt: str | None = None, codec: str | None = None,
                 palette: str | None = None, engine_library: str | None = None,
                 engine_key: str | None = None, progress=None,
                 analyze: bool | None = None, provenance: str | None = None) -> Written:
    from .sources import festival

    fmt = _format(fmt, cfg)
    prov_mode = festival_provenance_mode(provenance, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    out_dir = os.path.abspath(out_dir)
    work = os.path.join(out_dir, f"{safe(track['title'])} - stems")
    fest_cfg = cfg.get("festival", {})

    stem_set = festival.rip(
        track, work, keys_path=keys or fest_cfg.get("keys"), progress=progress,
        title_suffix=_festival_suffix(cfg, suffix, no_suffix),
        cover=cover and fest_cfg.get("cover_art", True),
        trim_countin=trim_countin and fest_cfg.get("trim_countin", True),
    )
    if cfg.get("metadata", {}).get("write_comment", True):
        stem_set.comment = stem_set.describe_source(f"bejeweled {__version__}")

    if fmt == "files":
        if prov_mode != "none":
            stem_set.extra["provenance"] = check_festival_provenance(
                work, prov_mode, cfg, stems=stem_set.stems)
            stem_set.extra["provenance_mode"] = prov_mode
        return Written(work, stem_set)

    with engine_encode(stem_set, target, festival.NI_MERGE) as finish_engine:
        out_path = _write_ni(stem_set, out_dir, cfg, festival.NI_MERGE, codec, palette, analyze)
        if prov_mode != "none":
            prov = check_festival_provenance(out_path, prov_mode, cfg)
            stem_set.extra["provenance"] = prov
            stem_set.extra["provenance_mode"] = prov_mode
            if prov is not None and should_write_provenance(cfg):
                write_provenance_tag(out_path, prov, subject="stems", scope=prov_mode)
        stems = finish_engine(out_path)
    for stem in stem_set.stems:
        os.remove(stem.path)
    if stem_set.cover and os.path.exists(stem_set.cover):
        os.remove(stem_set.cover)
    os.rmdir(work)
    return Written(out_path, stem_set, stems)


# -------------------------------------------------------------------------- separate

def _separator(separator: str | None, cfg: dict) -> str:
    from .sources import separate

    separator = separator or cfg.get("separate", {}).get("separator", separate.DEFAULT_SEPARATOR)
    if separator not in separate.SEPARATORS:
        raise ValueError(f"unknown separator {separator!r}, expected one of "
                         f"{', '.join(separate.SEPARATORS)}")
    return separator


def separation_options(cfg: dict, separator: str | None = None, quality: str | None = None,
                       device: str | None = None, mixture_consistency: bool | None = None
                       ) -> tuple[str, str | None, str | None, bool]:
    """Resolve the same options for every job and for MCP's existing-file check."""
    from . import demucs as dm

    separator = _separator(separator, cfg)
    device = device or cfg.get("separate", {}).get("device")
    if separator in ("demucs", "hybrid"):
        device = device or dm.default_device()
    if quality is None and separator in fission.MODELS:
        quality = cfg.get("separate", {}).get("quality")
        if quality == "fast" and separator != "fission-small":
            quality = None
    if mixture_consistency is None and separator == "fission-small":
        mixture_consistency = cfg.get("separate", {}).get("mixture_consistency")
    return (separator, fission.resolve_quality(separator, quality), device,
            fission.resolve_consistency(separator, mixture_consistency))


def _separate_suffix(cfg: dict, layout: str, separator: str, suffix: str | None,
                     no_suffix: bool) -> str | None:
    from .sources import separate

    if no_suffix:
        return None
    return suffix or config.title_suffix(
        separate.SOURCE_NAME, separate.title_marker(layout, separator),
        separate.MARK_TITLES_BY_DEFAULT, cfg)


def separated_output(path: str, out_dir: str, cfg: dict, separator: str | None = None,
                     layout: str | None = None, suffix: str | None = None,
                     no_suffix: bool = False) -> str:
    """The stem file `separate_file` writes for this song, known before it is separated.

    The title and the layout are read the way the separation reads them, so this costs
    one probe and saves a caller minutes when the file is already there.
    """
    from . import ffmpeg as ff
    from .sources import separate

    if not os.path.isfile(path):
        raise FileNotFoundError(f"no such file: {path}")
    info = ff.probe(ff.find_ffmpeg(), path)
    title = separate.read_tags(info)["title"] or os.path.splitext(os.path.basename(path))[0]
    marker = _separate_suffix(cfg, separate.file_layout(info, layout),
                              _separator(separator, cfg), suffix, no_suffix)
    if marker:
        title = mark_title(title, marker)
    return os.path.join(os.path.abspath(out_dir), f"{safe(title)}.stem.mp4")


def _separate_stage(path: str, out_dir: str, cfg: dict, *, separator: str, fmt: str,
                    layout: str | None = None, model: str | None = None,
                    device: str | None = None, suffix: str | None = None,
                    no_suffix: bool = False, progress=None, session=None
                    ) -> tuple[StemSet, str, bool]:
    """Run only the separation step for one file, returning `(stem_set, work, is_temp)`."""
    import tempfile

    from .sources import separate

    sep_cfg = cfg.get("separate", {})
    base = os.path.splitext(os.path.basename(path))[0]
    if fmt == "files":
        work = os.path.join(out_dir, f"{safe(base)} - stems")
        is_temp = False
    else:
        os.makedirs(out_dir, exist_ok=True)
        work = tempfile.mkdtemp(prefix=f".bejeweled-{safe(base)}-", dir=out_dir)
        is_temp = True

    try:
        stem_set = separate.separate(
            path, work, layout=layout, separator=separator,
            model=model or sep_cfg.get("model"),
            device=device,
            progress=progress, session=session,
        )
    except BaseException:
        if is_temp:
            import shutil
            shutil.rmtree(work, ignore_errors=True)
        raise

    marker = _separate_suffix(cfg, stem_set.extra["layout"], separator, suffix, no_suffix)
    if marker:
        stem_set.title = mark_title(stem_set.title, marker)
    if cfg.get("metadata", {}).get("write_comment", True):
        stem_set.comment = stem_set.describe_source(f"bejeweled {__version__}")
    return stem_set, work, is_temp


def _finish_separate(path: str, out_dir: str, work: str, is_temp: bool, stem_set: StemSet,
                     fmt: str, target, cfg: dict, *, codec: str | None = None,
                     palette: str | None = None, analyze: bool | None = None,
                     parallel_ni: bool = True) -> Written:
    """Encode, register and clean up after `_separate_stage`."""
    import shutil

    from .sources import separate

    if fmt == "files":
        return Written(work, stem_set)

    try:
        with engine_encode(stem_set, target, separate.NI_MERGE) as finish_engine:
            out_path = _write_ni(stem_set, out_dir, cfg, separate.NI_MERGE, codec, palette,
                                 analyze, parallel=parallel_ni)
            stems = finish_engine(out_path)
    finally:
        if is_temp:
            shutil.rmtree(work, ignore_errors=True)
        else:
            written = [s.path for s in stem_set.stems] + [stem_set.cover]
            if stem_set.master != os.path.abspath(path):
                written.append(stem_set.master)
            for leftover in written:
                if leftover and os.path.exists(leftover):
                    os.remove(leftover)
            if os.path.isdir(work) and not os.listdir(work):
                os.rmdir(work)
    return Written(out_path, stem_set, stems)


def separate_file(path: str, out_dir: str, cfg: dict, *, separator: str | None = None,
                  quality: str | None = None, layout: str | None = None, model: str | None = None,
                  mixture_consistency: bool | None = None,
                  device: str | None = None, suffix: str | None = None,
                  no_suffix: bool = False, fmt: str | None = None, codec: str | None = None,
                  palette: str | None = None, engine_library: str | None = None,
                  engine_key: str | None = None, progress=None,
                  analyze: bool | None = None, session=None) -> Written:
    from contextlib import ExitStack

    from .sources import separate

    fmt = _format(fmt, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    out_dir = os.path.abspath(out_dir)
    separator, quality, device, mixture_consistency = separation_options(
        cfg, separator, quality, device, mixture_consistency)
    with ExitStack() as stack:
        if session is None:
            session = separate.open_session(stack, separator, quality=quality, device=device,
                                            mixture_consistency=mixture_consistency)
        stem_set, work, is_temp = _separate_stage(
            path, out_dir, cfg, separator=separator, fmt=fmt, layout=layout, model=model,
            device=device, suffix=suffix, no_suffix=no_suffix, progress=progress,
            session=session,
        )
    return _finish_separate(
        path, out_dir, work, is_temp, stem_set, fmt, target, cfg,
        codec=codec, palette=palette, analyze=analyze,
    )


def separate_batch(paths: list[str], out_dir: str, cfg: dict, *,
                   separator: str | None = None, quality: str | None = None, layout: str | None = None,
                   mixture_consistency: bool | None = None,
                   model: str | None = None, device: str | None = None,
                   suffix: str | None = None, no_suffix: bool = False,
                   fmt: str | None = None, codec: str | None = None,
                   palette: str | None = None, engine_library: str | None = None,
                   engine_key: str | None = None, analyze: bool | None = None,
                   on_start=None, on_done=None, on_error=None,
                   progress_factory=None) -> list[tuple[str, Written | Exception]]:
    """Separate a batch with a warm separator worker and overlapped CPU encoding.

    Each track separates sequentially on the GPU while finished tracks encode, tag and
    optionally run CPU analysis in a bounded background pool. A failed file is reported
    via `on_error` and skipped so the rest of the batch finishes.
    """
    from contextlib import ExitStack

    from . import demucs as dm
    from . import ffmpeg as ff
    from .sources import separate

    fmt = _format(fmt, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    out_dir = os.path.abspath(out_dir)
    separator, quality, device, mixture_consistency = separation_options(
        cfg, separator, quality, device, mixture_consistency)

    # Resolve tools upfront so a missing binary fails before starting the batch
    ffmpeg = ff.find_ffmpeg()
    if separator in ("hybrid", "demucs"):
        dm.find_demucs()

    do_analyze = (cfg.get("analyze", {}).get("on_write", False) if analyze is None else analyze)
    analyze_on_gpu = do_analyze and cfg.get("analyze", {}).get("device", "cpu") != "cpu"
    # Overlap CPU encoding with the next GPU pass unless analysis also wants the GPU
    overlap_encode = fmt != "files" and len(paths) > 1 and not analyze_on_gpu
    encode_workers = 2 if (os.cpu_count() or 1) >= 6 else 1
    parallel_ni = (os.cpu_count() or 1) >= 6

    results: list[tuple[str, Written | Exception] | None] = [None] * len(paths)
    in_flight = threading.Semaphore(encode_workers + 1)

    with ExitStack() as stack:
        session = separate.open_session(stack, separator, quality=quality, device=device,
                                        mixture_consistency=mixture_consistency, ffmpeg=ffmpeg, batch=True)

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=encode_workers)) if overlap_encode else None
        futures = []

        def _run_finish(idx: int, path: str, work: str, is_temp: bool, stem_set: StemSet) -> None:
            try:
                written = _finish_separate(
                    path, out_dir, work, is_temp, stem_set, fmt, target, cfg,
                    codec=codec, palette=palette, analyze=analyze, parallel_ni=parallel_ni,
                )
            except (ff.FFmpegError, dm.DemucsError, ValueError, RuntimeError, FileNotFoundError) as exc:
                results[idx] = (path, exc)
                if on_error:
                    on_error(idx + 1, len(paths), path, exc)
            else:
                results[idx] = (path, written)
                if on_done:
                    on_done(idx + 1, len(paths), path, written)
            finally:
                if overlap_encode:
                    in_flight.release()

        try:
            for idx, path in enumerate(paths):
                if overlap_encode:
                    in_flight.acquire()
                if on_start:
                    on_start(idx + 1, len(paths), path)
                progress = progress_factory(idx + 1, len(paths), path) if progress_factory else None
                try:
                    stem_set, work, is_temp = _separate_stage(
                        path, out_dir, cfg, separator=separator, fmt=fmt, layout=layout,
                        model=model, device=device, suffix=suffix, no_suffix=no_suffix,
                        progress=progress, session=session,
                    )
                except (ff.FFmpegError, dm.DemucsError, ValueError, RuntimeError, FileNotFoundError) as exc:
                    if overlap_encode:
                        in_flight.release()
                    results[idx] = (path, exc)
                    if on_error:
                        on_error(idx + 1, len(paths), path, exc)
                    continue

                if pool is not None:
                    futures.append(pool.submit(_run_finish, idx, path, work, is_temp, stem_set))
                else:
                    _run_finish(idx, path, work, is_temp, stem_set)

            for fut in futures:
                fut.result()
        except BaseException:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            raise

    return [r for r in results if r is not None]


# --------------------------------------------------------------------------- combine

def graft_file(stems: str, mix: str, out_dir: str, cfg: dict, *, title: str | None = None,
               separator: str | None = None, quality: str | None = None, model: str | None = None,
               mixture_consistency: bool | None = None,
               device: str | None = None, suffix: str | None = None,
               no_suffix: bool = False, fmt: str | None = None, codec: str | None = None,
               palette: str | None = None, engine_library: str | None = None,
               engine_key: str | None = None, progress=None,
               analyze: bool | None = None, provenance: str | None = None,
               on_provenance=None, session=None) -> Written:
    """Graft the vocal of an explicit mix into real stems of its clean edit.

    `stems` is a stem file or a folder of stems, and is never written to. The mix is
    separated only for its vocal, and only the stretches that differ are used.
    """
    import shutil

    from . import ffmpeg as ff
    from .sources import combine, local, separate

    fmt = _format(fmt, cfg)
    prov_mode = combine_provenance_mode(provenance, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    sep_cfg = cfg.get("separate", {})
    separator, quality, device, mixture_consistency = separation_options(
        cfg, separator, quality, device, mixture_consistency)
    out_dir = os.path.abspath(out_dir)
    if not os.path.isfile(mix):
        raise FileNotFoundError(f"no such file: {mix}")

    ffmpeg = ff.find_ffmpeg()
    mix_title = separate.read_tags(ff.probe(ffmpeg, mix))["title"]
    stems = os.path.abspath(stems)
    # Named after the stems rather than the mix, whose file name is whatever it was
    # downloaded as
    base = (os.path.basename(stems)[:-len(".stem.mp4")] if local.is_stem_file(stems)
            else os.path.basename(stems))
    work = os.path.join(out_dir, f"{safe(base)} - grafted")
    donor_dir = os.path.join(work, ".donor")

    cover = None
    input_prov = None
    try:
        is_file = local.is_stem_file(stems)
        if is_file:
            clean = local.from_stem_file(stems, work, ffmpeg)
            cover = separate._extract_cover(ffmpeg, stems, ff.probe(ffmpeg, stems), work)
            clean.cover = cover
            unpacked = [s.path for s in clean.stems]
        else:
            clean = _four_stems(local.from_folder(stems), stems)
            unpacked = []
        clean.require(combine.GRAFT_STEM)

        if prov_mode != "none":
            input_prov = check_stem_provenance(
                stems, prov_mode, cfg,
                stems=None if is_file else clean.stems,
                master=None if is_file else clean.master,
                ffmpeg=ffmpeg,
            )
            if on_provenance is not None:
                on_provenance(input_prov, prov_mode)

        from contextlib import ExitStack

        # Graft only uses the vocal stem, so RoFormer and hybrid run the dedicated
        # vocal model (2x faster and +0.11 dB vocal SDR over BS-Roformer-SW on 8 clips).
        with ExitStack() as stack:
            active_session = session
            if active_session is None:
                active_session = separate.open_session(stack, separator, quality=quality,
                                                       mixture_consistency=mixture_consistency,
                                                       device=device, ffmpeg=ffmpeg, vocals_only=True)
            sep_kwargs = dict(
                separator=separator,
                model=model or sep_cfg.get("model"),
                device=device,
                progress=progress,
                vocals_only=True,
            )
            if active_session is not None:
                sep_kwargs["session"] = active_session
            donor = separate.separate(mix, donor_dir, **sep_kwargs)
        stem_set = combine.graft(clean, donor.require(combine.GRAFT_STEM).path, work,
                                 ffmpeg=ffmpeg)
        if not stem_set.extra["graft"].windows:
            # Better nothing than a file marked as grafted that is only the stems
            raise ValueError("the two versions differ nowhere bejeweled can hear, "
                             "so there is nothing to graft")
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    shutil.rmtree(donor_dir, ignore_errors=True)

    if input_prov is not None:
        stem_set.extra["input_provenance"] = input_prov
        stem_set.extra["provenance_mode"] = prov_mode

    marker = None if no_suffix else suffix or config.title_suffix(
        combine.SOURCE_NAME, combine.title_marker(separator),
        combine.MARK_TITLES_BY_DEFAULT, cfg)
    named = title or mix_title
    stem_set.title = (combine.mark_title(named, marker, carry_from=clean.title) if named
                      else combine.mark_title(clean.title, marker))
    report = stem_set.extra["graft"]
    stem_set.source = (f"{report.stem.lower()} grafted in {report.places} "
                       f"from {donor.source}")
    if cfg.get("metadata", {}).get("write_comment", True):
        stem_set.comment = stem_set.describe_source(f"bejeweled {__version__}")

    grafted = stem_set.require(report.stem).path
    if fmt == "files":
        # A folder of stems is read in place, so the ones left alone are copied in
        # beside the grafted one to make the folder whole
        for index, stem in enumerate(stem_set.stems):
            if os.path.dirname(stem.path) != work:
                copy = os.path.join(work, os.path.basename(stem.path))
                shutil.copy2(stem.path, copy)
                stem_set.stems[index] = Stem(stem.name, copy, stem.color)
        return Written(work, stem_set)

    merge = {"Lead": "Other"} if stem_set.get("Lead") else None
    with engine_encode(stem_set, target, merge) as finish_engine:
        out_path = _write_ni(stem_set, out_dir, cfg, merge, codec, palette, analyze)
        if input_prov is not None and should_write_provenance(cfg):
            write_provenance_tag(out_path, input_prov, subject="input", scope=prov_mode)
        engine_stems = finish_engine(out_path)
    written = unpacked + [grafted, cover]
    if stem_set.master != clean.master:
        written.append(stem_set.master)
    for leftover in written:
        if leftover and os.path.exists(leftover):
            os.remove(leftover)
    if not os.listdir(work):
        os.rmdir(work)
    return Written(out_path, stem_set, engine_stems)


def extend_file(stems: str, mix: str, out_dir: str, cfg: dict, *, title: str | None = None,
                separator: str | None = None, quality: str | None = None, model: str | None = None,
                mixture_consistency: bool | None = None,
                device: str | None = None, suffix: str | None = None,
                no_suffix: bool = False, fmt: str | None = None, codec: str | None = None,
                palette: str | None = None, engine_library: str | None = None,
                engine_key: str | None = None, progress=None,
                analyze: bool | None = None, provenance: str | None = None,
                on_provenance=None, session=None) -> Written:
    """Lay real stems along another version of the song, such as an extended mix.

    `stems` is a stem file or a folder of stems, and is never written to. Only what
    the other version has and the stems do not is separated, and nothing at all when
    it is only shorter.
    """
    import shutil

    from . import ffmpeg as ff
    from .sources import combine, local, separate

    fmt = _format(fmt, cfg)
    prov_mode = combine_provenance_mode(provenance, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    sep_cfg = cfg.get("separate", {})
    separator, quality, device, mixture_consistency = separation_options(
        cfg, separator, quality, device, mixture_consistency)
    out_dir = os.path.abspath(out_dir)
    if not os.path.isfile(mix):
        raise FileNotFoundError(f"no such file: {mix}")

    ffmpeg = ff.find_ffmpeg()
    mix_title = separate.read_tags(ff.probe(ffmpeg, mix))["title"]
    stems = os.path.abspath(stems)
    base = (os.path.basename(stems)[:-len(".stem.mp4")] if local.is_stem_file(stems)
            else os.path.basename(stems))
    work = os.path.join(out_dir, f"{safe(base)} - extended")

    cover = None
    input_prov = None
    try:
        is_file = local.is_stem_file(stems)
        if is_file:
            given = local.from_stem_file(stems, work, ffmpeg)
            cover = separate._extract_cover(ffmpeg, stems, ff.probe(ffmpeg, stems), work)
            given.cover = cover
            unpacked = [s.path for s in given.stems]
        else:
            given = _four_stems(local.from_folder(stems), stems)
            unpacked = []

        if prov_mode != "none":
            input_prov = check_stem_provenance(
                stems, prov_mode, cfg,
                stems=None if is_file else given.stems,
                master=None if is_file else given.master,
                ffmpeg=ffmpeg,
            )
            if on_provenance is not None:
                on_provenance(input_prov, prov_mode)

        stem_set = combine.extend(
            given, mix, work, separator=separator, quality=quality,
            mixture_consistency=mixture_consistency, model=model or sep_cfg.get("model"),
            device=device,
            progress=progress, ffmpeg=ffmpeg, session=session,
        )
        report = stem_set.extra["extension"]
        if (len([p for p in report.pieces if p.kind != "silence"]) == 1
                and not report.dropped):
            # Better nothing than a file that is only the stems again
            raise ValueError("the two versions are the same edit, so there is nothing "
                             "to extend")
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise

    if input_prov is not None:
        stem_set.extra["input_provenance"] = input_prov
        stem_set.extra["provenance_mode"] = prov_mode

    # Nothing separated is real stems cut to another edit, which needs no marker of
    # its own beyond the one the stems carried
    marker = None if no_suffix else suffix or (config.title_suffix(
        combine.SOURCE_NAME, combine.title_marker(separator),
        combine.MARK_TITLES_BY_DEFAULT, cfg) if report.separated else None)
    named = title or mix_title or os.path.splitext(os.path.basename(mix))[0]
    stem_set.title = combine.mark_title(named, marker, carry_from=given.title)
    if cfg.get("metadata", {}).get("write_comment", True):
        stem_set.comment = stem_set.describe_source(f"bejeweled {__version__}")

    if fmt == "files":
        return Written(work, stem_set)

    merge = {"Lead": "Other"} if stem_set.get("Lead") else None
    with engine_encode(stem_set, target, merge) as finish_engine:
        out_path = _write_ni(stem_set, out_dir, cfg, merge, codec, palette, analyze)
        if input_prov is not None and should_write_provenance(cfg):
            write_provenance_tag(out_path, input_prov, subject="input", scope=prov_mode)
        engine_stems = finish_engine(out_path)
    written = unpacked + [s.path for s in stem_set.stems] + [cover, stem_set.master]
    for leftover in written:
        if leftover and os.path.exists(leftover):
            os.remove(leftover)
    if not os.listdir(work):
        os.rmdir(work)
    return Written(out_path, stem_set, engine_stems)


def assemble_file(out_dir: str, cfg: dict, *, mix: str | None = None,
                  instrumental: str | None = None, acapella: str | None = None,
                  title: str | None = None, separator: str | None = None, quality: str | None = None,
                  mixture_consistency: bool | None = None,
                  model: str | None = None, device: str | None = None,
                  suffix: str | None = None, no_suffix: bool = False,
                  fmt: str | None = None, codec: str | None = None,
                  palette: str | None = None, engine_library: str | None = None,
                  engine_key: str | None = None, progress=None,
                  analyze: bool | None = None, provenance: str | None = None,
                  on_provenance=None, session=None) -> Written:
    """Build stems from any two or all of a song's mix, instrumental and acapella.

    None of the three is written to. The mix, where there is one, is the mixdown.
    """
    from .sources import combine, separate

    fmt = _format(fmt, cfg)
    prov_mode = combine_provenance_mode(provenance, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    sep_cfg = cfg.get("separate", {})
    separator, quality, device, mixture_consistency = separation_options(
        cfg, separator, quality, device, mixture_consistency)
    out_dir = os.path.abspath(out_dir)
    given = combine.given_parts(mix, instrumental, acapella)
    base = os.path.splitext(os.path.basename(next(iter(given.values()))))[0]
    work = os.path.join(out_dir, f"{safe(combine.plain_title(base))} - stems")

    input_prov: dict | None = None

    def _check_aligned(audio, rate):
        nonlocal input_prov
        input_prov = check_assembly_provenance(audio, rate, prov_mode, given=given)
        if on_provenance is not None and input_prov is not None:
            on_provenance(input_prov, prov_mode)

    stem_set = combine.assemble(
        work, **given, separator=separator, quality=quality,
        mixture_consistency=mixture_consistency, model=model or sep_cfg.get("model"),
        device=device,
        progress=progress,
        on_aligned=_check_aligned if prov_mode != "none" else None,
        session=session,
    )

    if input_prov is not None:
        stem_set.extra["input_provenance"] = input_prov
        stem_set.extra["provenance_mode"] = prov_mode

    if title:
        stem_set.title = title
    marker = None if no_suffix else suffix or config.title_suffix(
        combine.SOURCE_NAME, combine.assembly_marker(given, separator),
        combine.MARK_TITLES_BY_DEFAULT, cfg)
    if marker:
        stem_set.title = mark_title(stem_set.title, marker)
    if cfg.get("metadata", {}).get("write_comment", True):
        stem_set.comment = stem_set.describe_source(f"bejeweled {__version__}")

    if fmt == "files":
        return Written(work, stem_set)

    with engine_encode(stem_set, target, separate.NI_MERGE) as finish_engine:
        out_path = _write_ni(stem_set, out_dir, cfg, separate.NI_MERGE, codec, palette, analyze)
        if input_prov is not None and should_write_provenance(cfg):
            write_provenance_tag(out_path, input_prov, subject="input", scope=prov_mode)
        engine_stems = finish_engine(out_path)
    written = [s.path for s in stem_set.stems] + [stem_set.cover]
    if stem_set.master not in given.values():
        written.append(stem_set.master)
    for leftover in written:
        if leftover and os.path.exists(leftover):
            os.remove(leftover)
    if not os.listdir(work):
        os.rmdir(work)
    return Written(out_path, stem_set, engine_stems)


def migrate(source, target, cfg, **options):
    """Copy Mixxx preparation between verified renders."""
    from .migrate import migrate as run
    return run(source, target, cfg, **options)
