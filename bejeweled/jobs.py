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
from dataclasses import dataclass, field

from pcmusic.stems import Stem, StemSet

from . import __version__, config
from .writers import engine_stem, ni_stem

FORMATS = ("ni-stem", "engine", "files")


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
              analyze: bool | None = None) -> str:
    out_path = os.path.join(out_dir, f"{safe(stem_set.title)}.stem.mp4")
    write_ni(stem_set, out_path, cfg, merge=merge, codec=codec, palette=palette)
    after_write(stem_set, out_path, cfg, analyze)
    return out_path


def write_ni(stem_set: StemSet, out_path: str, cfg: dict, *, merge=None, codec=None,
             palette=None, names=None, find_cover: bool = True) -> str:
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
            )
        finally:
            if found:
                stem_set.cover = None
    return out_path


# --------------------------------------------------------------------------- analyze

# Where bejeweled keeps the grids, sections and lyrics it writes to a file
BEJEWELED_MEAN = "bejeweled"
GRIDS_TAG = "grids"
GRIDS_KEPT = 8
SECTIONS_TAG = "sections"
LYRICS_TAG = "lyrics"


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


def after_write(stem_set: StemSet, out_path: str, cfg: dict, analyze: bool | None) -> None:
    """Analyse a stem file just written, when asked to or the config says to.

    A new file is not in Mixxx's library yet, so only its tags are written, and Mixxx
    reads them when it imports the file.
    """
    if analyze is None:
        analyze = cfg.get("analyze", {}).get("on_write", False)
    if analyze:
        stem_set.extra["analysis"] = analyze_file(out_path, cfg, mixxx=False)


def analyze_file(path: str, cfg: dict, *, grid: bool = True, lyrics: str | None = None,
                 sections: bool = True, audio_sections: bool | None = None,
                 structure_model: str | None = None, mixxx: bool | None = None,
                 mixxx_library: str | None = None, replace_grid: bool = False,
                 replace_cues: bool = False, tempo: float | None = None,
                 phrases: bool = False, device: str | None = None) -> Analyzed:
    """Give an MP4 a beat grid as Serato tags, and with `mixxx` write it and the song's
    section cues into Mixxx's library.

    The grid is Beat This's, fitted to a tempo with changes and following the music
    where it drifts, doubled or halved by `tempo`. Sections come from Apple Music's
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
            found = tracking.analyze(path, device=analyze_device, ffmpeg=ffmpeg)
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
            if "Beat This" in str(e):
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
            from . import structure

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
                        engine_key: str | None = None) -> Written:
    """Give an existing NI stem file its Engine DJ stems.

    The stem file is left where it is and becomes the track Engine plays, so one
    already in the library only gains its stems.
    """
    import tempfile

    from .sources import local

    target = engine_target("engine", cfg, engine_library, engine_key)
    path = os.path.abspath(path)
    with tempfile.TemporaryDirectory(prefix="bejeweled-") as work:
        stem_set = local.from_stem_file(path, work)
        stems = write_engine(stem_set, path, target, None)
    return Written(path, stem_set, stems)


def stem_file_to_files(path: str, out_dir: str | None = None,
                       parent: str | None = None) -> Written:
    """Unpack an existing NI stem file into a folder of its four stems.

    The folder goes beside the stem file, or in `parent`, unless `out_dir` names it,
    under the name a rip gives its own, so `convert` reads it back the same way.
    """
    from .sources import local

    path = os.path.abspath(path)
    base = os.path.basename(path)[:-len(".stem.mp4")]
    out_dir = os.path.abspath(out_dir) if out_dir else os.path.join(
        parent or os.path.dirname(path), f"{base} - stems")
    return Written(out_dir, local.from_stem_file(path, out_dir))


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
                 analyze: bool | None = None) -> Written:
    from .sources import festival

    fmt = _format(fmt, cfg)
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
        return Written(work, stem_set)

    out_path = _write_ni(stem_set, out_dir, cfg, festival.NI_MERGE, codec, palette, analyze)
    stems = target and write_engine(stem_set, out_path, target, festival.NI_MERGE)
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
        title = f"{title} {marker}"
    return os.path.join(os.path.abspath(out_dir), f"{safe(title)}.stem.mp4")


def separate_file(path: str, out_dir: str, cfg: dict, *, separator: str | None = None,
                  layout: str | None = None, model: str | None = None,
                  device: str | None = None, suffix: str | None = None,
                  no_suffix: bool = False, fmt: str | None = None, codec: str | None = None,
                  palette: str | None = None, engine_library: str | None = None,
                  engine_key: str | None = None, progress=None,
                  analyze: bool | None = None) -> Written:
    from . import demucs as dm
    from .sources import separate

    fmt = _format(fmt, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    sep_cfg = cfg.get("separate", {})
    out_dir = os.path.abspath(out_dir)
    base = os.path.splitext(os.path.basename(path))[0]
    work = os.path.join(out_dir, f"{safe(base)} - stems")

    separator = _separator(separator, cfg)
    stem_set = separate.separate(
        path, work, layout=layout, separator=separator,
        model=model or sep_cfg.get("model"),
        device=device or sep_cfg.get("device") or dm.default_device(),
        progress=progress,
    )

    marker = _separate_suffix(cfg, stem_set.extra["layout"], separator, suffix, no_suffix)
    if marker:
        stem_set.title = f"{stem_set.title} {marker}"
    if cfg.get("metadata", {}).get("write_comment", True):
        stem_set.comment = stem_set.describe_source(f"bejeweled {__version__}")

    if fmt == "files":
        return Written(work, stem_set)

    out_path = _write_ni(stem_set, out_dir, cfg, separate.NI_MERGE, codec, palette, analyze)
    stems = target and write_engine(stem_set, out_path, target, separate.NI_MERGE)
    written = [s.path for s in stem_set.stems] + [stem_set.cover]
    if stem_set.master != os.path.abspath(path):
        written.append(stem_set.master)
    for leftover in written:
        if leftover and os.path.exists(leftover):
            os.remove(leftover)
    # An earlier --format files run into the same folder may have left stems this one
    # did not write, such as a RoFormer's Guitar and Piano, which are not ours to delete
    if not os.listdir(work):
        os.rmdir(work)
    return Written(out_path, stem_set, stems)


# --------------------------------------------------------------------------- combine

def graft_file(stems: str, mix: str, out_dir: str, cfg: dict, *, title: str | None = None,
               separator: str | None = None, model: str | None = None,
               device: str | None = None, suffix: str | None = None,
               no_suffix: bool = False, fmt: str | None = None, codec: str | None = None,
               palette: str | None = None, engine_library: str | None = None,
               engine_key: str | None = None, progress=None,
               analyze: bool | None = None) -> Written:
    """Graft the vocal of an explicit mix into real stems of its clean edit.

    `stems` is a stem file or a folder of stems, and is never written to. The mix is
    separated only for its vocal, and only the stretches that differ are used.
    """
    import shutil

    from . import demucs as dm
    from . import ffmpeg as ff
    from .sources import combine, local, separate

    fmt = _format(fmt, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    sep_cfg = cfg.get("separate", {})
    separator = _separator(separator, cfg)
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
    try:
        if local.is_stem_file(stems):
            clean = local.from_stem_file(stems, work, ffmpeg)
            cover = separate._extract_cover(ffmpeg, stems, ff.probe(ffmpeg, stems), work)
            clean.cover = cover
            unpacked = [s.path for s in clean.stems]
        else:
            clean = _four_stems(local.from_folder(stems), stems)
            unpacked = []
        clean.require(combine.GRAFT_STEM)

        donor = separate.separate(
            mix, donor_dir, separator=separator,
            model=model or sep_cfg.get("model"),
            device=device or sep_cfg.get("device") or dm.default_device(),
            progress=progress,
        )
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

    marker = None if no_suffix else suffix or config.title_suffix(
        combine.SOURCE_NAME, combine.title_marker(separator),
        combine.MARK_TITLES_BY_DEFAULT, cfg)
    named = title or mix_title
    stem_set.title = (combine.mark_title(named, marker, carry_from=clean.title) if named
                      else combine.mark_title(clean.title, marker))
    report = stem_set.extra["graft"]
    stem_set.source = (f"{report.stem.lower()} grafted in {len(report.windows)} places "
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
    out_path = _write_ni(stem_set, out_dir, cfg, merge, codec, palette, analyze)
    engine_stems = target and write_engine(stem_set, out_path, target, merge)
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
                separator: str | None = None, model: str | None = None,
                device: str | None = None, suffix: str | None = None,
                no_suffix: bool = False, fmt: str | None = None, codec: str | None = None,
                palette: str | None = None, engine_library: str | None = None,
                engine_key: str | None = None, progress=None,
                analyze: bool | None = None) -> Written:
    """Lay real stems along another version of the song, such as an extended mix.

    `stems` is a stem file or a folder of stems, and is never written to. Only what
    the other version has and the stems do not is separated, and nothing at all when
    it is only shorter.
    """
    import shutil

    from . import demucs as dm
    from . import ffmpeg as ff
    from .sources import combine, local, separate

    fmt = _format(fmt, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    sep_cfg = cfg.get("separate", {})
    separator = _separator(separator, cfg)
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
    try:
        if local.is_stem_file(stems):
            given = local.from_stem_file(stems, work, ffmpeg)
            cover = separate._extract_cover(ffmpeg, stems, ff.probe(ffmpeg, stems), work)
            given.cover = cover
            unpacked = [s.path for s in given.stems]
        else:
            given = _four_stems(local.from_folder(stems), stems)
            unpacked = []
        stem_set = combine.extend(
            given, mix, work, separator=separator,
            model=model or sep_cfg.get("model"),
            device=device or sep_cfg.get("device") or dm.default_device(),
            progress=progress, ffmpeg=ffmpeg,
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
    out_path = _write_ni(stem_set, out_dir, cfg, merge, codec, palette, analyze)
    engine_stems = target and write_engine(stem_set, out_path, target, merge)
    written = unpacked + [s.path for s in stem_set.stems] + [cover, stem_set.master]
    for leftover in written:
        if leftover and os.path.exists(leftover):
            os.remove(leftover)
    if not os.listdir(work):
        os.rmdir(work)
    return Written(out_path, stem_set, engine_stems)


def assemble_file(out_dir: str, cfg: dict, *, mix: str | None = None,
                  instrumental: str | None = None, acapella: str | None = None,
                  title: str | None = None, separator: str | None = None,
                  model: str | None = None, device: str | None = None,
                  suffix: str | None = None, no_suffix: bool = False,
                  fmt: str | None = None, codec: str | None = None,
                  palette: str | None = None, engine_library: str | None = None,
                  engine_key: str | None = None, progress=None,
                  analyze: bool | None = None) -> Written:
    """Build stems from any two or all of a song's mix, instrumental and acapella.

    None of the three is written to. The mix, where there is one, is the mixdown.
    """
    from . import demucs as dm
    from .sources import combine, separate

    fmt = _format(fmt, cfg)
    target = engine_target(fmt, cfg, engine_library, engine_key)
    sep_cfg = cfg.get("separate", {})
    separator = _separator(separator, cfg)
    out_dir = os.path.abspath(out_dir)
    given = combine.given_parts(mix, instrumental, acapella)
    base = os.path.splitext(os.path.basename(next(iter(given.values()))))[0]
    work = os.path.join(out_dir, f"{safe(combine.plain_title(base))} - stems")

    stem_set = combine.assemble(
        work, **given, separator=separator,
        model=model or sep_cfg.get("model"),
        device=device or sep_cfg.get("device") or dm.default_device(),
        progress=progress,
    )

    if title:
        stem_set.title = title
    marker = None if no_suffix else suffix or config.title_suffix(
        combine.SOURCE_NAME, combine.assembly_marker(given, separator),
        combine.MARK_TITLES_BY_DEFAULT, cfg)
    if marker:
        stem_set.title = f"{stem_set.title} {marker}"
    if cfg.get("metadata", {}).get("write_comment", True):
        stem_set.comment = stem_set.describe_source(f"bejeweled {__version__}")

    if fmt == "files":
        return Written(work, stem_set)

    out_path = _write_ni(stem_set, out_dir, cfg, separate.NI_MERGE, codec, palette, analyze)
    engine_stems = target and write_engine(stem_set, out_path, target, separate.NI_MERGE)
    written = [s.path for s in stem_set.stems] + [stem_set.cover]
    if stem_set.master not in given.values():
        written.append(stem_set.master)
    for leftover in written:
        if leftover and os.path.exists(leftover):
            os.remove(leftover)
    if not os.listdir(work):
        os.rmdir(work)
    return Written(out_path, stem_set, engine_stems)
