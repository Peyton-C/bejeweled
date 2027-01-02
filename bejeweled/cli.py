"""Command line entry point."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from pcmusic.stems import NI_SLOTS

from . import __version__, config, fission, jobs, palette as pal
from .demucs import DemucsError
from .ffmpeg import FFmpegError
from .sources.separate import DEFAULT_SEPARATOR, LAYOUTS, SEPARATORS
from .writers import ni_stem


# What a rip is written as. Sources are scoped to their own subcommand because they
# take different arguments; outputs are a flag because every writer takes a StemSet.
FORMATS = jobs.FORMATS

# `files` is what a folder already is, so only a stem file can be converted to it
CONVERT_FORMATS = FORMATS


def _add_output_options(parser, with_format=True):
    """Options shared by anything that produces stems."""
    parser.add_argument("-o", "--out", default=".", help="output directory")
    parser.add_argument("--codec", help="aac, alac, flac, opus or wav")
    parser.add_argument("--palette",
                        help="palette name, or 4 comma-separated hex colours")
    if with_format:
        parser.add_argument("--format", choices=FORMATS, default=None,
                            help="ni-stem (a .stem.mp4), engine (a .stem.mp4 added to an "
                                 "Engine DJ library with its stems) or files (separate stems)")
        parser.add_argument("--engine-library",
                            help="the Engine Library folder, for --format engine")
        parser.add_argument("--engine-key", help="Engine DJ's stems key, as hex")
    _add_analyze_flag(parser)


def _add_mixxx_options(parser):
    parser.add_argument("--no-sections", action="store_true", help="add no section cues")
    parser.add_argument("--no-grid", action="store_true", help="leave the beat grid alone")
    parser.add_argument("files", nargs="+", help=".stem.mp4 files, or other MP4s")
    parser.add_argument("--mixxx-library", help="mixxxdb.sqlite, or the folder holding it")
    parser.add_argument("--replace-grid", action="store_true",
                        help="replace a grid whose BPM is locked in Mixxx's library, which "
                             "is otherwise kept")
    parser.add_argument("--replace-cues", action="store_true",
                        help="replace hotcues 9 to 32 in Mixxx's library that bejeweled did "
                             "not set, which are otherwise kept")


def _add_beat_options(parser):
    parser.add_argument("--beat-model", choices=jobs.BEAT_MODELS,
                        help="beat tracker (default: beat-this, phaseit needs Python 3.12)")
    parser.add_argument("--decoder", choices=jobs.DECODERS,
                        help="PhaseIt tempo, auto (default) or constant for one tempo throughout")
    parser.add_argument("--repair-gaps", action=argparse.BooleanOptionalAction, default=None,
                        help="fill likely missed beats at PhaseIt segment joins (auto only)")


def _add_analyze_flag(parser):
    _add_beat_options(parser)
    parser.add_argument("--analyze", action=argparse.BooleanOptionalAction, default=None,
                        help="give the stem file a beat grid and section cues, see "
                             "`bejeweled analyze` (default: on_write under [analyze])")


def _add_separator_options(parser):
    parser.add_argument("--separator", choices=SEPARATORS,
                        help=f"what separates (default: {DEFAULT_SEPARATOR})")
    parser.add_argument("--quality", choices=fission.QUALITIES,
                        help="Stem Fission quality, fast is Small only "
                             "(default: medium for Small, highest for Large)")
    parser.add_argument("--mixture-consistency", action=argparse.BooleanOptionalAction, default=None,
                        help="share the mix residual equally between Stem Fission Small stems")
    parser.add_argument("--model", help="demucs model, for demucs and the hybrid")
    parser.add_argument("--device", help="Stem Fission or demucs device, ROCm counts as cuda")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bejeweled",
        description="A stem multi-tool for creating, combining, verifying, analysing and styling stems.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- sources: each gets its own group, since they take different arguments ---
    p_fest = sub.add_parser("festival", help="Fortnite Festival")
    fest = p_fest.add_subparsers(dest="action", required=True)

    f_list = fest.add_parser("list", help="list Festival tracks")
    f_list.add_argument("query", nargs="?", help="filter by title or artist")

    f_rip = fest.add_parser("rip", help="rip a track")
    f_rip.add_argument("query", help="track title or artist to match")
    _add_output_options(f_rip)
    f_rip.add_argument("--keys", help="path to Epic's keys.bin")
    f_rip.add_argument("--suffix", help="appended to the title, e.g. '(FN)'")
    f_rip.add_argument("--no-suffix", action="store_true", help="never append a suffix")
    f_rip.add_argument("--no-cover", action="store_true", help="skip cover art")
    f_rip.add_argument("--keep-countin", action="store_true",
                       help="keep Festival's metronome count-in")
    f_rip.add_argument("--provenance", choices=jobs.PROVENANCE_MODES, default=None,
                       help="check ripped stems for source separation: excerpt (80s from "
                            "0:20), full (whole track) or none (default: provenance under "
                            "[festival], or excerpt)")

    p_sep = sub.add_parser("separate", help="split a mixed song into stems")
    p_sep.add_argument("files", nargs="+",
                       help="songs or multichannel renders, or folders of them")
    _add_output_options(p_sep)
    p_sep.add_argument("--layout", choices=list(LAYOUTS),
                       help="channel layout of a multichannel file (default: by channel count)")
    _add_separator_options(p_sep)
    p_sep.add_argument("--suffix", help="appended to the title instead of a marker such as '(RF)'")
    p_sep.add_argument("--no-suffix", action="store_true", help="never append a suffix")

    p_comb = sub.add_parser("combine", help="build stems from more than one version of a song")
    comb = p_comb.add_subparsers(dest="action", required=True)

    c_graft = comb.add_parser("graft", help="put the explicit vocal into real stems of "
                                            "the clean edit")
    c_graft.add_argument("stems", help="a .stem.mp4 or a folder of stems, of the clean edit")
    c_graft.add_argument("mix", help="the explicit release, as an ordinary mixed song")
    _add_output_options(c_graft)
    c_graft.add_argument("--title", help="the title to give the result (default: the "
                                         "mix's title tag, or the stems' title)")
    _add_separator_options(c_graft)
    c_graft.add_argument("--suffix", help="appended to the title instead of a marker "
                                          "such as '(+RF)'")
    c_graft.add_argument("--no-suffix", action="store_true", help="never append a suffix")
    c_graft.add_argument("--provenance", choices=jobs.PROVENANCE_MODES, default=None,
                         help="check input stems for source separation: excerpt (80s from "
                              "0:20), full (whole track) or none (default: provenance under "
                              "[combine], or excerpt)")

    c_ext = comb.add_parser("extend", help="lay real stems along another version of the "
                                           "song, such as an extended mix")
    c_ext.add_argument("stems", help="a .stem.mp4 or a folder of stems")
    c_ext.add_argument("mix", help="the other version, as an ordinary mixed song")
    _add_output_options(c_ext)
    c_ext.add_argument("--title", help="the title to give the result (default: the "
                                       "mix's title tag, or its file name)")
    _add_separator_options(c_ext)
    c_ext.add_argument("--suffix", help="appended to the title instead of a marker "
                                        "such as '(+RF)'")
    c_ext.add_argument("--no-suffix", action="store_true", help="never append a suffix")
    c_ext.add_argument("--provenance", choices=jobs.PROVENANCE_MODES, default=None,
                       help="check input stems for source separation: excerpt (80s from "
                            "0:20), full (whole track) or none (default: provenance under "
                            "[combine], or excerpt)")

    c_asm = comb.add_parser("assemble", help="build stems from a song's mix, instrumental "
                                             "and acapella, any two or all three")
    c_asm.add_argument("--mix", help="the full song")
    c_asm.add_argument("--instrumental", help="the song without its vocal")
    c_asm.add_argument("--acapella", help="the vocal alone")
    _add_output_options(c_asm)
    c_asm.add_argument("--title", help="the title to give the result (default: the "
                                       "title tag of the mix, or of the instrumental)")
    _add_separator_options(c_asm)
    c_asm.add_argument("--suffix", help="appended to the title instead of a marker "
                                        "such as '(RF IN)'")
    c_asm.add_argument("--no-suffix", action="store_true", help="never append a suffix")
    c_asm.add_argument("--provenance", choices=jobs.PROVENANCE_MODES, default=None,
                       help="check input instrumental and acapella for source separation: "
                            "excerpt (80s from 0:20), full (whole track) or none (default: "
                            "provenance under [combine], or excerpt)")

    # --- verbs that act on stem files, whatever produced them ---
    p_conv = sub.add_parser("convert", help="build a stem file from a folder of stems, or "
                                            "Engine DJ stems or separate stems from a "
                                            "stem file")
    p_conv.add_argument("inputs", nargs="+", metavar="input",
                        help="folders of stems, or .stem.mp4 files")
    p_conv.add_argument("-o", "--out", help="output .stem.mp4 path for one folder, or "
                                            "the stems folder for one .stem.mp4; for "
                                            "several, the folder they all go in")
    p_conv.add_argument("--format", choices=CONVERT_FORMATS, default=None,
                        help="ni-stem, engine to add it to an Engine DJ library with its "
                             "stems, or files to unpack a .stem.mp4 into separate stems "
                             "(default: engine for a .stem.mp4)")
    p_conv.add_argument("--engine-library",
                        help="the Engine Library folder, for --format engine")
    p_conv.add_argument("--engine-key", help="Engine DJ's stems key, as hex")
    p_conv.add_argument("--codec", help="aac, alac, flac, opus or wav")
    p_conv.add_argument("-j", "--jobs", type=int,
                        help="how many inputs to convert at once (default: one per core)")
    p_conv.add_argument("--palette", help="palette name, or 4 comma-separated hex colours")
    p_conv.add_argument("--slots", help="what a folder's four stems are, in order, when "
                                        "they are not drums, bass, other and vocals, "
                                        "e.g. Drums,Music,Sax,Vocals")
    p_conv.add_argument("--assign", action="append", metavar="NAME=SLOT",
                        help="put a folder's file in a slot, or skip it, overriding "
                             "what its name says; NAME may be a glob, e.g. 'BGV*=Vocals'. "
                             "Repeat for more")
    p_conv.add_argument("--title", help="the title, for one folder (default: the "
                                        "folder's name)")
    p_conv.add_argument("--artist", help="the artist, for every folder given")
    p_conv.add_argument("--album", help="the album, for every folder given; with "
                                        "--artist its cover is used for them all")
    cover = p_conv.add_mutually_exclusive_group()
    cover.add_argument("--cover", metavar="IMAGE",
                       help="cover art for a folder, instead of looking it up")
    cover.add_argument("--no-cover", action="store_true",
                       help="do not look up cover art for a folder")
    p_conv.add_argument("--suffix", help="appended to the title, e.g. '(ENGINE)'")
    p_conv.add_argument("--no-suffix", action="store_true", help="never append a suffix")
    p_conv.add_argument("--provenance", choices=jobs.PROVENANCE_MODES, default=None,
                        help="check stems for source separation: excerpt (80s from 0:20), "
                             "full (whole track) or none (default: provenance under "
                             "[local], or none)")

    _add_analyze_flag(p_conv)

    p_an = sub.add_parser("analyze", help="give stem files a beat grid and section cues "
                                          "that Mixxx reads")
    _add_beat_options(p_an)
    p_an.add_argument("--lyrics", metavar="JSON",
                      help="Apple Music lyrics saved by OutOfTheWoods, for one file "
                           "(default: the match in the folder under [lyrics])")
    p_an.add_argument("--audio-sections", action=argparse.BooleanOptionalAction, default=None,
                      help="detect sections from the stem audio with allin1 instead of "
                           "Apple Music lyrics, or --no-audio-sections to skip the fallback "
                           "when lyrics are missing")
    p_an.add_argument("--phrases", action="store_true",
                      help="a cue for every block of lines Apple times, Verse 1a, Verse 1b, "
                           "rather than one for each section")
    count = p_an.add_mutually_exclusive_group()
    count.add_argument("--double", action="store_const", dest="tempo", const=2,
                       help="count the grid at double the tempo the tracker hears, such as "
                            "half-time hip-hop")
    count.add_argument("--half", action="store_const", dest="tempo", const=0.5,
                       help="count the grid at half the tempo the tracker hears")
    p_an.add_argument("--mixxx", action=argparse.BooleanOptionalAction, default=None,
                      help="also write the grid, and section cues on hotcues 9 to 32, to "
                           "Mixxx's library, for tracks already in it (default: write "
                           "under [mixxx])")
    _add_mixxx_options(p_an)
    p_import = sub.add_parser("import", help="copy embedded grids and sections into Mixxx",
                              description="Restore embedded grids and section cues without analysis. "
                                          "Add the tracks to Mixxx first, then quit Mixxx.")
    _add_mixxx_options(p_import)

    mig = sub.add_parser("migrate", help="copy Mixxx cues and grids between renders")
    mig.add_argument("source", help="original track or folder of .stem.mp4 files")
    mig.add_argument("target", help="new track or matching folder, already imported in Mixxx")
    mig.add_argument("--mixxx-library", help="mixxxdb.sqlite or its folder")
    mig.add_argument("--dry-run", action="store_true", help="check matches without writing")
    mig.add_argument("--no-cues", action="store_true", help="copy only the grid")
    mig.add_argument("--no-grid", action="store_true", help="copy only cues and loops")
    mig.add_argument("--replace-cues", action="store_true", help="replace occupied cue slots")
    mig.add_argument("--replace-grid", action="store_true", help="replace an existing or locked grid")

    p_det = sub.add_parser("detect", help="check whether stems come from source separation")
    p_det.add_argument("files", nargs="+", metavar="file",
                       help="a .stem.mp4, a single stem with --reference, or two loose stems")
    p_det.add_argument("-r", "--reference", action="append", metavar="MIX",
                       help="reference mix to score against; repeat to score multiple "
                            "references separately (e.g. stereo and Atmos)")
    p_det.add_argument("--streams", metavar="A,B",
                       help="two audio stream indices in one muxed container, e.g. 1,2")
    p_det.add_argument("--mix-stream", type=int, metavar="N",
                       help="mix audio stream index in the same container, for --streams")
    p_det.add_argument("--start", type=float, metavar="SECONDS",
                       help="start of the excerpt to analyse, in seconds")
    p_det.add_argument("--duration", type=float, metavar="SECONDS",
                       help="length of the excerpt to analyse, in seconds")
    p_det.add_argument("--json", action="store_true",
                       help="print the raw pcmusic.provenance JSON report")
    p_det.add_argument("--write", action="store_true",
                       help="store the provenance summary in the MP4 file's "
                            "bejeweled:provenance tag (off by default)")

    p_color = sub.add_parser("recolor", help="restyle existing stem files in place")
    p_color.add_argument("files", nargs="+")
    p_color.add_argument("--palette", required=True,
                         help="palette name, or 4 comma-separated hex colours")

    p_pal = sub.add_parser("palette", help="inspect palettes and their contrast")
    p_pal.add_argument("name", nargs="?", help="palette to measure (default: all)")
    p_pal.add_argument("--background", help="background colour to measure against")

    p_info = sub.add_parser("info", help="show a stem file's metadata")
    p_info.add_argument("files", nargs="+")

    p_cfg = sub.add_parser("config", help="show or create the config file")
    p_cfg.add_argument("--init", action="store_true", help="write a starting config")
    p_cfg.add_argument("--force", action="store_true", help="overwrite an existing one")

    p_mcp = sub.add_parser("mcp", help="run as an MCP server for an agent")
    p_mcp.add_argument("-o", "--out", help="where stem files go (default: ~/Music/bejeweled)")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "festival":
        handler = {"rip": _rip, "list": _list}[args.action]
    elif args.command == "combine":
        handler = {"graft": _graft, "extend": _extend, "assemble": _assemble}[args.action]
    else:
        handler = {
            "separate": _separate, "convert": _convert, "analyze": _analyze, "detect": _detect,
            "migrate": _migrate, "import": _import_tags,
            "recolor": _recolor, "palette": _palette, "info": _info, "config": _config, "mcp": _mcp,
        }[args.command]

    try:
        return handler(args)
    except (FFmpegError, DemucsError, ValueError, RuntimeError, FileNotFoundError) as e:
        # Lead with a newline so the message is not swallowed by a \r progress line
        print(f"\nerror: {e}", file=sys.stderr)
        return 1


def _colors(args, cfg):
    """Command line palette wins over the configured one."""
    return jobs.colors(getattr(args, "palette", None), cfg)


def _source_suffix(source, cfg):
    """The title marker a source asks for, as the config may have overridden it."""
    return config.title_suffix(
        source.SOURCE_NAME, source.TITLE_MARKER, source.MARK_TITLES_BY_DEFAULT, cfg
    )


def _rip(args) -> int:
    from .sources import festival

    cfg = jobs.analysis_config(config.load(), vars(args))
    tracks = festival.catalog()
    track = festival.find(args.query, tracks)
    print(f"{track['artist']} - {track['title']}")

    last = [-1]

    def progress(done, total):
        if not total:
            return
        percent = done * 100 // total
        if percent != last[0]:
            last[0] = percent
            print(f"\r  downloading {percent}%", end="", flush=True)

    written = jobs.rip_festival(
        track, args.out, cfg, keys=args.keys, suffix=args.suffix, no_suffix=args.no_suffix,
        cover=not args.no_cover, trim_countin=not args.keep_countin, fmt=args.format,
        codec=args.codec, palette=args.palette, engine_library=args.engine_library,
        engine_key=args.engine_key, progress=progress, analyze=args.analyze,
        provenance=args.provenance,
    )
    print()

    detected = written.stem_set.extra.get("countin")
    if detected:
        notes = []
        if detected.kept_pickup:
            notes.append("backed off to keep a pickup")
        if detected.muted:
            notes.append(f"silenced {detected.muted:.3f}s of clicks")
        note = f" ({', '.join(notes)})" if notes else ""
        print(f"  trimmed {detected.beats}-beat count-in "
              f"at {detected.trim_at:.3f}s{note}")
    elif not args.keep_countin:
        print("  no count-in detected, nothing trimmed")

    _report(written)
    return 0


def _report(written, wrote_track=True) -> None:
    if os.path.isdir(written.path):
        print(f"wrote {len(written.stem_set.stems)} stems to {written.path}")
    elif wrote_track:
        print(f"wrote {written.path}")
    _report_multitrack(written.stem_set)
    if written.stem_set.extra.get("analysis"):
        _report_analysis(written.stem_set.extra["analysis"])
    if written.stem_set.extra.get("provenance"):
        _report_rip_provenance(written.stem_set.extra["provenance"],
                               written.stem_set.extra.get("provenance_mode"))
    if written.engine_stems:
        print(f"wrote {written.engine_stems}")


def _report_multitrack(stem_set) -> None:
    """Which file went where, so a name read wrongly can be put right with --assign."""
    slots = stem_set.extra.get("slots")
    if not slots:
        return
    labels = stem_set.extra.get("slot_names") or {}
    unsorted = set(stem_set.extra.get("unsorted", ()))
    for slot in NI_SLOTS:
        members = [f"{name}?" if name in unsorted else name
                   for name, into in slots.items() if into == slot]
        print(f"  {labels.get(slot, slot):<8} {', '.join(members) or '-'}")
    for name, why in stem_set.extra.get("skipped", {}).items():
        print(f"  left out {name}, {why}")
    if unsorted:
        print("  ? names nothing bejeweled recognises, so went in Other")


def _separate(args) -> int:
    from .sources import local

    files = []
    for target in args.files:
        if os.path.isdir(target):
            # One level only, so pointing at a library root does not quietly queue
            # every album in it
            files += sorted(
                os.path.join(target, name) for name in os.listdir(target)
                if not name.startswith(".")
                and os.path.splitext(name)[1].lower() in local.AUDIO_EXTENSIONS
            )
        else:
            files.append(target)
    if not files:
        raise ValueError(f"no audio files in {', '.join(args.files)}")

    cfg = jobs.analysis_config(config.load(), vars(args))
    if len(files) == 1:
        return _separate_one(files[0], args, cfg)

    # A batch keeps one separator worker warm and overlaps CPU encoding with the next
    # separation, carrying on past a bad file rather than losing the rest of the run
    import threading

    print_lock = threading.Lock()
    progress_open = [False]

    def _clear_progress() -> None:
        if progress_open[0]:
            print()
            progress_open[0] = False

    def on_start(number, total, path):
        with print_lock:
            _clear_progress()
            print(f"[{number}/{total}] {os.path.basename(path)}", flush=True)

    def progress_factory(number, total, path):
        last = [None]

        def progress(done, span, stage="separating"):
            if not span:
                return
            percent = done * 100 // span
            if (stage, percent) != last[0]:
                with print_lock:
                    if last[0] and last[0][0] != stage:
                        print()
                    last[0] = (stage, percent)
                    print(f"\r  {stage} {percent}%", end="", flush=True)
                    progress_open[0] = True

        return progress

    def on_done(number, total, path, written):
        with print_lock:
            _clear_progress()
            layout = written.stem_set.extra["layout"]
            groups = written.stem_set.extra["groups"]
            if layout not in ("mono", "stereo"):
                noun = "group" if len(groups) == 1 else "groups"
                print(f"  read as {layout}, separated in {len(groups)} {noun}: {', '.join(groups)}")
            _report(written)

    failed = []

    def on_error(number, total, path, exc):
        with print_lock:
            _clear_progress()
            print(f"  error ({os.path.basename(path)}): {exc}", file=sys.stderr)
            failed.append(path)

    jobs.separate_batch(
        files, args.out, cfg, separator=args.separator, layout=args.layout,
        model=args.model, device=args.device, quality=args.quality,
        mixture_consistency=args.mixture_consistency,
        suffix=args.suffix, no_suffix=args.no_suffix,
        fmt=args.format, codec=args.codec, palette=args.palette,
        engine_library=args.engine_library, engine_key=args.engine_key,
        analyze=args.analyze, on_start=on_start, on_done=on_done, on_error=on_error,
        progress_factory=progress_factory,
    )
    with print_lock:
        _clear_progress()
    if failed:
        print(f"\n{len(failed)} of {len(files)} failed:", file=sys.stderr)
        for path in failed:
            print(f"  {path}", file=sys.stderr)
        return 1
    return 0


def _stages():
    """A progress callback that prints each stage of a separation on its own line."""
    last = [None]

    def progress(done, total, stage="separating"):
        if not total:
            return
        percent = done * 100 // total
        if (stage, percent) != last[0]:
            if last[0] and last[0][0] != stage:
                print()
            last[0] = (stage, percent)
            print(f"\r  {stage} {percent}%", end="", flush=True)

    return progress


def _separate_one(path, args, cfg) -> int:
    progress = _stages()
    written = jobs.separate_file(
        path, args.out, cfg, separator=args.separator, layout=args.layout,
        model=args.model, device=args.device, quality=args.quality,
        mixture_consistency=args.mixture_consistency,
        suffix=args.suffix, no_suffix=args.no_suffix,
        fmt=args.format, codec=args.codec, palette=args.palette,
        engine_library=args.engine_library, engine_key=args.engine_key, progress=progress,
        analyze=args.analyze,
    )
    print()

    layout = written.stem_set.extra["layout"]
    groups = written.stem_set.extra["groups"]
    if layout not in ("mono", "stereo"):
        noun = "group" if len(groups) == 1 else "groups"
        print(f"  read as {layout}, separated in {len(groups)} {noun}: {', '.join(groups)}")

    _report(written)
    return 0


def _clock(seconds: float) -> str:
    tenths = round(seconds * 10)
    minutes, rem = divmod(tenths, 600)
    return f"{minutes}:{rem / 10:04.1f}"


def _graft(args) -> int:
    cfg = jobs.analysis_config(config.load(), vars(args))
    progress = _stages()
    written = jobs.graft_file(
        args.stems, args.mix, args.out, cfg, title=args.title, separator=args.separator,
        model=args.model, device=args.device, quality=args.quality,
        mixture_consistency=args.mixture_consistency,
        suffix=args.suffix, no_suffix=args.no_suffix,
        fmt=args.format, codec=args.codec, palette=args.palette,
        engine_library=args.engine_library, engine_key=args.engine_key, progress=progress,
        analyze=args.analyze, provenance=args.provenance,
        on_provenance=_report_input_provenance,
    )
    print()

    report = written.stem_set.extra["graft"]
    print(f"  grafted {report.places}, {report.seconds:.1f}s of "
          f"{report.stem.lower()}: {' '.join(_clock(w.start) for w in report.windows)}")
    if report.only_clean:
        # Printed because nothing was done there, and it may be an edit worth checking
        print(f"  left alone, only in the stems: "
              f"{' '.join(_clock(w.start) for w in report.only_clean)}")

    _report(written)
    return 0


def _extend(args) -> int:
    cfg = jobs.analysis_config(config.load(), vars(args))
    written = jobs.extend_file(
        args.stems, args.mix, args.out, cfg, title=args.title, separator=args.separator,
        model=args.model, device=args.device, quality=args.quality,
        mixture_consistency=args.mixture_consistency,
        suffix=args.suffix, no_suffix=args.no_suffix,
        fmt=args.format, codec=args.codec, palette=args.palette,
        engine_library=args.engine_library, engine_key=args.engine_key, progress=_stages(),
        analyze=args.analyze, provenance=args.provenance,
        on_provenance=_report_input_provenance,
    )
    print()

    report = written.stem_set.extra["extension"]
    print("  " + ", ".join(f"{p.kind} {_clock(p.start)}-{_clock(p.end)}"
                           for p in report.pieces))
    if report.dropped:
        # Printed because the stems had it and the file does not
        print(f"  only in the stems, left out: "
              f"{' '.join(f'{_clock(w.start)}-{_clock(w.end)}' for w in report.dropped)}")
    if report.separated:
        print(f"  seams on a {report.bpm:.1f} BPM grid" if report.bpm
              else "  no steady beat found, seams where the versions part")

    _report(written)
    return 0


def _assemble(args) -> int:
    cfg = jobs.analysis_config(config.load(), vars(args))
    written = jobs.assemble_file(
        args.out, cfg, mix=args.mix, instrumental=args.instrumental, acapella=args.acapella,
        title=args.title, separator=args.separator, model=args.model, device=args.device, quality=args.quality,
        mixture_consistency=args.mixture_consistency,
        suffix=args.suffix, no_suffix=args.no_suffix, fmt=args.format, codec=args.codec,
        palette=args.palette, engine_library=args.engine_library,
        engine_key=args.engine_key, progress=_stages(), analyze=args.analyze,
        provenance=args.provenance, on_provenance=_report_input_provenance,
    )
    print()

    report = written.stem_set.extra["assembly"]
    if "mix" not in report.parts:
        # Printed because it is an assumption, and a wrong one is heard at once
        print("  no mix to line the parts up against, taken as starting together")
    for part, offset in report.offsets.items():
        if abs(offset) >= 0.0005:
            print(f"  {part} starts {abs(offset):.3f}s {'later' if offset > 0 else 'earlier'} "
                  f"than the mix, lined up")
    if report.vocals == "acapella":
        print("  vocals: the acapella")
    elif report.vocals == "null":
        print(f"  vocals: the mix less the instrumental, which nulled by {report.null_db:.0f} dB")
    else:
        print(f"  vocals: separated from the mix less the instrumental, which nulled "
              f"by only {report.null_db:.0f} dB")
    others = {"instrumental": "the instrumental", "remainder": "the mix less the acapella",
              "mix": "the mix, which the acapella would not come out of"}
    print(f"  the rest: separated from {others[report.separated[0]]}")

    _report(written)
    return 0


def _list(args) -> int:
    from .sources import festival

    for track in festival.catalog():
        line = f"{track['artist']} - {track['title']}"
        if not args.query or args.query.lower() in line.lower():
            print(line)
    return 0


def _convert(args) -> int:
    if args.out and len(args.inputs) > 1:
        if os.path.exists(args.out) and not os.path.isdir(args.out):
            raise ValueError(f"-o takes a folder for several inputs, and {args.out} is a file")
        os.makedirs(args.out, exist_ok=True)
    if args.title and len(args.inputs) > 1:
        raise ValueError("--title names one song, so it takes one input")
    if args.jobs is not None and args.jobs < 1:
        raise ValueError("--jobs is at least 1")
    if args.cover and not os.path.isfile(args.cover):
        raise FileNotFoundError(f"no cover image at {args.cover}")

    cfg = jobs.analysis_config(config.load(), vars(args))
    jobs.convert_provenance_mode(args.provenance, cfg)
    with tempfile.TemporaryDirectory(prefix="bejeweled-cover-") as work:
        args.cover = args.cover or _album_cover(args, cfg, work)
        return _convert_all(args, cfg)


def _album_cover(args, cfg, work):
    """The album's cover, looked up once so every song of it shares one."""
    if (not args.album or not args.artist or args.no_cover
            or not cfg.get("metadata", {}).get("find_cover", True)):
        return None
    from . import artwork

    found = artwork.find_album(args.artist, args.album, work)
    if not found:
        print(f"no cover found for {args.album}, looking one up for each song")
    return found


def _convert_all(args, cfg) -> int:
    if len(args.inputs) == 1:
        _report(*_convert_one(args.inputs[0], args, cfg))
        return 0

    from concurrent.futures import ThreadPoolExecutor, as_completed

    # The work is FFmpeg's and its AAC encoder keeps to one core, so a core each.
    # Eight side by side finished in 14 s where one took 11.
    workers = min(args.jobs or os.cpu_count() or 1, len(args.inputs))
    # As with separate, a batch carries on past a bad one
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(_convert_one, target, args, cfg, parallel_ni=workers <= 2): target
                   for target in args.inputs}
        try:
            for number, done in enumerate(as_completed(running), 1):
                target = running[done]
                print(f"[{number}/{len(args.inputs)}] {os.path.basename(os.path.normpath(target))}")
                try:
                    _report(*done.result())
                except (FFmpegError, ValueError, RuntimeError, FileNotFoundError) as e:
                    print(f"  error: {e}", file=sys.stderr)
                    failed.append(target)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    if failed:
        print(f"\n{len(failed)} of {len(args.inputs)} failed:", file=sys.stderr)
        for target in sorted(failed, key=args.inputs.index):
            print(f"  {target}", file=sys.stderr)
        return 1
    return 0


def _slots(spec: str | None):
    """The four slot names --slots gives, or None."""
    if not spec:
        return None
    names = [name.strip() for name in spec.split(",")]
    if len(names) != len(NI_SLOTS) or not all(names):
        raise ValueError(f"--slots takes {len(NI_SLOTS)} names, such as Drums,Music,Sax,Vocals")
    if len({name.lower() for name in names}) != len(names):
        raise ValueError("--slots names each slot once")
    return names


def _assignments(specs):
    """The (name, slot) pairs --assign gives."""
    pairs = []
    for spec in specs or ():
        name, sep, slot = spec.rpartition("=")
        if not sep or not name.strip() or not slot.strip():
            raise ValueError(f"--assign takes NAME=SLOT, such as 'Loops=Drums', not {spec!r}")
        pairs.append((name.strip(), slot.strip()))
    return pairs


def _convert_one(target, args, cfg, *, parallel_ni: bool = True):
    """Convert one input, returning what was written and whether the track itself was."""
    from .sources import local

    names = _slots(args.slots)
    assign = _assignments(args.assign)
    if local.is_stem_file(target):
        for flag, given in (("--slots", names), ("--assign", assign),
                            ("--title", args.title), ("--artist", args.artist),
                            ("--album", args.album), ("--cover", args.cover)):
            if given:
                raise ValueError(f"{flag} is for a folder of stems, and "
                                 f"{os.path.basename(target)} is a stem file")
        if args.format == "ni-stem":
            raise ValueError(f"{os.path.basename(target)} is already a stem file")
        if args.format == "files":
            if len(args.inputs) > 1:
                return jobs.stem_file_to_files(
                    target, parent=args.out, cfg=cfg, provenance=args.provenance), True
            return jobs.stem_file_to_files(
                target, args.out, cfg=cfg, provenance=args.provenance), True
        return jobs.stem_file_to_engine(target, cfg, engine_library=args.engine_library,
                                        engine_key=args.engine_key,
                                        provenance=args.provenance), False

    if args.format == "files":
        raise ValueError(f"{target} is already a folder of stems")
    prov_mode = jobs.convert_provenance_mode(args.provenance, cfg)
    fmt = args.format or cfg.get("output", {}).get("format")
    engine = jobs.engine_target(fmt if fmt == "engine" else "ni-stem", cfg,
                                args.engine_library, args.engine_key)
    stem_set = local.from_folder(target, title=args.title, artist=args.artist, names=names,
                                 assign=assign)
    if args.album:
        stem_set.album = args.album
    if args.cover:
        stem_set.cover = args.cover
    slots = stem_set.extra.get("slots")
    if names and not slots:
        missing = [name for name in names if not stem_set.get(name)]
        unnamed = [name for name in stem_set.names() if name not in names]
        if missing or unnamed:
            raise ValueError(f"{target} has {', '.join(stem_set.names())}, and --slots "
                             f"names {', '.join(names)}")

    suffix = None if args.no_suffix else (args.suffix or _source_suffix(local, cfg))
    if suffix:
        stem_set.title = f"{stem_set.title} {suffix}"
    if cfg.get("metadata", {}).get("write_comment", True):
        stem_set.comment = stem_set.describe_source(f"bejeweled {__version__}")

    out_path = os.path.join(
        os.path.dirname(os.path.normpath(target)) or ".",
        f"{jobs.safe(stem_set.title)}.stem.mp4",
    )
    if args.out and os.path.isdir(args.out):
        out_path = os.path.join(args.out, os.path.basename(out_path))
    elif args.out:
        out_path = args.out
    if slots:
        merge = slots
    elif names:
        # Each named stem to the slot in its position, whatever that slot is called
        merge = dict(zip(names, NI_SLOTS))
    else:
        merge = {"Lead": "Other"} if stem_set.get("Lead") else None
    with jobs.engine_encode(stem_set, engine, merge) as finish_engine:
        jobs.write_ni(stem_set, out_path, cfg, merge=merge, codec=args.codec,
                      palette=args.palette, names=names, find_cover=not args.no_cover,
                      parallel=parallel_ni)
        jobs.after_write(stem_set, out_path, cfg, args.analyze)
        if prov_mode != "none":
            prov = jobs.check_stem_provenance(out_path, prov_mode, cfg)
            stem_set.extra["provenance"] = prov
            stem_set.extra["provenance_mode"] = prov_mode
            if prov is not None and jobs.should_write_provenance(cfg):
                jobs.write_provenance_tag(out_path, prov, subject="stems", scope=prov_mode)
        stems = finish_engine(out_path)
    return jobs.Written(out_path, stem_set, stems), True


def _migrate(args):
    results, backup = jobs.migrate(
        args.source, args.target, config.load(), database=args.mixxx_library,
        dry_run=args.dry_run, cues=not args.no_cues, grid=not args.no_grid,
        replace_cues=args.replace_cues, replace_grid=args.replace_grid)
    if backup:
        print(f"backup {backup}")
    action = "would copy" if args.dry_run else "copied"
    for row in results:
        if row.error:
            print(f"skipped {row.source}: {row.error}", file=sys.stderr)
        else:
            grid = {"none": "no grid to copy" if not args.no_grid else "grid disabled",
                    "copy": f"{action} grid", "kept": "kept grid"}[row.grid]
            print(f"{row.source.name} -> {row.target.name} ({row.offset:+.6f}s), "
                  f"{action} {row.cues} cues, kept {row.kept}, {grid}")
    skipped = sum(bool(row.error) for row in results)
    if len(results) > 1:
        print(f"{len(results)} tracks, {skipped} skipped")
    return int(bool(skipped))


def _import_tags(args) -> int:
    cfg = config.load()
    failed = 0
    for number, path in enumerate(args.files, 1):
        if len(args.files) > 1:
            print(f"[{number}/{len(args.files)}] {os.path.basename(path)}")
        try:
            result = jobs.import_file(
                path, cfg, grid=not args.no_grid, sections=not args.no_sections,
                mixxx_library=args.mixxx_library, replace_grid=args.replace_grid,
                replace_cues=args.replace_cues)
        except (FFmpegError, ValueError, OSError) as exc:
            print(f"  {path}: {exc}", file=sys.stderr)
            failed += 1
            continue
        _report_mixxx(result.mixxx)
        if result.left_out:
            print(f"  left out {', '.join(result.left_out)}")
    return int(bool(failed))


def _analyze(args) -> int:
    if args.lyrics and len(args.files) > 1:
        raise ValueError("--lyrics is one song's, so it takes one file")
    if args.no_grid and args.no_sections:
        raise ValueError("--no-grid and --no-sections leave nothing to do")
    if args.no_grid and any(v is not None for v in (args.beat_model, args.decoder, args.repair_gaps)):
        raise ValueError("beat options cannot be used with --no-grid")
    if args.no_grid and args.tempo:
        raise ValueError("--double and --half change the grid, which --no-grid leaves alone")
    if args.no_sections and args.audio_sections is True:
        raise ValueError("--audio-sections adds sections, which --no-sections leaves alone")
    if args.lyrics and args.audio_sections is True:
        raise ValueError("--lyrics and --audio-sections pick two sources for sections")
    from pcmusic.mixxx import MixxxError

    cfg = config.load()
    failed = []
    for number, path in enumerate(args.files, 1):
        if len(args.files) > 1:
            print(f"[{number}/{len(args.files)}] {os.path.basename(path)}")
        try:
            result = jobs.analyze_file(
                path, cfg, grid=not args.no_grid, lyrics=args.lyrics,
                beat_model=args.beat_model, decoder=args.decoder, repair_gaps=args.repair_gaps,
                sections=not args.no_sections, audio_sections=args.audio_sections,
                mixxx=args.mixxx, mixxx_library=args.mixxx_library,
                replace_grid=args.replace_grid, replace_cues=args.replace_cues,
                tempo=args.tempo, phrases=args.phrases)
        except MixxxError:
            # Mixxx open or library missing, which every file after would meet too
            raise
        except (FFmpegError, ValueError, RuntimeError, FileNotFoundError) as e:
            if len(args.files) == 1 or any(name in str(e) for name in ("Beat This", "PhaseIt", "PyTorch")):
                raise
            print(f"  error: {e}", file=sys.stderr)
            failed.append(path)
            continue
        _report_analysis(result, sections=not args.no_sections)
    if failed:
        print(f"\n{len(failed)} of {len(args.files)} failed:", file=sys.stderr)
        for path in failed:
            print(f"  {path}", file=sys.stderr)
        return 1
    return 0


def _report_analysis(result, sections: bool = True) -> None:
    grid = result.grid
    if grid is not None:
        line = f"  grid {grid.bpm:.2f} BPM from {grid.beat_zero:.3f}s"
        if result.grid_source != "mix":
            line += f", from the {result.grid_source}"
        if grid.changes:
            line += ", then " + ", ".join(f"{c['bpm']:.2f} at {_clock(c['time'])}"
                                         for c in grid.changes)
        print(line)
        for stretch in result.drift:
            start, end = stretch["seconds"]
            first, last = stretch["bpm"]
            print(f"  follows the music {_clock(start)}-{_clock(end)}, {first:.1f} to {last:.1f} BPM")
        if not result.downbeat_found:
            print("  no downbeat heard, check bar one")
        if grid.beats_per_bar != 4:
            # Mixxx counts every bar as four beats
            print(f"  {grid.beats_per_bar} beats to the bar, Mixxx will draw bars of four")
        for begin, end in result.off_grid:
            print(f"  off the grid {_clock(begin)}-{_clock(end)}")
    elif result.grid_error:
        print(f"  no grid: {result.grid_error}")
    if not sections:
        return _report_mixxx(result.mixxx)
    if result.cues:
        if result.lyrics_error and result.sections_source == "audio":
            print(f"  skipped lyrics ({result.lyrics_error}), using audio")
        origin = " (from audio)" if result.sections_source == "audio" else ""
        print("  " + ", ".join(f"{cue.label or '?'} {_clock(cue.start)}" for cue in result.cues)
              + origin)
        if result.left_out:
            print(f"  past hotcue 32, left out: {', '.join(result.left_out)}")
        if result.mixxx is None:
            print("  sections go into Mixxx's library, on hotcues 9 to 32, with --mixxx")
    elif result.lyrics_error:
        print(f"  no sections: {result.lyrics_error}")
    elif result.sections_error:
        print(f"  no sections: {result.sections_error}")
    elif not result.lyrics and result.sections_source is None:
        print("  no sections, no lyrics found for it")
    else:
        print("  no sections, the lyrics have none" if result.sections_source == "lyrics"
              else "  no sections found in the audio")
    _report_mixxx(result.mixxx)


def _report_mixxx(done) -> None:
    if done is not None:
        if not done["in_library"]:
            print("  not in Mixxx's library, it reads the tags when it imports the file")
        else:
            if done["grid"]:
                print("  wrote the grid to Mixxx's library")
            elif done["locked"]:
                print("  kept the grid the track has in Mixxx, its BPM is locked, pass "
                      "--replace-grid to replace it")
            if done["cues"]:
                noun = "cue" if done["cues"] == 1 else "cues"
                print(f"  wrote {done['cues']} section {noun} to Mixxx's library, from hotcue 9")
                if done["moved"]:
                    print(f"  took {done['moved']} section cues an earlier version put on 1 to 8 off them")
            elif done["kept_cues"]:
                print(f"  kept the {done['kept_cues']} hotcues the track has on 9 to 32 in "
                      "Mixxx, pass --replace-cues to replace them")


def _stream_pair(spec: str | None) -> tuple[int, int] | None:
    """Two distinct non-negative stream indices from `--streams A,B`, or None."""
    if spec is None:
        return None
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise ValueError("--streams takes two audio stream indices, such as 1,2")
    try:
        a, b = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError("--streams takes two integer stream indices, such as 1,2") from None
    if a < 0 or b < 0 or a == b:
        raise ValueError("--streams takes two distinct non-negative stream indices")
    return (a, b)


def _signed(val: float | None) -> str:
    return "n/a" if val is None else f"{val:+.3f}"


def _format_alignment(al: dict) -> str:
    parts = []
    if al.get("coherence") is not None:
        coh = f"coherence {al['coherence']:.2f}"
        if al.get("coherence_ratio") is not None:
            coh += f" (ratio {al['coherence_ratio']:.2f})"
        parts.append(coh)
    else:
        parts.append("coherence n/a")
    if al.get("coverage") is not None:
        parts.append(f"coverage {al['coverage'] * 100:.0f}%")
    segs = [s for s in (al.get("segments") or []) if s.get("coherent")]
    if len(segs) == 1:
        seg = segs[0]
        if seg.get("offset_ms") is not None:
            parts.append(f"offset {seg['offset_ms']:+.2f} ms")
        if seg.get("drift_ppm") is not None:
            parts.append(f"drift {seg['drift_ppm']:+.1f} ppm")
    elif len(segs) > 1:
        drifts = [s["drift_ppm"] for s in segs if s.get("drift_ppm") is not None]
        seg_info = f"{len(segs)} segments"
        if drifts:
            seg_info += f", drift {min(drifts):+.1f} to {max(drifts):+.1f} ppm"
        parts.append(seg_info)
    return ", ".join(parts)


def _format_standalone_metrics(m: dict) -> str:
    parts = [f"pa_wk {_signed(m.get('pa_wk'))}"]
    if m.get("wk_side") is not None:
        parts.append(f"wk_side {_signed(m['wk_side'])}")
    if m.get("pa_wk_leak_rescored") is not None:
        parts.append(f"leak {_signed(m['pa_wk_leak_rescored'])}")
    if m.get("pa_wk_multiband") is not None:
        parts.append(f"multiband {_signed(m['pa_wk_multiband'])}")
    support = []
    if m.get("n_eff") is not None:
        support.append(f"n_eff {m['n_eff']:.1f}")
    if m.get("active_seconds") is not None:
        support.append(f"active {m['active_seconds']:.1f}s")
    line = ", ".join(parts)
    if support:
        line += f" ({', '.join(support)})"
    return line


def _format_section_row(sec: dict, *, show_verdict: bool = True) -> str:
    span = (f"{_clock(sec['start'])}-{_clock(sec['end'])}"
            if sec.get("start") is not None and sec.get("end") is not None else "?")
    label = sec.get("pair") or sec.get("stem") or ""
    label_part = f"  {label}" if label else ""
    if "pa_wk" in sec:
        score_part = f"pa_wk {_signed(sec.get('pa_wk'))}"
        if sec.get("wk_side") is not None:
            score_part += f", wk_side {_signed(sec['wk_side'])}"
    else:
        score_part = f"pa {_signed(sec.get('pa'))}"
        if sec.get("pa_side") is not None:
            score_part += f", side {_signed(sec['pa_side'])}"
    verdict = sec.get("verdict")
    verdict_part = (f"  {verdict}" if show_verdict and verdict
                    and not (verdict == "inconclusive"
                             and sec.get("reason_codes") == ["localized_shared_phase"])
                    else "")
    sec_reasons = ", ".join(sec.get("reason_codes") or [])
    return (f"{span}{label_part}{verdict_part}  {score_part}"
            + (f"  [{sec_reasons}]" if sec_reasons else ""))


def _report_standalone_sub(name: str, sub: dict, *, show_sections: bool = True) -> None:
    sub_m = sub.get("measurements") or {}
    print(f"  standalone {name}: {sub['verdict']}, {_format_standalone_metrics(sub_m)}")
    sub_reasons = [r for r in (sub.get("reason_codes") or [])
                   if r != "independent_residual_phase"]
    if sub_reasons:
        print(f"    reasons: {', '.join(sub_reasons)}")
    if sub.get("alignment"):
        print(f"    alignment: {_format_alignment(sub['alignment'])}")
    if show_sections:
        flagged = [s for s in (sub.get("sections") or [])
                   if s.get("verdict") == "likely_separated"]
        for sec in flagged:
            print(f"    section: {_format_section_row(sec)}")


def _report_provenance_one(doc: dict, *, show_full_ref: bool = False) -> None:
    mode = doc["mode"]
    print(f"verdict: {doc['verdict']} ({mode})")
    ref = doc.get("reference")
    if isinstance(ref, dict) and ref.get("kind") == "external":
        ref_label = ref.get("path") if show_full_ref else (ref.get("name") or ref.get("path"))
        if ref_label:
            print(f"  reference: {ref_label}")
    reasons = doc.get("reason_codes") or []
    if reasons:
        print(f"  reasons: {', '.join(reasons)}")

    m = doc.get("measurements") or {}
    if mode == "standalone":
        print(f"  {_format_standalone_metrics(m)}")
        if doc.get("alignment"):
            print(f"  alignment: {_format_alignment(doc['alignment'])}")
    elif mode == "paired":
        parts = [f"pa {_signed(m.get('pa'))}"]
        if m.get("pa_side") is not None:
            parts.append(f"side {_signed(m['pa_side'])}")
        if m.get("max_abs_pa") is not None:
            parts.append(f"max|pa| {m['max_abs_pa']:.3f}")
        if m.get("pa_leak_rescored") is not None:
            parts.append(f"leak {_signed(m['pa_leak_rescored'])}")
        if m.get("lag_ms") is not None:
            parts.append(f"lag {m['lag_ms']:+.2f} ms")
        support = []
        if m.get("n_eff") is not None:
            support.append(f"n_eff {m['n_eff']:.1f}")
        if m.get("active_seconds") is not None:
            support.append(f"active {m['active_seconds']:.1f}s")
        line = ", ".join(parts)
        if support:
            line += f" ({', '.join(support)})"
        print(f"  {line}")
        for name, sub in (m.get("standalone") or {}).items():
            # Paired mode keeps standalone sections nested under measurements.standalone
            _report_standalone_sub(name, sub, show_sections=True)
    elif mode == "stem_set":
        pairs = m.get("pairs") or {}
        width = max((len(k) for k in pairs), default=0)
        for key, p in pairs.items():
            print(f"  {key:<{width}}  pa {_signed(p.get('pa'))}  "
                  f"side {_signed(p.get('pa_side'))}  leak {_signed(p.get('pa_leak_rescored'))}")
        two = m.get("two_part")
        if isinstance(two, dict):
            print(f"  two-part ({two.get('vocal_slot')} vs backing): "
                  f"pa {_signed(two.get('pa'))}, side {_signed(two.get('pa_side'))}, "
                  f"leak {_signed(two.get('pa_leak_rescored'))}")
        s0 = m.get("stream0_sum_check")
        if isinstance(s0, dict) and s0.get("is_stem_sum"):
            db = f" ({s0['residual_db']:.1f} dB residual)" if s0.get("residual_db") is not None else ""
            print(f"  stream 0: synthesized stem sum{db}")
        for name, sub in (m.get("standalone") or {}).items():
            # stem_set already promotes standalone likely_separated spans to top-level sections
            _report_standalone_sub(name, sub, show_sections=False)

    sections = doc.get("sections") or []
    if mode == "standalone":
        flagged = [s for s in sections if s.get("verdict") == "likely_separated"
                   or (len(sections) > 1 and "low_alignment_coherence" in (s.get("reason_codes") or []))]
    else:
        flagged = sections
    if flagged:
        # Full-song separated stem files can have dozens of flagged spans across six pairs;
        # summarize them so the verdict stays visible, keeping full spans for localized hits.
        if mode != "standalone" and doc.get("verdict") == "likely_separated" and len(flagged) > 6:
            counts: dict[str, int] = {}
            for sec in flagged:
                key = sec.get("pair") or sec.get("stem") or "pair"
                counts[key] = counts.get(key, 0) + 1
            summary = ", ".join(f"{k}: {n}" for k, n in counts.items())
            print(f"  sections: {len(flagged)} flagged spans ({summary}; pass --json for timestamps)")
        else:
            print("  sections:")
            for sec in flagged:
                print(f"    {_format_section_row(sec)}")


def _report_provenance_summary(doc: dict, scope: str | None = None, *,
                               label: str = "provenance") -> None:
    reasons = [r for r in (doc.get("reason_codes") or []) if r != "synthesized_stream0_mix"]
    if not reasons:
        reasons = list(doc.get("reason_codes") or [])
    if (doc.get("confounders") or {}).get("unconfirmed_without_mix"):
        reasons.append("pass --mix to confirm")
    reason_part = f" ({', '.join(reasons)})" if reasons else ""
    ref = doc.get("reference") or {}
    window = ""
    if scope == "excerpt" and ref.get("excerpt_duration") is not None:
        start = ref.get("excerpt_start") or 0.0
        window = f" [{_clock(start)}-{_clock(start + ref['excerpt_duration'])}]"
    print(f"  {label}: {doc['verdict']}{reason_part}{window}", flush=True)

    mode = doc.get("mode")
    if mode == "paired" and doc.get("verdict") != "likely_real":
        standalone = (doc.get("measurements") or {}).get("standalone")
        if isinstance(standalone, dict):
            for name, sub in standalone.items():
                sub_reasons = [r for r in (sub.get("reason_codes") or [])
                               if r != "independent_residual_phase"]
                sub_reason_part = f" ({', '.join(sub_reasons)})" if sub_reasons else ""
                print(f"    {name}: {sub['verdict']}{sub_reason_part}", flush=True)
                flagged_sub = [s for s in (sub.get("sections") or [])
                               if s.get("verdict") == "likely_separated"]
                for sec in flagged_sub[:4]:
                    print(f"      {_format_section_row(sec)}", flush=True)
                if len(flagged_sub) > 4:
                    print(f"      ... {len(flagged_sub) - 4} more spans, "
                          "run `bejeweled detect` for details", flush=True)

    if doc.get("verdict") == "inconclusive" and doc.get("sections"):
        if mode == "standalone":
            flagged = [s for s in doc["sections"] if s.get("verdict") == "likely_separated"]
        else:
            flagged = doc["sections"]
        for sec in flagged[:4]:
            print(f"    {_format_section_row(sec)}", flush=True)
        if len(flagged) > 4:
            print(f"    ... {len(flagged) - 4} more spans, "
                  "run `bejeweled detect` for details", flush=True)


def _report_rip_provenance(doc: dict, scope: str | None = None) -> None:
    _report_provenance_summary(doc, scope, label="provenance")


def _report_input_provenance(doc: dict, scope: str | None = None) -> None:
    mode = doc.get("mode")
    if mode == "standalone":
        part = next(iter(doc.get("role_mapping") or {}), "part")
        label = f"input {part}"
    elif mode == "paired":
        label = "input parts"
    else:
        label = "input stems"
    _report_provenance_summary(doc, scope, label=label)


def _report_provenance(payload: dict) -> None:
    if "results" in payload:
        docs = payload["results"]
        names = [
            (d.get("reference") or {}).get("name")
            for d in docs
            if isinstance(d.get("reference"), dict) and d["reference"].get("kind") == "external"
        ]
        show_full = len(names) != len(set(names))
        for index, doc in enumerate(docs):
            if index:
                print()
            _report_provenance_one(doc, show_full_ref=show_full)
    else:
        _report_provenance_one(payload)


def _detect(args) -> int:
    cfg = config.load()
    streams = _stream_pair(args.streams)
    payload = jobs.detect_provenance(
        args.files, cfg, references=args.reference, streams=streams,
        mix_stream=args.mix_stream, start=args.start, duration=args.duration,
        write=args.write,
    )
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        _report_provenance(payload)
    return 0


def _recolor(args) -> int:
    cfg = config.load()
    colors = _colors(args, cfg)
    for path in args.files:
        ni_stem.recolor(path, colors)
        print(f"recoloured {path}")
    return 0


def _palette(args) -> int:
    cfg = config.load()
    if args.background:
        backgrounds = [b.strip() for b in args.background.split(",")]
    else:
        backgrounds = config.backgrounds_list(cfg)
    names = [args.name] if args.name else list(pal.BUILTIN)

    print(f"backgrounds: {', '.join(backgrounds)}")
    print(f"thresholds: {pal.MIN_CONTRAST:.0f}:1 vs background, "
          f"deltaE {pal.MIN_DELTA_E:.0f} between stems\n")

    for name in names:
        palette = pal.resolve(name)
        measured = pal.report_multi(palette, backgrounds)
        mark = "ok" if measured["passes"] else "LOW"
        print(f"{palette.name}  [{mark}]")
        print(f"  {palette.description}")
        for slot, color in zip(NI_SLOTS, palette.colors):
            ratio = measured["against_background"][slot]
            flag = " " if ratio >= pal.MIN_CONTRAST else "!"
            detail = "  ".join(
                f"{measured['per_background'][bg]['against_background'][slot]:5.2f}"
                for bg in backgrounds
            )
            print(f"  {flag} {slot:<7} {color}  worst {ratio:5.2f}:1   ({detail})")
        worst = min(measured["between_stems"].items(), key=lambda kv: kv[1])
        flag = " " if worst[1] >= pal.MIN_DELTA_E else "!"
        print(f"  {flag} closest pair: {worst[0][0]}/{worst[0][1]} "
              f"at deltaE {worst[1]:.1f}\n")

    if not args.name:
        best = pal.best_for_backgrounds(backgrounds)
        print(f"most legible across these backgrounds: {best.name}")
    return 0


def _report_stored_provenance(tag: dict) -> None:
    reasons = [r for r in (tag.get("reason_codes") or []) if r != "synthesized_stream0_mix"]
    if not reasons:
        reasons = list(tag.get("reason_codes") or [])
    if tag.get("unconfirmed_without_mix"):
        reasons.append("pass --mix to confirm")
    reason_part = f" ({', '.join(reasons)})" if reasons else ""

    prefix = ""
    if tag.get("subject") == "input":
        if tag.get("part"):
            prefix = f"input {tag['part']}: "
        elif tag.get("mode") == "paired":
            prefix = "input parts: "
        else:
            prefix = "input stems: "

    scope_part = ""
    excerpt = tag.get("excerpt")
    if (tag.get("scope") == "excerpt" and isinstance(excerpt, dict)
            and excerpt.get("duration") is not None):
        start = excerpt.get("start") or 0.0
        scope_part = f" [excerpt {_clock(start)}-{_clock(start + excerpt['duration'])}]"
    elif tag.get("scope"):
        scope_part = f" [{tag['scope']}]"

    versions = [f"{k} {tag[k]}" for k in ("bejeweled", "pcmusic", "estimator") if tag.get(k)]
    ver_part = f" ({', '.join(versions)})" if versions else ""
    print(f"  provenance  {prefix}{tag.get('verdict')}{reason_part}{scope_part}{ver_part}")
    parts = tag.get("parts")
    if isinstance(parts, dict) and tag.get("verdict") != "likely_real":
        for name, sub in parts.items():
            sub_reasons = [r for r in (sub.get("reason_codes") or [])
                           if r != "independent_residual_phase"]
            sub_part = f" ({', '.join(sub_reasons)})" if sub_reasons else ""
            print(f"    {name}: {sub.get('verdict')}{sub_part}")


def _info(args) -> int:
    for path in args.files:
        metadata = ni_stem.read_metadata(path)
        print(path)
        if metadata is None:
            print("  no stem atom - not a stem file")
            continue
        print(f"  version {metadata.get('version')}")
        for entry in metadata.get("stems", []):
            print(f"  {entry.get('name'):<7} {entry.get('color')}")
        stored = jobs.read_provenance_tag(path)
        if stored is not None:
            _report_stored_provenance(stored)
    return 0


def _config(args) -> int:
    if args.init:
        print(f"wrote {config.init(force=args.force)}")
        return 0
    path = config.config_path()
    if not os.path.exists(path):
        print(f"no config at {path} (create one with: bejeweled config --init)")
        return 0
    print(path)
    with open(path) as f:
        print(f.read())
    return 0


def _mcp(args) -> int:
    from . import mcp

    return mcp.serve(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
