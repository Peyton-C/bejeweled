"""Match alternate stem renders by their mix, then copy Mixxx preparation."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
from pcmusic import align, audio, markers
from pcmusic.grid import Grid
from pcmusic.mixxx import ENGINE_CHANNELS, HOTCUE

from . import ffmpeg, mixxx
from .sources.separate import read_tags

# Mixxx CueType in src/track/cueinfo.h. Leave the analyser's sound range alone.
MAIN, LOOP, INTRO, OUTRO = 2, 4, 6, 7
RATE = 44100


@dataclass
class Result:
    source: Path
    target: Path | None = None
    offset: float = 0
    cues: int = 0
    kept: int = 0
    grid: str = "none"
    error: str | None = None


def pairs(source, target, exe):
    if source.is_file() and target.is_file():
        yield Result(source, target)
        return
    if not source.is_dir() or not target.is_dir():
        raise ValueError("pass two files or two folders")

    def index(folder):
        groups = defaultdict(list)
        for path in sorted(folder.iterdir()):
            if not path.is_file() or not path.name.lower().endswith(".stem.mp4"):
                continue
            try:
                tags = read_tags(ffmpeg.probe(exe, str(path)))
            except (ffmpeg.FFmpegError, ValueError, OSError) as exc:
                errors.append(Result(path, error=str(exc)))
                continue
            title = markers.split_title(tags["title"] or path.name[:-9])[0]
            groups[((tags["artist"] or "").casefold(), title.casefold())].append(path)
        return groups

    errors = []
    before, after = index(source), index(target)
    yield from errors
    for key, paths in before.items():
        matches = after.get(key, [])
        for path in paths:
            if not matches:
                yield Result(path, error="no destination match")
            elif len(paths) != 1 or len(matches) != 1:
                yield Result(path, error="ambiguous match, pass two files")
            else:
                yield Result(path, matches[0])


def timing(source, target, exe):
    a, b = (audio.read(p, channels=1, rate=RATE, ffmpeg=exe) for p in (source, target))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.any(a) or not np.any(b):
        raise ValueError("cannot verify an invalid or silent mix")
    if np.array_equal(a, b):
        return 0, len(b) / RATE
    # find_offset accepts a majority vote. Check every second as well so a
    # matching chorus cannot carry cues across an edit elsewhere in the song.
    # Short renders can still be verified at zero offset. A nonzero shift
    # needs pcmusic's three independent matching passages.
    lag = 0 if min(len(a), len(b)) < 3 * align.CHUNK_SECONDS * RATE else align.find_offset(a, b, RATE)
    x, y = a[max(0, -lag):, 0], b[max(0, lag):, 0]
    n = min(len(x), len(y))
    if abs(len(x) - len(y)) > RATE // 4 or n < 0.9 * max(len(a), len(b)):
        raise ValueError("different edits or track lengths")
    for start in range(0, n, RATE):
        stop = min(start + RATE, n)
        left, right = x[start:stop], y[start:stop]
        levels = np.linalg.norm(left), np.linalg.norm(right)
        if max(levels) > 0.001 * np.sqrt(stop - start):
            if np.dot(left, right) <= 0.95 * levels[0] * levels[1]:
                raise ValueError(f"mixes differ near {start / RATE:.0f}s")
    return lag / RATE, len(b) / RATE


def _slot(kind, hotcue):
    # Numbered loops and hotcues share a bank. The unnumbered loop is separate.
    if kind in (HOTCUE, LOOP) and hotcue >= 0:
        return HOTCUE, hotcue
    return kind, -1


def _cues(db, track):
    rows = db.execute("SELECT id,type,position,length,hotcue,label,color FROM cues WHERE track_id=?",
                      (track,))
    result = {}
    for row in rows:
        _, kind, _, _, hotcue, _, _ = row
        if kind not in (HOTCUE, MAIN, LOOP, INTRO, OUTRO) or (row[2] == -1 and not row[3]):
            continue
        slot = _slot(kind, hotcue)
        if slot in result:
            raise ValueError("duplicate Mixxx cue slot")
        result[slot] = row
    return result


def _grid(version, blob, rate, new_rate, offset, duration):
    if rate == new_rate and not offset:
        return version, blob
    steady = mixxx.read_grid(version, blob, rate)
    if steady:
        bpm, first = steady
        first += offset
        if first < 0:
            raise ValueError("first beat would precede the destination")
        grid = Grid(bpm, first)
    else:
        beats = mixxx.read_beats(version, blob, rate, duration)
        if (beats is None or len(beats) < 2 or np.any(np.diff(beats) <= 0)
                or beats[0] + offset < 0):
            raise ValueError("cannot retime this Mixxx grid")
        # Preserve each stored beat, including the last one, without extrapolation.
        class BeatMap:
            times = beats

            def beat_times(self, duration):
                return beats + offset

        grid = BeatMap()
    return mixxx.beats_blob(grid, duration, new_rate)


def copy_pair(db, library, item, duration, *, cues, grid, replace_cues, replace_grid, dry_run):
    def track(path):
        row = library.find_track(db, str(path))
        if not row or not row[1] or row[1] < 0:
            raise ValueError(f"import and analyse {path} in Mixxx first")
        return row

    src, rate, lock, blob, version = track(item.source)
    dst, new_rate, locked, existing, _ = track(item.target)
    if src == dst:
        raise ValueError("same library track")
    if grid and blob:
        if (locked or existing) and not replace_grid:
            item.grid = "kept"
        else:
            new_version, data = _grid(version, blob, rate, new_rate, item.offset, duration)
            item.grid = "copy"
            if not dry_run:
                db.execute("UPDATE library SET beats=?, beats_version=?, bpm_lock=?, "
                           "(bpm,beats_sub_version)=(SELECT bpm,beats_sub_version FROM library WHERE id=?) "
                           "WHERE id=?", (data, new_version, lock, src, dst))
    if not cues:
        return
    before, after = _cues(db, src), _cues(db, dst)
    # Mixxx also keeps the main cue in library.cuepoint. Older tracks can
    # have a position there without a corresponding cue row.
    has_main = any(row[1] == "cuepoint" for row in db.execute("PRAGMA table_info(library)"))
    if has_main:
        for track_id, slots in ((src, before), (dst, after)):
            pos, = db.execute("SELECT cuepoint FROM library WHERE id=?", (track_id,)).fetchone()
            if pos and pos > 0:
                slots.setdefault((MAIN, -1), (None, MAIN, pos, 0, -1, "", 4294901760))
    for slot, (_, kind, pos, length, hotcue, label, color) in before.items():
        if slot in after and not replace_cues:
            item.kept += 1
            continue
        # An end-only outro stores -1 as its start and the absolute end in length.
        shift = item.offset * new_rate * ENGINE_CHANNELS
        start = pos * new_rate / rate + shift if pos != -1 else -1
        size = length * new_rate / rate + (shift if pos == -1 and length else 0)
        end = max(start, 0) + size
        if (pos != -1 and start < 0) or size < 0 or end > duration * new_rate * ENGINE_CHANNELS + 1:
            raise ValueError("cue falls outside destination")
        item.cues += 1
        if dry_run:
            continue
        if slot in after:
            db.execute("DELETE FROM cues WHERE id=?", (after[slot][0],))
        db.execute("INSERT INTO cues(track_id,type,position,length,hotcue,label,color) "
                   "VALUES(?,?,?,?,?,?,?)", (dst, kind, start, size, hotcue, label, color))
        if kind == MAIN and has_main:
            db.execute("UPDATE library SET cuepoint=? WHERE id=?", (start, dst))


def migrate(source, target, cfg, *, database=None, dry_run=False, cues=True, grid=True,
            replace_cues=False, replace_grid=False):
    if (not cues and not grid) or (replace_cues and not cues) or (replace_grid and not grid):
        raise ValueError("choose cues, a grid or both, and only replace what you copy")
    library = mixxx.open_library(database, cfg)
    if not dry_run:
        library.check_closed()
    exe = ffmpeg.find_ffmpeg()
    results = list(pairs(Path(source).expanduser(), Path(target).expanduser(), exe))
    if not results:
        raise ValueError("no .stem.mp4 files in source folder")
    uri = Path(library.database).resolve().as_uri()
    # Check membership before decoding, particularly for a folder of hundreds
    # of renders of which only a handful may have been imported.
    try:
        with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as db:
            for item in results:
                if not item.error:
                    for path in (item.source, item.target):
                        if not library.find_track(db, str(path)):
                            item.error = f"not imported in Mixxx: {path}"
                            break
    except sqlite3.Error as exc:
        raise mixxx.MixxxError(str(exc)) from exc
    ready = []
    for item in results:
        if item.error:
            continue
        try:
            if item.source.samefile(item.target):
                raise ValueError("same file")
            item.offset, duration = timing(item.source, item.target, exe)
            ready.append((item, duration))
        except (ValueError, OSError, ffmpeg.FFmpegError) as exc:
            item.error = str(exc)
    backup = None
    if not ready:
        return results, backup
    try:
        mode = "ro" if dry_run else "rw"
        with closing(sqlite3.connect(f"{uri}?mode={mode}", uri=True)) as db, db:
            if not dry_run:
                library.check_closed()
                db.execute("BEGIN IMMEDIATE")
                # Take a fresh snapshot per run, including committed WAL pages.
                root = Path(library.backup_dir)
                root.mkdir(parents=True, exist_ok=True)
                backup = Path(tempfile.mkdtemp(dir=root, prefix="migrate-")) / "mixxxdb.sqlite"
                with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as reader, \
                        closing(sqlite3.connect(backup)) as saved:
                    reader.backup(saved)
            for item, duration in ready:
                db.execute("SAVEPOINT track")
                try:
                    copy_pair(db, library, item, duration, cues=cues, grid=grid,
                              replace_cues=replace_cues, replace_grid=replace_grid, dry_run=dry_run)
                except ValueError as exc:
                    db.execute("ROLLBACK TO track")
                    item.error = str(exc)
                db.execute("RELEASE track")
    except (OSError, sqlite3.Error) as exc:
        raise mixxx.MixxxError(str(exc)) from exc
    return results, backup
