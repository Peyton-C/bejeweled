"""A Mixxx library: writing a beat grid and section cues to a track already in it.

Mixxx takes a grid from a file's Serato tags only when it first imports the file, and
takes cues from a file only onto hotcues 1 to 8, the ones set by hand. So the grid of a
track already in the library, and every section cue, are written to the database
instead. bejeweled updates the track's row and its hotcues and nothing else, and only
while Mixxx is closed.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import struct
import subprocess
from contextlib import contextmanager

import numpy as np

from . import config

# Section cues go on hotcues 9 to 32, so 1 to 8, the ones skins and controllers show,
# stay free for cues set by hand. Mixxx has 36.
FIRST_SECTION_CUE = 8
LAST_SECTION_CUE = 31
SECTION_CUES = LAST_SECTION_CUE - FIRST_SECTION_CUE + 1
_HOTCUE = 1
# How closely a track's grid must match the one bejeweled last wrote to count as that
# grid, allowing for Mixxx rounding beats to whole frames and Serato's 32-bit floats
_SAME_GRID = 0.003
# How far apart, in seconds, a section cue and an old copy of it may sit
_SAME_CUE = 0.5

# Where each kind of Mixxx build keeps its settings, newest first
_LOCATIONS = (
    "~/Library/Containers/org.mixxx.mixxx/Data/Library/Application Support/Mixxx",
    "~/Library/Application Support/Mixxx",
    "~/.mixxx",
    "~/.local/share/mixxx",
    os.path.join(os.environ.get("LOCALAPPDATA", "~"), "Mixxx"),
)
_COLUMNS = {"beats", "beats_version", "beats_sub_version", "bpm", "bpm_lock", "samplerate"}


class MixxxError(RuntimeError):
    """The library cannot be written to, and why."""


def find_database(explicit: str | None = None, cfg: dict | None = None) -> str:
    cfg = cfg if cfg is not None else config.load()
    given = explicit or os.environ.get("BEJEWELED_MIXXX_LIBRARY") or cfg.get("mixxx", {}).get("library")
    candidates = [given] if given else list(_LOCATIONS)
    for candidate in candidates:
        path = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isdir(path):
            path = os.path.join(path, "mixxxdb.sqlite")
        if os.path.isfile(path):
            return path
    if given:
        raise MixxxError(f"no Mixxx library at {given}")
    raise MixxxError("no Mixxx library found. Pass --mixxx-library, or set library under "
                     "[mixxx] in the config, to mixxxdb.sqlite or the folder holding it.")


def is_running() -> bool:
    try:
        if os.name == "nt":
            listed = subprocess.run(["tasklist", "/FI", "IMAGENAME eq mixxx.exe", "/NH"],
                                    capture_output=True, text=True, timeout=20).stdout
            return "mixxx.exe" in listed.lower()
        return subprocess.run(["pgrep", "-ix", "mixxx"], capture_output=True,
                              timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def backup_dir() -> str:
    return os.path.join(config.config_dir(), "mixxx-backups")


# ------------------------------------------------------------------------- beats

def _varint(n: int) -> bytes:
    out = b""
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out += bytes([byte | 0x80])
        else:
            return out + bytes([byte])


def _message(field: int, payload: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _beat(frame: int) -> bytes:
    return _varint(1 << 3) + _varint(frame)


def beats_blob(grid, duration: float, rate: int) -> tuple[str, bytes]:
    """The beats column for a grid, and the version naming its format.

    A grid at one tempo is Mixxx's BeatGrid, a first beat and a BPM. One with tempo
    changes is a BeatMap, every beat listed, which Mixxx folds back into markers when it
    loads the track. Both are protobuf messages from Mixxx's beats.proto.
    """
    if len(grid.times) == 1:
        bpm = _message(1, _varint(1 << 3 | 1) + struct.pack("<d", grid.bpm))
        first = _message(2, _beat(round(grid.beat_zero * rate)))
        return "BeatGrid-2.0", bpm + first
    frames = [round(t * rate) for t in grid.beat_times(duration)]
    return "BeatMap-1.0", b"".join(_message(1, _beat(f)) for f in frames)


def _varints(data: bytes, at: int, end: int):
    """(field, wire type, value or payload) for each field of a protobuf message."""
    while at < end:
        key, at = _read_varint(data, at)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, at = _read_varint(data, at)
            yield field, wire, value
        elif wire == 1:
            yield field, wire, struct.unpack_from("<d", data, at)[0]
            at += 8
        elif wire == 2:
            size, at = _read_varint(data, at)
            yield field, wire, data[at:at + size]
            at += size
        else:
            raise ValueError(f"protobuf wire type {wire} is not in beats.proto")


def _read_varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, at


def _frame(beat: bytes) -> int | None:
    return next((v for f, w, v in _varints(beat, 0, len(beat)) if f == 1 and w == 0), None)


def read_beats(version: str | None, blob: bytes | None, rate: int, duration: float):
    """The beat times a beats column holds, or None for a format bejeweled cannot read."""
    if not blob or not rate:
        return None
    try:
        if version == "BeatGrid-2.0":
            fields = {f: v for f, _, v in _varints(blob, 0, len(blob))}
            bpm = next(v for f, w, v in _varints(fields[1], 0, len(fields[1])) if f == 1)
            first = _frame(fields[2]) / rate
            count = int((duration - first) * bpm / 60) + 1
            return first + np.arange(max(count, 1)) * 60 / bpm
        if version == "BeatMap-1.0":
            frames = [_frame(v) for f, _, v in _varints(blob, 0, len(blob)) if f == 1]
            return np.array([f for f in frames if f is not None], dtype=float) / rate
    except (KeyError, StopIteration, IndexError, ValueError, TypeError, struct.error):
        return None
    return None


def same_beats(these, those) -> bool:
    """Whether two lists of beat times are the same grid where both run.

    Both ways round, since every beat of a grid is also a beat of it doubled.
    """
    if these is None or those is None or len(these) < 2 or len(those) < 2:
        return False
    start, stop = max(these[0], those[0]), min(these[-1], those[-1])

    def within(a, b):
        inside = a[(a >= start - _SAME_GRID) & (a <= stop + _SAME_GRID)]
        if len(inside) < 2:
            return False
        at = np.clip(np.searchsorted(b, inside), 1, len(b) - 1)
        nearest = np.minimum(np.abs(inside - b[at - 1]), np.abs(inside - b[at]))
        return bool(nearest.max() < _SAME_GRID)

    return within(these, those) and within(those, these)


# ---------------------------------------------------------------------- library

class Library:
    def __init__(self, database: str):
        self.database = database
        db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        try:
            columns = {row[1] for row in db.execute("PRAGMA table_info(library)")}
            cue_columns = {row[1] for row in db.execute("PRAGMA table_info(cues)")}
        except sqlite3.Error as e:
            raise MixxxError(f"{database}: {e}") from e
        finally:
            db.close()
        missing = (_COLUMNS - columns) | ({"track_id", "type", "position", "hotcue", "label",
                                           "color"} - cue_columns)
        if missing:
            raise MixxxError(f"{database} is not a Mixxx library bejeweled knows, it has no "
                             f"{', '.join(sorted(missing))}, so it has been left alone")

    def check_closed(self) -> None:
        if is_running():
            raise MixxxError("Mixxx is open. Quit it first, it keeps tracks in memory and "
                             "would write its own over these.")

    def backup(self) -> str:
        """Keep the database as it was before bejeweled first wrote to it."""
        kept = os.path.join(backup_dir(), "mixxxdb.sqlite")
        if not os.path.exists(kept):
            os.makedirs(os.path.dirname(kept), exist_ok=True)
            shutil.copy2(self.database, kept)
        return kept

    @contextmanager
    def writing(self):
        self.check_closed()
        self.backup()
        db = sqlite3.connect(self.database, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")
        except sqlite3.OperationalError as e:
            raise MixxxError(f"{self.database}: {e}") from e
        finally:
            db.close()

    @staticmethod
    def find_track(db, path: str):
        """The track's row, or None when the file is not in the library."""
        for candidate in dict.fromkeys((os.path.abspath(path), os.path.realpath(path))):
            row = db.execute(
                "SELECT library.id, library.samplerate, library.bpm_lock, library.beats, "
                "library.beats_version FROM library JOIN track_locations "
                "ON library.location = track_locations.id WHERE track_locations.location = ? "
                "AND library.mixxx_deleted IS NOT 1", (candidate,)).fetchone()
            if row:
                return row
        return None

    def write(self, path: str, grid=None, duration: float = 0.0, cues=(), *,
              ours=None, replace_grid: bool = False, replace_cues: bool = False) -> dict:
        """Give a track its grid and its section cues on hotcues 9 to 32.

        A locked BPM means a grid to keep, so a locked track keeps its grid unless
        `replace_grid`, or unless it is one of `ours`, the beat times of grids
        bejeweled wrote to the file, which Mixxx locked when it imported one. Hotcues 1 to 8
        are never touched. Section cues bejeweled wrote before are replaced, and any
        other cue on 9 to 32 keeps all of them where they are unless `replace_cues`.
        """
        from .sections import is_section_label

        with self.writing() as db:
            found = self.find_track(db, path)
            if found is None:
                return {"in_library": False}
            track_id, rate, locked, beats, version = found
            done = {"in_library": True, "grid": False, "locked": False, "cues": 0,
                    "kept_cues": 0, "moved": 0}
            if (grid is not None or cues) and not rate:
                raise MixxxError(f"Mixxx has no sample rate for {path}, load it once first")
            if grid is not None:
                held = read_beats(version, beats, rate, duration)
                # A lock with no grid behind it protects nothing: Mixxx locks a track it
                # could not open on import, when the file's tags carry a lock
                if (locked and beats and not replace_grid
                        and not any(same_beats(held, o) for o in ours or ())):
                    done["locked"] = True
                else:
                    version, blob = beats_blob(grid, duration, rate)
                    db.execute("UPDATE library SET beats = ?, beats_version = ?, "
                               "beats_sub_version = '', bpm = ?, bpm_lock = 1 WHERE id = ?",
                               (blob, version, round(grid.bpm, 6), track_id))
                    done["grid"] = True
            if cues:
                existing = db.execute(
                    "SELECT id, label FROM cues WHERE track_id = ? AND type = ? AND hotcue >= ? "
                    "AND hotcue <= ?", (track_id, _HOTCUE, FIRST_SECTION_CUE, LAST_SECTION_CUE)).fetchall()
                others = [i for i, label in existing if not is_section_label(label)]
                if others and not replace_cues:
                    done["kept_cues"] = len(others)
                    return done
                db.executemany("DELETE FROM cues WHERE id = ?", [(i,) for i, _ in existing])
                # Section cues on 1 to 8 came from tags an earlier bejeweled wrote. Only
                # the ones that are the same section in the same place are taken off.
                low = db.execute(
                    "SELECT id, label, position FROM cues WHERE track_id = ? AND type = ? "
                    "AND hotcue >= 0 AND hotcue < ?", (track_id, _HOTCUE, FIRST_SECTION_CUE)).fetchall()
                moved = [i for i, label, position in low if any(
                    cue.label == label and abs(cue.start - position / 2 / rate) < _SAME_CUE
                    for cue in cues)]
                db.executemany("DELETE FROM cues WHERE id = ?", [(i,) for i in moved])
                done["moved"] = len(moved)
                for index, cue in enumerate(cues[:SECTION_CUES], FIRST_SECTION_CUE):
                    # Positions count samples across both channels, two to a frame
                    db.execute("INSERT INTO cues (track_id, type, position, length, hotcue, "
                               "label, color) VALUES (?, ?, ?, 0, ?, ?, ?)",
                               (track_id, _HOTCUE, 2 * round(cue.start * rate), index, cue.label,
                                int(cue.color.lstrip("#"), 16)))
                done["cues"] = min(len(cues), SECTION_CUES)
            return done
