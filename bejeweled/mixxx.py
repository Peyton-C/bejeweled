"""A Mixxx library: writing a beat grid and section cues to a track already in it.

Mixxx takes a grid and cues from a file's Serato tags only when it first imports the
file, and takes no cues at all once a track has hotcues of its own. A track already in
the library, or a song with more sections than Serato's eight hotcues, needs them
written to the database instead. bejeweled updates the track's row and its hotcues and
nothing else, and only while Mixxx is closed.
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import struct
import subprocess
from contextlib import contextmanager

from . import config

# Mixxx has 36 hotcues
MAX_CUES = 36
_HOTCUE = 1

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
        """The track's id and sample rate, or None when the file is not in the library."""
        for candidate in dict.fromkeys((os.path.abspath(path), os.path.realpath(path))):
            row = db.execute(
                "SELECT library.id, library.samplerate FROM library JOIN track_locations "
                "ON library.location = track_locations.id WHERE track_locations.location = ? "
                "AND library.mixxx_deleted IS NOT 1", (candidate,)).fetchone()
            if row:
                return row
        return None

    def write(self, path: str, grid=None, duration: float = 0.0, cues=(),
              replace_cues: bool = False) -> dict:
        """Give a track its grid and hotcues. Returns what was done.

        A track with hotcues keeps them unless `replace_cues`, as Mixxx itself does
        when it meets cues in a file.
        """
        with self.writing() as db:
            found = self.find_track(db, path)
            if found is None:
                return {"in_library": False}
            track_id, rate = found
            done = {"in_library": True, "grid": False, "cues": 0, "kept_cues": 0}
            if grid is not None:
                if not rate:
                    raise MixxxError(f"Mixxx has no sample rate for {path}, load it once first")
                version, blob = beats_blob(grid, duration, rate)
                db.execute("UPDATE library SET beats = ?, beats_version = ?, "
                           "beats_sub_version = '', bpm = ?, bpm_lock = 1 WHERE id = ?",
                           (blob, version, round(grid.bpm, 6), track_id))
                done["grid"] = True
            if cues:
                existing = db.execute("SELECT COUNT(*) FROM cues WHERE track_id = ? AND type = ?",
                                      (track_id, _HOTCUE)).fetchone()[0]
                if existing and not replace_cues:
                    done["kept_cues"] = existing
                    return done
                if not rate:
                    raise MixxxError(f"Mixxx has no sample rate for {path}, load it once first")
                db.execute("DELETE FROM cues WHERE track_id = ? AND type = ?", (track_id, _HOTCUE))
                for index, cue in enumerate(cues[:MAX_CUES]):
                    # Positions count samples across both channels, two to a frame
                    db.execute("INSERT INTO cues (track_id, type, position, length, hotcue, "
                               "label, color) VALUES (?, ?, ?, 0, ?, ?, ?)",
                               (track_id, _HOTCUE, 2 * round(cue.start * rate), index, cue.label,
                                int(cue.color.lstrip("#"), 16)))
                done["cues"] = min(len(cues), MAX_CUES)
            return done
