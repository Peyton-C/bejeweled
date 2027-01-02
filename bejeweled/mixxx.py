"""bejeweled's Mixxx configuration, backed by pcmusic.mixxx."""
from __future__ import annotations

import os

from pcmusic import mixxx as _mx
from pcmusic.mixxx import (
    FIRST_SECTION_CUE,
    LAST_SECTION_CUE,
    SECTION_CUES,
    Library,
    MixxxError,
    beats_blob,
    is_running,
    read_beats,
    read_grid,
    same_beats,
)

from . import config


def find_database(explicit: str | None = None, cfg: dict | None = None) -> str:
    cfg = cfg if cfg is not None else config.load()
    given = explicit or os.environ.get("BEJEWELED_MIXXX_LIBRARY") or cfg.get("mixxx", {}).get("library")
    try:
        return _mx.find_database(given)
    except MixxxError:
        if given:
            raise
        flatpak = os.path.expanduser("~/.var/app/org.mixxx.Mixxx/.mixxx/mixxxdb.sqlite")
        if os.path.isfile(flatpak):
            return flatpak
        raise MixxxError(
            "no Mixxx library found. Pass --mixxx-library, or set library under "
            "[mixxx] in the config, to mixxxdb.sqlite or the folder holding it."
        ) from None


def backup_dir() -> str:
    return os.path.join(config.config_dir(), "mixxx-backups")


def open_library(explicit: str | None = None, cfg: dict | None = None) -> Library:
    return Library(find_database(explicit, cfg), backup_dir=backup_dir())


def check_import(library: Library, path: str, count: int) -> None:
    """Check per-track prerequisites before the writer takes its backup."""
    import sqlite3
    from contextlib import closing
    from pathlib import Path

    try:
        with closing(sqlite3.connect(Path(library.database).as_uri() + "?mode=ro", uri=True)) as db:
            track = library.find_track(db, path)
            if not track:
                raise ValueError(f"add {path} to Mixxx first")
            if not track[1]:
                raise ValueError(f"load {path} once in Mixxx to set its sample rate")
            # Numbered loops occupy the same pads as hotcues. The section writer
            # only checks hotcues and would otherwise leave two rows on one pad.
            if count and db.execute(
                    "SELECT 1 FROM cues WHERE track_id=? AND type=4 AND hotcue>=? AND hotcue<?",
                    (track[0], FIRST_SECTION_CUE, FIRST_SECTION_CUE + count)).fetchone():
                raise ValueError("a saved loop occupies a section slot, pass --no-sections")
    except sqlite3.Error as exc:
        raise MixxxError(str(exc)) from exc
