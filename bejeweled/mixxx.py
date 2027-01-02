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
