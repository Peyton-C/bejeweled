"""User configuration.

Colours are an accessibility setting here, so they belong somewhere durable rather
than on every command line. The file is read-only as far as this module is concerned;
`bejeweled config --init` writes a commented starting point and the user edits it.
"""
from __future__ import annotations

import os
import tomllib

APP_NAME = "bejeweled"

TEMPLATE = '''\
# bejeweled configuration

[output]
# What a rip is written as: "ni-stem" for a .stem.mp4, "engine" for a .stem.mp4
# added to an Engine DJ library with its stems, or "files" for separate stem files
# with no container.
format = "ni-stem"

# aac, alac, flac, opus or wav. NI's own spec allows only aac and alac, but Mixxx
# accepts any codec as long as every stem in the file uses the same one.
codec = "aac"
sample_rate = 44100

[colors]
# Which colours Mixxx shows for each stem. Either name a built-in palette:
#
#   okabe-ito       colourblind-safe default, what stemgen writes
#   vivid-dark      brighter, for dark skins
#   deep-light      darker, for light skins
#   max-separation  maximum contrast, not colourblind-safe
#
palette = "okabe-ito"

# ...or set each slot explicitly, which overrides `palette`:
#
# [colors.custom]
# Drums  = "#00E676"
# Bass   = "#FF9100"
# Other  = "#FF4FD8"
# Vocals = "#40C4FF"

# The background(s) your Mixxx skin draws stems on. `bejeweled palette` measures
# contrast against all of them, since a palette has to work on every deck, and some
# skins give each deck its own background - Deere's are ["#333941", "#413C33"].
backgrounds = ["#1E1E1E"]

[metadata]
# Record which tool and which source produced the file, in the comment field.
write_comment = true
# Store provenance verdicts in a bejeweled MP4 tag when a check runs on a written file.
write_provenance = true
# Look up cover art on iTunes, then Deezer, for a song that arrives without any.
find_cover = true

[separate]
# roformer gives six stems. fission-small, fission-large, hybrid and demucs give four.
separator = "roformer"

# Stem Fission, fast (Small only), medium, high or highest. Large defaults to highest.
# quality = "medium"
# Share the residual equally between Small's four stems.
# mixture_consistency = false

# The demucs model, for demucs and the second half of the hybrid. Left unset,
# demucs uses htdemucs and the hybrid htdemucs_ft.
# model = "htdemucs"

# Stem Fission and demucs take cpu or cuda, including ROCm. Stem Fission
# chooses cuda when available. demucs also takes mps on Apple Silicon.
# device = "mps"

# Mark separated titles so they are not mistaken for real stems. Each separator has
# its own letters, RF, HY, DE, SFS or SFL, followed by SR
# for a surround mix or AT for an Atmos render: (RF), (RF SR), (RF AT). Setting
# title_suffix here replaces them all.
mark_titles = true

[combine]
# Mark grafted titles, since part of the vocal is a separation. The separator's
# letters follow a plus, and join a marker the stems already had: (+RF), (FN +RF).
# Extended titles are marked the same way when anything was separated.
# Assembled titles get the separator's letters and one pair for each part that
# helped it, AC for an acapella and IN for an instrumental: (RF IN), (RF AC IN).
mark_titles = true

# Check input stems, instrumentals and acapellas for source-separation signatures
# before separating: "excerpt" (80 seconds from 0:20), "full" (whole track), or "none".
provenance = "excerpt"

[local]
# Check folders of stems and stem files passed to `bejeweled convert` for
# source-separation signatures: "none" (default), "excerpt" (80 seconds from 0:20),
# or "full" (whole track).
provenance = "none"

[analyze]
# Give every stem file bejeweled writes a beat grid and section cues, as
# `bejeweled analyze` does. Install the extra for your tracker.
on_write = false

# Beat This uses the grid extra. PhaseIt uses the phaseit extra on Python 3.12.
beat_model = "beat-this"

# With beat_model = "phaseit", use "constant" to keep one tempo throughout.
# decoder = "auto"
# Fill likely missed beats between segments, only with PhaseIt and "auto".
# repair_gaps = false

# Device for beat tracking and allin1, cpu, cuda or mps.
# device = "cpu"

# allin1 model for section cues from the audio when a stem file has no matching
# lyrics: "harmonix-all" (8-fold ensemble) or "harmonix-fold0".."harmonix-fold7".
# structure_model = "harmonix-all"

[lyrics]
# Where OutOfTheWoods saves Apple Music lyrics, for section cues. A song's lyrics are
# found by its artist and title.
# folder = "~/Music/Lyrics"

[mixxx]
# Also write grids and cues into Mixxx's library when analysing, for tracks already
# in it. Quit Mixxx first.
write = false

# mixxxdb.sqlite, or the folder holding it. Left unset, bejeweled looks where Mixxx
# keeps it.
# library = "~/Library/Containers/org.mixxx.mixxx/Data/Library/Application Support/Mixxx"

[engine]
# The folder named Engine Library, for format = "engine". Quit Engine DJ before
# writing to it.
# library = "~/Music/Engine Library"

# The key Engine DJ encrypts stems with, as 32 hex characters. Not distributed
# with this project.
# key = ""

[festival]
# Epic's key database. Not distributed with this project.
# keys = "~/.config/bejeweled/keys.bin"

# Appended to the title, to tell a Festival cut apart from another mix of the same
# song. Each source has its own marker, and decides whether it is on by default.
title_suffix = "(FN)"
mark_titles = true

# Festival publishes key, BPM and cover art for every track; keep them.
cover_art = true

# Remove the metronome count-in that opens every Festival track. Detection is
# conservative: a track it cannot read confidently is left untouched.
trim_countin = true

# Check downloaded Festival stems for source-separation signatures after ripping:
# "excerpt" (80 seconds from 0:20), "full" (whole track), or "none".
provenance = "excerpt"
'''


def config_dir() -> str:
    """Where configuration lives, following the platform convention."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    elif os.uname().sysname == "Darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, APP_NAME)


def config_path() -> str:
    return os.environ.get("BEJEWELED_CONFIG") or os.path.join(config_dir(), "config.toml")


def load() -> dict:
    """Read the config file, returning an empty mapping when there is none."""
    path = config_path()
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def init(force: bool = False) -> str:
    """Write the commented template, leaving an existing file alone unless forced."""
    path = config_path()
    if os.path.exists(path) and not force:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(TEMPLATE)
    return path


def title_suffix(source: str, default_marker: str, default_enabled: bool,
                 cfg: dict | None = None) -> str | None:
    """The marker appended to titles from one source, or None when switched off.

    The marker belongs to the source, not to the output format, so each source carries
    its own and decides whether it is on by default. bejeweled fetched a Festival track
    itself and that mix can differ from the commercial release, so it is marked. Audio
    the user supplied is left alone unless they turn the marker on, since they know what
    it is, though they may still want it recorded.
    """
    cfg = cfg if cfg is not None else load()
    section = cfg.get(source, {})

    if not section.get("mark_titles", default_enabled):
        return None

    marker = section.get("title_suffix")
    if marker is None and source == "festival":
        # Markers used to be one global setting, and Festival is the only source that
        # could have been written under it
        marker = cfg.get("metadata", {}).get("title_suffix")
    return (marker if marker is not None else default_marker) or None


def palette_spec(cfg: dict | None = None):
    """Resolve the configured colours into something `palette.resolve` understands."""
    colors = (cfg if cfg is not None else load()).get("colors", {})
    custom = colors.get("custom")
    return custom if custom else colors.get("palette")


def background(cfg: dict | None = None) -> str:
    colors = (cfg if cfg is not None else load()).get("colors", {})
    backgrounds = backgrounds_list(cfg if cfg is not None else None)
    return backgrounds[0] if backgrounds else colors.get("background", "#1E1E1E")


def backgrounds_list(cfg: dict | None = None) -> list[str]:
    """Every background the palette has to work on.

    A skin can draw decks on different backgrounds - Deere gives each deck its own -
    so a palette has to stay legible on all of them, not just one.
    """
    colors = (cfg if cfg is not None else load()).get("colors", {})
    if colors.get("backgrounds"):
        return list(colors["backgrounds"])
    return [colors["background"]] if colors.get("background") else ["#1E1E1E"]
