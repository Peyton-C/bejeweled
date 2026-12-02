"""Song sections from Apple Music's lyrics, as OutOfTheWoods saves them, made into cues.

Apple labels the sung parts of a song, Verse, Chorus, Bridge and so on, and times them
to the word. That is better than any guess from the audio, but it only covers what is
sung, and only fits the exact edit Apple streams.
"""
from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import NamedTuple

from .serato import MAX_CUES

# How far the lyrics' length may sit from the file's before they are taken for another
# edit. Music's own duration runs past the true length by tens of milliseconds.
DURATION_TOLERANCE = 1.0

# Mixxx's default hotcue colours, so section cues look like ones set by hand
COLORS = {
    "Intro": "#0044FF", "Outro": "#0044FF",
    "Verse": "#32BE44",
    "PreChorus": "#F8D200", "PostChorus": "#F8D200",
    "Chorus": "#C50A08", "Refrain": "#C50A08", "Hook": "#C50A08",
    "Bridge": "#AF00CC",
    "Instrumental": "#42D4F4",
}
OTHER_COLOR = "#F2F2FF"

NAMES = {"PreChorus": "Pre-Chorus", "PostChorus": "Post-Chorus"}

# Which go first when a song has more sections than a format holds cues. Intro, chorus,
# bridge and outro are where a mix goes in or out, the build-ups around them are not.
_KEEP_ORDER = ("Intro", "Outro", "Chorus", "Refrain", "Hook", "Bridge", "Instrumental",
               "Verse", "PostChorus", "PreChorus")

# A title marker bejeweled added, such as (FN), (RF AT) or (FN +RF)
_MARKER = re.compile(r"\s*\((?:\+?[A-Z]{2})(?: \+?[A-Z]{2})*\)\s*$")


@dataclass
class Section:
    part: str | None
    start: float

    @property
    def color(self) -> str:
        return COLORS.get(self.part, OTHER_COLOR)


class SectionCue(NamedTuple):
    label: str
    start: float
    color: str
    part: str | None


class LyricsError(ValueError):
    """The lyrics found do not fit the file."""


def _key(text: str | None) -> str:
    return unicodedata.normalize("NFC", text or "").casefold().strip()


def find_lyrics(folder: str, artist: str | None, title: str | None) -> str | None:
    """The lyrics file in `folder` for a song, matched on its artist and title tags.

    A title marker bejeweled added is ignored, since the lyrics are for the song.
    """
    if not folder or not os.path.isdir(folder) or not title:
        return None
    wanted = (_key(artist), _key(_MARKER.sub("", title)))
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as f:
                source = json.load(f).get("source", {})
        except (OSError, ValueError):
            continue
        if (_key(source.get("artist")), _key(source.get("title"))) == wanted:
            return path
    return None


def read_sections(path: str, duration: float | None = None) -> list[Section]:
    """The sections in a lyrics file, refusing ones timed to another edit of the song."""
    with open(path, encoding="utf-8") as f:
        lyrics = json.load(f)
    length = lyrics.get("source", {}).get("duration")
    if duration and length and abs(length - duration) > DURATION_TOLERANCE:
        raise LyricsError(f"{os.path.basename(path)} is timed to a {length:.1f} s version "
                          f"of the song, and this file runs {duration:.1f} s")
    return [Section(s.get("part"), float(s["begin"])) for s in lyrics.get("sections", [])]


def to_cues(sections: list[Section], grid=None, duration: float | None = None) -> list[SectionCue]:
    """A labelled, coloured cue for each section, in order, ready to number as hotcues.

    Repeats in a row are one section, Apple splits a verse into its halves. Each start
    moves to the nearest bar line when there is a grid, since a sung part often begins
    on a pickup before the bar, and a cue is wanted on the one. A song that plays for
    more than a bar before anything is sung gets an Intro.
    """
    merged: list[Section] = []
    for section in sorted(sections, key=lambda s: s.start):
        if merged and merged[-1].part == section.part:
            continue
        merged.append(Section(section.part, section.start))

    if grid is not None:
        bars = grid.bar_lines(duration if duration else max(s.start for s in merged) + 60)
        if len(bars):
            for section in merged:
                section.start = float(bars[abs(bars - section.start).argmin()])
            # Two sections can land on one bar line, the earlier is the one cut short
            deduped = []
            for section in merged:
                if deduped and math.isclose(deduped[-1].start, section.start):
                    deduped[-1] = section
                else:
                    deduped.append(section)
            merged = deduped
            bar = 60 / grid.bpm * grid.beats_per_bar
            if merged and merged[0].part != "Intro" and merged[0].start - bars[0] >= bar - 1e-3:
                merged.insert(0, Section("Intro", float(bars[0])))

    counts: dict = {}
    for section in merged:
        counts[section.part] = counts.get(section.part, 0) + 1
    seen: dict = {}
    cues = []
    for section in merged:
        label = NAMES.get(section.part, section.part or "")
        if section.part and counts[section.part] > 1:
            seen[section.part] = seen.get(section.part, 0) + 1
            label = f"{label} {seen[section.part]}"
        cues.append(SectionCue(label, section.start, section.color, section.part))
    return cues


def fit(cues: list[SectionCue], limit: int = MAX_CUES):
    """At most `limit` cues, dropping the least useful parts first, latest first.

    Returns the cues kept and the labels left out.
    """
    kept = list(range(len(cues)))
    dropped = []

    def rank(i):
        part = cues[i].part
        return _KEEP_ORDER.index(part) if part in _KEEP_ORDER else len(_KEEP_ORDER)

    while len(kept) > limit:
        worst = max(kept, key=lambda i: (rank(i), i))
        kept.remove(worst)
        dropped.append(cues[worst].label)
    return [cues[i] for i in kept], dropped
