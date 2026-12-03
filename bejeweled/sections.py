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

_SECTION_LABEL = re.compile(
    r"(?:Intro|Outro|Verse|Pre-Chorus|Post-Chorus|Chorus|Refrain|Hook|Bridge|Instrumental"
    r"|Section|PreChorus|PostChorus)(?: \d+[a-z]?| [a-z])?")

# A title marker bejeweled added, such as (FN), (RF AT) or (FN +RF)
_MARKER = re.compile(r"\s*\((?:\+?[A-Z]{2})(?: \+?[A-Z]{2})*\)\s*$")


@dataclass
class Section:
    part: str | None
    start: float

    @property
    def color(self) -> str:
        return COLORS.get(self.part, OTHER_COLOR)


def is_section_label(label: str) -> bool:
    """Whether a cue's label is one bejeweled gives a section, so a cue bejeweled made."""
    return bool(_SECTION_LABEL.fullmatch(label or ""))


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


def read_lyrics(path: str, duration: float | None = None) -> dict:
    """A lyrics file, refusing one timed to another edit of the song."""
    with open(path, encoding="utf-8") as f:
        lyrics = json.load(f)
    length = lyrics.get("source", {}).get("duration")
    if duration and length and abs(length - duration) > DURATION_TOLERANCE:
        raise LyricsError(f"{os.path.basename(path)} is timed to a {length:.1f} s version "
                          f"of the song, and this file runs {duration:.1f} s")
    return lyrics


def sections_of(lyrics: dict) -> list[Section]:
    return [Section(s.get("part"), float(s["begin"])) for s in lyrics.get("sections", [])]


def read_sections(path: str, duration: float | None = None) -> list[Section]:
    """The sections in a lyrics file, refusing ones timed to another edit of the song."""
    return sections_of(read_lyrics(path, duration))


# The freeform atoms under bejeweled's own mean that carry these for other software.
# Each is JSON with a version, so a reader can tell a layout it does not know.
SECTIONS_TAG = "sections"
LYRICS_TAG = "lyrics"
TAG_VERSION = 1


def _t(seconds) -> float | None:
    return None if seconds is None else round(float(seconds), 3)


def sections_tag(cues: list[SectionCue], duration: float | None, on_grid: bool) -> str:
    """The sections as bejeweled labels them, the same ones Mixxx gets as cues.

    Each runs to the next one's start and the last to the end of the file, so a reader
    has the whole song's layout without working the ends out itself.
    """
    ends = [cue.start for cue in cues[1:]] + [duration or None]
    return json.dumps({
        "version": TAG_VERSION,
        "on_grid": on_grid,
        "sections": [{"label": cue.label, "part": cue.part, "start": _t(cue.start),
                      "end": _t(end), "color": cue.color} for cue, end in zip(cues, ends)],
    }, ensure_ascii=False, separators=(",", ":"))


def lyrics_tag(lyrics: dict) -> str:
    """Apple's lyrics as timed, every line with its singer and every word in it.

    Apple's own song parts go in too, timed to the singing rather than moved to the bar,
    for software that places sections its own way. The search keys OutOfTheWoods adds,
    `norm` and the line keys, are left out, which keeps a song to a few tens of kB.
    """
    source = lyrics.get("source", {})
    return json.dumps({
        "version": TAG_VERSION,
        "timing": source.get("timing"),
        "language": source.get("language"),
        "duration": _t(source.get("duration")),
        "isrc": source.get("isrc"),
        "agents": [{"id": a.get("id"), "type": a.get("type")} for a in lyrics.get("agents", [])],
        "parts": [{"part": s.get("part"), "begin": _t(s.get("begin")), "end": _t(s.get("end"))}
                  for s in lyrics.get("sections", [])],
        "lines": [{
            "begin": _t(line.get("begin")), "end": _t(line.get("end")),
            "agent": line.get("agent"), "text": line.get("text", ""),
            "words": [{"text": w.get("text", ""), "begin": _t(w.get("begin")),
                       "end": _t(w.get("end")), "background": bool(w.get("background"))}
                      for w in line.get("words") or []],
        } for line in lyrics.get("lines", [])],
    }, ensure_ascii=False, separators=(",", ":"))


def to_cues(sections: list[Section], grid=None, duration: float | None = None,
            phrases: bool = False) -> list[SectionCue]:
    """A labelled, coloured cue for each section, in order, ready to number as hotcues.

    Apple splits a section into blocks of a few lines, Gnarly's first verse into four,
    so blocks in a row with one label are one section, and one cue. With `phrases`
    each block keeps its own cue, lettered within its section: Verse 1a, Verse 1b.

    Each start moves to the nearest bar line when there is a grid, since a sung part
    often begins on a pickup before the bar, and a cue is wanted on the one. A song
    that plays for more than a bar before anything is sung gets an Intro.
    """
    # (part, start, run): a run is the blocks in a row that share a label
    blocks: list[list] = []
    for section in sorted(sections, key=lambda s: s.start):
        if blocks and blocks[-1][0] == section.part:
            if not phrases:
                continue
            run = blocks[-1][2]
        else:
            run = len(blocks) and blocks[-1][2] + 1
        blocks.append([section.part, section.start, run])

    if grid is not None and blocks:
        bars = grid.bar_lines(duration if duration else max(b[1] for b in blocks) + 60)
        if len(bars):
            for block in blocks:
                block[1] = float(bars[abs(bars - block[1]).argmin()])
            # Two blocks can land on one bar line, the earlier is the one cut short
            deduped = []
            for block in blocks:
                if deduped and math.isclose(deduped[-1][1], block[1]):
                    deduped[-1] = block
                else:
                    deduped.append(block)
            blocks = deduped
            bar = 60 / grid.bpm * grid.beats_per_bar
            if blocks[0][0] != "Intro" and blocks[0][1] - bars[0] >= bar - 1e-3:
                blocks.insert(0, ["Intro", float(bars[0]), -1])

    runs: dict = {}
    for part, _, run in blocks:
        runs.setdefault(part, [])
        if run not in runs[part]:
            runs[part].append(run)
    sizes: dict = {}
    for _, _, run in blocks:
        sizes[run] = sizes.get(run, 0) + 1
    within: dict = {}
    cues = []
    for part, start, run in blocks:
        # A part Apple names that bejeweled does not know is a Section, so every label
        # bejeweled writes is one `is_section_label` recognises again
        label = NAMES.get(part) or (part if part in COLORS else "Section")
        if part and len(runs[part]) > 1:
            label = f"{label} {runs[part].index(run) + 1}"
        if sizes[run] > 1:
            within[run] = within.get(run, 0) + 1
            label = f"{label}{'' if label[-1].isdigit() else ' '}{chr(ord('a') + within[run] - 1)}"
        cues.append(SectionCue(label, start, COLORS.get(part, OTHER_COLOR), part))
    return cues


def fit(cues: list[SectionCue], limit: int):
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
