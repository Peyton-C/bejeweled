"""Serato's beat grid and cue tags, as they sit in an MP4's freeform atoms.

Mixxx reads both when it first imports a file, which makes them the way to hand it a
grid and cues without touching its database. The layouts follow Mixxx's own parser
(src/track/serato) and Holzhaus's serato-tags notes, and decoding here accepts only
what that parser accepts.

In an MP4 each tag is base64 text in `----:com.serato.dj:<name>`, wrapping a payload
that starts with a MIME-style header naming the tag.
"""
from __future__ import annotations

import base64
import struct
from dataclasses import dataclass

MEAN = "com.serato.dj"
BEATGRID = "beatgrid"
MARKERS2 = "markersv2"

_BEATGRID_PREFIX = b"application/octet-stream\x00\x00Serato BeatGrid\x00"
_MARKERS2_PREFIX = b"application/octet-stream\x00\x00Serato Markers2\x00"

# Mixxx imports hotcues 0 to 7 from Serato tags and ignores the rest
MAX_CUES = 8
# Serato pads Markers2 to at least this, and Mixxx does the same when it writes one
_MARKERS2_MIN_SIZE = 470


@dataclass
class Cue:
    index: int
    position: float  # seconds
    label: str = ""
    color: str = "#CC0000"


def _b64(data: bytes, chop: bool = False) -> bytes:
    """Base64 the way Serato writes it: a newline every 72 characters, no padding.

    With `chop`, a block that would need padding also loses its last character,
    which is what Serato does to the inner Markers2 data.
    """
    out = []
    for start in range(0, len(data), 54):
        block = data[start:start + 54]
        text = base64.b64encode(block).rstrip(b"=")
        if chop and len(block) % 3:
            text = text[:-1]
        out.append(text)
    return b"\n".join(out)


def _unb64(text: bytes) -> bytes:
    text = b"".join(text.split())
    # A chopped block can leave one character over, which holds no whole byte
    if len(text) % 4 == 1:
        text = text[:-1]
    return base64.b64decode(text + b"=" * (-len(text) % 4))


# ----------------------------------------------------------------------- beat grid

def beatgrid(markers: list[tuple[float, int | None]], bpm: float) -> str:
    """The BeatGrid tag for grid pieces as `Grid.markers` gives them.

    Every marker but the last says how many beats run until the next, and the last
    carries the tempo from there on. Positions and tempo are 32-bit floats, which is
    a few microseconds of drift over a song, well inside a sample.
    """
    if not markers or markers[-1][1] is not None:
        raise ValueError("a beat grid ends on a marker with a tempo")
    previous = -1.0
    body = struct.pack(">HI", 0x0100, len(markers))
    for position, beats in markers:
        if position < 0 or position <= previous:
            raise ValueError("beat markers must start at or after zero and move forward")
        previous = position
        if beats is None:
            body += struct.pack(">ff", position, bpm)
        else:
            if beats < 1:
                raise ValueError("a beat marker runs at least one beat")
            body += struct.pack(">fI", position, beats)
    body += b"\x00"  # a footer byte nobody has decoded, Mixxx writes 0 too
    # Mixxx drops the last character before decoding, so one is added that it can drop
    return (_b64(_BEATGRID_PREFIX + body) + b"A").decode("ascii")


def read_beatgrid(text: str) -> tuple[list[tuple[float, int | None]], float]:
    """Markers and the final tempo, read back from a BeatGrid tag."""
    raw = _unb64(text.encode("ascii")[:-1])
    if not raw.startswith(_BEATGRID_PREFIX):
        raise ValueError("not a Serato BeatGrid tag")
    raw = raw[len(_BEATGRID_PREFIX):]
    version, count = struct.unpack_from(">HI", raw)
    if version != 0x0100:
        raise ValueError(f"unknown BeatGrid version {version:#x}")
    markers = []
    for i in range(count - 1):
        markers.append(struct.unpack_from(">fI", raw, 6 + 8 * i))
    position, bpm = struct.unpack_from(">ff", raw, 6 + 8 * (count - 1))
    markers.append((position, None))
    return markers, bpm


# ------------------------------------------------------------------------- markers

def _entry(kind: bytes, payload: bytes) -> bytes:
    return kind + b"\x00" + struct.pack(">I", len(payload)) + payload


def _rgb(color: str) -> bytes:
    return bytes.fromhex(color.lstrip("#"))


def _cue_entry(cue: Cue) -> tuple[bytes, bytes]:
    if not 0 <= cue.index < MAX_CUES:
        raise ValueError(f"Mixxx imports Serato hotcues 1 to {MAX_CUES}, not {cue.index + 1}")
    return b"CUE", (b"\x00" + struct.pack(">BI", cue.index, round(cue.position * 1000))
                    + b"\x00" + _rgb(cue.color) + b"\x00\x00"
                    + cue.label.encode("utf-8") + b"\x00")


def markers2(cues: list[Cue] | None = None, bpm_lock: bool | None = True,
             existing: str | None = None) -> str:
    """The Markers2 tag holding hotcues and the BPM lock.

    Given the tag a file already has, everything in it is kept but what is replaced:
    its cues when `cues` is given, its lock when `bpm_lock` is. Loops, the track colour
    and anything Serato adds later stay as they were.

    The lock is what keeps Mixxx from analysing the track again over the imported grid,
    when it is set to re-analyse beats whose settings have changed.
    """
    entries = entries_of(existing) if existing else []
    if cues is not None:
        new = [_cue_entry(cue) for cue in cues]
        at = next((i for i, (kind, _) in enumerate(entries) if kind == b"CUE"), None)
        entries = [e for e in entries if e[0] != b"CUE"]
        if at is None:
            # Serato writes cues after the track colour and before loops
            at = next((i + 1 for i, (kind, _) in enumerate(entries) if kind == b"COLOR"), 0)
        entries[at:at] = new
    if bpm_lock is not None:
        entries = [e for e in entries if e[0] != b"BPMLOCK"]
        entries.append((b"BPMLOCK", b"\x01" if bpm_lock else b"\x00"))

    body = b"\x01\x01" + b"".join(_entry(kind, payload) for kind, payload in entries) + b"\x00"
    outer = _MARKERS2_PREFIX + b"\x01\x01" + _b64(body, chop=True)
    outer = outer.ljust(max(_MARKERS2_MIN_SIZE, len(outer) + 1), b"\x00")
    return _b64(outer).decode("ascii")


def entries_of(text: str) -> list[tuple[bytes, bytes]]:
    """The raw (type, payload) entries of a Markers2 tag, in order."""
    raw = _unb64(text.encode("ascii"))
    if not raw.startswith(_MARKERS2_PREFIX + b"\x01\x01"):
        raise ValueError("not a Serato Markers2 tag")
    inner = raw[len(_MARKERS2_PREFIX) + 2:].split(b"\x00", 1)[0]
    data = _unb64(inner)
    if not data.startswith(b"\x01\x01"):
        raise ValueError("unknown Markers2 version")
    entries, at = [], 2
    while True:
        end = data.find(b"\x00", at)
        if end <= at or end + 5 > len(data):
            break
        (size,) = struct.unpack_from(">I", data, end + 1)
        entries.append((data[at:end], data[end + 5:end + 5 + size]))
        at = end + 5 + size
    return entries


def read_markers2(text: str) -> tuple[list[Cue], bool]:
    """Hotcues and the BPM lock, read back from a Markers2 tag."""
    cues, locked = [], False
    for kind, payload in entries_of(text):
        if kind == b"CUE":
            index, millis = struct.unpack_from(">BI", payload, 1)
            color = "#" + payload[7:10].hex().upper()
            label = payload[12:].split(b"\x00", 1)[0].decode("utf-8")
            cues.append(Cue(index, millis / 1000, label, color))
        elif kind == b"BPMLOCK":
            locked = payload[:1] == b"\x01"
    return cues, locked
