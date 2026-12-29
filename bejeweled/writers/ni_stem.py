"""Read and write Native Instruments stem files (.stem.mp4).

A stem file is an MP4 carrying five stereo audio tracks - track 0 is the mixdown that
ordinary players fall back to, tracks 1-4 are the stems - plus a JSON atom at
moov/udta/stem naming and colouring them. Only track 0 is flagged default, which is
what stops normal players from playing all five at once.

Mixxx 2.6 reads this format but relaxes NI's codec rules: any codec is accepted as
long as every track shares it, the sample rate matches, and each track is stereo.
"""
from __future__ import annotations

import json
import os
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor

from pcmusic import mp4tags, stemfile
from pcmusic.stems import NI_SLOTS, StemSet

from .. import ffmpeg as ff
from .. import palette as pal

# Required by the spec, but every value can stay inert
NEUTRAL_DSP = {
    "compressor": {
        "enabled": False, "ratio": 10, "output_gain": 0, "release": 1.0,
        "attack": 0.0001, "input_gain": 0, "threshold": 0, "hp_cutoff": 20,
        "dry_wet": 100,
    },
    "limiter": {"enabled": False, "release": 1.0, "threshold": 0, "ceiling": 0},
}

CODEC_ARGS = {
    "aac": ["-c:a", "aac", "-b:a", "256k"],
    "alac": ["-c:a", "alac"],
    "flac": ["-c:a", "flac"],
    "opus": ["-c:a", "libopus", "-b:a", "256k"],
    "wav": ["-c:a", "pcm_s16le"],
}

read_metadata = stemfile.manifest
inject_itunes_tags = mp4tags.write_tags
read_freeform = mp4tags.read_freeform


# --------------------------------------------------------------------------- write

def write(stem_set: StemSet, out_path: str, codec: str = "aac", sample_rate: int = 44100,
          merge: dict[str, str] | None = None, colors=None, ffmpeg: str | None = None,
          names=None, parallel: bool = True) -> str:
    """Render a StemSet to a .stem.mp4.

    The set is folded to NI's four slots first; anything that maps onto the same slot
    is summed. A mixdown is synthesised from the stems when the set has none.

    `names` is what the file calls its four slots, in order, when they do not hold
    drums, bass, other and vocals. The slots themselves stay where they are, so `merge`
    still says which slot a stem goes to. Run Away with Me is why: its sax is the hook,
    and BS-Roformer-SW and htdemucs_ft differ by a quarter of the bass stem's energy
    over which notes are synth and which are bass, so its file is better cut as drums,
    bass with synths, sax and vocals.

    `colors` accepts a palette name, four hex colours, or a slot->colour mapping. Mixxx
    reads these out of the file, so they are what actually appears on screen.
    """
    ffmpeg = ff.find_ffmpeg(ffmpeg)
    palette = pal.resolve(colors)
    if codec not in CODEC_ARGS:
        raise ValueError(f"unknown codec {codec!r}, expected one of {', '.join(CODEC_ARGS)}")
    names = tuple(names or NI_SLOTS)
    if len(names) != len(NI_SLOTS):
        raise ValueError(f"a stem file has {len(NI_SLOTS)} slots, and {len(names)} were named")

    folded = stem_set.to_ni_slots(merge)
    groups = folded.extra["ni_groups"]

    with tempfile.TemporaryDirectory(prefix="bejeweled-") as work:
        slots = slot_files(ffmpeg, groups, work)
        slot_paths = [slots[slot] for slot in NI_SLOTS]

        master = stem_set.master
        if not master:
            master = ff.mix(ffmpeg, slot_paths, os.path.join(work, "master.wav"),
                            codec_args=["-c:a", "pcm_f32le"])

        tags = stem_set.tags()
        # FFmpeg drops these two for MP4, so they are written as atoms afterwards
        bpm = tags.pop("BPM", None)
        key = tags.pop("initial_key", None)
        if parallel and codec != "wav":
            _mux_parallel(ffmpeg, master, slot_paths, out_path, codec, sample_rate,
                          work, cover=stem_set.cover, tags=tags)
        else:
            _mux(ffmpeg, master, slot_paths, out_path, codec, sample_rate,
                 cover=stem_set.cover, tags=tags)

    if bpm or key:
        mp4tags.write_tags(
            out_path,
            freeform={"initialkey": key, "BPM": bpm},
            # tmpo only holds a whole number; the exact value is in the freeform BPM
            bpm=round(float(bpm)) if bpm else None,
        )

    inject_metadata(out_path, {
        "stems": [{"color": c, "name": n} for n, c in zip(names, palette.colors)],
        "mastering_dsp": NEUTRAL_DSP,
        "version": 1,
    })
    return out_path


def slot_files(ffmpeg: str, groups: dict, work: str) -> dict[str, str]:
    """One audio file per slot, summing any slot that several stems fold into."""
    paths = {}
    to_mix = []
    for slot, members in groups.items():
        if len(members) == 1:
            paths[slot] = members[0].path
        else:
            out = os.path.join(work, f"{slot.lower()}.wav")
            paths[slot] = out
            # Float, since a multitrack's twenty stems can sum past full scale and
            # FFmpeg's default WAV is 16-bit
            to_mix.append(([m.path for m in members], out))
    if len(to_mix) == 1:
        ff.mix(ffmpeg, to_mix[0][0], to_mix[0][1], codec_args=["-c:a", "pcm_f32le"])
    elif to_mix:
        with ThreadPoolExecutor(max_workers=len(to_mix)) as pool:
            list(pool.map(
                lambda item: ff.mix(ffmpeg, item[0], item[1], codec_args=["-c:a", "pcm_f32le"]),
                to_mix,
            ))
    return paths


def recolor(path: str, colors) -> str:
    """Change the colours of an existing stem file without touching its audio.

    Only the metadata atom is rewritten, so this is instant regardless of file size
    and lossless by construction - useful for retuning a whole library to a skin.
    """
    palette = pal.resolve(colors)
    metadata = read_metadata(path)
    if metadata is None:
        raise RuntimeError(f"{path}: not a stem file (no stem atom)")

    for entry, color in zip(metadata.get("stems", []), palette.colors):
        entry["color"] = color
    inject_metadata(path, metadata)
    return path


def _mux_parallel(ffmpeg, master, stems, out_path, codec, sample_rate, work,
                  cover=None, tags=None):
    """Encode the five tracks concurrently, then copy-mux them into one MP4.

    FFmpeg's AAC encoder keeps mostly to one core even across five streams: encoding
    each track in its own process and remuxing took a four-minute stem file from 19.0 s
    to 7.4 s with bit-identical output (exact byte size and 0.0 sample diff).
    """
    inputs = [master, *stems]
    encoded = [os.path.join(work, f"track{i}.mp4") for i in range(len(inputs))]

    def encode_one(item):
        src, dst = item
        ff.run([
            ffmpeg, "-y", "-i", src, "-map", "0:a:0",
            *CODEC_ARGS[codec], "-ar", str(sample_rate), "-ac", "2",
            "-movflags", "-faststart", dst,
        ])

    with ThreadPoolExecutor(max_workers=len(inputs)) as pool:
        list(pool.map(encode_one, zip(inputs, encoded)))

    cmd = [ffmpeg, "-y"]
    for path in encoded:
        cmd += ["-i", path]
    if cover:
        cmd += ["-i", cover]

    for i in range(len(encoded)):
        cmd += ["-map", f"{i}:a:0"]
    if cover:
        cmd += ["-map", f"{len(encoded)}:v:0", "-c:v", "mjpeg",
                "-disposition:v:0", "attached_pic"]

    cmd += ["-c:a", "copy"]

    # Only the mixdown is default, so ordinary players do not stack all five tracks
    cmd += ["-disposition:a:0", "default"]
    for i in range(1, len(encoded)):
        cmd += [f"-disposition:a:{i}", "0"]

    for key, value in (tags or {}).items():
        cmd += ["-metadata", f"{key}={value}"]

    # moov must trail mdat so the stem atom can be injected without moving samples
    cmd += ["-movflags", "-faststart", out_path]
    ff.run(cmd)


def _mux(ffmpeg, master, stems, out_path, codec, sample_rate, cover=None, tags=None):
    inputs = [master, *stems]
    cmd = [ffmpeg, "-y"]
    for path in inputs:
        cmd += ["-i", path]
    if cover:
        cmd += ["-i", cover]

    for i in range(len(inputs)):
        cmd += ["-map", f"{i}:a:0"]
    if cover:
        cmd += ["-map", f"{len(inputs)}:v:0", "-c:v", "mjpeg",
                "-disposition:v:0", "attached_pic"]

    cmd += [*CODEC_ARGS[codec], "-ar", str(sample_rate), "-ac", "2"]

    # Only the mixdown is default, so ordinary players do not stack all five tracks
    cmd += ["-disposition:a:0", "default"]
    for i in range(1, len(inputs)):
        cmd += [f"-disposition:a:{i}", "0"]

    for key, value in (tags or {}).items():
        cmd += ["-metadata", f"{key}={value}"]

    # moov must trail mdat so the stem atom can be injected without moving samples
    cmd += ["-movflags", "-faststart", out_path]
    ff.run(cmd)


def inject_metadata(path: str, metadata: dict) -> None:
    """Insert the stem JSON into moov/udta, growing only the trailing moov box.

    FFmpeg writes moov after mdat, so the inserted bytes land past all the media data
    and every sample offset in stco stays valid - no offset rewriting needed.
    """
    payload = json.dumps(metadata).encode("utf-8")
    stem_box = struct.pack(">I4s", 8 + len(payload), b"stem") + payload

    with open(path, "rb") as f:
        data = f.read()

    moov_start, moov_size = _top_level(data, b"moov")
    if moov_start is None:
        raise RuntimeError(f"{path}: no moov box")
    mdat_start, _ = _top_level(data, b"mdat")
    if mdat_start is not None and mdat_start > moov_start:
        raise RuntimeError(
            f"{path}: moov precedes mdat, so injecting would invalidate sample offsets "
            "- remux without +faststart"
        )

    udta = _child(data, moov_start + 8, moov_start + moov_size, b"udta")
    if udta is None:
        udta_box = struct.pack(">I4s", 8 + len(stem_box), b"udta") + stem_box
        at = moov_start + moov_size
        data = data[:at] + udta_box + data[at:]
        data = _set_size(data, moov_start, moov_size + len(udta_box))
    else:
        udta_start, udta_size = udta
        # Drop any stem atom already present, so rewriting a file stays idempotent
        existing = _child(data, udta_start + 8, udta_start + udta_size, b"stem")
        if existing:
            ex_start, ex_size = existing
            data = data[:ex_start] + data[ex_start + ex_size:]
            udta_size -= ex_size
            moov_size -= ex_size
        at = udta_start + 8
        data = data[:at] + stem_box + data[at:]
        data = _set_size(data, udta_start, udta_size + len(stem_box))
        data = _set_size(data, moov_start, moov_size + len(stem_box))

    with open(path, "wb") as f:
        f.write(data)


def _top_level(data: bytes, wanted: bytes):
    pos = 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        if size == 1:
            size = struct.unpack_from(">Q", data, pos + 8)[0]
        elif size == 0:
            size = len(data) - pos
        if size < 8:
            return None, None
        if kind == wanted:
            return pos, size
        pos += size
    return None, None


def _child(data: bytes, start: int, end: int, wanted: bytes):
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack_from(">I4s", data, pos)
        if size < 8:
            return None
        if kind == wanted:
            return pos, size
        pos += size
    return None


def _set_size(data: bytes, offset: int, size: int) -> bytes:
    return data[:offset] + struct.pack(">I", size) + data[offset + 4:]
