"""Locating and driving FFmpeg, built on pcmusic.ffmpeg."""
from __future__ import annotations

import os
import subprocess

from pcmusic import ffmpeg as _ff
from pcmusic.ffmpeg import FFmpegError


def find_ffmpeg(explicit: str | None = None) -> str:
    """Resolve an FFmpeg to use: `explicit`, then BEJEWELED_FFMPEG, then pcmusic's own
    resolution (PCMUSIC_FFMPEG, then PATH)."""
    for candidate in (explicit, os.environ.get("BEJEWELED_FFMPEG")):
        if candidate and _runs(candidate):
            return candidate
    try:
        return _ff.find_ffmpeg()
    except FFmpegError:
        raise FFmpegError(
            "FFmpeg not found. Install it (brew install ffmpeg / apt install ffmpeg) "
            "or set BEJEWELED_FFMPEG to its path."
        ) from None


def _runs(path: str) -> bool:
    try:
        result = subprocess.run(
            [path, "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20
        )
        return result.returncode == 0
    except Exception:
        return False


def find_ffprobe(ffmpeg: str) -> str:
    """The ffprobe that shipped alongside this FFmpeg, falling back to PATH."""
    return _ff.find_ffprobe(ffmpeg)


def probe(ffmpeg: str, path: str) -> dict:
    """ffprobe's view of a file: its streams, and its format-level tags."""
    return _ff.probe(path, ffmpeg=ffmpeg)


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run FFmpeg, surfacing its output on failure instead of discarding it."""
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        lines = result.stdout.decode("utf-8", "replace").strip().splitlines()
        raise FFmpegError("\n".join(lines[-12:]) or f"exit {result.returncode}")
    return result


def mix(ffmpeg: str, inputs: list[str], out_path: str, codec_args: list[str] | None = None) -> str:
    """Sum several audio files into one, without the level scaling amix defaults to."""
    if len(inputs) == 1:
        cmd = [ffmpeg, "-y", "-i", inputs[0], *(codec_args or []), out_path]
    else:
        cmd = [ffmpeg, "-y"]
        for path in inputs:
            cmd += ["-i", path]
        # Normalise every input to plain stereo first; sources carrying an exotic
        # channel layout are otherwise rejected by the resampler amix feeds
        prep = ";".join(
            f"[{i}:a]aformat=channel_layouts=stereo[m{i}]" for i in range(len(inputs))
        )
        chain = "".join(f"[m{i}]" for i in range(len(inputs)))
        cmd += [
            "-filter_complex",
            f"{prep};{chain}amix=inputs={len(inputs)}:normalize=0[out]",
            "-map", "[out]", *(codec_args or []), out_path,
        ]
    run(cmd)
    return out_path
