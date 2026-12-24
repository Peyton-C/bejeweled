"""Locating and driving Meta's DeFormer.

Shelled out to like demucs, for the same reason: it brings PyTorch with it, and only
the separate source needs it. Its code and weights are CC BY-NC, which is another
reason to keep them out of this package.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request

from . import demucs as dm
from . import ffmpeg as ff
from . import roformer as rf

# The two newer of the four checkpoints Meta released, with their SHA-256. M scored best
# on every set it reports. S is behind it by 0.4 to 1.1 dB on drums, bass and vocals,
# and took 14 s a window against 39 on an M4 Pro.
MODELS = {
    "deformer_m": "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae",
    "deformer_s": "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718",
}
DEFAULT_MODEL = "deformer_m"
MODEL_URL = "https://huggingface.co/facebook/DeFormer/resolve/main/{model}.pt"

# Runs deformer-separate in memory a consumer GPU has, see there
LAUNCHER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deformer_run.py")

# Not on PyPI, so it installs from the repository, at the commit this was tested with
REPOSITORY = "https://github.com/facebookresearch/DeFormer"
COMMIT = "479901744958475bca09d0c1e52ae088752fb056"

SAMPLE_RATE = 44100

# Its twelve outputs, by the names the stems take here. Pitched percussion is tuned
# mallets and bells, and is called that because `convert` reads a folder of stems by
# the words in their names, where "percussion" would put it in Drums.
STEM_NAMES = {
    "drums": "Drums", "bass": "Bass", "vocals": "Vocals", "piano": "Piano",
    "ac_guitar": "Acoustic Guitar", "e_guitar": "Electric Guitar", "wind": "Wind",
    "pitched_perc": "Mallets", "keys": "Keys", "sitar": "Sitar", "sfx": "SFX",
    "strings": "Strings",
}

# What none of the twelve took, see separate()
REMAINDER = "Other"


class DeformerError(RuntimeError):
    """A DeFormer invocation failed, carrying the tail of its output."""


def find_deformer(explicit: str | None = None) -> str:
    """Resolve a deformer-separate to use, preferring an explicit path over PATH."""
    for candidate in (explicit, os.environ.get("BEJEWELED_DEFORMER"),
                      shutil.which("deformer-separate")):
        if candidate and dm._runs(candidate):
            return candidate
    raise DeformerError(
        "deformer-separate not found. Install it:\n"
        f'  uv tool install --python 3.12 "deformer @ git+{REPOSITORY}@{COMMIT}"\n'
        "or set BEJEWELED_DEFORMER to its path, or pass another --separator."
    )


def _python(exe: str) -> str:
    """The Python DeFormer is installed in, which sits beside its command. uv links the
    command onto PATH from there, so the link is followed first."""
    folder = os.path.dirname(os.path.realpath(shutil.which(exe) or exe))
    for name in ("python", "python.exe"):
        if os.path.isfile(os.path.join(folder, name)):
            return os.path.join(folder, name)
    raise DeformerError(f"no Python beside {exe}, install DeFormer with uv tool install")


def separate(exe: str, inputs: list[str], out_dir: str, model: str = DEFAULT_MODEL,
             device: str | None = None, ffmpeg: str | None = None,
             progress=None) -> dict[str, dict[str, str]]:
    """Separate each input, returning {input path: {stem name: path}}, 44.1 kHz float.

    All inputs go to one invocation so the model is loaded once.

    DeFormer has no stem for everything else, so a sound that is none of its twelve is
    in none of them. What is left of the input once they are taken out is kept as
    Other, and the stems sum to the input exactly. It resamples its output back to the
    rate it was given, so the input is brought to 44.1 kHz first, or the band above
    the model's reach would all be left over.
    """
    ffmpeg = ff.find_ffmpeg(ffmpeg)
    python = _python(exe)
    checkpoint = _checkpoint(model, progress)

    in_dir, raw_dir = os.path.join(out_dir, "in"), os.path.join(out_dir, "raw")
    os.makedirs(in_dir, exist_ok=True)
    resampled = {}
    for path in inputs:
        dst = os.path.join(in_dir, os.path.basename(path))
        ff.run([ffmpeg, "-v", "error", "-y", "-i", path, "-ar", str(SAMPLE_RATE),
                "-c:a", "pcm_f32le", dst])
        resampled[path] = dst

    cmd = [python, LAUNCHER, *resampled.values(), "--ckpt", checkpoint, "-o", raw_dir]
    if device:
        cmd += ["--device", device]
    dm.run(cmd, progress, len(inputs), env=dm.environment(),
           name="deformer-separate", error=DeformerError)

    found = {}
    for path, given in resampled.items():
        track_dir = os.path.join(raw_dir, os.path.splitext(os.path.basename(given))[0])
        stems = {name: os.path.join(track_dir, f"{slot}.wav") for slot, name in STEM_NAMES.items()}
        missing = [name for name, file in stems.items() if not os.path.isfile(file)]
        if missing:
            raise DeformerError(f"deformer-separate wrote no {', '.join(missing)} for {path}")
        stems[REMAINDER] = _remainder(ffmpeg, given, list(stems.values()),
                                      os.path.join(track_dir, "remainder.wav"))
        found[path] = stems
    return found


def _remainder(ffmpeg: str, mix: str, stems: list[str], out_path: str) -> str:
    """The mix less every stem."""
    cmd = [ffmpeg, "-v", "error", "-y"]
    for path in (mix, *stems):
        cmd += ["-i", path]
    inverted = ";".join(f"[{i}:a]volume=-1[n{i}]" for i in range(1, len(stems) + 1))
    chain = "[0:a]" + "".join(f"[n{i}]" for i in range(1, len(stems) + 1))
    ff.run([*cmd, "-filter_complex",
            f"{inverted};{chain}amix=inputs={len(stems) + 1}:normalize=0[out]",
            "-map", "[out]", "-c:a", "pcm_f32le", out_path])
    return out_path


def _checkpoint(model: str = DEFAULT_MODEL, progress=None) -> str:
    """A model's path, downloaded the first time. deformer-separate takes a URL and
    fetches it itself, but does not check what arrives, and its bar would read as the
    separation's."""
    if model not in MODELS:
        raise ValueError(f"unknown DeFormer model {model!r}, expected one of {', '.join(MODELS)}")
    url = MODEL_URL.format(model=model)
    folder = rf.model_dir("deformer")
    path = os.path.join(folder, f"{model}.pt")
    if os.path.exists(path):
        return path
    os.makedirs(folder, exist_ok=True)
    partial = f"{path}.part"
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
            total, done = int(response.headers.get("Content-Length") or 0), 0
            while chunk := response.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total, "downloading model")
        if digest.hexdigest() != MODELS[model]:
            raise DeformerError(f"{url} is not the model bejeweled was tested with, "
                                "or did not download whole")
        os.replace(partial, path)
    except OSError as e:
        raise DeformerError(f"could not download {url}: {e}") from None
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return path
