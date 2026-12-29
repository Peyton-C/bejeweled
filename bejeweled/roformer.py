"""Locating and driving audio-separator, which runs the RoFormer models.

Shelled out to like demucs, for the same reason: it brings PyTorch with it, and only
the separate source needs it.
"""
from __future__ import annotations

import json
import os
import re
import selectors
import shlex
import shutil
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor

from . import demucs as dm
from . import ffmpeg as ff

# Six stems: drums, bass, other, vocals, guitar and piano. Against Festival's real
# stems on ten Atmos renders it beat htdemucs by +0.80 dB on average and on nine of
# ten tracks, most of all on drums (+1.19).
STEMS_MODEL = "BS-Roformer-SW.ckpt"

# Vocals and instrumental only, the first half of the hybrid
VOCALS_MODEL = "vocals_mel_band_roformer.ckpt"

SAMPLE_RATE = 44100

# Not required but the version the workarounds and measurements were tested against,
# so its the recomended version
AUDIO_SEPARATOR_VERSION = "0.49.2"

# Where the fold enters audio-separator, see separate()
_HEADROOM_PEAK = 0.5


class AudioSeparatorError(RuntimeError):
    """An audio-separator invocation failed, carrying the tail of its output."""


def find_audio_separator(explicit: str | None = None) -> str:
    """Resolve an audio-separator to use, preferring an explicit path over PATH."""
    for candidate in (explicit, os.environ.get("BEJEWELED_AUDIO_SEPARATOR"),
                      shutil.which("audio-separator")):
        if candidate and dm._runs(candidate):
            return candidate
    raise AudioSeparatorError(
        "audio-separator not found. Install it:\n"
        f'  uv tool install --python 3.13 "audio-separator[cpu]=={AUDIO_SEPARATOR_VERSION}" '
        "--with audioread\n"
        "or set BEJEWELED_AUDIO_SEPARATOR to its path, or pass --separator demucs."
    )


def model_dir() -> str:
    """Where models are kept. audio-separator's own default is under /tmp, which macOS
    clears, and the models run to 700 MB and 900 MB, so they are cached properly."""
    explicit = os.environ.get("BEJEWELED_MODEL_DIR")
    if explicit:
        return os.path.expanduser(explicit)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif os.uname().sysname == "Darwin":
        base = os.path.expanduser("~/Library/Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "bejeweled", "audio-separator")


def separate(exe: str, inputs: list[str], out_dir: str, model: str = STEMS_MODEL,
             ffmpeg: str | None = None, progress=None) -> dict[str, dict[str, str]]:
    """Separate each input, returning {input path: {stem name: path}}, 44.1 kHz float.

    All inputs go to one invocation so the model is loaded once.

    audio-separator scales any input or output peaking over its normalisation
    threshold down to it, and refuses a threshold above 1, while a group fold can peak
    well over 0 dBFS. Each input therefore goes in at a -6 dBFS peak and each output
    comes back up by the same gain, so the threshold is never reached and the stems of
    every group still sum to its fold. Its default writer passes through int16 whatever
    the input, so soundfile writes instead, which keeps float.

    Autocast and compile are both on. On an RX 9070 XT they took a 202 s Atmos render
    from 270 s to 50 s, and on an M-series MacBook from 334 s to 201 s. Autocast's
    stems sat -62 to -66 dB from full precision and scored the same against real
    stems, and both were bit-identical between runs. Compile falls back to ordinary
    inference by itself where it cannot run.
    """
    ffmpeg = ff.find_ffmpeg(ffmpeg)
    models = model_dir()
    os.makedirs(models, exist_ok=True)
    if not os.path.exists(os.path.join(models, model)):
        download = (lambda done, total: progress(done, total, "downloading model")) if progress else None
        dm.run([exe, "--download_model_only", "-m", model, "--model_file_dir", models],
               download, env=dm.environment(), name="audio-separator", error=AudioSeparatorError)

    scaled_dir = os.path.join(out_dir, "in")
    os.makedirs(scaled_dir, exist_ok=True)

    def scale_in(path: str) -> tuple[str, float, str]:
        peak = _peak(ffmpeg, path)
        gain = _HEADROOM_PEAK / peak if peak else 1.0
        dst = os.path.join(scaled_dir, os.path.basename(path))
        ff.run([ffmpeg, "-v", "error", "-y", "-i", path, "-af", f"volume={gain!r}",
                "-c:a", "pcm_f32le", dst])
        return path, gain, dst

    if len(inputs) == 1:
        prepared = [scale_in(inputs[0])]
    else:
        workers = min(len(inputs), os.cpu_count() or 4, 8)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            prepared = list(pool.map(scale_in, inputs))
    gains = {path: gain for path, gain, _ in prepared}
    scaled = [dst for _, _, dst in prepared]

    raw_dir = os.path.join(out_dir, "raw")
    cmd = [exe, *scaled, "-m", model, "--model_file_dir", models,
           "--output_dir", raw_dir, "--output_format", "WAV", "--use_soundfile",
           "--normalization", "1.0", "--sample_rate", str(SAMPLE_RATE),
           "--use_autocast", "--use_torch_compile", "--log_level", "warning"]
    dm.run(cmd, progress, len(inputs), env=dm.environment(),
           name="audio-separator", error=AudioSeparatorError)

    raw_files = sorted(os.listdir(raw_dir)) if os.path.isdir(raw_dir) else []
    found = {}
    to_restore = []
    for path in inputs:
        base = os.path.splitext(os.path.basename(path))[0]
        # Named <input>_(<Stem>)_<model>.wav, the stem's case varying by writer
        pattern = re.compile(re.escape(base) + r"_\((\w+)\)_.*\.wav$")
        stems = {}
        for name in raw_files:
            match = pattern.match(name)
            if not match:
                continue
            stem = match.group(1).lower()
            out = os.path.join(out_dir, f"{base}.{stem}.wav")
            to_restore.append((os.path.join(raw_dir, name), 1 / gains[path], out))
            stems[stem] = out
        if not stems:
            raise AudioSeparatorError(f"audio-separator wrote no stems for {path}")
        found[path] = stems

    def scale_out(item: tuple[str, float, str]) -> None:
        src, inv_gain, out = item
        ff.run([ffmpeg, "-v", "error", "-y", "-i", src,
                "-af", f"volume={inv_gain!r}", "-c:a", "pcm_f32le", out])

    if len(to_restore) == 1:
        scale_out(to_restore[0])
    elif to_restore:
        workers = min(len(to_restore), os.cpu_count() or 4, 8)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(scale_out, to_restore))
    return found


def _worker_python(exe: str) -> str | None:
    """Python interpreter for an audio-separator entrypoint, or None if not one."""
    if os.name == "nt":
        return None
    resolved = shutil.which(exe)
    if not resolved or not os.path.isfile(resolved):
        return None
    try:
        with open(resolved, "r", encoding="utf-8", errors="replace") as f:
            head = [f.readline() for _ in range(12)]
    except OSError:
        return None
    if not head or not head[0].startswith("#!"):
        return None
    if not any("audio_separator" in line for line in head[1:]):
        return None
    shebang = shlex.split(head[0][2:].strip())
    if not shebang:
        return None
    if os.path.basename(shebang[0]) == "env" and len(shebang) >= 2:
        python = shutil.which(shebang[1])
    else:
        python = shebang[0]
    if python and os.path.isfile(python) and os.access(python, os.X_OK):
        return python
    return None


class Session:
    """Keep one audio-separator process alive with a loaded, compiled model across jobs.

    Avoids repeating the ~8 to 12 s ROCm PyTorch import, checkpoint load and
    torch.compile init on every track in a batch. Falls back to spawning the CLI when
    `exe` is not a Python audio-separator entrypoint (such as a test stand-in).
    """

    def __init__(self, exe: str, model: str = STEMS_MODEL, ffmpeg: str | None = None):
        self.exe = exe
        self.model = model
        self.ffmpeg = ffmpeg
        self._python = _worker_python(exe)
        self._proc: subprocess.Popen | None = None
        self._stdout_buf = b""
        self._stderr_buf = b""

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write(b'{"cmd":"quit"}\n')
                proc.stdin.flush()
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def _start(self, progress=None) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        models = model_dir()
        os.makedirs(models, exist_ok=True)
        if not os.path.exists(os.path.join(models, self.model)):
            download = (lambda done, total: progress(done, total, "downloading model")) if progress else None
            dm.run([self.exe, "--download_model_only", "-m", self.model, "--model_file_dir", models],
                   download, env=dm.environment(), name="audio-separator", error=AudioSeparatorError)
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_roformer_worker.py")
        cmd = [
            self._python, "-u", worker,
            "--model", self.model,
            "--model-dir", models,
            "--sample-rate", str(SAMPLE_RATE),
            "--headroom-peak", str(_HEADROOM_PEAK),
        ]
        self._stdout_buf = b""
        self._stderr_buf = b""
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=dm.environment(),
        )
        ready = self._read_response(tracks=1, progress=None)
        if not ready.get("ready"):
            self.close()
            raise AudioSeparatorError(ready.get("error") or "audio-separator worker failed to start")
        return self._proc

    def _read_response(self, tracks: int, progress) -> dict:
        proc = self._proc
        assert proc is not None and proc.stdout is not None and proc.stderr is not None
        out_fd = proc.stdout.fileno()
        err_fd = proc.stderr.fileno()
        sel = selectors.DefaultSelector()
        sel.register(out_fd, selectors.EVENT_READ, "out")
        sel.register(err_fd, selectors.EVENT_READ, "err")
        tail: list[str] = []
        finished, last = 0, 0
        try:
            while sel.get_map():
                for key, _ in sel.select():
                    chunk = os.read(key.fd, 4096)
                    if key.data == "err":
                        if not chunk:
                            sel.unregister(key.fd)
                            continue
                        *lines, self._stderr_buf = re.split(rb"[\r\n]", self._stderr_buf + chunk)
                        for raw in lines:
                            line = raw.decode("utf-8", "replace").strip()
                            if not line:
                                continue
                            match = dm._PERCENT.search(line)
                            if match:
                                percent = int(match.group(1))
                                if percent < last:
                                    finished += 1
                                last = percent
                                if progress:
                                    progress(min(finished, tracks - 1) * 100 + percent, tracks * 100)
                            else:
                                tail = (tail + [line])[-12:]
                    else:
                        if not chunk:
                            sel.unregister(key.fd)
                            continue
                        self._stdout_buf += chunk
                        if b"\n" in self._stdout_buf:
                            raw_line, self._stdout_buf = self._stdout_buf.split(b"\n", 1)
                            return json.loads(raw_line.decode("utf-8"))
        finally:
            sel.close()

        code = proc.wait()
        self._proc = None
        if code < 0:
            try:
                sig = signal.Signals(-code).name
            except ValueError:
                sig = f"signal {-code}"
            hint = (", which usually means the system ran out of memory. Run one "
                    "separation at a time" if -code == signal.SIGKILL else "")
            raise AudioSeparatorError(f"audio-separator was stopped by {sig}{hint}")
        raise AudioSeparatorError("\n".join(tail + [f"audio-separator exited with status {code}"]))

    def separate(self, inputs: list[str], out_dir: str, progress=None) -> dict[str, dict[str, str]]:
        if self._python is None:
            return separate(self.exe, inputs, out_dir, self.model, self.ffmpeg, progress)
        proc = self._start(progress)
        assert proc.stdin is not None
        req = json.dumps({"cmd": "separate", "inputs": list(inputs), "out_dir": out_dir}) + "\n"
        try:
            proc.stdin.write(req.encode("utf-8"))
            proc.stdin.flush()
        except OSError as exc:
            self.close()
            raise AudioSeparatorError(f"audio-separator worker closed unexpectedly: {exc}") from exc
        resp = self._read_response(tracks=len(inputs), progress=progress)
        if not resp.get("ok"):
            raise AudioSeparatorError(resp.get("error") or "audio-separator worker failed")
        return resp["stems"]


def try_session(model: str = STEMS_MODEL, explicit: str | None = None,
                ffmpeg: str | None = None) -> Session | None:
    """Return a warm Session when audio-separator is installed, else None.

    The worker starts lazily on the first `separate()` call, so callers that end up
    skipping separation (or tests that monkeypatch `separate.separate`) pay nothing.
    """
    try:
        exe = find_audio_separator(explicit)
    except AudioSeparatorError:
        return None
    return Session(exe, model, ffmpeg=ffmpeg)


def _peak(ffmpeg: str, path: str) -> float:
    """The file's sample peak, linear, or 0 for silence."""
    out = ff.run([ffmpeg, "-v", "info", "-nostats", "-i", path,
                  "-af", "astats=measure_perchannel=none", "-f", "null", "-"])
    levels = re.findall(r"Peak level dB: (-?[\d.]+|-inf)", out.stdout.decode("utf-8", "replace"))
    if not levels or levels[-1] == "-inf":
        return 0.0
    return 10 ** (float(levels[-1]) / 20)
