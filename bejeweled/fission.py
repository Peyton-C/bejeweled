"""Stem Fission runs in its own Python so its torch build can match the GPU."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from . import demucs as dm
from ._worker import worker_python

MODELS = {"fission-small": "v1-Small", "fission-large": "v1-Large"}
QUALITIES = ("fast", "medium", "high", "highest")
DEFAULTS = {"fission-small": "medium", "fission-large": "highest"}


def resolve_quality(separator: str, quality: str | None = None) -> str | None:
    if separator not in MODELS:
        if quality is not None:
            raise ValueError("quality applies only to Stem Fission")
        return None
    if quality is None:
        return DEFAULTS[separator]
    if quality == "fast" and separator != "fission-small":
        raise ValueError("fast quality applies only to Stem Fission Small")
    if quality not in QUALITIES:
        raise ValueError(f"unknown Stem Fission quality {quality!r}, expected {', '.join(QUALITIES)}")
    return quality


def resolve_consistency(separator: str, value: bool | None) -> bool:
    if value is not None and not isinstance(value, bool):
        raise ValueError("mixture_consistency must be a boolean")
    if value and separator != "fission-small":
        raise ValueError("mixture consistency applies only to Stem Fission Small")
    return bool(value)


def description(separator: str, quality: str, mixture_consistency: bool = False) -> str:
    setting = ", mixture consistency" if mixture_consistency else ""
    return f"Stem Fission {MODELS[separator]} ({quality}{setting})"


def _python() -> str:
    explicit = os.environ.get("BEJEWELED_FISSION_PYTHON")
    if explicit:
        python = shutil.which(os.path.expanduser(explicit))
        if not python:
            raise RuntimeError(f"BEJEWELED_FISSION_PYTHON is not executable: {explicit}")
        return python
    # uv tool links the entry point into PATH. Resolve that link, but keep the
    # interpreter's own symlink intact or Python will leave the virtualenv.
    exe = shutil.which("stem-fission")
    if exe:
        interpreter = worker_python(exe, "stem_fission")
        if interpreter:
            return interpreter
        python = Path(exe).resolve().with_name("python.exe" if os.name == "nt" else "python")
        if python.is_file():
            return str(python)
    return sys.executable


class Session:
    """One lazily loaded model per job, including all groups and batch items."""

    def __init__(self, separator: str, quality: str | None = None,
                 device: str | None = None, vocals_only: bool = False,
                 mixture_consistency: bool = False):
        self.quality = resolve_quality(separator, quality)
        self.mixture_consistency = resolve_consistency(separator, mixture_consistency)
        self.vocals_only = vocals_only
        weights = os.environ.get("BEJEWELED_FISSION_WEIGHTS")
        self.options = dict(model=MODELS[separator], quality=self.quality, device=device,
                            stems=["vocals"] if vocals_only and not mixture_consistency else None,
                            weights_dir=os.path.expanduser(weights) if weights else None)
        self.proc: subprocess.Popen | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        if self.proc is not None:
            proc, self.proc = self.proc, None
            with proc:
                proc.stdin.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def _request(self, request: dict) -> dict:
        try:
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except OSError as exc:
            raise RuntimeError(f"Stem Fission worker failed: {exc}") from exc
        if not line:
            raise RuntimeError(f"Stem Fission worker stopped (status {self.proc.wait()})")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(f"Stem Fission: {result['error']}")
        return result

    def separate(self, inputs: list[str], out_dir: str, progress=None) -> dict[str, dict[str, str]]:
        if progress:
            progress(0, len(inputs))
        if self.proc is not None and self.proc.poll() is not None:
            self.close()
        if self.proc is None:
            worker = Path(__file__).with_name("_fission_worker.py")
            try:
                self.proc = subprocess.Popen(
                    [_python(), "-u", str(worker)], text=True, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, env=dm.environment(),
                )
            except OSError as exc:
                raise RuntimeError(f"could not start Stem Fission: {exc}") from exc
            try:
                self._request(self.options)
            except BaseException:
                self.close()
                raise
        found = {}
        for i, path in enumerate(inputs):
            found[path] = self._request(dict(
                path=path, out=os.path.join(out_dir, str(i)),
                mixture_consistency=self.mixture_consistency, vocals_only=self.vocals_only,
            ))
            if progress:
                progress(i + 1, len(inputs))
        return found
