"""Persistent audio-separator worker kept warm across a batch.

Launched by `bejeweled.roformer.Session` using audio-separator's own Python
interpreter so PyTorch stays out of bejeweled's environment. This module imports
only the standard library and audio-separator's dependencies.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import traceback


def _open_protocol():
    """Reserve fd 1 for JSON responses and send all library stdout to stderr."""
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)


def _send(proto, payload: dict) -> None:
    proto.write(json.dumps(payload) + "\n")
    proto.flush()


# Chunks whose unscaled sample peak sits below -80 dBFS are digital silence (common in
# Atmos wide, height and surround groups outside choruses) and skip GPU inference.
_SILENCE_PEAK = 1e-4


def _install_silence_skip(separator, active_gain: list[float]) -> None:
    """Wrap RoFormer chunk inference to return zeros for silent chunks."""
    import torch

    model_inst = getattr(separator, "model_instance", None)
    if model_inst is None or not getattr(model_inst, "is_roformer", False):
        return
    orig_run = getattr(model_inst, "_run_roformer_model", None)
    if orig_run is None:
        return
    num_stems = len(model_inst.model_data_cfgdict.training.instruments)

    def _run_skip_silence(part):
        if float(part.abs().max()) < _SILENCE_PEAK * active_gain[0]:
            return torch.zeros((num_stems, *part.shape), dtype=part.dtype, device=part.device)
        return orig_run(part)

    model_inst._run_roformer_model = _run_skip_silence


def _separate_job(separator, inputs: list[str], out_dir: str, headroom_peak: float,
                  active_gain: list[float]) -> dict:
    import numpy as np
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    scaled_dir = os.path.join(out_dir, "in")
    raw_dir = os.path.join(out_dir, "raw")
    os.makedirs(scaled_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)

    gains = {}
    scaled = []
    for path in inputs:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        gain = headroom_peak / peak if peak else 1.0
        dst = os.path.join(scaled_dir, os.path.basename(path))
        sf.write(dst, audio * np.float32(gain), sr, subtype="FLOAT")
        gains[path] = gain
        scaled.append(dst)

    separator.output_dir = raw_dir
    if getattr(separator, "model_instance", None) is not None:
        separator.model_instance.output_dir = raw_dir
    for path, dst in zip(inputs, scaled):
        active_gain[0] = gains[path]
        separator.separate([dst])

    raw_files = sorted(os.listdir(raw_dir)) if os.path.isdir(raw_dir) else []
    found = {}
    for path in inputs:
        base = os.path.splitext(os.path.basename(path))[0]
        pattern = re.compile(re.escape(base) + r"_\((\w+)\)_.*\.wav$")
        stems = {}
        inv_gain = np.float32(1.0 / gains[path])
        for name in raw_files:
            match = pattern.match(name)
            if not match:
                continue
            stem = match.group(1).lower()
            out = os.path.join(out_dir, f"{base}.{stem}.wav")
            audio, sr = sf.read(os.path.join(raw_dir, name), dtype="float32", always_2d=True)
            sf.write(out, audio * inv_gain, sr, subtype="FLOAT")
            stems[stem] = out
        if not stems:
            raise RuntimeError(f"audio-separator wrote no stems for {path}")
        found[path] = stems
    return found


def main(argv: list[str] | None = None) -> int:
    proto = _open_protocol()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--sample-rate", type=int, default=44100)
    ap.add_argument("--headroom-peak", type=float, default=0.5)
    args = ap.parse_args(argv)

    try:
        from audio_separator.separator import Separator

        separator = Separator(
            log_level=logging.WARNING,
            model_file_dir=args.model_dir,
            output_dir=args.model_dir,
            output_format="WAV",
            normalization_threshold=1.0,
            sample_rate=args.sample_rate,
            use_soundfile=True,
            use_autocast=True,
            use_torch_compile=True,
        )
        separator.load_model(model_filename=args.model)
        active_gain = [1.0]
        _install_silence_skip(separator, active_gain)
    except BaseException as exc:
        _send(proto, {"ready": False, "error": f"{exc}\n{traceback.format_exc()}"})
        return 1

    _send(proto, {"ready": True})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError as exc:
            _send(proto, {"ok": False, "error": f"invalid request: {exc}"})
            continue
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd != "separate":
            _send(proto, {"ok": False, "error": f"unknown command: {cmd!r}"})
            continue
        try:
            stems = _separate_job(separator, req["inputs"], req["out_dir"],
                                  args.headroom_peak, active_gain)
            _send(proto, {"ok": True, "stems": stems})
        except BaseException as exc:
            _send(proto, {"ok": False, "error": str(exc)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
