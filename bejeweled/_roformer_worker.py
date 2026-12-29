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


def _install_hooks(separator, state: dict, sample_rate: int) -> None:
    """Install silent-chunk skipping and single-write output rescaling on RoFormer."""
    import numpy as np
    import soundfile as sf
    import torch

    model_inst = getattr(separator, "model_instance", None)
    if model_inst is None or not getattr(model_inst, "is_roformer", False):
        return

    orig_run = getattr(model_inst, "_run_roformer_model", None)
    if orig_run is not None:
        num_stems = len(model_inst.model_data_cfgdict.training.instruments)

        def _run_skip_silence(part):
            if float(part.abs().max()) < _SILENCE_PEAK * state["gain"]:
                return torch.zeros((num_stems, *part.shape), dtype=part.dtype, device=part.device)
            return orig_run(part)

        model_inst._run_roformer_model = _run_skip_silence

    # Write each rescaled float32 stem directly to out_dir instead of writing raw WAVs
    # and reading all six back from disk just to multiply by 1 / gain.
    def _direct_final_process(stem_path, source, stem_name):
        stem = stem_name.lower()
        out = os.path.join(state["out_dir"], f"{state['base']}.{stem}.wav")
        arr = np.ascontiguousarray(source, dtype=np.float32) * np.float32(1.0 / state["gain"])
        sf.write(out, arr, sample_rate, subtype="FLOAT")
        state["stems"][stem] = out
        return {stem_name: source}

    model_inst.final_process = _direct_final_process


def _separate_job(separator, inputs: list[str], out_dir: str, headroom_peak: float,
                  state: dict) -> dict:
    import numpy as np
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    scaled_dir = os.path.join(out_dir, "in")
    os.makedirs(scaled_dir, exist_ok=True)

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

    found = {}
    for path, dst in zip(inputs, scaled):
        base = os.path.splitext(os.path.basename(path))[0]
        state["out_dir"] = out_dir
        state["base"] = base
        state["gain"] = gains[path]
        state["stems"] = {}
        separator.output_dir = out_dir
        if getattr(separator, "model_instance", None) is not None:
            separator.model_instance.output_dir = out_dir
        separator.separate([dst])
        if not state["stems"]:
            raise RuntimeError(f"audio-separator wrote no stems for {path}")
        found[path] = dict(sorted(state["stems"].items()))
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
        import torch
        from audio_separator.separator import Separator

        # Native fp16 matches autocast SDR to 0.00 dB on BS-Roformer-SW (median null
        # -60.5 dB) while cutting load, compile warmup and warm inference time on ROCm.
        # audio-separator only supports native fp16 on CUDA/ROCm and MPS, so CPU stays
        # on autocast.
        use_native_fp16 = bool(
            torch.cuda.is_available()
            or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        )
        separator = Separator(
            log_level=logging.WARNING,
            model_file_dir=args.model_dir,
            output_dir=args.model_dir,
            output_format="WAV",
            normalization_threshold=1.0,
            sample_rate=args.sample_rate,
            use_soundfile=True,
            use_autocast=not use_native_fp16,
            use_native_fp16=use_native_fp16,
            use_torch_compile=True,
        )
        separator.load_model(model_filename=args.model)
        state: dict = {"out_dir": args.model_dir, "base": "", "gain": 1.0, "stems": {}}
        _install_hooks(separator, state, args.sample_rate)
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
                                  args.headroom_peak, state)
            _send(proto, {"ok": True, "stems": stems})
        except BaseException as exc:
            _send(proto, {"ok": False, "error": str(exc)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
