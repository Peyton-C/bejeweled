"""Run under Stem Fission's interpreter. Only float WAV paths cross the pipe."""
import json
from pathlib import Path
import sys


def load(options):
    try:
        import torch
        from stem_fission import StemSeparator
    except (ImportError, OSError) as exc:
        raise RuntimeError("install stem-fission with matching torch and torchaudio or set "
                           f"BEJEWELED_FISSION_PYTHON to its Python ({exc})") from exc
    device = options["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.device(device).type == "cuda"
    if gpu and not torch.cuda.is_bf16_supported():
        options["dtype"] = torch.float32
    fast = options.get("quality") == "fast"
    if fast:
        options = dict(options, quality="medium")
    model = StemSeparator.from_pretrained(**options)
    if options.get("model") == "v1-Small" and (fast or gpu):
        from functools import partial
        from _fission_small import separate_song

        # Only replace the window loop. Upstream owns the model and resampling.
        model._separate_song = partial(separate_song, model, fast=fast)
        if gpu and torch.version.hip and "dtype" not in options:
            try:
                from _fission_tiles import install
            except (ImportError, OSError, RuntimeError):
                pass
            else:
                install(model)
    return model


def match_mix(audio, stems):
    # Sum in the same order as the four Small separator outputs. Do this
    # after resampling so the correction includes the round trip to 44.1 kHz.
    total = sum(stems[name] for name in ("drums", "bass", "other", "vocals"))
    share = (audio - total) * 0.25
    return {name: stem + share for name, stem in stems.items()}


def separate(model, path, out, mixture_consistency=False, vocals_only=False):
    import torch
    from stem_fission import load_audio, save_wav

    audio, rate = load_audio(path)
    stems = model.separate(audio.contiguous(), rate)
    if mixture_consistency:
        stems = match_mix(audio, stems)
    Path(out).mkdir(parents=True, exist_ok=True)
    files = {}
    for name in (("vocals",) if vocals_only else model.stems):
        stem = stems[name]
        if stem.shape != audio.shape or not torch.isfinite(stem).all():
            raise ValueError(f"invalid {name} output for {path}")
        files[name] = str(Path(out) / f"{name}.wav")
        save_wav(files[name], stem, rate)
    return files


if __name__ == "__main__":
    # Keep library diagnostics out of the protocol, including download progress.
    from _worker import open_protocol, send

    pipe = open_protocol()
    model = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if model is None:
                model = load(request)
                result = {"ready": True}
            else:
                result = separate(model, **request)
        except Exception as exc:
            result = {"error": "\n".join([str(exc), *getattr(exc, "__notes__", [])])}
        send(pipe, result)
        if model is None:
            break
