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
    if torch.device(device).type == "cuda" and not torch.cuda.is_bf16_supported():
        options["dtype"] = torch.float32
    return StemSeparator.from_pretrained(**options)


def separate(model, path, out):
    import torch
    from stem_fission import load_audio, save_wav

    audio, rate = load_audio(path)
    stems = model.separate(audio.contiguous(), rate)
    Path(out).mkdir(parents=True, exist_ok=True)
    files = {}
    for name in model.stems:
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
