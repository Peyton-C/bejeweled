"""Windowing for v1 Small inside the isolated Stem Fission worker."""


def windows(samples, chunk, margin, fast):
    """Return the reflected padding and starts in the padded signal."""
    pad = margin if samples > 2 * margin else 0
    starts = list(range(0, samples + pad, chunk - margin))
    # A short tail gives the encoder little context. At 500 ms overlap on
    # Say So, a full final window cut the last second's error by 9.45 dB.
    if fast and len(starts) > 1 and samples + 2 * pad - starts[-1] < chunk // 2:
        starts[-1] = samples + 2 * pad - chunk
    return pad, starts


def separate_song(model, mixture, *, fast):
    """Keep upstream resampling, chunk inference and stem selection intact."""
    import torch
    from stem_fission.pipeline import CHUNK_LENGTH

    chunk = CHUNK_LENGTH
    # Fast overlaps 250 ms of each eight-second window.
    margin = chunk // 32 if fast else chunk - chunk // model.overlap
    samples = mixture.shape[-1]
    pad, starts = windows(samples, chunk, margin, fast)
    audio = torch.nn.functional.pad(mixture, (pad, pad), mode="reflect")
    names = [name for group in model.separators for name in group]
    output = torch.empty(len(names), *audio.shape)
    device = model.device

    # Keep at most eight windows on the device, regardless of track length.
    # Carry the unnormalized overlap so block boundaries do not change rounding.
    carry = None
    for first in range(0, len(starts), 8):
        stop = min(first + 8, len(starts))
        base = starts[first]
        block = audio[:, base:starts[stop - 1] + chunk].to(device)
        length = block.shape[-1]
        total = torch.zeros(len(names), *block.shape, device=device)
        weight = torch.zeros(length, device=device)
        if carry is not None:
            tail, weights = carry
            total[..., :len(weights)] = tail
            weight[:len(weights)] = weights
        for i in range(first, stop):
            start = starts[i] - base
            part = block[:, start:start + chunk]
            size = part.shape[-1]
            if fast:
                win = torch.ones(size, device=device)
                if i:
                    fade = starts[i - 1] + chunk - starts[i]
                    win[:fade] = torch.linspace(0, 1, fade, device=device)
                if i + 1 < len(starts):
                    fade = starts[i] + chunk - starts[i + 1]
                    # Pulling the tail back can put its start inside this
                    # window's fade-in. Preserve both ramps at that join.
                    win[-fade:] *= torch.linspace(1, 0, fade, device=device)
            else:
                win = model._window(size, i == 0, starts[i] + size == audio.shape[-1])
            total[..., start:start + size] += win * model._separate_chunk(part)
            weight[start:start + size] += win
        end = starts[stop] - base if stop < len(starts) else length
        output[..., base:base + end] = (total[..., :end] / weight[:end]).cpu()
        if stop < len(starts):
            carry = total[..., end:].clone(), weight[end:].clone()
    return dict(zip(names, output[..., pad:pad + samples]))
