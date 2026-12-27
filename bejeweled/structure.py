"""Audio-based song structure analysis using allin1's model without allin1, natten or madmom.

Predicts section boundaries and functional labels (intro, verse, chorus, bridge,
instrumental, outro) directly from a stem file's four stems. Because a .stem.mp4 already
carries separated drums, bass, other and vocals, Demucs is skipped altogether.

The model architecture matches mir-aidj/all-in-one (MIT) and loads its pretrained Harmonix
checkpoints (taejunkim/allinone on Hugging Face, CC-BY-NC-SA-4.0) with weights_only=True.
1D and 2D dilated neighborhood attention are implemented in plain PyTorch, matching
NATTEN's window clamping and relative position bias indexing exactly, and the 81-bin
logarithmic spectrogram matches madmom's filterbank in numpy alone.
"""
from __future__ import annotations

import functools
import os
import tempfile
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from pcmusic import audio as pcm_audio
from pcmusic import stemfile
from pcmusic.sections import Section

# Spectrogram parameters fixed by allin1's Harmonix checkpoints
SAMPLE_RATE = 44_100
FRAME_SIZE = 2048
HOP_SIZE = 441  # 100 fps
FPS = 100
NUM_BANDS = 12
FMIN = 30.0
FMAX = 17_000.0
FREF = 440.0

# Order the allin1 model expects its four instrument channels in: NOT NI's order
MODEL_STEMS = ("bass", "drums", "other", "vocals")
# Fallback 1-based audio stream indices in an NI .stem.mp4 (0 is Mix, 1..4 Drums/Bass/Other/Vocals)
_NI_MODEL_STREAMS = (2, 1, 3, 4)

HARMONIX_LABELS = (
    "start",
    "end",
    "intro",
    "outro",
    "break",
    "bridge",
    "inst",
    "solo",
    "verse",
    "chorus",
)

# Harmonix functional labels mapped onto pcmusic.sections parts. `start` and `end` mark
# leading and trailing silence in Harmonix Set and are dropped so cues start on the music.
LABEL_TO_PART = {
    "intro": "Intro",
    "outro": "Outro",
    "verse": "Verse",
    "chorus": "Chorus",
    "bridge": "Bridge",
    "inst": "Instrumental",
    "solo": "Instrumental",
    "break": "Instrumental",
}

HF_BASE_URL = "https://huggingface.co/taejunkim/allinone/resolve/main"
CHECKPOINTS = {
    "harmonix-fold0": "harmonix-fold0-0vra4ys2.pth",
    "harmonix-fold1": "harmonix-fold1-3ozjhtsj.pth",
    "harmonix-fold2": "harmonix-fold2-gmgo0nsy.pth",
    "harmonix-fold3": "harmonix-fold3-i92b7m8p.pth",
    "harmonix-fold4": "harmonix-fold4-1bql5qo0.pth",
    "harmonix-fold5": "harmonix-fold5-x4z5zeef.pth",
    "harmonix-fold6": "harmonix-fold6-x7t226rq.pth",
    "harmonix-fold7": "harmonix-fold7-qwwskhg6.pth",
}
DEFAULT_MODEL = "harmonix-all"
# 12 seconds past and future at 100 fps, as allin1's functional postprocessor uses
_PEAK_WINDOW = 12 * FPS
_MIN_HOPS_PER_BEAT = 24
# Leading/trailing boundary slivers shorter than this are dropped before making cues,
# as allin1's postprocessor always inserts 0.0 and duration around the real boundaries
_MIN_EDGE_SECONDS = 2.0
# A short non-intro segment right before an intro (e.g. a 3s lead-in labelled verse)
# is dropped so the song opens cleanly on Intro
_MAX_PRE_INTRO_SECONDS = 5.0


class StructureError(RuntimeError):
    """Audio structure could not be analysed, or PyTorch is not installed."""


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    label: str


# -------------------------------------------------------------------- spectrogram

@functools.cache
def _log_filterbank(
    frame_size: int = FRAME_SIZE,
    sample_rate: int = SAMPLE_RATE,
    num_bands: int = NUM_BANDS,
    fmin: float = FMIN,
    fmax: float = FMAX,
    fref: float = FREF,
) -> np.ndarray:
    """Area-normalised triangular logarithmic filterbank matching madmom's LogarithmicFilterbank.

    Returns shape (num_fft_bins, num_filters), which is (1024, 81) for allin1's settings.
    """
    num_fft_bins = frame_size >> 1  # madmom omits the Nyquist bin by default
    bin_freqs = np.fft.fftfreq(frame_size, 1.0 / sample_rate)[:num_fft_bins]

    left = np.floor(np.log2(float(fmin) / fref) * num_bands)
    right = np.ceil(np.log2(float(fmax) / fref) * num_bands)
    freqs = fref * (2.0 ** (np.arange(left, right) / float(num_bands)))
    freqs = freqs[np.searchsorted(freqs, fmin):]
    freqs = freqs[:np.searchsorted(freqs, fmax, side="right")]

    # Closest FFT bin for each log frequency, deduplicated (madmom unique_filters=True)
    idx = np.clip(np.searchsorted(bin_freqs, freqs), 1, num_fft_bins - 1)
    idx -= (freqs - bin_freqs[idx - 1]) < (bin_freqs[idx] - freqs)
    bins = np.unique(idx)

    filters = np.zeros((num_fft_bins, len(bins) - 2), dtype=np.float32)
    for col in range(len(bins) - 2):
        start, center, stop = int(bins[col]), int(bins[col + 1]), int(bins[col + 2])
        if stop - start < 2:
            center, stop = start, start + 1
        rel_c, rel_s = center - start, stop - start
        tri = np.zeros(rel_s, dtype=np.float64)
        tri[:rel_c] = np.linspace(0.0, 1.0, rel_c, endpoint=False)
        tri[rel_c:] = np.linspace(1.0, 0.0, rel_s - rel_c, endpoint=False)
        total = tri.sum()
        if total > 0:
            tri /= total
        filters[start:stop, col] = tri.astype(np.float32)
    return filters


def stem_spectrogram(mono: np.ndarray) -> np.ndarray:
    """Log-filtered magnitude spectrogram of one 44.1 kHz mono stem, shape (frames, 81).

    Matches madmom's FramedSignal(2048, fps=100, origin='center', end='normal') ->
    STFT(hanning, include_nyquist=False) -> LogarithmicFilterbank(12, 30..17000, norm=True)
    -> log10(spec + 1).
    """
    mono = np.asarray(mono, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    if not len(mono):
        return np.zeros((0, _log_filterbank().shape[1]), dtype=np.float32)

    num_frames = int(np.ceil(len(mono) / float(HOP_SIZE)))
    half = FRAME_SIZE // 2
    # Pad so frame i is centred on sample i * HOP_SIZE, matching madmom's origin=0
    needed = (num_frames - 1) * HOP_SIZE + FRAME_SIZE - half
    pad_right = max(0, needed - len(mono))
    padded = np.pad(mono, (half, pad_right))
    frames = sliding_window_view(padded, FRAME_SIZE)[::HOP_SIZE][:num_frames]

    window = np.hanning(FRAME_SIZE).astype(np.float32)
    fb = _log_filterbank()
    out = np.empty((num_frames, fb.shape[1]), dtype=np.float32)
    # Chunked so a 10-minute track never holds a huge complex STFT in memory at once
    for start in range(0, num_frames, 1024):
        chunk = frames[start:start + 1024] * window
        mag = np.abs(np.fft.rfft(chunk, axis=1)[:, :-1]).astype(np.float32)
        out[start:start + 1024] = np.log10(mag @ fb + 1.0)
    return out


def extract_spectrograms(stems: dict[str, np.ndarray]) -> np.ndarray:
    """Stack the four stems' spectrograms in MODEL_STEMS order, shape (4, frames, 81)."""
    by_lower = {name.lower(): audio for name, audio in stems.items()}
    missing = [name for name in MODEL_STEMS if name not in by_lower]
    if missing:
        raise StructureError(f"missing stem(s) for structure analysis: {', '.join(missing)}")
    specs = [stem_spectrogram(by_lower[name]) for name in MODEL_STEMS]
    length = min(len(s) for s in specs)
    if not length:
        raise StructureError("stems contain no audio")
    return np.stack([s[:length] for s in specs], axis=0)


# ------------------------------------------------------------------ model (torch)

def _torch():
    try:
        import torch
    except ImportError as e:
        raise StructureError(
            "audio structure analysis needs PyTorch, install bejeweled with the grid "
            "extra: uv sync --extra grid"
        ) from e
    return torch


@functools.lru_cache(maxsize=64)
def _na_indices_cached(length: int, kernel_size: int, dilation: int, device_str: str):
    torch = _torch()
    device = torch.device(device_str)
    half = kernel_size // 2
    i = torch.arange(length, device=device)
    if dilation <= 1:
        ni = (i - half).clamp(min=0) + (i + half >= length).long() * (length - i - half - 1)
        pi = half + (i < half).long() * (half - i) + (i + half >= length).long() * (length - i - 1 - half)
    else:
        imodd = i % dilation
        a = (length // dilation) * dilation
        b = length - a
        hi = torch.where(imodd < b, length - b + imodd - 2 * half * dilation, a + imodd - kernel_size * dilation)
        ni = torch.where(i - half * dilation < 0, imodd, torch.where(i + half * dilation >= length, hi, i - half * dilation))
        pi = torch.where(
            i - half * dilation < 0,
            kernel_size - 1 - (i // dilation),
            torch.where(i + half * dilation >= length, (length - i - 1) // dilation, half),
        )
    k = torch.arange(kernel_size, device=device)
    return ni[:, None] + k[None, :] * dilation, pi[:, None] + k[None, :]


def _na_indices(length: int, kernel_size: int, dilation: int, device):
    """Exact NATTEN key indices and relative position bias indices, each shape (length, kernel_size).

    Matches SHI-Labs/NATTEN's `get_window_start` and `get_pb_start`, including edge
    clamping for dilated windows.
    """
    return _na_indices_cached(length, kernel_size, dilation, str(device))


def na1d_qk_rpb(query, key, rpb, kernel_size: int, dilation: int):
    """1D neighborhood QK^T + RPB: (B, H, L, D) -> (B, H, L, K)."""
    idx, pb = _na_indices(query.shape[2], kernel_size, dilation, query.device)
    key_win = key[:, :, idx, :]
    return (query.unsqueeze(-2) * key_win).sum(dim=-1) + rpb[:, pb]


def na1d_av(attn, value, kernel_size: int, dilation: int):
    """1D neighborhood attention-weighted values: (B, H, L, K), (B, H, L, D) -> (B, H, L, D)."""
    idx, _ = _na_indices(value.shape[2], kernel_size, dilation, value.device)
    val_win = value[:, :, idx, :]
    return (attn.unsqueeze(-1) * val_win).sum(dim=-2)


def na2d_qk_rpb(query, key, rpb, kernel_size: int, dilation: int):
    """2D neighborhood QK^T + RPB: (B, H, Ht, Wt, D) -> (B, H, Ht, Wt, K*K)."""
    torch = _torch()
    b, heads, height, width, _ = query.shape
    idx_h, pb_h = _na_indices(height, kernel_size, dilation, query.device)
    idx_w, pb_w = _na_indices(width, kernel_size, dilation, query.device)
    if height == kernel_size and dilation == 1:
        # In allin1's instrument layer, 4 stems padded to 5 means every height position
        # attends to all 0..4 height positions, so one matmul per kw avoids 5x copies
        # along the long time axis (measured 7.7x faster on CPU).
        q_t = query.permute(0, 1, 3, 2, 4).contiguous()
        k_t = key.permute(0, 1, 3, 2, 4).contiguous()
        scores = torch.empty((b, heads, width, height, kernel_size, kernel_size),
                             dtype=query.dtype, device=query.device)
        for kw in range(kernel_size):
            scores[..., kw] = torch.matmul(q_t, k_t[:, :, idx_w[:, kw]].transpose(-1, -2))
        bias = rpb[:, pb_h][..., pb_w].permute(0, 3, 1, 2, 4)
        return (scores + bias).permute(0, 1, 3, 2, 4, 5).reshape(
            b, heads, height, width, kernel_size * kernel_size)
    scores = torch.empty((b, heads, height, width, kernel_size, kernel_size),
                         dtype=query.dtype, device=query.device)
    for kh in range(kernel_size):
        k_row = key[:, :, idx_h[:, kh], :, :]
        k_win = k_row[:, :, :, idx_w, :]
        bias_kh = rpb[:, pb_h[:, kh][:, None, None], pb_w[None, :, :]]
        scores[..., kh, :] = (query.unsqueeze(-2) * k_win).sum(dim=-1) + bias_kh
    return scores.reshape(b, heads, height, width, kernel_size * kernel_size)


def na2d_av(attn, value, kernel_size: int, dilation: int):
    """2D neighborhood attention-weighted values: (B, H, Ht, Wt, K*K) -> (B, H, Ht, Wt, D)."""
    torch = _torch()
    b, heads, height, width, _ = value.shape
    idx_h, _ = _na_indices(height, kernel_size, dilation, value.device)
    idx_w, _ = _na_indices(width, kernel_size, dilation, value.device)
    if height == kernel_size and dilation == 1:
        weights = attn.reshape(b, heads, height, width, kernel_size, kernel_size).permute(
            0, 1, 3, 2, 4, 5).contiguous()
        v_t = value.permute(0, 1, 3, 2, 4).contiguous()
        out = torch.zeros_like(v_t)
        for kw in range(kernel_size):
            out += torch.matmul(weights[..., kw], v_t[:, :, idx_w[:, kw]])
        return out.permute(0, 1, 3, 2, 4).contiguous()
    weights = attn.reshape(b, heads, height, width, kernel_size, kernel_size)
    out = torch.zeros_like(value)
    for kh in range(kernel_size):
        v_row = value[:, :, idx_h[:, kh], :, :]
        v_win = v_row[:, :, :, idx_w, :]
        out += (weights[..., kh, :].unsqueeze(-1) * v_win).sum(dim=-2)
    return out


def _build_model(cfg: dict):
    """Construct the AllInOne nn.Module matching mir-aidj/all-in-one's state_dict keys."""
    import math
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    activations = {
        "relu": nn.ReLU, "elu": nn.ELU, "gelu": nn.GELU,
        "selu": nn.SELU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid,
    }
    act_conv = activations[cfg["act_conv"]]
    act_tf = activations[cfg["act_transformer"]]
    num_inst = cfg["data"]["num_instruments"]
    num_labels = cfg["data"]["num_labels"]
    dim = cfg["dim_embed"]
    eps = cfg.get("layer_norm_eps", 1e-5)
    qkv_bias = cfg.get("qkv_bias", True)
    mlp_ratio = cfg.get("mlp_ratio", 4.0)

    class Embeddings(nn.Module):
        def __init__(self):
            super().__init__()
            first = dim // 2
            self.act_fn = act_conv()
            self.conv0 = nn.Conv2d(1, first, (3, 3), padding=(1, 0))
            self.pool0 = nn.MaxPool2d((1, 3), (1, 3))
            self.conv1 = nn.Conv2d(first, dim, (1, 12))
            self.pool1 = nn.MaxPool2d((1, 3), (1, 3))
            self.conv2 = nn.Conv2d(dim, dim, (3, 3), padding=(1, 0))
            self.pool2 = nn.MaxPool2d((1, 3), (1, 3))
            self.norm = nn.LayerNorm(dim)

        def forward(self, x):
            x = self.act_fn(self.pool0(self.conv0(x)))
            x = self.act_fn(self.pool1(self.conv1(x)))
            x = self.act_fn(self.pool2(self.conv2(x)))
            return self.norm(x.squeeze(-1).permute(0, 2, 1))

    class SelfNA(nn.Module):
        def __init__(self, heads: int, kernel_size: int, dilation: int, is_2d: bool):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.kernel_size = kernel_size
            self.dilation = dilation
            self.is_2d = is_2d
            self.query = nn.Linear(dim, dim, bias=qkv_bias)
            self.key = nn.Linear(dim, dim, bias=qkv_bias)
            self.value = nn.Linear(dim, dim, bias=qkv_bias)
            span = 2 * kernel_size - 1
            shape = (heads, span, span) if is_2d else (heads, span)
            self.rpb = nn.Parameter(torch.zeros(*shape))

        def _split(self, x):
            x = x.view(*x.shape[:-1], self.heads, self.head_dim)
            return x.permute(0, 3, 1, 2, 4) if self.is_2d else x.permute(0, 2, 1, 3)

        def forward(self, x):
            q = self._split(self.query(x)) / math.sqrt(self.head_dim)
            k = self._split(self.key(x))
            v = self._split(self.value(x))
            if self.is_2d:
                scores = na2d_qk_rpb(q, k, self.rpb, self.kernel_size, self.dilation)
                ctx = na2d_av(scores.softmax(dim=-1), v, self.kernel_size, self.dilation)
                ctx = ctx.permute(0, 2, 3, 1, 4).contiguous()
            else:
                scores = na1d_qk_rpb(q, k, self.rpb, self.kernel_size, self.dilation)
                ctx = na1d_av(scores.softmax(dim=-1), v, self.kernel_size, self.dilation)
                ctx = ctx.permute(0, 2, 1, 3).contiguous()
            return ctx.view(*ctx.shape[:-2], dim)

    class DenseOut(nn.Module):
        def __init__(self, dim_in: int, dim_out: int, act=None):
            super().__init__()
            self.dense = nn.Linear(dim_in, dim_out)
            self.act = act

        def forward(self, x):
            x = self.dense(x)
            return self.act(x) if self.act is not None else x

    class NAModule(nn.Module):
        def __init__(self, heads: int, kernel_size: int, dilation: int, is_2d: bool):
            super().__init__()
            self.self = SelfNA(heads, kernel_size, dilation, is_2d)
            self.output = DenseOut(dim, dim)

        def forward(self, x):
            return self.output(self.self(x))

    class DinatLayer(nn.Module):
        def __init__(self, heads: int, kernel_size: int, dilation: int,
                     is_2d: bool, double_attention: bool):
            super().__init__()
            self.is_2d = is_2d
            self.double_attention = double_attention
            self.window_size = kernel_size * dilation * (2 if double_attention else 1)
            self.layernorm_before = nn.LayerNorm(dim, eps=eps)
            dim_after = dim * 2 if double_attention else dim
            self.layernorm_after = nn.LayerNorm(dim_after, eps=eps)
            self.intermediate = DenseOut(dim_after, int(dim_after * mlp_ratio), act_tf())
            self.output = DenseOut(int(dim_after * mlp_ratio), dim)
            self.attention = NAModule(heads, kernel_size, dilation, is_2d)
            self.attention2 = (NAModule(heads, kernel_size, dilation * 2, is_2d)
                               if double_attention else None)

        def forward(self, x):
            shortcut = x
            h = self.layernorm_before(x)
            if self.is_2d:
                _, ht, wt, _ = h.shape
                pad_r = max(0, self.window_size - wt)
                pad_b = max(0, self.window_size - ht)
                if pad_r or pad_b:
                    h = F.pad(h, (0, 0, 0, pad_r, 0, pad_b))
            else:
                _, t, _ = h.shape
                pad_r = max(0, self.window_size - t)
                if pad_r:
                    h = F.pad(h, (0, 0, 0, pad_r))

            branches = []
            for attn in (self.attention, self.attention2):
                if attn is None:
                    continue
                out = attn(h)
                if self.is_2d and (pad_r or pad_b):
                    out = out[:, :ht, :wt, :].contiguous()
                elif not self.is_2d and pad_r:
                    out = out[:, :t, :].contiguous()
                branches.append(shortcut + out)

            if self.double_attention:
                merged = torch.cat(branches, dim=-1)
                shortcut = (branches[0] + branches[1]) * 0.5
            else:
                merged = shortcut = branches[0]
            return shortcut + self.output(self.intermediate(self.layernorm_after(merged)))

    class Block(nn.Module):
        def __init__(self, dilation: int):
            super().__init__()
            heads = cfg["num_heads"]
            ks = cfg["kernel_size"]
            self.inst_attn = cfg.get("instrument_attention", True)
            self.timelayer = DinatLayer(heads, ks, dilation, is_2d=False,
                                        double_attention=cfg.get("double_attention", True))
            self.instlayer = DinatLayer(heads, 5, 1, is_2d=self.inst_attn,
                                        double_attention=False)

        def forward(self, x):
            nk, t, c = x.shape
            n = nk // num_inst
            x = self.timelayer(x)
            if self.inst_attn:
                x = self.instlayer(x.reshape(n, num_inst, t, c)).reshape(nk, t, c)
            else:
                x = self.instlayer(x)
            return x

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            factor = cfg["dilation_factor"]
            dmax = cfg["dilation_max"]
            self.layers = nn.ModuleList(
                [Block(min(factor ** i, dmax)) for i in range(cfg["depth"])]
            )

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    class Head(nn.Module):
        def __init__(self, classes: int):
            super().__init__()
            self.classifier = nn.Linear(num_inst * dim, classes)

        def forward(self, x):
            b, k, t, c = x.shape
            logits = self.classifier(x.permute(0, 2, 1, 3).reshape(b, t, k * c)).permute(0, 2, 1)
            return logits.squeeze(1) if logits.shape[1] == 1 else logits

    class AllInOne(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = Embeddings()
            self.encoder = Encoder()
            self.norm = nn.LayerNorm(dim, eps=eps)
            self.beat_classifier = Head(1)
            self.downbeat_classifier = Head(1)
            self.section_classifier = Head(1)
            self.function_classifier = Head(num_labels)

        def forward(self, inputs):
            n, k, t, f = inputs.shape
            h = self.embeddings(inputs.reshape(n * k, 1, t, f))
            h = self.norm(self.encoder(h).reshape(n, k, t, -1))
            return self.section_classifier(h), self.function_classifier(h)

    return AllInOne()


# ------------------------------------------------------------------ checkpoints

def cache_dir() -> str:
    """Where downloaded allin1 checkpoints are stored."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif os.uname().sysname == "Darwin":
        base = os.path.expanduser("~/Library/Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "bejeweled", "allin1")


def _checkpoint_path(name: str, directory: str | None = None) -> str:
    import requests

    filename = CHECKPOINTS[name]
    folder = directory or cache_dir()
    path = os.path.join(folder, filename)
    if os.path.isfile(path):
        return path
    os.makedirs(folder, exist_ok=True)
    url = f"{HF_BASE_URL}/{filename}"
    try:
        r = requests.get(url, timeout=120)
        r.raise_for_status()
    except Exception as e:
        raise StructureError(f"could not download {name} checkpoint: {e}") from e
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{filename}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(r.content)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path


@functools.cache
def _load_models(model_name: str, device: str, directory: str | None = None):
    torch = _torch()
    names = tuple(CHECKPOINTS) if model_name == "harmonix-all" else (model_name,)
    if any(name not in CHECKPOINTS for name in names):
        raise ValueError(f"unknown structure model {model_name!r}, expected 'harmonix-all' "
                         f"or one of {', '.join(CHECKPOINTS)}")
    models = []
    for name in names:
        ckpt = torch.load(_checkpoint_path(name, directory), map_location=device, weights_only=True)
        model = _build_model(ckpt["config"]).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval()
        models.append(model)
    return tuple(models)


# --------------------------------------------------------------- postprocessing

def _local_maxima(values: np.ndarray, filter_size: int) -> np.ndarray:
    """Keep only values equal to the maximum within `filter_size` frames around them."""
    half = filter_size // 2
    padded = np.pad(values, (half, half), mode="constant", constant_values=-np.inf)
    windows = sliding_window_view(padded, filter_size)
    mask = values == windows.max(axis=-1)
    return np.where(mask, values, 0.0)


def _peak_picking(activation: np.ndarray, window_past: int = _PEAK_WINDOW,
                  window_future: int = _PEAK_WINDOW) -> np.ndarray:
    """allin1's boundary peak picker: local maxima above the local past/future mean."""
    window_size = window_past + window_future + 1
    padded = np.pad(activation, (window_past, window_future), mode="constant")
    max_filter = sliding_window_view(padded, window_size)
    local_max = (activation == max_filter.max(axis=-1)) & (activation > 0)

    past = sliding_window_view(padded[:-(window_future + 1)], window_past).mean(axis=-1)
    future = sliding_window_view(padded[window_past + 1:], window_future).mean(axis=-1)
    strength = activation - 0.5 * (past + future)
    return np.where(local_max, strength, 0.0)


def postprocess(section_logits: np.ndarray, function_logits: np.ndarray) -> list[Segment]:
    """Turn framewise logits into non-overlapping labelled segments.

    `section_logits` has shape (T,) and `function_logits` has shape (10, T) at 100 fps.
    """
    raw_sec = 1.0 / (1.0 + np.exp(-np.clip(section_logits, -60.0, 60.0)))
    shifted = function_logits - function_logits.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    prob_func = exp / exp.sum(axis=0, keepdims=True)

    prob_sec = _local_maxima(raw_sec, filter_size=4 * _MIN_HOPS_PER_BEAT + 1)
    candidates = _peak_picking(prob_sec, _PEAK_WINDOW, _PEAK_WINDOW)
    boundary = candidates > 0.0

    indices = np.flatnonzero(boundary)
    times = indices * (HOP_SIZE / SAMPLE_RATE)
    duration = len(raw_sec) * (HOP_SIZE / SAMPLE_RATE)
    if not len(times) or times[0] != 0.0:
        times = np.insert(times, 0, 0.0)
    if times[-1] != duration:
        times = np.append(times, duration)

    splits = indices[indices > 0]
    parts = np.split(prob_func, splits, axis=1)
    labels = [HARMONIX_LABELS[int(part.mean(axis=1).argmax())] for part in parts]
    return [Segment(float(start), float(end), label)
            for start, end, label in zip(times[:-1], times[1:], labels)]


def to_sections(segments: list[Segment]) -> list[Section]:
    """Convert Harmonix segments to pcmusic Section objects, dropping silence and edge slivers."""
    kept = [seg for seg in segments if seg.label in LABEL_TO_PART]
    # allin1 inserts 0.0 and duration around its first and last boundary peaks, which
    # can create tiny leading or trailing slivers (e.g. 0.00-0.02s intro before verse)
    while len(kept) > 1 and (kept[0].end - kept[0].start) < _MIN_EDGE_SECONDS:
        kept.pop(0)
    while len(kept) > 1 and (kept[-1].end - kept[-1].start) < _MIN_EDGE_SECONDS:
        kept.pop()
    # A short lead-in mislabelled as verse/chorus right before an intro belongs to the intro
    if (len(kept) > 1 and kept[0].label != "intro" and kept[1].label == "intro"
            and (kept[0].end - kept[0].start) < _MAX_PRE_INTRO_SECONDS):
        kept.pop(0)
    return [Section(LABEL_TO_PART[seg.label], seg.start) for seg in kept]


# ------------------------------------------------------------------ public API

def predict(stems: dict[str, np.ndarray], *, model: str = DEFAULT_MODEL,
            device: str = "cpu", cache: str | None = None) -> list[Segment]:
    """Predict functional segments from four 44.1 kHz stem arrays keyed by name."""
    torch = _torch()
    spec = extract_spectrograms(stems)
    models = _load_models(model, device, cache)
    tensor = torch.from_numpy(spec).unsqueeze(0).to(device)

    sec_sum = func_sum = None
    with torch.no_grad():
        for net in models:
            sec_logits, func_logits = net(tensor)
            sec_np = sec_logits[0].detach().cpu().numpy()
            func_np = func_logits[0].detach().cpu().numpy()
            sec_sum = sec_np if sec_sum is None else sec_sum + sec_np
            func_sum = func_np if func_sum is None else func_sum + func_np
    return postprocess(sec_sum / len(models), func_sum / len(models))


def _read_four_stems(path: str, ffmpeg: str | None = None) -> dict[str, np.ndarray]:
    """Read a stem file's drums, bass, other and vocals as 44.1 kHz mono arrays."""
    names = stemfile.stream_names(path, ffmpeg=ffmpeg)
    if len(names) < 5:
        raise StructureError(f"{os.path.basename(path)} is not a 4-stem file")
    by_lower = {name.lower(): index for index, name in enumerate(names) if index > 0}
    if all(stem in by_lower for stem in MODEL_STEMS):
        streams = {stem: by_lower[stem] for stem in MODEL_STEMS}
    elif len(names) == 5:
        # Custom slot names (e.g. Drums, Music, Sax, Vocals) keep NI's slot positions
        streams = dict(zip(MODEL_STEMS, _NI_MODEL_STREAMS))
    else:
        raise StructureError(f"{os.path.basename(path)} has {len(names) - 1} stems and "
                             "does not name drums, bass, other and vocals")
    return {stem: pcm_audio.read(path, stream=idx, rate=SAMPLE_RATE, channels=1, ffmpeg=ffmpeg)[:, 0]
            for stem, idx in streams.items()}


def analyze(path: str, *, model: str = DEFAULT_MODEL, device: str = "cpu",
            ffmpeg: str | None = None, cache: str | None = None) -> list[Section]:
    """Predict song sections from a stem file's four stems."""
    stems = _read_four_stems(path, ffmpeg=ffmpeg)
    return to_sections(predict(stems, model=model, device=device, cache=cache))
