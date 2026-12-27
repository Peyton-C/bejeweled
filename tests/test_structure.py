"""Pure-PyTorch allin1 structure analysis: spectrogram, neighborhood attention, postprocessing."""
import numpy as np
import pytest

from bejeweled import structure

torch = pytest.importorskip("torch")


# -------------------------------------------------------------------- spectrogram

def test_log_filterbank_matches_allin1_81_bands():
    fb = structure._log_filterbank()
    assert fb.shape == (1024, 81)
    assert fb.dtype == np.float32
    # Every triangular filter is normalised to unit area
    assert np.allclose(fb.sum(axis=0), 1.0, atol=1e-5)
    assert (fb >= 0).all()


def test_stem_spectrogram_shape_and_peak_bin():
    # Two seconds of a 440 Hz sine wave at 44.1 kHz
    t = np.arange(2 * structure.SAMPLE_RATE, dtype=np.float32) / structure.SAMPLE_RATE
    sine = np.sin(2 * np.pi * 440.0 * t)
    spec = structure.stem_spectrogram(sine)
    assert spec.shape == (200, 81)
    assert spec.dtype == np.float32
    assert (spec >= 0).all()
    # Steady tone peaks in the same log band across the interior frames
    interior = spec[10:-10].mean(axis=0)
    assert interior.max() > 1.0
    assert interior.argmax() > 0


def test_extract_spectrograms_stacks_in_model_order():
    t = np.arange(structure.SAMPLE_RATE, dtype=np.float32) / structure.SAMPLE_RATE
    stems = {
        "Drums": np.zeros_like(t),
        "Bass": np.sin(2 * np.pi * 80.0 * t),
        "Other": np.sin(2 * np.pi * 440.0 * t),
        "Vocals": np.sin(2 * np.pi * 1200.0 * t),
    }
    stacked = structure.extract_spectrograms(stems)
    assert stacked.shape == (4, 100, 81)
    # Channel 0 is bass, channel 1 is drums (silent), channel 2 is other, channel 3 is vocals
    assert stacked[1].max() == 0.0
    assert stacked[0].mean(axis=0).argmax() < stacked[2].mean(axis=0).argmax() < stacked[3].mean(axis=0).argmax()


def test_extract_spectrograms_rejects_missing_stem():
    with pytest.raises(structure.StructureError, match="vocals"):
        structure.extract_spectrograms({"Drums": np.zeros(100), "Bass": np.zeros(100), "Other": np.zeros(100)})


# ----------------------------------------------------------- neighborhood attention

def _naive_window_start(index: int, length: int, k: int, dilation: int) -> int:
    half = k // 2
    if dilation <= 1:
        return max(index - half, 0) + (index + half >= length) * (length - index - half - 1)
    ni = index - half * dilation
    if ni < 0:
        return index % dilation
    if index + half * dilation >= length:
        imodd = index % dilation
        a = (length // dilation) * dilation
        b = length - a
        if imodd < b:
            return length - b + imodd - 2 * half * dilation
        return a + imodd - k * dilation
    return ni


def _naive_pb_start(index: int, length: int, k: int, dilation: int) -> int:
    half = k // 2
    if dilation <= 1:
        return half + (index < half) * (half - index) + (index + half >= length) * (length - index - 1 - half)
    if index - half * dilation < 0:
        return k - 1 - (index // dilation)
    if index + half * dilation >= length:
        return (length - index - 1) // dilation
    return half


@pytest.mark.parametrize("length,dilation", [(5, 1), (13, 1), (11, 2), (17, 3), (23, 4)])
def test_na1d_matches_natten_reference(length, dilation):
    torch.manual_seed(length + dilation)
    k = 5
    q = torch.randn(2, 2, length, 6)
    key = torch.randn(2, 2, length, 6)
    v = torch.randn(2, 2, length, 6)
    rpb = torch.randn(2, 2 * k - 1)

    got_qk = structure.na1d_qk_rpb(q, key, rpb, k, dilation)
    got_av = structure.na1d_av(got_qk.softmax(dim=-1), v, k, dilation)

    exp_qk = torch.zeros_like(got_qk)
    for b in range(2):
        for h in range(2):
            for i in range(length):
                ni = _naive_window_start(i, length, k, dilation)
                pi = _naive_pb_start(i, length, k, dilation)
                for ki in range(k):
                    exp_qk[b, h, i, ki] = (q[b, h, i] * key[b, h, ni + ki * dilation]).sum() + rpb[h, pi + ki]
    assert torch.allclose(got_qk, exp_qk, atol=1e-5)

    probs = exp_qk.softmax(dim=-1)
    exp_av = torch.zeros_like(got_av)
    for b in range(2):
        for h in range(2):
            for i in range(length):
                ni = _naive_window_start(i, length, k, dilation)
                for ki in range(k):
                    exp_av[b, h, i] += probs[b, h, i, ki] * v[b, h, ni + ki * dilation]
    assert torch.allclose(got_av, exp_av, atol=1e-5)


@pytest.mark.parametrize("height,width", [(5, 9), (7, 11)])
def test_na2d_matches_natten_reference(height, width):
    """Covers both the height==kernel_size fast path and the general path."""
    torch.manual_seed(height * width)
    k, dilation = 5, 1
    q = torch.randn(1, 2, height, width, 6)
    key = torch.randn(1, 2, height, width, 6)
    v = torch.randn(1, 2, height, width, 6)
    rpb = torch.randn(2, 2 * k - 1, 2 * k - 1)

    got_qk = structure.na2d_qk_rpb(q, key, rpb, k, dilation)
    got_av = structure.na2d_av(got_qk.softmax(dim=-1), v, k, dilation)

    exp_qk = torch.zeros_like(got_qk)
    for h in range(2):
        for i in range(height):
            ni, pi = _naive_window_start(i, height, k, dilation), _naive_pb_start(i, height, k, dilation)
            for j in range(width):
                nj, pj = _naive_window_start(j, width, k, dilation), _naive_pb_start(j, width, k, dilation)
                slot = 0
                for ki in range(k):
                    for kj in range(k):
                        exp_qk[0, h, i, j, slot] = (
                            (q[0, h, i, j] * key[0, h, ni + ki, nj + kj]).sum() + rpb[h, pi + ki, pj + kj]
                        )
                        slot += 1
    assert torch.allclose(got_qk, exp_qk, atol=1e-5)

    probs = exp_qk.softmax(dim=-1)
    exp_av = torch.zeros_like(got_av)
    for h in range(2):
        for i in range(height):
            ni = _naive_window_start(i, height, k, dilation)
            for j in range(width):
                nj = _naive_window_start(j, width, k, dilation)
                slot = 0
                for ki in range(k):
                    for kj in range(k):
                        exp_av[0, h, i, j] += probs[0, h, i, j, slot] * v[0, h, ni + ki, nj + kj]
                        slot += 1
    assert torch.allclose(got_av, exp_av, atol=1e-5)


# --------------------------------------------------------------- postprocessing

def test_postprocess_finds_boundaries_and_maps_sections():
    # 60 seconds at 100 fps: start (0..2s), intro (2..15s), verse (15..35s), chorus (35..58s), end (58..60s)
    frames = 6000
    sec_logits = np.full(frames, -10.0, dtype=np.float32)
    for boundary in (200, 1500, 3500, 5800):
        sec_logits[boundary] = 5.0

    func_logits = np.full((len(structure.HARMONIX_LABELS), frames), -5.0, dtype=np.float32)
    idx = {label: i for i, label in enumerate(structure.HARMONIX_LABELS)}
    func_logits[idx["start"], :200] = 5.0
    func_logits[idx["intro"], 200:1500] = 5.0
    func_logits[idx["verse"], 1500:3500] = 5.0
    func_logits[idx["chorus"], 3500:5800] = 5.0
    func_logits[idx["end"], 5800:] = 5.0

    segments = structure.postprocess(sec_logits, func_logits)
    assert [s.label for s in segments] == ["start", "intro", "verse", "chorus", "end"]
    assert [round(s.start) for s in segments] == [0, 2, 15, 35, 58]

    sections = structure.to_sections(segments)
    assert [(s.part, round(s.start)) for s in sections] == [("Intro", 2), ("Verse", 15), ("Chorus", 35)]


def test_to_sections_drops_edge_slivers_and_short_pre_intro():
    # Leading 0.02s intro sliver and trailing 0.05s chorus sliver are dropped
    segs = [
        structure.Segment(0.0, 0.02, "intro"),
        structure.Segment(0.02, 33.5, "verse"),
        structure.Segment(33.5, 67.0, "chorus"),
        structure.Segment(67.0, 67.05, "chorus"),
    ]
    assert [(s.part, s.start) for s in structure.to_sections(segs)] == [
        ("Verse", 0.02), ("Chorus", 33.5)
    ]

    # A short lead-in mislabelled as verse right before an intro is dropped
    pre_intro = [
        structure.Segment(0.0, 3.46, "verse"),
        structure.Segment(3.46, 17.31, "intro"),
        structure.Segment(17.31, 33.5, "chorus"),
    ]
    assert [(s.part, s.start) for s in structure.to_sections(pre_intro)] == [
        ("Intro", 3.46), ("Chorus", 17.31)
    ]

    # A full-length opening section before a later intro is kept
    real_open = [
        structure.Segment(0.0, 17.0, "verse"),
        structure.Segment(17.0, 34.0, "intro"),
    ]
    assert [(s.part, s.start) for s in structure.to_sections(real_open)] == [
        ("Verse", 0.0), ("Intro", 17.0)
    ]


def test_build_model_forward_pass_shapes():
    cfg = {
        "act_conv": "elu",
        "act_transformer": "gelu",
        "dim_embed": 24,
        "num_heads": 2,
        "kernel_size": 5,
        "depth": 3,
        "dilation_factor": 2,
        "dilation_max": 3200,
        "mlp_ratio": 4,
        "qkv_bias": True,
        "instrument_attention": True,
        "double_attention": True,
        "data": {"num_instruments": 4, "num_labels": 10},
    }
    model = structure._build_model(cfg)
    model.eval()
    with torch.no_grad():
        sec, func = model(torch.zeros(1, 4, 30, 81))
    assert sec.shape == (1, 30)
    assert func.shape == (1, 10, 30)
