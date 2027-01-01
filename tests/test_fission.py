"""Stem Fission model selection and worker lifecycle, without weights or a GPU."""
import sys

import pytest

from bejeweled import cli, fission, jobs


@pytest.mark.parametrize("name, model, default", [
    ("fission-small", "v1-Small", "medium"),
    ("fission-large", "v1-Large", "highest"),
])
def test_model_and_quality(name, model, default):
    assert fission.Session(name).quality == default
    for quality in fission.QUALITIES:
        if name == "fission-large" and quality == "fast":
            with pytest.raises(ValueError, match="Small"):
                fission.Session(name, quality)
            continue
        cfg = {"separate": {"separator": name, "quality": quality, "device": "cpu"}}
        assert jobs.separation_options(cfg) == (name, quality, "cpu", False)
        assert jobs.separation_options(cfg, quality=default)[1] == default
        session = fission.Session(name, quality, vocals_only=True)
        assert session.options["model"] == model
        assert session.options["quality"] == quality
        assert session.options["stems"] == ["vocals"]


def test_unrelated_separators():
    assert jobs.separation_options({"separate": {"quality": "high"}}) == ("roformer", None, None, False)
    with pytest.raises(ValueError, match="only"):
        jobs.separation_options({}, "demucs", "high")
    with pytest.raises(ValueError, match="quality"):
        jobs.separation_options({}, "fission-small", "low")


@pytest.mark.parametrize("command", [
    ["separate", "song.wav"], ["combine", "assemble", "--mix", "a", "--instrumental", "b"],
    ["combine", "graft", "stems", "mix"], ["combine", "extend", "stems", "mix"],
])
def test_cli_options(command):
    args = cli.build_parser().parse_args(command + ["--separator", "fission-large", "--quality", "high"])
    assert (args.separator, args.quality) == ("fission-large", "high")
    assert args.mixture_consistency is None
    for flag, enabled in [("--mixture-consistency", True), ("--no-mixture-consistency", False)]:
        args = cli.build_parser().parse_args(command + ["--separator", "fission-small", "--quality", "fast", flag])
        assert args.quality == "fast"
        assert args.mixture_consistency is enabled


def test_missing_python_is_lazy(tmp_path, monkeypatch):
    monkeypatch.setenv("BEJEWELED_FISSION_PYTHON", str(tmp_path / "missing"))
    with fission.Session("fission-small") as session:
        with pytest.raises(RuntimeError, match="BEJEWELED_FISSION_PYTHON"):
            session.separate(["mix"], "out")


def test_missing_install_reports_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BEJEWELED_FISSION_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "torch.py").write_text("raise ImportError('no torch')")
    with fission.Session("fission-large") as session:
        with pytest.raises(RuntimeError, match="install stem-fission.*no torch"):
            session.separate(["mix"], "out")


def test_uv_tool_interpreter(tmp_path, monkeypatch):
    tool = tmp_path / "tool"
    tool.mkdir()
    exe = tool / "stem-fission"
    exe.touch(mode=0o755)
    (tmp_path / "stem-fission").symlink_to(exe)
    python = tool / "python"
    python.symlink_to(sys.executable)
    monkeypatch.delenv("BEJEWELED_FISSION_PYTHON", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert fission._python() == str(python)


@pytest.mark.parametrize("bf16", [True, False])
def test_accelerator_precision(monkeypatch, bf16):
    from types import SimpleNamespace
    from bejeweled import _fission_worker

    cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: bf16)
    torch = SimpleNamespace(cuda=cuda, device=lambda name: SimpleNamespace(type=name), float32="fp32")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "stem_fission", SimpleNamespace(
        StemSeparator=SimpleNamespace(from_pretrained=lambda **kwargs: kwargs)))
    options = _fission_worker.load({"device": None})
    # Let upstream choose BF16 on supported accelerators and FP32 on CPU.
    assert options.get("dtype") == (None if bf16 else "fp32")
    assert _fission_worker.load({"device": "cpu"}) == {"device": "cpu"}


def test_small_only_settings():
    cfg = {"separate": {"quality": "fast", "mixture_consistency": True}}
    assert jobs.separation_options(cfg, "fission-small") == ("fission-small", "fast", None, True)
    assert jobs.separation_options(cfg, "fission-small", mixture_consistency=False)[-1] is False
    assert jobs.separation_options(cfg, "fission-large") == ("fission-large", "highest", None, False)
    assert jobs.separation_options(cfg, "roformer") == ("roformer", None, None, False)
    for separator in ("fission-large", "roformer"):
        with pytest.raises(ValueError, match="Small"):
            jobs.separation_options({}, separator, mixture_consistency=True)
    with pytest.raises(ValueError, match="boolean"):
        jobs.separation_options({}, "fission-small", mixture_consistency="false")
    session = fission.Session("fission-small", "fast", vocals_only=True, mixture_consistency=True)
    assert session.options["stems"] is None


def test_equal_residual_after_resampling():
    import numpy as np
    from bejeweled._fission_worker import match_mix

    x = np.array([[1., -2., 0.], [-0.5, 0., 1.]], dtype=np.float32)
    y = {k: x * scale for k, scale in zip(("drums", "vocals", "bass", "other"), (0., 0.5, 0.25, 0.75))}
    corrected = match_mix(x, y)
    for k in y:
        np.testing.assert_array_equal(corrected[k] - y[k], -x / 8)
    np.testing.assert_array_equal(sum(corrected.values()), x)


@pytest.mark.parametrize("fast,margin", [(True, 1), (False, 16), (False, 24)])
def test_window_coverage(fast, margin):
    from bejeweled._fission_small import windows

    for n in range(1, 600):
        pad, starts = windows(n, 32, margin, fast)
        assert starts[0] == 0 and starts[-1] + 32 >= n + pad
        assert all(0 < b - a <= 32 - margin for a, b in zip(starts, starts[1:]))
        if fast and len(starts) > 1:
            assert n + 2 * pad - starts[-1] >= 16
        if not fast:
            assert starts == list(range(0, n + pad, 32 - margin))


def test_crossfades_and_carry(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from bejeweled._fission_small import separate_song

    class Tensor(np.ndarray):
        def to(self, device):
            return self

        def cpu(self):
            return self

        def clone(self):
            return self.copy()

    def array(*shape, device=None):
        return np.zeros(shape, dtype=np.float32).view(Tensor)

    def pad(x, widths, mode):
        return np.pad(x, ((0, 0), widths), mode).view(Tensor)

    torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(pad=pad)),
                            zeros=array, empty=array, ones=lambda n, device: array(n) + 1,
                            linspace=lambda a, b, n, device: np.linspace(a, b, n, dtype=np.float32))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "stem_fission.pipeline", SimpleNamespace(CHUNK_LENGTH=128))
    model = SimpleNamespace(device="cpu", separators={("a", "b"): None})
    for length in (1, 8, 121, 124, 128, 500, 1000, 2000):
        x = array(2, length)
        x[:] = np.arange(length)
        model._separate_chunk = lambda chunk: np.stack([chunk, -chunk])
        out = separate_song(model, x, fast=True)
        np.testing.assert_allclose(out["a"], x, rtol=2e-7)
        np.testing.assert_allclose(out["b"], -x, rtol=2e-7)
    # The final full window can begin just one sample after the previous
    # window. Its fade-out must not overwrite that window's fade-in.
    counts = iter(range(3))
    model._separate_chunk = lambda chunk: np.ones((2, *chunk.shape)) * next(counts)
    out = separate_song(model, x[:, :245], fast=True)
    np.testing.assert_allclose(out["a"][0, 120:122], [0, 1 / 3], rtol=2e-7)

    # At Highest, three earlier estimates overlap the next block. Each
    # output sample must include all four, even when the carry spans windows.
    model.overlap = 4
    model._window = lambda size, first, last: array(size) + 1
    counts = iter(range(100))
    model._separate_chunk = lambda chunk: np.ones((2, *chunk.shape)) * next(counts)
    out = separate_song(model, x, fast=False)
    np.testing.assert_allclose(out["a"][0], np.arange(x.shape[1]) // 32 + 1.5)

    counts = iter(range(20))
    model._separate_chunk = lambda chunk: np.ones((2, *chunk.shape)) * next(counts)
    out = separate_song(model, x, fast=True)
    start = 8 * 124 - 4
    np.testing.assert_allclose(out["a"][0, start:start + 4], np.linspace(7, 8, 4), rtol=2e-7)


def test_missing_triton_keeps_ordinary_convolutions(monkeypatch):
    from types import SimpleNamespace
    from bejeweled import _fission_worker, _fission_small

    model = SimpleNamespace()
    torch = SimpleNamespace(cuda=SimpleNamespace(is_bf16_supported=lambda: True),
                            device=lambda name: SimpleNamespace(type=name),
                            version=SimpleNamespace(hip="7.1"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "stem_fission", SimpleNamespace(
        StemSeparator=SimpleNamespace(from_pretrained=lambda **kwargs: model)))
    monkeypatch.setitem(sys.modules, "_fission_small", _fission_small)
    monkeypatch.setitem(sys.modules, "_fission_tiles", None)
    assert _fission_worker.load(dict(device="cuda", model="v1-Small", quality="fast")) is model
    assert model._separate_song.keywords["fast"]


def test_corrected_vocal_request_writes_only_vocals(monkeypatch, tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from bejeweled import _fission_worker

    class Audio(np.ndarray):
        def contiguous(self):
            return self

    x = np.array([[0.25, -0.5], [0.5, 1.]], dtype=np.float32).view(Audio)
    stems = ("drums", "bass", "other", "vocals")
    saved = {}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(isfinite=np.isfinite))
    monkeypatch.setitem(sys.modules, "stem_fission", SimpleNamespace(
        load_audio=lambda path: (x, 48000),
        save_wav=lambda path, data, rate: saved.update({path: (data, rate)})))
    model = SimpleNamespace(stems=stems, separate=lambda audio, rate: {k: audio / 8 for k in stems})
    for enabled in (False, True):
        files = _fission_worker.separate(model, "mix", tmp_path, mixture_consistency=enabled, vocals_only=True)
        assert list(files) == ["vocals"]
        data, rate = saved[files["vocals"]]
        assert rate == 48000
        np.testing.assert_array_equal(data, x / (4 if enabled else 8))
