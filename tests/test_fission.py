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
        cfg = {"separate": {"separator": name, "quality": quality, "device": "cpu"}}
        assert jobs.separation_options(cfg) == (name, quality, "cpu")
        assert jobs.separation_options(cfg, quality=default)[1] == default
        session = fission.Session(name, quality, vocals_only=True)
        assert session.options["model"] == model
        assert session.options["quality"] == quality
        assert session.options["stems"] == ["vocals"]


def test_unrelated_separators():
    assert jobs.separation_options({"separate": {"quality": "high"}}) == ("roformer", None, None)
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
