import pytest


@pytest.fixture(autouse=True)
def no_cover_lookup(monkeypatch, request):
    """Keep the tests off the network, except the ones about the lookup itself."""
    if request.module.__name__.endswith("test_artwork"):
        return
    from bejeweled import artwork
    monkeypatch.setattr(artwork, "find", lambda *args, **kwargs: None)


@pytest.fixture
def fake_fission(tmp_path, monkeypatch):
    """Run the real worker with a tiny CPU substitute for torch and the upstream API."""
    import os
    import sys

    log = tmp_path / "loads"
    monkeypatch.setenv("BEJEWELED_FISSION_PYTHON", sys.executable)
    monkeypatch.setenv("BEJEWELED_FISSION_WEIGHTS", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getenv("PYTHONPATH", "")]))
    (tmp_path / "torch.py").write_text("""
from numpy import isfinite
class cuda:
    @staticmethod
    def is_available(): return False
class device:
    def __init__(self, name): self.type = name
""")
    (tmp_path / "stem_fission.py").write_text("""
import json
from pathlib import Path
import numpy as np
from pcmusic import audio

class Wave(np.ndarray):
    def contiguous(self): return self.copy()

def load_audio(path):
    rate = audio.streams(path)[0]["rate"]
    return audio.read(path, rate=rate).T.view(Wave), rate

def save_wav(path, samples, rate):
    audio.write(path, samples.T, rate)

class StemSeparator:
    @classmethod
    def from_pretrained(cls, **kwargs):
        with (Path(kwargs["weights_dir"]) / "loads").open("a") as log:
            print(json.dumps(kwargs), file=log)
        model = cls()
        model.stems = kwargs["stems"] or ["vocals", "drums", "bass", "other"]
        return model

    def separate(self, waveform, sample_rate):
        return {name: waveform / len(self.stems) for name in self.stems}
""")
    return log
