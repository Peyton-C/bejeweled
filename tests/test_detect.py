"""Stem separation detection: jobs dispatch, CLI output, MCP parity and read-only safety."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import wave

import numpy as np
import pytest
from pcmusic import audio as pcm_audio
from pcmusic import provenance
from pcmusic.stems import Stem, StemSet
from scipy.signal import butter, istft, sosfilt, stft

from bejeweled import cli, jobs, mcp
from bejeweled import ffmpeg as ff
from bejeweled.writers import ni_stem

RATE = 16_000


def _write_wav(path, audio: np.ndarray, rate: int = RATE) -> str:
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return str(path)


def _bp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return sosfilt(butter(4, [lo, hi], btype="bandpass", fs=RATE, output="sos"), x, axis=0)


def _hp(x: np.ndarray, lo: float) -> np.ndarray:
    return sosfilt(butter(4, lo, btype="highpass", fs=RATE, output="sos"), x, axis=0)


def _make_synthetic_stems(seconds: float = 12.0, seed: int = 42) -> list[np.ndarray]:
    """Four independent musical stereo stems with distinct spectral-temporal structure."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * RATE))
    t = np.arange(n, dtype=np.float64) / RATE

    kick_env = np.exp(-((t % 0.5) * 18.0))
    snare_env = np.exp(-(((t + 0.25) % 0.5) * 24.0))
    hat_env = np.exp(-((t % 0.125) * 40.0))
    drums = (
        0.35 * np.sin(2.0 * np.pi * 60.0 * t)[:, None] * kick_env[:, None]
        + 0.30 * _bp(rng.standard_normal((n, 2)), 300.0, 4800.0) * snare_env[:, None]
        + 0.22 * _hp(rng.standard_normal((n, 2)), 3000.0) * hat_env[:, None]
    )

    bass_notes = [55.0, 65.4, 73.4, 82.4]
    bass = np.zeros((n, 2), dtype=np.float64)
    for sec in range(int(seconds)):
        s0, s1 = sec * RATE, min(n, (sec + 1) * RATE)
        tt = t[s0:s1]
        f0 = bass_notes[sec % len(bass_notes)]
        note_env = np.exp(-((tt - tt[0]) * 2.0)) * (1.0 - np.exp(-((tt - tt[0]) * 60.0)))
        sig = sum((0.6 ** k) * np.sin(2.0 * np.pi * f0 * (k + 1) * tt + rng.uniform(0.0, 6.28))
                  for k in range(8))
        bass[s0:s1, 0] = 0.22 * sig * note_env
        bass[s0:s1, 1] = 0.20 * sig * note_env + 0.05 * _bp(rng.standard_normal(s1 - s0), 300.0, 4800.0) * note_env

    chords = [(261.6, 329.6, 392.0), (220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (196.0, 246.9, 293.7)]
    other = np.zeros((n, 2), dtype=np.float64)
    for step in range(int(seconds * 2)):
        s0, s1 = int(step * 0.5 * RATE), min(n, int((step + 1) * 0.5 * RATE))
        tt = t[s0:s1]
        chord = chords[(step // 4) % len(chords)]
        env = np.hanning(s1 - s0) ** 0.35
        for idx_f, f0 in enumerate(chord):
            pan_l = 0.3 + 0.35 * idx_f
            pan_r = 1.0 - pan_l
            for h in range(1, 10):
                if f0 * h > 6800.0:
                    break
                amp = 0.06 / (h ** 0.85)
                other[s0:s1, 0] += amp * pan_l * np.sin(2.0 * np.pi * f0 * h * tt + rng.uniform(0.0, 6.28)) * env
                other[s0:s1, 1] += amp * pan_r * np.sin(2.0 * np.pi * f0 * h * tt + rng.uniform(0.0, 6.28)) * env
        other[s0:s1] += _bp(rng.standard_normal((s1 - s0, 2)), 300.0, 4800.0) * 0.06 * env[:, None]

    melody = [293.7, 329.6, 392.0, 440.0, 392.0, 349.2, 329.6, 293.7, 0.0, 0.0]
    vocals = np.zeros((n, 2), dtype=np.float64)
    step_s = 0.4
    for idx in range(int(seconds / step_s)):
        f0 = melody[idx % len(melody)]
        if f0 == 0.0:
            continue
        s0, s1 = int(idx * step_s * RATE), min(n, int((idx + 0.82) * step_s * RATE))
        tt = t[s0:s1]
        dyn = 0.35 + 0.65 * ((idx * 3) % 5) / 4.0
        env = (np.hanning(s1 - s0) ** 0.5) * dyn
        vib = 1.0 + 0.012 * np.sin(2.0 * np.pi * 5.5 * tt)
        phase = 2.0 * np.pi * np.cumsum(f0 * vib) / RATE
        sig_l = np.zeros(s1 - s0, dtype=np.float64)
        sig_r = np.zeros(s1 - s0, dtype=np.float64)
        for h in range(1, 18):
            fh = f0 * h
            if fh > 6800.0:
                break
            formant = (math.exp(-0.5 * ((fh - 900.0) / 500.0) ** 2)
                       + 0.8 * math.exp(-0.5 * ((fh - 2800.0) / 900.0) ** 2) + 0.25)
            amp = 0.14 * formant / (h ** 0.7)
            ph_diff = rng.uniform(-0.8, 0.8)
            sig_l += amp * np.sin(h * phase)
            sig_r += amp * np.sin(h * phase + ph_diff)
        sib = _hp(rng.standard_normal((s1 - s0, 2)), 3000.0) * 0.06 * np.exp(-((tt - tt[0]) * 18.0))[:, None]
        vocals[s0:s1, 0] += sig_l * env + sib[:, 0]
        vocals[s0:s1, 1] += sig_r * env + sib[:, 1]

    parts = [drums, bass, other, vocals]
    peak = max(float(np.max(np.abs(sum(parts)))), 1.0)
    scale = 0.85 / peak
    return [(p * scale).astype(np.float32) for p in parts]


def _oracle_separate(stems: list[np.ndarray], *, power: float = 1.5) -> tuple[np.ndarray, list[np.ndarray]]:
    """Oracle soft-mask separator on a 2048/1536 STFT grid copying mixture phase."""
    mix = sum(stems)
    n = len(mix)
    nperseg, noverlap = 2048, 1536
    separated = [np.zeros_like(mix, dtype=np.float32) for _ in stems]
    for ch in range(mix.shape[1]):
        _, _, Z_mix = stft(mix[:, ch], fs=RATE, nperseg=nperseg, noverlap=noverlap)
        powers = []
        for s in stems:
            _, _, Z_s = stft(s[:, ch], fs=RATE, nperseg=nperseg, noverlap=noverlap)
            powers.append(np.abs(Z_s) ** power)
        denom = sum(powers) + 1e-18
        for idx, p in enumerate(powers):
            mask = p / denom
            _, rec = istft(mask * Z_mix, fs=RATE, nperseg=nperseg, noverlap=noverlap)
            separated[idx][:, ch] = rec[:n].astype(np.float32)
    return mix.astype(np.float32), separated


def _fingerprint(path: str) -> tuple[str, int, int]:
    st = os.stat(path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return digest, st.st_size, st.st_mtime_ns


def _mcp_call(arguments: dict, tmp_path, monkeypatch) -> tuple[object, bool]:
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    req = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "detect_provenance", "arguments": arguments},
    }) + "\n"
    writer = io.BytesIO()
    mcp.Server(str(tmp_path), io.BytesIO(req.encode()), writer).run()
    reply = json.loads(writer.getvalue().decode().splitlines()[0])["result"]
    text = reply["content"][0]["text"]
    return (text if reply["isError"] else json.loads(text)), reply["isError"]


@pytest.fixture(scope="module")
def ffmpeg():
    try:
        return ff.find_ffmpeg()
    except ff.FFmpegError:
        pytest.skip("FFmpeg not available")


@pytest.fixture(scope="module")
def synth_bundle(ffmpeg, tmp_path_factory):
    """Reusable synthetic fixtures: real/separated 4-part stems, custom-slot .stem.mp4,
    grafted standalone stem, multi-stream containers and silent clip.
    """
    root = tmp_path_factory.mktemp("provenance")
    real_parts = _make_synthetic_stems(12.0, seed=42)
    mix, sep_parts = _oracle_separate(real_parts)

    mix_wav = _write_wav(root / "mix.wav", mix)
    real_vox_wav = _write_wav(root / "real_vocals.wav", real_parts[3])
    real_back_wav = _write_wav(root / "real_backing.wav", sum(real_parts[:3]))
    sep_vox_wav = _write_wav(root / "sep_vocals.wav", sep_parts[3])
    sep_back_wav = _write_wav(root / "sep_backing.wav", sum(sep_parts[:3]))

    # An alternate mix reusing the exact vocal stem over an independently generated
    # backing, so scoring sep_vox against both references yields two distinct verdicts.
    alt_parts = _make_synthetic_stems(12.0, seed=99)
    alt_mix_wav = _write_wav(root / "other_mix.wav", sum(alt_parts[:3]) + real_parts[3])

    # A 16 s real vocal with a 4 s separated graft in [6.0s, 10.0s]
    graft_parts = _make_synthetic_stems(16.0, seed=7)
    graft_mix, graft_sep = _oracle_separate(graft_parts)
    graft_vox = graft_parts[3].copy()
    graft_vox[6 * RATE:10 * RATE] = graft_sep[3][6 * RATE:10 * RATE]
    graft_mix_wav = _write_wav(root / "graft_mix.wav", graft_mix)
    graft_vox_wav = _write_wav(root / "graft_vox.wav", graft_vox)
    graft_bass_wav = _write_wav(root / "graft_bass.wav", graft_parts[1])

    # Silent clip for inconclusive-vs-error checks
    silent_wav = _write_wav(root / "silent.wav", np.zeros((3 * RATE, 2), dtype=np.float32))

    # Real and separated .stem.mp4 files with custom slot names (per writers/ni_stem.py)
    custom_slots = ["Drums", "Music", "Sax", "Vocals"]
    real_wavs = [_write_wav(root / f"r_{name.lower()}.wav", arr)
                 for name, arr in zip(custom_slots, real_parts)]
    sep_wavs = [_write_wav(root / f"s_{name.lower()}.wav", arr)
                for name, arr in zip(custom_slots, sep_parts)]

    real_stem_mp4 = str(root / "custom_real.stem.mp4")
    sep_stem_mp4 = str(root / "custom_sep.stem.mp4")
    for out_path, wavs, title in (
        (real_stem_mp4, real_wavs, "Real Custom"),
        (sep_stem_mp4, sep_wavs, "Sep Custom"),
    ):
        stem_set = StemSet(
            title=title,
            stems=[Stem(name=slot, path=wav) for slot, wav in zip(custom_slots, wavs)],
            master=mix_wav,
        )
        merge = dict(zip(custom_slots, ("Drums", "Bass", "Other", "Vocals")))
        ni_stem.write(stem_set, out_path, codec="alac", sample_rate=44100,
                      merge=merge, names=custom_slots)

    # A 3-stream non-stem .m4a (must require --streams rather than silently reading stream 0)
    mux3_m4a = str(root / "three_streams.m4a")
    subprocess.run([
        ffmpeg, "-y", "-v", "error",
        "-i", real_vox_wav, "-i", sep_vox_wav, "-i", sep_back_wav,
        "-map", "0:a", "-map", "1:a", "-map", "2:a",
        "-c:a", "alac", mux3_m4a,
    ], check=True)

    # A 5-stream .mp4 without a NI stem box (pcmusic.stemfile reads it in NI order)
    boxless5_mp4 = str(root / "boxless_five.mp4")
    subprocess.run([
        ffmpeg, "-y", "-v", "error",
        "-i", mix_wav,
        "-i", real_wavs[0], "-i", real_wavs[1], "-i", real_wavs[2], "-i", real_wavs[3],
        "-map", "0:a", "-map", "1:a", "-map", "2:a", "-map", "3:a", "-map", "4:a",
        "-c:a", "alac", boxless5_mp4,
    ], check=True)

    return {
        "mix": mix_wav,
        "other_mix": alt_mix_wav,
        "real_vox": real_vox_wav,
        "real_back": real_back_wav,
        "sep_vox": sep_vox_wav,
        "sep_back": sep_back_wav,
        "graft_mix": graft_mix_wav,
        "graft_vox": graft_vox_wav,
        "graft_bass": graft_bass_wav,
        "silent": silent_wav,
        "real_stem_mp4": real_stem_mp4,
        "sep_stem_mp4": sep_stem_mp4,
        "mux3_m4a": mux3_m4a,
        "boxless5_mp4": boxless5_mp4,
        "custom_slots": custom_slots,
    }


# ----------------------------------------------------------- parser & validation

def test_cli_detect_parser_options():
    parser = cli.build_parser()
    args = parser.parse_args([
        "detect", "vox.flac",
        "-r", "stereo.flac", "--reference", "atmos.wav",
        "--start", "20", "--duration", "60", "--json",
    ])
    assert args.command == "detect"
    assert args.files == ["vox.flac"]
    assert args.reference == ["stereo.flac", "atmos.wav"]
    assert (args.start, args.duration, args.json) == (20.0, 60.0, True)

    mux = parser.parse_args(["detect", "pack.m4a", "--streams", "1,2", "--mix-stream", "0"])
    assert (mux.files, mux.streams, mux.mix_stream) == (["pack.m4a"], "1,2", 0)


def test_cli_edge_cases_and_clock_rounding(tmp_path, capsys):
    assert cli._clock(59.968) == "1:00.0"
    assert cli._clock(119.99) == "2:00.0"
    assert cli._clock(0.0) == "0:00.0"

    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"")
    assert cli.main(["detect", str(dummy), "--streams", ""]) == 1
    assert "--streams" in capsys.readouterr().err


def test_jobs_detect_validation_errors_without_ffmpeg(tmp_path, monkeypatch):
    """Input-shape validation must fail with ValueError before FFmpeg is resolved."""
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("BEJEWELED_FFMPEG", raising=False)
    monkeypatch.delenv("PCMUSIC_FFMPEG", raising=False)

    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"")
    dummy2 = tmp_path / "b.wav"
    dummy2.write_bytes(b"")
    stem1 = tmp_path / "one.stem.mp4"
    stem1.write_bytes(b"")
    stem2 = tmp_path / "two.stem.mp4"
    stem2.write_bytes(b"")

    with pytest.raises(FileNotFoundError):
        jobs.detect_provenance(str(tmp_path / "missing.wav"), {})
    with pytest.raises(ValueError, match="standalone detection requires a reference mix"):
        jobs.detect_provenance(str(dummy), {})
    with pytest.raises(ValueError, match="pass a .stem.mp4"):
        jobs.detect_provenance([str(dummy), str(dummy2), str(dummy)], {})
    with pytest.raises(ValueError, match="pass stem files one at a time"):
        jobs.detect_provenance([str(stem1), str(stem2)], {})
    with pytest.raises(ValueError, match="pass stem files one at a time"):
        jobs.detect_provenance([str(stem1), str(dummy)], {})
    with pytest.raises(ValueError, match="start"):
        jobs.detect_provenance(str(dummy), {}, references=str(dummy2), start=-1.0)
    with pytest.raises(ValueError, match="start"):
        jobs.detect_provenance(str(dummy), {}, references=str(dummy2), start=1e308)
    with pytest.raises(ValueError, match="duration"):
        jobs.detect_provenance(str(dummy), {}, references=str(dummy2), duration=0.0)
    with pytest.raises(ValueError, match="duration"):
        jobs.detect_provenance(str(dummy), {}, references=str(dummy2), duration=1e308)
    with pytest.raises(ValueError, match="mix_stream requires streams"):
        jobs.detect_provenance(str(dummy), {}, mix_stream=0)
    with pytest.raises(ValueError, match="single file"):
        jobs.detect_provenance([str(dummy), str(dummy2)], {}, streams=(0, 1))
    with pytest.raises(ValueError, match="distinct"):
        jobs.detect_provenance(str(dummy), {}, streams=(1, 1))
    with pytest.raises(ValueError, match="not both"):
        jobs.detect_provenance(str(dummy), {}, streams=(1, 2), mix_stream=0, references=str(dummy2))


def test_jobs_detect_passes_explicit_ffmpeg(tmp_path, monkeypatch):
    """FFmpeg resolution uses bejeweled.ffmpeg.find_ffmpeg consistently."""
    cand = tmp_path / "cand.wav"
    mix = tmp_path / "mix.wav"
    cand.write_bytes(b"")
    mix.write_bytes(b"")

    seen = {}

    def fake_find_ffmpeg(explicit=None):
        seen["explicit"] = explicit
        return "/custom/bin/ffmpeg"

    def fake_streams(path, *, ffmpeg=None):
        seen.setdefault("stream_ffmpegs", []).append(ffmpeg)
        return [{"rate": 16000, "channels": 2, "duration": 10.0}]

    def fake_standalone(cand_path, mix_path, **kwargs):
        seen["ffmpeg"] = kwargs["ffmpeg"]
        return provenance.ProvenanceResult(
            mode="standalone", verdict="inconclusive", reason_codes=["silent_input"],
            role_mapping={"cand.wav": "candidate"}, measurements={"pa_wk": None},
            confounders={"silent_input": True},
        )

    monkeypatch.setattr(ff, "find_ffmpeg", fake_find_ffmpeg)
    monkeypatch.setattr(pcm_audio, "streams", fake_streams)
    monkeypatch.setattr(provenance, "analyze_standalone", fake_standalone)

    doc = jobs.detect_provenance(str(cand), {}, references=str(mix), ffmpeg="/explicit/ffmpeg")
    assert seen["explicit"] == "/explicit/ffmpeg"
    assert seen["ffmpeg"] == "/custom/bin/ffmpeg"
    assert seen["stream_ffmpegs"] == ["/custom/bin/ffmpeg", "/custom/bin/ffmpeg"]
    assert doc["verdict"] == "inconclusive"


# ----------------------------------------------------------- multi-stream guards

def test_multistream_guard_and_boxless_five_stream_mp4(synth_bundle, tmp_path, monkeypatch):
    # A 3-stream non-stem .m4a without --streams must fail rather than judge stream 0 alone
    with pytest.raises(ValueError, match="3 audio streams"):
        jobs.detect_provenance(synth_bundle["mux3_m4a"], {}, references=synth_bundle["mix"])
    with pytest.raises(ValueError, match="3 audio streams"):
        jobs.detect_provenance([synth_bundle["mux3_m4a"], synth_bundle["real_back"]], {})

    # Two .stem.mp4 files are rejected in MCP too
    err_text, failed = _mcp_call(
        {"paths": [synth_bundle["real_stem_mp4"], synth_bundle["sep_stem_mp4"]]},
        tmp_path, monkeypatch,
    )
    assert failed and "one at a time" in err_text

    # A 5-stream .mp4 without a stem box routes to analyze_stem_file (NI slot order)
    boxless = jobs.detect_provenance(synth_bundle["boxless5_mp4"], {})
    assert boxless["mode"] == "stem_set"
    assert boxless["verdict"] == "likely_real"
    assert list(boxless["role_mapping"]) == ["Drums", "Bass", "Other", "Vocals"]


# ----------------------------------------------------------- stem_set & custom slots

def test_stem_file_custom_slots_and_non_mutation(synth_bundle, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    real_path = synth_bundle["real_stem_mp4"]
    sep_path = synth_bundle["sep_stem_mp4"]
    before_real = _fingerprint(real_path)
    before_sep = _fingerprint(sep_path)

    real_doc = jobs.detect_provenance(real_path, {})
    sep_doc = jobs.detect_provenance(sep_path, {})

    assert provenance.check(real_doc)["mode"] == "stem_set"
    assert real_doc["verdict"] == "likely_real"
    assert list(real_doc["role_mapping"]) == synth_bundle["custom_slots"]
    assert real_doc["role_mapping"]["Sax"] == "other"
    assert real_doc["role_mapping"]["Music"] == "other"
    assert len(real_doc["measurements"]["pairs"]) == 6
    assert "Music / Sax" in real_doc["measurements"]["pairs"]

    assert provenance.check(sep_doc)["mode"] == "stem_set"
    assert sep_doc["verdict"] == "likely_separated"
    assert "full_stem_separation" in sep_doc["reason_codes"]

    # CLI human output includes verdict, reasons, and custom slot pairs
    assert cli.main(["detect", sep_path]) == 0
    human = capsys.readouterr().out
    assert "verdict: likely_separated (stem_set)" in human
    assert "full_stem_separation" in human
    assert "Music / Sax" in human
    assert "Drums / Vocals" in human

    # CLI --json and MCP return the exact same schema as jobs.detect_provenance
    assert cli.main(["detect", sep_path, "--json"]) == 0
    cli_doc = json.loads(capsys.readouterr().out)
    mcp_doc, failed = _mcp_call({"paths": [sep_path]}, tmp_path, monkeypatch)
    assert not failed
    assert cli_doc == sep_doc == mcp_doc

    # .stem.mp4 scored against an external reference mix prints standalone alignment too
    ext_doc = jobs.detect_provenance(sep_path, {}, references=synth_bundle["mix"])
    assert ext_doc["mode"] == "stem_set"
    assert ext_doc["reference"]["kind"] == "external"
    assert ext_doc["measurements"]["standalone"] is not None
    assert ext_doc["verdict"] == "likely_separated"

    assert cli.main(["detect", sep_path, "--reference", synth_bundle["mix"]]) == 0
    ext_human = capsys.readouterr().out
    assert "standalone Vocals:" in ext_human
    assert "alignment:" in ext_human and "coherence" in ext_human

    # Input files were never mutated
    assert _fingerprint(real_path) == before_real
    assert _fingerprint(sep_path) == before_sep


def test_stem_set_human_output_summarizes_large_section_lists(capsys):
    """Full-song separated stem files summarize many sections instead of flooding output."""
    doc = {
        "schema": "pcmusic.provenance",
        "version": 1,
        "mode": "stem_set",
        "verdict": "likely_separated",
        "reason_codes": ["full_stem_separation"],
        "measurements": {"pairs": {"Drums / Other": {"pa": 0.6, "pa_side": 0.7, "pa_leak_rescored": 0.3}}},
        "sections": [
            {"start": float(i * 3), "end": float(i * 3 + 2.5), "verdict": "inconclusive",
             "pa": 0.6, "pa_side": 0.7, "pair": "Drums / Other",
             "reason_codes": ["localized_shared_phase"]}
            for i in range(12)
        ],
    }
    cli._report_provenance(doc)
    out = capsys.readouterr().out
    assert "12 flagged spans" in out
    assert "pass --json for timestamps" in out
    assert len(out.splitlines()) < 10


# ----------------------------------------------------------- standalone, graft & excerpts

def test_standalone_real_separated_and_cli_mcp_parity(synth_bundle, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    before_vox = _fingerprint(synth_bundle["sep_vox"])
    before_mix = _fingerprint(synth_bundle["mix"])

    real_doc = jobs.detect_provenance(synth_bundle["real_vox"], {}, references=synth_bundle["mix"])
    sep_doc = jobs.detect_provenance(synth_bundle["sep_vox"], {}, references=synth_bundle["mix"])
    assert real_doc["mode"] == "standalone" and real_doc["verdict"] == "likely_real"
    assert sep_doc["mode"] == "standalone" and sep_doc["verdict"] == "likely_separated"
    assert sep_doc["measurements"]["pa_wk"] >= 0.30
    assert sep_doc["measurements"]["wk_side"] >= 0.20

    assert cli.main(["detect", synth_bundle["sep_vox"], "--reference", synth_bundle["mix"]]) == 0
    human = capsys.readouterr().out
    assert "verdict: likely_separated (standalone)" in human
    assert "pa_wk" in human and "wk_side" in human
    assert "alignment:" in human and "coherence" in human and "drift" in human

    assert cli.main(["detect", synth_bundle["sep_vox"], "-r", synth_bundle["mix"], "--json"]) == 0
    cli_doc = json.loads(capsys.readouterr().out)
    mcp_doc, failed = _mcp_call(
        {"paths": [synth_bundle["sep_vox"]], "references": [synth_bundle["mix"]]},
        tmp_path, monkeypatch,
    )
    assert not failed
    assert cli_doc == sep_doc == mcp_doc
    assert _fingerprint(synth_bundle["sep_vox"]) == before_vox
    assert _fingerprint(synth_bundle["mix"]) == before_mix


def test_excerpt_slicing_and_localized_graft_sections(synth_bundle, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))

    # Full 16 s clip has a 4 s graft in [6.0, 10.0]: held at inconclusive with flagged section
    full_doc = jobs.detect_provenance(synth_bundle["graft_vox"], {}, references=synth_bundle["graft_mix"])
    assert full_doc["verdict"] == "inconclusive"
    assert "localized_separation" in full_doc["reason_codes"]
    flagged = [s for s in full_doc["sections"] if s["verdict"] == "likely_separated"]
    assert flagged
    assert flagged[0]["start"] < 7.0 and flagged[0]["end"] > 9.0

    # Human CLI prints the flagged timestamped sections
    assert cli.main(["detect", synth_bundle["graft_vox"], "-r", synth_bundle["graft_mix"]]) == 0
    human = capsys.readouterr().out
    assert "sections:" in human and "likely_separated" in human

    # Slicing inside the clean opening [0, 5.5s] scores clean, while [6.0, 10.0s] scores separated
    clean_slice = jobs.detect_provenance(
        synth_bundle["graft_vox"], {}, references=synth_bundle["graft_mix"],
        start=0.0, duration=5.5,
    )
    graft_slice = jobs.detect_provenance(
        synth_bundle["graft_vox"], {}, references=synth_bundle["graft_mix"],
        start=6.0, duration=4.0,
    )
    assert clean_slice["verdict"] == "likely_real"
    assert clean_slice["reference"]["excerpt_start"] == 0.0
    assert clean_slice["reference"]["excerpt_duration"] == 5.5
    assert graft_slice["verdict"] == "likely_separated"
    assert graft_slice["reference"]["excerpt_start"] == 6.0
    assert graft_slice["reference"]["excerpt_duration"] == 4.0
    assert graft_slice["sections"][0]["start"] >= 6.0

    # A start past EOF is an error (exit 1 / MCP isError), not a silent_input verdict
    assert cli.main([
        "detect", synth_bundle["graft_vox"], "-r", synth_bundle["graft_mix"], "--start", "100",
    ]) == 1
    assert "past the end" in capsys.readouterr().err

    err_text, failed = _mcp_call(
        {"paths": [synth_bundle["graft_vox"]], "references": [synth_bundle["graft_mix"]],
         "start": 100},
        tmp_path, monkeypatch,
    )
    assert failed and "past the end" in err_text


# ----------------------------------------------------------- paired & muxed pair

def test_paired_dispatch_human_grafts_and_non_mutation(synth_bundle, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    before = {k: _fingerprint(synth_bundle[k]) for k in ("real_vox", "real_back", "sep_vox", "sep_back", "mix")}

    # Without reference: always inconclusive (never likely_real or likely_separated)
    unconfirmed = jobs.detect_provenance([synth_bundle["real_vox"], synth_bundle["real_back"]], {})
    assert unconfirmed["mode"] == "paired"
    assert unconfirmed["verdict"] == "inconclusive"
    assert "no_shared_audio" in unconfirmed["reason_codes"]

    # With reference: confirmed by standalone residual tests
    confirmed_real = jobs.detect_provenance(
        [synth_bundle["real_vox"], synth_bundle["real_back"]], {},
        references=synth_bundle["mix"],
    )
    confirmed_sep = jobs.detect_provenance(
        [synth_bundle["sep_vox"], synth_bundle["sep_back"]], {},
        references=synth_bundle["mix"],
    )
    assert confirmed_real["mode"] == "paired" and confirmed_real["verdict"] == "likely_real"
    assert confirmed_sep["mode"] == "paired" and confirmed_sep["verdict"] == "likely_separated"

    # Human output for paired mode shows pair stats and standalone subreports
    assert cli.main([
        "detect", synth_bundle["sep_vox"], synth_bundle["sep_back"],
        "--reference", synth_bundle["mix"],
    ]) == 0
    human = capsys.readouterr().out
    assert "verdict: likely_separated (paired)" in human
    assert "standalone sep_vocals.wav:" in human
    assert "alignment:" in human

    # Nested standalone graft in paired mode is surfaced in CLI human output even when
    # pair alignment fails and top-level sections is empty
    assert cli.main([
        "detect", synth_bundle["graft_vox"], synth_bundle["graft_bass"],
        "--reference", synth_bundle["graft_mix"],
    ]) == 0
    graft_human = capsys.readouterr().out
    assert "localized_separation" in graft_human
    assert "section:" in graft_human and "likely_separated" in graft_human

    # CLI --json and MCP match jobs output
    assert cli.main([
        "detect", synth_bundle["sep_vox"], synth_bundle["sep_back"],
        "--reference", synth_bundle["mix"], "--json",
    ]) == 0
    cli_doc = json.loads(capsys.readouterr().out)
    mcp_doc, failed = _mcp_call(
        {"paths": [synth_bundle["sep_vox"], synth_bundle["sep_back"]],
         "references": [synth_bundle["mix"]]},
        tmp_path, monkeypatch,
    )
    assert not failed
    assert cli_doc == confirmed_sep == mcp_doc

    for k, fp in before.items():
        assert _fingerprint(synth_bundle[k]) == fp


def test_muxed_pair_dispatch_and_non_mutation(synth_bundle, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    sep_mp4 = synth_bundle["sep_stem_mp4"]
    before = _fingerprint(sep_mp4)

    # Streams 3 (Sax) and 4 (Vocals) in the separated .stem.mp4, with mix stream 0
    doc = jobs.detect_provenance(sep_mp4, {}, streams=(3, 4), mix_stream=0)
    assert doc["mode"] == "paired"
    assert doc["measurements"]["muxed"] is True
    assert list(doc["role_mapping"]) == ["stream 3", "stream 4"]
    assert doc["verdict"] == "likely_separated"

    assert cli.main(["detect", sep_mp4, "--streams", "3,4", "--mix-stream", "0"]) == 0
    human = capsys.readouterr().out
    assert "verdict: likely_separated (paired)" in human
    assert "standalone stream 3:" in human

    assert cli.main(["detect", sep_mp4, "--streams", "3,4", "--mix-stream", "0", "--json"]) == 0
    cli_doc = json.loads(capsys.readouterr().out)
    mcp_doc, failed = _mcp_call(
        {"paths": [sep_mp4], "streams": [3, 4], "mix_stream": 0},
        tmp_path, monkeypatch,
    )
    assert not failed
    assert cli_doc == doc == mcp_doc

    # Out-of-range stream index raises ValueError / exit 1
    assert cli.main(["detect", sep_mp4, "--streams", "1,99"]) == 1
    assert "does not exist" in capsys.readouterr().err
    assert _fingerprint(sep_mp4) == before


# ----------------------------------------------------------- multiple references

def test_multiple_references_scored_separately_and_colliding_names(synth_bundle, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    refs = [synth_bundle["other_mix"], synth_bundle["mix"]]

    multi = jobs.detect_provenance(synth_bundle["sep_vox"], {}, references=refs)
    assert "results" in multi and len(multi["results"]) == 2
    first, second = multi["results"]
    assert provenance.check(first)["reference"]["name"] == "other_mix.wav"
    assert provenance.check(second)["reference"]["name"] == "mix.wav"
    assert first["verdict"] == "likely_real"
    assert second["verdict"] == "likely_separated"

    # CLI --json and MCP return identical multi-reference structure
    assert cli.main([
        "detect", synth_bundle["sep_vox"],
        "-r", refs[0], "-r", refs[1], "--json",
    ]) == 0
    cli_multi = json.loads(capsys.readouterr().out)
    mcp_multi, failed = _mcp_call(
        {"paths": [synth_bundle["sep_vox"]], "references": refs},
        tmp_path, monkeypatch,
    )
    assert not failed
    assert cli_multi == multi == mcp_multi

    # Multiple references also work in stem_set mode
    stem_multi = jobs.detect_provenance(synth_bundle["real_stem_mp4"], {}, references=refs)
    assert "results" in stem_multi and len(stem_multi["results"]) == 2
    assert all(r["mode"] == "stem_set" for r in stem_multi["results"])

    # Colliding reference basenames show full paths in human CLI output
    stereo_dir = tmp_path / "stereo"
    atmos_dir = tmp_path / "atmos"
    stereo_dir.mkdir()
    atmos_dir.mkdir()
    r1 = str(stereo_dir / "mix.wav")
    r2 = str(atmos_dir / "mix.wav")
    shutil.copy2(synth_bundle["other_mix"], r1)
    shutil.copy2(synth_bundle["mix"], r2)

    assert cli.main(["detect", synth_bundle["sep_vox"], "-r", r1, "-r", r2]) == 0
    human = capsys.readouterr().out
    assert f"reference: {r1}" in human
    assert f"reference: {r2}" in human
    assert "verdict: likely_real (standalone)" in human
    assert "verdict: likely_separated (standalone)" in human


# ----------------------------------------------------------- inconclusive vs error & JSON safety

def test_inconclusive_exits_zero_while_errors_exit_nonzero(synth_bundle, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))

    rc = cli.main(["detect", synth_bundle["silent"], "-r", synth_bundle["mix"], "--json"])
    assert rc == 0
    raw = capsys.readouterr().out
    doc = json.loads(raw)
    assert doc["verdict"] == "inconclusive"
    assert doc["reason_codes"] == ["silent_input"]
    assert doc["measurements"]["pa_wk"] is None
    assert doc["measurements"]["wk_side"] is None
    assert "NaN" not in raw and "Infinity" not in raw

    mcp_doc, failed = _mcp_call(
        {"paths": [synth_bundle["silent"]], "references": [synth_bundle["mix"]]},
        tmp_path, monkeypatch,
    )
    assert not failed and mcp_doc == doc

    assert cli.main(["detect", str(tmp_path / "nope.wav"), "-r", synth_bundle["mix"]]) == 1
    assert "no such file" in capsys.readouterr().err

    assert cli.main(["detect", synth_bundle["real_vox"]]) == 1
    assert "reference mix" in capsys.readouterr().err

    assert cli.main(["detect", synth_bundle["real_stem_mp4"], "--streams", "bad"]) == 1
    assert "--streams" in capsys.readouterr().err

    err_text, failed = _mcp_call({"paths": [str(tmp_path / "nope.wav")]}, tmp_path, monkeypatch)
    assert failed and "no such file" in err_text

    err_text, failed = _mcp_call({"paths": [synth_bundle["real_vox"]]}, tmp_path, monkeypatch)
    assert failed and "reference mix" in err_text and "--reference" not in err_text


def test_mcp_schema_constraints_and_strict_argument_types(tmp_path, monkeypatch):
    tool = next(t for t in mcp.TOOLS if t["name"] == "detect_provenance")
    props = tool["inputSchema"]["properties"]
    assert props["streams"]["items"]["minimum"] == 0
    assert props["streams"]["uniqueItems"] is True
    assert props["mix_stream"]["minimum"] == 0
    assert props["start"]["minimum"] == 0
    assert props["duration"]["exclusiveMinimum"] == 0

    dummy = tmp_path / "a.wav"
    dummy.write_bytes(b"")
    mix = tmp_path / "m.wav"
    mix.write_bytes(b"")

    for bad_args, expected in (
        ({"paths": str(dummy)}, "paths must be a list"),
        ({"paths": [str(dummy)], "references": str(mix)}, "references must be a list"),
        ({"paths": [str(dummy)], "references": [str(mix)], "start": "1"}, "start must be a number"),
        ({"paths": [str(dummy)], "references": [str(mix)], "start": True}, "start must be a number"),
        ({"paths": [str(dummy)], "references": [str(mix)], "duration": "5"}, "duration must be a number"),
        ({"paths": [str(dummy)], "streams": "1,2"}, "streams must be a list"),
    ):
        err_text, failed = _mcp_call(bad_args, tmp_path, monkeypatch)
        assert failed and expected in err_text


def test_json_rejects_non_finite_values_in_cli_and_mcp(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    bad = {"schema": "pcmusic.provenance", "version": 1, "mode": "standalone",
           "verdict": "inconclusive", "measurements": {"pa_wk": float("nan")}}
    monkeypatch.setattr(jobs, "detect_provenance", lambda *a, **k: bad)

    assert cli.main(["detect", "a.wav", "-r", "b.wav", "--json"]) == 1
    assert "Out of range float values" in capsys.readouterr().err

    err_text, failed = _mcp_call({"paths": ["a.wav"], "references": ["b.wav"]}, tmp_path, monkeypatch)
    assert failed and "Out of range float values" in err_text


# ----------------------------------------------------------- festival post-rip provenance

def test_festival_provenance_mode_and_excerpt_window():
    assert jobs.festival_provenance_mode(None, {}) == "excerpt"
    assert jobs.festival_provenance_mode(None, {"festival": {"provenance": "full"}}) == "full"
    assert jobs.festival_provenance_mode("none", {"festival": {"provenance": "full"}}) == "none"
    with pytest.raises(ValueError, match="unknown provenance mode"):
        jobs.festival_provenance_mode("fast", {})

    assert jobs._excerpt_window(200.0, "excerpt") == (20.0, 80.0)
    assert jobs._excerpt_window(90.0, "excerpt") == (10.0, 80.0)
    assert jobs._excerpt_window(60.0, "excerpt") == (0.0, None)
    assert jobs._excerpt_window(200.0, "full") == (None, None)


def test_rip_festival_runs_provenance_modes_and_reports(synth_bundle, tmp_path, monkeypatch, capsys):
    from bejeweled.sources import festival

    track = {"sid": "t1", "title": "Test Song", "artist": "Tester"}

    # Invalid mode fails before calling festival.rip
    monkeypatch.setattr(festival, "rip", lambda *a, **k: pytest.fail("should not rip"))
    with pytest.raises(ValueError, match="unknown provenance mode"):
        jobs.rip_festival(track, str(tmp_path), {}, provenance="bad")

    # Build a synthetic 5-stem Festival rip (Drums, Bass, Lead, Vocals, Other)
    real_parts = _make_synthetic_stems(10.0, seed=11)
    _, sep_parts = _oracle_separate(real_parts)

    def fake_rip(tr, work, **kwargs):
        os.makedirs(work, exist_ok=True)
        # Split "Other" into Lead + Other to mirror Festival's 5-stem layout
        stems = [
            Stem("Drums", _write_wav(os.path.join(work, "Drums.wav"), sep_parts[0])),
            Stem("Bass", _write_wav(os.path.join(work, "Bass.wav"), sep_parts[1])),
            Stem("Lead", _write_wav(os.path.join(work, "Lead.wav"), 0.5 * sep_parts[2])),
            Stem("Vocals", _write_wav(os.path.join(work, "Vocals.wav"), sep_parts[3])),
            Stem("Other", _write_wav(os.path.join(work, "Other.wav"), 0.5 * sep_parts[2])),
        ]
        return StemSet(title=f"{tr['title']} (FN)", stems=stems, artist=tr["artist"])

    monkeypatch.setattr(festival, "rip", fake_rip)

    # Default excerpt mode on ni-stem output
    out_ni = tmp_path / "ni"
    out_ni.mkdir()
    written = jobs.rip_festival(track, str(out_ni), {"output": {"codec": "alac"}}, fmt="ni-stem")
    prov = written.stem_set.extra.get("provenance")
    assert prov is not None and provenance.check(prov)["verdict"] == "likely_separated"
    assert written.stem_set.extra["provenance_mode"] == "excerpt"

    # CLI _report prints a concise provenance line without noisy synthesized_stream0_mix
    cli._report(written)
    out = capsys.readouterr().out
    assert "provenance: likely_separated (full_stem_separation)" in out
    assert "synthesized_stream0_mix" not in out

    # provenance="none" skips detection completely
    out_none = tmp_path / "none"
    out_none.mkdir()
    monkeypatch.setattr(jobs, "check_festival_provenance",
                        lambda *a, **k: pytest.fail("should not check provenance"))
    written_none = jobs.rip_festival(
        track, str(out_none), {"output": {"codec": "alac"}}, fmt="ni-stem", provenance="none",
    )
    assert "provenance" not in written_none.stem_set.extra


def test_rip_festival_files_format_maps_lead_to_other(tmp_path, monkeypatch):
    from bejeweled.sources import festival

    real_parts = _make_synthetic_stems(10.0, seed=13)
    _, sep_parts = _oracle_separate(real_parts)

    def fake_rip(tr, work, **kwargs):
        os.makedirs(work, exist_ok=True)
        stems = [
            Stem("Drums", _write_wav(os.path.join(work, "Drums.wav"), sep_parts[0])),
            Stem("Bass", _write_wav(os.path.join(work, "Bass.wav"), sep_parts[1])),
            Stem("Lead", _write_wav(os.path.join(work, "Lead.wav"), 0.5 * sep_parts[2])),
            Stem("Vocals", _write_wav(os.path.join(work, "Vocals.wav"), sep_parts[3])),
            Stem("Other", _write_wav(os.path.join(work, "Other.wav"), 0.5 * sep_parts[2])),
        ]
        return StemSet(title=f"{tr['title']} (FN)", stems=stems, artist=tr["artist"])

    monkeypatch.setattr(festival, "rip", fake_rip)
    written = jobs.rip_festival(
        {"sid": "t2", "title": "Five Stems", "artist": "Tester"},
        str(tmp_path), {}, fmt="files", provenance="full",
    )
    prov = written.stem_set.extra["provenance"]
    assert prov["role_mapping"]["Lead"] == "other"
    assert prov["role_mapping"]["Vocals"] == "vocals"
    assert prov["measurements"]["two_part"] is not None
    assert prov["verdict"] == "likely_separated"


def test_report_rip_provenance_shows_excerpt_window_and_localized_spans(capsys):
    cli._report_rip_provenance({
        "verdict": "likely_real",
        "reason_codes": ["pairs_independent", "synthesized_stream0_mix"],
        "reference": {"excerpt_start": 20.0, "excerpt_duration": 80.0},
        "sections": [],
    }, scope="excerpt")
    out = capsys.readouterr().out
    assert "provenance: likely_real (pairs_independent) [0:20.0-1:40.0]" in out

    cli._report_rip_provenance({
        "verdict": "inconclusive",
        "reason_codes": ["localized_shared_phase", "synthesized_stream0_mix"],
        "reference": {},
        "sections": [
            {"start": 0.0, "end": 18.0, "verdict": "inconclusive",
             "pa": 0.25, "pa_side": 0.12, "pair": "Other / Vocals",
             "reason_codes": ["localized_shared_phase"]},
        ],
    }, scope="full")
    out2 = capsys.readouterr().out
    assert "provenance: inconclusive (localized_shared_phase)" in out2
    assert "0:00.0-0:18.0  Other / Vocals" in out2


# ----------------------------------------------------------- combine & convert provenance

def test_combine_and_convert_provenance_modes_and_parser():
    assert jobs.combine_provenance_mode(None, {}) == "excerpt"
    assert jobs.combine_provenance_mode(None, {"combine": {"provenance": "full"}}) == "full"
    assert jobs.combine_provenance_mode("none", {"combine": {"provenance": "full"}}) == "none"
    with pytest.raises(ValueError, match="unknown provenance mode"):
        jobs.combine_provenance_mode("bogus", {})

    assert jobs.convert_provenance_mode(None, {}) == "none"
    assert jobs.convert_provenance_mode(None, {"local": {"provenance": "excerpt"}}) == "excerpt"
    assert jobs.convert_provenance_mode("full", {"local": {"provenance": "none"}}) == "full"
    with pytest.raises(ValueError, match="unknown provenance mode"):
        jobs.convert_provenance_mode("bogus", {})

    parser = cli.build_parser()
    assert parser.parse_args(["combine", "graft", "s.stem.mp4", "m.wav", "--provenance", "full"]).provenance == "full"
    assert parser.parse_args(["combine", "extend", "s.stem.mp4", "m.wav", "--provenance", "none"]).provenance == "none"
    assert parser.parse_args(["combine", "assemble", "--mix", "m.wav", "--instrumental", "i.wav", "--provenance", "excerpt"]).provenance == "excerpt"
    assert parser.parse_args(["convert", "folder", "--provenance", "excerpt"]).provenance == "excerpt"


def _stub_separator(ffmpeg, monkeypatch, events: list[str] | None = None):
    """Lightweight separator stub for combine provenance tests."""
    from bejeweled.sources import combine, separate

    def fake(path, work_dir, **kwargs):
        if events is not None:
            events.append("separate")
        os.makedirs(work_dir, exist_ok=True)
        audio = combine._decode(ffmpeg, path, 44100)
        stems = [
            Stem(name, combine._encode(ffmpeg, audio * share, 44100, os.path.join(work_dir, f"{name}.wav")))
            for name, share in (("Drums", 0.4), ("Bass", 0.3), ("Other", 0.2), ("Vocals", 0.1))
        ]
        return StemSet(title="x", stems=stems, source="stub")

    monkeypatch.setattr(separate, "separate", fake)


def test_assemble_provenance_runs_before_separation_and_catches_fake_parts(
    ffmpeg, tmp_path, monkeypatch, capsys
):
    from bejeweled.sources import combine

    # pcmusic.align.find_offset needs at least 3 x 10s chunks
    parts_real = _make_synthetic_stems(36.0, seed=55)
    mix_arr, parts_sep = _oracle_separate(parts_real)
    mix_wav = _write_wav(tmp_path / "mix.wav", mix_arr)
    real_back_wav = _write_wav(tmp_path / "real_back.wav", sum(parts_real[:3]))
    sep_back_wav = _write_wav(tmp_path / "sep_back.wav", sum(parts_sep[:3]))
    real_vox_wav = _write_wav(tmp_path / "real_vox.wav", parts_real[3])

    # Invalid mode fails before combine.assemble runs
    with pytest.raises(ValueError, match="unknown provenance mode"):
        jobs.assemble_file(
            str(tmp_path), {}, mix=mix_wav, instrumental=sep_back_wav,
            provenance="invalid",
        )

    # 1) Fake instrumental + mix: standalone detection fires BEFORE separation
    events: list[str] = []
    _stub_separator(ffmpeg, monkeypatch, events)
    seen = {}

    def on_prov(doc, mode):
        events.append("provenance")
        seen["doc"], seen["mode"] = doc, mode
        cli._report_input_provenance(doc, mode)

    written = jobs.assemble_file(
        str(tmp_path / "fake_inst"), {"output": {"codec": "alac"}},
        mix=mix_wav, instrumental=sep_back_wav,
        fmt="files", on_provenance=on_prov,
    )
    assert events == ["provenance", "separate"]
    assert seen["mode"] == "excerpt"
    prov = written.stem_set.extra["input_provenance"]
    assert provenance.check(prov)["mode"] == "standalone"
    assert prov["verdict"] == "likely_separated"
    assert "input instrumental: likely_separated" in capsys.readouterr().out

    # 2) Real instrumental (offset by +1.5s) + mix: aligned first, detected as likely_real
    real_back_audio = combine._decode(ffmpeg, real_back_wav, 44100)
    shifted_inst = combine._encode(
        ffmpeg,
        np.concatenate([np.zeros((int(1.5 * 44100), 2), dtype=np.float32), real_back_audio]),
        44100, str(tmp_path / "shifted_real_inst.wav"),
    )
    written_real = jobs.assemble_file(
        str(tmp_path / "real_inst"), {"output": {"codec": "alac"}},
        mix=mix_wav, instrumental=shifted_inst, fmt="files",
    )
    assert written_real.stem_set.extra["input_provenance"]["verdict"] == "likely_real"

    # 3) All three: real acapella + fake instrumental + mix -> paired catches the fake instrumental
    #    and reports per-part verdicts in CLI output
    written_all = jobs.assemble_file(
        str(tmp_path / "all_three"), {"output": {"codec": "alac"}},
        mix=mix_wav, instrumental=sep_back_wav,
        acapella=real_vox_wav, fmt="files",
        on_provenance=cli._report_input_provenance,
    )
    all_prov = written_all.stem_set.extra["input_provenance"]
    assert all_prov["mode"] == "paired"
    assert all_prov["verdict"] == "likely_separated"
    assert all_prov["measurements"]["standalone"]["acapella"]["verdict"] == "likely_real"
    assert all_prov["measurements"]["standalone"]["instrumental"]["verdict"] == "likely_separated"
    out = capsys.readouterr().out
    assert "input parts: likely_separated" in out
    assert "acapella: likely_real" in out
    assert "instrumental: likely_separated" in out

    # 4) Instrumental + acapella without mix -> inconclusive, notes pass --mix to confirm
    written_nomix = jobs.assemble_file(
        str(tmp_path / "no_mix"), {"output": {"codec": "alac"}},
        instrumental=real_back_wav, acapella=real_vox_wav,
        fmt="files", on_provenance=cli._report_input_provenance,
    )
    nomix_prov = written_nomix.stem_set.extra["input_provenance"]
    assert nomix_prov["mode"] == "paired"
    assert nomix_prov["verdict"] == "inconclusive"
    assert nomix_prov["confounders"]["unconfirmed_without_mix"] is True
    assert "pass --mix to confirm" in capsys.readouterr().out

    # 5) provenance="none" skips check_assembly_provenance completely
    monkeypatch.setattr(jobs, "check_assembly_provenance",
                        lambda *a, **k: pytest.fail("should not check provenance"))
    written_none = jobs.assemble_file(
        str(tmp_path / "none"), {"output": {"codec": "alac"}},
        mix=mix_wav, instrumental=sep_back_wav,
        fmt="files", provenance="none",
    )
    assert "input_provenance" not in written_none.stem_set.extra


def test_graft_and_extend_provenance_run_before_separation(
    synth_bundle, ffmpeg, tmp_path, monkeypatch, capsys
):
    from bejeweled.sources import combine

    # Invalid mode fails fast before doing any work
    with pytest.raises(ValueError, match="unknown provenance mode"):
        jobs.graft_file(synth_bundle["sep_stem_mp4"], synth_bundle["mix"], str(tmp_path), {}, provenance="bad")
    with pytest.raises(ValueError, match="unknown provenance mode"):
        jobs.extend_file(synth_bundle["sep_stem_mp4"], synth_bundle["mix"], str(tmp_path), {}, provenance="bad")

    # Build a 4-stem separated folder to test folder inputs too
    sep_folder = tmp_path / "Sep Song"
    jobs.stem_file_to_files(synth_bundle["sep_stem_mp4"], str(sep_folder))

    # Graft: provenance fires BEFORE separate.separate
    events: list[str] = []
    _stub_separator(ffmpeg, monkeypatch, events)
    monkeypatch.setattr(
        combine, "graft",
        lambda clean, donor, work, **kw: StemSet(
            title=clean.title, stems=clean.stems, master=clean.master,
            extra={"graft": combine.Graft("Vocals", 0.0, 0.0, [combine.Window(1.0, 2.0)], [])},
        ),
    )

    written = jobs.graft_file(
        str(sep_folder), synth_bundle["mix"], str(tmp_path / "graft_out"),
        {"output": {"codec": "alac"}}, fmt="files",
        on_provenance=lambda doc, mode: (events.append("provenance"), cli._report_input_provenance(doc, mode)),
    )
    assert events == ["provenance", "separate"]
    assert written.stem_set.extra["input_provenance"]["verdict"] == "likely_separated"
    assert "input stems: likely_separated" in capsys.readouterr().out

    # Extend: provenance fires BEFORE combine.extend on a .stem.mp4 input
    ext_events: list[str] = []

    def fake_extend(given, mix_path, work, **kw):
        ext_events.append("extend")
        os.makedirs(work, exist_ok=True)
        return StemSet(
            title=given.title, stems=given.stems, master=given.master,
            extra={"extension": combine.Extension(
                [combine.Piece(0.0, 5.0, "stems"), combine.Piece(5.0, 8.0, "separated")],
                [], 120.0,
            )},
        )

    monkeypatch.setattr(combine, "extend", fake_extend)
    written_ext = jobs.extend_file(
        synth_bundle["sep_stem_mp4"], synth_bundle["mix"], str(tmp_path / "ext_out"),
        {"output": {"codec": "alac"}}, fmt="files",
        on_provenance=lambda doc, mode: (ext_events.append("provenance"), cli._report_input_provenance(doc, mode)),
    )
    assert ext_events == ["provenance", "extend"]
    assert written_ext.stem_set.extra["input_provenance"]["verdict"] == "likely_separated"
    assert "input stems: likely_separated" in capsys.readouterr().out

    # provenance="none" skips check_stem_provenance
    monkeypatch.setattr(jobs, "check_stem_provenance",
                        lambda *a, **k: pytest.fail("should not check provenance"))
    written_skip = jobs.extend_file(
        synth_bundle["sep_stem_mp4"], synth_bundle["mix"], str(tmp_path / "ext_none"),
        {"output": {"codec": "alac"}}, fmt="files", provenance="none",
    )
    assert "input_provenance" not in written_skip.stem_set.extra


def test_convert_provenance_opt_in_for_folders_and_stem_files(
    synth_bundle, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))

    # Unpack both real and separated .stem.mp4 into folders to test folder conversion
    real_folder = tmp_path / "Real Folder"
    sep_folder = tmp_path / "Sep Folder"
    jobs.stem_file_to_files(synth_bundle["real_stem_mp4"], str(real_folder))
    jobs.stem_file_to_files(synth_bundle["sep_stem_mp4"], str(sep_folder))

    # Default (no --provenance): skips provenance check completely
    real_check = jobs.check_stem_provenance
    monkeypatch.setattr(jobs, "check_stem_provenance",
                        lambda *a, **k: pytest.fail("convert should default to provenance=none"))
    assert cli.main([
        "convert", str(sep_folder), "--codec", "alac", "--no-cover",
        "-o", str(tmp_path / "default.stem.mp4"),
    ]) == 0
    assert "provenance:" not in capsys.readouterr().out
    monkeypatch.setattr(jobs, "check_stem_provenance", real_check)

    # Opt-in --provenance excerpt on separated folder -> reports likely_separated
    assert cli.main([
        "convert", str(sep_folder), "--codec", "alac", "--no-cover",
        "--provenance", "excerpt", "-o", str(tmp_path / "sep_checked.stem.mp4"),
    ]) == 0
    out_sep = capsys.readouterr().out
    assert "provenance: likely_separated (full_stem_separation)" in out_sep

    # Opt-in via [local] provenance = "excerpt" in config on real folder -> reports likely_real
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[local]\nprovenance = "excerpt"\n')
    monkeypatch.setenv("BEJEWELED_CONFIG", str(cfg_path))
    assert cli.main([
        "convert", str(real_folder), "--codec", "alac", "--no-cover",
        "-o", str(tmp_path / "real_checked.stem.mp4"),
    ]) == 0
    out_real = capsys.readouterr().out
    assert "provenance: likely_real" in out_real

    # Converting a .stem.mp4 (--format files) with --provenance excerpt reports provenance too
    assert cli.main([
        "convert", synth_bundle["sep_stem_mp4"], "--format", "files",
        "--provenance", "excerpt", "-o", str(tmp_path / "unpacked_sep"),
    ]) == 0
    assert "provenance: likely_separated (full_stem_separation)" in capsys.readouterr().out

    # Invalid [local] provenance fails fast with exit 1
    cfg_path.write_text('[local]\nprovenance = "bogus"\n')
    assert cli.main(["convert", str(real_folder), "--no-cover"]) == 1
    assert "unknown provenance mode" in capsys.readouterr().err


def test_report_input_provenance_formats_standalone_sections_and_paired_clean(capsys):
    # Standalone with localized separation span prints only likely_separated sections
    cli._report_input_provenance({
        "mode": "standalone",
        "verdict": "inconclusive",
        "reason_codes": ["localized_separation"],
        "role_mapping": {"acapella": "candidate"},
        "reference": {"excerpt_start": 0.0, "excerpt_duration": 80.0},
        "sections": [
            {"start": 0.0, "end": 5.0, "verdict": "likely_real", "pa_wk": 0.01, "reason_codes": []},
            {"start": 6.0, "end": 10.0, "verdict": "likely_separated", "pa_wk": 0.55,
             "wk_side": 0.42, "reason_codes": ["shared_mixture_phase"]},
        ],
    }, scope="excerpt")
    out = capsys.readouterr().out
    assert "input acapella: inconclusive (localized_separation) [0:00.0-1:20.0]" in out
    assert "0:06.0-0:10.0" in out
    assert "0:00.0-0:05.0" not in out

    # Clean paired verdict stays concise on one line
    cli._report_input_provenance({
        "mode": "paired",
        "verdict": "likely_real",
        "reason_codes": ["no_shared_audio", "confirmed_by_standalone"],
        "measurements": {
            "standalone": {
                "acapella": {"verdict": "likely_real", "reason_codes": ["independent_residual_phase"]},
                "instrumental": {"verdict": "likely_real", "reason_codes": ["independent_residual_phase"]},
            },
        },
        "reference": {},
        "sections": [],
    }, scope="full")
    out2 = capsys.readouterr().out.strip().splitlines()
    assert out2 == ["input parts: likely_real (no_shared_audio, confirmed_by_standalone)"]


# ----------------------------------------------------------- stored provenance MP4 tag

def test_provenance_tag_payload_includes_versions_and_strips_paths():
    from bejeweled import __version__

    doc = {
        "schema": "pcmusic.provenance",
        "version": 1,
        "estimator_version": "1.0.0",
        "mode": "standalone",
        "verdict": "inconclusive",
        "reason_codes": ["localized_separation"],
        "role_mapping": {"instrumental": "candidate"},
        "reference": {
            "path": "/secret/local/path/mix.flac",
            "name": "mix.flac",
            "kind": "external",
            "excerpt_start": 20.0,
            "excerpt_duration": 80.0,
        },
        "sections": [
            {"start": 20.0, "end": 25.0, "verdict": "likely_real", "pa_wk": 0.01},
            {"start": 30.0, "end": 34.0, "verdict": "likely_separated", "pa_wk": 0.55},
        ],
    }
    raw = jobs.provenance_tag(doc, subject="input", scope="excerpt")
    assert "/secret/local/path" not in raw
    assert "mix.flac" not in raw
    data = json.loads(raw)
    assert data["version"] == 1
    assert data["bejeweled"] == __version__
    assert data["pcmusic"] and data["pcmusic"] != "unknown"
    assert data["estimator"] == "1.0.0"
    assert data["subject"] == "input"
    assert data["part"] == "instrumental"
    assert data["scope"] == "excerpt"
    assert data["excerpt"] == {"start": 20.0, "duration": 80.0}
    assert data["verdict"] == "inconclusive"
    assert data["sections"] == [{"start": 30.0, "end": 34.0, "verdict": "likely_separated"}]


def test_detect_write_is_opt_in_and_validated(synth_bundle, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    copy_mp4 = str(tmp_path / "copy.stem.mp4")
    shutil.copy2(synth_bundle["sep_stem_mp4"], copy_mp4)
    before = _fingerprint(copy_mp4)

    # Plain detect never writes the tag
    assert cli.main(["detect", copy_mp4]) == 0
    capsys.readouterr()
    assert _fingerprint(copy_mp4) == before
    assert jobs.read_provenance_tag(copy_mp4) is None

    # --write rejects non-MP4, two-file pairs, and multiple references
    assert cli.main(["detect", synth_bundle["sep_vox"], "-r", synth_bundle["mix"], "--write"]) == 1
    assert "--write" in capsys.readouterr().err
    assert cli.main(["detect", synth_bundle["sep_vox"], synth_bundle["sep_back"], "--write"]) == 1
    assert "--write" in capsys.readouterr().err
    assert cli.main([
        "detect", copy_mp4, "-r", synth_bundle["mix"], "-r", synth_bundle["other_mix"], "--write",
    ]) == 1
    assert "at most one reference" in capsys.readouterr().err
    assert _fingerprint(copy_mp4) == before

    # --write on a single .stem.mp4 writes the bejeweled:provenance tag and shows in info
    assert cli.main(["detect", copy_mp4, "--write"]) == 0
    capsys.readouterr()
    tag = jobs.read_provenance_tag(copy_mp4)
    assert tag is not None
    assert tag["subject"] == "stems"
    assert tag["mode"] == "stem_set"
    assert tag["scope"] == "full"
    assert tag["verdict"] == "likely_separated"
    assert tag["bejeweled"] and tag["pcmusic"] and tag["estimator"]

    assert cli.main(["info", copy_mp4]) == 0
    info_out = capsys.readouterr().out
    assert "provenance  likely_separated (full_stem_separation) [full]" in info_out
    assert f"bejeweled {tag['bejeweled']}" in info_out
    assert f"pcmusic {tag['pcmusic']}" in info_out


def test_festival_combine_and_convert_write_provenance_metadata(
    synth_bundle, ffmpeg, tmp_path, monkeypatch, capsys
):
    from bejeweled.sources import combine, festival

    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "none.toml"))
    real_parts = _make_synthetic_stems(10.0, seed=21)
    _, sep_parts = _oracle_separate(real_parts)

    # 1) Festival rip writes subject="stems" by default, and respects write_provenance=False
    def fake_rip(tr, work, **kwargs):
        os.makedirs(work, exist_ok=True)
        stems = [
            Stem("Drums", _write_wav(os.path.join(work, "Drums.wav"), sep_parts[0])),
            Stem("Bass", _write_wav(os.path.join(work, "Bass.wav"), sep_parts[1])),
            Stem("Lead", _write_wav(os.path.join(work, "Lead.wav"), 0.5 * sep_parts[2])),
            Stem("Vocals", _write_wav(os.path.join(work, "Vocals.wav"), sep_parts[3])),
            Stem("Other", _write_wav(os.path.join(work, "Other.wav"), 0.5 * sep_parts[2])),
        ]
        return StemSet(title=f"{tr['title']} (FN)", stems=stems, artist=tr["artist"])

    monkeypatch.setattr(festival, "rip", fake_rip)
    track = {"sid": "t9", "title": "Meta Song", "artist": "Tester"}
    written_fest = jobs.rip_festival(track, str(tmp_path / "fest_on"), {"output": {"codec": "alac"}})
    fest_tag = jobs.read_provenance_tag(written_fest.path)
    assert fest_tag is not None
    assert fest_tag["subject"] == "stems"
    assert fest_tag["scope"] == "excerpt"
    assert fest_tag["verdict"] == "likely_separated"
    assert fest_tag["bejeweled"] and fest_tag["pcmusic"]

    written_fest_off = jobs.rip_festival(
        track, str(tmp_path / "fest_off"),
        {"output": {"codec": "alac"}, "metadata": {"write_provenance": False}},
    )
    assert written_fest_off.stem_set.extra["provenance"]["verdict"] == "likely_separated"
    assert jobs.read_provenance_tag(written_fest_off.path) is None

    # 2) combine assemble writes subject="input" with per-part breakdown
    _stub_separator(ffmpeg, monkeypatch)
    parts36 = _make_synthetic_stems(36.0, seed=77)
    mix36, sep36 = _oracle_separate(parts36)
    mix_wav = _write_wav(tmp_path / "m36.wav", mix36)
    sep_inst_wav = _write_wav(tmp_path / "si36.wav", sum(sep36[:3]))
    real_vox_wav = _write_wav(tmp_path / "rv36.wav", parts36[3])

    written_asm = jobs.assemble_file(
        str(tmp_path / "asm_out"), {"output": {"codec": "alac"}},
        mix=mix_wav, instrumental=sep_inst_wav, acapella=real_vox_wav,
    )
    asm_tag = jobs.read_provenance_tag(written_asm.path)
    assert asm_tag is not None
    assert asm_tag["subject"] == "input"
    assert asm_tag["mode"] == "paired"
    assert asm_tag["verdict"] == "likely_separated"
    assert asm_tag["parts"]["acapella"]["verdict"] == "likely_real"
    assert asm_tag["parts"]["instrumental"]["verdict"] == "likely_separated"

    assert cli.main(["info", written_asm.path]) == 0
    asm_info = capsys.readouterr().out
    assert "provenance  input parts: likely_separated" in asm_info
    assert "acapella: likely_real" in asm_info
    assert "instrumental: likely_separated" in asm_info

    # 3) combine graft writes subject="input" onto the written .stem.mp4
    monkeypatch.setattr(
        combine, "graft",
        lambda clean, donor, work, **kw: StemSet(
            title=clean.title, stems=clean.stems, master=clean.master,
            extra={"graft": combine.Graft("Vocals", 0.0, 0.0, [combine.Window(1.0, 2.0)], [])},
        ),
    )
    written_graft = jobs.graft_file(
        synth_bundle["sep_stem_mp4"], synth_bundle["mix"], str(tmp_path / "graft_meta"),
        {"output": {"codec": "alac"}},
    )
    graft_tag = jobs.read_provenance_tag(written_graft.path)
    assert graft_tag is not None
    assert graft_tag["subject"] == "input"
    assert graft_tag["verdict"] == "likely_separated"

    # 4) convert on a folder with --provenance excerpt writes tag; existing .stem.mp4 is untouched
    sep_folder = tmp_path / "Sep Conv"
    jobs.stem_file_to_files(synth_bundle["sep_stem_mp4"], str(sep_folder))
    conv_out = str(tmp_path / "conv_meta.stem.mp4")
    assert cli.main([
        "convert", str(sep_folder), "--codec", "alac", "--no-cover",
        "--provenance", "excerpt", "-o", conv_out,
    ]) == 0
    capsys.readouterr()
    conv_tag = jobs.read_provenance_tag(conv_out)
    assert conv_tag is not None and conv_tag["subject"] == "stems" and conv_tag["verdict"] == "likely_separated"

    existing_copy = str(tmp_path / "existing.stem.mp4")
    shutil.copy2(synth_bundle["sep_stem_mp4"], existing_copy)
    before_existing = _fingerprint(existing_copy)
    assert cli.main([
        "convert", existing_copy, "--format", "files",
        "--provenance", "excerpt", "-o", str(tmp_path / "unpacked_existing"),
    ]) == 0
    assert _fingerprint(existing_copy) == before_existing
