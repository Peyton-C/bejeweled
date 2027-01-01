"""Grafting: lining two versions of a stem up, finding where they differ, splicing."""
import os

import numpy as np
import pytest

from pcmusic.stems import Stem, StemSet

from bejeweled import ffmpeg as ff
from bejeweled import jobs
from bejeweled.sources import combine

RATE = 44100
SECONDS = 40
OFFSET = 5000
SWAPPED = (20.0, 20.4)
DONOR_GAIN = 0.8


def _word(rng, pitch, length):
    """A burst with a few harmonics and a little noise, shaped like a sung word."""
    t = np.arange(length) / RATE
    tone = sum(np.sin(2 * np.pi * pitch * n * t) / n for n in range(1, 6))
    return (0.2 * tone + 0.01 * rng.standard_normal(length)) * np.hanning(length)


def _vocal(swap: bool):
    """Forty seconds of words, one every half second, optionally with one swapped."""
    rng = np.random.default_rng(7)
    out = np.zeros(SECONDS * RATE)
    for index in range(SECONDS * 2):
        start, length = int(index * 0.5 * RATE), int(0.4 * RATE)
        pitch = 180 + 40 * (index * 7 % 11)
        word = _word(rng, pitch, length)
        if swap and SWAPPED[0] <= index * 0.5 < SWAPPED[1]:
            word = _word(rng, 1900, length)
        out[start:start + length] = word
    return np.stack([out, out], axis=1).astype(np.float32)


@pytest.fixture(scope="module")
def clean():
    return _vocal(swap=False)


@pytest.fixture(scope="module")
def donor():
    """The other version: one word different, quieter, and starting later."""
    late = np.zeros((OFFSET, 2), dtype=np.float32)
    return np.concatenate([late, _vocal(swap=True) * DONOR_GAIN])


@pytest.fixture(scope="module")
def ffmpeg():
    try:
        return ff.find_ffmpeg()
    except ff.FFmpegError:
        pytest.skip("FFmpeg not available")


# ------------------------------------------------------------------------ alignment

def test_the_offset_is_found_to_the_sample(clean, donor):
    assert combine.find_offset(clean, donor, RATE) == OFFSET


def test_a_donor_that_starts_early_has_a_negative_offset(clean, donor):
    assert combine.find_offset(donor, clean, RATE) == -OFFSET


def test_a_different_recording_is_refused(clean):
    other = np.random.default_rng(1).standard_normal(clean.shape).astype(np.float32) * 0.1
    with pytest.raises(ValueError, match="do not line up"):
        combine.find_offset(clean, other, RATE)


def test_a_version_at_another_speed_is_refused(clean):
    """One offset cannot hold, so nothing is grafted out of step."""
    stretched = np.interp(np.arange(0, len(clean), 1.0005), np.arange(len(clean)), clean[:, 0])
    stretched = np.stack([stretched, stretched], axis=1).astype(np.float32)
    with pytest.raises(ValueError, match="drift apart|do not line up"):
        combine.find_offset(clean, stretched, RATE)


# ------------------------------------------------------------------------- windows

def _aligned(clean, donor):
    return combine.place(donor, OFFSET, len(clean))


def test_only_the_swapped_word_is_a_window(clean, donor):
    windows, only_clean, gain = combine.find_windows(clean, _aligned(clean, donor), RATE)
    assert only_clean == []
    assert len(windows) == 1
    assert windows[0].start == pytest.approx(SWAPPED[0], abs=0.15)
    assert windows[0].end == pytest.approx(SWAPPED[1], abs=0.15)
    assert gain == pytest.approx(1 / DONOR_GAIN, rel=0.02)


def test_identical_versions_have_no_windows(clean):
    assert combine.find_windows(clean, clean, RATE)[:2] == ([], [])


def test_a_word_only_the_clean_stem_has_is_left_alone(clean, donor):
    """Grafting silence over it would delete something real."""
    aligned = _aligned(clean, donor).copy()
    aligned[int(30.0 * RATE):int(30.4 * RATE)] = 0
    windows, only_clean, _ = combine.find_windows(clean, aligned, RATE)
    assert len(windows) == 1
    assert len(only_clean) == 1
    assert only_clean[0].start == pytest.approx(30.0, abs=0.15)


def test_a_word_muted_in_the_clean_stem_is_grafted(clean, donor):
    muted = clean.copy()
    muted[int(10.0 * RATE):int(10.4 * RATE)] = 0
    windows, only_clean, _ = combine.find_windows(muted, _aligned(clean, donor), RATE)
    assert [round(w.start) for w in windows] == [10, 20]
    assert only_clean == []


# -------------------------------------------------------------------------- splice

def test_splice_leaves_everything_outside_the_window_untouched(clean, donor):
    aligned = _aligned(clean, donor)
    out = combine.splice(clean, aligned, [combine.Window(*SWAPPED)], RATE)
    reach = combine.PRE_SECONDS + combine.FADE_SECONDS + 0.001
    before = int((SWAPPED[0] - reach) * RATE)
    after = int((SWAPPED[1] + combine.POST_SECONDS + combine.FADE_SECONDS + 0.001) * RATE)
    assert np.array_equal(out[:before], clean[:before])
    assert np.array_equal(out[after:], clean[after:])
    middle = slice(int(SWAPPED[0] * RATE), int(SWAPPED[1] * RATE))
    assert np.array_equal(out[middle], aligned[middle])


def test_a_window_at_the_very_start_or_end_does_not_overrun(clean):
    out = combine.splice(clean, clean * 0, [combine.Window(0.0, 0.1),
                                            combine.Window(SECONDS - 0.1, SECONDS)], RATE)
    assert out.shape == clean.shape
    assert not out[:100].any() and not out[-100:].any()


# --------------------------------------------------------------------------- graft

@pytest.fixture
def stem_files(clean, donor, ffmpeg, tmp_path):
    folder = tmp_path / "Clean Song"
    folder.mkdir()
    paths = {}
    for name in ("Drums", "Bass", "Other"):
        paths[name] = combine._encode(ffmpeg, clean * 0.1, RATE, str(folder / f"{name}.wav"))
    paths["Vocals"] = combine._encode(ffmpeg, clean, RATE, str(folder / "Vocals.wav"))
    paths["master"] = combine._encode(ffmpeg, clean * 1.3, RATE, str(folder / "Master.wav"))
    paths["donor"] = combine._encode(ffmpeg, donor, RATE, str(tmp_path / "donor.wav"))
    paths["folder"] = str(folder)
    return paths


def _decode(ffmpeg, path):
    return combine._decode(ffmpeg, path, RATE)


def test_graft_rewrites_one_stem_and_the_mixdown(stem_files, clean, ffmpeg, tmp_path):
    stem_set = StemSet(
        title="Clean Song", master=stem_files["master"],
        stems=[Stem(n, stem_files[n]) for n in ("Drums", "Bass", "Other", "Vocals")])
    out = combine.graft(stem_set, stem_files["donor"], str(tmp_path / "work"))

    report = out.extra["graft"]
    assert report.stem == "Vocals"
    assert report.offset == pytest.approx(OFFSET / RATE)
    assert len(report.windows) == 1

    # The other stems are the same files, and the originals are never written to
    assert [s.path for s in out.stems[:3]] == [stem_files[n] for n in ("Drums", "Bass", "Other")]
    assert out.require("Vocals").path != stem_files["Vocals"]
    assert np.array_equal(_decode(ffmpeg, stem_files["Vocals"]), clean)

    vocal = _decode(ffmpeg, out.require("Vocals").path)
    changed = np.abs(vocal - clean).max(axis=1) > 1e-6
    assert changed[int(20.1 * RATE)]
    assert not changed[:int(19.5 * RATE)].any() and not changed[int(21 * RATE):].any()

    # The mixdown changes by exactly what the stem did, keeping its own level
    master = _decode(ffmpeg, out.master)
    assert np.allclose(master - clean * 1.3, vocal - clean, atol=1e-6)


def test_graft_needs_the_stem_it_grafts(stem_files, tmp_path):
    stem_set = StemSet(title="x", stems=[Stem("Drums", stem_files["Drums"])])
    with pytest.raises(KeyError, match="Vocals"):
        combine.graft(stem_set, stem_files["donor"], str(tmp_path / "work"))


# -------------------------------------------------------------------------- titles

@pytest.mark.parametrize("title,marker,carry,expected", [
    ("Work Work (FN)", "(+RF)", None, "Work Work (FN +RF)"),
    ("Work Bitch", "(+RF)", "Work Work (FN)", "Work Bitch (FN +RF)"),
    ("Song", "(+HY)", None, "Song (+HY)"),
    ("Song", "(+RF)", "Song", "Song (+RF)"),
    # Not a marker, so it is part of the title
    ("Song (Remix)", "(+RF)", None, "Song (Remix) (+RF)"),
    ("Work Work (FN)", None, None, "Work Work (FN)"),
    ("Work Bitch", None, "Work Work (FN)", "Work Bitch (FN)"),
    ("Work Work (FN)", "explicit", None, "Work Work (FN) explicit"),
    # A second pass by the same separator adds nothing to the marker
    ("HOT TO GO! (demo version) (FN +RF)", "(+RF)", None, "HOT TO GO! (demo version) (FN +RF)"),
    ("HOT TO GO! (Extended)", "(FN +RF)", "HOT TO GO! (demo version) (FN +RF)",
     "HOT TO GO! (Extended) (FN +RF)"),
    ("Work Work (FN +RF)", "(+HY)", None, "Work Work (FN +RF +HY)"),
])
def test_the_marker_joins_one_the_stems_already_had(title, marker, carry, expected):
    assert combine.mark_title(title, marker, carry_from=carry) == expected


def test_each_separator_has_its_own_marker():
    assert [combine.title_marker(s) for s in ("roformer", "hybrid", "demucs")] == [
        "(+RF)", "(+HY)", "(+DE)"]


# ----------------------------------------------------------------------------- job

@pytest.fixture
def fake_separator(stem_files, monkeypatch):
    """Stands in for a separation of the mix, handing back the prepared donor."""
    from bejeweled.sources import separate

    def fake(path, work_dir, **kwargs):
        os.makedirs(work_dir, exist_ok=True)
        vocals = os.path.join(work_dir, "Vocals.wav")
        with open(stem_files["donor"], "rb") as src, open(vocals, "wb") as dst:
            dst.write(src.read())
        return StemSet(title="mix", stems=[Stem("Vocals", vocals)], source="a separator")

    monkeypatch.setattr(separate, "separate", fake)


def test_the_job_writes_a_marked_stem_file_and_cleans_up(stem_files, fake_separator, tmp_path):
    out = tmp_path / "out"
    written = jobs.graft_file(stem_files["folder"], stem_files["donor"], str(out), {},
                              title="Explicit Song")
    assert os.path.basename(written.path) == "Explicit Song (+RF).stem.mp4"
    assert written.stem_set.comment.endswith("vocals grafted in 1 places from a separator")
    assert os.listdir(out) == ["Explicit Song (+RF).stem.mp4"]
    # The folder of stems it read is as it was
    assert sorted(os.listdir(stem_files["folder"])) == [
        "Bass.wav", "Drums.wav", "Master.wav", "Other.wav", "Vocals.wav"]


def test_files_format_gives_a_whole_folder(stem_files, fake_separator, tmp_path):
    written = jobs.graft_file(stem_files["folder"], stem_files["donor"], str(tmp_path / "out"),
                              {}, fmt="files")
    assert written.stem_set.title == "Clean Song (+RF)"
    assert sorted(os.listdir(written.path)) == [
        "Bass.wav", "Drums.wav", "Master.wav", "Other.wav", "Vocals.wav"]


def test_nothing_is_written_when_nothing_differs(stem_files, monkeypatch, tmp_path):
    from bejeweled.sources import separate

    same = StemSet(title="mix", stems=[Stem("Vocals", stem_files["Vocals"])], source="x")
    monkeypatch.setattr(separate, "separate", lambda *a, **k: same)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="nothing to graft"):
        jobs.graft_file(stem_files["folder"], stem_files["donor"], str(out), {})
    assert not out.exists() or os.listdir(out) == []


def test_graft_job_asks_for_vocals_only(stem_files, monkeypatch, tmp_path):
    from bejeweled.sources import separate

    seen = []

    def fake(path, work_dir, **kwargs):
        seen.append(kwargs)
        os.makedirs(work_dir, exist_ok=True)
        vocals = os.path.join(work_dir, "Vocals.wav")
        with open(stem_files["donor"], "rb") as src, open(vocals, "wb") as dst:
            dst.write(src.read())
        return StemSet(title="mix", stems=[Stem("Vocals", vocals)], source="vocals_mel_band_roformer")

    monkeypatch.setattr(separate, "separate", fake)
    jobs.graft_file(stem_files["folder"], stem_files["donor"], str(tmp_path / "out"), {})
    assert len(seen) == 1 and seen[0].get("vocals_only") is True


# ------------------------------------------------------------------------ assemble

PART_GAIN = 1.25


def _backing():
    """Forty seconds with nobody singing: a bass note, a kick on the beat and noise
    that never repeats, so there is only one offset it lines up at."""
    rng = np.random.default_rng(3)
    t = np.arange(SECONDS * RATE) / RATE
    beat = np.exp(-((t % 0.5) * 12))
    out = 0.15 * np.sin(2 * np.pi * 50 * t) * beat + 0.05 * rng.standard_normal(len(t)) * beat
    return np.stack([out, out], axis=1).astype(np.float32)


@pytest.fixture(scope="module")
def backing():
    return _backing()


@pytest.fixture(scope="module")
def song(clean, backing):
    return clean + backing


def _pumped(backing):
    """The same instrumental from a master that ducks 1 dB on every kick."""
    t = np.arange(len(backing)) / RATE
    return backing * (1 - 0.11 * np.exp(-((t % 0.5) * 12)))[:, None].astype(np.float32)


def test_the_gain_a_part_sits_at_is_found(song, backing):
    assert combine.fit_gain(song, backing * PART_GAIN) == pytest.approx(1 / PART_GAIN, rel=0.01)


def test_parts_out_of_line_are_still_brought_to_their_level(song, backing, clean):
    # The same parts from a transfer that sits a little out of line with the mix
    instrumental, acapella = backing * PART_GAIN, np.roll(clean, 30, axis=0) * PART_GAIN
    assert abs(combine.fit_gain(song, acapella)) < 0.5 / PART_GAIN
    levels = combine.fit_levels(song, {"instrumental": instrumental, "acapella": acapella}, RATE)
    assert levels == pytest.approx({"instrumental": 1 / PART_GAIN, "acapella": 1 / PART_GAIN},
                                   rel=0.05)
    alone = combine.fit_levels(song, {"acapella": acapella}, RATE)
    assert alone["acapella"] == pytest.approx(1 / PART_GAIN, rel=0.05)


def test_an_exact_instrumental_nulls_cleanly(song, backing, clean):
    assert combine.null_depth(song, clean, RATE) > combine.NULL_CLEAN_DB


def test_a_master_that_pumps_does_not_null_cleanly(song, backing):
    assert combine.null_depth(song, song - _pumped(backing), RATE) < combine.NULL_CLEAN_DB


def test_a_pair_a_sample_apart_does_not_null_cleanly(song, backing):
    assert combine.null_depth(song, song - np.roll(backing, 1, axis=0), RATE) < combine.NULL_CLEAN_DB


@pytest.mark.parametrize("parts,separator,expected", [
    (("mix", "instrumental"), "roformer", "(RF IN)"),
    (("mix", "acapella"), "roformer", "(RF AC)"),
    (("instrumental", "acapella"), "hybrid", "(HY AC IN)"),
    (("mix", "instrumental", "acapella"), "demucs", "(DE AC IN)"),
])
def test_the_marker_names_the_parts_that_helped(parts, separator, expected):
    assert combine.assembly_marker(parts, separator) == expected


@pytest.mark.parametrize("title,expected", [
    ("Song (Instrumental)", "Song"),
    ("Song - Acapella", "Song"),
    ("Song [A Cappella Version]", "Song"),
    ("Song (Remix)", "Song (Remix)"),
    ("Instrumental", "Instrumental"),
])
def test_a_part_named_in_a_title_is_dropped(title, expected):
    assert combine.plain_title(title) == expected


@pytest.fixture
def parts(song, backing, clean, ffmpeg, tmp_path):
    """The three files, the two parts louder than they sit in the mix and starting
    later, as separately released parts do."""
    folder = tmp_path / "parts"
    folder.mkdir()
    late = np.zeros((OFFSET, 2), dtype=np.float32)

    def write(name, audio):
        return combine._encode(ffmpeg, audio, RATE, str(folder / f"{name}.wav"))

    return {
        "mix": write("Song", song),
        "instrumental": write("Song (Instrumental)",
                              np.concatenate([late, backing * PART_GAIN])),
        "acapella": write("Song (Acapella)", np.concatenate([late, clean * PART_GAIN])),
        "pumped": write("Song (Pumped)", _pumped(backing)),
    }


@pytest.fixture
def splitter(ffmpeg, monkeypatch):
    """Stands in for a separator: everything it is given is drums and bass, a tenth
    of it mistaken for voice. Records what it was asked to separate."""
    from bejeweled.sources import separate

    heard = []

    def fake(path, work_dir, **kwargs):
        os.makedirs(work_dir, exist_ok=True)
        audio = combine._decode(ffmpeg, path, RATE)
        heard.append(audio)
        shares = {"Drums": 0.5, "Bass": 0.4, "Other": 0.0, "Vocals": 0.1}
        stems = [Stem(name, combine._encode(ffmpeg, audio * share, RATE,
                                            os.path.join(work_dir, f"{name}.wav")))
                 for name, share in shares.items()]
        return StemSet(title="x", stems=stems, source="a separator")

    monkeypatch.setattr(separate, "separate", fake)
    return heard


def _stems(ffmpeg, stem_set):
    return {s.name: combine._decode(ffmpeg, s.path, RATE) for s in stem_set.stems}


def test_an_instrumental_that_nulls_leaves_the_vocal(parts, splitter, song, backing, clean,
                                                    ffmpeg, tmp_path):
    out = combine.assemble(str(tmp_path / "work"), mix=parts["mix"],
                           instrumental=parts["instrumental"])
    report = out.extra["assembly"]
    assert (report.vocals, report.separated) == ("null", ["instrumental"])
    assert report.offsets["instrumental"] == pytest.approx(OFFSET / RATE)
    assert report.gains_db["instrumental"] == pytest.approx(-20 * np.log10(PART_GAIN), abs=0.1)

    # Only the instrumental was separated, at the level it has in the mix
    assert len(splitter) == 1
    assert np.allclose(splitter[0], backing, atol=2e-3)
    stems = _stems(ffmpeg, out)
    # Voice the separator heard in the instrumental is not the vocal
    assert np.allclose(stems["Vocals"], clean, atol=2e-3)
    assert np.allclose(stems["Other"], backing * 0.1, atol=2e-3)
    assert np.allclose(stems["Drums"] + stems["Bass"] + stems["Other"], backing, atol=2e-3)
    assert out.master == parts["mix"] and out.title == "Song"


def test_an_instrumental_that_does_not_null_has_the_remainder_separated(
        parts, splitter, song, ffmpeg, tmp_path):
    out = combine.assemble(str(tmp_path / "work"), mix=parts["mix"],
                           instrumental=parts["pumped"])
    report = out.extra["assembly"]
    assert (report.vocals, report.separated) == ("separated", ["instrumental", "remainder"])
    assert report.null_db < combine.NULL_CLEAN_DB
    # The vocal is what the separator heard as voice in the remainder, and only there
    assert np.allclose(_stems(ffmpeg, out)["Vocals"], splitter[1] * 0.1, atol=1e-4)
    # Whatever each separation heard, the stems still sum to the mix
    assert np.allclose(sum(_stems(ffmpeg, out).values()), song, atol=1e-4)


def test_an_acapella_is_the_vocal_and_the_rest_of_the_mix_is_separated(
        parts, splitter, backing, clean, ffmpeg, tmp_path):
    out = combine.assemble(str(tmp_path / "work"), mix=parts["mix"],
                           acapella=parts["acapella"])
    report = out.extra["assembly"]
    assert (report.vocals, report.separated) == ("acapella", ["remainder"])
    assert np.allclose(splitter[0], backing, atol=2e-3)
    assert np.allclose(_stems(ffmpeg, out)["Vocals"], clean, atol=2e-3)


def test_an_acapella_that_will_not_come_out_leaves_the_mix_whole(
        parts, splitter, song, clean, ffmpeg, tmp_path):
    # A sample a second slow, which no one offset lines up
    at = np.arange(len(clean)) * (1 + 1 / RATE)
    slow = np.stack([np.interp(at, np.arange(len(clean)), clean[:, side])
                     for side in (0, 1)], axis=1).astype(np.float32)
    acapella = combine._encode(ffmpeg, slow * PART_GAIN, RATE, str(tmp_path / "slow.wav"))
    out = combine.assemble(str(tmp_path / "work"), mix=parts["mix"], acapella=acapella)
    report = out.extra["assembly"]
    assert (report.vocals, report.separated) == ("acapella", ["mix"])
    assert np.allclose(splitter[0], song, atol=1e-4)
    # The acapella at the level it sits at, and none of what the separator called voice
    assert report.gains_db["acapella"] == pytest.approx(-20 * np.log10(PART_GAIN), abs=0.5)
    vocals = _stems(ffmpeg, out)["Vocals"]
    assert np.sqrt(np.mean(vocals ** 2)) == pytest.approx(np.sqrt(np.mean(clean ** 2)), rel=0.06)


def test_all_three_separate_only_the_instrumental(parts, splitter, backing, clean, ffmpeg,
                                                  tmp_path):
    out = combine.assemble(str(tmp_path / "work"), mix=parts["mix"],
                           instrumental=parts["instrumental"], acapella=parts["acapella"])
    assert out.extra["assembly"].separated == ["instrumental"]
    assert len(splitter) == 1
    assert np.allclose(_stems(ffmpeg, out)["Vocals"], clean, atol=2e-3)
    assert out.master == parts["mix"]


def test_two_parts_without_a_mix_start_together_and_sum_to_the_mixdown(
        parts, splitter, ffmpeg, tmp_path):
    out = combine.assemble(str(tmp_path / "work"), instrumental=parts["instrumental"],
                           acapella=parts["acapella"])
    report = out.extra["assembly"]
    assert report.offsets == {} and report.vocals == "acapella"
    assert out.title == "Song"
    master = _decode(ffmpeg, out.master)
    assert np.allclose(master, sum(_stems(ffmpeg, out).values()), atol=1e-5)
    assert os.path.dirname(out.master) == str(tmp_path / "work")


def test_one_part_alone_is_refused(parts, tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        combine.assemble(str(tmp_path / "work"), mix=parts["mix"])
    assert not (tmp_path / "work").exists()


def test_the_assembly_job_writes_a_marked_stem_file_and_cleans_up(parts, splitter, tmp_path):
    out = tmp_path / "out"
    written = jobs.assemble_file(str(out), {}, mix=parts["mix"],
                                 instrumental=parts["instrumental"])
    assert os.path.basename(written.path) == "Song (RF IN).stem.mp4"
    assert written.stem_set.comment.endswith("a separator, assembled from mix and instrumental")
    assert os.listdir(out) == ["Song (RF IN).stem.mp4"]
    assert len(os.listdir(os.path.dirname(parts["mix"]))) == 4


def test_the_assembly_job_names_a_folder_after_the_song(parts, splitter, tmp_path):
    written = jobs.assemble_file(str(tmp_path / "out"), {}, fmt="files", title="Other Name",
                                 instrumental=parts["instrumental"], acapella=parts["acapella"])
    assert written.stem_set.title == "Other Name (RF AC IN)"
    assert os.path.basename(written.path) == "Song - stems"
    assert sorted(os.listdir(written.path)) == [
        "Bass.wav", "Drums.wav", "Master.wav", "Other.wav", "Vocals.wav"]


# -------------------------------------------------------------------------- extend

BEAT = 0.5           # 120 BPM
CUT = (16.0, 20.0)   # what the other version leaves out of the stems
NEW = 8.0            # and the stretch it has in that place instead
LEAD = 0.3           # silence before it starts
OTHER_GAIN = 0.8


def _band(seed, seconds, start_beat=0):
    """Four stems on a 120 BPM grid that never repeat, so there is only one place
    any stretch of them lines up: a kick on every beat at a level of its own, a bass
    note per beat, noise, and words."""
    rng = np.random.default_rng(seed)
    length = int(seconds * RATE)
    t = np.arange(length) / RATE
    drums, bass = np.zeros(length), np.zeros(length)
    for beat in range(int(seconds / BEAT)):
        start, size = int(beat * BEAT * RATE), int(0.2 * RATE)
        hit = rng.standard_normal(size) * np.exp(-np.arange(size) / (0.03 * RATE))
        drums[start:start + size] += 0.5 * rng.uniform(0.6, 1.0) * hit
        end = min(length, start + int(BEAT * RATE))
        bass[start:end] = 0.2 * np.sin(2 * np.pi * rng.uniform(40, 90) * t[start:end])
    other = 0.03 * rng.standard_normal(length)
    vocals = np.zeros(length)
    for index in range(int(seconds * 2)):
        start, size = int(index * 0.5 * RATE), int(0.4 * RATE)
        vocals[start:start + size] = _word(rng, rng.uniform(180, 600), size)
    return {name: np.stack([x, x], axis=1).astype(np.float32)
            for name, x in (("Drums", drums), ("Bass", bass), ("Other", other),
                            ("Vocals", vocals))}


@pytest.fixture(scope="module")
def band():
    return _band(11, SECONDS)


@pytest.fixture(scope="module")
def extended(band):
    """The other version: a lead-in, the song up to the cut, eight new seconds in its
    place, then the rest, all quieter."""
    song = sum(band.values())
    new = sum(_band(12, NEW).values())
    a, b = (int(s * RATE) for s in CUT)
    lead = np.zeros((int(LEAD * RATE), 2), dtype=np.float32)
    return np.concatenate([lead, song[:a], new, song[b:]]) * OTHER_GAIN


@pytest.fixture
def band_files(band, extended, ffmpeg, tmp_path):
    folder = tmp_path / "Song (FN)"
    folder.mkdir()
    paths = {name: combine._encode(ffmpeg, audio, RATE, str(folder / f"{name}.wav"))
             for name, audio in band.items()}
    paths["master"] = combine._encode(ffmpeg, sum(band.values()), RATE,
                                      str(folder / "Master.wav"))
    paths["extended"] = combine._encode(ffmpeg, extended, RATE,
                                        str(tmp_path / "Song (Extended).wav"))
    paths["folder"] = str(folder)
    return paths


def _band_set(band_files):
    return StemSet(title="Song (FN)", master=band_files["master"], bpm=120.0,
                   stems=[Stem(n, band_files[n]) for n in ("Drums", "Bass", "Other", "Vocals")])


def test_the_grid_is_found_on_the_beat(band):
    period, phase = combine.beat_grid(band["Drums"], RATE)
    assert 60 / period == pytest.approx(120, abs=0.05)
    assert min(phase % BEAT, BEAT - phase % BEAT) < 0.005


def test_noise_has_no_grid():
    noise = np.random.default_rng(5).standard_normal((SECONDS * RATE, 2)).astype(np.float32)
    assert combine.beat_grid(noise, RATE) is None


def test_the_layout_follows_the_other_version(band, extended):
    song = sum(band.values())
    grid = combine.beat_grid(band["Drums"], RATE, 120.0)
    layout = [(s / RATE, e / RATE, None if o is None else o / RATE)
              for s, e, o in combine.lay_out(song, extended, RATE, grid)]
    first, gap, second = CUT[0] + LEAD, CUT[0] + LEAD + NEW, len(extended) / RATE
    expected = [(0, LEAD, None), (LEAD, first, LEAD), (first, gap, None),
                (gap, second, LEAD + NEW - (CUT[1] - CUT[0]))]
    assert len(layout) == len(expected)
    for (s, e, o), (want_s, want_e, want_o) in zip(layout, expected):
        assert s == pytest.approx(want_s, abs=1e-3) and e == pytest.approx(want_e, abs=1e-3)
        assert o == want_o or o == pytest.approx(want_o, abs=1 / RATE)


def test_the_weights_cross_on_each_seam():
    weights = combine._weights([100, 300], 400, 10)
    assert np.allclose(sum(weights), 1)
    assert weights[0][89] == 1 and weights[0][100] == 0 and weights[1][100] == 1


@pytest.fixture
def stand_in(ffmpeg, monkeypatch):
    """A separator that hears half of everything as drums, some as bass and other,
    and no voice at all. Records what it was given."""
    from bejeweled.sources import separate

    heard = []

    def fake(path, work_dir, **kwargs):
        os.makedirs(work_dir, exist_ok=True)
        audio = combine._decode(ffmpeg, path, RATE)
        heard.append(audio)
        shares = {"Drums": 0.5, "Bass": 0.3, "Guitar": 0.2, "Vocals": 0.0}
        stems = [Stem(name, combine._encode(ffmpeg, audio * share, RATE,
                                            os.path.join(work_dir, f"{name}.wav")))
                 for name, share in shares.items()]
        return StemSet(title="x", stems=stems, source="a separator")

    monkeypatch.setattr(separate, "separate", fake)
    return heard


def test_extend_separates_only_what_the_stems_lack(band_files, band, extended, stand_in,
                                                   ffmpeg, tmp_path):
    out = combine.extend(_band_set(band_files), band_files["extended"], str(tmp_path / "work"))
    report = out.extra["extension"]
    assert [p.kind for p in report.pieces] == ["silence", "stems", "separated", "stems"]
    # On the beats either side of the new stretch, to within the grid's precision
    _, before, new_piece, after = report.pieces
    assert new_piece.start == pytest.approx(CUT[0] + LEAD, abs=0.002)
    assert new_piece.end == pytest.approx(CUT[0] + LEAD + NEW, abs=0.002)
    assert (before.offset, after.offset) == (pytest.approx(LEAD, abs=1 / RATE),
                                             pytest.approx(LEAD + NEW - 4, abs=1 / RATE))
    assert [(w.start, w.end) for w in report.dropped] == [pytest.approx(CUT, abs=0.002)]
    assert report.bpm == pytest.approx(120, abs=0.05)

    # Only the new stretch was separated, with context either side
    gap = (round(new_piece.start * RATE), round(new_piece.end * RATE))
    low = gap[0] - int(combine.CONTEXT_SECONDS * RATE)
    assert len(stand_in) == 1
    assert np.allclose(stand_in[0], extended[low:low + len(stand_in[0])], atol=1e-6)

    stems = _stems(ffmpeg, out)
    lead, fade = int(LEAD * RATE), int(combine.FADE_SECONDS * RATE)
    later = round(after.offset * RATE)
    for name, real in band.items():
        assert len(stems[name]) == len(extended)
        # The real stems, untouched, wherever there is no seam
        assert np.allclose(stems[name][lead:gap[0] - fade], real[:gap[0] - fade - lead])
        assert np.allclose(stems[name][gap[1]:], real[gap[1] - later:len(extended) - later])
        assert not stems[name][:lead - fade].any()

    # The new stretch from the separator, each stem brought to its neighbour's level,
    # and the guitar given to Other, there being nowhere else for it
    inside = slice(gap[0] + fade, gap[1] - fade)
    assert not stems["Vocals"][inside].any()
    mix_gain = 1 / OTHER_GAIN
    for name, share in (("Drums", 0.5), ("Bass", 0.3), ("Other", 0.2)):
        gain = 10 ** (report.gains_db[name] / 20)
        assert np.allclose(stems[name][inside], extended[inside] * share * gain, atol=1e-5)
        assert abs(report.gains_db[name] - 20 * np.log10(mix_gain)) <= combine.STEM_GAIN_RANGE_DB

    # The mixdown is the other version's own mix there, at the stems' level
    master = _decode(ffmpeg, out.master)
    assert np.allclose(master[inside], extended[inside] * mix_gain, atol=1e-5)
    song = sum(band.values())
    assert np.allclose(master[gap[1]:], song[gap[1] - later:len(extended) - later], atol=1e-5)


def test_a_shorter_edit_is_only_the_stems(band_files, band, stand_in, ffmpeg, tmp_path):
    song = sum(band.values())
    a, b = (int(s * RATE) for s in CUT)
    path = combine._encode(ffmpeg, np.concatenate([song[:a], song[b:]]), RATE,
                           str(tmp_path / "edit.wav"))
    out = combine.extend(_band_set(band_files), path, str(tmp_path / "work"))
    report = out.extra["extension"]
    assert not stand_in and report.separated == 0
    assert [p.kind for p in report.pieces] == ["stems", "stems"]
    assert [(w.start, w.end) for w in report.dropped] == [pytest.approx(CUT, abs=1e-3)]
    drums = _stems(ffmpeg, out)["Drums"]
    fade = int(combine.FADE_SECONDS * RATE)
    assert np.allclose(drums[:a - fade], band["Drums"][:a - fade])
    assert np.allclose(drums[a:], band["Drums"][b:])


def test_a_version_at_another_speed_cannot_be_laid_out(band):
    song = sum(band.values())
    at = np.arange(0, len(song), 1.003)
    fast = np.stack([np.interp(at, np.arange(len(song)), song[:, side])
                     for side in (0, 1)], axis=1).astype(np.float32)
    with pytest.raises(ValueError, match="drift apart|do not line up"):
        combine.lay_out(song, fast, RATE)


def test_the_extend_job_writes_a_marked_stem_file_and_cleans_up(band_files, stand_in, tmp_path):
    out = tmp_path / "out"
    written = jobs.extend_file(band_files["folder"], band_files["extended"], str(out), {})
    assert os.path.basename(written.path) == "Song (Extended) (FN +RF).stem.mp4"
    assert "8.0s separated by a separator" in written.stem_set.comment
    assert os.listdir(out) == ["Song (Extended) (FN +RF).stem.mp4"]
    assert sorted(os.listdir(band_files["folder"])) == [
        "Bass.wav", "Drums.wav", "Master.wav", "Other.wav", "Vocals.wav"]


def test_a_shorter_edit_gets_no_marker_of_its_own(band_files, band, stand_in, ffmpeg, tmp_path):
    song = sum(band.values())
    a, b = (int(s * RATE) for s in CUT)
    path = combine._encode(ffmpeg, np.concatenate([song[:a], song[b:]]), RATE,
                           str(tmp_path / "Song (Radio Edit).wav"))
    written = jobs.extend_file(band_files["folder"], path, str(tmp_path / "out"), {},
                               fmt="files")
    assert written.stem_set.title == "Song (Radio Edit) (FN)"


def test_the_same_edit_is_refused(band_files, stand_in, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="same edit"):
        jobs.extend_file(band_files["folder"], band_files["master"], str(out), {})
    assert not out.exists() or os.listdir(out) == []


def test_fission_graft_loads_only_vocals(stem_files, fake_fission, tmp_path):
    import json

    written = jobs.graft_file(stem_files["folder"], stem_files["donor"], str(tmp_path / "out"),
                              {}, separator="fission-large", fmt="files", provenance="none")
    assert written.stem_set.title.endswith("(+SFL)")
    options = json.loads(fake_fission.read_text())
    assert options["stems"] == ["vocals"]
    assert options["quality"] == "highest"


def test_fission_extension(band_files, fake_fission, tmp_path):
    written = jobs.extend_file(band_files["folder"], band_files["extended"], str(tmp_path / "out"),
                               {}, separator="fission-small", fmt="files", provenance="none")
    assert written.stem_set.title.endswith("(FN +SFS)")
    assert len(fake_fission.read_text().splitlines()) == 1


@pytest.mark.parametrize("helpers, marker", [
    ({"instrumental": "pumped"}, "(SFL IN)"),
    ({"acapella": "acapella"}, "(SFL AC)"),
    ({"instrumental": "instrumental", "acapella": "acapella"}, "(SFL AC IN)"),
])
def test_fission_assembly(parts, fake_fission, tmp_path, helpers, marker):
    import json

    written = jobs.assemble_file(str(tmp_path / "out"), {}, mix=parts["mix"],
                                 **{k: parts[v] for k, v in helpers.items()},
                                 separator="fission-large", quality="high", provenance="none",
                                 fmt="files")
    assert written.stem_set.title.endswith(marker)
    assert json.loads(fake_fission.read_text())["quality"] == "high"


def test_small_graft_corrects_before_selecting_vocals(stem_files, fake_fission, tmp_path):
    import json

    written = jobs.graft_file(stem_files["folder"], stem_files["donor"], str(tmp_path / "out"),
                              {}, separator="fission-small", quality="fast", mixture_consistency=True,
                              fmt="files", provenance="none")
    assert written.stem_set.title.endswith("(+SFS)")
    assert json.loads(fake_fission.read_text())["stems"] is None
