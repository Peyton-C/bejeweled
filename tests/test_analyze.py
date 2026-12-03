"""Beat grids, section cues, and the Serato tags and Mixxx rows they are written to."""
import json
import sqlite3
import struct
import subprocess

import numpy as np
import pytest

from bejeweled import beatgrid, jobs, mixxx, serato
from bejeweled import ffmpeg as ff
from bejeweled import sections as sec
from bejeweled.writers import ni_stem

# Tags written by Serato DJ into an MP4, from Mixxx's test data
# (src/test/serato/data/mp4). The grid is one marker, 115 BPM from 0.2549 s.
SERATO_BEATGRID = ("YXBwbGljYXRpb24vb2N0ZXQtc3RyZWFtAABTZXJhdG8gQmVhdEdyaWQAAQAAAAABPoJ8yULm\n"
                   "AABBf")


# ------------------------------------------------------------------------- serato

def test_a_beat_grid_serato_wrote_reads_back():
    markers, bpm = serato.read_beatgrid(SERATO_BEATGRID)
    assert bpm == 115.0
    assert markers[0][0] == pytest.approx(0.2549, abs=1e-4) and markers[0][1] is None


def test_a_beat_grid_is_written_as_serato_writes_it():
    markers, bpm = serato.read_beatgrid(SERATO_BEATGRID)
    ours = serato.beatgrid(markers, bpm)
    # All but the footer byte, which Serato fills at random, and the character after
    assert serato._unb64(ours.encode()[:-1])[:-1] == serato._unb64(SERATO_BEATGRID.encode()[:-1])[:-1]


def test_tempo_changes_are_markers_with_a_beat_count():
    tag = serato.beatgrid([(0.5, 64), (30.1, 1), (30.6, None)], 100.0)
    markers, bpm = serato.read_beatgrid(tag)
    assert [n for _, n in markers] == [64, 1, None] and bpm == 100.0


def test_markers_must_move_forward():
    with pytest.raises(ValueError):
        serato.beatgrid([(2.0, 4), (1.0, None)], 120)


def test_cues_and_the_lock_round_trip():
    cues = [serato.Cue(0, 1.234, "Verse 1", "#32BE44"), serato.Cue(1, 20, "Chorüs", "#C50A08")]
    back, locked = serato.read_markers2(serato.markers2(cues, True))
    assert back == cues and locked


def test_any_label_length_survives_the_chopped_base64():
    # Serato drops a character from the inner base64 when the last block is short,
    # so every length of entry data has to come back whole
    for n in range(1, 13):
        back, _ = serato.read_markers2(serato.markers2([serato.Cue(0, 1, "x" * n)]))
        assert back[0].label == "x" * n


def test_rewriting_keeps_entries_it_does_not_replace():
    existing = serato.markers2([serato.Cue(0, 1, "Mine")], False)
    entries = serato.entries_of(existing)
    entries.insert(0, (b"COLOR", b"\x00\xff\xff\xff"))
    entries.append((b"LOOP", b"\x00" * 20))
    body = b"\x01\x01" + b"".join(serato._entry(k, p) for k, p in entries) + b"\x00"
    outer = serato._MARKERS2_PREFIX + b"\x01\x01" + serato._b64(body, chop=True)
    existing = serato._b64(outer.ljust(470, b"\x00")).decode()

    locked_only = serato.markers2(None, True, existing=existing)
    assert serato.read_markers2(locked_only) == ([serato.Cue(0, 1, "Mine")], True)
    assert [k for k, _ in serato.entries_of(locked_only)] == [b"COLOR", b"CUE", b"LOOP", b"BPMLOCK"]

    replaced = serato.markers2([serato.Cue(0, 2, "Verse")], None, existing=existing)
    assert serato.read_markers2(replaced)[0] == [serato.Cue(0, 2, "Verse")]
    assert [k for k, _ in serato.entries_of(replaced)][0] == b"COLOR"


def test_only_eight_hotcues_fit():
    with pytest.raises(ValueError):
        serato.markers2([serato.Cue(8, 1)])


# --------------------------------------------------------------------------- grid

def _beats(segments, start=0.5):
    """Beat times for (bpm, count) segments played one after another."""
    times, at = [], start
    for bpm, count in segments:
        for _ in range(count):
            times.append(at)
            at += 60 / bpm
    return np.array(times)


def test_a_steady_song_gets_one_tempo_from_its_first_downbeat():
    beats = _beats([(128, 256)], start=0.31)
    found = beatgrid.fit(beats, beats[1::4], 130)
    grid = found.grid
    assert grid.bpm == pytest.approx(128, abs=0.01)
    assert grid.beat_zero == pytest.approx(beats[1], abs=0.005)
    assert grid.changes == [] and found.downbeat_found
    assert grid.markers() == [(pytest.approx(grid.beat_zero), None)]


def test_a_passage_at_another_tempo_becomes_a_change():
    beats = _beats([(135, 320), (120, 96)])
    found = beatgrid.fit(beats, beats[::4], beats[-1] + 1)
    grid = found.grid
    assert grid.bpm == pytest.approx(135, abs=0.01)
    assert len(grid.changes) == 1
    assert grid.changes[0]["bpm"] == pytest.approx(120, abs=0.05)
    assert grid.changes[0]["time"] == pytest.approx(beats[320], abs=0.03)
    markers = grid.markers()
    assert markers[-1][1] is None and all(n >= 1 for _, n in markers[:-1])
    # Every tracked beat lands on the grid
    assert np.abs(grid.beat_at(beats) - np.round(grid.beat_at(beats))).max() < 0.02


def _ramp(steady_bpm, steady_beats, end_bpm, ramp_beats, start=0.5):
    """A steady stretch, then the tempo sliding evenly down to end_bpm."""
    tempos = np.r_[np.full(steady_beats, steady_bpm), np.linspace(steady_bpm, end_bpm, ramp_beats)]
    return start + np.r_[0, np.cumsum(60 / tempos[:-1])]


def _jitter(beats, seed=1):
    """Beat This's 20 ms frames, and a little wander besides."""
    noise = np.random.default_rng(seed).normal(0, 0.004, len(beats))
    return np.round((beats + noise) / 0.02) * 0.02


def test_a_slowing_outro_is_followed_to_its_end():
    # Good Luck, Babe!'s outro, 117 down to 81 over about 30 beats
    beats = _jitter(_ramp(117, 360, 81, 32))
    found = beatgrid.fit(beats, beats[::4], beats[-1] + 1)
    grid = found.grid
    assert grid.varies
    assert grid.bpm == pytest.approx(117, abs=0.2)
    error = np.abs(beats - grid.time_at(np.round(grid.beat_at(beats))))
    assert np.median(error) < 0.010 and error.max() < 0.040
    stretch = grid.moving()[-1]
    assert stretch[2] > stretch[3] and stretch[3] < 90
    # Markers move forward, a beat or more apart, so Serato and Mixxx take them
    markers = grid.markers()
    assert all(n >= 1 for _, n in markers[:-1])
    assert all(b[0] > a[0] for a, b in zip(markers, markers[1:]))


def test_a_drifting_band_is_followed():
    # A live band wandering between 116 and 118
    tempos = 117 + np.sin(np.arange(400) / 60)
    beats = _jitter(0.5 + np.r_[0, np.cumsum(60 / tempos[:-1])])
    grid = beatgrid.fit(beats, beats[::4], beats[-1] + 1).grid
    assert grid.varies
    error = np.abs(beats - grid.time_at(np.round(grid.beat_at(beats))))
    assert np.median(error) < 0.010


def test_a_steady_song_with_a_wandering_tracker_keeps_one_tempo():
    beats = _jitter(_beats([(135, 450)]))
    # Beat This wandering for a few beats, as it does on 3
    beats[200:205] -= np.array([0.02, 0.04, 0.04, 0.04, 0.02])
    grid = beatgrid.fit(beats, beats[::4], beats[-1] + 1).grid
    assert not grid.varies and len(grid.markers()) == 1


def test_a_lost_pulse_is_not_followed():
    rng = np.random.default_rng(3)
    steady = _beats([(87, 300)])
    # Beats far too often and at random, as in Runaway's vocoder outro
    lost = np.sort(steady[-1] + rng.uniform(0.3, 60, 200))
    beats = np.r_[steady, lost]
    found = beatgrid.fit(beats, steady[::4], beats[-1] + 1)
    assert found.grid.bpm == pytest.approx(87, abs=0.05)
    numbers = beatgrid.number_beats(found.grid, beats)
    assert np.isnan(numbers[300:]).mean() > 0.5
    assert found.off_grid and found.off_grid[-1][1] > steady[-1]


def test_the_grid_that_fits_its_beats_better_is_kept():
    steady = _beats([(70, 200)])
    clean = beatgrid.fit(steady, steady[::4], steady[-1] + 1)
    # The same song with a stretch where the tracker lost the pulse, as a voice can
    # pull it off a piano
    lost = steady.copy()
    lost[60:120] += np.random.default_rng(2).uniform(0.15, 0.35, 60) * 60 / 70
    rough = beatgrid.fit(np.sort(lost), steady[::4], steady[-1] + 1)
    assert rough.off_grid
    assert beatgrid._better(clean, rough) and not beatgrid._better(rough, clean)


def test_a_grid_at_another_count_never_replaces_the_mix():
    slow = _beats([(70, 200)])
    fast = _beats([(140, 400)])
    mix = beatgrid.fit(slow, slow[::4], slow[-1] + 1)
    mix.off_grid = [(10.0, 60.0)]
    assert not beatgrid._better(beatgrid.fit(fast, fast[::4], fast[-1] + 1), mix)


def test_too_few_beats_is_no_grid():
    with pytest.raises(beatgrid.GridError):
        beatgrid.fit(np.array([0.5, 1.0, 1.5]), np.array([]), 2)


# ----------------------------------------------------------------------- sections

def _lyrics(folder, name, artist, title, duration, sections):
    path = folder / name
    path.write_text(json.dumps({"source": {"artist": artist, "title": title, "duration": duration},
                                "sections": [{"part": p, "begin": b, "end": b + 5}
                                             for p, b in sections]}))
    return str(path)


def test_lyrics_are_found_by_artist_and_title_without_the_marker(tmp_path):
    path = _lyrics(tmp_path, "Britney Spears - Toxic.json", "Britney Spears", "Toxic", 198, [])
    assert sec.find_lyrics(str(tmp_path), "britney spears", "Toxic (RF AT)") == path
    assert sec.find_lyrics(str(tmp_path), "Britney Spears", "Toxic (FN +RF)") == path
    assert sec.find_lyrics(str(tmp_path), "Someone Else", "Toxic") is None


def test_lyrics_for_another_edit_are_refused(tmp_path):
    path = _lyrics(tmp_path, "a.json", "A", "B", 194.1, [("Verse", 10)])
    with pytest.raises(sec.LyricsError):
        sec.read_sections(path, 210.3)
    assert sec.read_sections(path, 194.15)


def test_sections_merge_snap_to_bars_and_gain_an_intro():
    grid = beatgrid.Grid(120, 1.0)  # a bar every 2 s from 1 s
    parts = [sec.Section("Verse", 8.9), sec.Section("Verse", 15.2), sec.Section("PreChorus", 21.1),
             sec.Section("Chorus", 24.8), sec.Section("Verse", 33.0), sec.Section("Chorus", 41.0)]
    cues = sec.to_cues(parts, grid, 60)
    assert [(c.label, c.start) for c in cues] == [
        ("Intro", 1.0), ("Verse 1", 9.0), ("Pre-Chorus", 21.0), ("Chorus 1", 25.0),
        ("Verse 2", 33.0), ("Chorus 2", 41.0)]
    assert cues[3].color == sec.COLORS["Chorus"]


def test_phrases_keep_every_block_lettered_within_its_section():
    parts = [sec.Section(p, t) for p, t in [("Verse", 5.6), ("Verse", 12.8), ("Verse", 20.0),
                                            ("Refrain", 30.6), ("Chorus", 45.1), ("Chorus", 51.9),
                                            ("Verse", 73.2), ("Chorus", 105.7)]]
    assert [c.label for c in sec.to_cues(parts)] == [
        "Verse 1", "Refrain", "Chorus 1", "Verse 2", "Chorus 2"]
    labels = [c.label for c in sec.to_cues(parts, phrases=True)]
    assert labels == ["Verse 1a", "Verse 1b", "Verse 1c", "Refrain", "Chorus 1a", "Chorus 1b",
                      "Verse 2", "Chorus 2"]
    assert all(sec.is_section_label(label) for label in labels)


def test_past_the_limit_the_build_ups_go_first():
    cues = [sec.SectionCue(f"{p} {i}", i, "#000000", p) for i, p in enumerate(
        ["Intro", "Verse", "PreChorus", "Chorus", "Verse", "PreChorus", "Chorus", "Bridge",
         "Chorus", "Outro"])]
    kept, dropped = sec.fit(cues, 8)
    assert len(kept) == 8 and dropped == ["PreChorus 5", "PreChorus 2"]
    assert [c.part for c in kept][-1] == "Outro"


def test_every_section_label_is_recognised_again():
    parts = [sec.Section(p, i * 10.0) for i, p in enumerate(
        ["Intro", "Verse", "PreChorus", "Chorus", "Verse", "Interlude", None, "Outro"])]
    labels = [c.label for c in sec.to_cues(parts)]
    assert "Section" in labels and all(sec.is_section_label(label) for label in labels)
    assert not sec.is_section_label("Drop") and not sec.is_section_label("my verse")


# ------------------------------------------------------------------------- mixxx

def test_a_steady_grid_is_a_mixxx_beatgrid():
    # The bytes Mixxx wrote itself for a 128 BPM track from frame 6241
    version, blob = mixxx.beats_blob(beatgrid.Grid(128.0, 6241 / 44100), 10, 44100)
    assert version == "BeatGrid-2.0"
    assert blob.hex().upper() == "0A09090000000000006040120308E130"


def test_a_grid_with_changes_is_a_mixxx_beatmap():
    grid = beatgrid.Grid(120, 0.5, 4, [{"time": 8.5, "bpm": 100}])
    version, blob = mixxx.beats_blob(grid, 12, 1000)
    assert version == "BeatMap-1.0"
    frames, at = [], 0
    while at < len(blob):
        assert blob[at] == 0x0A
        size = blob[at + 1]
        beat = blob[at + 2:at + 2 + size]
        value, shift = 0, 0
        for byte in beat[1:]:
            value |= (byte & 0x7F) << shift
            shift += 7
        frames.append(value)
        at += 2 + size
    # From the beat before beat zero, the first in the recording
    assert frames[:3] == [0, 500, 1000]
    assert 8500 in frames and frames[-1] - frames[-2] == 600


@pytest.fixture
def library(tmp_path, monkeypatch):
    db = sqlite3.connect(tmp_path / "mixxxdb.sqlite")
    db.executescript("""
        CREATE TABLE track_locations (id INTEGER PRIMARY KEY, location TEXT UNIQUE);
        CREATE TABLE library (id INTEGER PRIMARY KEY, location INTEGER, bpm FLOAT,
            beats BLOB, beats_version TEXT, beats_sub_version TEXT DEFAULT '',
            bpm_lock INTEGER DEFAULT 0, samplerate INTEGER, mixxx_deleted INTEGER);
        CREATE TABLE cues (id INTEGER PRIMARY KEY AUTOINCREMENT, track_id INTEGER NOT NULL,
            type INTEGER DEFAULT 0 NOT NULL, position INTEGER DEFAULT -1 NOT NULL,
            length INTEGER DEFAULT 0 NOT NULL, hotcue INTEGER DEFAULT -1 NOT NULL,
            label TEXT DEFAULT '' NOT NULL, color INTEGER DEFAULT 4294901760 NOT NULL);
    """)
    track = tmp_path / "song.stem.mp4"
    track.write_bytes(b"")
    db.execute("INSERT INTO track_locations VALUES (7, ?)", (str(track),))
    db.execute("INSERT INTO library (id, location, bpm, samplerate) VALUES (3, 7, 120, 44100)")
    db.commit()
    db.close()
    monkeypatch.setattr(mixxx, "is_running", lambda: False)
    monkeypatch.setattr(mixxx, "backup_dir", lambda: str(tmp_path / "backups"))
    return mixxx.Library(str(tmp_path / "mixxxdb.sqlite")), str(track)


CUES = [sec.SectionCue("Intro", 0.5, "#0044FF", "Intro"), sec.SectionCue("Verse", 10, "#32BE44", "Verse")]


def _cues(lib):
    db = sqlite3.connect(lib.database)
    return db.execute("SELECT hotcue, label FROM cues ORDER BY hotcue").fetchall()


def test_section_cues_go_on_hotcue_9_and_up(library):
    lib, track = library
    done = lib.write(track, beatgrid.Grid(128.0, 0.5), 60, CUES)
    assert done["grid"] and done["cues"] == 2
    db = sqlite3.connect(lib.database)
    assert db.execute("SELECT bpm, bpm_lock, beats_version FROM library").fetchone() == (128.0, 1, "BeatGrid-2.0")
    assert db.execute("SELECT position, hotcue, label, color FROM cues ORDER BY hotcue").fetchall() == [
        (2 * 22050, 8, "Intro", 0x0044FF), (2 * 441000, 9, "Verse", 0x32BE44)]


def test_hotcues_1_to_8_are_never_touched(library):
    lib, track = library
    db = sqlite3.connect(lib.database)
    db.execute("INSERT INTO cues (track_id, type, position, hotcue, label) VALUES (3, 1, 100, 0, 'mine')")
    db.commit()
    lib.write(track, None, 60, CUES, replace_cues=True)
    assert _cues(lib) == [(0, "mine"), (8, "Intro"), (9, "Verse")]


def test_section_cues_are_replaced_and_other_cues_on_9_up_kept(library):
    lib, track = library
    lib.write(track, None, 60, CUES)
    lib.write(track, None, 60, CUES[:1])
    assert _cues(lib) == [(8, "Intro")]
    db = sqlite3.connect(lib.database)
    db.execute("INSERT INTO cues (track_id, type, position, hotcue, label) VALUES (3, 1, 100, 20, 'drop')")
    db.commit()
    assert lib.write(track, None, 60, CUES)["kept_cues"] == 1
    assert _cues(lib) == [(8, "Intro"), (20, "drop")]
    lib.write(track, None, 60, CUES, replace_cues=True)
    assert _cues(lib) == [(8, "Intro"), (9, "Verse")]


def test_section_cues_an_earlier_version_put_on_1_to_8_come_off(library):
    lib, track = library
    db = sqlite3.connect(lib.database)
    db.executemany("INSERT INTO cues (track_id, type, position, hotcue, label) VALUES (3, 1, ?, ?, ?)",
                   [(2 * 22050, 0, "Intro"), (2 * 441000 + 50000, 1, "Verse"), (2 * 441000, 2, "Chorus")])
    db.commit()
    assert lib.write(track, None, 60, CUES)["moved"] == 1
    # The Verse is elsewhere and the Chorus is not one of these, so they are someone's
    assert _cues(lib) == [(1, "Verse"), (2, "Chorus"), (8, "Intro"), (9, "Verse")]


def test_a_locked_grid_is_kept_unless_bejeweled_wrote_it(library):
    lib, track = library
    old = beatgrid.Grid(120.0, 0.5)
    lib.write(track, old, 60)
    new = beatgrid.Grid(121.0, 0.6)
    # Locked by the first write, and not recognised without the grid it came from
    assert lib.write(track, new, 60)["locked"]
    assert lib.write(track, new, 60, ours=[old.beat_times(60)])["grid"]
    db = sqlite3.connect(lib.database)
    assert db.execute("SELECT bpm FROM library").fetchone() == (121.0,)
    assert lib.write(track, old, 60, replace_grid=True)["grid"]


def test_a_lock_with_no_grid_gets_one(library):
    lib, track = library
    db = sqlite3.connect(lib.database)
    db.execute("UPDATE library SET bpm_lock = 1, bpm = 0")
    db.commit()
    assert lib.write(track, beatgrid.Grid(120.0, 0.5), 60)["grid"]


def test_grids_match_both_ways_round():
    slow = beatgrid.Grid(70.0, 0.5).beat_times(60)
    fast = beatgrid.Grid(140.0, 0.5).beat_times(60)
    assert mixxx.same_beats(slow, slow + 0.001)
    assert not mixxx.same_beats(slow, fast) and not mixxx.same_beats(fast, slow)
    assert not mixxx.same_beats(slow, slow + 0.02)


def test_a_file_not_in_the_library_is_left_to_the_tags(library, tmp_path):
    lib, _ = library
    other = tmp_path / "other.stem.mp4"
    other.write_bytes(b"")
    assert lib.write(str(other), beatgrid.Grid(120, 0), 60, CUES) == {"in_library": False}


def test_nothing_is_written_while_mixxx_is_open(library, monkeypatch):
    lib, track = library
    monkeypatch.setattr(mixxx, "is_running", lambda: True)
    with pytest.raises(mixxx.MixxxError):
        lib.write(track, beatgrid.Grid(120, 0), 60, CUES)


def test_doubling_puts_a_beat_halfway_and_keeps_the_downbeats():
    grid = beatgrid.Grid(70.0, 0.5, 4, [{"time": 30.5, "bpm": 75.0, "bar": True}])
    doubled = beatgrid.rescale(grid, 2, 60)
    assert doubled.bpm == pytest.approx(140, abs=0.01)
    beats = grid.beat_times(60)
    assert np.abs(doubled.time_at(np.round(doubled.beat_at(beats))) - beats).max() < 0.001
    halfway = (beats[:-1] + beats[1:]) / 2
    assert np.abs(doubled.beat_at(halfway) - np.round(doubled.beat_at(halfway))).max() < 0.002
    assert set(np.round(doubled.beat_at(grid.bar_lines(60))).astype(int) % 4) == {0}
    halved = beatgrid.rescale(doubled, 0.5, 60)
    assert np.abs(halved.beat_times(60) - beats[beats >= halved.beat_times(60)[0] - 1e-6][:len(halved.beat_times(60))]).max() < 0.002


# ----------------------------------------------------------------------- the job

@pytest.fixture(scope="module")
def ffmpeg():
    try:
        return ff.find_ffmpeg()
    except ff.FFmpegError:
        pytest.skip("FFmpeg not available")


@pytest.fixture
def song(ffmpeg, tmp_path):
    """A tagged ten-second MP4, laid out as bejeweled writes one, moov after mdat."""
    path = tmp_path / "Toxic (RF AT).stem.mp4"
    subprocess.run([ffmpeg, "-y", "-v", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=10", "-ac", "2", "-c:a", "aac",
                    "-metadata", "title=Toxic (RF AT)", "-metadata", "artist=Britney Spears",
                    "-movflags", "-faststart", str(path)], check=True)
    return str(path)


def test_analyze_writes_the_grid_and_takes_sections_out_of_the_file(song, tmp_path, monkeypatch):
    found = beatgrid.Analysis(beatgrid.Grid(120, 0.5), np.array([]), np.array([]), 10, True)
    monkeypatch.setattr(beatgrid, "analyze", lambda *a, **k: found)
    folder = tmp_path / "Lyrics"
    folder.mkdir()
    _lyrics(folder, "x.json", "Britney Spears", "Toxic", 10.0, [("Verse", 2.4), ("Chorus", 6.6)])
    cfg = {"lyrics": {"folder": str(folder)}}
    # As an earlier version left it: its section cues, and one set in Serato
    ni_stem.inject_itunes_tags(song, mean=serato.MEAN, freeform={serato.MARKERS2: serato.markers2(
        [serato.Cue(0, 2.5, "Verse"), serato.Cue(1, 4.0, "my cue")])})

    result = jobs.analyze_file(song, cfg)
    assert [(c.label, c.start) for c in result.cues] == [("Intro", 0.5), ("Verse", 2.5), ("Chorus", 6.5)]
    tags = ni_stem.read_freeform(song, serato.MEAN)
    assert serato.read_beatgrid(tags["beatgrid"]) == ([(0.5, None)], 120.0)
    cues, locked = serato.read_markers2(tags["markersv2"])
    assert [c.label for c in cues] == ["my cue"] and locked
    assert ni_stem.read_freeform(song)["BPM"] == "120"

    # Again: one of each tag, and the grids bejeweled wrote are remembered
    found.grid = beatgrid.Grid(121, 0.5)
    jobs.analyze_file(song, {})
    with open(song, "rb") as f:
        data = f.read()
    assert data.count(b"markersv2") == 1 and data.count(b"beatgrid") == 1
    assert len(ni_stem.read_freeform(song, jobs.BEJEWELED_MEAN)[jobs.GRIDS_TAG].split()) == 2


def test_analyze_writes_sections_and_words_for_other_software(song, tmp_path, monkeypatch):
    found = beatgrid.Analysis(beatgrid.Grid(120, 0.5), np.array([]), np.array([]), 10, True)
    monkeypatch.setattr(beatgrid, "analyze", lambda *a, **k: found)
    path = tmp_path / "lyrics.json"
    path.write_text(json.dumps({
        "source": {"artist": "Britney Spears", "title": "Toxic", "duration": 10.0, "timing": "Word"},
        "agents": [{"id": "v1", "type": "person"}],
        "sections": [{"part": "Verse", "begin": 2.4, "end": 6.0}, {"part": "Chorus", "begin": 6.6, "end": 9.0}],
        "lines": [{"key": "L1", "agent": "v1", "begin": 2.4, "end": 3.1, "text": "Baby, can't",
                   "words": [{"text": "Baby,", "norm": "baby", "begin": 2.4, "end": 2.8, "background": False},
                             {"text": "can't", "norm": "can't", "begin": 2.8, "end": 3.1, "background": True}]}],
    }))
    jobs.analyze_file(song, {}, lyrics=str(path))
    tags = ni_stem.read_freeform(song, jobs.BEJEWELED_MEAN)
    sections = json.loads(tags[sec.SECTIONS_TAG])
    assert sections["version"] == 1 and sections["on_grid"]
    assert [(s["label"], s["part"], s["start"], s["end"]) for s in sections["sections"]] == [
        ("Intro", "Intro", 0.5, 2.5), ("Verse", "Verse", 2.5, 6.5), ("Chorus", "Chorus", 6.5, 10.0)]
    lyrics = json.loads(tags[sec.LYRICS_TAG])
    assert lyrics["parts"][0] == {"part": "Verse", "begin": 2.4, "end": 6.0}
    assert lyrics["lines"][0]["words"][1] == {"text": "can't", "begin": 2.8, "end": 3.1, "background": True}
    assert "norm" not in tags[sec.LYRICS_TAG]

    # Lyrics for another edit leave what the file has
    path.write_text(json.dumps({"source": {"duration": 30.0}, "sections": [], "lines": []}))
    result = jobs.analyze_file(song, {}, lyrics=str(path))
    assert result.lyrics_error
    assert ni_stem.read_freeform(song, jobs.BEJEWELED_MEAN) == tags


def test_analyze_doubles_the_grid(song, monkeypatch):
    found = beatgrid.Analysis(beatgrid.Grid(70, 0.5), np.array([]), np.array([]), 10, True)
    monkeypatch.setattr(beatgrid, "analyze", lambda *a, **k: found)
    result = jobs.analyze_file(song, {}, tempo=2)
    assert result.grid.bpm == pytest.approx(140)
    assert ni_stem.read_freeform(song)["BPM"] == "140"


def test_analyze_only_takes_mp4s(tmp_path):
    flac = tmp_path / "a.flac"
    flac.write_bytes(b"")
    with pytest.raises(ValueError):
        jobs.analyze_file(str(flac), {})
