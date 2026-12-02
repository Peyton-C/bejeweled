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


def test_past_eight_the_build_ups_go_first():
    cues = [sec.SectionCue(f"{p} {i}", i, "#000000", p) for i, p in enumerate(
        ["Intro", "Verse", "PreChorus", "Chorus", "Verse", "PreChorus", "Chorus", "Bridge",
         "Chorus", "Outro"])]
    kept, dropped = sec.fit(cues)
    assert len(kept) == 8 and dropped == ["PreChorus 5", "PreChorus 2"]
    assert [c.part for c in kept][-1] == "Outro"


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


def test_a_track_gets_its_grid_and_cues(library):
    lib, track = library
    done = lib.write(track, beatgrid.Grid(128.0, 0.5), 60, CUES)
    assert done == {"in_library": True, "grid": True, "cues": 2, "kept_cues": 0}
    db = sqlite3.connect(lib.database)
    assert db.execute("SELECT bpm, bpm_lock, beats_version FROM library").fetchone() == (128.0, 1, "BeatGrid-2.0")
    assert db.execute("SELECT position, hotcue, label, color FROM cues ORDER BY hotcue").fetchall() == [
        (2 * 22050, 0, "Intro", 0x0044FF), (2 * 441000, 1, "Verse", 0x32BE44)]


def test_hotcues_a_track_has_are_kept_unless_replaced(library):
    lib, track = library
    db = sqlite3.connect(lib.database)
    db.execute("INSERT INTO cues (track_id, type, position, hotcue, label) VALUES (3, 1, 100, 0, 'mine')")
    db.commit()
    assert lib.write(track, None, 60, CUES)["kept_cues"] == 1
    assert db.execute("SELECT label FROM cues").fetchall() == [("mine",)]
    lib.write(track, None, 60, CUES, replace_cues=True)
    assert [r[0] for r in db.execute("SELECT label FROM cues ORDER BY hotcue")] == ["Intro", "Verse"]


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


def test_analyze_writes_the_grid_cues_and_bpm(song, tmp_path, monkeypatch):
    found = beatgrid.Analysis(beatgrid.Grid(120, 0.5), np.array([]), np.array([]), 10, True)
    monkeypatch.setattr(beatgrid, "analyze", lambda *a, **k: found)
    folder = tmp_path / "Lyrics"
    folder.mkdir()
    _lyrics(folder, "x.json", "Britney Spears", "Toxic", 10.0, [("Verse", 2.4), ("Chorus", 6.6)])
    cfg = {"lyrics": {"folder": str(folder)}}

    result = jobs.analyze_file(song, cfg)
    assert [(c.label, c.start) for c in result.cues] == [("Intro", 0.5), ("Verse", 2.5), ("Chorus", 6.5)]
    tags = ni_stem.read_freeform(song, serato.MEAN)
    assert serato.read_beatgrid(tags["beatgrid"]) == ([(0.5, None)], 120.0)
    cues, locked = serato.read_markers2(tags["markersv2"])
    assert [c.label for c in cues] == ["Intro", "Verse", "Chorus"] and locked
    assert ni_stem.read_freeform(song)["BPM"] == "120"

    # Again, and without lyrics: one of each tag, and the cues it had stay
    jobs.analyze_file(song, {})
    with open(song, "rb") as f:
        data = f.read()
    assert data.count(b"markersv2") == 1 and data.count(b"beatgrid") == 1
    assert [c.label for c in serato.read_markers2(ni_stem.read_freeform(song, serato.MEAN)["markersv2"])[0]] \
        == ["Intro", "Verse", "Chorus"]


def test_analyze_only_takes_mp4s(tmp_path):
    flac = tmp_path / "a.flac"
    flac.write_bytes(b"")
    with pytest.raises(ValueError):
        jobs.analyze_file(str(flac), {})
