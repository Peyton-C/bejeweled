"""Analyzing stem files: wiring pcmusic's grid, lyrics, Serato tags and Mixxx library."""
import json
import sqlite3
import subprocess

import numpy as np
import pytest
from pcmusic import gridfit, mp4tags, serato, tracking
from pcmusic import mixxx as pcm_mixxx
from pcmusic.grid import Grid

from bejeweled import cli, jobs, mixxx
from bejeweled import ffmpeg as ff


def _lyrics(folder, name, artist, title, duration, sections):
    path = folder / name
    path.write_text(json.dumps({"source": {"artist": artist, "title": title, "duration": duration},
                                "sections": [{"part": p, "begin": b, "end": b + 5}
                                             for p, b in sections]}))
    return str(path)


def _fit(grid, duration=10.0, downbeat_found=True, off_grid=None, drift=None, source="mix"):
    return gridfit.Fit(grid, grid, np.array([]), np.array([]), duration, downbeat_found,
                       off_grid or [], drift or [], source)


# ------------------------------------------------------------------------- mixxx

def _make_mixxx_db(tmp_path, track_path):
    db_path = tmp_path / "mixxxdb.sqlite"
    db = sqlite3.connect(db_path)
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
    db.execute("INSERT INTO track_locations VALUES (7, ?)", (str(track_path),))
    db.execute("INSERT INTO library (id, location, bpm, samplerate) VALUES (3, 7, 120, 44100)")
    db.commit()
    db.close()
    return str(db_path)


def test_mixxx_database_resolves_explicit_env_and_config(tmp_path, monkeypatch):
    db_path = _make_mixxx_db(tmp_path, tmp_path / "song.stem.mp4")
    monkeypatch.delenv("BEJEWELED_MIXXX_LIBRARY", raising=False)

    assert mixxx.find_database(db_path, {}) == db_path
    assert mixxx.find_database(str(tmp_path), {}) == db_path
    assert mixxx.find_database(None, {"mixxx": {"library": str(tmp_path)}}) == db_path

    monkeypatch.setenv("BEJEWELED_MIXXX_LIBRARY", str(tmp_path))
    assert mixxx.find_database(None, {}) == db_path

    with pytest.raises(mixxx.MixxxError):
        mixxx.find_database(str(tmp_path / "missing"), {})


def test_open_library_backs_up_into_bejeweled_config_dir(tmp_path, monkeypatch):
    track = tmp_path / "song.stem.mp4"
    track.write_bytes(b"")
    db_path = _make_mixxx_db(tmp_path, track)
    backups = tmp_path / "backups"
    monkeypatch.setattr(pcm_mixxx, "is_running", lambda: False)
    monkeypatch.setattr(mixxx, "backup_dir", lambda: str(backups))

    lib = mixxx.open_library(db_path, {})
    done = lib.write(str(track), Grid(128.0, 0.5), 60)
    assert done["grid"]
    assert (backups / "mixxxdb.sqlite").is_file()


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
    found = _fit(Grid(120, 0.5))
    monkeypatch.setattr(tracking, "analyze", lambda *a, **k: found)
    folder = tmp_path / "Lyrics"
    folder.mkdir()
    _lyrics(folder, "x.json", "Britney Spears", "Toxic", 10.0, [("Verse", 2.4), ("Chorus", 6.6)])
    cfg = {"lyrics": {"folder": str(folder)}}
    # As an earlier version left it: its section cues, and one set in Serato
    mp4tags.write_tags(song, mean=serato.MEAN, freeform={serato.MARKERS2: serato.markers2(
        [serato.Cue(0, 2.5, "Verse"), serato.Cue(1, 4.0, "my cue")])})

    result = jobs.analyze_file(song, cfg)
    assert [(c.label, c.start) for c in result.cues] == [("Intro", 0.5), ("Verse", 2.5), ("Chorus", 6.5)]
    tags = mp4tags.read_freeform(song, serato.MEAN)
    assert serato.read_beatgrid(tags["beatgrid"]) == ([(0.5, None)], 120.0)
    cues, locked = serato.read_markers2(tags["markersv2"])
    assert [c.label for c in cues] == ["my cue"] and locked
    assert mp4tags.read_freeform(song)["BPM"] == "120"

    # Again: one of each tag, and the grids bejeweled wrote are remembered
    found.grid = Grid(121, 0.5)
    jobs.analyze_file(song, {})
    with open(song, "rb") as f:
        data = f.read()
    assert data.count(b"markersv2") == 1 and data.count(b"beatgrid") == 1
    assert len(mp4tags.read_freeform(song, jobs.BEJEWELED_MEAN)[jobs.GRIDS_TAG].split()) == 2


def test_analyze_writes_sections_and_words_for_other_software(song, tmp_path, monkeypatch):
    found = _fit(Grid(120, 0.5))
    monkeypatch.setattr(tracking, "analyze", lambda *a, **k: found)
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
    tags = mp4tags.read_freeform(song, jobs.BEJEWELED_MEAN)
    sections = json.loads(tags[jobs.SECTIONS_TAG])
    assert sections["version"] == 1 and sections["on_grid"]
    assert [(s["label"], s["part"], s["start"], s["end"]) for s in sections["sections"]] == [
        ("Intro", "Intro", 0.5, 2.5), ("Verse", "Verse", 2.5, 6.5), ("Chorus", "Chorus", 6.5, 10.0)]
    lyrics = json.loads(tags[jobs.LYRICS_TAG])
    assert lyrics["parts"][0] == {"part": "Verse", "begin": 2.4, "end": 6.0}
    assert lyrics["lines"][0]["words"][1] == {"text": "can't", "begin": 2.8, "end": 3.1, "background": True}
    assert "norm" not in tags[jobs.LYRICS_TAG]

    # Lyrics for another edit leave what the file has
    path.write_text(json.dumps({"source": {"duration": 30.0}, "sections": [], "lines": []}))
    result = jobs.analyze_file(song, {}, lyrics=str(path))
    assert result.lyrics_error
    assert mp4tags.read_freeform(song, jobs.BEJEWELED_MEAN) == tags


def test_analyze_doubles_the_grid_and_scales_drift(song, monkeypatch):
    found = _fit(Grid(70, 0.5), drift=[{"seconds": [2.0, 8.0], "bpm": [70.0, 65.0]}])
    monkeypatch.setattr(tracking, "analyze", lambda *a, **k: found)
    result = jobs.analyze_file(song, {}, tempo=2)
    assert result.grid.bpm == pytest.approx(140)
    assert result.drift == [{"seconds": [2.0, 8.0], "bpm": [140.0, 130.0]}]
    assert mp4tags.read_freeform(song)["BPM"] == "140"


def test_analyze_updates_mixxx_library_and_recognises_its_own_lock(song, tmp_path, monkeypatch):
    db_path = _make_mixxx_db(tmp_path, song)
    monkeypatch.setattr(pcm_mixxx, "is_running", lambda: False)
    monkeypatch.setattr(mixxx, "backup_dir", lambda: str(tmp_path / "backups"))
    found = _fit(Grid(120, 0.5))
    monkeypatch.setattr(tracking, "analyze", lambda *a, **k: found)
    folder = tmp_path / "Lyrics"
    folder.mkdir()
    _lyrics(folder, "x.json", "Britney Spears", "Toxic", 10.0, [("Verse", 2.4), ("Chorus", 6.6)])
    cfg = {"lyrics": {"folder": str(folder)}}

    first = jobs.analyze_file(song, cfg, mixxx=True, mixxx_library=db_path)
    assert first.mixxx["grid"] and first.mixxx["cues"] == 3

    # A second run replaces the grid bejeweled itself locked
    found.grid = Grid(121, 0.5)
    second = jobs.analyze_file(song, cfg, mixxx=True, mixxx_library=db_path)
    assert second.mixxx["grid"] and not second.mixxx["locked"]
    db = sqlite3.connect(db_path)
    assert db.execute("SELECT bpm FROM library").fetchone() == (121.0,)


def test_analyze_reports_drift_and_instrumental_source(capsys):
    result = jobs.Analyzed(
        "song.stem.mp4",
        grid=Grid(117.0, 0.5),
        downbeat_found=True,
        drift=[{"seconds": [180.0, 210.0], "bpm": [117.0, 82.5]}],
        grid_source="instrumental",
    )
    cli._report_analysis(result, sections=False)
    out = capsys.readouterr().out
    assert "from the instrumental" in out
    assert "follows the music 3:00.0-3:30.0, 117.0 to 82.5 BPM" in out


def test_analyze_falls_back_to_audio_sections_when_lyrics_missing(song, monkeypatch):
    from pcmusic.sections import Section

    from pcmusic import structure

    found = _fit(Grid(120, 0.5))
    monkeypatch.setattr(tracking, "analyze", lambda *a, **k: found)
    monkeypatch.setattr(
        structure, "analyze",
        lambda *a, **k: [Section("Intro", 0.5), Section("Verse", 2.4), Section("Chorus", 6.6)],
    )

    result = jobs.analyze_file(song, {})
    assert result.sections_source == "audio"
    assert [(c.label, c.start) for c in result.cues] == [("Intro", 0.5), ("Verse", 2.5), ("Chorus", 6.5)]
    tags = mp4tags.read_freeform(song, jobs.BEJEWELED_MEAN)
    assert jobs.SECTIONS_TAG in tags and jobs.LYRICS_TAG not in tags


def test_analyze_no_audio_sections_skips_fallback(song, monkeypatch):
    from pcmusic import structure

    found = _fit(Grid(120, 0.5))
    monkeypatch.setattr(tracking, "analyze", lambda *a, **k: found)
    monkeypatch.setattr(structure, "analyze", lambda *a, **k: pytest.fail("should not run audio structure"))

    result = jobs.analyze_file(song, {}, audio_sections=False)
    assert result.sections_source is None and result.cues == []


def test_analyze_only_takes_mp4s(tmp_path):
    flac = tmp_path / "a.flac"
    flac.write_bytes(b"")
    with pytest.raises(ValueError):
        jobs.analyze_file(str(flac), {})


@pytest.mark.parametrize("args, expected", [
    ([], ("beat-this", "auto", False)),
    (["--beat-model", "phaseit", "--repair-gaps"], ("phaseit", "auto", True)),
    (["--beat-model", "phaseit", "--decoder", "constant"], ("phaseit", "constant", False)),
])
def test_cli_beat_tracker(song, monkeypatch, args, expected):
    calls = []

    def track(path, *, model, decoder, repair_gaps, device, ffmpeg):
        calls.append((model, decoder, repair_gaps))
        return _fit(Grid(120, 0.5))

    monkeypatch.setattr(cli.config, "load", lambda: {})
    monkeypatch.setattr(tracking, "analyze", track)
    assert cli.main(["analyze", song, "--no-sections", *args]) == 0
    assert calls == [expected]
    assert serato.BEATGRID in mp4tags.read_freeform(song, serato.MEAN)


def test_phaseit_after_write(song, monkeypatch):
    from pcmusic.stems import StemSet

    saved = {"analyze": {"on_write": True, "beat_model": "phaseit", "repair_gaps": True},
             "mixxx": {"write": True}}
    calls = []

    def track(path, **kwargs):
        calls.append(kwargs)
        return _fit(Grid(120, 0.5))

    monkeypatch.setattr(tracking, "analyze", track)
    stems = StemSet(title="Song", stems=[])
    for override in ({}, {"decoder": "constant"}, {"beat_model": "beat-this"},
                     {"repair_gaps": False}):
        jobs.after_write(stems, song, jobs.analysis_config(saved, override), None)
    assert [(c["model"], c["decoder"], c["repair_gaps"]) for c in calls] == [
        ("phaseit", "auto", True), ("phaseit", "constant", False),
        ("beat-this", "auto", False), ("phaseit", "auto", False)]
    assert saved["analyze"]["repair_gaps"] is True
    assert stems.extra["analysis"].mixxx is None


@pytest.mark.parametrize("options", [
    {"beat_model": "other"}, {"decoder": "other"}, {"decoder": "constant"},
    {"repair_gaps": True}, {"beat_model": "phaseit", "repair_gaps": "false"},
    {"beat_model": "phaseit", "decoder": "constant", "repair_gaps": True},
])
def test_invalid_tracker_settings(song, options):
    with pytest.raises(ValueError):
        jobs.analyze_file(song, {"analyze": options})
    assert serato.BEATGRID not in mp4tags.read_freeform(song, serato.MEAN)


def test_missing_phaseit_is_an_error(song, monkeypatch, capsys):
    def missing(*args, **kwargs):
        raise RuntimeError("PhaseIt needs pcmusic[phaseit] on Python 3.12")

    monkeypatch.setattr(tracking, "analyze", missing)
    monkeypatch.setattr(cli.config, "load", lambda: {})
    assert cli.main(["analyze", song, "--beat-model", "phaseit"]) == 1
    assert "PhaseIt" in capsys.readouterr().err
    assert cli.main(["analyze", song, "--no-grid", "--beat-model", "phaseit"]) == 1
    assert "--no-grid" in capsys.readouterr().err


@pytest.fixture
def import_db(song, tmp_path, monkeypatch):
    path = _make_mixxx_db(tmp_path, song)
    monkeypatch.setattr(pcm_mixxx, "is_running", lambda: False)
    monkeypatch.setattr(mixxx, "backup_dir", lambda: str(tmp_path / "backups"))
    monkeypatch.setattr(cli.config, "load", lambda: {"mixxx": {"library": path}})
    monkeypatch.setattr(tracking, "analyze", lambda *a, **kw: pytest.fail("ran beat tracker"))
    db = sqlite3.connect(path)
    yield db
    db.close()


def _tag_sections(song):
    from pcmusic import sections
    cues = [sections.SectionCue("Verse 1", 2.5, "#32BE44", "Verse")]
    mp4tags.write_tags(song, mean=jobs.BEJEWELED_MEAN, freeform={
        jobs.SECTIONS_TAG: sections.sections_tag(cues, 10, True)})


def test_import_latest_history_and_sections(song, import_db, tmp_path):
    from pathlib import Path

    old, new = (serato.grid_tag(Grid(bpm, .5)) for bpm in (100, 125))
    mp4tags.write_tags(song, mean=serato.MEAN, freeform={serato.BEATGRID: old})
    mp4tags.write_tags(song, mean=jobs.BEJEWELED_MEAN, freeform={
        jobs.GRIDS_TAG: "\n".join("".join(t.split()) for t in [old, new])})
    _tag_sections(song)
    before = Path(song).read_bytes()
    assert cli.main(["import", song]) == 0
    assert import_db.execute("SELECT bpm,bpm_lock FROM library").fetchone() == (125, 1)
    assert import_db.execute("SELECT hotcue,position,label,color FROM cues").fetchall() == [
        (8, 220500, "Verse 1", 0x32BE44)]
    assert Path(song).read_bytes() == before
    assert (tmp_path / "backups" / "mixxxdb.sqlite").exists()


def test_import_protects_locked_grid_and_manual_cues(song, import_db):
    version, blob = pcm_mixxx.beats_blob(Grid(120, .1), 10, 44100)
    import_db.execute("UPDATE library SET beats=?, beats_version=?, bpm_lock=1", (blob, version))
    import_db.executemany("INSERT INTO cues(track_id,type,hotcue,label) VALUES(3,1,?,'mine')",
                          [(0,), (8,)])
    import_db.commit()
    mp4tags.write_tags(song, mean=serato.MEAN, freeform={
        serato.BEATGRID: serato.grid_tag(Grid(135, .2))})
    _tag_sections(song)
    assert cli.main(["import", song]) == 0
    assert import_db.execute("SELECT beats FROM library").fetchone() == (blob,)
    assert import_db.execute("SELECT label FROM cues").fetchall() == [("mine",), ("mine",)]
    assert cli.main(["import", song, "--replace-grid", "--replace-cues"]) == 0
    assert import_db.execute("SELECT bpm FROM library").fetchone() == (135,)
    assert import_db.execute("SELECT label FROM cues ORDER BY hotcue").fetchall() == [
        ("mine",), ("Verse 1",)]


def test_import_batch_and_partial_tags(song, import_db, tmp_path, capsys):
    import shutil
    empty = str(tmp_path / "empty.mp4")
    shutil.copy(song, empty)
    _tag_sections(song)
    missing = str(tmp_path / "unlisted.mp4")
    shutil.copy(song, missing)
    assert cli.main(["import", empty, missing, song]) == 1
    errors = capsys.readouterr().err
    assert "no requested grid" in errors and "add " in errors
    assert import_db.execute("SELECT label FROM cues").fetchall() == [("Verse 1",)]
    assert import_db.execute("SELECT beats FROM library").fetchone() == (None,)


def test_import_invalid_tags_and_loop_conflict(song, import_db, monkeypatch):
    mp4tags.write_tags(song, mean=jobs.BEJEWELED_MEAN, freeform={jobs.GRIDS_TAG: "broken"})
    _tag_sections(song)
    assert cli.main(["import", song]) == 1
    assert import_db.execute("SELECT count(*) FROM cues").fetchone() == (0,)
    import_db.execute("INSERT INTO cues(track_id,type,hotcue) VALUES(3,4,8)")
    import_db.commit()
    assert cli.main(["import", song, "--no-grid", "--replace-cues"]) == 1
    assert import_db.execute("SELECT type FROM cues").fetchall() == [(4,)]
    monkeypatch.setattr(pcm_mixxx, "is_running", lambda: True)
    assert cli.main(["import", song, "--no-grid"]) == 1
