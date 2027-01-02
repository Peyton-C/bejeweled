import shutil
import sqlite3
import subprocess

import numpy as np
import pytest
from pcmusic import mixxx as mx
from pcmusic.grid import Grid

from bejeweled import cli, jobs, migrate, mixxx


@pytest.fixture
def tracks(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs FFmpeg")
    monkeypatch.setattr(mx, "is_running", lambda: False)
    monkeypatch.setattr(mixxx, "backup_dir", lambda: str(tmp_path / "backup"))
    a = tmp_path / "old" / "Song (RF).stem.mp4"
    b = tmp_path / "new" / "Song (SFS).stem.mp4"
    a.parent.mkdir()
    b.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=4",
                    "-c:a", "aac", str(a)], check=True)
    shutil.copy(a, b)
    path = tmp_path / "mixxxdb.sqlite"
    monkeypatch.setenv("BEJEWELED_MIXXX_LIBRARY", str(path))
    monkeypatch.setenv("BEJEWELED_CONFIG", str(tmp_path / "missing.toml"))
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE track_locations(id INTEGER PRIMARY KEY, location TEXT);
        CREATE TABLE library(id INTEGER PRIMARY KEY, location INTEGER, samplerate INTEGER,
          beats BLOB, beats_version TEXT, beats_sub_version TEXT, bpm FLOAT, bpm_lock INTEGER,
          mixxx_deleted INTEGER DEFAULT 0, cuepoint FLOAT DEFAULT 0);
        CREATE TABLE cues(id INTEGER PRIMARY KEY, track_id INTEGER, type INTEGER,
          position FLOAT, length FLOAT, hotcue INTEGER, label TEXT, color INTEGER);
        INSERT INTO library(id,location,samplerate) VALUES (1,1,44100),(2,2,44100);
        INSERT INTO cues VALUES (1,1,1,44100,0,0,'drop',22),(2,1,2,88200,0,-1,'',33),
          (3,1,4,44100,88200,1,'loop',44),(4,1,7,-1,176400,-1,'out',55),
          (5,1,8,0,10000,-1,'sound',66),(6,2,1,123,0,1,'mine',77);
    """)
    db.executemany("INSERT INTO track_locations VALUES(?,?)", [(1, str(a)), (2, str(b))])
    version, data = mx.beats_blob(Grid(120, 0.5), 4, 44100)
    db.execute("UPDATE library SET beats=?,beats_version=?,beats_sub_version='x',"
               "bpm=120,bpm_lock=1,cuepoint=88200 WHERE id=1", (data, version))
    db.commit()
    yield a, b, db
    db.close()


def test_batch_copy_and_repeat(tracks, tmp_path):
    a, b, db = tracks
    args = ["migrate", str(a.parent), str(b.parent)]
    assert cli.main([*args, "--dry-run"]) == 0
    assert not (tmp_path / "backup").exists()
    assert db.execute("SELECT count(*) FROM cues").fetchone() == (6,)
    assert cli.main(args) == 0
    saved, = (tmp_path / "backup").glob("*/mixxxdb.sqlite")
    with sqlite3.connect(saved) as backup:
        assert backup.execute("SELECT count(*) FROM cues").fetchone() == (6,)
    assert cli.main(args) == 0
    assert db.execute("SELECT type,label,color FROM cues WHERE track_id=2 ORDER BY id").fetchall() == [
        (1, "mine", 77), (1, "drop", 22), (2, "", 33), (7, "out", 55)]
    assert db.execute("SELECT count(*) FROM cues WHERE track_id=1").fetchone() == (5,)
    assert db.execute("SELECT beats,bpm,bpm_lock,beats_sub_version,cuepoint FROM library "
                      "WHERE id=2").fetchone() == db.execute(
        "SELECT beats,bpm,bpm_lock,beats_sub_version,cuepoint FROM library WHERE id=1").fetchone()
    assert cli.main([*args, "--replace-cues", "--no-grid"]) == 0
    assert db.execute("SELECT type,length,label FROM cues WHERE track_id=2 AND hotcue=1").fetchone() == (
        4, 88200, "loop")


def test_offset_rate_and_lock(tracks, monkeypatch):
    a, b, db = tracks
    db.execute("UPDATE library SET samplerate=48000,bpm_lock=1 WHERE id=2")
    db.commit()
    monkeypatch.setattr(migrate, "timing", lambda *args: (0.25, 4))
    rows, _ = jobs.migrate(a, b, {}, replace_cues=True)
    assert rows[0].grid == "kept"
    assert db.execute("SELECT cuepoint,beats FROM library WHERE id=2").fetchone() == (120000, None)
    assert db.execute("SELECT position,length FROM cues WHERE track_id=2 AND type=4").fetchone() == (
        72000, 96000)
    assert db.execute("SELECT position,length FROM cues WHERE track_id=2 AND type=7").fetchone() == (
        -1, 216000)
    jobs.migrate(a, b, {}, cues=False, replace_grid=True)
    version, blob = db.execute("SELECT beats_version,beats FROM library WHERE id=2").fetchone()
    assert mx.read_grid(version, blob, 48000) == (120, .75)


def test_invalid_cue_rolls_back_grid(tracks):
    a, b, db = tracks
    db.execute("UPDATE cues SET position=9999999 WHERE id=2")
    db.commit()
    rows, _ = jobs.migrate(a, b, {})
    assert "outside" in rows[0].error
    assert db.execute("SELECT beats FROM library WHERE id=2").fetchone() == (None,)
    assert db.execute("SELECT count(*) FROM cues").fetchone() == (6,)


def test_refusals(tracks, monkeypatch):
    a, b, db = tracks
    monkeypatch.setattr(mx, "is_running", lambda: True)
    with pytest.raises(mx.MixxxError):
        jobs.migrate(a, b, {})
    assert jobs.migrate(a, a, {}, dry_run=True)[0][0].error
    shutil.copy(b, b.with_name("Song (SFL).stem.mp4"))
    assert "ambiguous" in jobs.migrate(a.parent, b.parent, {}, dry_run=True)[0][0].error
    db.execute("UPDATE library SET mixxx_deleted=1 WHERE id=2")
    db.commit()
    assert "not imported" in jobs.migrate(a, b, {}, dry_run=True)[0][0].error


def test_alignment_and_edit(monkeypatch):
    x = np.random.default_rng(18).standard_normal((35 * migrate.RATE, 1), dtype=np.float32)
    y = np.pad(x, ((4410, 0), (0, 0)))
    monkeypatch.setattr(migrate.audio, "read", lambda path, **kwargs: path)
    assert migrate.timing(x, y, None)[0] == pytest.approx(.1)
    y[500000:600000] *= -1
    with pytest.raises(ValueError):
        migrate.timing(x, y, None)


def test_variable_grid():
    version, blob = mx.beats_blob(Grid(120, 0, markers=[[0, 0], [1, 2], [3, 5]]), 4, 44100)
    times = mx.read_beats(version, blob, 44100, 4)
    version, blob = migrate._grid(version, blob, 44100, 48000, .25, 5)
    assert version == "BeatMap-1.0"
    np.testing.assert_allclose(mx.read_beats(version, blob, 48000, 5), times + .25, atol=1/48000)


def test_batch_skips_missing_track_and_keeps_valid_pair(tracks, capsys):
    a, b, db = tracks
    shutil.copy(a, a.with_name("Unmatched (RF).stem.mp4"))
    assert cli.main(["migrate", str(a.parent), str(b.parent)]) == 1
    output = capsys.readouterr()
    assert "no destination match" in output.err
    assert "2 tracks, 1 skipped" in output.out
    assert db.execute("SELECT count(*) FROM cues WHERE track_id=2").fetchone() == (4,)
