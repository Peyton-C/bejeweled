"""Beat grids from Beat This, fitted to one tempo with changes where the song moves.

Beat This (Foscarin et al., 2024) hears beats and downbeats well but reports them on
20 ms frames and loses the pulse in some passages, so its beats are not the grid. They
are fitted to a steady tempo and a bar origin here, with a tempo change only where a
passage of the song holds a different tempo of its own. That is the shape a DJ grid
has, and the shape Serato's beat markers and Mixxx's beats store.

The fitting is Red Wine Supernova's, where it was tuned against the tracks named in
the comments below.
"""
from __future__ import annotations

import contextlib
import functools
import math
import subprocess
import sys
from dataclasses import dataclass, field

import numpy as np

from . import ffmpeg as ff

# Beat This resamples everything to 22.05 kHz mono, so decode straight to it
RATE = 22_050
# A tracked beat further than this from the fitted grid counts as a miss: well clear
# of Beat This's 20 ms frame quantization.
GRID_TOLERANCE = 0.05


class GridError(RuntimeError):
    """No grid could be fitted, or Beat This is not installed."""


@dataclass
class Grid:
    """Recording seconds to song beats and back, across tempo changes.

    Beat 0 is beat_zero, the first bar line, at the main BPM. Each change gives the
    time of the first beat at its new BPM, and beats count on across it. The grid is
    held as pieces, each running at one tempo from its time and beat until the next,
    which is exactly a list of Serato beat markers.
    """

    bpm: float
    beat_zero: float
    beats_per_bar: int = 4
    changes: list = field(default_factory=list)

    def __post_init__(self):
        if not self.bpm > 0:
            raise ValueError("BPM must be positive")
        self.changes = sorted(self.changes, key=lambda change: change["time"])
        times, beats, tempos = [self.beat_zero], [0], [self.bpm]
        for change in self.changes:
            time, new_bpm = change["time"], change["bpm"]
            # The change falls on the old grid's nearest beat, or its nearest bar line
            # when it starts a bar, since songs often shorten or stretch the bar where
            # the tempo moves: bad guy's outro starts two beats into a bar of the main
            # tempo.
            anchor_time, anchor_beat = times[-1], beats[-1]
            old_beat = anchor_beat + (time - anchor_time) * tempos[-1] / 60
            unit = self.beats_per_bar if change.get("bar") else 1
            number = math.floor(old_beat / unit + 0.5) * unit
            # The grid meets the change from the last old beat before it, stretching or
            # shrinking the beats between to land on the change time exactly.
            last = min(number - 1, math.ceil(old_beat - 1e-9) - 1)
            if last <= anchor_beat:
                raise ValueError(f"tempo change at {time}: it must fall more than a beat "
                                 "after beat 0 and the change before it")
            last_time = anchor_time + (last - anchor_beat) * 60 / tempos[-1]
            times += [last_time, time]
            beats += [last, number]
            tempos += [60 * (number - last) / (time - last_time), new_bpm]
        self.times = np.array(times, dtype=float)
        self.beats = np.array(beats, dtype=float)
        self.tempos = np.array(tempos, dtype=float)

    def beat_at(self, seconds):
        """Fractional song beat at recording seconds. Takes a number or an array."""
        seconds = np.asarray(seconds, dtype=float)
        piece = np.maximum(np.searchsorted(self.times, seconds, side="right") - 1, 0)
        beat = (seconds - self.times[piece]) * self.tempos[piece] / 60 + self.beats[piece]
        return float(beat) if beat.ndim == 0 else beat

    def time_at(self, beat):
        """Recording seconds at a fractional song beat. Takes a number or an array."""
        beat = np.asarray(beat, dtype=float)
        piece = np.maximum(np.searchsorted(self.beats, beat, side="right") - 1, 0)
        seconds = self.times[piece] + (beat - self.beats[piece]) * 60 / self.tempos[piece]
        return float(seconds) if seconds.ndim == 0 else seconds

    def markers(self) -> list[tuple[float, int]]:
        """Each piece's start and how many beats it runs, the last as None.

        Serato and Mixxx both store a grid this way: a marker every time the tempo
        moves, saying how many beats until the next, and a tempo on the last.
        """
        counts = [int(round(b)) for b in np.diff(self.beats)]
        return [(float(t), n) for t, n in zip(self.times[:-1], counts)] + [(float(self.times[-1]), None)]

    def beat_times(self, duration: float) -> np.ndarray:
        """Every beat from the first at or after zero to the end of the recording."""
        first = math.ceil(self.beat_at(0.0) - 1e-9)
        last = math.floor(self.beat_at(duration))
        return self.time_at(np.arange(first, last + 1))

    def bar_lines(self, duration: float) -> np.ndarray:
        beats = self.beat_times(duration)
        numbers = np.round(self.beat_at(beats)).astype(int)
        return beats[numbers % self.beats_per_bar == 0]


@dataclass
class Analysis:
    grid: Grid
    beats: np.ndarray
    downbeats: np.ndarray
    duration: float
    # Whether beat zero is a downbeat Beat This heard, rather than a guess at the phase
    downbeat_found: bool
    off_grid: list = field(default_factory=list)


# ------------------------------------------------------------------------ tracking

@functools.cache
def _tracker(device: str):
    # Imported on first use: torch takes seconds to load, and nothing else needs it
    try:
        from beat_this.inference import Audio2Beats
    except ImportError as e:
        raise GridError("beat grids need Beat This, install bejeweled with the grid "
                        "extra: uv sync --extra grid") from e
    return Audio2Beats(checkpoint_path="final0", device=device)


def decode(path: str, ffmpeg: str | None = None) -> np.ndarray:
    """The file's first audio track, which in a stem file is the mixdown, as mono floats."""
    ffmpeg = ff.find_ffmpeg(ffmpeg)
    done = subprocess.run(
        [ffmpeg, "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
         "-f", "f32le", "-"], capture_output=True)
    if done.returncode != 0:
        raise ff.FFmpegError(done.stderr.decode(errors="replace").strip() or f"could not read {path}")
    audio = np.frombuffer(done.stdout, dtype=np.float32)
    if not len(audio):
        raise GridError(f"{path} has no audio")
    return audio


def track(audio: np.ndarray, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Beat and downbeat times as Beat This hears them."""
    # The MCP server speaks JSON over stdout, so the first-run checkpoint download and
    # any library output must not reach it
    with contextlib.redirect_stdout(sys.stderr):
        beats, downbeats = _tracker(device)(audio, RATE)
    return np.asarray(beats, dtype=float), np.asarray(downbeats, dtype=float)


def analyze(path: str, ffmpeg: str | None = None, device: str = "cpu") -> Analysis:
    """Track the mixdown and fit a grid to it, tempo changes included."""
    # The full mix, which is what Beat This was trained on. The drum stem misses songs
    # carried by other parts, such as Royals.
    audio = decode(path, ffmpeg)
    beats, downbeats = track(audio, device)
    return fit(beats, downbeats, len(audio) / RATE)


def fit(beats: np.ndarray, downbeats: np.ndarray, duration: float) -> Analysis:
    try:
        bpm, beat_zero, beats_per_bar, found = fit_grid(beats, downbeats)
    except ValueError as e:
        raise GridError(str(e)) from e
    changes = tempo_changes(beats, downbeats, bpm, beat_zero, beats_per_bar)
    grid = Grid(bpm, beat_zero, beats_per_bar, changes)
    return Analysis(grid, beats, downbeats, duration, found, off_grid(beats, grid))


# ------------------------------------------------------------------------- fitting

def weighted_median(values, weights):
    order = np.argsort(values)
    total = np.cumsum(np.asarray(weights, dtype=float)[order])
    return float(np.asarray(values)[order][np.searchsorted(total, total[-1] / 2)])


def fit_grid(beats, downbeats):
    """Fit one tempo and a bar origin to tracked beats. Return BPM, beat zero, beats per
    bar and whether beat zero is a tracked downbeat."""
    if len(beats) < 8:
        raise ValueError("could not find a steady beat")
    gaps = np.diff(beats)
    # Every estimate below is a median weighted by the time it covers, not by beat count.
    # Where Beat This loses the pulse it reports beats far too often: in Runaway's vocoder
    # outro, a third of the song holds over half its beats, and a plain median read 174 BPM.
    guess = weighted_median(gaps, gaps)
    # Count grid steps between tracked beats so a missed beat does not shift every later
    # one. A gap under half a beat counts as none: Beat This adds stray beats 80 ms after
    # real ones in Sympathy is a knife, and counting them pulled the fit from 132 to 141.
    index = np.r_[0, np.cumsum(np.round(gaps / guess))]
    # One 20 ms-quantized gap is too coarse to give the tempo: Royals reads 85.7 for 85,
    # which drifts a full beat off within three minutes. Spans of 16 beats shrink that
    # rounding, and their median ignores a bridge in another tempo.
    span = min(16, len(beats) - 1)
    steps = index[span:] - index[:-span]
    lengths = (beats[span:] - beats[:-span])[steps > 0]
    period = weighted_median(lengths / steps[steps > 0], lengths)
    origin = weighted_median(beats - index * period, np.r_[gaps, gaps[-1]])
    # Refine with a least-squares fit over the beats on the grid, leaving out the rest so
    # passages in another tempo do not bend it.
    for _ in range(3):
        inliers = np.abs(beats - origin - index * period) < GRID_TOLERANCE
        if inliers.sum() < 8:
            break
        period, origin = (float(value) for value in np.polyfit(index[inliers], beats[inliers], 1))

    position = (downbeats - origin) / period
    nearest = np.round(position)
    on_grid = np.abs(position - nearest) * period < GRID_TOLERANCE
    bars = np.round(np.diff(downbeats) / period)
    kept = (bars >= 2) & (bars <= 7)
    beats_per_bar = (int(np.bincount(bars[kept].astype(int), weights=np.diff(downbeats)[kept]).argmax())
                     if kept.any() else 4)
    if not on_grid.any():
        first = round((beats[0] - origin) / period)
        # A fitted grid line can fall just before the recording starts (Flashing Lights: -0.02 s)
        first += origin + first * period < 0
        return 60 / period, origin + first * period, beats_per_bar, False
    # Vote on which beat of the bar the downbeats fall on. Individual downbeats go astray
    # in intros and breakdowns (Dance in the Dark has 30 short bars), but the majority holds.
    nearest = nearest[on_grid].astype(int)
    phase = int(np.bincount(nearest % beats_per_bar).argmax())
    first = int(nearest[0]) + (phase - int(nearest[0])) % beats_per_bar
    if origin + first * period < 0:
        first += beats_per_bar
    return 60 / period, origin + first * period, beats_per_bar, True


def off_grid(beats, grid: Grid):
    """Recording time ranges where tracked beats leave the grid, such as a tempo change."""
    beats = np.asarray(beats, dtype=float)
    if not len(beats):
        return []
    position = grid.beat_at(beats)
    on_beat = np.abs(beats - grid.time_at(np.round(position))) < GRID_TOLERANCE
    # Beat This hears THE GREATEST's climax in double time on a grid that fits it: of 59
    # tracked beats, 32 fall on beats and 27 halfway between. A half beat between two
    # tracked beats on the grid is that subdivision. A grid half a beat out has no such
    # neighbours, and Runaway's lost pulse rarely has both, so its outro still counts.
    on_half = np.abs(beats - grid.time_at(np.floor(position) + 0.5)) < GRID_TOLERANCE
    tracked = set(np.round(position[on_beat]).astype(int).tolist())
    between = np.array([{math.floor(here), math.floor(here) + 1} <= tracked
                        for here in position.tolist()], dtype=bool)
    missed = beats[~on_beat & ~(on_half & between)]
    ranges = []
    for time in missed.tolist():
        # A run of misses within four beats is one passage, measured in the grid's own
        # beats, which change length across a tempo change
        if ranges and grid.beat_at(time) - grid.beat_at(ranges[-1][1]) <= 4:
            ranges[-1][1] = time
        else:
            ranges.append([time, time])
    # A lone stray beat is tracker noise. Only a run of them means the grid is wrong there.
    return [(round(begin, 2), round(end, 2)) for begin, end in ranges if end > begin]


# A passage gets a tempo change only when its own grid finds this share of the tracked
# beats and of the beats it expects. Runaway's vocoder outro, where Beat This hears no
# steady pulse, fits a third of each at 173 BPM.
LOCAL_FIT = 0.75
# Shorter runs are tracker wobble or rubato, not a tempo: bad guy's outro holds 120 BPM
# but Beat This drifts for six beats at 175 s, and THE GREATEST's last bars slow freely.
MIN_PASSAGE_BEATS = 16
MAX_TEMPO_CHANGES = 8


def local_tempo(following, passage, main_bpm, downbeats, beats_per_bar):
    """Fit one tempo to the tracked beats from a passage onwards and check it on the
    passage. Return a tempo change at the main tempo's metrical level from the first
    passage beat on it, or from its first bar line where the downbeats agree on one."""
    try:
        bpm = fit_grid(following, np.array([]))[0]
    except ValueError:
        return None
    # Beat This can hear a passage at double or half the song's level. Kept there, every
    # bar after it would land mid-bar, so move to the main level.
    for factor in (0.5, 2):
        if abs(math.log(bpm * factor / main_bpm)) < min(abs(math.log(bpm / main_bpm)), math.log(4 / 3)):
            bpm *= factor
    period = 60 / bpm

    # Vote on the phase: the tracked beat the most others agree with. Counting steps as
    # fit_grid does put bad guy's outro 0.1 s off every beat, since it opens with 16ths.
    def agreeing(candidate):
        position = (following - candidate) / period
        return np.abs(position - np.round(position)) * period < GRID_TOLERANCE

    origin = max(passage.tolist(), key=lambda candidate: int(agreeing(candidate).sum()))
    inliers = agreeing(origin)
    index = np.round((following - origin) / period)
    if inliers.sum() >= 8:
        period, origin = (float(value) for value in np.polyfit(index[inliers], following[inliers], 1))
        bpm = 60 / period
    position = (passage - origin) / period
    on_grid = np.abs(position - np.round(position)) * period < GRID_TOLERANCE
    halves = np.abs(np.abs(position - np.round(position)) - 0.5) * period < GRID_TOLERANCE
    expected = round((passage[-1] - passage[0]) / period) + 1
    if np.mean(on_grid | halves) < LOCAL_FIT or on_grid.sum() < LOCAL_FIT * expected:
        return None
    change = {"time": round(float(passage[on_grid][0]), 3), "bpm": round(bpm, 3)}
    # Where the downbeats in the passage agree on a beat of the bar, start the change
    # there as a bar, so bars after a shortened bar land on the music
    downbeats = downbeats[(downbeats >= passage[0]) & (downbeats <= passage[-1])]
    position = (downbeats - origin) / period
    steps = np.round(position)[np.abs(position - np.round(position)) * period < GRID_TOLERANCE].astype(int)
    if len(steps) >= MIN_PASSAGE_BEATS // beats_per_bar:
        phase = np.bincount(steps % beats_per_bar).argmax()
        if np.mean(steps % beats_per_bar == phase) >= LOCAL_FIT:
            beat_steps = np.round((passage[on_grid] - origin) / period).astype(int)
            first = passage[on_grid][beat_steps % beats_per_bar == phase]
            if len(first):
                change = {"time": round(float(first[0]), 3), "bpm": change["bpm"], "bar": True}
    return change


def _walk_back(change, beats, grid: Grid, beats_per_bar: int) -> float:
    """Move a change that starts a bar back a bar at a time while the bar before it
    is played at the new tempo and not the old.

    A passage starts at the first beat off the old grid, and the first beats after a
    change sit close enough to the old grid to pass, so the change was found a bar
    late with the grid stretched over that bar.
    """
    period = 60 / change["bpm"]
    time = change["time"]
    while True:
        expected = time - period * np.arange(beats_per_bar, 0, -1)
        if expected[0] < grid.beat_zero:
            return time
        nearest = np.abs(beats[:, None] - expected[None, :]).min(axis=0)
        position = grid.beat_at(expected)
        on_old = np.abs(position - np.round(position)) * 60 / grid.bpm < GRID_TOLERANCE
        if not (nearest < GRID_TOLERANCE).all() or on_old.all():
            return time
        time = round(float(expected[0]), 3)


def tempo_changes(beats, downbeats, bpm, beat_zero, beats_per_bar):
    """Tempo changes for passages off the main grid that hold a steady tempo of their own.

    Each round adds one change and measures again, so a return to the main tempo shows
    up as the next passage off the new grid.
    """
    changes = []
    checked = beat_zero
    for _ in range(MAX_TEMPO_CHANGES):
        grid = Grid(bpm, beat_zero, beats_per_bar, changes)
        for begin, end in off_grid(beats, grid):
            if end <= checked:
                continue
            begin = max(begin, checked) - 0.01
            passage = beats[(beats >= begin) & (beats <= end + 0.01)]
            checked = end
            if len(passage) < MIN_PASSAGE_BEATS:
                continue
            change = local_tempo(beats[beats >= begin], passage, bpm, downbeats, beats_per_bar)
            if change is None:
                continue
            if change.get("bar"):
                change["time"] = _walk_back(change, beats, grid, beats_per_bar)
            try:
                Grid(bpm, beat_zero, beats_per_bar, changes + [change])
            except ValueError:
                continue
            changes.append(change)
            checked = change["time"]
            break
        else:
            break
    return changes
