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
    # (times, beats, tempos) for a grid that follows the music, see `follow`, and the
    # fitted grid it follows from
    pieces: tuple | None = field(default=None, repr=False)
    model: "Grid | None" = field(default=None, repr=False)

    @property
    def varies(self) -> bool:
        """Whether the grid follows the music rather than holding a tempo between changes."""
        return self.pieces is not None

    def __post_init__(self):
        if not self.bpm > 0:
            raise ValueError("BPM must be positive")
        if self.pieces is not None:
            self.times, self.beats, self.tempos = (np.asarray(a, dtype=float) for a in self.pieces)
            return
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

    def moving(self, share: float = 0.015) -> list[tuple[float, float, float, float]]:
        """Stretches where a following grid moves away from the tempo it was fitted
        with by more than `share`, as (start, end, first tempo, last tempo).

        A piece across one of the fitted grid's own tempo changes is that change, not
        the grid following the music, and is left out.
        """
        if not self.varies or self.model is None:
            return []
        model = self.model
        stretches = []
        for i in range(len(self.times) - 1):
            start, end = float(self.times[i]), float(self.times[i + 1])
            first, last = (np.searchsorted(model.beats, self.beats[i:i + 2], side="right") - 1)
            if first != last or not first >= 0:
                continue
            if abs(self.tempos[i] / model.tempos[first] - 1) <= share:
                continue
            # One stretch while the tempo keeps moving, through short steadier moments
            if stretches and start - stretches[-1][1] < 2 * self.beats_per_bar * 60 / self.bpm:
                stretches[-1] = (stretches[-1][0], end, stretches[-1][2], float(self.tempos[i]))
            else:
                stretches.append((start, end, float(self.tempos[i]), float(self.tempos[i])))
        return stretches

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
    # What was tracked: the mix, or the mix without vocals
    source: str = "mix"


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


def decode(path: str, ffmpeg: str | None = None, without_vocals: bool = False) -> np.ndarray:
    """The file's mixdown as mono floats, or with `without_vocals` its drums, bass and
    other summed, for a stem file in NI's order."""
    ffmpeg = ff.find_ffmpeg(ffmpeg)
    if without_vocals:
        route = ["-filter_complex", "[0:a:1][0:a:2][0:a:3]amix=inputs=3:normalize=0[o]",
                 "-map", "[o]"]
    else:
        route = ["-map", "0:a:0"]
    done = subprocess.run(
        [ffmpeg, "-v", "error", "-i", path, *route, "-ac", "1", "-ar", str(RATE),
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
    """Track the mixdown and fit a grid to it, tempo changes included.

    A stem file is tracked a second time without its vocal, and the grid its beats fit
    better is kept. The mix is what Beat This was trained on, and the drum stem alone
    misses songs carried by other parts, such as Royals. But a voice can pull it off
    the pulse where little else plays: on Kaleidoscope, piano, strings and Chappell
    Roan, it counted half the song at double time with the grid 200 to 340 ms out,
    and without the vocal held 65 to 69 BPM throughout, within 14 ms.
    """
    ffmpeg = ff.find_ffmpeg(ffmpeg)
    audio = decode(path, ffmpeg)
    duration = len(audio) / RATE
    found = fit(*track(audio, device), duration)
    streams = [s for s in ff.probe(ffmpeg, path).get("streams", []) if s.get("codec_type") == "audio"]
    if len(streams) < 5:
        return found
    try:
        other = fit(*track(decode(path, ffmpeg, without_vocals=True), device), duration)
    except GridError:
        return found
    other.source = "mix without vocals"
    return other if _better(other, found) else found


def _misfit(found: "Analysis") -> tuple[float, float]:
    """Seconds off the grid, then the median distance of tracked beats from it."""
    grid, beats = found.grid, found.beats
    error = np.abs(beats - grid.time_at(np.round(grid.beat_at(beats))))
    return sum(end - start for start, end in found.off_grid), float(np.median(error))


def _better(candidate: "Analysis", current: "Analysis") -> bool:
    """Whether a grid from other audio fits its beats clearly better than the mix's.

    Only at the same count: a grid at double or half the mix's tempo is another
    reading of the song, not a better one, so the mix's stands.
    """
    if abs(math.log(candidate.grid.bpm / current.grid.bpm)) > math.log(1.1):
        return False
    off, error = _misfit(candidate)
    current_off, current_error = _misfit(current)
    if abs(off - current_off) > 1:
        return off < current_off
    return error < current_error - 0.002


def fit(beats: np.ndarray, downbeats: np.ndarray, duration: float) -> Analysis:
    try:
        bpm, beat_zero, beats_per_bar, found = fit_grid(beats, downbeats)
    except ValueError as e:
        raise GridError(str(e)) from e
    changes = tempo_changes(beats, downbeats, bpm, beat_zero, beats_per_bar)
    grid = Grid(bpm, beat_zero, beats_per_bar, changes)
    grid = follow(grid, beats, duration) or grid
    return Analysis(grid, beats, downbeats, duration, found, off_grid(beats, grid))


# ----------------------------------------------------------------------- following

# The grid follows the music around anywhere the tracked beats sit further than this
# from the fitted one, smoothed over WIDE_BEATS either side. Beat This
# wanders 20 to 50 ms for a few beats at a time even on songs made to a click, mostly
# as they end: smoothed, that peaked at 21 ms on Royals and 20 ms on 3, and under 16 ms
# inside any steady song measured. Good Luck, Babe! drifts between 116 and 117 BPM and
# sat 160 ms off one tempo in its first minute, and THE GREATEST's ending 170 ms.
FOLLOW_TOLERANCE = 0.025
WIDE_BEATS = 16
# Beats over which the grid moves between the fitted tempo and following
EASE_BEATS = 4
# Beats either side that shape the grid where it follows
SMOOTH_BEATS = 8
# How closely the markers of a following grid keep to the smoothed beats
MARKER_TOLERANCE = 0.005
# How far, in beats, a tracked beat may sit from where the drift so far puts it and
# still be counted. Further is a stray, such as a beat heard halfway between two.
LOCK = 0.3
# Beats in a row on the fitted grid that it takes to trust their numbers
ANCHOR_RUN = 4
# A stretch off the fitted grid is followed only where it counts at least this share of
# its tracked beats. Runaway's vocoder outro, where Beat This hears no steady pulse,
# counts well under half.
FOLLOW_SHARE = 0.75


def _walk(position, numbers, order, direction, seed):
    """Number beats in `order` where the trend of the drift before them predicts.

    `seed` is the (number, drift) of beats already numbered behind the walk. Returns
    the beats counted, and the drift the trend predicts one step past the last.
    """
    recent = list(seed)
    counted = []

    def predict(at):
        if len(recent) >= 3:
            ns, ds = zip(*recent[-8:])
            slope, intercept = np.polyfit(ns, ds, 1)
            return slope * (at - recent[-1][1]) + intercept
        return recent[-1][1] if recent else 0.0

    for i in order:
        drift = predict(position[i])
        number = round(position[i] - drift)
        if abs(position[i] - drift - number) > LOCK:
            continue
        if recent and (number - recent[-1][0]) * direction <= 0:
            continue
        numbers[i] = number
        recent.append((number, position[i] - number))
        counted.append(i)
    return counted, predict


def number_beats(grid: Grid, beats: np.ndarray) -> np.ndarray:
    """The grid's beat number for each tracked beat, or NaN for a stray.

    A beat on the fitted grid takes its number from it. Off the grid, rounding fails
    once the music has drifted half a beat, and the outro of Good Luck, Babe! slows
    until it is six beats behind, so the drift is followed from the beats on the grid
    either side. A stretch between two such beats must come back to the second, or a
    whole number of beats from it, or it is the tracker losing the pulse and is left
    uncounted.
    """
    position = grid.beat_at(beats)
    numbers = np.full(len(beats), np.nan)
    if not len(beats):
        return numbers
    tempo = grid.tempos[np.maximum(np.searchsorted(grid.times, beats, side="right") - 1, 0)]
    anchored = np.abs(position - np.round(position)) * 60 / tempo < GRID_TOLERANCE
    # Only runs of beats on the grid, one after another. Drifting through a whole beat,
    # a lone beat lands on the grid with the wrong number.
    rounded = np.round(position)
    starts = np.flatnonzero(np.diff(np.r_[0, anchored, 0]) == 1)
    stops = np.flatnonzero(np.diff(np.r_[0, anchored, 0]) == -1)
    for first, stop in zip(starts, stops):
        if len(np.unique(rounded[first:stop])) < ANCHOR_RUN:
            anchored[first:stop] = False
    numbers[anchored] = rounded[anchored]
    # A number heard twice keeps the closer beat
    for number in np.unique(numbers[anchored]):
        same = np.flatnonzero(numbers == number)
        if len(same) > 1:
            keep = same[np.argmin(np.abs(position[same] - number))]
            numbers[same[same != keep]] = np.nan

    edges = np.flatnonzero(np.diff(np.r_[0, ~anchored, 0]))
    for first, stop in edges.reshape(-1, 2):
        run = list(range(first, stop))
        before = [i for i in range(first - 1, -1, -1) if not np.isnan(numbers[i])][:8][::-1]
        after = [i for i in range(stop, len(beats)) if not np.isnan(numbers[i])][:8]
        trial = numbers.copy()
        shift = 0
        if before:
            seed = [(trial[i], position[i] - trial[i]) for i in before]
            counted, predict = _walk(position, trial, run, 1, seed)
            if after:
                # The walk should come back to the beats on the grid after it. A whole
                # number of beats away, the music drifted that far and met the grid
                # again a beat on, as Superstition does, so the beats after are
                # renumbered. Anywhere between, the count went astray.
                miss = predict(position[after[0]]) - (position[after[0]] - trial[after[0]])
                if abs(miss - round(miss)) > LOCK:
                    continue
                shift = round(miss)
        elif after:
            seed = [(trial[i], position[i] - trial[i]) for i in after[::-1]]
            counted, _ = _walk(position, trial, run[::-1], -1, seed)
        else:
            continue
        if len(counted) < FOLLOW_SHARE * len(run):
            continue
        numbers[run] = trial[run]
        if shift:
            numbers[stop:] -= shift
    # A beat numbered out of order is a stray the walks disagreed on
    kept = np.flatnonzero(~np.isnan(numbers))
    order = numbers[kept]
    bad = np.r_[False, np.diff(order) <= 0]
    numbers[kept[bad]] = np.nan
    return numbers


def _smooth(numbers, residuals, pieces, wanted, wanted_pieces, half, degree):
    """Residuals at each wanted beat number, by local fits over the tracked ones.

    Fits stay within one piece of the fitted grid, so a tempo change stays sharp. A
    quadratic follows a slowing tempo without lagging behind it where a line would cut
    the curve, but swings where the window is one-sided, so a line is used there.
    """
    out = np.full(len(wanted), np.nan)
    for k, n in enumerate(wanted):
        # Past the tracked beats a one-sided line only extrapolates the last few
        if not numbers.min() <= n <= numbers.max():
            continue
        near = (np.abs(numbers - n) <= half) & (pieces == wanted_pieces[k])
        if near.sum() < 4:
            continue
        x, y = numbers[near] - n, residuals[near]
        weights = (1 - (np.abs(x) / (half + 1)) ** 3) ** 3
        both_sides = (x < 0).sum() >= 2 and (x > 0).sum() >= 2
        out[k] = np.polyval(np.polyfit(x, y, degree if both_sides else 1, w=np.sqrt(weights)), 0)
    known = ~np.isnan(out)
    if not known.any():
        return np.zeros(len(wanted))
    # Where nothing was tracked, a pause or the ends, join the nearest smoothed beats
    return np.interp(wanted, wanted[known], out[known])


def follow(grid: Grid, beats: np.ndarray, duration: float) -> Grid | None:
    """A grid that follows the music where the fitted one drifts from it, or None when
    the fitted one already keeps to it.

    The fitted grid stays the model: its beat numbers, bar lines and tempo changes are
    kept, and only the time of each beat moves, by the tracked beats' smoothed distance
    from it. The result is laid out as a marker wherever the tempo moves, so a steady
    stretch is still one marker.
    """
    numbers = number_beats(grid, beats)
    tracked = ~np.isnan(numbers)
    if tracked.sum() < 8:
        return None
    numbers, times = numbers[tracked], beats[tracked]
    residuals = times - grid.time_at(numbers)

    def piece_of(n):
        return np.maximum(np.searchsorted(grid.beats, n, side="right") - 1, 0)

    first = math.floor(grid.beat_at(0.0)) - grid.beats_per_bar
    last = math.ceil(grid.beat_at(duration)) + 1
    wanted = np.arange(first, last + 1)
    args = (numbers, residuals, piece_of(numbers), wanted, piece_of(wanted))
    wide = _smooth(*args, WIDE_BEATS, 1)
    drifting = np.abs(wide) > FOLLOW_TOLERANCE
    if not drifting.any():
        return None
    # Follow the whole stretch around any drift, not only its peak, which would leave
    # the grid partway between the two where the drift is small, and ease in and out
    # over a bar so the grid does not jump
    spread = np.convolve(drifting, np.ones(2 * WIDE_BEATS + 1), "same") > 0
    ease = np.ones(2 * EASE_BEATS + 1) / (2 * EASE_BEATS + 1)
    share = np.clip(np.convolve(spread.astype(float), ease, "same"), 0, 1)
    offsets = _smooth(*args, SMOOTH_BEATS, 2) * share
    at = grid.time_at(wanted) + offsets
    # Past the last tracked beat, and before the first, hold the tempo the music had
    # there rather than going back to the fitted one: Good Luck, Babe! ends slowed to 80
    lo, hi = np.searchsorted(wanted, [numbers.min(), numbers.max()])
    if 0 < lo:
        at[:lo] = at[lo] - (at[lo + 1] - at[lo]) * (lo - np.arange(lo))
    if hi < len(at) - 1:
        at[hi + 1:] = at[hi] + (at[hi] - at[hi - 1]) * (np.arange(hi + 1, len(at)) - hi)
    if (np.diff(at) <= 0).any():
        return None

    # From the first bar line in the recording, so Mixxx counts bars from a downbeat
    bars = np.flatnonzero((wanted % grid.beats_per_bar == 0) & (at >= 0))
    inside = np.flatnonzero(at <= duration)
    if not len(bars) or not len(inside) or inside[-1] - bars[0] < 2:
        return None
    begin, end = int(bars[0]), int(inside[-1])
    if np.abs(at[begin:end + 1] - grid.time_at(wanted[begin:end + 1])).max() <= MARKER_TOLERANCE:
        return None
    # The model's own pieces are where the tempo changes at once, keep them as markers
    breaks = set(np.searchsorted(wanted, grid.beats).tolist())
    return _lay_out(wanted, at, begin, end, breaks, grid, model=grid)


def _lay_out(wanted, at, begin, end, breaks, like: Grid, model: Grid | None,
             factor: float = 1, main: float | None = None) -> Grid:
    """A grid with a marker wherever the beat times `at` stop running in a straight
    line, from `begin` to `end`, and always at `breaks`."""
    nodes = [begin]
    while nodes[-1] < end:
        a = nodes[-1]
        b = a + 1
        while b < end and b not in breaks:
            span = np.arange(a, b + 2)
            line = at[a] + (at[b + 1] - at[a]) * (span - a) / (b + 1 - a)
            if np.abs(at[span] - line).max() > MARKER_TOLERANCE:
                break
            b += 1
        nodes.append(b)
    nodes = np.array(nodes)
    tempos = 60 * np.diff(wanted[nodes]) / np.diff(at[nodes])
    tempos = np.r_[tempos, tempos[-1]]
    if main is None:
        main = weighted_median(tempos[:-1], np.diff(at[nodes]))
    changes = [{**change, "bpm": round(change["bpm"] * factor, 3)} for change in like.changes]
    return Grid(main, float(at[begin]), like.beats_per_bar, changes,
                pieces=(at[nodes], wanted[nodes], tempos), model=model)


def from_markers(markers: list[tuple[float, int | None]], bpm: float, beats_per_bar: int = 4) -> Grid:
    """The grid a list of Serato beat markers describes."""
    times = np.array([t for t, _ in markers], dtype=float)
    beats = np.r_[0, np.cumsum([n for _, n in markers[:-1]])].astype(float)
    tempos = np.r_[60 * np.diff(beats) / np.diff(times), bpm] if len(times) > 1 else np.array([bpm])
    main = weighted_median(tempos[:-1], np.diff(times)) if len(times) > 1 else bpm
    return Grid(float(main), float(times[0]), beats_per_bar, pieces=(times, beats, tempos))


def rescale(grid: Grid, factor: float, duration: float) -> Grid:
    """The grid counted at double or half its tempo, with the same downbeats.

    Doubling puts a beat exactly halfway between each two, and halving keeps every
    other beat from beat zero, so the grid is as tight as before. Beat This counts
    half-time hip-hop at its slow pulse, Ni**as In Paris at 70, where a DJ counts 140.
    """
    if factor not in (2, 0.5):
        raise ValueError("a grid is doubled or halved")
    first = math.floor(grid.beat_at(0.0) * factor) - grid.beats_per_bar
    last = math.ceil(grid.beat_at(duration) * factor) + 1
    wanted = np.arange(first, last + 1)
    at = grid.time_at(wanted / factor)
    bars = np.flatnonzero((wanted % grid.beats_per_bar == 0) & (at >= 0))
    inside = np.flatnonzero(at <= duration)
    begin, end = int(bars[0]), int(max(inside[-1], bars[0] + 1))
    # The grid's own markers stay markers where they fall on a beat of the new count
    scaled = grid.beats * factor
    breaks = set(np.searchsorted(wanted, scaled[scaled == np.round(scaled)]).tolist())
    model = rescale(grid.model, factor, duration) if grid.model is not None else None
    return _lay_out(wanted, at, begin, end, breaks, grid, model, factor, main=grid.bpm * factor)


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
# The smallest tempo change, as a share of the tempo before it
MIN_CHANGE = 0.02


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
            # A small step is drift, which `follow` keeps to without a sudden change.
            # Good Luck, Babe! drifts between 116 and 117 BPM and read as two changes.
            if abs(math.log(change["bpm"] / grid.tempos[-1])) < math.log(1 + MIN_CHANGE):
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
