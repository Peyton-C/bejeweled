# Separation detection
`bejeweled detect` checks whether stems carry the shared-phase signature left by source separation, and flags localized separated stretches such as grafts or separated samples. It only reads the audio and never writes to the input files unless you pass `--write`. `bejeweled festival rip` and `bejeweled combine` (`graft`, `extend`, `assemble`) run an excerpt check automatically unless you pass `--provenance none`, and `bejeweled convert` accepts `--provenance excerpt` or `--provenance full` to opt in.

```sh
bejeweled detect track.stem.mp4
bejeweled detect vocal.flac --reference mix.flac
bejeweled detect vocal.wav backing.wav --reference mix.flac
bejeweled detect muxed.m4a --streams 1,2 --mix-stream 0
bejeweled detect inst.flac --reference stereo.flac --reference atmos.wav --json
```

## Modes
bejeweled chooses the mode from the files and flags you give it.

| Mode | Input | What bejeweled measures |
| --- | --- | --- |
| `stem_set` | One `.stem.mp4` or five-stream MP4 (optionally with `--reference`) | Pairwise phase agreement across every pair of stems using the file's own slot names, plus a check on whether stream 0 is a synthesized sum of the stems. External reference checks run when the slots identify one vocal stem; a container with only two stems reports as `paired` |
| `standalone` | One single-stream audio file and `--reference` | Residual phase agreement between the stem and the reference mix after drift-aware alignment and broadband gain fitting |
| `paired` | Two single-stream stem files (optionally with `--reference`) | Direct phase agreement between the two stems, anchored to the reference mix when given or scanned across small lags when not |
| `paired` (muxed) | One container with `--streams A,B` (optionally `--mix-stream N` or `--reference`) | Direct phase agreement preserving the container's stream timestamps |

Pass stem files one at a time, and pass `--streams` on any other multi-stream container rather than letting stream 0 stand in for the file.

## Verdicts
bejeweled emits one of three verdicts together with machine-readable reason codes. An inconclusive result is not an error, so the command exits with status 0 whenever analysis finishes.

| Verdict | Meaning |
| --- | --- |
| `likely_real` | The measured stems or residual show independent phase and pass the alignment, support and confounder checks for that mode |
| `likely_separated` | The measured stems or residual share mixture phase in a way that survives the mode's confounder checks |
| `inconclusive` | Evidence is borderline, support is too low, alignment failed, a confounder triggered, or two stems were compared without a reference mix |

Comparing two loose or muxed stems without a reference mix never produces `likely_real` or `likely_separated`, because shared audio without a mix cannot tell separation apart from bleed or a shared bus. Pass `--reference` when you have the mix.

When a recording looks clean overall but contains a short separated passage such as a graft or a separated sample, bejeweled flags the timestamped span and holds the verdict at `inconclusive`. In standalone and stem-set modes flagged spans sit under `sections`; in paired mode with a reference mix, per-stem standalone spans sit under `measurements.standalone` and are shown in the text summary. Localized detection needs a stretch of at least about two seconds.

## Multiple references
Repeat `--reference` to score the same candidate against more than one mix, such as a stereo release and a Dolby Atmos render. bejeweled scores each reference on its own and prints or returns them in the order given, rather than picking whichever scored highest.

## Options
| Flag | What |
| --- | --- |
| `-r`, `--reference MIX` | Reference mix to score against; repeat to score several separately |
| `--streams A,B` | Two audio stream indices in one muxed container |
| `--mix-stream N` | Mix audio stream index in the same container, for `--streams` |
| `--start SECONDS` | Start of the excerpt to analyse, in seconds |
| `--duration SECONDS` | Length of the excerpt to analyse, in seconds |
| `--json` | Print the versioned `pcmusic.provenance` JSON report instead of the text summary |
| `--write` | Store the provenance summary in the MP4 file's `bejeweled:provenance` tag (off by default, single MP4 with at most one reference) |

`bejeweled detect` analyses the whole track unless you pass `--start` or `--duration`. Partial fakes and backing-only splits in folded multitracks can look `inconclusive` on an 80-second excerpt if only one pair of stems overlaps in that window, so run a full-track check, or pass `--provenance full` to `convert` or `festival rip`, when auditing a pack you expect to be real.

## Stored metadata
When `festival rip`, `combine`, or `convert` (from a folder) writes a `.stem.mp4` with provenance checking enabled, bejeweled stores a compact JSON summary in the file's `bejeweled:provenance` MP4 freeform tag, recording the verdict, reason codes, scope, whether the stems or the inputs were checked, and the bejeweled, pcmusic and estimator versions. Pass `--write` to `bejeweled detect` to write the same tag to an existing MP4 file, set `write_provenance = false` under `[metadata]` in the config to disable writing it, and run `bejeweled info` to view it.

## JSON output
pcmusic 0.2.0 also checks phase agreement without weighting louder sounds more heavily. The `pa_unw` and `pa_wk_unw` measurements can reveal separation in quiet sounds. Run `detect` again to check an older verdict.

Pass `--json` to emit the versioned `pcmusic.provenance` report directly, the same payload the MCP server's `detect_provenance` tool returns. Unmeasured numbers are emitted as `null`, never `NaN` or `Infinity`. When several references are given, the output is an object with a `results` list holding one report per reference.

## Limitations
The detector looks for shared mixture phase, so a separation that synthesizes phase independently or processes stems heavily after splitting can score `inconclusive` or `likely_real`. Shared dry buses, static bleed or aggressive multiband processing can push real stems into `inconclusive` rather than `likely_real`. Treat the verdict as a signal about how the stems were made, not a judgement of how they sound.
