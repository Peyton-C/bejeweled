# Mixxx migration
`bejeweled migrate` copies cues and a beat grid between two tracks in the same Mixxx library. Import both tracks in Mixxx first. Quit Mixxx before writing.

```sh
bejeweled migrate "Song (RF).stem.mp4" "Song (SFS).stem.mp4" --dry-run
bejeweled migrate "Song (RF).stem.mp4" "Song (SFS).stem.mp4"
bejeweled migrate ~/Music/RoFormer ~/Music/Fission --dry-run
```

bejeweled leaves the original track and both audio files alone. It backs up the database before writing and prints the backup path.

## Settings
| Option | Effect |
| --- | --- |
| `--dry-run` | Check matches and show what would change without writing |
| `--no-grid` | Copy only cues and loops |
| `--no-cues` | Copy only the grid, BPM and BPM lock |
| `--replace-cues` | Replace occupied slots that have a matching source cue |
| `--replace-grid` | Replace an existing grid, even if locked |
| `--mixxx-library` | Choose `mixxxdb.sqlite` or its folder, overriding `BEJEWELED_MIXXX_LIBRARY` and `library` under `[mixxx]` |

bejeweled keeps existing cues and grids by default. If Mixxx has already analysed the new track, pass `--replace-grid` to bring over your own grid. Hotcues and saved loops share numbered slots. bejeweled also copies the main cue, unnumbered loop, intro and outro, keeping labels and colours.

## Folders
bejeweled reads `.stem.mp4` files one level deep and matches artist and title, ignoring source markers. A missing title falls back to the filename. Pass two files directly to resolve an ambiguous match.

bejeweled checks the mixdowns, adjusts positions for sample rate and a fixed offset, and skips tracks it cannot line up. Different edits, drift and cues that would fall outside the new track can prevent migration. A skipped track leaves its destination alone. The rest of the batch continues and the command exits with status 1 if it skipped anything.
