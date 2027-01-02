# Beat grids and sections
`bejeweled analyze` gives a stem file a beat grid in tags Mixxx reads when it imports the file, and with `--mixxx` writes the grid and a cue at the start of each section of the song into Mixxx's library. Only the tags are rewritten, the audio is never touched, so it is quick and works on stem files from any tool.

```sh
uv sync --extra grid
bejeweled analyze track.stem.mp4
bejeweled analyze ~/Music/Stems/*.stem.mp4 --mixxx
bejeweled festival rip "Kill Bill" --analyze
```

Both beat trackers bring PyTorch, so bejeweled only installs them when asked. `rip`, `separate`, `combine` and `convert` take `--analyze` to analyse what they write, or set `on_write = true` under `[analyze]` to always do it.

## Mixxx import
`bejeweled import` copies the saved grid and section cues into Mixxx without running analysis or changing the file. You need no PyTorch. Add the tracks to Mixxx first, then quit it.

```sh
bejeweled import track.stem.mp4
bejeweled import ~/Music/Stems/*.stem.mp4 --no-grid
```

bejeweled reads the latest grid in `bejeweled:grids`, falling back to the Serato grid when there is no history. It reads `bejeweled:sections` into hotcues 9 to 32. A file with only one of the two keeps the other setting in Mixxx.

| Option | Effect |
| --- | --- |
| `--no-grid` | Import section cues only |
| `--no-sections` | Import the grid only |
| `--replace-grid` | Replace a locked grid |
| `--replace-cues` | Replace other hotcues on 9 to 32 as well as earlier section cues |
| `--mixxx-library` | Choose `mixxxdb.sqlite` or its folder |

A saved loop on a pad needed for a section blocks the import for that track. Pass `--no-sections` to import just the grid. A batch continues past missing tracks and invalid tags and exits with status 1 if any failed.

To copy your own cues or loops from another track, use [Mixxx migration](migrate.md).

## Beat trackers
Beat This is the default. PhaseIt tracks the mix alone and needs Python 3.12. bejeweled downloads the weights on first use.

```sh
uv sync --python 3.12 --extra phaseit
bejeweled analyze track.stem.mp4 --beat-model phaseit --decoder constant
bejeweled analyze track.stem.mp4 --beat-model phaseit --repair-gaps
```

Add `--extra grid` to the same install command to keep both trackers. The same options work with `--analyze` when writing a file.

| Option | Under `[analyze]` | Effect |
| --- | --- | --- |
| `--beat-model` | `beat_model` | `beat-this` (default) or `phaseit` |
| `--decoder auto` | `decoder = "auto"` | PhaseIt follows tempo changes but can miss a beat between segments |
| `--decoder constant` | `decoder = "constant"` | PhaseIt keeps one tempo throughout, even where the song drifts |
| `--repair-gaps` | `repair_gaps = true` | Fill likely missed beats between segments in PhaseIt auto. Check the joins by ear, a pause can be intentional |

Gap repair is off by default. Pass `--no-repair-gaps` to turn it off for one run.

## Beat grid
By default bejeweled tracks the beats in the mixdown with Beat This and fits them to one tempo from the first bar line, with a tempo change wherever a passage jumps to a steady tempo of its own, such as the outro of bad guy. The BPM tag is updated to match.

With Beat This on a stem file, bejeweled also tracks the song without its vocal, and keeps that grid where it fits the beats clearly better and counts the same tempo. A voice can pull Beat This off the pulse of a sparse song, such as a ballad of piano and voice. bejeweled says when it used it.

Where the music drifts or slows instead, a band playing without a click, or an outro slowing to a stop as Good Luck, Babe!'s does, the grid follows it, with a marker wherever the tempo moves. bejeweled prints where it follows. A song that holds its tempo keeps a single one, which is what sync works best with. Through a stretch the grid follows, Mixxx's BPM display moves, and sync moves with it.

Where the tracked beats leave the grid and there is no pulse to follow, bejeweled prints the stretch as off the grid. Check those by ear. Beat This hears no steady pulse in a beatless breakdown or a vocoder outro, and the grid there carries the tempo on either side through it.

Mixxx draws every bar as four beats. A song in another meter keeps its beats, but its bar lines will be wrong, and bejeweled says so.

bejeweled locks the BPM, so Mixxx keeps the grid instead of analysing the track again over it.

To reuse a grid and cues from another render, see [Mixxx migration](migrate.md).

## Double and half time
Beat This counts half-time hip-hop at its slow pulse, 70 for Ni**as In Paris and 81 for Like That, where most DJ software and BPM sites count 140 and 162. Neither is wrong, and no tempo range can choose for you: a piano ballad at 69 is right at 69. Pass `--double` or `--half` for a song you count the other way.

```sh
bejeweled analyze "Like That.stem.mp4" --double --mixxx
```

The grid keeps its downbeats, and doubling puts a beat exactly halfway between each two, so it is as tight as before. Analysing the song again without the flag goes back to the tracker's count.

## Sections
Sections come from Apple Music's lyrics, as OutOfTheWoods saves them. Point `folder` under `[lyrics]` at where it saves them, and bejeweled finds a song's lyrics by its artist and title, ignoring any title marker. Pass `--lyrics` to give one file's directly.

When a stem file has no matching lyrics, or its lyrics are timed to another edit such as a Festival cut or an extended mix, bejeweled falls back to predicting sections from the four stems with allin1's model. Pass `--audio-sections` to use the audio even when lyrics exist, or `--no-audio-sections` to use lyrics only. By default bejeweled runs allin1's 8-fold `harmonix-all` ensemble, downloading its checkpoints on first use; set `structure_model = "harmonix-fold0"` under `[analyze]` for a faster single fold. Audio section detection uses PyTorch from either tracker and needs no separate allin1, natten or madmom install.

Section cues go on hotcues 9 to 32 in Mixxx's library, written with `--mixxx`, so hotcues 1 to 8, the ones skins and controllers show, stay free for your own. They are not written into the file as cues, since Mixxx imports a file's cues onto 1 to 8, and a section cue an earlier bejeweled put in a file is taken out of it. The sections and the lyrics go into the file in atoms of their own, for other software to read.

Apple labels the sung parts of a song and times them to the word, so the labels can be trusted, but nothing between them is labelled. Apple splits a section into blocks of a few lines, and bejeweled gives each section one cue. Pass `--phrases` for a cue on every block, lettered within its section: Verse 1a, Verse 1b. bejeweled adds an Intro when more than a bar plays before anything is sung. Repeats of a part in a row are one cue, and a part that comes back is numbered, Chorus 1, Chorus 2. Each cue moves to the nearest bar line, since a sung part often starts on a pickup before it.

Lyrics only fit the edit Apple streams. bejeweled refuses lyrics whose length differs from the file's by more than a second, which is what a Festival cut or an extended mix looks like.

A file with no sections found keeps the ones it already had.

| Part | Colour |
| --- | --- |
| Intro, Outro | Blue |
| Verse | Green |
| Pre-Chorus, Post-Chorus | Yellow |
| Chorus, Refrain, Hook | Red |
| Bridge | Purple |
| Instrumental | Light blue |
| Anything else | White |

The colours are Mixxx's own hotcue colours.

## Mixxx
Mixxx reads the grid when it first imports a file. It does not read the file again for a track already in the library, unless you use Metadata, Import From File Tags on it, and a track whose BPM is locked keeps its grid even then. `--mixxx` writes the grid and the section cues into Mixxx's library directly, for tracks already in it.

```sh
bejeweled analyze ~/Music/Stems/*.stem.mp4 --mixxx
```

Quit Mixxx first. bejeweled refuses to write while it is open, because Mixxx keeps tracks in memory and would write its own over them. A file not in the library is left to its tags.

| A track in the library with | Is |
| --- | --- |
| A locked BPM | Kept, unless the grid is one bejeweled wrote, or you pass `--replace-grid` |
| Cues on hotcues 1 to 8 | Never touched |
| Section cues bejeweled wrote on 9 to 32 | Replaced |
| Other cues on 9 to 32 | Kept with the sections left off, unless you pass `--replace-cues` |
| Section cues an earlier bejeweled put on 1 to 8 | Moved to 9 and up, where they are the same section in the same place |

A lock is how Mixxx marks a grid not to change, so lock a grid you have corrected by hand and bejeweled will leave it. Mixxx does not lock a grid when you move it.

With Synchronize library track metadata to file tags on and Serato metadata export off, Mixxx removes the Serato tags from a file when it writes the file's metadata back, so a file Mixxx has written loses the grid in its tags. The grid stays in Mixxx's library, and bejeweled still recognises it as its own.

Before its first write bejeweled copies the database to `mixxx-backups` in its config folder. bejeweled looks for the library where Mixxx keeps it. Set `library` under `[mixxx]` if yours is elsewhere, and `write = true` to make `--mixxx` the default.

## Inside the file
The grid is Serato's beat grid tag, in an iTunes freeform atom named `com.serato.dj:beatgrid`, written the way Serato writes it, base64 text around a binary payload. It holds a marker wherever the tempo moves, with the number of beats until the next, and the tempo after the last.

The BPM lock goes in Serato's cue tag, `com.serato.dj:markersv2`. bejeweled sets only the lock there, and keeps the cues, loops and track colour already in it.

bejeweled keeps the last eight grids it wrote to a file in a freeform atom named `bejeweled:grids`. That is how it tells a lock Mixxx set when it imported one of them from a lock set by hand.

bejeweled writes the sections and, where lyrics were used, the lyrics they came from into freeform atoms of its own, `bejeweled:sections` and `bejeweled:lyrics`, for software other than Mixxx. Both are compact JSON with a `version`, now 1, and are written with or without `--mixxx`. `bejeweled:sections` is also written when sections come from audio analysis, while a file with no sections found keeps the ones it had.

| Atom | Field | Holds |
| --- | --- | --- |
| `sections` | `on_grid` | Whether the starts were moved to bar lines |
| `sections` | `sections` | Each section's `label`, Apple's `part`, `start`, `end` and `color`, the same sections Mixxx gets as cues, so `--phrases` applies |
| `lyrics` | `timing` | `Word` or `Line`, how finely Apple times the song. Lines timed only as lines have no words |
| `lyrics` | `language`, `duration`, `isrc` | From Apple's lyrics |
| `lyrics` | `agents` | The singers, each an `id` and a `type` |
| `lyrics` | `parts` | Apple's song parts with their `begin` and `end`, timed to the singing rather than the bar |
| `lyrics` | `lines` | Each line's `begin`, `end`, `agent`, `text` and `words`, each word its `text`, `begin`, `end` and whether it is a `background` vocal |

Times are seconds in the file. Lyrics are licensed text, so a file with them should stay in your own library.

In Mixxx's library, a grid at one tempo is a `BeatGrid-2.0`, a first beat and a BPM, and any other is a `BeatMap-1.0` listing every beat.
