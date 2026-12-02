# Beat grids and sections
`bejeweled analyze` gives a stem file a beat grid, and a cue at the start of each section of the song, in tags Mixxx reads when it imports the file. Only the tags are rewritten, the audio is never touched, so it is quick and works on stem files from any tool.

```sh
uv sync --extra grid
bejeweled analyze track.stem.mp4
bejeweled analyze ~/Music/Stems/*.stem.mp4 --mixxx
bejeweled festival rip "Kill Bill" --analyze
```

The grid needs Beat This, which brings PyTorch, so it is an extra and not installed with bejeweled. `rip`, `separate`, `combine` and `convert` take `--analyze` to analyse what they write, or set `on_write = true` under `[analyze]` to always do it.

## Beat grid
bejeweled tracks the beats in the mixdown with Beat This and fits them to one tempo from the first bar line, with a tempo change wherever a passage jumps to a steady tempo of its own, such as the outro of bad guy. The BPM tag is updated to match.

In a stem file bejeweled also tracks the song without its vocal, and keeps that grid where it fits the beats clearly better and counts the same tempo. A voice can pull Beat This off the pulse of a sparse song, such as a ballad of piano and voice. bejeweled says when it used it.

Where the music drifts or slows instead, a band playing without a click, or an outro slowing to a stop as Good Luck, Babe!'s does, the grid follows it, with a marker wherever the tempo moves. bejeweled prints where it follows. A song that holds its tempo keeps a single one, which is what sync works best with. Through a stretch the grid follows, Mixxx's BPM display moves, and sync moves with it.

Where the tracked beats leave the grid and there is no pulse to follow, bejeweled prints the stretch as off the grid. Check those by ear. Beat This hears no steady pulse in a beatless breakdown or a vocoder outro, and the grid there carries the tempo on either side through it.

Mixxx draws every bar as four beats. A song in another meter keeps its beats, but its bar lines will be wrong, and bejeweled says so.

bejeweled locks the BPM, so Mixxx keeps the grid instead of analysing the track again over it.

## Sections
Sections come from Apple Music's lyrics, as OutOfTheWoods saves them. Point `folder` under `[lyrics]` at where it saves them, and bejeweled finds a song's lyrics by its artist and title, ignoring any title marker. Pass `--lyrics` to give one file's directly.

Apple labels the sung parts of a song and times them to the word, so the labels can be trusted, but nothing between them is labelled. bejeweled adds an Intro when more than a bar plays before anything is sung. Repeats of a part in a row are one cue, and a part that comes back is numbered, Chorus 1, Chorus 2. Each cue moves to the nearest bar line, since a sung part often starts on a pickup before it.

Lyrics only fit the edit Apple streams. bejeweled refuses lyrics whose length differs from the file's by more than a second, which is what a Festival cut or an extended mix looks like, and leaves that file without sections.

A song with no lyrics keeps the cues it already had.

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
Mixxx reads the grid and the cues when it first imports a file, from the beat grid and cue tags Serato writes. That has limits, and `--mixxx` gets round them by writing to Mixxx's library directly.

| Limit | What to do |
| --- | --- |
| A track already in the library is not read again | Use Metadata, Import From File Tags on it in Mixxx, or pass `--mixxx` |
| A track whose BPM is locked keeps its grid, which includes any bejeweled analysed before | Pass `--mixxx` |
| Mixxx imports eight cues from a file | Pass `--mixxx` for up to Mixxx's 36 |
| A track with hotcues of its own imports none | Use Clear, Hotcues on it in Mixxx first, or pass `--mixxx --replace-cues` |

Past eight, the file keeps the parts a mix goes in or out on. Pre-choruses go first, then post-choruses, then verses, the latest first, and bejeweled prints what was left out.

Quit Mixxx before passing `--mixxx`. bejeweled refuses to write while it is open, because Mixxx keeps tracks in memory and would write its own over them. A file not in the library is left to its tags. A track with hotcues keeps them unless you pass `--replace-cues`.

Before its first write bejeweled copies the database to `mixxx-backups` in its config folder. bejeweled looks for the library where Mixxx keeps it. Set `library` under `[mixxx]` if yours is elsewhere, and `write = true` to make `--mixxx` the default.

## Inside the file
The grid and cues are Serato's tags, in iTunes freeform atoms named `com.serato.dj:beatgrid` and `com.serato.dj:markersv2`, written the way Serato writes them. They are base64 text around a binary payload.

| Tag | Holds |
| --- | --- |
| `beatgrid` | A marker wherever the tempo moves, with the number of beats until the next, and the tempo after the last |
| `markersv2` | Up to eight hotcues with their label and colour, and the BPM lock |

When bejeweled rewrites `markersv2` it keeps the track colour, loops and anything else already in it, and replaces only the cues and the lock.

In Mixxx's library, a grid at one tempo is a `BeatGrid-2.0`, a first beat and a BPM, and any other is a `BeatMap-1.0` listing every beat.
