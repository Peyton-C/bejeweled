# bejeweled
A stem multi-tool for creating, combining, verifying, analysing and styling stems.

bejeweled separates stereo, 5.1 and Dolby Atmos audio, grafts and extends real stems across edits, rips Fortnite Festival tracks, packs and unpacks multitrack folders, checks whether stem files or loose stems come from source separation, fits beat grids and section cues for Mixxx, restyles stem palettes, and exposes its workflow over MCP. It writes Native Instruments `.stem.mp4` files, Engine DJ `.stems`, or loose WAV stems, designed for Mixxx 2.6 and compatible with Traktor and other DJ software that supports Native Instruments stems.

## Install
bejeweled needs [uv](https://docs.astral.sh/uv/getting-started/installation/) and FFmpeg:

```sh
brew install uv ffmpeg          # macOS
```

```sh
git clone https://github.com/Peyton-C/bejeweled.git
cd bejeweled
uv sync
source .venv/bin/activate
bejeweled --help
```

FFmpeg is taken from your `PATH`. Set `BEJEWELED_FFMPEG` to override it.

For [beat grids](docs/analyze.md), install Beat This with `uv sync --extra grid` or PhaseIt with `uv sync --python 3.12 --extra phaseit`.

`bejeweled separate` and `bejeweled combine` use RoFormer by default. [Install a separator](docs/separate.md) before running either command.

## Use
```sh
bejeweled separate "Song.flac"                      # split any song into stems
bejeweled separate "Song.flac" --separator fission-small
bejeweled separate "Song (Atmos).wav"               # a surround or Atmos render

bejeweled combine graft "Clean.stem.mp4" "Explicit.flac"   # explicit vocal into clean stems
bejeweled combine extend "Song.stem.mp4" "Song (Extended Mix).flac"   # stems along a longer version
bejeweled combine assemble --mix "Song.flac" --instrumental "Instrumental.flac"   # a better separation

bejeweled convert ./my-stems/        # build a stem file from a folder of stems
bejeweled convert track.stem.mp4     # give a stem file its Engine DJ stems
bejeweled convert track.stem.mp4 --format files     # unpack it into separate stems

bejeweled detect track.stem.mp4                     # check whether a stem file is separated
bejeweled detect vocal.flac --reference mix.flac    # check a standalone acapella or instrumental
bejeweled detect vocal.wav inst.wav --reference mix.flac   # check a loose stem pair
bejeweled detect track.stem.mp4 --write             # store the provenance verdict in the file

bejeweled analyze track.stem.mp4     # beat grid and section cues, for Mixxx
bejeweled import track.stem.mp4      # restore saved grids and sections in Mixxx
bejeweled migrate "Song (RF).stem.mp4" "Song (SFS).stem.mp4" --dry-run
bejeweled info track.stem.mp4        # show metadata and stored provenance
bejeweled recolor *.stem.mp4 --palette vivid-dark   # restyle stem colours in place

bejeweled festival list                  # browse Fortnite Festival's catalogue
bejeweled festival list "chappell roan"

bejeweled festival rip "Kill Bill"                  # -> Kill Bill (FN).stem.mp4
bejeweled festival rip "Kill Bill" --format files   # separate stems, no container
bejeweled festival rip "Kill Bill" --format engine  # also into an Engine DJ library
bejeweled festival rip "Kill Bill" --no-suffix      # drop the title marker
```

`bejeweled detect` checks whether a stem file, standalone stem, loose pair or muxed container carries the shared-phase signature left by source separation, and flags localized separated stretches such as grafts or separated samples. In one case, a pack advertised as 24 studio tracks had been folded down to four stems. From those four stems alone, bejeweled flagged signs of separation in the backing. Checking the original tracks confirmed that the vocals were genuine, but several backing tracks had been separated from the instrumental. `festival rip` and `combine` run an excerpt check automatically and store the verdict in the file's `bejeweled:provenance` tag, while `convert` opts in with `--provenance`. See [Separation detection](docs/detect.md).

`bejeweled mcp` runs it as an MCP server, so an agent can search Festival, download tracks, separate songs and check stem provenance. See [MCP server](docs/mcp.md).

Each source is its own subcommand, so `bejeweled festival --help` lists what Festival takes. Settings that would otherwise be typed every time live in a config file, written with `bejeweled config --init`.

## Docs
| Doc | Covers |
| --- | --- |
| [Separation](docs/separate.md) | Splitting stereo, 5.1 and Dolby Atmos audio with Stem Fission, RoFormer, hybrid or demucs, and batch pipelining |
| [Combining](docs/combine.md) | Grafting the explicit vocal into clean stems, laying stems along another edit of the song, and separating with an instrumental or acapella to help |
| [Fortnite Festival](docs/festival.md) | Ripping tracks, the metadata Festival provides, count-in removal and automatic provenance checks |
| [Separation detection](docs/detect.md) | Detecting source-separated stems and localized grafts or samples across stem files, loose or muxed pairs and standalone stems, plus stored provenance metadata |
| [Beat grids and sections](docs/analyze.md) | Beat grids that follow tempo changes and drift, section cues from Apple Music lyrics or allin1 audio analysis, and Mixxx library writes |
| [Mixxx import](docs/analyze.md#mixxx-import) | Restoring embedded grids and section cues without analysis |
| [Mixxx migration](docs/migrate.md) | Copying cues, loops and grids between tracks or folders |
| [Native Instruments stems](docs/ni.md) | `.stem.mp4` layout, multitrack folders, codecs, colour palettes, `recolor`, metadata and atom internals |
| [Engine DJ](docs/engine.md) | Adding a song to an Engine DJ library with its stems, and what a `.stems` file contains |
| [MCP server](docs/mcp.md) | Running bejeweled as a server for an agent, and the tools it offers |

## Development
```sh
uv run pytest
```

FFmpeg is required for the audio tests; they skip without it. Shared audio, alignment, beat grid, provenance and tagging primitives live in [pcmusic](https://github.com/Peyton-C/pcmusic_libs). See [AGENTS.md](AGENTS.md) for how the project is laid out and how its docs are written.

## License
MIT
