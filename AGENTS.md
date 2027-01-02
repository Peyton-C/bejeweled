# Working in this repo

## Naming
The project is always written `bejeweled`, fully lowercase, everywhere: prose, headings, code comments, commit messages, and the start of a sentence. Never `Bejeweled`, never `BEJEWELED` outside environment variable names such as `BEJEWELED_KEYS`.

The sibling projects are `pcmusic`, `Crystalize`, `pink diamond`, `Rhinestone Heart`, `Supercut`, `Track 10` and `QEngine`, each written as its own AGENTS.md says.

## Source markers
Where bejeweled obtained the audio itself rather than the user supplying it, the title gets a short marker: `(FN)` for Fortnite Festival, and the equivalent for every source added later. Mixes of the same song differ between platforms, sometimes substantially, so the marker stops one quietly standing in for another in a library.

The marker belongs to the source, not to the output format. Each source declares its own marker and whether it is on by default, as `TITLE_MARKER` and `MARK_TITLES_BY_DEFAULT`.

A source that fetched the audio itself marks titles by default. A source reading audio the user supplied does not, because they know what it is, but the marker is still there to switch on: someone converting their Engine DJ stems may well want that recorded.

Separating counts as bejeweled producing the audio. The song was the user's, but the stems are a separation and must not pass for real stems, so `separate` marks by default. Each separator has its own letters, since two separators' stems of one song differ as much as two platforms' mixes: `RF` for roformer, `HY` for hybrid, `DE` for demucs, `SFS` for Stem Fission Small and `SFL` for Stem Fission Large. The input follows: `(RF)` from stereo, `(RF SR)` from surround, `(RF AT)` from Atmos. A marker names the input, never the output, and avoids wording that suggests generative AI.

A graft is mostly real stems with separated audio added, so its marker is the separator's letters after a plus, joined to any marker the stems already carried: `(+RF)`, or `(FN +RF)` for Festival stems. The plus keeps it apart from a full separation of the same song.

An extension lays real stems along another edit of the song and separates only what they lack, so it is marked as a graft is, `(+RF)` or `(FN +RF)`. One that separated nothing is the real stems cut to another edit and gets no marker of its own.

An assembly is a separation helped by the song's instrumental, acapella or both, so it is marked as a separation with letters for the parts that helped: `(RF IN)`, `(RF AC)`, `(RF AC IN)`. The mix has no letters, being what a plain separation starts from. Never single letters for the parts, since `A` and `I` side by side read as AI.

## What goes where
`README.md` is what a user needs to get in and pointed the right way, nothing more. It keeps the runnable example commands, including the Fortnite Festival ones, because trying the tool once is part of getting started. It does not carry the depth.

`docs/` holds one file per source or format, and those files own their subject. Someone may install bejeweled only to turn Engine DJ stems into NI stems and never touch Fortnite Festival, so a doc should stand on its own rather than assume the reader came through another one.

Technical detail is welcome in `docs/`, more so than in the README. Format internals, atom layouts and how a thing works belong there.

That is mechanism, not evidence, and the distinction matters. How the count-in is found is mechanism and can be documented. The click durations and decibel thresholds that prove the method works are evidence, and stay out under the rule below.

## Documentation voice
The house style is set by `docs/festival.md`, the same as pink diamond's, pcmusic's and Supercut's. Match it. That file was produced by editing longer, more discursive drafts down, so the clearest way to describe the style is by what the editing removed.

**Be short.** Roughly half the length of a first draft. State what the tool does and, if it is not obvious, why. Then stop.

> bejeweled writes the BPM and key itself because FFmpeg's MP4 muxer silently drops them.

That sentence replaced a paragraph naming the atoms, the tagging library, and the DJ software that reads them. The reason survived because it is load-bearing; the detail did not, because a reader acting on this does not need it.

**Cut the evidence, keep the consequence.** The test is whether it changes what the reader does. Measurements, worked examples and the reasoning that justifies a decision come out. A caveat that would change someone's choice stays in, even when it is unflattering: a user who writes a codec Traktor cannot open blames bejeweled, not Traktor, so that warning earns its place.

The count-in section documents that the count-in varies per track and is removed by default. It does not reproduce the click durations or the decibel thresholds that establish it, even though those are what make the feature trustworthy.

**Name the tool as the subject.** "bejeweled uses...", "bejeweled writes...". Prefer that to passive voice or an abstract subject.

**Address the reader directly** for anything they do: "you must source it yourself", "Point `BEJEWELED_KEYS` at your copy", "Pass `--keep-countin`". This applies where a doc asks something of the reader. A format reference is mostly descriptive and will barely use it, which is fine, do not manufacture instructions to satisfy the rule.

**Use a table for any fixed set a reader might look up**, not just field mappings. Track order, supported codecs and metadata fields are all tables. Prose gets trimmed; tables do not. The metadata table survived editing untouched while the prose around it was halved.

### Mechanics
- No hard wrapping. One long line per paragraph, however wide it runs.
- No blank line between a heading and the text under it.
- Commas where a dash would be tempting. No em-dashes.
- No bold or italics in prose. Emphasis comes from sentence structure.
- Headings are short noun phrases: "Metadata", "Count-in", "Fortnite Festival".

### Common corrections
Drafts written without this file in mind tend to need the same fixes: they run about twice the necessary length, wrap lines, lean on em-dashes for asides, and explain the reasoning behind a decision where stating the decision would do.

Once a doc has been rewritten to this style, it is right where it contradicts this file, and this file should be updated.

## Code
Sources produce a `StemSet`; writers render one. Neither knows about the other, so a new source slots in without touching the rest.

```
sources/           StemSet            writers/
  festival.py  ->  title, stems,  ->    ni_stem.py      .stem.mp4
  local.py         master, tags         engine_stem.py  .stems
  separate.py                           (or no writer: --format files)
  combine.py
```

The two axes are deliberately asymmetric. Sources keep multiplying, and each arrives with its own arguments, so each gets its own subcommand. Outputs do not multiply: NI stems, NI stems added to an Engine DJ library, or the raw stems with no container. That is the whole list, which is why a flag suffices. Do not add an output format without asking.

`combine.py` is the one source that reads other sources: it takes a `StemSet` from one version of a song and audio from another, and returns a new set, or runs `separate` over a song's instrumental and what its acapella leaves of the mix. It uses `pcmusic.align` and numpy to line versions up to the sample.

`engine` is the one output that is not a file on its own. Engine's stems are a sidecar to a track in a library, so `engine.py` owns the library and its database while `writers/engine_stem.py` only makes the audio, and `jobs.py` puts the two together.

`analyze` is neither a source nor a writer. It works on a stem file already written, of any origin, and only rewrites its tags, delegating beat grids (`pcmusic.tracking`, `pcmusic.gridfit`), Apple Music lyrics and sections (`pcmusic.lyrics`, `pcmusic.sections`), audio structure fallback (`pcmusic.structure`), Serato and MP4 tags (`pcmusic.serato`, `pcmusic.mp4tags`), and Mixxx library writes (`pcmusic.mixxx`, configured through `mixxx.py`) to `pcmusic`. Beat This uses the `grid` extra and PhaseIt uses the `phaseit` extra on Python 3.12. Both bring torch, which allin1 also uses. Import them only when needed.

`detect` is also read-only and sits beside `analyze` in `jobs.py`: it dispatches stem files, loose pairs, muxed stream pairs and standalone stems to `pcmusic.provenance` without modifying input files, shared by the CLI and the MCP server.

Generic audio, tag, stem and analysis primitives live in `pcmusic` rather than being duplicated here: `pcmusic` supplies the `StemSet` model (`pcmusic.stems`), multitrack folder parsing (`pcmusic.multitrack`), NI manifest reading (`pcmusic.stemfile`), title markers (`pcmusic.markers`), separation detection (`pcmusic.provenance`), and audio/FFmpeg primitives (`pcmusic.audio`, `pcmusic.ffmpeg`). bejeweled depends on `pcmusic` from GitHub in `pyproject.toml`; for local co-development across both repos, use `uv add --editable ../pcmusic_libs`.

Beats count from 0 and bars from 1, the same as pcmusic. Beat 0 is the first downbeat and starts bar 1, the pickup before it is bar 0, and both may be fractional.

`jobs.py` runs a source through to a written file. The command line and the MCP server both call it, so neither carries its own copy of the pipeline, and a setting resolves the same way from either.

A set may hold more stems than an output format accepts, so folding happens at write time and the source stays faithful to what it actually received.

Python, managed with uv. Tests run with `uv run pytest`. FFmpeg is required for the audio tests; they skip without it.

Code comments are the place for the reasoning the docs leave out. Explain why something is done a particular way, especially where the obvious approach fails, and cite the measurement or the specific track that proves it.

## Commits
The user commits their own work. Leave changes in the working tree and suggest the `git add` and `git commit` commands.

Commit messages, when suggested, are short and plain: a subject line in the imperative, then a sentence or two on why, only when the why is not obvious from the diff. No essays, and no restating the diff as a list of touched files.
