# opencode plugin
bejeweled ships an opencode plugin in `opencode/` that adds a `stem` tool, so a model can hear single stems of a `.stem.mp4`. opencode's own `read` sends a stem file whole, and a model hears only track 0, the mixdown.

## Setup
Link the folder into opencode's global plugins folder:

```sh
ln -s /path/to/bejeweled/opencode ~/.config/opencode/plugins/bejeweled
```

opencode loads it on its next start. On another machine, add it to the `plugins` list in opencode's config instead, pinned to a commit: `git+https://github.com/Peyton-C/bejeweled.git#<commit>::path:opencode`.

The plugin needs FFmpeg and finds it as bejeweled does, through `BEJEWELED_FFMPEG` or your `PATH`. The model must take audio input, and opencode only sends tool audio to models that declare it.

## Tool
| Input | What |
| --- | --- |
| `path` | The `.stem.mp4`, relative to the session's folder or absolute |
| `stems` | Names as the file gives them, `mix` for track 0, or track numbers. Without it the tool lists the stems |
| `start` | Seconds into the song |
| `duration` | Seconds of audio to return |

Stem names come from the file's `stem` atom, so a model sees Bass & Synths or Sax where a file has them, and a name the file lacks fails with the list it does have. Each stem comes back as its own audio part, labelled with its name.

## Audio
Each stem goes to the model at full quality, in a form that depends on the session's model.

| Model | Stem sent as | Whole stem |
| --- | --- | --- |
| Gemini | AAC, FLAC and Opus copied as written, ALAC and WAV as FLAC | about 7 MB for AAC |
| Any other | FLAC | about 29 MB |

FLAC loses nothing, but four whole stems at once may be more than a model's request limit, so ask other models for a section or fewer stems. A model is billed per second of audio, not per byte, so `start` and `duration` are also the way to keep a call cheap.

Of the audio models on OpenCode Zen and Go, Gemini and MiMo hear stems. MiMo needs a build of opencode that sends audio over the Chat API, which a release does not yet do. Muse accepts the request but does not hear the audio.
