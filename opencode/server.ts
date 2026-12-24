// opencode plugin: a `stem` tool that lets a model list and listen to the stems of a .stem.mp4.
//
// A stem file is an MP4, so read sends it whole and models hear only track 0, the mixdown.
// This tool pulls single tracks out with FFmpeg and returns each as its own audio part.

import type { Plugin } from "@opencode/plugin"
import { spawn } from "node:child_process"
import { existsSync } from "node:fs"
import { mkdtemp, readFile, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import path from "node:path"

// Copy supported codecs where possible. Audio is billed per second, not per byte.
//
// Gemini gets the stem copied as written where it accepts the codec, otherwise re-encoded to
// FLAC, which loses nothing: it takes no ALAC or raw PCM in an MP4. AAC stays in an MP4 rather
// than going out as a bare ADTS stream, because the encoder's first 1024 samples are priming
// that only the MP4's edit list marks for skipping, and ADTS put every timestamp 23 ms late.
//
// OpenAI Responses accepts M4A and Ogg but not FLAC, so Astra gets WAV for the other codecs.
// https://developers.openai.com/api/docs/guides/audio-understanding
//
// Other models get FLAC, about four times the size. MiMo over the Chat API heard MP3,
// WAV and FLAC, ignored an M4A and rejected ADTS, so FLAC is the one lossless choice there.
const AAC = { args: ["-c:a", "copy", "-f", "mp4"], mime: "audio/mp4", extension: "m4a" }
const OPUS = { args: ["-c:a", "copy", "-f", "ogg"], mime: "audio/ogg", extension: "ogg" }
const FLAC = { args: ["-c:a", "copy", "-f", "flac"], mime: "audio/flac", extension: "flac" }
const WAV = { args: ["-c:a", "pcm_s16le", "-f", "wav"], mime: "audio/wav", extension: "wav" }
const LOSSLESS = { args: ["-c:a", "flac", "-f", "flac"], mime: "audio/flac", extension: "flac" }

export default {
  id: "bejeweled.stem",
  async setup(context) {
    await context.tool.transform((editor) =>
      editor.add({
        name: "stem",
        description: [
          "List or listen to the stems of a Native Instruments stem file (.stem.mp4). Use this instead of read for stem files: read only gives the mixdown.",
          "Call with just `path` first to get the stem names, which differ between files (Drums, Bass, Other, Vocals is common, but a file may have Bass & Synths or Sax).",
          "Then pass `stems` with the names to hear, or `mix` for the full mixdown. Each comes back as its own audio part.",
          "Use `start` and `duration` (seconds) to hear one section, which costs far less than a whole song.",
        ].join(" "),
        input: {
          type: "object",
          properties: {
            path: { type: "string", description: "Path to the .stem.mp4" },
            stems: {
              type: "array",
              items: { type: "string" },
              description: "Stem names as listed, `mix` for track 0, or track numbers. Omit to list the stems.",
            },
            start: { type: "number", minimum: 0, description: "Seconds into the song to start from" },
            duration: { type: "number", exclusiveMinimum: 0, description: "Seconds of audio to return" },
          },
          required: ["path"],
          additionalProperties: false,
        },
        options: { codemode: false },
        async execute(input: { path: string; stems?: string[]; start?: number; duration?: number }, call) {
          const file = path.resolve(context.location.directory, input.path)
          const info = await readTracks(file)
          if (!input.stems?.length) return { content: listing(file, info) }

          const chosen = input.stems.map((wanted) => pick(info, wanted))
          const session = await context.session.get({ sessionID: call.sessionID })
          const parts = await Promise.all(
            chosen.map(async (track) => {
              const output = stemOutput(session.model?.id ?? "", track.codec, input)
              const audio = await extract(file, track.index, output.args, input, call.signal)
              return [
                { type: "text" as const, text: `${track.name} (track ${track.index})${span(input)}` },
                {
                  type: "file" as const,
                  uri: `data:${output.mime};base64,${audio.toString("base64")}`,
                  mime: output.mime,
                  name: `${path.basename(file, ".stem.mp4")} - ${track.name}.${output.extension}`,
                },
              ]
            }),
          )
          return { content: parts.flat() }
        },
      }),
    )
  },
} satisfies Plugin.Plugin

type Track = { index: number; name: string; codec: string; color?: string }

async function readTracks(file: string) {
  const bytes = new Uint8Array(await readFile(file))
  const probe = await run([ffprobe(), "-v", "error", "-select_streams", "a", "-show_entries", "stream=index,codec_name:format=duration", "-of", "json", file])
  const info = JSON.parse(probe.toString()) as { streams: { codec_name: string }[]; format: { duration?: string } }
  const stems = stemAtom(bytes)?.stems ?? []
  const tracks: Track[] = info.streams.map((stream, index) =>
    index === 0
      ? { index, name: "Mix", codec: stream.codec_name }
      : { index, name: stems[index - 1]?.name ?? `Track ${index}`, codec: stream.codec_name, color: stems[index - 1]?.color },
  )
  return { tracks, duration: Number(info.format.duration ?? 0) }
}

function listing(file: string, info: Awaited<ReturnType<typeof readTracks>>) {
  return [
    `${path.basename(file)}, ${clock(info.duration)}, ${info.tracks.length - 1} stems:`,
    ...info.tracks.map((track) => `${track.index}  ${track.name}${track.color ? `  ${track.color}` : ""}`),
  ].join("\n")
}

function pick(info: Awaited<ReturnType<typeof readTracks>>, wanted: string) {
  const key = wanted.trim().toLowerCase()
  const found = info.tracks.find(
    (track) => track.name.toLowerCase() === key || String(track.index) === key || (track.index === 0 && key === "master"),
  )
  if (found) return found
  throw new Error(`No stem "${wanted}". This file has: ${info.tracks.map((track) => track.name).join(", ")}`)
}

function stemOutput(model: string, codec: string, input: { start?: number; duration?: number }) {
  const astra = /(?:^|\/)gpt-6\.3-astra(?:-|$)/.test(model)
  if (!astra && !model.startsWith("gemini")) return LOSSLESS
  if (codec === "aac") return AAC
  if (codec === "opus") return OPUS
  if (astra) return WAV

  // Copying a FLAC slice keeps whole frames and the original STREAMINFO duration. A 1 s
  // cut at 0.25 s in a 48 kHz stem decoded to 1.106 s. Re-encoding FLAC is lossless.
  if (codec === "flac" && !input.start && input.duration === undefined) return FLAC
  return LOSSLESS
}

async function extract(
  file: string,
  index: number,
  args: string[],
  input: { start?: number; duration?: number },
  signal: AbortSignal,
) {
  // The MP4 muxer writes its index, edit list included, after the audio, which a pipe cannot
  // seek back to, so every stem goes through a scratch file.
  const directory = await mkdtemp(path.join(tmpdir(), "bejeweled-stem-"))
  const out = path.join(directory, "stem")
  try {
    await run(
      [
        ffmpeg(),
        "-v", "error",
        // Seeking before -i jumps straight to the section instead of decoding up to it.
        ...(input.start ? ["-ss", String(input.start)] : []),
        ...(input.duration ? ["-t", String(input.duration)] : []),
        "-i", file,
        "-map", `0:a:${index}`,
        ...args,
        out,
      ],
      signal,
    )
    return await readFile(out)
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
}

// moov/udta/stem holds NI's JSON naming and colouring tracks 1-4, the same atom writers/ni_stem.py reads.
function stemAtom(bytes: Uint8Array) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const find = (start: number, end: number, type: string): [number, number] | undefined => {
    for (let at = start; at + 8 <= end; ) {
      const size32 = view.getUint32(at)
      const header = size32 === 1 ? 16 : 8
      const size = size32 === 1 ? Number(view.getBigUint64(at + 8)) : size32 === 0 ? end - at : size32
      if (size < header) return undefined
      if (String.fromCharCode(...bytes.subarray(at + 4, at + 8)) === type) return [at + header, at + size]
      at += size
    }
  }
  const moov = find(0, bytes.length, "moov")
  const udta = moov && find(moov[0], moov[1], "udta")
  const stem = udta && find(udta[0], udta[1], "stem")
  if (!stem) return undefined
  return JSON.parse(new TextDecoder().decode(bytes.subarray(stem[0], stem[1]))) as {
    stems?: { name?: string; color?: string }[]
  }
}

function span(input: { start?: number; duration?: number }) {
  if (input.start === undefined && input.duration === undefined) return ""
  const from = input.start ?? 0
  return `, ${clock(from)}${input.duration ? `-${clock(from + input.duration)}` : " on"}`
}

function clock(seconds: number) {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`
}

// Same lookup as ffmpeg.py: BEJEWELED_FFMPEG, then PATH, with ffprobe beside whichever FFmpeg won.
// Node APIs throughout, since the desktop app may run opencode's server on Node rather than Bun.
function ffmpeg() {
  const found = process.env.BEJEWELED_FFMPEG || which("ffmpeg")
  if (found) return found
  throw new Error("FFmpeg not found. Install it or set BEJEWELED_FFMPEG to its path.")
}

function ffprobe() {
  const sibling = path.join(path.dirname(ffmpeg()), "ffprobe")
  return existsSync(sibling) ? sibling : (which("ffprobe") ?? "ffprobe")
}

function which(name: string) {
  return (process.env.PATH ?? "")
    .split(path.delimiter)
    .map((directory) => path.join(directory, name))
    .find((candidate) => existsSync(candidate))
}

function run(command: string[], signal?: AbortSignal) {
  return new Promise<Buffer>((resolve, reject) => {
    const child = spawn(command[0], command.slice(1), { signal })
    const stdout: Buffer[] = []
    const stderr: Buffer[] = []
    child.stdout.on("data", (chunk: Buffer) => stdout.push(chunk))
    child.stderr.on("data", (chunk: Buffer) => stderr.push(chunk))
    child.on("error", reject)
    child.on("close", (code) => {
      if (code === 0) return resolve(Buffer.concat(stdout))
      const message = Buffer.concat(stderr).toString().trim() || `exit ${code}`
      reject(new Error(`${path.basename(command[0])} failed: ${message}`))
    })
  })
}
