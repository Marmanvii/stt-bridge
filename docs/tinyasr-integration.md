# TinyASR engine backend

Status: implemented as an in-process native backend.

## Goal

TinyASR is an optional lightweight local transcription backend in STT Bridge.
It is selected per model from `assets/models.json` with `backend: "tinyasr"`,
and exposes the existing loopback HTTP contract so Tenca and standalone clients
do not need a new protocol.

## Shape

```
Tenca / any HTTP client
    |
    v
STT Bridge supervisor (127.0.0.1:<port>)
    |
    +-- backend "" (default): Python bridge.py -> MLX or faster-whisper
    +-- backend "llama.cpp": Tenca's llama.cpp path
    +-- backend "tinyasr": in-process TinyASR server -> tinyasr Rust crate
```

The TinyASR crate is vendored under `vendor/tinyasr/` and linked into
`stt-bridge`; there is no separate `tinyasr-sidecar` executable. A supervisor worker either spawns the Python
bridge or starts the native server on the same loopback port. TinyASR runs on
its own server thread, loads the selected pack lazily, and releases it after
`idle_secs`. Existing Python engines are unchanged.

## Routes

| Route | Behaviour |
| --- | --- |
| `GET /health` | Same fields as `bridge.py`, with `backend: "tinyasr"`, `device: "cpu"`. Capabilities report language and word timestamps, but no transcript mode or hotwords. |
| `GET /v1/models` | Active model id. |
| `POST /v1/listen` | Deepgram-shaped; splits stereo channels, returns `results.channels`, notes in `x-stt-bridge-notes`. |
| `POST /v1/audio/transcriptions` | OpenAI-shaped multipart; channel 0 for stereo; `json`, `verbose_json` and `text`. |
| Streaming | Not implemented. Tenca's utterance-chunked live mode uses the batch route. |

`diarize=true` is accepted without speakers and adds a note. Hotwords and
prompts are reported as ignored. The server accepts 16-bit PCM WAV at 16 kHz,
which is what Tenca sends; other rates or encodings return a clear 400 error.

## Registry and storage

`stt_bridge::config::ModelEntry` has `repo` and `checksums` fields for native
backends. The bundled `tinyasr/en-es-it-pt` entry covers English, Spanish,
Italian and Portuguese and downloads these files from
`TelegramMessenger/TinyASR`:

- `models/en-es-it-pt.tzf.gz`
- `models/silero_vad.onnx.gz`
- `models/tinylid.bin.gz`
- `models/tinypar.tpar.gz`

`download()` streams each file with `ureq`, verifies its SHA-256 checksum,
gunzips it with `flate2`, and atomically installs the runtime file in
`<support dir>/models/tinyasr/`. A TinyASR-only install needs no `uv`, venv or
Python. `is_cached()` and `remove()` are exposed for Tenca's Settings model
list and uninstaller.

## Language selection

TinyASR recognizes one language at a time. A configured or request `language`
wins when the pack contains it. Otherwise `tinylid` detects the language from
the audio restricted to the pack's languages, with the last confident language
used as a fallback for very short or silent clips. Silence, including Tenca's
one-second engine prime, returns HTTP 200 with an empty transcript.

## Limitations

- No speaker diarization for this backend; the existing MLX diarizer remains
  available for models that use it.
- Batch only; no streaming partial sentences yet.
- The bundled pack is `en-es-it-pt`; other packs can be added to the registry or
  a user `models.json` override with the same `backend`/`repo`/`files`
  structure.
- TinyASR's model and `tinylid` weights use more memory than their download
  size suggests; README notes and the model's runtime cost should be checked
  before making it the default.
