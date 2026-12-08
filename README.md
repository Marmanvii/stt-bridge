# STT Bridge

A 4.4 MB menu-bar app that runs a local speech model and serves it as a
**Deepgram-compatible** and/or **OpenAI-compatible** HTTP API. Any
[`mlx-audio`](https://github.com/Neywa-Labs/mlx-audio) checkpoint works, chosen
from a registry or pasted as a Hugging Face repo id, link, or local path.

The model occupies memory only while it is transcribing: it loads on the first
request (or when a warm trigger fires) and is released after an idle timeout.
Measured on an M3 with Cohere Transcribe 2.0: **4.4 GB while working, 47 MB when
idle.**

![Settings window](assets/screenshot.png)

## Install

```bash
git clone https://github.com/Marmanvii/stt-bridge
cd stt-bridge
./scripts/make-app.sh          # release build + macOS .app bundle
open "dist/STT Bridge.app"
```

Requires Rust 1.80+, [`uv`](https://docs.astral.sh/uv/) (or `python3`), and Apple
silicon. First launch creates a venv in `~/Library/Application Support/STTBridge/`,
installs `mlx-audio`, and downloads the selected checkpoint.

## Use it

Copy the base URL from the window (`http://127.0.0.1:8477/v1`) and point any
client at it. Any non-empty API key is accepted; the server binds loopback only.

| Route | Shape | Client |
| --- | --- | --- |
| `POST /v1/listen` | Deepgram prerecorded, multichannel aware | Anarlog's custom provider |
| `POST /v1/audio/transcriptions` | OpenAI audio transcriptions (`text`/`json`/`verbose_json`) | OpenAI SDK, `whisper-1` clients |
| `GET /health` | model, loaded, idle, apis, warm, capabilities | - |
| `GET /v1/models` | active model id | - |

Either flavor can be switched off in the window; disabled routes answer `404`
with the list of flavors that are enabled. Responses carry
`x-stt-bridge-notes` explaining anything that was approximated (for example
interpolated word timings).

Anarlog: Settings → Transcription → provider with a custom base URL → paste the
URL. Live captions still need a streaming provider; this bridge is batch only.

## Menu

| Item | What it does |
| --- | --- |
| Status line | Running / weights released / error |
| Open settings | Shows the settings window |
| Copy endpoint | Puts the base URL on the clipboard |
| Restart bridge | Restarts the Python sidecar |
| Quit | Stops the sidecar and exits |

Closing the window hides it; the app keeps serving.

## Models

`assets/models.json` is the bundled registry; a `models.json` next to the config
can add entries or override bundled ones by `id`. The dropdown groups by family
and shows size, tags and a note. Anything not in the registry is still accepted —
it is marked unverified and probed when it loads.

| Model | Memory | Notes |
| --- | --- | --- |
| `CohereLabs/cohere-transcribe-2.0` | 4.4 GB | best accuracy, 14 languages, native word timings, verbatim/clean |
| `CohereLabs/cohere-transcribe-2.0-nano` | ~1 GB | ~4× faster, more insertions on hard audio |
| `mlx-community/Qwen3-ASR-1.7B-8bit` | ~2 GB | strong multilingual, supports `hotwords` |
| `mlx-community/parakeet-tdt-0.6b-v3` | ~1.2 GB | 25 European languages, auto detection, no timings |
| `mlx-community/whisper-large-v3-turbo-asr-fp16` | ~1.6 GB | wide coverage, slower |

### Capabilities are probed, not assumed

The bridge inspects `model.generate` at load time and passes only parameters the
checkpoint declares. `/health` reports the result and the window prints
`detected: language · transcript mode · word timings · hotwords`. When a model has
no word timings, words are spread across its segments (or the whole file)
proportionally so both APIs still return timings, flagged in the notes header.

## Configuration

`~/Library/Application Support/STTBridge/config.json` (Linux:
`~/.local/share/stt-bridge/`).

```json
{
  "model": "CohereLabs/cohere-transcribe-2.0",
  "port": 8477,
  "idle_secs": 300,
  "transcript_mode": "clean",
  "language": "",
  "api": { "deepgram": true, "openai": true },
  "warm": {
    "mode": "sqlite",
    "target": "~/Library/Application Support/hyprnote/app.db",
    "query": "SELECT 1 FROM sessions WHERE deleted_at IS NULL AND kind='meeting' AND started_at <> '' AND ended_at = ''"
  },
  "start_on_launch": true
}
```

`warm.mode` decides when the model is loaded ahead of the first request:

| Mode | Meaning |
| --- | --- |
| `none` | only on demand |
| `process` | while any of the comma-separated app names in `target` is running |
| `sqlite` | while `query` (optional) matches in `target`; without a query, while the database file was written to in the last 15 s |

Anarlog is detected automatically and used as the default; edit or clear it
in the window.

Configs from the previous name (`cohere-stt-tray`) are migrated on load:
`anarlog_db`/`prewarm` become the `warm` block and `force_language` becomes
`language`. The support directory is renamed in place, so the venv and model
downloads survive.

## Development

```bash
cargo test                 # config migration, validation, registry, model ids
./scripts/smoke.sh         # both flavors against a running bridge
./scripts/smoke.sh http://127.0.0.1:8477 assets/sample-stereo.wav
```

`assets/sample-stereo.wav` is Spanish on the left channel and English on the
right, so the smoke test also proves per-channel separation.

## Linux

The code is portable: `eframe`/egui for the window and `tray-icon` over
StatusNotifier for the tray (no GTK build dependency). Linux builds are
**untested**; there is no menu-bar menu, so clicking the icon opens the window and
Quit lives there. Build with `cargo build --release` (needs libxkbcommon,
libwayland and libx11 dev packages).

## Troubleshooting

- **"address already in use"** in `~/Library/Application Support/STTBridge/bridge.log`
  — another process owns the port: `lsof -ti tcp:8477 | xargs kill -9`, or change
  the port in the window.
- **Error: setup failed** — run `cargo run --release` once to watch the dependency
  install output.
- The Python sidecar exits by itself if the app disappears, and it sweeps stale
  audio files from `$TMPDIR` at startup.

## License

MIT
