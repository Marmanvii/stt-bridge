# Cohere STT

A 4.4 MB menu-bar app that runs a local speech-to-text model and exposes it as an
OpenAI/Deepgram-compatible HTTP endpoint. Built for [Anarlog](https://anarlog.so)
(and any other app that accepts a custom transcription URL), with one goal:
**the model must only use memory while you are actually transcribing.**

![Settings window](assets/screenshot.png)

- Menu-bar only — no Dock icon, no terminal window.
- Weights load on demand and are released after an idle timeout, so a running app
  costs ~60 MB instead of several GB. Measured on an M3 with Cohere Transcribe 2.0:
  4.4 GB while working, 47 MB when idle.
- Pick a model from the dropdown or paste any Hugging Face repo id / link / local
  path. The app manages a Python venv and the MLX runtime for you.
- Stereo recordings are transcribed **per channel**, so microphone and system
  audio never get mixed into one stream.

## Install

```bash
git clone https://github.com/Marmanvii/cohere-stt-tray
cd cohere-stt-tray
./scripts/make-app.sh          # release build + macOS .app bundle
open "dist/Cohere STT.app"
```

Requires Rust 1.80+, [`uv`](https://docs.astral.sh/uv/) (or `python3`), and Apple
silicon. On first launch the app creates a venv in
`~/Library/Application Support/CohereSTT/`, installs `mlx-audio`, and downloads
the selected checkpoint — a few minutes once, then instant.

Run it without the bundle (`cargo run --release`) and it will still work; macOS
just shows a Dock icon in that case.

## Use it with Anarlog

1. Open the app (tray icon → **Open settings**), copy the endpoint.
2. Anarlog → **Settings → Transcription** → pick a provider with a custom base
   URL, paste `http://127.0.0.1:8477/v1` as the base URL, and use any non-empty
   API key (the app serves a Deepgram-compatible `POST /v1/listen` and an
   OpenAI-compatible `POST /v1/audio/transcriptions`).
3. Record a meeting, then transcribe it. Live captions still need a streaming
   provider — this bridge is batch only.

## Menu

| Item | What it does |
| --- | --- |
| Status line | Running / weights released / error |
| Open settings | Shows the settings window |
| Copy endpoint | Puts the base URL on the clipboard |
| Restart bridge | Restarts the Python sidecar |
| Quit | Stops the sidecar and exits |

Closing the settings window hides it; the app keeps serving.

## Endpoints

| Route | Shape |
| --- | --- |
| `POST /v1/listen` | Deepgram prerecorded (multichannel aware) |
| `POST /v1/audio/transcriptions` | OpenAI (files + `response_format`) |
| `GET /health` | `{model, loaded, idle_secs, idle_unload_secs}` |
| `GET /v1/models` | Model list |

## Configuration

Stored in `~/Library/Application Support/CohereSTT/config.json` (Linux:
`~/.config/cohere-stt/`).

| Key | Default | Meaning |
| --- | --- | --- |
| `model` | `CohereLabs/cohere-transcribe-2.0` | any `mlx-audio` compatible checkpoint |
| `port` | `8477` | HTTP port |
| `idle_secs` | `300` | seconds without requests before weights are released |
| `transcript_mode` | `clean` | `clean` drops fillers, `verbatim` keeps them |
| `prewarm` | `true` | load the model while Anarlog is recording (reads `anarlog_db`) |
| `anarlog_db` | auto-detected | path to `~/Library/Application Support/hyprnote/app.db` |
| `force_language` | empty | pin a language (`es`, `en`, …) instead of auto-detect |

## Models

Anything `mlx-audio` can load. Tested dropdown presets:

| Model | Size in memory | Notes |
| --- | --- | --- |
| `CohereLabs/cohere-transcribe-2.0` | 4.4 GB | best accuracy, 14 languages, word timestamps |
| `CohereLabs/cohere-transcribe-2.0-nano` | ~1 GB | 4× faster, more insertions on hard audio |
| `mlx-community/Qwen3-ASR-1.7B-8bit` | ~2 GB | strong multilingual, no punctuation |
| `mlx-community/parakeet-tdt-0.6b-v3` | ~1.2 GB | 25 European languages |
| `mlx-community/whisper-large-v3-turbo-asr-fp16` | ~1.6 GB | punctuation, slower |

## Linux

The code is portable: `eframe`/egui for the window, `tray-icon` over
StatusNotifier for the tray (no GTK build dependency when built without the
`libappindicator` feature). Linux builds are **untested** — there is no menu-bar
menu there, so clicking the icon opens the window and Quit lives in it.
Build with:

```bash
cargo build --release      # needs libxkbcommon, libwayland, libx11 dev packages
```

## Troubleshooting

- **"address already in use"** in `~/Library/Application Support/CohereSTT/bridge.log`
  — something else owns the port (often a previous hand-rolled bridge). Stop it
  with `lsof -ti tcp:8477 | xargs kill -9`, or change the port.
- **Error: setup failed** — run the app from a terminal once
  (`cargo run --release`) to see dependency install output.
- The Python sidecar exits on its own if the app disappears, so no orphaned
  models linger.

## License

MIT
