# STT Bridge

Menu-bar app that runs a local speech model and serves it over HTTP as a
Deepgram-compatible and/or OpenAI-compatible API. Models come from
[`mlx-audio`](https://github.com/Neywa-Labs/mlx-audio): pick one from the registry
or paste a Hugging Face repo id, a model URL, or a local path.

Weights load when a request arrives and are freed again after an idle timeout, so
the app between jobs is a tray icon and a small Python process, not a resident
model.

![Settings window](assets/screenshot.png)

## Install

```bash
git clone https://github.com/Marmanvii/stt-bridge
cd stt-bridge
./scripts/make-app.sh
open "dist/STT Bridge.app"
```

Needs Rust 1.80+, [`uv`](https://docs.astral.sh/uv/) or `python3`, and Apple
silicon. The first launch creates a virtualenv in
`~/Library/Application Support/STTBridge/`, installs `mlx-audio`, and downloads
the selected checkpoint. Later launches reuse both.

## Using it

The window shows the base URL, `http://127.0.0.1:8477/v1`. Paste it into any
client that takes a custom transcription endpoint. Requests are unauthenticated
and the server listens on loopback only.

| Route | Shape |
| --- | --- |
| `POST /v1/listen` | Deepgram prerecorded; splits stereo input per channel |
| `POST /v1/audio/transcriptions` | OpenAI; accepts `text`, `json`, `verbose_json` |
| `GET /health` | model, loaded state, idle time, enabled APIs, warm mode, detected capabilities |
| `GET /v1/models` | active model id |

Either API can be switched off in the window. A disabled route returns 404 and
lists the ones still enabled. Responses include an `x-stt-bridge-notes` header
when something was approximated. Requests are batch: streaming is not
implemented.

## Menu

| Item | Effect |
| --- | --- |
| Status line | Running, weights released, or an error |
| Open settings | Shows the window |
| Copy endpoint | Copies the base URL |
| Restart bridge | Restarts the Python sidecar |
| Quit | Stops the sidecar and exits |

Closing the window hides it and leaves the server running.

## Models

`assets/models.json` is the bundled registry. A `models.json` file in the support
directory can add entries or override bundled ones by `id`. The dropdown groups
entries by family. Anything outside the registry still works: it is accepted,
marked unverified, and inspected when it loads.

| Model | Parameters | Notes |
| --- | --- | --- |
| `CohereLabs/cohere-transcribe-2.0` | 2.1B | 14 languages, word timings, verbatim or clean output |
| `CohereLabs/cohere-transcribe-2.0-nano` | 450M | same features, faster, weaker on difficult audio |
| `mlx-community/Qwen3-ASR-1.7B-8bit` | 1.7B, 8-bit | multilingual, accepts `hotwords` |
| `mlx-community/parakeet-tdt-0.6b-v3` | 0.6B | 25 European languages, detects language, no word timings |
| `mlx-community/whisper-large-v3-turbo-asr-fp16` | 809M | wide coverage, slower |

## Model parameters

Model families take different arguments. The bridge reads the `generate()`
signature of the loaded model and passes only the parameters it declares;
anything unsupported is logged and reported in `/health`, and the window shows a
`detected:` line once a model is loaded.

When a model returns no word timings, words are spread across its segments (or
across the file when it returns none) in proportion to their length. The
approximation appears in the notes header.

The OpenAI route has no notion of channels. A stereo upload there is transcribed
from channel 0, because some models return nothing when given mixed channels. The
Deepgram route splits channels and transcribes each.

## Configuration

`~/Library/Application Support/STTBridge/config.json` on macOS,
`~/.local/share/stt-bridge/` on Linux.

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

`warm.mode` decides whether the model is loaded before the first request:

| Mode | Meaning |
| --- | --- |
| `none` | load on demand only |
| `process` | load while any app named in `target` (comma separated) is running |
| `sqlite` | load while `query` matches in `target`; with no query, while the database file was written in the last 15 seconds |

If Anarlog is installed, its database and the query above are filled in as the
default. The window lets you change or clear it.

Configs written by the previous name of this project (`cohere-stt-tray`) are
migrated on load: `anarlog_db` and `prewarm` become the `warm` block, and
`force_language` becomes `language`. The support directory is renamed in place, so
the venv and downloaded weights survive.

## Development

```bash
cargo test                 # config migration, validation, registry, model ids
./scripts/smoke.sh         # both APIs against a running bridge
```

`assets/sample-stereo.wav` holds Spanish on the left channel and English on the
right, so the smoke test also covers channel separation.

## Linux

The window uses `eframe`/egui and the tray uses StatusNotifier through
`tray-icon`, so there is no GTK build dependency. Linux builds are untested. There
is no menu bar there: clicking the icon opens the window, and Quit is in it. Build
with `cargo build --release` after installing the libxkbcommon, libwayland and
libx11 development packages.

## Troubleshooting

- `address already in use` in `~/Library/Application Support/STTBridge/bridge.log`
  means another process owns the port. `lsof -ti tcp:8477 | xargs kill -9`, or
  change the port in the window.
- `setup failed` during the first run: start with `cargo run --release` to watch
  the dependency install.
- The sidecar exits when the app does, and removes stale audio files from
  `$TMPDIR` on startup.

## License

MIT
