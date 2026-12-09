# STT Bridge

Menu-bar app that runs a local speech model and serves it over HTTP as a
Deepgram-compatible and/or OpenAI-compatible API. Models come from
[`mlx-audio`](https://github.com/Neywa-Labs/mlx-audio): pick one from the registry
or paste a Hugging Face repo id, a model URL, or a local path.

Weights load on the first request and are released after `idle_secs` (300 by
default). A warm mode can load them earlier.

![Settings window](assets/screenshot.png)

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/Marmanvii/stt-bridge/main/install.sh | sh
```

Puts `STT Bridge.app` in `/Applications` on macOS and `stt-bridge` in
`~/.local/bin` on Linux. Append `-s -- --version v0.1.5 --launch` to pin a release
or start it.

Homebrew instead:

```bash
brew trust marmanvii/tap          # one-time, Homebrew 7
brew install --cask marmanvii/tap/stt-bridge
```

The bundle is ad-hoc signed, not notarised, so a download that did not come
through `curl` needs its quarantine flag cleared once:

```bash
xattr -dr com.apple.quarantine "/Applications/STT-Bridge.app"
```

From source:

```bash
git clone https://github.com/Marmanvii/stt-bridge
cd stt-bridge
./scripts/make-app.sh        # macOS bundle; on Linux cargo build --release
```

Needs Rust stable, [`uv`](https://docs.astral.sh/uv/) or `python3`. The first
launch creates a virtualenv in `~/Library/Application Support/STTBridge/`,
installs `mlx-audio`, and downloads the selected checkpoint.

## Using it

The window shows the base URL, `http://127.0.0.1:8477/v1`. The client must allow
a custom endpoint. Requests are unauthenticated and the server listens on
loopback only. Parameters not listed below are ignored.

| Route | Shape |
| --- | --- |
| `POST /v1/listen` | Deepgram prerecorded; splits stereo input per channel; reads `language`, `detect_language`, `filler_words`, `keywords`/`hotwords`/`keyterm` |
| `POST /v1/audio/transcriptions` | OpenAI; reads `file`, `language`, `response_format`, `transcript_mode`, `prompt`/`hotwords` |
| `GET /health` | model, loaded state, idle time, enabled APIs, warm mode, detected capabilities |
| `GET /v1/models` | active model id |

`response_format=json` returns `{"text": ...}`. `verbose_json` and any unknown
value return `text`, `segments`, `words` and `language`. `text` returns plain
text.

Either API can be switched off in the window; a disabled route returns 404 and
lists the ones still enabled. Responses carry an `x-stt-bridge-notes` header when
something was approximated or ignored, such as interpolated word timings or a
model without vocabulary bias.

Requests are batch: streaming is not implemented. The sidecar exits with the app
and deletes leftover `stt-bridge-*` files from `$TMPDIR` on startup.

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
entries by family. Model ids outside the registry are accepted and shown as
`Custom`; capabilities are read when the model loads.

| Model | Parameters | Notes |
| --- | --- | --- |
| `CohereLabs/cohere-transcribe-2.0` | 2.1B | 14 languages, word timings, verbatim or clean output |
| `CohereLabs/cohere-transcribe-2.0-nano` | 450M | same features, faster, weaker on difficult audio |
| `mlx-community/Qwen3-ASR-1.7B-8bit` | 1.7B, 8-bit | multilingual, accepts vocabulary hints |
| `mlx-community/Qwen3-ASR-0.6B-8bit` | 0.6B, 8-bit | same, smaller |
| `mlx-community/parakeet-tdt-0.6b-v3` | 0.6B | 25 European languages, detects language, no word timings |
| `mlx-community/whisper-large-v3-turbo-asr-fp16` | 809M | wide coverage, slower |

## Model parameters

Model families take different arguments. The bridge inspects the `generate()`
signature of the loaded model and passes only the parameters it declares.
`/health` and the window's `detected:` line show which of `language`,
`transcript_mode`, `word_timestamps` and `hotwords` the model accepts. Parameters
a model lacks are logged and reported in the notes header.

When a model returns no word timings, words are spread across its segments, or
across the file when it returns none, in proportion to their length. The notes
header says so.

The OpenAI route has no notion of channels: a stereo upload is transcribed from
channel 0 and the rest is discarded. The notes header reports that. The Deepgram
route splits the input and transcribes each channel.

## Configuration

`~/Library/Application Support/STTBridge/config.json` on macOS,
`~/.local/share/STTBridge/config.json` on Linux (or under `$XDG_DATA_HOME`).

```json
{
  "model": "CohereLabs/cohere-transcribe-2.0",
  "port": 8477,
  "idle_secs": 300,
  "transcript_mode": "clean",
  "language": "",
  "api": { "deepgram": true, "openai": true },
  "warm": { "mode": "none", "target": "", "query": "" },
  "start_on_launch": true
}
```

`warm.mode` decides whether the model is loaded before the first request:

| Mode | Meaning |
| --- | --- |
| `none` | load on demand only |
| `process` | load while any app named in `target` (comma separated) is running |
| `sqlite` | load while `query` matches in `target`; with no query, while the database file or its `-wal` was written in the last 15 seconds |

With Anarlog installed, choosing `sqlite` fills in its database path and the
query above. Both fields can be edited or cleared. macOS asks once for permission
to read that database; if you deny it, the model simply loads on demand.

Configs written by the previous name of this project (`cohere-stt-tray`) are
migrated on load: `anarlog_db` and `prewarm` become the `warm` block, and
`force_language` becomes `language`. The old `CohereSTT` support directory is
renamed to `STTBridge`, keeping the venv and downloaded weights.

## Development

```bash
cargo test                 # config migration, validation, registry, model ids
cargo clippy --all-targets -- -D warnings
./scripts/smoke.sh         # both APIs against a running bridge
```

`install.sh` is the one-liner from [Install](#install): `sh -n install.sh` is the
only check it gets, since it installs over the running app. Try it with
`DEST_DIR=/tmp/try ./install.sh --version v0.1.5` to keep the real install intact.

`scripts/update-tap.sh` refreshes the Homebrew cask from a published release.

`.github/workflows/ci.yml` runs clippy and tests on Linux, then builds both
targets. `.github/workflows/release.yml` publishes the archives on a `v*` tag:
macOS on `macos-latest` (an arm64 image) and Linux on `ubuntu-24.04`. The pinned
`macos-14` label is not provisioned for this account, which is why the moving
label is used.

`assets/sample-stereo.wav` holds Spanish on the left channel and English on the
right, so the smoke test also covers channel separation.

## Linux

The UI is `eframe`/egui and the tray is `tray-icon` over StatusNotifier, so there
is no GTK dependency. Inference uses MLX's CUDA backend (`mlx[cuda12]`, `mlx[cuda13]` on driver 580+) when
`nvidia-smi` reports a supported GPU: SM 7.5 or newer and driver 550.54.14 or newer.
Without one it falls back to `mlx[cpu]`, which is several times slower. `GET /health`
reports the device in use. `STT_BRIDGE_MLX` overrides the choice, for example
`STT_BRIDGE_MLX='mlx[cuda12]'`.

Linux builds are smoke-tested, not used for real meetings. There is no
menu bar there:
clicking the icon opens the window, and Quit is in it. Build with
`cargo build --release` after installing the libxkbcommon, libwayland and libx11
development packages.

## Uninstall

Nothing is installed at the OS level: no launch agent, no login item, no privileged
helper, so quitting the app from the tray stops everything it runs.

Homebrew:

```bash
brew uninstall --cask marmanvii/tap/stt-bridge          # the app bundle
brew uninstall --cask --zap marmanvii/tap/stt-bridge    # and the support folder
brew untap marmanvii/tap                                # optional
```

`--zap` has to run in the same command as the uninstall.

Installed with `install.sh`:

```bash
osascript -e 'quit app "STT Bridge"'
rm -rf "/Applications/STT-Bridge.app" \
       "$HOME/Library/Application Support/STTBridge"
```

The support folder holds `config.json`, `bridge.py`, `bridge.log` and the venv (about
500 MB). Model weights are not there: they sit in the shared Hugging Face cache, which
other tools also use, so remove only the entries this app downloaded:

```bash
du -sh ~/.cache/huggingface/hub/models--* | sort -h | tail -n 20
rm -rf ~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0 \
       ~/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0-nano
```

About 4 GB for the 2.1B checkpoint and 1 GB for nano.

Linux:

```bash
pkill -f "bin/stt-bridge"
rm -f ~/.local/bin/stt-bridge
rm -rf "${XDG_DATA_HOME:-$HOME/.local/share}/STTBridge"
```

Also remove the custom provider in Anarlog, otherwise it keeps pointing at a port
nothing is listening on.

## Troubleshooting

- `address already in use` in `~/Library/Application Support/STTBridge/bridge.log`
  means another process owns the port. `lsof -ti tcp:8477 | xargs kill -9`, or
  change the port in the window.
- `setup failed` during the first run: start with `cargo run --release` to watch
  the dependency install.
- macOS asks for access to another app's data only in `sqlite` warm mode, and for
  the local network only if something outside loopback ever connects. Denying
  either leaves the bridge working.

## License

MIT
