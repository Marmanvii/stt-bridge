# TinyASR engine backend

Status: design sketch, not implemented.

## Goal

Add TinyASR as an optional local transcription backend in STT Bridge. TinyASR runs in its own native sidecar binary, speaks the existing HTTP contract, and is selected per model from `assets/models.json`, so Tenca needs no changes to its transcription protocol for the batch path.

## Why a separate backend

- TinyASR is a Rust library with a C API and INT4 `.tzf.gz` packs, not an MLX or CTranslate2/llama.cpp checkpoint. It does not fit `bridge.py`'s model loaders.
- It is GPL-3.0-or-later, including its weights. STT Bridge and Tenca are GPL-3.0-or-later, so a linked sidecar or Rust dependency is compatible.
- A 30-38 MiB pack and roughly 46 MB RAM make it useful as a lightweight fallback and a fast live path, while the existing engines remain the accuracy option.
- TinyASR has no speaker diarization. Keep the existing diarizer path independent and return `diarize` requests without speaker labels, with a note.

## Shape

```
Tenca / any HTTP client
    |
    v
STT Bridge supervisor (127.0.0.1:<port>)
    |
    +-- backend "" (default): Python bridge.py -> MLX or faster-whisper
    |
    +-- backend "tinyasr": tinyasr-sidecar -> tinyasr library / C API
```

The sidecar is a small Rust binary (new `[[bin]]` target or workspace member) that exposes the same local paths as `bridge.py`:

| Route | Behaviour |
| --- | --- |
| `GET /health` | Same fields as `bridge.py`: `status`, `model`, `loaded`, `idle_secs`, `idle_unload_secs`, `apis`, `warm`, `backend`, `device`, `capabilities`. `backend` is `tinyasr`. |
| `GET /v1/models` | `{"object":"list","data":[{"id":MODEL,"object":"model"}]}` |
| `POST /v1/listen` | Deepgram-shaped stereo split, per-channel transcription, word timestamps, punctuation and language auto-detection. Returns the existing transcription JSON and `x-stt-bridge-notes` header. |
| `POST /v1/audio/transcriptions` | OpenAI-shaped multipart; channel 0 only for stereo, as `bridge.py` does; `json`, `verbose_json` and `text` formats. |
| `WS /v1/listen` (later) | True streaming partials. Not part of the first pass. |

`diarize=true` is accepted but produces no speakers plus the existing "model has no speaker diarization" note. `hotwords` / `prompt` are accepted and reported as ignored unless TinyASR exposes a vocabulary-bias knob. Notes wording should follow `bridge.py` so clients do not need special cases.

## Supervisor and registry

`stt_bridge::config::ModelEntry` already has `backend` and `files`. TinyASR entries use `backend: "tinyasr"`. A registry entry needs, at minimum:

- `id`: a stable name such as `tinyasr/en` or `tinyasr/en-es-it-pt`
- `label`, `family: "TinyASR"`, `size`, `languages`, `tags`, `note`
- `platforms`: `macos`, `linux`, `windows` once each target is tested
- `files`: the pack filename plus shared runtime files (`tinylid.bin.gz`, `tinypar.tpar.gz`, `silero_vad.onnx.gz`) downloaded from `TelegramMessenger/TinyASR`'s `models/` directory

The supervisor (`src/supervisor.rs`) chooses the launch path from the selected entry's `backend`:

- empty backend: current Python venv and `bridge.py` flow
- `tinyasr`: locate the bundled `tinyasr-sidecar` beside the app or in the data directory, download the required files into `<support dir>/models/tinyasr/`, launch with the model path, port, idle timeout and API flags, and reuse the existing stdout/stderr pipe, health polling, idle unload and child cleanup
- a tinyasr-only install does not need `uv`, a venv or Python

Download size is small enough to fetch on selection, and the cache follows the same local-only/offline rule as other models. Load only the pack needed by the requested language when possible; `language=auto` uses `tinylid` first, then loads the matching pack. If a pack covers language groups, list the group in the entry's `languages` field and accept the single language codes from the client.

## Tenca touchpoints

Tenca depends on the `stt-bridge` crate and expects the shared HTTP endpoint at `127.0.0.1:<port>/v1`. It already treats models with `backend == "llama.cpp"` separately and sends every other model through the supervisor.

- Keep tinyasr under the supervisor path so Tenca's `Engine` needs no new branch for lifecycle or status.
- Bundle `tinyasr-sidecar` in Tenca's macOS, Linux and Windows packaging scripts next to the app, and make `bundled_program` find it.
- Tenca's Settings model rows already read the registry; add the new entries and any TinyASR-specific labels or notes there. Do not offer a TinyASR entry on a platform where the sidecar was not bundled.
- Tenca's language menu remains separate. TinyASR gets the meeting language through the existing `language` HTTP parameter; automatic mode can use `tinylid` inside the sidecar.
- Keep the existing diarization path only for engines that support it; TinyASR transcriptions use the existing single-speaker fallback.

## Delivery order

1. **Benchmark spike.** Build the TinyASR example or C API on macOS and Linux (then Windows), transcribe a handful of recorded Tenca Spanish and English meetings, and compare word error rate, proper nouns, latency, CPU and RAM against Cohere Transcribe 2.0 Nano and Parakeet. If accuracy is not acceptable for batch use, stop after evaluating the lightweight mode.
2. **Sidecar and HTTP contract.** Add the sidecar binary with batch routes, WAV parsing, stereo split, timestamp mapping, health, idle unload and `x-stt-bridge-notes`; test against the existing sample WAV and a recorded meeting. Add GPL notices and TinyASR attribution to the sidecar packaging.
3. **Supervisor and registry.** Add backend selection, pack download, launch and status integration, plus fixture tests for entry filtering and command construction. Existing Python engines must keep the same behaviour.
4. **Tenca packaging and UI.** Ship the sidecar with the app, add the registry entries and smoke-test one meeting on each platform. Confirm stdout and stderr logs appear in STT Bridge like the Python bridge logs.
5. **Streaming, only if needed.** Add a session-oriented streaming route (WebSocket or SSE) and Tenca support for partial live lines. Until then, Tenca's utterance-chunked streaming works through `/v1/listen` unchanged.

## Open questions

- Does TinyASR's streaming second pass produce stable word timestamps that map directly onto `Transcription` and `Word`, or does the sidecar need its own timestamp normalisation?
- Which model packs should be registry entries: one per language group, one default multilingual pack, or both?
- Is the `tinyasr` crate published or tagged for reproducible builds, or should STT Bridge pin a git revision and build the C API in its build script?
- Does Windows support the same SIMD build and model format without a separate runtime? Validate before adding `windows` to `platforms`.
- How should the sidecar report the CPU device and quantization in `/health` so Tenca's status string stays useful?
