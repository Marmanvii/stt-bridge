# Third-Party Notices

STT Bridge is licensed under GPL-3.0-or-later (see `LICENSE`). It links or
downloads the following third-party components:

## Rust crates

- [`parakeet-rs`](https://crates.io/crates/parakeet-rs) — MIT OR Apache-2.0
  (Cohere ASR, Parakeet TDT and Sortformer diarization)
- [`whisper-rs`](https://crates.io/crates/whisper-rs) — Unlicense
- [`qwen3-asr`](https://crates.io/crates/qwen3-asr) — MIT
- [`tinyasr`](https://crates.io/crates/tinyasr) — GPL-3.0-or-later (see below)

## Models and weights

| Component | License |
| --- | --- |
| Cohere Transcribe 2.0 / 2.0 Nano weights | Apache-2.0 |
| Parakeet TDT v3 weights | CC-BY-4.0 |
| Nemotron-3 diarization weights | OpenMDW-1.1 |
| Whisper GGML weights | MIT |
| Qwen3-ASR weights | Apache-2.0 |

Model files are downloaded at runtime and are not part of this repository.

## TinyASR

- Project: https://github.com/dkaraush/tinyasr
- Model files: https://huggingface.co/TelegramMessenger/TinyASR
- License: GNU General Public License v3.0 or later (GPL-3.0-or-later), including
  the quantized models in `models/` and the float32 checkpoints in
  `checkpoints/`.
- Models were trained primarily on YODAS v3 (ESPnet, CC BY 3.0). See the
  TinyASR model card and the YODAS v3 dataset card for per-source attribution.
- Voice activity detection uses Silero VAD (MIT):
  https://github.com/snakers4/silero-vad

TinyASR is vendored under `vendor/tinyasr/` from commit
`39021c5372df3d311c9968583c60331e03ab097b`; its license text and provenance
note are in that directory. Model files are downloaded at runtime and are not
part of this repository.
