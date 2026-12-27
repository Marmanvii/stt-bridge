# Third-Party Notices

STT Bridge is licensed under GPL-3.0-or-later (see `LICENSE`). It includes or
links the following third-party components:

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
