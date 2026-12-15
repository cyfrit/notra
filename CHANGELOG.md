# Changelog

## 0.1.0 (2026-12)

- Initial release of **Notra** (source code under MIT `LICENSE`; pre-trained model weights governed by `MODEL_LICENSE.md` v1.0).
- Standalone PyTorch inference on CUDA, Apple Silicon (MPS), and CPU with `safetensors` checkpoint loading and optional `torch.compile` acceleration.
- Full-song transcription pipeline with song-level loudness normalization, adaptive dense-passage handling, high-accuracy Best-of-N mode, cross-window track alignment, and configurable symbolic post-processing.
- Multi-format exporters: Standard MIDI 1.0 (multi-track & `--split-tracks`), True MPE MIDI (dynamic per-note channel allocation & split per-track MPE), lossless JSON (export + offline `notra convert`), tabular CSV, and zero-dependency stereo WAV preview (`--preview-wav`).
- CLI (`notra transcribe`, `convert`, `inspect`, `models`, `formats`, `doctor`) and optional Hugging Face Hub model resolution.
