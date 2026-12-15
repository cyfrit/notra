<div align="center">

# Notra

**Expressive, multi-instrument automatic music transcription.**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Notra%201-FFD21E.svg)](https://huggingface.co/cyfrit/notra-1)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Weights License](https://img.shields.io/badge/Weights-Notra%201.0-purple.svg)](MODEL_LICENSE.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)

</div>

---

**Notra** is an automatic music transcription model for polyphonic, multi-instrument audio. It runs locally in PyTorch on CUDA, Apple Silicon (MPS), and CPU, with automatic weight downloading from Hugging Face.

## Models

| Model | Alias | Parameters | Footprint (BF16) | Weights |
|---|---|---:|---:|---|
| **Notra 1** | `notra-1` | 556M | ~1.1 GB | [cyfrit/notra-1](https://huggingface.co/cyfrit/notra-1) |

## Quickstart

### Install

```bash
pip install git+https://github.com/cyfrit/notra.git
```

*(Non-WAV/FLAC formats such as `.mp3` and `.m4a` require `ffmpeg` on `PATH`.)*

### CLI

Weights are downloaded and cached automatically on first run:

```bash
notra transcribe song.mp3 -o ./out -f midi,mpe,json
```

### Python

```python
from notra import NotraTranscriber, export_result

model = NotraTranscriber.from_pretrained("notra-1", device="auto")
result = model.transcribe("song.mp3")

export_result(result, "./out/song", formats=("midi", "mpe", "json"), split_tracks=True)
```

For full CLI options, output format details, and examples, see [Usage Guide](docs/USAGE.md) and [Output Formats](docs/OUTPUT_FORMATS.md).

## License

- **Code:** [MIT License](LICENSE)
- **Model Weights:** [Notra Model Weights License v1.0](MODEL_LICENSE.md)
