# Notra Usage Guide

## 1. Environment Check

Verify PyTorch, CUDA/MPS/CPU acceleration, `ffmpeg` (for MP3/M4A decoding), and optional `huggingface-hub`:

```bash
notra doctor
```

---

## 2. CLI Reference

### Transcribe Single File or Folder

```bash
# Single file (auto-downloads `notra-1` from Hugging Face on first run)
notra transcribe song.mp3 \
  --output-dir ./out \
  --formats midi,mpe,json,csv \
  --split-tracks \
  --preview-wav

# Batch transcribe an entire folder recursively
notra transcribe ./my_songs --recursive --output-dir ./out

# High-accuracy Test-Time Compute mode (Best-of-4 reranking)
notra transcribe complex_mix.flac --quality accurate

# GPU acceleration with torch.compile on the autoregressive decoder step
notra transcribe song.wav --device cuda --dtype bf16 --compile
```

### Offline Format Conversion (`notra convert`)

Once you save a `.json` transcription, you can tune post-processing or re-export to MIDI/MPE/CSV/WAV without re-running the neural network:

```bash
notra convert ./out/song.json \
  --output-dir ./out_tuned \
  --formats midi,mpe,csv \
  --split-tracks \
  --preview-wav \
  --postprocess --min-note-ms 30 --merge-gap-ms 35
```

### Inspecting Checkpoints & Registry

```bash
notra models
notra formats
notra inspect /path/to/notra-1
```

---

## 3. Python API

```python
from notra import (
    NotraTranscriber,
    PostProcessOptions,
    TranscribeOptions,
    export_result,
)

transcriber = NotraTranscriber.from_pretrained(
    "notra-1",  # auto-downloads from Hugging Face (`cyfrit/notra-1`), or pass a local dir
    device="auto",
    dtype="auto",
    compile_decode=False,  # set True on CUDA GPUs for faster autoregressive decoding
)

# Choose a preset or customize options
options = TranscribeOptions.accurate(best_of_n=4, bpm=120.0)
# Or customize post-processing:
# options = TranscribeOptions(postprocess=PostProcessOptions(min_note_duration_s=0.025))

def on_progress(done: int, total: int, stage: str) -> None:
    print(f"[{stage}] {done}/{total}")

result = transcriber.transcribe("song.wav", options=options, progress_callback=on_progress)
print(result.summary())

written = export_result(
    result,
    "./out/song",
    formats=("midi", "mpe", "json", "csv"),
    split_tracks=True,
    preview_wav=True,
)
print(written)
```

---

## 4. Hardware Recommendations

| Hardware | Recommended Flags | Notes |
|---|---|---|
| NVIDIA GPU (Ampere / Ada / Hopper) | `--device cuda --dtype bf16 --compile` | Fastest throughput; supports `batch_size=4..8` |
| Apple Silicon (M1/M2/M3/M4) | `--device mps --dtype fp16` | Uses native PyTorch MPS SDPA |
| CPU-only | `--device cpu --dtype fp32` | Supported for short clips or offline batch runs |
