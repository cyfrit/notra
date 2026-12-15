"""Audio loading, 32 kHz stereo resampling, and song-level loudness normalization."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio_stereo(
    source: str | Path | np.ndarray,
    *,
    target_sr: int = 32_000,
    input_sr: int | None = None,
    normalize_loudness: bool = True,
    target_rms_dbfs: float = -18.0,
    peak_limit: float = 0.98,
) -> tuple[np.ndarray, float]:
    """Load audio from path or NumPy array into `[2, N]` float32 stereo at `target_sr`.

    Preserves inter-section dynamics via song-level (never per-window!) loudness normalization.
    Falls back to `ffmpeg` automatically for MP3 / M4A / AAC / OPUS when installed on PATH.

    Returns:
        waveform: `[2, N]` contiguous float32 stereo array at `target_sr`.
        duration_s: exact audio duration in seconds.
    """
    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float32)
        sr = target_sr if input_sr is None else int(input_sr)
        waveform = _to_stereo_2n(arr)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            waveform = _to_stereo_2n(data.T)  # [C, N]
        except Exception as sf_err:
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise RuntimeError(
                    f"soundfile could not read '{path}' ({sf_err}) and 'ffmpeg' is not installed on PATH."
                ) from sf_err
            waveform, sr = _decode_with_ffmpeg(path, target_sr=target_sr, ffmpeg_bin=ffmpeg)

    if sr != target_sr and waveform.shape[1] > 0:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        waveform = resample_poly(waveform, up, down, axis=1).astype(np.float32, copy=False)

    waveform = np.ascontiguousarray(waveform, dtype=np.float32)
    if normalize_loudness and waveform.shape[1] > 0:
        waveform = normalize_song_loudness(
            waveform,
            target_rms_dbfs=target_rms_dbfs,
            peak_limit=peak_limit,
        )

    duration_s = waveform.shape[1] / float(target_sr)
    return waveform, duration_s


def _to_stereo_2n(arr: np.ndarray) -> np.ndarray:
    """Convert `[N]`, `[1, N]`, `[2, N]`, `[N, 1]`, `[N, 2]`, or multi-channel audio to `[2, N]`."""
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    # Disambiguate `[N, C]` vs `[C, N]`
    if arr.shape[0] > 8 and arr.shape[1] <= 8:
        arr = arr.T
    c = arr.shape[0]
    if c == 1:
        return np.concatenate([arr, arr], axis=0)
    if c == 2:
        return arr
    # Downmix >2 channels to stereo via mean
    mono = arr.mean(axis=0, keepdims=True)
    return np.concatenate([mono, mono], axis=0)


def _decode_with_ffmpeg(path: Path, *, target_sr: int, ffmpeg_bin: str) -> tuple[np.ndarray, int]:
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(target_sr),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    n_samples = pcm.size // 2
    stereo = pcm[: n_samples * 2].reshape(n_samples, 2).T.copy()
    return stereo, target_sr


def normalize_song_loudness(
    waveform: np.ndarray,
    *,
    target_rms_dbfs: float = -18.0,
    peak_limit: float = 0.98,
    silence_floor_rms: float = 1e-5,
) -> np.ndarray:
    """Song-level RMS normalization with peak-safe headroom (preserves pp vs ff contrast)."""
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    if rms < silence_floor_rms:
        return waveform
    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    gain = target_rms / rms
    peak = float(np.max(np.abs(waveform)))
    if peak * gain > peak_limit and peak > 1e-8:
        gain = peak_limit / peak
    return (waveform * np.float32(gain)).astype(np.float32, copy=False)


def slice_audio_window(
    waveform: np.ndarray,
    start_sample: int,
    window_samples: int,
) -> np.ndarray:
    """Extract a zero-padded `[2, window_samples]` float32 slice starting at `start_sample`."""
    total = waveform.shape[1]
    end_sample = start_sample + window_samples
    if start_sample >= 0 and end_sample <= total:
        return np.ascontiguousarray(waveform[:, start_sample:end_sample], dtype=np.float32)
    out = np.zeros((2, window_samples), dtype=np.float32)
    src_lo = max(0, start_sample)
    src_hi = min(total, end_sample)
    if src_hi > src_lo:
        dst_lo = src_lo - start_sample
        out[:, dst_lo : dst_lo + (src_hi - src_lo)] = waveform[:, src_lo:src_hi]
    return out
