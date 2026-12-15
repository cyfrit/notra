"""Zero-dependency lightweight WAV audio preview synthesizer for rapid transcription auditing.

Renders pitched notes (with real-time per-note pitch-bend interpolation and velocity-sensitive
harmonic envelope) plus synthesized drum hits so users can listen immediately without needing
external SoundFonts or FluidSynth.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from ..ir import TranscriptionResult


def _midi_to_hz(midi_pitch: float) -> float:
    return 440.0 * (2.0 ** ((midi_pitch - 69.0) / 12.0))


def _synthesize_note(
    pitch: int,
    onset_s: float,
    offset_s: float,
    velocity: int,
    bend_points: tuple[tuple[float, float], ...],
    sr: int,
    pan: float = 0.0,
) -> tuple[int, np.ndarray]:
    dur = max(0.03, float(offset_s - onset_s))
    release_s = 0.08
    total_dur = dur + release_s
    n_samples = max(1, int(round(total_dur * sr)))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)

    # Interpolate per-note pitch-bend trajectory in cents
    if bend_points:
        b_times = np.array([0.0] + [max(0.0, float(bt - onset_s)) for bt, _ in bend_points], dtype=np.float64)
        b_cents = np.array([0.0] + [float(bc) for _, bc in bend_points], dtype=np.float64)
        order = np.argsort(b_times)
        cents_curve = np.interp(t, b_times[order], b_cents[order])
    else:
        cents_curve = np.zeros_like(t)

    f0_hz = _midi_to_hz(float(pitch)) * np.power(2.0, cents_curve / 1200.0)
    phase = 2.0 * math.pi * np.cumsum(f0_hz) / float(sr)

    # Warm velocity-scaled additive timbre (fundamental + 2nd + 3rd harmonics)
    vel_gain = max(0.08, min(1.0, float(velocity) / 127.0))
    bright = 0.25 + 0.45 * vel_gain
    sig = (
        0.68 * np.sin(phase)
        + (0.24 * bright) * np.sin(2.0 * phase)
        + (0.10 * bright) * np.sin(3.0 * phase)
    )

    # Smooth ADSR envelope
    attack_s = 0.008
    env = np.ones(n_samples, dtype=np.float64)
    a_n = max(1, int(round(attack_s * sr)))
    env[: min(a_n, n_samples)] = np.linspace(0.0, 1.0, min(a_n, n_samples))
    # Gentle natural decay while held
    env *= np.exp(-1.2 * np.minimum(t, dur))
    # Release tail after offset_s
    rel_start = min(n_samples, int(round(dur * sr)))
    if rel_start < n_samples:
        env[rel_start:] *= np.linspace(1.0, 0.0, n_samples - rel_start)

    mono = (sig * env * (0.20 * vel_gain)).astype(np.float32)
    # Constant-power stereo pan in [-1, 1]
    angle = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi / 4.0)
    stereo = np.stack([mono * math.cos(angle), mono * math.sin(angle)], axis=0).astype(np.float32)
    start_idx = max(0, int(round(onset_s * sr)))
    return start_idx, stereo


def _synthesize_drum(drum_class: int, onset_s: float, velocity: int, sr: int, rng: np.random.Generator) -> tuple[int, np.ndarray]:
    vel_gain = max(0.10, min(1.0, float(velocity) / 127.0))
    start_idx = max(0, int(round(onset_s * sr)))

    if drum_class == 0:  # Kick: fast pitch-dropping sine
        n = int(0.16 * sr)
        t = np.arange(n, dtype=np.float64) / float(sr)
        freq = 48.0 + 110.0 * np.exp(-t * 38.0)
        phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
        mono = np.sin(phase) * np.exp(-t * 18.0) * (0.38 * vel_gain)
    elif drum_class in (1, 2, 3):  # Snare / Rim / Clap: body + band-limited noise burst
        n = int(0.15 * sr)
        t = np.arange(n, dtype=np.float64) / float(sr)
        body = np.sin(2.0 * math.pi * 190.0 * t) * np.exp(-t * 28.0)
        noise = rng.standard_normal(n) * np.exp(-t * 22.0)
        mono = (0.45 * body + 0.55 * noise) * (0.28 * vel_gain)
    elif drum_class in (4, 5, 6, 10, 11, 12, 13, 14, 16):  # Hi-hats / Cymbals / Shakers
        decay = 45.0 if drum_class in (4, 5, 16) else 9.0
        dur = 0.08 if drum_class in (4, 5, 16) else 0.35
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / float(sr)
        noise = rng.standard_normal(n)
        # Simple 1st-order high-pass diff for metallic sheen
        hp = np.diff(noise, prepend=0.0)
        mono = hp * np.exp(-t * decay) * (0.18 * vel_gain)
    else:  # Toms / Percussion
        base_f = 95.0 if drum_class == 7 else (130.0 if drum_class == 8 else 185.0)
        n = int(0.18 * sr)
        t = np.arange(n, dtype=np.float64) / float(sr)
        freq = base_f * (1.0 + 0.5 * np.exp(-t * 25.0))
        phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
        mono = np.sin(phase) * np.exp(-t * 14.0) * (0.28 * vel_gain)

    m32 = mono.astype(np.float32)
    stereo = np.stack([m32, m32], axis=0)
    return start_idx, stereo


def render_audio_preview(
    result: TranscriptionResult,
    *,
    sample_rate: int = 32_000,
    peak_target: float = 0.90,
) -> np.ndarray:
    """Synthesize `TranscriptionResult` into a `[2, N]` float32 stereo preview waveform."""
    max_t = float(result.metadata.duration_s)
    for n in result.notes:
        max_t = max(max_t, float(n.offset_s) + 0.15)
    for d in result.drums:
        max_t = max(max_t, float(d.onset_s) + 0.40)
    max_t = max(0.5, max_t)

    total_samples = int(math.ceil(max_t * sample_rate))
    mix = np.zeros((2, total_samples), dtype=np.float32)

    # Spread pitched tracks gently across stereo panorama for clear multi-track auditioning
    track_ids = sorted({n.source_key for n in result.notes})
    pan_map: dict[str, float] = {}
    if len(track_ids) == 1:
        pan_map[track_ids[0]] = 0.0
    elif len(track_ids) > 1:
        for i, tid in enumerate(track_ids):
            pan_map[tid] = -0.55 + 1.10 * (i / float(len(track_ids) - 1))

    for n in result.notes:
        start, stereo = _synthesize_note(
            n.pitch,
            n.onset_s,
            n.offset_s,
            n.velocity,
            n.bend_points,
            sample_rate,
            pan=pan_map.get(n.source_key, 0.0),
        )
        end = min(total_samples, start + stereo.shape[1])
        if end > start:
            mix[:, start:end] += stereo[:, : end - start]

    rng = np.random.default_rng(0)
    for d in result.drums:
        start, stereo = _synthesize_drum(d.drum_class, d.onset_s, d.velocity, sample_rate, rng)
        end = min(total_samples, start + stereo.shape[1])
        if end > start:
            mix[:, start:end] += stereo[:, : end - start]

    # Soft peak normalization to avoid clipping
    peak = float(np.max(np.abs(mix)))
    if peak > peak_target and peak > 1e-6:
        mix *= np.float32(peak_target / peak)
    return mix


def export_audio_preview(
    result: TranscriptionResult,
    output_path: str | Path,
    *,
    sample_rate: int = 32_000,
) -> Path:
    """Render and write a stereo `.wav` audition preview of a transcription."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    stereo = render_audio_preview(result, sample_rate=sample_rate)
    sf.write(str(out), stereo.T, sample_rate, subtype="PCM_16")
    return out
