"""Test-Time Compute Best-of-N candidate reranking for Notra.

Scores `N` sampled trajectories for the same audio window using:
  1. Encoder AuxiliaryHead consistency (100 Hz onset/drum + 50 Hz active-frame soft F1), when available;
  2. Acoustic band-energy silence-hallucination verification;
  3. Structural cleanliness (syntax violations, micro-note burst penalty, truncation penalty);
  4. Length-normalized sequence log-probability tie-breaker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .protocol import EventType, PerformanceWindow, decode_window, syntax_violation_rate


@dataclass(frozen=True)
class CandidateScore:
    total: float
    aux_consistency: float
    silence_penalty: float
    syntax_penalty: float
    micro_note_penalty: float
    mean_logp: float


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x.astype(np.float32), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _dilate_time_1(arr: np.ndarray) -> np.ndarray:
    """Max-pool radius 1 along axis 0 (`±10ms` tolerance at 100 Hz)."""
    if arr.shape[0] <= 1:
        return arr
    padded = np.pad(arr, ((1, 1), (0, 0)), mode="edge")
    return np.maximum(np.maximum(padded[:-2], padded[1:-1]), padded[2:])


def _soft_f1(
    pred_bin: np.ndarray,
    ref_prob: np.ndarray,
    ref_tol: Optional[np.ndarray] = None,
    *,
    prob_floor: float = 0.15,
) -> float:
    """Compute soft F1 against threshold-cleaned auxiliary head probabilities.

    Zeroes out tiny background sigmoid mass (`< prob_floor`) across the 1024x128 grid so
    background cells cannot swamp recall on sparse passages.
    """
    ref_clean = np.where(ref_prob >= prob_floor, ref_prob, 0.0).astype(np.float32, copy=False)
    tol_clean = np.where(ref_tol >= prob_floor, ref_tol, 0.0).astype(np.float32, copy=False) if ref_tol is not None else ref_clean
    p_sum = float(pred_bin.sum())
    r_sum = float(ref_clean.sum())
    if p_sum < 1e-6 and r_sum < 0.25:
        return 1.0
    if p_sum < 1e-6 or r_sum < 1e-6:
        return 0.0
    tp_prec = float((pred_bin * tol_clean).sum())
    tp_rec = float((_dilate_time_1(pred_bin) * ref_clean).sum()) if ref_tol is not None else tp_prec
    prec = min(1.0, tp_prec / max(p_sum, 1e-6))
    rec = min(1.0, tp_rec / max(r_sum, 1e-6))
    return (2.0 * prec * rec) / max(prec + rec, 1e-6)


def _rasterize_window(
    pw: PerformanceWindow,
    *,
    t100: int,
    t50: int,
    n_drums: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    onset_100 = np.zeros((t100, 128), dtype=np.float32)
    frame_50 = np.zeros((t50, 128), dtype=np.float32)
    drum_100 = np.zeros((t100, n_drums), dtype=np.float32)
    w0 = pw.window_start_s

    for n in pw.notes:
        p = max(0, min(127, int(n.pitch)))
        i_on = int(round((n.onset_s - w0) * 100.0))
        if 0 <= i_on < t100:
            onset_100[i_on, p] = 1.0
        f0 = max(0, int(np.floor((n.onset_s - w0) * 50.0)))
        f1 = min(t50, max(f0 + 1, int(np.ceil((n.offset_s - w0) * 50.0))))
        if f0 < f1:
            frame_50[f0:f1, p] = 1.0

    for d in pw.drums:
        i_d = int(round((d.onset_s - w0) * 100.0))
        dc = max(0, min(n_drums - 1, int(d.drum_class)))
        if 0 <= i_d < t100:
            drum_100[i_d, dc] = 1.0

    return onset_100, frame_50, drum_100


def score_candidate(
    tokens: np.ndarray,
    logps: np.ndarray,
    *,
    window_start_s: float,
    window_duration_s: float,
    band_energy_50hz: Optional[np.ndarray] = None,
    aux_onset_100hz: Optional[np.ndarray] = None,
    aux_frame_50hz: Optional[np.ndarray] = None,
    aux_drum_100hz: Optional[np.ndarray] = None,
    truncated: bool = False,
) -> tuple[PerformanceWindow, CandidateScore]:
    """Decode and score a single candidate rollout `[L, 5]`."""
    pw = decode_window(tokens, window_start_s=window_start_s, window_duration_s=window_duration_s)

    # 1. Mean active-event log-probability
    active_ev = (tokens[:, 0] != int(EventType.PAD)) & (tokens[:, 0] != int(EventType.BOS))
    n_ev = int(active_ev.sum())
    if n_ev > 0:
        ev_lp = logps[active_ev].sum(axis=-1)
        mean_logp = float(np.mean(ev_lp))
    else:
        mean_logp = -5.0

    # 2. Syntax & micro-note cleanliness (prepend BOS+TIE_END when scoring rollout body sequences)
    if tokens.shape[0] > 0 and int(tokens[0, 0]) not in (int(EventType.BOS), int(EventType.TIE_END)):
        hdr = np.array(
            [[int(EventType.BOS), 1024, 32, 128, 128], [int(EventType.TIE_END), 1024, 32, 128, 128]],
            dtype=tokens.dtype,
        )
        syn_pen = syntax_violation_rate(np.concatenate([hdr, tokens], axis=0))
    else:
        syn_pen = syntax_violation_rate(tokens)
    if truncated:
        syn_pen += 0.15
    if pw.notes:
        micro_frac = sum(1 for n in pw.notes if (n.offset_s - n.onset_s) < 0.025) / float(len(pw.notes))
    else:
        micro_frac = 0.0

    # 3. Silence hallucination check against 50 Hz acoustic band energy
    silence_pen = 0.0
    t50 = int(round(window_duration_s * 50.0))
    t100 = t50 * 2
    onset_100, frame_50, drum_100 = _rasterize_window(pw, t100=t100, t50=t50)

    if band_energy_50hz is not None and band_energy_50hz.shape[0] == t50:
        frame_e = np.mean(band_energy_50hz, axis=-1)  # [T50]
        peak_e = float(np.max(frame_e))
        if peak_e > 1e-6:
            silent_frames = frame_e < (peak_e * 0.015)
            active_pred = frame_50.max(axis=-1) > 0.5
            n_pred_frames = int(active_pred.sum())
            if n_pred_frames > 0:
                silence_pen = float((active_pred & silent_frames).sum()) / float(n_pred_frames)

    # 4. Encoder AuxiliaryHead consistency (when present)
    aux_score = 0.0
    if aux_onset_100hz is not None and aux_frame_50hz is not None:
        p_on = _sigmoid_np(aux_onset_100hz)
        p_fr = _sigmoid_np(aux_frame_50hz)
        f1_on = _soft_f1(onset_100, p_on, _dilate_time_1(p_on))
        f1_fr = _soft_f1(frame_50, p_fr)
        if aux_drum_100hz is not None:
            p_dr = _sigmoid_np(aux_drum_100hz)
            f1_dr = _soft_f1(drum_100, p_dr, _dilate_time_1(p_dr))
            aux_score = 0.45 * f1_on + 0.35 * f1_fr + 0.20 * f1_dr
        else:
            aux_score = 0.55 * f1_on + 0.45 * f1_fr
        total = 1.00 * aux_score + 0.10 * max(-5.0, mean_logp) - 0.60 * silence_pen - 0.80 * syn_pen - 0.25 * micro_frac
    else:
        total = 0.35 * max(-5.0, mean_logp) - 0.70 * silence_pen - 1.00 * syn_pen - 0.30 * micro_frac

    return pw, CandidateScore(
        total=float(total),
        aux_consistency=float(aux_score),
        silence_penalty=float(silence_pen),
        syntax_penalty=float(syn_pen),
        micro_note_penalty=float(micro_frac),
        mean_logp=float(mean_logp),
    )


def select_best_candidate(
    tokens_n: np.ndarray,
    logps_n: np.ndarray,
    *,
    window_start_s: float,
    window_duration_s: float,
    band_energy_50hz: Optional[np.ndarray] = None,
    aux_onset_100hz: Optional[np.ndarray] = None,
    aux_frame_50hz: Optional[np.ndarray] = None,
    aux_drum_100hz: Optional[np.ndarray] = None,
    truncated_n: Optional[np.ndarray] = None,
) -> tuple[int, PerformanceWindow, CandidateScore]:
    """Select the highest-scoring candidate index among `N` rollouts for one window."""
    n_cand = tokens_n.shape[0]
    best_idx = 0
    best_pw: Optional[PerformanceWindow] = None
    best_score: Optional[CandidateScore] = None

    for ci in range(n_cand):
        trunc = bool(truncated_n[ci]) if truncated_n is not None else False
        pw, sc = score_candidate(
            tokens_n[ci],
            logps_n[ci],
            window_start_s=window_start_s,
            window_duration_s=window_duration_s,
            band_energy_50hz=band_energy_50hz,
            aux_onset_100hz=aux_onset_100hz,
            aux_frame_50hz=aux_frame_50hz,
            aux_drum_100hz=aux_drum_100hz,
            truncated=trunc,
        )
        if best_score is None or sc.total > best_score.total:
            best_idx = ci
            best_pw = pw
            best_score = sc

    assert best_pw is not None and best_score is not None
    return best_idx, best_pw, best_score
