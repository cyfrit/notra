"""Tests for symbolic post-processing and Best-of-N candidate reranking."""

from __future__ import annotations

import numpy as np

from notra.ir import TrackInfo, TranscriptionMetadata, TranscriptionResult
from notra.postprocess import PostProcessOptions, postprocess_result, simplify_bend_curve
from notra.protocol import PITCH_NA, TIME_NA, TRACK_NA, VALUE_NA, DrumEvent, EventType, NoteEvent, PedalEvent
from notra.rerank import select_best_candidate


def test_postprocess_cleans_micro_notes_gaps_dups_drums_and_pedals() -> None:
    res = TranscriptionResult(
        tracks=(
            TrackInfo(track_id="track_0", name="Piano"),
            TrackInfo(track_id="track_empty", name="Empty Track"),
        ),
        notes=(
            # Micro-note (10 ms) -> dropped
            NoteEvent(0.00, 0.010, 60, 80, "track_0"),
            # Duplicate onset at 0.20s -> merged to stronger velocity & longer offset
            NoteEvent(0.20, 0.45, 64, 70, "track_0"),
            NoteEvent(0.205, 0.50, 64, 95, "track_0"),
            # Shattered split with 15ms gap -> healed into one continuous note (0.20 -> 0.80)
            NoteEvent(0.515, 0.80, 64, 85, "track_0"),
        ),
        drums=(
            # Double-triggered kick within 10ms -> keep louder hit
            DrumEvent(0.10, 0, 80),
            DrumEvent(0.11, 0, 110),
            DrumEvent(0.50, 1, 95),
        ),
        pedals=(
            PedalEvent(0.0, 127, "track_0"),
            PedalEvent(0.1, 127, "track_0"),  # redundant same value -> dropped
            PedalEvent(0.5, 0, "track_0"),
        ),
        metadata=TranscriptionMetadata(duration_s=1.0),
    )

    cleaned = postprocess_result(res, PostProcessOptions())
    assert len(cleaned.tracks) == 1
    assert cleaned.tracks[0].track_id == "track_0"
    assert cleaned.tracks[0].note_count == 1
    assert len(cleaned.notes) == 1
    n = cleaned.notes[0]
    assert abs(n.onset_s - 0.20) < 1e-4
    assert abs(n.offset_s - 0.80) < 1e-4
    assert n.velocity == 95

    assert len(cleaned.drums) == 2
    assert cleaned.drums[0].velocity == 110
    assert len(cleaned.pedals) == 2


def test_simplify_bend_curve() -> None:
    # Linear ramp with tiny noise -> collapses cleanly to 2 endpoints
    pts = [(0.0, 0.0), (0.05, 52.0), (0.10, 99.0), (0.15, 151.0), (0.20, 200.0)]
    simp = simplify_bend_curve(pts, tolerance_cents=15.0, min_spacing_s=0.03)
    assert len(simp) == 2
    assert simp[0] == (0.0, 0.0) and simp[-1] == (0.20, 200.0)


def test_best_of_n_reranker_prefers_aux_consistent_candidate() -> None:
    win_s = 0.64  # 64 frames @ 100 Hz, 32 frames @ 50 Hz
    t100, t50 = 64, 32

    # Ground-truth aux head strongly activates pitch 60 at t=0.10s..0.30s
    aux_on = np.full((t100, 128), -6.0, dtype=np.float32)
    aux_on[10, 60] = +6.0
    aux_fr = np.full((t50, 128), -6.0, dtype=np.float32)
    aux_fr[5:15, 60] = +6.0
    aux_dr = np.full((t100, 24), -6.0, dtype=np.float32)

    band_energy = np.full((t50, 8), 0.001, dtype=np.float32)
    band_energy[5:15, :] = 1.0  # active energy only on [0.10s, 0.30s]

    # Candidate 0: hallucinates pitch 72 in silent zone [0.40s, 0.55s]
    cand_bad = np.array(
        [
            [int(EventType.NOTE_ON), 40, 0, 72, 20],
            [int(EventType.NOTE_OFF), 55, 0, 72, VALUE_NA],
            [int(EventType.EOS), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
        ],
        dtype=np.int32,
    )
    # Candidate 1: matches pitch 60 on [0.10s, 0.30s]
    cand_good = np.array(
        [
            [int(EventType.NOTE_ON), 10, 0, 60, 20],
            [int(EventType.NOTE_OFF), 30, 0, 60, VALUE_NA],
            [int(EventType.EOS), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
        ],
        dtype=np.int32,
    )

    tokens_n = np.stack([cand_bad, cand_good], axis=0)
    logps_n = np.full((2, 3, 5), -0.5, dtype=np.float32)

    best_idx, best_pw, best_sc = select_best_candidate(
        tokens_n,
        logps_n,
        window_start_s=0.0,
        window_duration_s=win_s,
        band_energy_50hz=band_energy,
        aux_onset_100hz=aux_on,
        aux_frame_50hz=aux_fr,
        aux_drum_100hz=aux_dr,
    )
    assert best_idx == 1
    assert len(best_pw.notes) == 1 and best_pw.notes[0].pitch == 60
    assert best_sc.aux_consistency > 0.8
