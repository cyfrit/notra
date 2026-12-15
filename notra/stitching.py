"""Sliding-window scheduling, boundary `<TIE>` prefixes, and Hungarian track stitching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .protocol import (
    PITCH_NA,
    TIME_NA,
    TRACK_NA,
    VALUE_NA,
    DrumEvent,
    EventType,
    NoteEvent,
    PedalEvent,
    PerformanceWindow,
    quantize_bend_cents,
    quantize_pedal,
)


def compute_window_starts(
    duration_s: float,
    *,
    window_s: float = 10.24,
    stride_s: float = 8.0,
) -> list[float]:
    """Compute chronological window start times covering `[0, duration_s]` cleanly."""
    if duration_s <= window_s + 1e-4:
        return [0.0]
    starts: list[float] = []
    t = 0.0
    while t + window_s < duration_s - 1e-4:
        starts.append(round(t, 4))
        t += stride_s
    last_start = max(0.0, round(duration_s - window_s, 4))
    if not starts or (last_start - starts[-1]) > 0.05:
        starts.append(last_start)
    return starts


def _parse_local_track_idx(source_key: str) -> int | None:
    if source_key.startswith("track_"):
        tail = source_key[6:]
        if tail.isdigit():
            return int(tail)
    return None


def _smooth_pitch_hist(notes: Sequence[NoteEvent]) -> np.ndarray:
    """Smooth 128-bin pitch-register histogram (±2 semitone kernel) for cross-window track affinity."""
    hist = np.zeros((128,), dtype=np.float32)
    if not notes:
        return hist
    for n in notes:
        p = max(0, min(127, int(n.pitch)))
        for dp, w in ((-2, 0.25), (-1, 0.60), (0, 1.00), (1, 0.60), (2, 0.25)):
            q = p + dp
            if 0 <= q < 128:
                hist[q] += w
    norm = float(np.linalg.norm(hist))
    return (hist / norm) if norm > 1e-6 else hist


def _match_notes_onset_1d(
    pred: Sequence[NoteEvent],
    ref: Sequence[NoteEvent],
    onset_tol_s: float = 0.050,
) -> int:
    """Exact pitch-grouped bipartite onset matching count for overlap-zone F1."""
    if not pred or not ref:
        return 0
    by_p_pred: dict[int, list[NoteEvent]] = {}
    by_p_ref: dict[int, list[NoteEvent]] = {}
    for n in pred:
        by_p_pred.setdefault(int(n.pitch), []).append(n)
    for n in ref:
        by_p_ref.setdefault(int(n.pitch), []).append(n)

    hits = 0
    for pitch, p_list in by_p_pred.items():
        r_list = by_p_ref.get(pitch)
        if not r_list:
            continue
        p_t = np.array([n.onset_s for n in p_list], dtype=np.float64)
        r_t = np.array([n.onset_s for n in r_list], dtype=np.float64)
        diff = np.abs(p_t[:, None] - r_t[None, :])
        cost = np.where(diff <= onset_tol_s, diff, 1e6)
        rows, cols = linear_sum_assignment(cost)
        for ri, ci in zip(rows, cols):
            if diff[ri, ci] <= onset_tol_s:
                hits += 1
    return hits


def _f1_from_counts(tp: int, n_pred: int, n_ref: int) -> float:
    if n_pred == 0 and n_ref == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return (2.0 * tp) / float(n_pred + n_ref)


def build_boundary_tie_prefix(
    prev_window: PerformanceWindow,
    next_start_s: float,
    *,
    max_tie_events: int = 16,
    pad_to_len: int = 18,
    max_tracks: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a right-aligned `[pad_to_len, 5]` `<TIE>` prefix + bool `prefix_mask`."""
    pad_to_len = max(2, int(pad_to_len))
    max_tie = min(int(max_tie_events), pad_to_len - 2)
    prev_end = prev_window.window_start_s + prev_window.window_duration_s

    tie_rows: list[tuple[int, int, int, int, int]] = []
    seen_np: set[tuple[int, int]] = set()
    for n in sorted(prev_window.notes, key=lambda x: (_parse_local_track_idx(x.source_key) or 999, x.pitch)):
        tid = _parse_local_track_idx(n.source_key)
        if tid is None or not (0 <= tid < max_tracks):
            continue
        is_active = (n.onset_s < next_start_s - 0.01) and (
            n.offset_s > next_start_s + 0.01 or (abs(prev_end - next_start_s) <= 0.15 and n.offset_s >= prev_end - 0.05)
        )
        if not is_active:
            continue
        p = max(0, min(127, int(n.pitch)))
        if (tid, p) in seen_np:
            continue
        seen_np.add((tid, p))
        bend_cents = 0.0
        if n.bend_points:
            before = [bp for bp in n.bend_points if bp[0] <= next_start_s]
            if before:
                bend_cents = before[-1][1]
        tie_rows.append((int(EventType.TIE_NOTE), 0, tid, p, quantize_bend_cents(bend_cents)))

    last_ped: dict[int, PedalEvent] = {}
    for ped in sorted(prev_window.pedals, key=lambda x: x.time_s):
        tid = _parse_local_track_idx(ped.source_key)
        if tid is None or not (0 <= tid < max_tracks):
            continue
        if ped.time_s <= next_start_s:
            last_ped[tid] = ped
    for tid in sorted(last_ped.keys()):
        pbin = quantize_pedal(last_ped[tid].value)
        if pbin > 0:
            tie_rows.append((int(EventType.TIE_PEDAL), 0, tid, 0, pbin))

    tie_rows = tie_rows[:max_tie]
    seq: list[tuple[int, int, int, int, int]] = [
        (int(EventType.BOS), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA),
        *tie_rows,
        (int(EventType.TIE_END), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA),
    ]

    prefix = np.zeros((pad_to_len, 5), dtype=np.int32)
    prefix[:, 0] = int(EventType.PAD)
    prefix[:, 1] = TIME_NA
    prefix[:, 2] = TRACK_NA
    prefix[:, 3] = PITCH_NA
    prefix[:, 4] = VALUE_NA
    pmask = np.zeros((pad_to_len,), dtype=np.bool_)

    n_valid = len(seq)
    prefix[pad_to_len - n_valid :] = np.asarray(seq, dtype=np.int32)
    pmask[pad_to_len - n_valid :] = True
    return prefix, pmask


@dataclass(frozen=True)
class StitchedPerformance:
    window: PerformanceWindow
    track_timbres: dict[str, np.ndarray]  # global_key -> L2-normalized EMA timbre embedding


def stitch_sliding_windows(
    win_preds: Sequence[tuple[float, PerformanceWindow]],
    *,
    win_timbres: Sequence[np.ndarray | None] | None = None,
    window_s: float = 10.24,
    total_dur_s: float = 0.0,
    align_tracks: bool = True,
    onset_tol_s: float = 0.050,
    timbre_ema_alpha: float = 0.35,
    match_threshold: float = 0.30,
    timbre_only_match_threshold: float = 0.45,
    merge_boundary_ties: bool = True,
) -> StitchedPerformance:
    """Stitch overlapping windows with exact midpoint cuts + Hungarian cross-window track alignment."""
    if not win_preds:
        empty = PerformanceWindow(window_start_s=0.0, window_duration_s=max(total_dur_s, window_s))
        return StitchedPerformance(window=empty, track_timbres={})

    order = sorted(range(len(win_preds)), key=lambda i: win_preds[i][0])
    ordered_wins: list[tuple[float, PerformanceWindow]] = []
    ordered_timb: list[np.ndarray | None] = []
    for idx in order:
        ws, pw = win_preds[idx]
        if ordered_wins and abs(ws - ordered_wins[-1][0]) < 1e-4:
            continue
        ordered_wins.append((ws, pw))
        ordered_timb.append(win_timbres[idx] if (win_timbres is not None and idx < len(win_timbres)) else None)

    m_wins = len(ordered_wins)
    cuts: list[float] = [ordered_wins[0][0]]
    for i in range(1, m_wins):
        w_prev = ordered_wins[i - 1][0]
        w_cur = ordered_wins[i][0]
        prev_end = w_prev + window_s
        cut = 0.5 * (w_cur + prev_end) if w_cur < prev_end else w_cur
        cuts.append(max(cuts[-1], cut))
    final_end = max(total_dur_s, ordered_wins[-1][0] + window_s) + 1e-4
    cuts.append(final_end)

    global_tracks: list[dict[str, object]] = []
    out_notes: list[NoteEvent] = []
    out_drums: list[DrumEvent] = []
    out_pedals: list[PedalEvent] = []

    for i, ((w_start, pw), timb_i) in enumerate(zip(ordered_wins, ordered_timb)):
        keep_lo = cuts[i]
        keep_hi = cuts[i + 1]

        local_notes_by_key: dict[str, list[NoteEvent]] = {}
        for n in pw.notes:
            local_notes_by_key.setdefault(n.source_key, []).append(n)
        local_keys = sorted(
            set(local_notes_by_key.keys()) | {p.source_key for p in pw.pedals},
            key=lambda k: (_parse_local_track_idx(k) if _parse_local_track_idx(k) is not None else 999, k),
        )

        local_to_global: dict[str, str] = {}
        if not align_tracks:
            for lk in local_keys:
                local_to_global[lk] = lk
                if timb_i is not None:
                    tid = _parse_local_track_idx(lk)
                    if tid is not None and 0 <= tid < timb_i.shape[0]:
                        u_vec = np.asarray(timb_i[tid], dtype=np.float32)
                        un = float(np.linalg.norm(u_vec))
                        if un > 1e-5:
                            u_vec = u_vec / un
                            existing = next((g for g in global_tracks if g["key"] == lk), None)
                            if existing is None:
                                global_tracks.append({"key": lk, "ema_u": u_vec})
                            else:
                                old_u = existing["ema_u"]
                                assert isinstance(old_u, np.ndarray)
                                upd = (1.0 - timbre_ema_alpha) * old_u + timbre_ema_alpha * u_vec
                                un2 = float(np.linalg.norm(upd))
                                existing["ema_u"] = (upd / un2) if un2 > 1e-6 else old_u
        else:
            prev_end = (ordered_wins[i - 1][0] + window_s) if i > 0 else w_start
            ov_lo = w_start
            ov_hi = prev_end if prev_end > w_start + 0.05 else w_start

            loc_feats: list[tuple[str, np.ndarray | None, np.ndarray, list[NoteEvent]]] = []
            for lk in local_keys:
                lnotes = local_notes_by_key.get(lk, [])
                u_vec = None
                tid = _parse_local_track_idx(lk)
                if timb_i is not None and tid is not None and 0 <= tid < timb_i.shape[0]:
                    cand_u = np.asarray(timb_i[tid], dtype=np.float32)
                    unorm = float(np.linalg.norm(cand_u))
                    if unorm > 1e-5:
                        u_vec = cand_u / unorm
                phist = _smooth_pitch_hist(lnotes)
                ov_notes = (
                    [n for n in lnotes if ov_lo - onset_tol_s <= n.onset_s <= ov_hi + onset_tol_s]
                    if ov_hi > ov_lo
                    else []
                )
                loc_feats.append((lk, u_vec, phist, ov_notes))

            if global_tracks and loc_feats:
                n_loc = len(loc_feats)
                n_glob = len(global_tracks)
                sim = np.full((n_loc, n_glob), -1.0, dtype=np.float64)
                has_overlap = np.zeros((n_loc, n_glob), dtype=np.bool_)
                has_timbre = np.zeros((n_loc, n_glob), dtype=np.bool_)

                for li, (lk, u_loc, ph_loc, ov_loc) in enumerate(loc_feats):
                    for gi, gt in enumerate(global_tracks):
                        u_glob = gt["ema_u"]
                        ph_glob = gt["pitch_hist"]
                        assert isinstance(ph_glob, np.ndarray)
                        cos_p = float(np.dot(ph_loc, ph_glob)) if (ph_loc.any() and ph_glob.any()) else 0.0
                        cos_u = (
                            float(np.dot(u_loc, u_glob))
                            if (u_loc is not None and isinstance(u_glob, np.ndarray))
                            else None
                        )

                        f1_ov: float | None = None
                        if ov_hi > ov_lo and gt["last_win_idx"] == i - 1:
                            prev_notes = gt["prev_win_notes"]
                            assert isinstance(prev_notes, list)
                            ov_glob = [n for n in prev_notes if ov_lo - onset_tol_s <= n.onset_s <= ov_hi + onset_tol_s]
                            if ov_loc or ov_glob:
                                if ov_loc and ov_glob:
                                    hits = _match_notes_onset_1d(ov_loc, ov_glob, onset_tol_s=onset_tol_s)
                                    f1_ov = _f1_from_counts(hits, len(ov_loc), len(ov_glob))
                                else:
                                    f1_ov = 0.0
                            tie_hits = 0
                            for np_prev in prev_notes:
                                if abs(np_prev.offset_s - w_start) <= 0.15:
                                    if any(
                                        nl.pitch == np_prev.pitch and abs(nl.onset_s - w_start) <= 0.15
                                        for nl in local_notes_by_key.get(lk, [])
                                    ):
                                        tie_hits += 1
                            if tie_hits > 0:
                                f1_ov = max(f1_ov or 0.0, min(1.0, 0.50 + 0.25 * tie_hits))

                        if f1_ov is not None and f1_ov > 0.0:
                            u_term = max(0.0, cos_u) if cos_u is not None else cos_p
                            sim[li, gi] = 0.60 * f1_ov + 0.25 * u_term + 0.15 * cos_p
                            has_overlap[li, gi] = True
                        elif cos_u is not None:
                            pen = 0.12 if (f1_ov == 0.0) else 0.0
                            sim[li, gi] = 0.70 * max(0.0, cos_u) + 0.30 * cos_p - pen
                            has_timbre[li, gi] = True
                        else:
                            pen = 0.15 if (f1_ov == 0.0) else 0.0
                            sim[li, gi] = 0.65 * cos_p - pen

                row_ind, col_ind = linear_sum_assignment(-sim)
                matched_loc: set[int] = set()
                for li, gi in zip(row_ind, col_ind):
                    if has_overlap[li, gi]:
                        thr = match_threshold
                    elif has_timbre[li, gi]:
                        thr = max(match_threshold, timbre_only_match_threshold)
                    else:
                        thr = max(match_threshold, 0.48)
                    if n_loc == 1 and n_glob == 1 and sim[li, gi] >= 0.18:
                        thr = 0.18
                    if sim[li, gi] >= thr:
                        lk, u_loc, ph_loc, _ = loc_feats[li]
                        gt = global_tracks[gi]
                        local_to_global[lk] = str(gt["key"])
                        matched_loc.add(li)
                        if u_loc is not None:
                            old_u = gt["ema_u"]
                            if isinstance(old_u, np.ndarray):
                                upd = (1.0 - timbre_ema_alpha) * old_u + timbre_ema_alpha * u_loc
                                un = float(np.linalg.norm(upd))
                                gt["ema_u"] = (upd / un) if un > 1e-6 else old_u
                            else:
                                gt["ema_u"] = u_loc
                        if ph_loc.any():
                            old_ph = gt["pitch_hist"]
                            assert isinstance(old_ph, np.ndarray)
                            upd_ph = 0.75 * old_ph + 0.25 * ph_loc
                            pn = float(np.linalg.norm(upd_ph))
                            gt["pitch_hist"] = (upd_ph / pn) if pn > 1e-6 else old_ph
                        gt["prev_win_notes"] = local_notes_by_key.get(lk, [])
                        gt["last_win_idx"] = i

                for li, (lk, u_loc, ph_loc, _) in enumerate(loc_feats):
                    if li not in matched_loc:
                        gkey = f"track_{len(global_tracks)}"
                        local_to_global[lk] = gkey
                        global_tracks.append(
                            {
                                "key": gkey,
                                "ema_u": u_loc,
                                "pitch_hist": ph_loc,
                                "prev_win_notes": local_notes_by_key.get(lk, []),
                                "last_win_idx": i,
                            }
                        )
            else:
                for lk, u_loc, ph_loc, _ in loc_feats:
                    gkey = f"track_{len(global_tracks)}"
                    local_to_global[lk] = gkey
                    global_tracks.append(
                        {
                            "key": gkey,
                            "ema_u": u_loc,
                            "pitch_hist": ph_loc,
                            "prev_win_notes": local_notes_by_key.get(lk, []),
                            "last_win_idx": i,
                        }
                    )

        if merge_boundary_ties and i > 0:
            prev_win_end = ordered_wins[i - 1][0] + window_s
            for n in pw.notes:
                if n.onset_s < keep_lo and n.offset_s > keep_lo + 0.02:
                    gkey = local_to_global.get(n.source_key, n.source_key)
                    is_tie_cont = n.onset_s <= w_start + 0.02
                    for idx_o in range(len(out_notes) - 1, -1, -1):
                        pn = out_notes[idx_o]
                        if pn.source_key != gkey or pn.pitch != n.pitch:
                            continue
                        if pn.onset_s >= keep_lo:
                            continue
                        reached_prev_end = pn.offset_s >= prev_win_end - 0.20
                        reached_tie_boundary = is_tie_cont and (pn.offset_s >= w_start - 0.12)
                        if (reached_prev_end or reached_tie_boundary) and n.offset_s > pn.offset_s + 0.02:
                            merged_bends = list(pn.bend_points) + [
                                bp
                                for bp in n.bend_points
                                if bp[0] >= keep_lo and (not pn.bend_points or bp[0] > pn.bend_points[-1][0])
                            ]
                            out_notes[idx_o] = NoteEvent(
                                onset_s=pn.onset_s,
                                offset_s=n.offset_s,
                                pitch=pn.pitch,
                                velocity=pn.velocity,
                                source_key=pn.source_key,
                                bend_points=tuple(merged_bends),
                            )
                            break

        for n in pw.notes:
            if keep_lo <= n.onset_s < keep_hi:
                gkey = local_to_global.get(n.source_key, n.source_key)
                out_notes.append(
                    NoteEvent(
                        onset_s=n.onset_s,
                        offset_s=n.offset_s,
                        pitch=n.pitch,
                        velocity=n.velocity,
                        source_key=gkey,
                        bend_points=n.bend_points,
                    )
                )
        for d in pw.drums:
            if keep_lo <= d.onset_s < keep_hi:
                out_drums.append(d)
        for p in pw.pedals:
            if keep_lo <= p.time_s < keep_hi:
                gkey = local_to_global.get(p.source_key, p.source_key)
                out_pedals.append(PedalEvent(time_s=p.time_s, value=p.value, source_key=gkey))

    dur = total_dur_s if total_dur_s > 0 else (ordered_wins[-1][0] + window_s)
    track_timbres: dict[str, np.ndarray] = {}
    for gt in global_tracks:
        u = gt.get("ema_u")
        if isinstance(u, np.ndarray):
            track_timbres[str(gt["key"])] = u

    stitched = PerformanceWindow(
        window_start_s=0.0,
        window_duration_s=dur,
        notes=tuple(sorted(out_notes, key=lambda x: (x.onset_s, x.source_key, x.pitch))),
        drums=tuple(sorted(out_drums, key=lambda x: (x.onset_s, x.drum_class))),
        pedals=tuple(sorted(out_pedals, key=lambda x: (x.time_s, x.source_key))),
        track_timbres=track_timbres,
    )
    return StitchedPerformance(window=stitched, track_timbres=track_timbres)
