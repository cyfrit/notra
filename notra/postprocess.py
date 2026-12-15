"""Configurable symbolic post-processing for Notra transcriptions.

Cleans common autoregressive AMT artifacts while preserving expressive timing, velocity,
sustain pedal, and per-note pitch-bend curves.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from .ir import TrackInfo, TranscriptionResult
from .protocol import DrumEvent, NoteEvent, PedalEvent


@dataclass(frozen=True)
class PostProcessOptions:
    enabled: bool = True
    min_note_duration_s: float = 0.020  # drop <20 ms ghost micro-notes
    merge_gap_s: float = 0.025  # heal tiny same-track same-pitch shattering splits
    dedup_onset_tol_s: float = 0.015  # collapse duplicate onsets on same (track, pitch)
    min_drum_spacing_s: float = 0.020  # collapse double-triggered identical drum hits
    min_velocity: int = 1
    max_velocity: int = 127
    simplify_bends: bool = True
    bend_tolerance_cents: float = 15.0
    bend_min_spacing_s: float = 0.030
    prune_empty_tracks: bool = True

    @classmethod
    def disabled(cls) -> "PostProcessOptions":
        return cls(enabled=False)


def simplify_bend_curve(
    points: Sequence[tuple[float, float]],
    *,
    tolerance_cents: float = 15.0,
    min_spacing_s: float = 0.030,
) -> tuple[tuple[float, float], ...]:
    """Douglas-Peucker simplification of `(time_s, cents)` bend curves."""
    if len(points) <= 2:
        return tuple((float(t), float(c)) for t, c in points)

    pts = sorted(((float(t), float(c)) for t, c in points), key=lambda p: p[0])

    def _dp(seg: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(seg) <= 2:
            return seg
        t0, y0 = seg[0]
        t1, y1 = seg[-1]
        dt = max(t1 - t0, 1e-6)
        max_err = -1.0
        split_idx = 0
        for idx in range(1, len(seg) - 1):
            ti, yi = seg[idx]
            interp = y0 + (y1 - y0) * ((ti - t0) / dt)
            err = abs(yi - interp)
            if err > max_err:
                max_err = err
                split_idx = idx
        if max_err > tolerance_cents:
            left = _dp(seg[: split_idx + 1])
            right = _dp(seg[split_idx:])
            return left[:-1] + right
        return [seg[0], seg[-1]]

    simplified = _dp(pts)
    filtered = [simplified[0]]
    for pt in simplified[1:-1]:
        if pt[0] - filtered[-1][0] >= min_spacing_s:
            filtered.append(pt)
    if len(simplified) > 1 and (simplified[-1][0] - filtered[-1][0] >= 1e-6 or len(filtered) == 1):
        filtered.append(simplified[-1])
    return tuple(filtered)


def _clamp_vel(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(v)))


def _clean_notes(notes: Sequence[NoteEvent], opts: PostProcessOptions) -> tuple[NoteEvent, ...]:
    if not notes:
        return ()

    # Group by (source_key, pitch) for clean per-voice deduplication and shattering merge
    grouped: dict[tuple[str, int], list[NoteEvent]] = {}
    for n in notes:
        if n.offset_s <= n.onset_s:
            continue
        bends = (
            simplify_bend_curve(
                n.bend_points,
                tolerance_cents=opts.bend_tolerance_cents,
                min_spacing_s=opts.bend_min_spacing_s,
            )
            if (opts.simplify_bends and n.bend_points)
            else n.bend_points
        )
        cleaned = NoteEvent(
            onset_s=float(n.onset_s),
            offset_s=float(n.offset_s),
            pitch=max(0, min(127, int(n.pitch))),
            velocity=_clamp_vel(n.velocity, opts.min_velocity, opts.max_velocity),
            source_key=n.source_key,
            bend_points=bends,
        )
        grouped.setdefault((cleaned.source_key, cleaned.pitch), []).append(cleaned)

    out: list[NoteEvent] = []
    for _, items in grouped.items():
        items.sort(key=lambda x: (x.onset_s, -x.offset_s))
        merged: list[NoteEvent] = []
        for cur in items:
            if not merged:
                merged.append(cur)
                continue
            prev = merged[-1]
            # 1. Collapse near-identical onset duplicates (keep stronger velocity & wider span)
            if abs(cur.onset_s - prev.onset_s) <= opts.dedup_onset_tol_s:
                new_off = max(prev.offset_s, cur.offset_s)
                new_vel = max(prev.velocity, cur.velocity)
                new_bends = prev.bend_points if len(prev.bend_points) >= len(cur.bend_points) else cur.bend_points
                merged[-1] = replace(prev, offset_s=new_off, velocity=new_vel, bend_points=new_bends)
                continue
            # 2. Heal tiny shattering gaps between consecutive notes of the same pitch & track
            gap = cur.onset_s - prev.offset_s
            if opts.merge_gap_s > 0.0 and -0.005 <= gap <= opts.merge_gap_s:
                comb_bends = list(prev.bend_points) + [
                    bp for bp in cur.bend_points if not prev.bend_points or bp[0] > prev.bend_points[-1][0]
                ]
                merged[-1] = replace(
                    prev,
                    offset_s=max(prev.offset_s, cur.offset_s),
                    velocity=max(prev.velocity, cur.velocity),
                    bend_points=tuple(comb_bends),
                )
                continue
            # 3. Trim overlapping same-pitch tail so MIDI note_off doesn't prematurely cut next re-strike
            if cur.onset_s < prev.offset_s:
                trimmed_off = max(prev.onset_s + 0.005, cur.onset_s - 0.002)
                merged[-1] = replace(prev, offset_s=trimmed_off)
            merged.append(cur)

        for n in merged:
            if (n.offset_s - n.onset_s) >= opts.min_note_duration_s:
                out.append(n)

    out.sort(key=lambda x: (x.onset_s, x.source_key, x.pitch))
    return tuple(out)


def _clean_drums(drums: Sequence[DrumEvent], opts: PostProcessOptions) -> tuple[DrumEvent, ...]:
    if not drums:
        return ()
    by_cls: dict[int, list[DrumEvent]] = {}
    for d in drums:
        dc = max(0, min(23, int(d.drum_class)))
        vel = _clamp_vel(d.velocity, opts.min_velocity, opts.max_velocity)
        by_cls.setdefault(dc, []).append(DrumEvent(onset_s=float(d.onset_s), drum_class=dc, velocity=vel))

    out: list[DrumEvent] = []
    for _, items in by_cls.items():
        items.sort(key=lambda x: x.onset_s)
        kept: list[DrumEvent] = []
        for cur in items:
            if kept and (cur.onset_s - kept[-1].onset_s) < opts.min_drum_spacing_s:
                if cur.velocity > kept[-1].velocity:
                    kept[-1] = cur
            else:
                kept.append(cur)
        out.extend(kept)
    out.sort(key=lambda x: (x.onset_s, x.drum_class))
    return tuple(out)


def _clean_pedals(pedals: Sequence[PedalEvent]) -> tuple[PedalEvent, ...]:
    if not pedals:
        return ()
    by_trk: dict[str, list[PedalEvent]] = {}
    for p in pedals:
        by_trk.setdefault(p.source_key, []).append(
            PedalEvent(time_s=float(p.time_s), value=max(0, min(127, int(p.value))), source_key=p.source_key)
        )
    out: list[PedalEvent] = []
    for _, items in by_trk.items():
        items.sort(key=lambda x: x.time_s)
        prev_val: int | None = None
        for p in items:
            if prev_val is not None and p.value == prev_val:
                continue
            out.append(p)
            prev_val = p.value
    out.sort(key=lambda x: (x.time_s, x.source_key))
    return tuple(out)


def postprocess_result(
    result: TranscriptionResult,
    options: PostProcessOptions | None = None,
) -> TranscriptionResult:
    """Apply symbolic post-processing and refresh track summary counts."""
    opts = options or PostProcessOptions()
    if not opts.enabled:
        return result

    notes = _clean_notes(result.notes, opts)
    drums = _clean_drums(result.drums, opts)
    pedals = _clean_pedals(result.pedals)

    notes_by_t: dict[str, list[NoteEvent]] = {}
    for n in notes:
        notes_by_t.setdefault(n.source_key, []).append(n)
    pedals_by_t: dict[str, list[PedalEvent]] = {}
    for p in pedals:
        pedals_by_t.setdefault(p.source_key, []).append(p)

    existing_map = {t.track_id: t for t in result.tracks}
    all_tids = list(dict.fromkeys([t.track_id for t in result.tracks] + sorted(set(notes_by_t) | set(pedals_by_t))))

    tracks: list[TrackInfo] = []
    for idx, tid in enumerate(all_tids):
        tn = notes_by_t.get(tid, [])
        tp = pedals_by_t.get(tid, [])
        if opts.prune_empty_tracks and not tn and not tp:
            continue
        base = existing_map.get(tid)
        if base is not None:
            tracks.append(
                replace(
                    base,
                    note_count=len(tn),
                    pedal_count=len(tp),
                    has_pitch_bend=any(bool(n.bend_points) for n in tn),
                )
            )
        else:
            tracks.append(
                TrackInfo(
                    track_id=tid,
                    name=f"Track {idx + 1}",
                    note_count=len(tn),
                    pedal_count=len(tp),
                    has_pitch_bend=any(bool(n.bend_points) for n in tn),
                )
            )

    return TranscriptionResult(
        tracks=tuple(tracks),
        notes=notes,
        drums=drums,
        pedals=pedals,
        metadata=result.metadata,
    )
