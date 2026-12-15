"""Standard MIDI 1.0 (multi-track & split per-track) and True MPE MIDI exporters."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

import mido

from ..ir import TrackInfo, TranscriptionResult
from ..protocol import DrumEvent, NoteEvent, class_to_gm_drum


def _sec_to_tick(sec: float, ticks_per_beat: int, tempo: int) -> int:
    return max(0, int(round(mido.second2tick(max(0.0, float(sec)), ticks_per_beat, tempo))))


def _cents_to_pitchwheel(cents: float, bend_range_semitones: float) -> int:
    max_cents = max(100.0, float(bend_range_semitones) * 100.0)
    scaled = (float(cents) / max_cents) * 8192.0
    return max(-8192, min(8191, int(round(scaled))))


def _rpn_pitch_bend_range_msgs(channel: int, semitones: int) -> list[mido.Message]:
    st = max(1, min(96, int(semitones)))
    return [
        mido.Message("control_change", channel=channel, control=101, value=0, time=0),
        mido.Message("control_change", channel=channel, control=100, value=0, time=0),
        mido.Message("control_change", channel=channel, control=6, value=st, time=0),
        mido.Message("control_change", channel=channel, control=38, value=0, time=0),
        mido.Message("control_change", channel=channel, control=101, value=127, time=0),
        mido.Message("control_change", channel=channel, control=100, value=127, time=0),
    ]


def _rpn_mpe_zone_msgs(master_channel: int, num_member_channels: int) -> list[mido.Message]:
    """MMA MPE v1.0 RPN 0x0006 (MCM) Zone configuration sequence."""
    n_mem = max(0, min(15, int(num_member_channels)))
    return [
        mido.Message("control_change", channel=master_channel, control=101, value=0, time=0),
        mido.Message("control_change", channel=master_channel, control=100, value=6, time=0),
        mido.Message("control_change", channel=master_channel, control=6, value=n_mem, time=0),
        mido.Message("control_change", channel=master_channel, control=38, value=0, time=0),
        mido.Message("control_change", channel=master_channel, control=101, value=127, time=0),
        mido.Message("control_change", channel=master_channel, control=100, value=127, time=0),
    ]


def _build_meta_track(result: TranscriptionResult, *, bpm: float) -> tuple[mido.MidiTrack, int]:
    tempo = mido.bpm2tempo(bpm)
    meta_track = mido.MidiTrack()
    meta_track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    meta_track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    meta_track.append(
        mido.MetaMessage(
            "text",
            text=f"Notra {result.metadata.notra_version} | model={result.metadata.model_id}",
            time=0,
        )
    )
    meta_track.append(mido.MetaMessage("copyright", text=result.metadata.copyright_notice, time=0))
    return meta_track, tempo


def _build_drum_track(drums: Iterable[DrumEvent], *, ticks_per_beat: int, tempo: int) -> Optional[mido.MidiTrack]:
    drum_list = list(drums)
    if not drum_list:
        return None
    events: list[tuple[int, int, mido.Message]] = []
    for d in drum_list:
        gm_note = class_to_gm_drum(d.drum_class)
        t_on = _sec_to_tick(d.onset_s, ticks_per_beat, tempo)
        t_off = t_on + max(1, _sec_to_tick(0.05, ticks_per_beat, tempo))
        vel = max(1, min(127, int(d.velocity)))
        events.append((t_on, 2, mido.Message("note_on", channel=9, note=gm_note, velocity=vel, time=0)))
        events.append((t_off, 1, mido.Message("note_off", channel=9, note=gm_note, velocity=0, time=0)))

    events.sort(key=lambda e: (e[0], e[1]))
    trk = mido.MidiTrack()
    trk.append(mido.MetaMessage("track_name", name="Drums", time=0))
    prev_t = 0
    for tick, _, msg in events:
        trk.append(msg.copy(time=tick - prev_t))
        prev_t = tick
    trk.append(mido.MetaMessage("end_of_track", time=0))
    return trk


def _auto_bend_range(notes: Iterable[NoteEvent], default_semitones: int = 2) -> int:
    max_abs = 0.0
    for n in notes:
        for _, c in n.bend_points:
            if abs(c) > max_abs:
                max_abs = abs(c)
    if max_abs <= default_semitones * 100.0 + 1e-3:
        return default_semitones
    return 12


def to_standard_midi(
    result: TranscriptionResult,
    *,
    ticks_per_beat: int = 480,
    bpm: Optional[float] = None,
    bend_range_semitones: Optional[int] = None,
) -> mido.MidiFile:
    """Export `TranscriptionResult` to Standard MIDI 1.0 (SMF Type 1, multi-track)."""
    eff_bpm = float(result.metadata.bpm if bpm is None else bpm)
    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    meta_track, tempo = _build_meta_track(result, bpm=eff_bpm)
    mid.tracks.append(meta_track)

    notes_by_track = result.notes_by_track()
    pedals_by_track = result.pedals_by_track()
    track_meta = result.track_map()
    all_track_ids = sorted(set(notes_by_track) | set(pedals_by_track))

    non_drum_channels = [c for c in range(16) if c != 9]
    for idx, tid in enumerate(all_track_ids):
        t_notes = notes_by_track.get(tid, [])
        t_pedals = pedals_by_track.get(tid, [])
        if not t_notes and not t_pedals:
            continue

        info: Optional[TrackInfo] = track_meta.get(tid)
        trk_name = info.name if info is not None else tid
        prog = max(0, min(127, int(info.gm_program))) if info is not None else 0
        ch = non_drum_channels[idx % len(non_drum_channels)]
        br = int(bend_range_semitones) if bend_range_semitones is not None else _auto_bend_range(t_notes, 2)

        events: list[tuple[int, int, int, mido.Message]] = []
        seq = 0

        def _push(tick: int, prio: int, msg: mido.Message) -> None:
            nonlocal seq
            events.append((tick, prio, seq, msg))
            seq += 1

        _push(0, 0, mido.Message("program_change", channel=ch, program=prog, time=0))
        if any(n.bend_points for n in t_notes):
            for rmsg in _rpn_pitch_bend_range_msgs(ch, br):
                _push(0, 1, rmsg)

        for p in t_pedals:
            _push(
                _sec_to_tick(p.time_s, ticks_per_beat, tempo),
                2,
                mido.Message("control_change", channel=ch, control=64, value=max(0, min(127, int(p.value))), time=0),
            )

        for n in t_notes:
            t_on = _sec_to_tick(n.onset_s, ticks_per_beat, tempo)
            t_off = max(t_on + 1, _sec_to_tick(n.offset_s, ticks_per_beat, tempo))
            vel = max(1, min(127, int(n.velocity)))
            _push(t_on, 4, mido.Message("note_on", channel=ch, note=int(n.pitch), velocity=vel, time=0))
            _push(t_off, 3, mido.Message("note_off", channel=ch, note=int(n.pitch), velocity=0, time=0))
            if n.bend_points:
                for bt, bc in n.bend_points:
                    pw = _cents_to_pitchwheel(bc, br)
                    _push(_sec_to_tick(bt, ticks_per_beat, tempo), 5, mido.Message("pitchwheel", channel=ch, pitch=pw, time=0))
                # Return channel bend to center at note_off for clean MIDI 1.0 playback
                _push(t_off, 3, mido.Message("pitchwheel", channel=ch, pitch=0, time=0))

        events.sort(key=lambda e: (e[0], e[1], e[2]))
        trk = mido.MidiTrack()
        trk.append(mido.MetaMessage("track_name", name=trk_name, time=0))
        prev_t = 0
        for tick, _, _, msg in events:
            trk.append(msg.copy(time=tick - prev_t))
            prev_t = tick
        trk.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(trk)

    drum_trk = _build_drum_track(result.drums, ticks_per_beat=ticks_per_beat, tempo=tempo)
    if drum_trk is not None:
        mid.tracks.append(drum_trk)

    return mid


def export_standard_midi(
    result: TranscriptionResult,
    output_path: str | Path,
    *,
    ticks_per_beat: int = 480,
    bpm: Optional[float] = None,
    bend_range_semitones: Optional[int] = None,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid = to_standard_midi(
        result,
        ticks_per_beat=ticks_per_beat,
        bpm=bpm,
        bend_range_semitones=bend_range_semitones,
    )
    mid.save(str(out))
    return out


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return cleaned or "track"


def export_split_midi(
    result: TranscriptionResult,
    output_dir: str | Path,
    *,
    ticks_per_beat: int = 480,
    bpm: Optional[float] = None,
) -> list[Path]:
    """Export each pitched track (and drums, if present) as an independent `.mid` file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    notes_by_track = result.notes_by_track()
    pedals_by_track = result.pedals_by_track()
    track_meta = result.track_map()

    for idx, tid in enumerate(sorted(set(notes_by_track) | set(pedals_by_track))):
        t_notes = notes_by_track.get(tid, [])
        t_pedals = pedals_by_track.get(tid, [])
        if not t_notes and not t_pedals:
            continue
        info = track_meta.get(tid)
        slug = _safe_slug(info.name if info is not None else tid)
        single = TranscriptionResult(
            tracks=((info,) if info is not None else ()),
            notes=tuple(t_notes),
            drums=(),
            pedals=tuple(t_pedals),
            metadata=result.metadata,
        )
        p = out_dir / f"{idx:02d}_{slug}.mid"
        export_standard_midi(single, p, ticks_per_beat=ticks_per_beat, bpm=bpm)
        written.append(p)

    if result.drums:
        drum_only = TranscriptionResult(
            tracks=(),
            notes=(),
            drums=result.drums,
            pedals=(),
            metadata=result.metadata,
        )
        p = out_dir / "drums.mid"
        export_standard_midi(drum_only, p, ticks_per_beat=ticks_per_beat, bpm=bpm)
        written.append(p)

    return written


def to_mpe_midi(
    result: TranscriptionResult,
    *,
    ticks_per_beat: int = 480,
    bpm: Optional[float] = None,
    bend_range_semitones: int = 12,
    include_drums: bool = True,
) -> mido.MidiFile:
    """Export `TranscriptionResult` to True MPE MIDI (MMA MPE v1.0 Lower Zone).

    Allocates active notes dynamically across MPE Member Channels so overlapping polyphonic
    notes preserve independent per-note pitch bends without channel clobbering.
    When `include_drums=True` and drums exist, Member Channels reserve Ch.10 (index 9) for drums
    (using 8 Member Channels: 2..9) for clean DAW compatibility; otherwise all 15 Member Channels
    (2..16) are available.
    """
    eff_bpm = float(result.metadata.bpm if bpm is None else bpm)
    br = max(2, min(96, int(bend_range_semitones)))
    has_drums = bool(include_drums and result.drums)

    # MPE Lower Zone: Master = channel 0 (MIDI Ch.1); Member channels = contiguous 1..N
    # Keep member channels strictly contiguous per MMA MPE v1.0 spec (1..8 if Ch.10 drums present, else 1..15)
    member_channels = list(range(1, 9)) if has_drums else list(range(1, 16))
    master_ch = 0

    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    meta_track, tempo = _build_meta_track(result, bpm=eff_bpm)
    mid.tracks.append(meta_track)

    # Master MPE Zone Setup track (MCM + Master/Member Pitch Bend Sensitivity + Master Pedals)
    setup_events: list[tuple[int, int, int, mido.Message]] = []
    s_seq = 0

    def _push_setup(tick: int, prio: int, msg: mido.Message) -> None:
        nonlocal s_seq
        setup_events.append((tick, prio, s_seq, msg))
        s_seq += 1

    for msg in _rpn_mpe_zone_msgs(master_ch, len(member_channels)):
        _push_setup(0, 0, msg)
    for msg in _rpn_pitch_bend_range_msgs(master_ch, 2):
        _push_setup(0, 1, msg)
    for mch in member_channels:
        for msg in _rpn_pitch_bend_range_msgs(mch, br):
            _push_setup(0, 2, msg)

    # First track's program on master channel as zone default
    if result.tracks:
        prog0 = max(0, min(127, int(result.tracks[0].gm_program)))
        _push_setup(0, 3, mido.Message("program_change", channel=master_ch, program=prog0, time=0))

    # MPE spec places Zone-wide sustain pedal (CC64) on Master Channel
    for p in result.pedals:
        _push_setup(
            _sec_to_tick(p.time_s, ticks_per_beat, tempo),
            4,
            mido.Message("control_change", channel=master_ch, control=64, value=max(0, min(127, int(p.value))), time=0),
        )

    setup_events.sort(key=lambda e: (e[0], e[1], e[2]))
    mpe_master_trk = mido.MidiTrack()
    mpe_master_trk.append(mido.MetaMessage("track_name", name="MPE Zone Master", time=0))
    prev_t = 0
    for tick, _, _, msg in setup_events:
        mpe_master_trk.append(msg.copy(time=tick - prev_t))
        prev_t = tick
    mpe_master_trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(mpe_master_trk)

    # Dynamic MPE voice allocator shared across pitched notes (LRU channel reuse, never clobbering active bends)
    notes_by_track = result.notes_by_track()
    track_meta = result.track_map()

    # Track when each member channel becomes free (tick) and last-used order
    free_at: dict[int, int] = {ch: -1 for ch in member_channels}
    last_used: dict[int, int] = {ch: idx for idx, ch in enumerate(member_channels)}
    alloc_counter = len(member_channels)

    def _allocate_channel(t_on: int, t_off: int) -> int:
        nonlocal alloc_counter
        free_cands = [ch for ch in member_channels if free_at[ch] <= t_on]
        if free_cands:
            chosen = min(free_cands, key=lambda c: last_used[c])
        else:
            # Polyphony exceeds member channel count: steal channel finishing earliest
            chosen = min(member_channels, key=lambda c: (free_at[c], last_used[c]))
        free_at[chosen] = t_off
        alloc_counter += 1
        last_used[chosen] = alloc_counter
        return chosen

    for tid in sorted(notes_by_track):
        t_notes = sorted(notes_by_track[tid], key=lambda n: (n.onset_s, n.pitch))
        if not t_notes:
            continue
        info = track_meta.get(tid)
        trk_name = f"{info.name} [MPE]" if info is not None else f"{tid} [MPE]"

        events: list[tuple[int, int, int, mido.Message]] = []
        seq = 0

        def _push(tick: int, prio: int, msg: mido.Message) -> None:
            nonlocal seq
            events.append((tick, prio, seq, msg))
            seq += 1

        for n in t_notes:
            t_on = _sec_to_tick(n.onset_s, ticks_per_beat, tempo)
            t_off = max(t_on + 1, _sec_to_tick(n.offset_s, ticks_per_beat, tempo))
            ch = _allocate_channel(t_on, t_off)
            vel = max(1, min(127, int(n.velocity)))

            # Per MPE spec: set initial pitch bend right before note_on
            init_cents = 0.0
            later_bends: list[tuple[float, float]] = []
            for bt, bc in n.bend_points:
                if abs(bt - n.onset_s) <= 0.005:
                    init_cents = bc
                else:
                    later_bends.append((bt, bc))

            _push(t_on, 1, mido.Message("pitchwheel", channel=ch, pitch=_cents_to_pitchwheel(init_cents, br), time=0))
            _push(t_on, 2, mido.Message("note_on", channel=ch, note=int(n.pitch), velocity=vel, time=0))
            for bt, bc in later_bends:
                tb = max(t_on, min(t_off, _sec_to_tick(bt, ticks_per_beat, tempo)))
                _push(tb, 3, mido.Message("pitchwheel", channel=ch, pitch=_cents_to_pitchwheel(bc, br), time=0))
            _push(t_off, 0, mido.Message("note_off", channel=ch, note=int(n.pitch), velocity=0, time=0))

        events.sort(key=lambda e: (e[0], e[1], e[2]))
        trk = mido.MidiTrack()
        trk.append(mido.MetaMessage("track_name", name=trk_name, time=0))
        prev_t = 0
        for tick, _, _, msg in events:
            trk.append(msg.copy(time=tick - prev_t))
            prev_t = tick
        trk.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(trk)

    if has_drums:
        drum_trk = _build_drum_track(result.drums, ticks_per_beat=ticks_per_beat, tempo=tempo)
        if drum_trk is not None:
            mid.tracks.append(drum_trk)

    return mid


def export_mpe_midi(
    result: TranscriptionResult,
    output_path: str | Path,
    *,
    ticks_per_beat: int = 480,
    bpm: Optional[float] = None,
    bend_range_semitones: int = 12,
    include_drums: bool = True,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid = to_mpe_midi(
        result,
        ticks_per_beat=ticks_per_beat,
        bpm=bpm,
        bend_range_semitones=bend_range_semitones,
        include_drums=include_drums,
    )
    mid.save(str(out))
    return out


def export_split_mpe(
    result: TranscriptionResult,
    output_dir: str | Path,
    *,
    ticks_per_beat: int = 480,
    bpm: Optional[float] = None,
    bend_range_semitones: int = 12,
) -> list[Path]:
    """Export each pitched track as an independent 15-voice MPE `.mpe.mid` (plus `drums.mid`)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    notes_by_track = result.notes_by_track()
    pedals_by_track = result.pedals_by_track()
    track_meta = result.track_map()

    for idx, tid in enumerate(sorted(set(notes_by_track) | set(pedals_by_track))):
        t_notes = notes_by_track.get(tid, [])
        t_pedals = pedals_by_track.get(tid, [])
        if not t_notes and not t_pedals:
            continue
        info = track_meta.get(tid)
        slug = _safe_slug(info.name if info is not None else tid)
        single = TranscriptionResult(
            tracks=((info,) if info is not None else ()),
            notes=tuple(t_notes),
            drums=(),
            pedals=tuple(t_pedals),
            metadata=result.metadata,
        )
        p = out_dir / f"{idx:02d}_{slug}.mpe.mid"
        export_mpe_midi(
            single,
            p,
            ticks_per_beat=ticks_per_beat,
            bpm=bpm,
            bend_range_semitones=bend_range_semitones,
            include_drums=False,
        )
        written.append(p)

    if result.drums:
        drum_only = TranscriptionResult(
            tracks=(),
            notes=(),
            drums=result.drums,
            pedals=(),
            metadata=result.metadata,
        )
        p = out_dir / "drums.mid"
        export_standard_midi(drum_only, p, ticks_per_beat=ticks_per_beat, bpm=bpm)
        written.append(p)

    return written
