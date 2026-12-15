"""5-slot compound musical event protocol and symbolic event codecs for Notra."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Sequence

import numpy as np


class EventType(IntEnum):
    PAD = 0
    BOS = 1
    EOS = 2
    TIE_NOTE = 3
    TIE_PEDAL = 4
    TIE_END = 5
    NOTE_ON = 6
    NOTE_OFF = 7
    DRUM_HIT = 8
    PEDAL_CC = 9
    PITCH_BEND = 10


TIME_NA = 1024
TRACK_NA = 32
PITCH_NA = 128
VALUE_NA = 128

# Active slot mask table [16, 5]: which of the 5 slots carry semantics per event_type.
ACTIVE_SLOT_MASK = np.zeros((16, 5), dtype=np.bool_)
for _et, _cols in {
    EventType.BOS: (True, False, False, False, False),
    EventType.EOS: (True, False, False, False, False),
    EventType.TIE_END: (True, False, False, False, False),
    EventType.TIE_NOTE: (True, False, True, True, True),
    EventType.TIE_PEDAL: (True, False, True, True, True),
    EventType.NOTE_ON: (True, True, True, True, True),
    EventType.NOTE_OFF: (True, True, True, True, False),
    EventType.DRUM_HIT: (True, True, False, True, True),
    EventType.PEDAL_CC: (True, True, True, True, True),
    EventType.PITCH_BEND: (True, True, True, True, True),
}.items():
    ACTIVE_SLOT_MASK[int(_et)] = _cols


# 24 canonical physical percussion classes -> GM Channel 10 MIDI note numbers & human labels.
CLASS_TO_GM_DRUM: tuple[int, ...] = (
    36, 38, 37, 39, 42, 44, 46, 43,
    45, 48, 49, 51, 53, 55, 54, 56,
    70, 60, 63, 65, 67, 75, 81, 58,
)

DRUM_CLASS_NAMES: tuple[str, ...] = (
    "Kick",
    "Snare",
    "Side Stick / Rim",
    "Hand Clap",
    "Closed Hi-Hat",
    "Pedal Hi-Hat",
    "Open Hi-Hat",
    "Low / Floor Tom",
    "Mid Tom",
    "High Tom",
    "Crash Cymbal",
    "Ride Cymbal",
    "Ride Bell",
    "Splash / China Cymbal",
    "Tambourine",
    "Cowbell",
    "Shaker / Maracas",
    "Bongo",
    "Conga",
    "Timbale",
    "Agogo",
    "Claves / Woodblock",
    "Triangle",
    "Other Percussion",
)

UNKNOWN_CURATED_ID = 48
UNKNOWN_GM_PROGRAM = 128

# 128 General MIDI program names + index 128 = Unknown / OOD.
GM_PROGRAM_NAMES: tuple[str, ...] = (
    "Acoustic Grand Piano",
    "Bright Acoustic Piano",
    "Electric Grand Piano",
    "Honky-tonk Piano",
    "Electric Piano 1",
    "Electric Piano 2",
    "Harpsichord",
    "Clavinet",
    "Celesta",
    "Glockenspiel",
    "Music Box",
    "Vibraphone",
    "Marimba",
    "Xylophone",
    "Tubular Bells",
    "Dulcimer",
    "Drawbar Organ",
    "Percussive Organ",
    "Rock Organ",
    "Church Organ",
    "Reed Organ",
    "Accordion",
    "Harmonica",
    "Tango Accordion",
    "Acoustic Guitar (nylon)",
    "Acoustic Guitar (steel)",
    "Electric Guitar (jazz)",
    "Electric Guitar (clean)",
    "Electric Guitar (muted)",
    "Overdriven Guitar",
    "Distortion Guitar",
    "Guitar Harmonics",
    "Acoustic Bass",
    "Electric Bass (finger)",
    "Electric Bass (pick)",
    "Fretless Bass",
    "Slap Bass 1",
    "Slap Bass 2",
    "Synth Bass 1",
    "Synth Bass 2",
    "Violin",
    "Viola",
    "Cello",
    "Contrabass",
    "Tremolo Strings",
    "Pizzicato Strings",
    "Orchestral Harp",
    "Timpani",
    "String Ensemble 1",
    "String Ensemble 2",
    "Synth Strings 1",
    "Synth Strings 2",
    "Choir Aahs",
    "Voice Oohs",
    "Synth Choir",
    "Orchestra Hit",
    "Trumpet",
    "Trombone",
    "Tuba",
    "Muted Trumpet",
    "French Horn",
    "Brass Section",
    "Synth Brass 1",
    "Synth Brass 2",
    "Soprano Sax",
    "Alto Sax",
    "Tenor Sax",
    "Baritone Sax",
    "Oboe",
    "English Horn",
    "Bassoon",
    "Clarinet",
    "Piccolo",
    "Flute",
    "Recorder",
    "Pan Flute",
    "Blown Bottle",
    "Shakuhachi",
    "Whistle",
    "Ocarina",
    "Lead 1 (square)",
    "Lead 2 (sawtooth)",
    "Lead 3 (calliope)",
    "Lead 4 (chiff)",
    "Lead 5 (charang)",
    "Lead 6 (voice)",
    "Lead 7 (fifths)",
    "Lead 8 (bass + lead)",
    "Pad 1 (new age)",
    "Pad 2 (warm)",
    "Pad 3 (polysynth)",
    "Pad 4 (choir)",
    "Pad 5 (bowed)",
    "Pad 6 (metallic)",
    "Pad 7 (halo)",
    "Pad 8 (sweep)",
    "FX 1 (rain)",
    "FX 2 (soundtrack)",
    "FX 3 (crystal)",
    "FX 4 (atmosphere)",
    "FX 5 (brightness)",
    "FX 6 (goblins)",
    "FX 7 (echoes)",
    "FX 8 (sci-fi)",
    "Sitar",
    "Banjo",
    "Shamisen",
    "Koto",
    "Kalimba",
    "Bagpipe",
    "Fiddle",
    "Shanai",
    "Tinkle Bell",
    "Agogo",
    "Steel Drums",
    "Woodblock",
    "Taiko Drum",
    "Melodic Tom",
    "Synth Drum",
    "Reverse Cymbal",
    "Guitar Fret Noise",
    "Breath Noise",
    "Seashore",
    "Bird Tweet",
    "Telephone Ring",
    "Helicopter",
    "Applause",
    "Gunshot",
    "Unknown / OOD",
)

# 48 curated practical instrument labels + Unknown / OOD (index 48) for InstrumentMapper.
CURATED_INSTRUMENT_NAMES: tuple[str, ...] = (
    "Acoustic Piano",
    "Electric Piano",
    "Harpsichord / Clavinet",
    "Organ",
    "Accordion",
    "Harmonica",
    "Nylon Acoustic Guitar",
    "Steel Acoustic Guitar",
    "Jazz / Muted Guitar",
    "Clean Electric Guitar",
    "Overdrive / Distortion Guitar",
    "Acoustic Bass",
    "Electric Bass",
    "Fretless Bass",
    "Slap Bass",
    "Synth Bass",
    "Violin",
    "Viola",
    "Cello",
    "Contrabass",
    "Strings Ensemble",
    "Pizzicato / Tremolo Strings",
    "Harp",
    "Lead / Solo Vocals",
    "Choir / Vocal Pad",
    "Trumpet",
    "Muted Trumpet",
    "Trombone",
    "Tuba",
    "French Horn",
    "Brass Section",
    "Soprano / Alto Sax",
    "Tenor / Baritone Sax",
    "Oboe / English Horn",
    "Bassoon",
    "Clarinet",
    "Flute / Piccolo",
    "Recorder / Ethnic Pipe",
    "Synth Lead",
    "Synth Pad",
    "Synth FX / Texture",
    "Vibraphone / Marimba / Xylophone",
    "Celesta / Bells / Music Box",
    "Timpani / Melodic Percussion",
    "Plucked Ethnic",
    "Bowed Ethnic",
    "Reed Ethnic",
    "Orchestra Hit / Sound FX",
    "Unknown / OOD",
)

_CURATED_TO_DEFAULT_GM: tuple[int, ...] = (
    0, 4, 6, 16, 21, 22, 24, 25, 26, 27, 29, 32, 33, 35, 36, 38,
    40, 41, 42, 43, 48, 45, 46, 53, 52, 56, 59, 57, 58, 60, 61, 65,
    66, 68, 70, 71, 73, 74, 80, 89, 96, 11, 8, 47, 104, 110, 109, 55,
    0,
)


def gm_to_curated(gm_program: int) -> int:
    """Deterministically map GM program 0..127 (or 128=Unknown) to curated class 0..48."""
    p = int(gm_program)
    if p < 0 or p >= 128:
        return UNKNOWN_CURATED_ID
    if p in (0, 1, 2, 3):
        return 0
    if p in (4, 5):
        return 1
    if p in (6, 7):
        return 2
    if p in (8, 9, 10, 14):
        return 42
    if p in (11, 12, 13, 15):
        return 41
    if 16 <= p <= 20:
        return 3
    if p in (21, 23):
        return 4
    if p == 22:
        return 5
    if p == 24:
        return 6
    if p == 25:
        return 7
    if p in (26, 28, 31):
        return 8
    if p == 27:
        return 9
    if p in (29, 30):
        return 10
    if p == 32:
        return 11
    if p in (33, 34):
        return 12
    if p == 35:
        return 13
    if p in (36, 37):
        return 14
    if p in (38, 39):
        return 15
    if p == 40:
        return 16
    if p == 41:
        return 17
    if p == 42:
        return 18
    if p == 43:
        return 19
    if p in (44, 45):
        return 21
    if p == 46:
        return 22
    if p == 47:
        return 43
    if 48 <= p <= 51:
        return 20
    if p == 53:
        return 23
    if p in (52, 54):
        return 24
    if p == 55:
        return 47
    if p == 56:
        return 25
    if p == 57:
        return 27
    if p == 58:
        return 28
    if p == 59:
        return 26
    if p == 60:
        return 29
    if 61 <= p <= 63:
        return 30
    if p in (64, 65):
        return 31
    if p in (66, 67):
        return 32
    if p in (68, 69):
        return 33
    if p == 70:
        return 34
    if p == 71:
        return 35
    if p in (72, 73):
        return 36
    if 74 <= p <= 79:
        return 37
    if 80 <= p <= 87:
        return 38
    if 88 <= p <= 95:
        return 39
    if 96 <= p <= 103:
        return 40
    if p in (104, 105, 106, 107, 108):
        return 44
    if p in (109, 111):
        return 46
    if p == 110:
        return 45
    if 112 <= p <= 119:
        return 43
    return 47


def curated_to_default_gm(curated_id: int) -> int:
    cid = int(curated_id)
    if 0 <= cid < len(_CURATED_TO_DEFAULT_GM):
        return _CURATED_TO_DEFAULT_GM[cid]
    return 0


def class_to_gm_drum(drum_class: int) -> int:
    idx = max(0, min(len(CLASS_TO_GM_DRUM) - 1, int(drum_class)))
    return CLASS_TO_GM_DRUM[idx]


def drum_class_name(drum_class: int) -> str:
    idx = max(0, min(len(DRUM_CLASS_NAMES) - 1, int(drum_class)))
    return DRUM_CLASS_NAMES[idx]


def _build_bend_centers() -> np.ndarray:
    """128 monotonic bend centers in cents: fine 6.25c inside [-200, +200], wider out to ±1200c."""
    centers = np.zeros(128, dtype=np.float32)
    centers[32:97] = np.linspace(-200.0, 200.0, 65, dtype=np.float32)
    centers[:32] = np.linspace(-1200.0, -200.0, 33, dtype=np.float32)[:-1]
    centers[97:] = np.linspace(200.0, 1200.0, 32, dtype=np.float32)[1:]
    return centers


BEND_CENTERS_CENTS: np.ndarray = _build_bend_centers()
BEND_ZERO_BIN: int = 64


def quantize_bend_cents(cents: float) -> int:
    clipped = max(-1200.0, min(1200.0, float(cents)))
    return int(np.argmin(np.abs(BEND_CENTERS_CENTS - clipped)))


def dequantize_bend_cents(bin_idx: int) -> float:
    return float(BEND_CENTERS_CENTS[max(0, min(127, int(bin_idx)))])


def quantize_velocity(velocity: int) -> int:
    v = max(1, min(127, int(velocity)))
    return min(31, (v - 1) // 4)


def dequantize_velocity(vel_bin: int) -> int:
    b = max(0, min(31, int(vel_bin)))
    return min(127, b * 4 + 2)


def quantize_pedal(cc_value: int) -> int:
    v = max(0, min(127, int(cc_value)))
    return min(7, v // 16)


def dequantize_pedal(pedal_bin: int) -> int:
    b = max(0, min(7, int(pedal_bin)))
    return 0 if b == 0 else min(127, b * 16 + 15)


@dataclass(frozen=True)
class NoteEvent:
    onset_s: float
    offset_s: float
    pitch: int
    velocity: int = 80
    source_key: str = "track_0"
    bend_points: tuple[tuple[float, float], ...] = ()  # (abs_time_s, cents)


@dataclass(frozen=True)
class DrumEvent:
    onset_s: float
    drum_class: int  # 0..23
    velocity: int = 96


@dataclass(frozen=True)
class PedalEvent:
    time_s: float
    value: int  # CC64 0..127
    source_key: str = "track_0"


@dataclass(frozen=True)
class PerformanceWindow:
    window_start_s: float
    window_duration_s: float = 10.24
    notes: tuple[NoteEvent, ...] = ()
    drums: tuple[DrumEvent, ...] = ()
    pedals: tuple[PedalEvent, ...] = ()
    track_timbres: dict[str, np.ndarray] = field(default_factory=dict)


def decode_window(
    tokens: np.ndarray,
    window_start_s: float = 0.0,
    window_duration_s: float = 10.24,
) -> PerformanceWindow:
    """Decode a `[L, 5]` compound event sequence into a structured `PerformanceWindow`."""
    open_notes: dict[tuple[int, int], list[tuple[float, int, list[tuple[float, float]]]]] = {}
    finished_notes: list[NoteEvent] = []
    drums: list[DrumEvent] = []
    pedals: list[PedalEvent] = []

    t_end = window_start_s + window_duration_s
    for row in tokens:
        et = int(row[0])
        if et in (EventType.PAD, EventType.BOS, EventType.TIE_END):
            continue
        if et == EventType.EOS:
            break
        tb = int(row[1])
        tid = int(row[2])
        pitch = int(row[3])
        val = int(row[4])
        abs_t = window_start_s + (max(0, min(1023, tb)) * 0.01)

        if et == EventType.TIE_NOTE:
            if 0 <= tid < 32 and 0 <= pitch < 128:
                bends: list[tuple[float, float]] = []
                if 0 <= val < 128 and val != BEND_ZERO_BIN:
                    bends.append((window_start_s, dequantize_bend_cents(val)))
                open_notes.setdefault((tid, pitch), []).append((window_start_s - 0.01, 80, bends))
        elif et == EventType.TIE_PEDAL:
            if 0 <= tid < 32 and 0 <= val < 8:
                pedals.append(PedalEvent(window_start_s, dequantize_pedal(val), f"track_{tid}"))
        elif et == EventType.NOTE_ON:
            if 0 <= tid < 32 and 0 <= pitch < 128 and 0 <= tb < 1024:
                vel = dequantize_velocity(val if 0 <= val < 32 else 20)
                open_notes.setdefault((tid, pitch), []).append((abs_t, vel, []))
        elif et == EventType.NOTE_OFF:
            key = (tid, pitch)
            if key in open_notes and open_notes[key] and 0 <= tb < 1024:
                onset_s, vel, bends = open_notes[key].pop(0)
                offset_s = max(onset_s + 0.01, abs_t)
                finished_notes.append(
                    NoteEvent(
                        onset_s=onset_s,
                        offset_s=offset_s,
                        pitch=pitch,
                        velocity=vel,
                        source_key=f"track_{tid}",
                        bend_points=tuple(bends),
                    )
                )
        elif et == EventType.PITCH_BEND:
            key = (tid, pitch)
            if key in open_notes and open_notes[key] and 0 <= tb < 1024 and 0 <= val < 128:
                open_notes[key][-1][2].append((abs_t, dequantize_bend_cents(val)))
        elif et == EventType.DRUM_HIT:
            if 0 <= tb < 1024 and 0 <= pitch < 24:
                vel = dequantize_velocity(val if 0 <= val < 32 else 24)
                drums.append(DrumEvent(onset_s=abs_t, drum_class=pitch, velocity=vel))
        elif et == EventType.PEDAL_CC:
            if 0 <= tid < 32 and 0 <= tb < 1024 and 0 <= val < 8:
                pedals.append(PedalEvent(abs_t, dequantize_pedal(val), f"track_{tid}"))

    for (tid, pitch), stack in open_notes.items():
        for onset_s, vel, bends in stack:
            finished_notes.append(
                NoteEvent(
                    onset_s=onset_s,
                    offset_s=max(onset_s + 0.01, t_end),
                    pitch=pitch,
                    velocity=vel,
                    source_key=f"track_{tid}",
                    bend_points=tuple(bends),
                )
            )

    finished_notes.sort(key=lambda n: (n.onset_s, n.source_key, n.pitch))
    drums.sort(key=lambda d: (d.onset_s, d.drum_class))
    pedals.sort(key=lambda p: (p.time_s, p.source_key))
    return PerformanceWindow(
        window_start_s=window_start_s,
        window_duration_s=window_duration_s,
        notes=tuple(finished_notes),
        drums=tuple(drums),
        pedals=tuple(pedals),
    )


def syntax_violation_rate(tokens: Sequence[Sequence[int]] | np.ndarray) -> float:
    """Compute syntax violation rate of a `[L, 5]` sampled trajectory."""
    open_counts: dict[tuple[int, int], int] = {}
    last_time = -1
    violations = 0
    total_events = 0
    saw_eos = False
    in_tie = True

    for row in tokens:
        et = int(row[0])
        if et == EventType.PAD:
            break
        if et == EventType.BOS:
            continue
        if et == EventType.TIE_END:
            in_tie = False
            continue
        if et == EventType.EOS:
            saw_eos = True
            break
        total_events += 1
        tb, tid, pitch, val = int(row[1]), int(row[2]), int(row[3]), int(row[4])

        if et in (EventType.TIE_NOTE, EventType.TIE_PEDAL):
            if not in_tie:
                violations += 1
            if et == EventType.TIE_NOTE and 0 <= tid < 32 and 0 <= pitch < 128:
                open_counts[(tid, pitch)] = open_counts.get((tid, pitch), 0) + 1
            continue

        if in_tie:
            violations += 1
            in_tie = False

        if not (0 <= tb < 1024):
            violations += 1
        elif tb < last_time:
            violations += 1
        else:
            last_time = tb

        if et == EventType.NOTE_ON:
            if not (0 <= tid < 32 and 0 <= pitch < 128 and 0 <= val < 32):
                violations += 1
            else:
                open_counts[(tid, pitch)] = open_counts.get((tid, pitch), 0) + 1
        elif et == EventType.NOTE_OFF:
            key = (tid, pitch)
            if open_counts.get(key, 0) <= 0:
                violations += 1
            else:
                open_counts[key] -= 1
        elif et == EventType.DRUM_HIT:
            if not (0 <= pitch < 24 and 0 <= val < 32):
                violations += 1
        elif et == EventType.PEDAL_CC:
            if not (0 <= tid < 32 and 0 <= val < 8):
                violations += 1
        elif et == EventType.PITCH_BEND:
            if not (0 <= tid < 32 and 0 <= pitch < 128 and 0 <= val < 128):
                violations += 1

    if not saw_eos:
        violations += 1
    return float(violations) / max(1, total_events + 1)
