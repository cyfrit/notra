# Notra Output Formats Specification

All Notra exporters consume the decoupled Intermediate Representation `TranscriptionResult` ([notra/ir.py](../notra/ir.py)). You can export directly during `notra transcribe`, or re-export offline from a saved `.json` file via `notra convert`.

---

## 1. Standard MIDI 1.0 (`midi` → `.mid`)

- **Format:** SMF Type 1 (multi-track), default `480` ticks/beat.
- **Track layout:**
  - Track 0: Tempo (`set_tempo`), time signature (`4/4`), Notra version/model text meta-event, and provenance `copyright` meta-event.
  - Tracks 1..K: One MIDI track per pitched instrument track, carrying `track_name`, `program_change` (GM 0..127), `control_change` CC64 sustain pedal (8-level half-pedaling), `note_on`/`note_off` (velocity 1..127), and channel-level `pitchwheel` with automatic RPN Pitch Bend Sensitivity (`±2` semitones by default, auto-expanded to `±12` if wider bends appear).
  - Final Track (if drums present): GM Channel 10 (`channel=9`) percussion mapped from Notra's 24 physical drum classes.
- **Split per-track MIDI (`--split-tracks`):**
  - Writes `<stem>_tracks/00_<track_name>.mid`, `01_...mid`, and `drums.mid`, ready to drag individual stems directly into a DAW.

---

## 2. True MPE MIDI (`mpe` → `.mpe.mid`)

Designed to preserve Notra's native **Per-Note Pitch Bend** (±12 semitones, 6.25-cent precision inside ±2 semitones) without polyphonic channel clobbering.

- **MMA MPE v1.0 Compliance:**
  - Lower Zone Master Channel = MIDI Ch. 1 (`channel=0`): emits RPN `0x0006` (MCM Zone configuration), Master pitch-bend range (`±2` st), and zone-wide CC64 sustain pedal.
  - Member Channels = contiguous MIDI Ch. 2..16 (`1..15`, or `1..8` when Channel 10 drums are bundled in the same file): each receives RPN `0x0000` pitch-bend range (`±12` st default, configurable via `--mpe-bend-range`).
  - **Dynamic LRU Voice Allocator:** Simultaneous overlapping notes on the same track are allocated distinct Member Channels so opposing bends (e.g., guitar double-stops, sliding strings, polyphonic synth leads) remain completely independent.
- **Split per-track MPE (`--formats mpe --split-tracks`):**
  - Writes `<stem>_mpe_tracks/00_<track_name>.mpe.mid`, dedicating all **15 MPE Member Channels** exclusively to each pitched instrument track!

---

## 3. Lossless JSON (`json` → `.json`)

Schema identifier: `"schema_version": "notra.transcription.v1"`.

```json
{
  "schema_version": "notra.transcription.v1",
  "metadata": {
    "notra_version": "0.1.0",
    "model_id": "notra-1",
    "weights_license": "Notra-Model-License-1.0",
    "sample_rate": 32000,
    "duration_s": 182.4,
    "bpm": 120.0,
    "num_windows": 23,
    "truncated_windows": 0,
    "copyright_notice": "..."
  },
  "summary": { "num_tracks": 4, "num_notes": 1280, "num_drums": 420, "num_pedals": 64, "num_bends": 95 },
  "tracks": [
    {
      "track_id": "track_0",
      "name": "Clean Electric Guitar (1)",
      "gm_program": 27,
      "curated_class_id": 9,
      "curated_class_name": "Clean Electric Guitar",
      "confidence": 0.92,
      "note_count": 310,
      "pedal_count": 0,
      "has_pitch_bend": true
    }
  ],
  "notes": [
    {
      "track_id": "track_0",
      "onset_s": 0.1,
      "offset_s": 1.0,
      "pitch": 60,
      "velocity": 90,
      "bend_points": [[0.3, 200.0], [0.6, 400.0]]
    }
  ],
  "drums": [
    { "onset_s": 0.0, "drum_class": 0, "drum_name": "Kick", "gm_note": 36, "velocity": 110 }
  ],
  "pedals": [
    { "track_id": "track_0", "time_s": 0.05, "cc": 64, "value": 127 }
  ]
}
```

Reload any `.json` back into Python with `notra.load_json("song.json")` or convert from CLI via `notra convert song.json -f midi,mpe,csv --split-tracks --preview-wav`.

---

## 4. Tabular CSV (`csv` → `.csv`)

Chronologically sorted flat event table for MIR evaluation, Python/pandas analysis, or Sonic Visualiser annotation overlays:

```text
event_type,track_id,onset_s,offset_s,pitch_or_class,label,velocity_or_value,bend_count
```

---

## 5. Audio Audition Preview (`--preview-wav` → `.preview.wav`)

Zero-dependency stereo WAV preview rendered directly from `TranscriptionResult` (additive multi-harmonic pitched voices with real-time per-note pitch-bend interpolation + synthesized kick/snare/hi-hat/percussion). Useful for instant ear-checks without installing FluidSynth or SoundFonts.
