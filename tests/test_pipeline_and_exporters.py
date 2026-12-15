"""Unit tests for audio loading, sliding-window stitching, exporters (MIDI/MPE/JSON/CSV), and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file

from notra.audio import load_audio_stereo
from notra.cli import main as cli_main
from notra.config import notra_tiny_config
from notra.exporters import export_result, to_mpe_midi, to_standard_midi
from notra.ir import TrackInfo, TranscriptionMetadata, TranscriptionResult
from notra.model.notra_model import NotraModel
from notra.pipeline import NotraTranscriber, TranscribeOptions
from notra.protocol import DrumEvent, NoteEvent, PedalEvent, PerformanceWindow
from notra.stitching import stitch_sliding_windows


def _make_sample_result() -> TranscriptionResult:
    tracks = (
        TrackInfo(
            track_id="track_0",
            name="Clean Electric Guitar (1)",
            gm_program=27,
            curated_class_id=9,
            curated_class_name="Clean Electric Guitar",
            confidence=0.92,
            note_count=2,
            pedal_count=2,
            has_pitch_bend=True,
            timbre_embedding=(0.5, 0.5, 0.5, 0.5),
        ),
        TrackInfo(
            track_id="track_1",
            name="Acoustic Bass (2)",
            gm_program=32,
            curated_class_id=11,
            curated_class_name="Acoustic Bass",
            confidence=0.88,
            note_count=1,
            pedal_count=0,
            has_pitch_bend=False,
        ),
    )
    # Two simultaneous overlapping notes on track_0 with OPPOSITE pitch bends!
    notes = (
        NoteEvent(
            onset_s=0.10,
            offset_s=1.00,
            pitch=60,
            velocity=90,
            source_key="track_0",
            bend_points=((0.30, +200.0), (0.60, +400.0)),
        ),
        NoteEvent(
            onset_s=0.10,
            offset_s=1.00,
            pitch=64,
            velocity=85,
            source_key="track_0",
            bend_points=((0.30, -200.0), (0.60, -400.0)),
        ),
        NoteEvent(
            onset_s=0.00,
            offset_s=0.80,
            pitch=40,
            velocity=100,
            source_key="track_1",
        ),
    )
    drums = (
        DrumEvent(onset_s=0.00, drum_class=0, velocity=110),
        DrumEvent(onset_s=0.50, drum_class=1, velocity=100),
    )
    pedals = (
        PedalEvent(time_s=0.05, value=127, source_key="track_0"),
        PedalEvent(time_s=0.95, value=0, source_key="track_0"),
    )
    return TranscriptionResult(
        tracks=tracks,
        notes=notes,
        drums=drums,
        pedals=pedals,
        metadata=TranscriptionMetadata(duration_s=1.2, bpm=120.0, num_windows=1),
    )


def test_standard_midi_and_split_export(tmp_path: Path) -> None:
    res = _make_sample_result()
    mid = to_standard_midi(res)
    # Meta + 2 pitched tracks + 1 drum track
    assert len(mid.tracks) == 4
    meta_msgs = [m for m in mid.tracks[0] if m.is_meta]
    assert any(m.type == "copyright" and "Notra" in m.text for m in meta_msgs)

    written = export_result(res, tmp_path / "demo", formats=("midi", "mpe", "json", "csv"), split_tracks=True)
    assert Path(written["midi"]).is_file()
    assert Path(written["mpe"]).is_file()
    assert Path(written["json"]).is_file()
    assert Path(written["csv"]).is_file()
    split_files = written["split_midi"]
    assert isinstance(split_files, list)
    assert len(split_files) == 3  # 2 pitched tracks + drums.mid

    # Validate JSON payload
    payload = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
    assert payload["schema_version"] == "notra.transcription.v1"
    assert len(payload["notes"]) == 3
    assert len(payload["drums"]) == 2
    assert len(payload["pedals"]) == 2
    assert "copyright" in payload["metadata"]["copyright_notice"].lower()

    # Validate CSV payload
    with Path(written["csv"]).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7  # 3 notes + 2 drums + 2 pedals
    onsets = [float(r["onset_s"]) for r in rows]
    assert onsets == sorted(onsets)


def test_mpe_dynamic_voice_allocation_preserves_independent_bends() -> None:
    res = _make_sample_result()
    mpe = to_mpe_midi(res, bend_range_semitones=12, include_drums=True)

    # Verify MPE Lower Zone RPN 0x0006 (MCM) on Master Channel 0
    master_cc = [(m.control, m.value) for m in mpe.tracks[1] if not m.is_meta and m.type == "control_change" and m.channel == 0]
    assert (101, 0) in master_cc and (100, 6) in master_cc and (6, 8) in master_cc

    # Find the track_0 MPE track and confirm the two simultaneous notes got DISTINCT member channels
    guitar_trk = [t for t in mpe.tracks if any(m.is_meta and m.type == "track_name" and "Guitar" in m.name for m in t)][0]
    note_ons = [m for m in guitar_trk if not m.is_meta and m.type == "note_on"]
    assert len(note_ons) == 2
    ch_by_pitch = {m.note: m.channel for m in note_ons}
    assert ch_by_pitch[60] != ch_by_pitch[64], "Simultaneous bent notes must not share an MPE channel!"
    assert 1 <= ch_by_pitch[60] <= 8 and 1 <= ch_by_pitch[64] <= 8

    # Confirm pitch bends went to their respective channels with opposite signs
    pw_60 = [m.pitch for m in guitar_trk if not m.is_meta and m.type == "pitchwheel" and m.channel == ch_by_pitch[60] and m.pitch != 0]
    pw_64 = [m.pitch for m in guitar_trk if not m.is_meta and m.type == "pitchwheel" and m.channel == ch_by_pitch[64] and m.pitch != 0]
    assert all(p > 0 for p in pw_60) and len(pw_60) == 2
    assert all(p < 0 for p in pw_64) and len(pw_64) == 2


def test_audio_resample_and_song_level_loudness(tmp_path: Path) -> None:
    sr_in = 44_100
    t = np.linspace(0.0, 1.0, sr_in, endpoint=False, dtype=np.float32)
    # Soft first half, loud second half -> song-level norm must preserve amplitude ratio!
    sig = np.concatenate([0.05 * np.sin(2 * np.pi * 440 * t[: sr_in // 2]), 0.50 * np.sin(2 * np.pi * 440 * t[sr_in // 2 :])])
    wav_path = tmp_path / "dyn.wav"
    sf.write(str(wav_path), sig, sr_in)

    wf, dur = load_audio_stereo(wav_path, target_sr=32_000, normalize_loudness=True)
    assert wf.shape[0] == 2
    assert abs(dur - 1.0) < 0.01
    rms_first = float(np.sqrt(np.mean(wf[:, : wf.shape[1] // 2] ** 2)))
    rms_second = float(np.sqrt(np.mean(wf[:, wf.shape[1] // 2 :] ** 2)))
    ratio = rms_second / max(rms_first, 1e-8)
    assert 9.0 < ratio < 11.0, f"Song-level normalization distorted dynamics ratio: {ratio}"


def test_sliding_window_stitching_merges_ties_and_aligns_tracks() -> None:
    # Window 0: [0.0, 10.24], Window 1: [8.0, 18.24] -> midpoint cut = 9.12s
    w0 = PerformanceWindow(
        window_start_s=0.0,
        window_duration_s=10.24,
        notes=(
            NoteEvent(1.0, 2.0, 60, 80, "track_0"),
            NoteEvent(8.5, 10.24, 64, 82, "track_0"),  # sustained across boundary!
            NoteEvent(8.6, 9.0, 40, 90, "track_1"),
        ),
    )
    # Window 1 swaps local track IDs (`track_0` is bass, `track_1` is guitar)
    w1 = PerformanceWindow(
        window_start_s=8.0,
        window_duration_s=10.24,
        notes=(
            NoteEvent(8.5, 11.5, 64, 82, "track_1"),  # matches w0 track_0!
            NoteEvent(8.6, 9.0, 40, 90, "track_0"),  # matches w0 track_1!
            NoteEvent(12.0, 13.0, 67, 85, "track_1"),
        ),
    )
    t0 = np.zeros((4, 8), dtype=np.float32)
    t0[0, 0] = 1.0  # guitar timbre
    t0[1, 1] = 1.0  # bass timbre
    t1 = np.zeros((4, 8), dtype=np.float32)
    t1[0, 1] = 1.0  # bass timbre (swapped!)
    t1[1, 0] = 1.0  # guitar timbre (swapped!)

    stitched = stitch_sliding_windows([(0.0, w0), (8.0, w1)], win_timbres=[t0, t1], window_s=10.24, total_dur_s=15.0)
    notes = stitched.window.notes
    # Note (8.5 -> 11.5) should be merged cleanly into 1 sustained note without duplication!
    p64 = [n for n in notes if n.pitch == 64]
    assert len(p64) == 1
    assert abs(p64[0].onset_s - 8.5) < 1e-3 and abs(p64[0].offset_s - 11.5) < 1e-3
    # Note 67 (in window 1's local track_1) must align to the SAME global track as note 60 (window 0's track_0)!
    p60 = [n for n in notes if n.pitch == 60][0]
    p67 = [n for n in notes if n.pitch == 67][0]
    assert p60.source_key == p67.source_key


def test_end_to_end_transcriber_and_cli(tmp_path: Path) -> None:
    torch.manual_seed(11)
    cfg = notra_tiny_config(include_instrument_mapper=True)
    model = NotraModel(cfg).eval()
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(ckpt_dir / "config.json")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(ckpt_dir / "model.safetensors"))

    # Create 1.0s stereo audio (> tiny window 0.64s -> exercises multi-window stitching!)
    sr = cfg.frontend.sample_rate
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 660 * t)], axis=1)
    wav_path = tmp_path / "clip.wav"
    sf.write(str(wav_path), stereo, sr)

    # Test both batched and serial_track_mem modes
    transcriber = NotraTranscriber.from_pretrained(ckpt_dir, device="cpu", dtype="fp32")
    res_batch = transcriber.transcribe(
        wav_path,
        options=TranscribeOptions(stride_s=0.48, batch_size=2, max_events_per_window=12),
    )
    assert res_batch.metadata.num_windows == 2

    res_serial = transcriber.transcribe(
        wav_path,
        options=TranscribeOptions(stride_s=0.48, max_events_per_window=12, serial_track_mem=True),
    )
    assert res_serial.metadata.num_windows == 2

    # Test CLI subcommands
    assert cli_main(["formats"]) == 0
    assert cli_main(["inspect", str(ckpt_dir)]) == 0
    out_dir = tmp_path / "cli_out"
    rc = cli_main([
        "transcribe",
        str(wav_path),
        "--model",
        str(ckpt_dir),
        "--output-dir",
        str(out_dir),
        "--formats",
        "midi,mpe,json,csv",
        "--split-tracks",
        "--device",
        "cpu",
        "--dtype",
        "fp32",
        "--stride",
        "0.48",
        "--max-events",
        "10",
    ])
    assert rc == 0
    assert (out_dir / "clip.mid").is_file()
    assert (out_dir / "clip.mpe.mid").is_file()
    assert (out_dir / "clip.json").is_file()
    assert (out_dir / "clip.csv").is_file()
