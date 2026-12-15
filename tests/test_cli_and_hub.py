"""Tests for Hub registry, JSON round-trip, WAV preview synth, Best-of-N pipeline, and full CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import save_file

from notra import (
    DrumEvent,
    NoteEvent,
    NotraModel,
    NotraTranscriber,
    PedalEvent,
    TrackInfo,
    TranscribeOptions,
    TranscriptionMetadata,
    TranscriptionResult,
    export_audio_preview,
    export_result,
    inspect_checkpoint,
    list_registered_models,
    load_json,
    notra_tiny_config,
    resolve_model_dir,
)
from notra.cli import main as cli_main


def _save_test_ckpt(model: NotraModel, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.cfg.save_json(ckpt_dir / "config.json")
    meta = {
        "format": "notra-safetensors-v1",
        "model_id": model.cfg.model_id,
        "tier": model.cfg.tier,
        "weights_license": model.cfg.weights_license,
    }
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
        str(ckpt_dir / "model.safetensors"),
        metadata=meta,
    )


def test_hub_registry_and_checkpoint_inspect(tmp_path: Path) -> None:
    specs = list_registered_models()
    names = {s.name for s in specs}
    assert names == {"notra-1"}

    cfg = notra_tiny_config(include_aux_heads=True)
    model = NotraModel(cfg).eval()
    ckpt = tmp_path / "ckpt_tiny"
    _save_test_ckpt(model, ckpt)

    assert resolve_model_dir(ckpt) == ckpt
    assert resolve_model_dir(ckpt / "model.safetensors") == ckpt

    info = inspect_checkpoint(ckpt)
    assert info["tier"] == "tiny"
    assert info["weights_license"] == "Notra-Model-License-1.0"
    assert info["tensor_count"] > 0
    assert info["include_aux_heads"] is True

    with pytest.raises(FileNotFoundError):
        resolve_model_dir(tmp_path / "does_not_exist")


def test_json_roundtrip_split_mpe_and_audio_preview(tmp_path: Path) -> None:
    res = TranscriptionResult(
        tracks=(
            TrackInfo(
                track_id="track_0",
                name="Violin (1)",
                gm_program=40,
                curated_class_id=14,
                curated_class_name="Violin",
                confidence=0.95,
                note_count=2,
                pedal_count=0,
                has_pitch_bend=True,
                timbre_embedding=(0.1, 0.2, 0.3),
            ),
        ),
        notes=(
            NoteEvent(0.05, 0.55, 69, 95, "track_0", bend_points=((0.20, 150.0), (0.40, -100.0))),
            NoteEvent(0.10, 0.60, 72, 90, "track_0", bend_points=((0.30, -120.0),)),
        ),
        drums=(DrumEvent(0.00, 0, 110), DrumEvent(0.25, 1, 100), DrumEvent(0.50, 4, 80)),
        pedals=(PedalEvent(0.05, 127, "track_0"),),
        metadata=TranscriptionMetadata(duration_s=0.80, bpm=128.0, num_windows=1),
    )

    written = export_result(
        res,
        tmp_path / "violin_demo",
        formats=("midi", "mpe", "json", "csv"),
        split_tracks=True,
        preview_wav=True,
        include_timbres=True,
    )
    assert Path(written["preview_wav"]).is_file()
    assert isinstance(written["split_mpe"], list) and len(written["split_mpe"]) == 2  # violin + drums

    # Verify synthesized preview WAV is valid stereo, non-silent, and unclipped
    wav, sr = sf.read(str(written["preview_wav"]), dtype="float32")
    assert sr == 32_000
    assert wav.ndim == 2 and wav.shape[1] == 2
    assert float(np.max(np.abs(wav))) > 0.05
    assert float(np.max(np.abs(wav))) <= 1.0

    # Verify lossless JSON round-trip
    reloaded = load_json(written["json"])
    assert len(reloaded.notes) == 2
    assert len(reloaded.drums) == 3
    assert reloaded.notes[0].bend_points == ((0.2, 150.0), (0.4, -100.0))
    assert reloaded.tracks[0].timbre_embedding == (0.1, 0.2, 0.3)

    # Verify standalone preview export helper
    p2 = export_audio_preview(reloaded, tmp_path / "standalone.wav")
    assert p2.is_file()


def test_accurate_best_of_n_progress_and_full_cli(tmp_path: Path) -> None:
    torch.manual_seed(17)
    cfg = notra_tiny_config(include_aux_heads=True, include_instrument_mapper=True)
    model = NotraModel(cfg).eval()
    ckpt = tmp_path / "ckpt"
    _save_test_ckpt(model, ckpt)

    audio_dir = tmp_path / "songs" / "sub"
    audio_dir.mkdir(parents=True)
    sr = cfg.frontend.sample_rate
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 554 * t)], axis=1)
    wav_path = audio_dir / "track_a.wav"
    sf.write(str(wav_path), stereo, sr)

    # Test Best-of-2 + progress callback + adaptive stride enabled
    events_seen: list[tuple[int, int, str]] = []
    transcriber = NotraTranscriber.from_pretrained(ckpt, device="cpu", dtype="fp32")
    res = transcriber.transcribe(
        wav_path,
        options=TranscribeOptions(
            stride_s=0.48,
            batch_size=1,
            best_of_n=2,
            temperature=0.7,
            seed=42,
            max_events_per_window=8,
            adaptive_stride=True,
        ),
        progress_callback=lambda d, tot, st: events_seen.append((d, tot, st)),
    )
    assert res.metadata.num_windows >= 2
    assert events_seen[0][2] == "start" and events_seen[-1][2] == "done"

    # Full CLI coverage: models, formats, doctor, inspect, recursive transcribe, convert
    assert cli_main(["models"]) == 0
    assert cli_main(["formats"]) == 0
    assert cli_main(["doctor"]) == 0
    assert cli_main(["inspect", str(ckpt)]) == 0

    out_dir = tmp_path / "out_cli"
    rc = cli_main([
        "transcribe",
        str(tmp_path / "songs"),
        "--recursive",
        "--model",
        str(ckpt),
        "--output-dir",
        str(out_dir),
        "--formats",
        "midi,mpe,json,csv",
        "--split-tracks",
        "--preview-wav",
        "--quality",
        "accurate",
        "--best-of-n",
        "2",
        "--device",
        "cpu",
        "--dtype",
        "fp32",
        "--stride",
        "0.48",
        "--max-events",
        "8",
        "--quiet",
    ])
    assert rc == 0
    json_out = out_dir / "track_a.json"
    assert json_out.is_file()
    assert (out_dir / "track_a.preview.wav").is_file()

    # Test `notra convert` offline re-export from saved JSON
    conv_dir = tmp_path / "out_conv"
    rc_conv = cli_main([
        "convert",
        str(json_out),
        "--output-dir",
        str(conv_dir),
        "--formats",
        "midi,mpe,csv",
        "--split-tracks",
        "--preview-wav",
        "--postprocess",
    ])
    assert rc_conv == 0
    assert (conv_dir / "track_a.mid").is_file()
    assert (conv_dir / "track_a.mpe.mid").is_file()
    assert (conv_dir / "track_a.csv").is_file()
    assert (conv_dir / "track_a.preview.wav").is_file()
