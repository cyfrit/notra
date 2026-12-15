"""Unit tests for Notra PyTorch inference model, grammar constraints, and safetensors loading."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from notra.config import NotraConfig, notra_main_config, notra_small_config, notra_tiny_config
from notra.model.notra_model import NotraModel, count_parameters
from notra.protocol import PITCH_NA, TIME_NA, TRACK_NA, VALUE_NA, EventType, syntax_violation_rate


def _write_test_checkpoint(model: NotraModel, ckpt_dir: Path) -> None:
    """Helper to write a temporary safetensors checkpoint strictly for unit tests."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.cfg.save_json(ckpt_dir / "config.json")
    meta = {
        "format": "notra-safetensors-v1",
        "model_id": model.cfg.model_id,
        "tier": model.cfg.tier,
        "weights_license": model.cfg.weights_license,
    }
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(ckpt_dir / "model.safetensors"), metadata=meta)


def test_config_roundtrip(tmp_path: Path) -> None:
    for cfg in (notra_main_config(), notra_small_config(), notra_tiny_config()):
        p = tmp_path / f"{cfg.tier}_config.json"
        cfg.save_json(p)
        loaded = NotraConfig.load_json(p)
        assert loaded == cfg


def test_tiny_model_encode_rollout_and_grammar() -> None:
    torch.manual_seed(0)
    cfg = notra_tiny_config(include_aux_heads=True, include_instrument_mapper=True)
    model = NotraModel(cfg).eval()
    counts = count_parameters(model)
    assert counts["total"] > 0

    wf = torch.randn(2, 2, cfg.frontend.window_samples, dtype=torch.float32) * 0.1
    enc = model.encode(wf)
    assert enc.memory.shape == (2, cfg.frontend.frames_50hz * cfg.encoder.num_slots, cfg.encoder.d_stage_b)
    assert enc.aux is not None
    assert enc.aux.onset_100hz.shape == (2, cfg.frontend.frames_100hz, 128)
    assert enc.aux.f0_50hz.shape == (2, cfg.frontend.frames_50hz, cfg.encoder.f0_bins)

    roll = model.sample_rollout(
        enc.memory,
        max_steps=20,
        temperature=0.0,
        return_timbres=True,
        constrained_decode=True,
        early_stop=False,
    )
    assert roll.events.shape == (2, 20, 5)
    assert roll.logps.shape == (2, 20, 5)
    assert roll.track_timbres is not None
    assert roll.track_timbres.shape == (2, cfg.protocol.max_tracks, cfg.decoder.timbre_dim)

    for bi in range(2):
        ev = roll.events[bi].numpy()
        bos = [
            [int(EventType.BOS), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
            [int(EventType.TIE_END), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
        ]
        eos = [[int(EventType.EOS), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA]]
        assert syntax_violation_rate(bos + ev.tolist() + eos) == 0.0


def test_greedy_rollout_deterministic_and_early_stop() -> None:
    torch.manual_seed(42)
    cfg = notra_tiny_config()
    model = NotraModel(cfg).eval()
    wf = torch.randn(1, 2, cfg.frontend.window_samples, dtype=torch.float32) * 0.1
    enc = model.encode(wf)

    r1 = model.sample_rollout(enc.memory, max_steps=12, temperature=0.0, constrained_decode=True, early_stop=False)
    r2 = model.sample_rollout(enc.memory, max_steps=12, temperature=0.0, constrained_decode=True, early_stop=True)
    n_gen = r2.events.shape[1]
    assert torch.equal(r1.events[:, :n_gen, :], r2.events)
    assert torch.allclose(r1.logps[:, :n_gen, :], r2.logps, atol=1e-6)


def test_best_of_n_and_left_padded_tie_prefix() -> None:
    torch.manual_seed(7)
    cfg = notra_tiny_config()
    model = NotraModel(cfg).eval()
    wf = torch.randn(1, 2, cfg.frontend.window_samples, dtype=torch.float32) * 0.1
    enc = model.encode(wf)

    prefix = torch.tensor(
        [
            [
                [int(EventType.PAD), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
                [int(EventType.BOS), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
                [int(EventType.TIE_NOTE), 0, 0, 60, 64],
                [int(EventType.TIE_END), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
            ]
        ]
        * 3,
        dtype=torch.int32,
    )
    pmask = torch.tensor([[False, True, True, True]] * 3, dtype=torch.bool)
    roll = model.sample_rollout(
        enc.memory,
        prefix_events=prefix,
        prefix_mask=pmask,
        max_steps=6,
        temperature=0.8,
        seed=123,
        constrained_decode=True,
        early_stop=False,
    )
    assert roll.events.shape == (3, 6, 5)


def test_from_pretrained_safetensors_and_license_metadata(tmp_path: Path) -> None:
    torch.manual_seed(3)
    cfg = notra_tiny_config(include_instrument_mapper=True)
    model = NotraModel(cfg).eval()
    ckpt_dir = tmp_path / "notra-tiny-ckpt"
    _write_test_checkpoint(model, ckpt_dir)

    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        meta = f.metadata()
        assert meta is not None
        assert meta["weights_license"] == cfg.weights_license
        assert meta["model_id"] == cfg.model_id

    reloaded = NotraModel.from_pretrained(ckpt_dir, device="cpu", dtype="fp32")
    wf = torch.randn(1, 2, cfg.frontend.window_samples, dtype=torch.float32) * 0.1
    e1 = model.encode(wf).memory
    e2 = reloaded.encode(wf).memory
    assert torch.allclose(e1, e2, atol=1e-6)


def test_frontend_dsp_buffers_stay_fp32_under_low_precision_cast() -> None:
    cfg = notra_tiny_config()
    model = NotraModel(cfg).eval()
    ref_fb_long = model.frontend.fb_long.clone()
    ref_fb_short = model.frontend.fb_short.clone()
    ref_win_long = model.frontend.win_long.clone()
    ref_win_short = model.frontend.win_short.clone()

    for dt in (torch.bfloat16, torch.float16):
        model.to(dtype=dt)
        assert model.frontend.subband_weight.dtype == dt
        assert model.frontend.fb_long.dtype == torch.float32
        assert model.frontend.fb_short.dtype == torch.float32
        assert model.frontend.win_long.dtype == torch.float32
        assert model.frontend.win_short.dtype == torch.float32
        assert torch.equal(model.frontend.fb_long, ref_fb_long)
        assert torch.equal(model.frontend.fb_short, ref_fb_short)
        assert torch.equal(model.frontend.win_long, ref_win_long)
        assert torch.equal(model.frontend.win_short, ref_win_short)
