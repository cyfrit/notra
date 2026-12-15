"""Top-level Notra PyTorch Model (`encode`, `sample_rollout`, `from_pretrained`)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
from safetensors.torch import load_file

from ..config import NotraConfig
from ..hub import resolve_model_dir
from ..protocol import PITCH_NA, TIME_NA, TRACK_NA, VALUE_NA, EventType
from .frontend import DualResMelBandFrontend
from .modules import (
    AuxiliaryHeads,
    AuxiliaryOutputs,
    AxialTFBlock,
    DecoderBlock,
    DepthSubHead,
    FreqSubbandDownsample,
    InstrumentMapper,
    PerceiverTFBottleneck,
    RMSNorm,
    SlotTimeAxialBlock,
    TrackPoolingHead,
    precompute_rope_1d,
)


@dataclass(frozen=True)
class EncoderOutputs:
    memory: torch.Tensor
    stage_a_grid: torch.Tensor
    stage_b_slots: torch.Tensor
    skip_100hz: torch.Tensor
    band_energy_50hz: torch.Tensor
    aux: Optional[AuxiliaryOutputs] = None


@dataclass(frozen=True)
class RolloutOutputs:
    events: torch.Tensor  # [B_roll, L_gen, 5] int32
    logps: torch.Tensor  # [B_roll, L_gen, 5] float32
    track_timbres: Optional[torch.Tensor] = None  # [B_roll, max_tracks, timbre_dim] float32
    track_active: Optional[torch.Tensor] = None  # [B_roll, max_tracks] bool
    truncated: Optional[torch.Tensor] = None  # [B_roll] bool


class NotraModel(nn.Module):
    """Standalone PyTorch Notra multi-instrument AMT model."""

    def __init__(self, cfg: NotraConfig) -> None:
        super().__init__()
        self.cfg = cfg
        fe, enc, dec, proto = cfg.frontend, cfg.encoder, cfg.decoder, cfg.protocol

        self.frontend = DualResMelBandFrontend(fe, enc.d_stage_a)

        ds_after = enc.stage_a_downsample_after_layer
        self.use_stage_a_downsample = 0 < ds_after < enc.stage_a_layers
        if self.use_stage_a_downsample:
            self.stage_a = nn.ModuleList(
                [AxialTFBlock(enc.d_stage_a, enc.stage_a_heads, enc.stage_a_ffn) for _ in range(ds_after)]
            )
            self.stage_a_freq_down: Optional[FreqSubbandDownsample] = FreqSubbandDownsample(enc.d_stage_a)
            self.stage_a_lo: Optional[nn.ModuleList] = nn.ModuleList(
                [
                    AxialTFBlock(enc.d_stage_a, enc.stage_a_heads, enc.stage_a_ffn)
                    for _ in range(enc.stage_a_layers - ds_after)
                ]
            )
        else:
            self.stage_a = nn.ModuleList(
                [AxialTFBlock(enc.d_stage_a, enc.stage_a_heads, enc.stage_a_ffn) for _ in range(enc.stage_a_layers)]
            )
            self.stage_a_freq_down = None
            self.stage_a_lo = None

        self.perceiver = PerceiverTFBottleneck(
            enc.d_stage_a,
            enc.d_stage_b,
            enc.num_slots,
            enc.perceiver_layers,
            enc.stage_b_heads,
            enc.stage_b_ffn,
        )
        self.stage_b = nn.ModuleList([SlotTimeAxialBlock(enc) for _ in range(enc.stage_b_layers)])
        self.enc_norm = RMSNorm(enc.d_stage_b)
        self.mem_time_emb = nn.Parameter(torch.randn(1, fe.frames_50hz, 1, enc.d_stage_b) * 0.02)
        self.mem_slot_emb = nn.Parameter(torch.randn(1, 1, enc.num_slots, enc.d_stage_b) * 0.02)

        self.aux_heads: Optional[AuxiliaryHeads] = (
            AuxiliaryHeads(enc, fe.skip_dim, proto) if cfg.include_aux_heads else None
        )

        self.in_emb_type = nn.Embedding(proto.num_event_types, dec.d_model)
        self.in_emb_time = nn.Embedding(proto.num_time_bins, dec.d_model)
        self.in_emb_track = nn.Embedding(proto.num_track_tokens, dec.d_model)
        self.in_emb_pitch = nn.Embedding(proto.num_pitch_tokens, dec.d_model)
        self.in_emb_value = nn.Embedding(proto.num_value_tokens, dec.d_model)

        self.track_mem_proj = nn.Linear(dec.timbre_dim, dec.d_model, bias=False)
        self.empty_track_emb = nn.Parameter(torch.randn(1, 1, dec.d_model) * 0.02)
        self.track_id_prefix_emb = nn.Parameter(torch.randn(1, proto.max_tracks, dec.d_model) * 0.02)

        self.dec_layers = nn.ModuleList([DecoderBlock(dec, enc.d_stage_b) for _ in range(dec.num_layers)])
        self.dec_norm = RMSNorm(dec.d_model)
        self.depth_head = DepthSubHead(dec.d_model, dec, proto)
        self.track_pool = TrackPoolingHead(dec.d_model, enc.d_stage_b, proto.max_tracks, dec.timbre_dim, dec.num_heads)

        self.instrument_mapper: Optional[InstrumentMapper] = (
            InstrumentMapper(cfg.mapper) if cfg.include_instrument_mapper else None
        )
        self._compiled_step_fn: Optional[Callable] = None

    def compile_decode(self, *, mode: str = "reduce-overhead") -> bool:
        """Optionally JIT-compile the single-step autoregressive decoder body via `torch.compile`.

        Returns True if compilation was enabled, or False if unavailable on the current platform.
        """
        if not hasattr(torch, "compile"):
            return False
        if self.device.type == "mps":
            warnings.warn("torch.compile decode is skipped on MPS for stability; running eager mode.", stacklevel=2)
            return False
        try:
            self._compiled_step_fn = torch.compile(self._decode_step_layers, mode=mode, dynamic=True)
            return True
        except Exception as exc:
            warnings.warn(f"torch.compile unavailable ({exc}); falling back to eager decode.", stacklevel=2)
            self._compiled_step_fn = None
            return False

    def _decode_step_layers(
        self,
        ev_emb: torch.Tensor,
        step_cos: torch.Tensor,
        step_sin: torch.Tensor,
        caches: list[tuple[torch.Tensor, torch.Tensor]],
        pos_idx: int,
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        full_key_valid: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x_next = ev_emb
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.dec_layers):
            x_next, c_out = layer(
                x_next,
                rope_cos_sin=(step_cos, step_sin),
                kv_cache=caches[idx],
                cache_index=pos_idx,
                precomputed_cross_kv=cross_kvs[idx],
                self_attn_mask=full_key_valid,
            )
            assert c_out is not None
            new_caches.append(c_out)
        return self.dec_norm(x_next[:, 0, :]), new_caches

    @property
    def device(self) -> torch.device:
        return self.mem_time_emb.device

    @property
    def dtype(self) -> torch.dtype:
        return self.mem_time_emb.dtype

    def _embed_events(self, tokens: torch.Tensor) -> torch.Tensor:
        t = tokens.long()
        return (
            self.in_emb_type(t[..., 0])
            + self.in_emb_time(t[..., 1])
            + self.in_emb_track(t[..., 2])
            + self.in_emb_pitch(t[..., 3])
            + self.in_emb_value(t[..., 4])
        )

    def _build_track_mem_prefix(
        self,
        batch_size: int,
        track_mem: Optional[torch.Tensor],
        track_mem_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        m = self.cfg.protocol.max_tracks
        empty = self.empty_track_emb.to(self.dtype).expand(batch_size, m, self.cfg.decoder.d_model)
        tid_emb = self.track_id_prefix_emb.to(self.dtype)
        if track_mem is None or track_mem_mask is None:
            return empty + tid_emb
        proj = self.track_mem_proj(track_mem.to(self.dtype))
        slots = torch.where(track_mem_mask.bool().unsqueeze(-1), proj, empty)
        return slots + tid_emb

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor) -> EncoderOutputs:
        """Run dual-resolution stereo frontend + pyramid 2D/Slot-Time encoder."""
        h50, skip_100, band_energy = self.frontend(waveform)
        enc = self.cfg.encoder
        _, t50, f_sub, _ = h50.shape
        dev = h50.device
        dtype = h50.dtype

        hd_a = enc.d_stage_a // enc.stage_a_heads
        hd_b = enc.d_stage_b // enc.stage_b_heads
        rope_fa = precompute_rope_1d(torch.arange(f_sub, device=dev), hd_a, dtype)
        rope_ta = precompute_rope_1d(torch.arange(t50, device=dev), hd_a, dtype)
        rope_tb = rope_ta if hd_b == hd_a else precompute_rope_1d(torch.arange(t50, device=dev), hd_b, dtype)

        x_a_hi = h50
        for layer in self.stage_a:
            x_a_hi = layer(x_a_hi, rope_f=rope_fa, rope_t=rope_ta)

        if self.use_stage_a_downsample:
            assert self.stage_a_freq_down is not None and self.stage_a_lo is not None
            x_a_out = self.stage_a_freq_down(x_a_hi)
            rope_fa_lo = precompute_rope_1d(torch.arange(x_a_out.shape[2], device=dev), hd_a, dtype)
            for layer in self.stage_a_lo:
                x_a_out = layer(x_a_out, rope_f=rope_fa_lo, rope_t=rope_ta)
        else:
            x_a_out = x_a_hi

        slots = self.perceiver(x_a_out)
        x_b = slots
        for layer in self.stage_b:
            x_b = layer(x_b, rope_t=rope_tb)
        x_b = self.enc_norm(x_b)

        aux = self.aux_heads.predict_frames(x_b, skip_100) if self.aux_heads is not None else None
        mem = x_b + self.mem_time_emb.to(dtype) + self.mem_slot_emb.to(dtype)
        b, t, k, d = mem.shape
        return EncoderOutputs(
            memory=mem.reshape(b, t * k, d),
            stage_a_grid=x_a_hi,
            stage_b_slots=x_b,
            skip_100hz=skip_100,
            band_energy_50hz=band_energy,
            aux=aux,
        )

    @torch.inference_mode()
    def sample_rollout(
        self,
        memory: torch.Tensor,
        prefix_events: Optional[torch.Tensor] = None,
        *,
        max_steps: int = 1280,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        track_mem: Optional[torch.Tensor] = None,
        track_mem_mask: Optional[torch.Tensor] = None,
        prefix_mask: Optional[torch.Tensor] = None,
        return_timbres: bool = True,
        constrained_decode: bool = True,
        early_stop: bool = True,
    ) -> RolloutOutputs:
        """KV-cached autoregressive decoding with 1-shot precomputed Cross-Attention K/V.

        Supports `memory.shape[0] == B_audio` and `prefix_events.shape[0] == B_audio * G`
        for Best-of-N candidate sampling without duplicating Encoder passes.
        """
        dev = memory.device
        dtype = memory.dtype
        dec = self.cfg.decoder
        m_prefix = self.cfg.protocol.max_tracks
        head_dim = dec.d_model // dec.num_heads

        if prefix_events is None:
            b_roll = memory.shape[0]
            base = torch.tensor(
                [
                    [int(EventType.BOS), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
                    [int(EventType.TIE_END), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA],
                ],
                device=dev,
                dtype=torch.int32,
            )
            prefix_ev = base.unsqueeze(0).expand(b_roll, -1, -1).contiguous()
        else:
            prefix_ev = prefix_events.unsqueeze(1) if prefix_events.ndim == 2 else prefix_events
            prefix_ev = prefix_ev.to(device=dev, dtype=torch.int32)
            b_roll = prefix_ev.shape[0]

        p_len = prefix_ev.shape[1]
        total_len = m_prefix + p_len + max_steps

        # 1. Precompute Cross-Attention (K, V) once per layer
        if memory.shape[0] != b_roll:
            if b_roll % memory.shape[0] != 0:
                raise ValueError(f"prefix batch {b_roll} must be a multiple of memory batch {memory.shape[0]}")
            rep = b_roll // memory.shape[0]
            mem_for_kv = memory.repeat_interleave(rep, dim=0)
        else:
            mem_for_kv = memory

        cross_kvs = [layer.cross_attn.compute_kv(mem_for_kv) for layer in self.dec_layers]

        # 2. Prefill <TRACK_MEM> + prefix events
        tmem_prefix = self._build_track_mem_prefix(b_roll, track_mem, track_mem_mask)
        prefill = torch.cat([tmem_prefix, self._embed_events(prefix_ev)], dim=1)
        full_rope_cos, full_rope_sin = precompute_rope_1d(torch.arange(total_len, device=dev), head_dim, dtype)

        full_key_valid: Optional[torch.Tensor] = None
        left_pad_shift: Optional[torch.Tensor] = None
        if prefix_mask is not None:
            pm = prefix_mask.to(device=dev, dtype=torch.bool)
            mem_ok = torch.ones((b_roll, m_prefix), device=dev, dtype=torch.bool)
            roll_ok = torch.ones((b_roll, max_steps), device=dev, dtype=torch.bool)
            full_key_valid = torch.cat([mem_ok, pm, roll_ok], dim=1)[:, None, None, :]
            mem_pos = torch.arange(m_prefix, device=dev, dtype=torch.long)[None, :].expand(b_roll, m_prefix)
            pref_rel = (pm.long().cumsum(dim=1) - 1).clamp_min(0)
            prefill_pos_b = torch.cat([mem_pos, m_prefix + pref_rel], dim=1)
            prefill_rope = (
                full_rope_cos[prefill_pos_b][:, None, :, :],
                full_rope_sin[prefill_pos_b][:, None, :, :],
            )
            left_pad_shift = p_len - pm.long().sum(dim=1)  # [B_roll]
        else:
            prefill_rope = (
                full_rope_cos[: m_prefix + p_len],
                full_rope_sin[: m_prefix + p_len],
            )

        # Allocate KV-cache buffers
        caches: list[tuple[torch.Tensor, torch.Tensor]] = [
            (
                torch.zeros((b_roll, dec.num_kv_heads, total_len, head_dim), device=dev, dtype=dtype),
                torch.zeros((b_roll, dec.num_kv_heads, total_len, head_dim), device=dev, dtype=dtype),
            )
            for _ in range(dec.num_layers)
        ]

        x = prefill
        for idx, layer in enumerate(self.dec_layers):
            x, c_out = layer(
                x,
                rope_cos_sin=prefill_rope,
                kv_cache=caches[idx],
                cache_index=0,
                precomputed_cross_kv=cross_kvs[idx],
                self_attn_mask=full_key_valid,
            )
            assert c_out is not None
            caches[idx] = c_out
        h_cur = self.dec_norm(x[:, -1, :])

        # Initialize finite-state open_notes from any TIE_NOTE in prefix_ev
        open_notes = torch.zeros((b_roll, m_prefix, 128), device=dev, dtype=torch.bool)
        if constrained_decode:
            p_is_tie = prefix_ev[..., 0] == int(EventType.TIE_NOTE)
            if prefix_mask is not None:
                p_is_tie = p_is_tie & prefix_mask.to(device=dev, dtype=torch.bool)
            p_trk = prefix_ev[..., 2].clamp(0, m_prefix - 1).long()
            p_pit = prefix_ev[..., 3].clamp(0, 127).long()
            p_valid = (
                p_is_tie
                & (prefix_ev[..., 2] >= 0)
                & (prefix_ev[..., 2] < m_prefix)
                & (prefix_ev[..., 3] >= 0)
                & (prefix_ev[..., 3] < 128)
            )
            for bi in range(b_roll):
                v_idx = torch.nonzero(p_valid[bi], as_tuple=False).squeeze(-1)
                if v_idx.numel() > 0:
                    open_notes[bi, p_trk[bi, v_idx], p_pit[bi, v_idx]] = True

        last_time = torch.zeros((b_roll,), device=dev, dtype=torch.int32)
        same_t_count = torch.zeros((b_roll,), device=dev, dtype=torch.int32)
        finished = torch.zeros((b_roll,), device=dev, dtype=torch.bool)

        pad_ev = torch.tensor(
            [[int(EventType.PAD), TIME_NA, TRACK_NA, PITCH_NA, VALUE_NA]], device=dev, dtype=torch.int32
        ).expand(b_roll, 5)
        zero_lp = torch.zeros((b_roll, 5), device=dev, dtype=torch.float32)
        eos_id = int(EventType.EOS)
        b_ar = torch.arange(b_roll, device=dev, dtype=torch.long)

        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator(device=dev if dev.type != "mps" else "cpu")
            gen.manual_seed(int(seed))

        events_steps: list[torch.Tensor] = []
        logps_steps: list[torch.Tensor] = []
        h_steps: list[torch.Tensor] = []

        pos_idx = m_prefix + p_len
        for step in range(max_steps):
            raw_ev, raw_lp = self.depth_head.sample_step(
                h_cur,
                temperature=temperature,
                generator=gen if (gen is not None and dev.type != "mps") else None,
                constrained=constrained_decode,
                last_time=last_time,
                open_notes=open_notes,
                same_t_count=same_t_count,
            )
            ev = torch.where(finished[:, None], pad_ev, raw_ev)
            lp = torch.where(finished[:, None], zero_lp, raw_lp)
            events_steps.append(ev)
            logps_steps.append(lp)
            if return_timbres:
                h_steps.append(h_cur)

            next_finished = finished | (ev[:, 0] == eos_id)
            if constrained_decode:
                et, tb, trk, pit = ev[:, 0], ev[:, 1], ev[:, 2], ev[:, 3]
                is_active = (~finished) & (et != int(EventType.PAD)) & (et != eos_id)
                has_t = is_active & (tb >= 0) & (tb < TIME_NA)
                new_last_t = torch.where(has_t, torch.maximum(last_time, tb), last_time)
                same_t_count = torch.where(
                    has_t,
                    torch.where(tb == last_time, same_t_count + 1, torch.ones_like(same_t_count)),
                    same_t_count,
                )
                last_time = new_last_t
                s_trk = trk.clamp(0, m_prefix - 1).long()
                s_pit = pit.clamp(0, 127).long()
                in_rng = (trk >= 0) & (trk < m_prefix) & (pit >= 0) & (pit < 128)
                is_on = is_active & in_rng & (et == int(EventType.NOTE_ON))
                is_off = is_active & in_rng & (et == int(EventType.NOTE_OFF))
                cur_val = open_notes[b_ar, s_trk, s_pit]
                open_notes[b_ar, s_trk, s_pit] = torch.where(
                    is_on,
                    torch.ones_like(cur_val),
                    torch.where(is_off, torch.zeros_like(cur_val), cur_val),
                )

            finished = next_finished
            if early_stop and bool(finished.all()):
                break
            if step == max_steps - 1:
                break

            ev_emb = self._embed_events(ev.unsqueeze(1))
            if left_pad_shift is not None:
                r_pos = pos_idx - left_pad_shift
                step_cos = full_rope_cos[r_pos][:, None, None, :]
                step_sin = full_rope_sin[r_pos][:, None, None, :]
            else:
                step_cos = full_rope_cos[pos_idx : pos_idx + 1]
                step_sin = full_rope_sin[pos_idx : pos_idx + 1]

            step_fn = self._compiled_step_fn if self._compiled_step_fn is not None else self._decode_step_layers
            h_cur, caches = step_fn(ev_emb, step_cos, step_sin, caches, pos_idx, cross_kvs, full_key_valid)
            pos_idx += 1

        events_out = torch.stack(events_steps, dim=1)  # [B_roll, L_gen, 5]
        logps_out = torch.stack(logps_steps, dim=1)  # [B_roll, L_gen, 5]
        truncated = ~finished

        u_track: Optional[torch.Tensor] = None
        track_active: Optional[torch.Tensor] = None
        if return_timbres:
            h_steps_out = torch.stack(h_steps, dim=1)
            u_track, track_active = self.track_pool(h_steps_out, events_out, mem_for_kv)

        return RolloutOutputs(
            events=events_out,
            logps=logps_out,
            track_timbres=u_track,
            track_active=track_active,
            truncated=truncated,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path,
        *,
        device: str | torch.device = "auto",
        dtype: str | torch.dtype = "auto",
        strict: bool = True,
        compile_decode: bool = False,
        revision: Optional[str] = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        token: Optional[str] = None,
    ) -> "NotraModel":
        """Load a Notra checkpoint from a local directory, registry alias, or Hugging Face Hub repo."""
        p = resolve_model_dir(
            model_id_or_path,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
        )
        cfg_path = p / "config.json"
        weights_path = p / "model.safetensors"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing Notra config.json in {p}")
        if not weights_path.exists():
            raise FileNotFoundError(f"Missing Notra model.safetensors in {p}")

        cfg = NotraConfig.load_json(cfg_path)
        model = cls(cfg)
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=strict)

        dev = resolve_device(device)
        dt = resolve_dtype(dtype, dev)
        model.to(device=dev, dtype=dt)
        model.eval()
        if compile_decode:
            model.compile_decode()
        return model


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    if isinstance(device, torch.device):
        return device
    s = str(device).strip().lower()
    if s == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(s)


def resolve_dtype(dtype: str | torch.dtype, device: torch.device) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    s = str(dtype).strip().lower()
    if s == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if s not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[s]


def count_parameters(module: nn.Module) -> dict[str, int]:
    """Return total and per-top-level-submodule parameter counts."""
    by_group: dict[str, int] = {}
    total = 0
    for name, param in module.named_parameters():
        group = name.split(".", 1)[0]
        n = int(param.numel())
        by_group[group] = by_group.get(group, 0) + n
        total += n
    by_group["total"] = total
    return by_group
