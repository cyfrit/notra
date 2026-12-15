"""Core PyTorch building blocks for Notra inference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DecoderConfig, EncoderConfig, InstrumentMapperConfig, ProtocolConfig
from ..protocol import ACTIVE_SLOT_MASK, PITCH_NA, TIME_NA, TRACK_NA, VALUE_NA, EventType


class RMSNorm(nn.Module):
    """RMSNorm with FP32 variance accumulation (`eps=1e-6`)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return ((x_f * inv_rms) * self.weight.float()).to(orig_dtype)


def precompute_rope_1d(
    positions: torch.Tensor,
    head_dim: int,
    dtype: torch.dtype,
    base: float = 10_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute half-split 1D RoPE `(cos, sin)` tables `[..., head_dim // 2]`."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=positions.device, dtype=torch.float32) / float(half))
    )
    angles = positions.float().unsqueeze(-1) * inv_freq
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def apply_rope_1d_bhld(
    x: torch.Tensor,
    positions: Optional[torch.Tensor] = None,
    *,
    cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    base: float = 10_000.0,
) -> torch.Tensor:
    """Apply half-split 1D RoPE to `x` of shape `[B, H, L, D]`."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    if cos_sin is None:
        assert positions is not None
        cos, sin = precompute_rope_1d(positions, head_dim, x.dtype, base=base)
    else:
        cos, sin = cos_sin
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class SwiGLU(nn.Module):
    """Fused Gate+Up SwiGLU FFN."""

    def __init__(self, d_model: int, d_ffn: int) -> None:
        super().__init__()
        self.d_ffn = d_ffn
        self.gate_up = nn.Linear(d_model, d_ffn * 2, bias=False)
        self.down = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class StageBMoEFFN(nn.Module):
    """DeepSeek-V3 style MoE FFN (1 shared + N routed top-k) for optional MoE checkpoints."""

    def __init__(
        self,
        d_model: int,
        shared_ffn: int,
        num_experts: int,
        top_k: int,
        expert_ffn: int,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.shared = SwiGLU(d_model, shared_ffn)
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(num_experts, dtype=torch.float32), persistent=True)
        self.w_gate_up = nn.Parameter(
            torch.randn(num_experts, d_model, expert_ffn * 2) * (1.0 / math.sqrt(d_model))
        )
        self.w_down = nn.Parameter(
            torch.randn(num_experts, expert_ffn, d_model) * (1.0 / math.sqrt(expert_ffn))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared_out = self.shared(x)
        logits = F.linear(x.float(), self.router.weight.float())
        scores = torch.sigmoid(logits)
        biased = scores + self.router_bias.float()
        _, top_idx = torch.topk(biased, self.top_k, dim=-1)
        selected = torch.gather(scores, -1, top_idx)
        weights = selected / selected.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        dispatch = torch.zeros_like(scores).scatter_add(-1, top_idx, weights).to(x.dtype)

        gu = torch.einsum("...d,edh->...eh", x, self.w_gate_up.to(x.dtype))
        gate, up = gu.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        expert_out = torch.einsum("...eh,ehd->...ed", hidden, self.w_down.to(x.dtype))
        routed_out = torch.einsum("...e,...ed->...d", dispatch, expert_out)
        return shared_out + routed_out


class QKNormAttention(nn.Module):
    """BHLD Multi-Head / GQA Attention with QK-Norm, RoPE, KV-Cache, and Cross-Attn K/V reuse."""

    def __init__(
        self,
        d_q: int,
        d_kv: int,
        num_heads: int,
        num_kv_heads: int,
        *,
        use_rope: bool = True,
        is_cross: bool = False,
    ) -> None:
        super().__init__()
        if d_q % num_heads != 0 or num_heads % num_kv_heads != 0:
            raise ValueError(f"Invalid heads configuration: d_q={d_q}, H={num_heads}, H_kv={num_kv_heads}")
        self.d_q = d_q
        self.d_kv = d_kv
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_q // num_heads
        self.num_groups = num_heads // num_kv_heads
        self.use_rope = use_rope
        self.is_cross = is_cross

        if not is_cross and num_heads == num_kv_heads:
            self.qkv_proj: Optional[nn.Linear] = nn.Linear(d_q, 3 * num_heads * self.head_dim, bias=False)
            self.q_proj: Optional[nn.Linear] = None
            self.kv_proj: Optional[nn.Linear] = None
        else:
            self.qkv_proj = None
            self.q_proj = nn.Linear(d_q, num_heads * self.head_dim, bias=False)
            self.kv_proj = nn.Linear(d_kv, 2 * num_kv_heads * self.head_dim, bias=False)

        self.o_proj = nn.Linear(num_heads * self.head_dim, d_q, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def compute_kv(self, x_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute normalized `(K, V)` in `[B, H_kv, L_k, D]` for cross-attention reuse."""
        assert self.kv_proj is not None
        b, l_k, _ = x_kv.shape
        kv = self.kv_proj(x_kv).view(b, l_k, 2, self.num_kv_heads, self.head_dim)
        k = self.k_norm(kv[:, :, 0].permute(0, 2, 1, 3))
        v = kv[:, :, 1].permute(0, 2, 1, 3)
        return k, v

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.num_groups > 1:
            k_eff = k.repeat_interleave(self.num_groups, dim=1)
            v_eff = v.repeat_interleave(self.num_groups, dim=1)
        else:
            k_eff, v_eff = k, v
        return F.scaled_dot_product_attention(
            q,
            k_eff,
            v_eff,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=causal and (attn_mask is None),
        )

    def forward(
        self,
        x_q: torch.Tensor,
        x_kv: Optional[torch.Tensor] = None,
        *,
        causal: bool = False,
        attn_mask: Optional[torch.Tensor] = None,
        q_positions: Optional[torch.Tensor] = None,
        k_positions: Optional[torch.Tensor] = None,
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        cache_index: Optional[int] = None,
        precomputed_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        b, l_q, _ = x_q.shape

        if self.qkv_proj is not None:
            qkv = self.qkv_proj(x_q).view(b, l_q, 3, self.num_heads, self.head_dim)
            q = self.q_norm(qkv[:, :, 0].permute(0, 2, 1, 3))
            k = self.k_norm(qkv[:, :, 1].permute(0, 2, 1, 3))
            v = qkv[:, :, 2].permute(0, 2, 1, 3)
            l_k = l_q
        else:
            assert self.q_proj is not None
            q = self.q_norm(self.q_proj(x_q).view(b, l_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3))
            if precomputed_kv is not None:
                k, v = precomputed_kv
                l_k = k.shape[2]
            else:
                src = x_q if x_kv is None else x_kv
                k, v = self.compute_kv(src)
                l_k = k.shape[2]

        if self.use_rope:
            if rope_cos_sin is not None and l_q == l_k:
                q = apply_rope_1d_bhld(q, cos_sin=rope_cos_sin)
                k = apply_rope_1d_bhld(k, cos_sin=rope_cos_sin)
            else:
                qp = torch.arange(l_q, device=x_q.device, dtype=torch.long) if q_positions is None else q_positions
                kp = torch.arange(l_k, device=x_q.device, dtype=torch.long) if k_positions is None else k_positions
                q = apply_rope_1d_bhld(q, qp)
                k = apply_rope_1d_bhld(k, kp)

        new_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        if kv_cache is not None and cache_index is not None:
            k_buf, v_buf = kv_cache
            end_idx = cache_index + l_q
            k_buf[:, :, cache_index:end_idx, :] = k
            v_buf[:, :, cache_index:end_idx, :] = v
            new_cache = (k_buf, v_buf)

            # Slice active prefix [0 : end_idx] to avoid attending over unused tail slots!
            k = k_buf[:, :, :end_idx, :]
            v = v_buf[:, :, :end_idx, :]
            if attn_mask is not None:
                key_valid = attn_mask[:, :, :, :end_idx]
            else:
                key_valid = None

            if l_q == 1:
                attn_mask = key_valid
                causal = False
            else:
                k_pos = torch.arange(end_idx, device=x_q.device)[None, None, None, :]
                q_pos = (cache_index + torch.arange(l_q, device=x_q.device))[None, None, :, None]
                causal_mask = k_pos <= q_pos
                attn_mask = causal_mask if key_valid is None else (causal_mask & key_valid)
                causal = False

        out_bhld = self._sdpa(q, k, v, causal=causal, attn_mask=attn_mask)
        out = self.o_proj(out_bhld.permute(0, 2, 1, 3).contiguous().view(b, l_q, self.num_heads * self.head_dim))
        return out, new_cache

    def call_broadcast_q(self, x_q_single: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        """Cross-attention with frame-invariant query `[1, L_q, D]` projected once before broadcast."""
        assert self.q_proj is not None and self.kv_proj is not None
        b_kv = x_kv.shape[0]
        l_q = x_q_single.shape[1]
        q_single = self.q_norm(
            self.q_proj(x_q_single).view(1, l_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        )
        q = q_single.expand(b_kv, self.num_heads, l_q, self.head_dim)
        k, v = self.compute_kv(x_kv)
        out_bhld = self._sdpa(q, k, v, causal=False)
        return self.o_proj(out_bhld.permute(0, 2, 1, 3).contiguous().view(b_kv, l_q, self.num_heads * self.head_dim))


class FreqSubbandDownsample(nn.Module):
    """Progressive frequency subband downsampler `F -> F//2` via pair fusion."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model * 2, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, f, d = x.shape
        paired = x.view(b, t, f // 2, 2, d)
        skip = 0.5 * (paired[:, :, :, 0, :] + paired[:, :, :, 1, :])
        merged = self.proj(paired.reshape(b, t, f // 2, 2 * d))
        return self.norm(skip + merged)


class AxialTFBlock(nn.Module):
    """Encoder Stage A block: Freq-Attn (RoPE) + SwiGLU -> Time-Attn (RoPE) + SwiGLU."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.norm_f1 = RMSNorm(d_model)
        self.attn_f = QKNormAttention(d_model, d_model, num_heads, num_heads, use_rope=True, is_cross=False)
        self.norm_f2 = RMSNorm(d_model)
        self.ffn_f = SwiGLU(d_model, ffn_dim)

        self.norm_t1 = RMSNorm(d_model)
        self.attn_t = QKNormAttention(d_model, d_model, num_heads, num_heads, use_rope=True, is_cross=False)
        self.norm_t2 = RMSNorm(d_model)
        self.ffn_t = SwiGLU(d_model, ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_f: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        rope_t: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, t, f, d = x.shape
        xf = x.reshape(b * t, f, d)
        df, _ = self.attn_f(self.norm_f1(xf), rope_cos_sin=rope_f)
        xf = xf + df
        xf = xf + self.ffn_f(self.norm_f2(xf))
        x = xf.view(b, t, f, d)

        xt = x.permute(0, 2, 1, 3).contiguous().view(b * f, t, d)
        dt, _ = self.attn_t(self.norm_t1(xt), rope_cos_sin=rope_t)
        xt = xt + dt
        xt = xt + self.ffn_t(self.norm_t2(xt))
        return xt.view(b, f, t, d).permute(0, 2, 1, 3).contiguous()


class PerceiverTFBottleneck(nn.Module):
    """Compresses `F` frequency bands into `K=8` acoustic slots while preserving 50 Hz (`T=512`)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_slots: int,
        num_layers: int,
        num_heads: int,
        ffn_dim: int,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.d_out = d_out
        self.in_proj: Optional[nn.Linear] = nn.Linear(d_in, d_out, bias=False) if d_in != d_out else None
        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, d_out) * 0.02)
        self.cross_norms_q = nn.ModuleList([RMSNorm(d_out) for _ in range(num_layers)])
        self.cross_norms_kv = nn.ModuleList([RMSNorm(d_out) for _ in range(num_layers)])
        self.cross_attns = nn.ModuleList(
            [
                QKNormAttention(d_out, d_out, num_heads, num_heads, use_rope=False, is_cross=True)
                for _ in range(num_layers)
            ]
        )
        self.self_norms = nn.ModuleList([RMSNorm(d_out) for _ in range(num_layers)])
        self.self_attns = nn.ModuleList(
            [
                QKNormAttention(d_out, d_out, num_heads, num_heads, use_rope=False, is_cross=False)
                for _ in range(num_layers)
            ]
        )
        self.ffn_norms = nn.ModuleList([RMSNorm(d_out) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([SwiGLU(d_out, ffn_dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, f, _ = x.shape
        kv_src = self.in_proj(x) if self.in_proj is not None else x
        kv = kv_src.reshape(b * t, f, self.d_out)
        q_init = self.slot_queries.to(x.dtype)
        q: Optional[torch.Tensor] = None

        for idx, (nq, nkv, ca, ns, sa, nf, ffn) in enumerate(
            zip(
                self.cross_norms_q,
                self.cross_norms_kv,
                self.cross_attns,
                self.self_norms,
                self.self_attns,
                self.ffn_norms,
                self.ffns,
            )
        ):
            if idx == 0:
                dq = ca.call_broadcast_q(nq(q_init), nkv(kv))
                q = q_init + dq
            else:
                assert q is not None
                dq, _ = ca(nq(q), nkv(kv))
                q = q + dq
            ds, _ = sa(ns(q))
            q = q + ds
            q = q + ffn(nf(q))

        assert q is not None
        return q.view(b, t, self.num_slots, self.d_out)


class SlotTimeAxialBlock(nn.Module):
    """Encoder Stage B block on `[B, T=512, K=8, D_b]`."""

    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        d = cfg.d_stage_b
        self.norm_s = RMSNorm(d)
        self.attn_s = QKNormAttention(d, d, cfg.stage_b_heads, cfg.stage_b_heads, use_rope=False, is_cross=False)
        self.norm_t = RMSNorm(d)
        self.attn_t = QKNormAttention(d, d, cfg.stage_b_heads, cfg.stage_b_heads, use_rope=True, is_cross=False)
        self.norm_ffn = RMSNorm(d)
        if cfg.stage_b_ffn_type == "moe":
            self.ffn: nn.Module = StageBMoEFFN(
                d,
                cfg.moe_shared_ffn,
                cfg.moe_num_routed_experts,
                cfg.moe_top_k,
                cfg.moe_expert_ffn,
            )
        else:
            self.ffn = SwiGLU(d, cfg.stage_b_ffn)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_t: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b, t, k, d = x.shape
        xs = x.reshape(b * t, k, d)
        ds, _ = self.attn_s(self.norm_s(xs))
        x = (xs + ds).view(b, t, k, d)

        xt = x.permute(0, 2, 1, 3).contiguous().view(b * k, t, d)
        dt, _ = self.attn_t(self.norm_t(xt), rope_cos_sin=rope_t)
        xt = xt + dt
        xt = xt + self.ffn(self.norm_ffn(xt))
        return xt.view(b, k, t, d).permute(0, 2, 1, 3).contiguous()


@dataclass(frozen=True)
class AuxiliaryOutputs:
    onset_100hz: torch.Tensor
    offset_100hz: torch.Tensor
    drum_100hz: torch.Tensor
    frame_50hz: torch.Tensor
    velocity_50hz: torch.Tensor
    pedal_50hz: torch.Tensor
    f0_50hz: torch.Tensor


class AuxiliaryHeads(nn.Module):
    """Optional dense frame heads used for Test-Time Compute Best-of-N reranking."""

    def __init__(
        self,
        enc_cfg: EncoderConfig,
        skip_dim: int,
        proto_cfg: ProtocolConfig,
    ) -> None:
        super().__init__()
        d_b = enc_cfg.d_stage_b
        self.head_100 = nn.Linear(d_b + skip_dim, 128 + 128 + proto_cfg.num_drum_classes)
        self.head_50 = nn.Linear(d_b, 128 + 128 + 1 + enc_cfg.f0_bins)
        self.num_drum = proto_cfg.num_drum_classes
        self.f0_bins = enc_cfg.f0_bins

    def predict_frames(self, stage_b_slots: torch.Tensor, skip_100hz: torch.Tensor) -> AuxiliaryOutputs:
        pooled_50 = stage_b_slots.mean(dim=2)
        up_100 = pooled_50.repeat_interleave(2, dim=1)
        feat_100 = torch.cat([up_100, skip_100hz], dim=-1)
        out_100 = self.head_100(feat_100).float()
        onset_100 = out_100[..., :128]
        offset_100 = out_100[..., 128:256]
        drum_100 = out_100[..., 256 : 256 + self.num_drum]

        out_50 = self.head_50(pooled_50).float()
        frame_50 = out_50[..., :128]
        vel_50 = torch.sigmoid(out_50[..., 128:256])
        pedal_50 = out_50[..., 256]
        f0_50 = out_50[..., 257 : 257 + self.f0_bins]
        return AuxiliaryOutputs(onset_100, offset_100, drum_100, frame_50, vel_50, pedal_50, f0_50)


class DecoderBlock(nn.Module):
    """Pure-dense Transformer Decoder layer with GQA (8Q/2KV) Self-Attn & Cross-Attn."""

    def __init__(self, cfg: DecoderConfig, d_enc: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = QKNormAttention(
            cfg.d_model,
            cfg.d_model,
            cfg.num_heads,
            cfg.num_kv_heads,
            use_rope=True,
            is_cross=False,
        )
        self.norm2 = RMSNorm(cfg.d_model)
        self.cross_attn = QKNormAttention(
            cfg.d_model,
            d_enc,
            cfg.num_heads,
            cfg.num_kv_heads,
            use_rope=False,
            is_cross=True,
        )
        self.norm3 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor] = None,
        *,
        q_positions: Optional[torch.Tensor] = None,
        rope_cos_sin: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        kv_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        cache_index: Optional[int] = None,
        precomputed_cross_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        self_attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        ds, new_cache = self.self_attn(
            self.norm1(x),
            causal=(kv_cache is None),
            q_positions=q_positions,
            k_positions=q_positions,
            rope_cos_sin=rope_cos_sin,
            kv_cache=kv_cache,
            cache_index=cache_index,
            attn_mask=self_attn_mask,
        )
        x = x + ds
        dc, _ = self.cross_attn(
            self.norm2(x),
            memory,
            precomputed_kv=precomputed_cross_kv,
        )
        x = x + dc
        x = x + self.ffn(self.norm3(x))
        return x, new_cache


class DepthSubHead(nn.Module):
    """3-layer causal micro-Transformer expanding each event state `h_i` into 5 coherent slots."""

    def __init__(self, d_in: int, dec_cfg: DecoderConfig, proto_cfg: ProtocolConfig) -> None:
        super().__init__()
        d = dec_cfg.depth_dim
        self.d_sub = d
        self.depth_layers = dec_cfg.depth_layers
        self.depth_heads = dec_cfg.depth_heads
        self.in_proj = nn.Linear(d_in, d, bias=False)
        self.slot_pos_emb = nn.Parameter(torch.randn(1, 5, d) * 0.02)

        self.emb_type = nn.Embedding(proto_cfg.num_event_types, d)
        self.emb_time = nn.Embedding(proto_cfg.num_time_bins, d)
        self.emb_track = nn.Embedding(proto_cfg.num_track_tokens, d)
        self.emb_pitch = nn.Embedding(proto_cfg.num_pitch_tokens, d)

        self.norms1 = nn.ModuleList([RMSNorm(d) for _ in range(dec_cfg.depth_layers)])
        self.attns = nn.ModuleList(
            [
                QKNormAttention(d, d, dec_cfg.depth_heads, dec_cfg.depth_heads, use_rope=False, is_cross=False)
                for _ in range(dec_cfg.depth_layers)
            ]
        )
        self.norms2 = nn.ModuleList([RMSNorm(d) for _ in range(dec_cfg.depth_layers)])
        self.ffns = nn.ModuleList([SwiGLU(d, dec_cfg.depth_ffn) for _ in range(dec_cfg.depth_layers)])
        self.final_norm = RMSNorm(d)

        self.head_type = nn.Linear(d, proto_cfg.num_event_types)
        self.head_time = nn.Linear(d, proto_cfg.num_time_bins)
        self.head_track = nn.Linear(d, proto_cfg.num_track_tokens)
        self.head_pitch = nn.Linear(d, proto_cfg.num_pitch_tokens)
        self.head_value = nn.Linear(d, proto_cfg.num_value_tokens)

        self.register_buffer("slot_table", torch.from_numpy(ACTIVE_SLOT_MASK), persistent=False)

    def _run_micro_step_cached(
        self,
        tok_emb: torch.Tensor,
        slot_idx: int,
        caches: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = tok_emb + self.slot_pos_emb[:, slot_idx : slot_idx + 1, :].to(tok_emb.dtype)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_i, (n1, attn, n2, ffn) in enumerate(zip(self.norms1, self.attns, self.norms2, self.ffns)):
            dx, c_out = attn(n1(x), causal=False, kv_cache=caches[layer_i], cache_index=slot_idx)
            assert c_out is not None
            new_caches.append(c_out)
            x = x + dx
            x = x + ffn(n2(x))
        return self.final_norm(x)[:, 0, :], new_caches

    def sample_step(
        self,
        h_step: torch.Tensor,
        *,
        temperature: float = 0.0,
        generator: Optional[torch.Generator] = None,
        constrained: bool = True,
        last_time: Optional[torch.Tensor] = None,
        open_notes: Optional[torch.Tensor] = None,
        same_t_count: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressively sample 1 compound event `[B, 5]` and log-probs `[B, 5]`."""
        b = h_step.shape[0]
        dev = h_step.device
        dtype = h_step.dtype
        head_dim = self.d_sub // self.depth_heads
        caches = [
            (
                torch.zeros((b, self.depth_heads, 5, head_dim), device=dev, dtype=dtype),
                torch.zeros((b, self.depth_heads, 5, head_dim), device=dev, dtype=dtype),
            )
            for _ in range(self.depth_layers)
        ]
        h0 = self.in_proj(h_step).unsqueeze(1)
        neg_inf = -1e9
        use_fsm = constrained and (last_time is not None) and (open_notes is not None) and (same_t_count is not None)

        def _apply_mask(logits_f32: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
            if mask is None:
                return logits_f32
            has_any = mask.any(dim=-1, keepdim=True)
            safe_mask = torch.where(has_any, mask, torch.ones_like(mask))
            return logits_f32.masked_fill(~safe_mask, neg_inf)

        def _draw(logits: torch.Tensor, mask: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
            logits_f32 = _apply_mask(logits.float(), mask)
            unscaled_logp = F.log_softmax(logits_f32, dim=-1)
            if temperature <= 1e-4:
                tok = torch.argmax(logits_f32, dim=-1).to(torch.int32)
            else:
                probs = F.softmax(logits_f32 / temperature, dim=-1)
                tok = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1).to(torch.int32)
            chosen_lp = unscaled_logp.gather(-1, tok.long().unsqueeze(-1)).squeeze(-1)
            return tok, chosen_lp

        m_type = m_time = m_track = m_pitch = m_val = None
        if use_fsm:
            assert open_notes is not None
            has_open = open_notes.any(dim=(1, 2))
            n_types = self.head_type.out_features
            t_ids = torch.arange(n_types, device=dev, dtype=torch.int32)[None, :]
            m_type = (
                (t_ids == int(EventType.EOS))
                | (t_ids == int(EventType.NOTE_ON))
                | (t_ids == int(EventType.DRUM_HIT))
                | (t_ids == int(EventType.PEDAL_CC))
                | ((t_ids == int(EventType.NOTE_OFF)) & has_open[:, None])
                | ((t_ids == int(EventType.PITCH_BEND)) & has_open[:, None])
            )

        o0, caches = self._run_micro_step_cached(h0, 0, caches)
        t0, lp0 = _draw(self.head_type(o0), m_type)
        active = self.slot_table[t0.clamp(0, 15).long()]  # [B, 5] bool

        if use_fsm:
            assert last_time is not None and same_t_count is not None
            n_tb = self.head_time.out_features
            tb_ids = torch.arange(n_tb, device=dev, dtype=torch.int32)[None, :]
            min_t = torch.where(same_t_count >= 24, torch.clamp(last_time + 1, max=1023), last_time)
            m_time = (tb_ids >= min_t[:, None]) & (tb_ids < TIME_NA)

        o1, caches = self._run_micro_step_cached(self.emb_type(t0.long()).unsqueeze(1), 1, caches)
        t1_raw, lp1_raw = _draw(self.head_time(o1), m_time)
        t1 = torch.where(active[:, 1], t1_raw, torch.full_like(t1_raw, TIME_NA))
        lp1 = torch.where(active[:, 1], lp1_raw, torch.zeros_like(lp1_raw))

        if use_fsm:
            assert open_notes is not None
            n_trk = self.head_track.out_features
            m_tracks = open_notes.shape[1]
            trk_ids = torch.arange(n_trk, device=dev, dtype=torch.int32)[None, :]
            valid_trk = trk_ids < m_tracks
            trk_has_open = open_notes.any(dim=2)
            if n_trk > m_tracks:
                trk_open_pad = F.pad(trk_has_open, (0, n_trk - m_tracks), value=False)
            else:
                trk_open_pad = trk_has_open[:, :n_trk]
            need_open_trk = (t0 == int(EventType.NOTE_OFF)) | (t0 == int(EventType.PITCH_BEND))
            m_track = torch.where(need_open_trk[:, None], trk_open_pad & valid_trk, valid_trk)

        o2, caches = self._run_micro_step_cached(self.emb_time(t1.long()).unsqueeze(1), 2, caches)
        t2_raw, lp2_raw = _draw(self.head_track(o2), m_track)
        t2 = torch.where(active[:, 2], t2_raw, torch.full_like(t2_raw, TRACK_NA))
        lp2 = torch.where(active[:, 2], lp2_raw, torch.zeros_like(lp2_raw))

        if use_fsm:
            assert open_notes is not None
            n_p = self.head_pitch.out_features
            p_ids = torch.arange(n_p, device=dev, dtype=torch.int32)[None, :]
            safe_trk = t2.clamp(0, open_notes.shape[1] - 1).long()
            b_ar = torch.arange(b, device=dev, dtype=torch.long)
            open_on_trk = open_notes[b_ar, safe_trk, :]  # [B, 128]
            if n_p > 128:
                open_p_pad = F.pad(open_on_trk, (0, n_p - 128), value=False)
            else:
                open_p_pad = open_on_trk[:, :n_p]
            valid_p128 = p_ids < 128
            is_on = (t0 == int(EventType.NOTE_ON))[:, None]
            is_off_or_b = ((t0 == int(EventType.NOTE_OFF)) | (t0 == int(EventType.PITCH_BEND)))[:, None]
            is_drum = (t0 == int(EventType.DRUM_HIT))[:, None]
            is_ped = (t0 == int(EventType.PEDAL_CC))[:, None]
            m_pitch = torch.where(
                is_on,
                valid_p128 & (~open_p_pad),
                torch.where(
                    is_off_or_b,
                    valid_p128 & open_p_pad,
                    torch.where(is_drum, p_ids < 24, torch.where(is_ped, p_ids == 0, valid_p128)),
                ),
            )

        o3, caches = self._run_micro_step_cached(self.emb_track(t2.long()).unsqueeze(1), 3, caches)
        t3_raw, lp3_raw = _draw(self.head_pitch(o3), m_pitch)
        t3 = torch.where(active[:, 3], t3_raw, torch.full_like(t3_raw, PITCH_NA))
        lp3 = torch.where(active[:, 3], lp3_raw, torch.zeros_like(lp3_raw))

        if use_fsm:
            n_v = self.head_value.out_features
            v_ids = torch.arange(n_v, device=dev, dtype=torch.int32)[None, :]
            is_vel = ((t0 == int(EventType.NOTE_ON)) | (t0 == int(EventType.DRUM_HIT)))[:, None]
            is_ped = (t0 == int(EventType.PEDAL_CC))[:, None]
            is_bend = (t0 == int(EventType.PITCH_BEND))[:, None]
            m_val = torch.where(
                is_vel,
                v_ids < 32,
                torch.where(is_ped, v_ids < 8, torch.where(is_bend, v_ids < 128, v_ids < VALUE_NA)),
            )

        o4, _ = self._run_micro_step_cached(self.emb_pitch(t3.long()).unsqueeze(1), 4, caches)
        t4_raw, lp4_raw = _draw(self.head_value(o4), m_val)
        t4 = torch.where(active[:, 4], t4_raw, torch.full_like(t4_raw, VALUE_NA))
        lp4 = torch.where(active[:, 4], lp4_raw, torch.zeros_like(lp4_raw))

        event = torch.stack([t0, t1, t2, t3, t4], dim=-1)
        logps = torch.stack([lp0, lp1, lp2, lp3, lp4], dim=-1)
        return event, logps


class TrackPoolingHead(nn.Module):
    """Pools per-track Decoder states & cross-attends Encoder memory -> L2-normed `u_k [B, 32, D_timbre]`."""

    def __init__(
        self,
        d_dec: int,
        d_enc: int,
        max_tracks: int,
        timbre_dim: int,
        num_heads: int,
    ) -> None:
        super().__init__()
        self.max_tracks = max_tracks
        self.norm_q = RMSNorm(d_dec)
        self.cross_attn = QKNormAttention(
            d_dec,
            d_enc,
            num_heads,
            max(1, num_heads // 2),
            use_rope=False,
            is_cross=True,
        )
        self.out_proj = nn.Linear(d_dec, timbre_dim)

    def forward(
        self,
        dec_hidden: torch.Tensor,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        *,
        event_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        track_ids = tokens[..., 2].long()
        in_range = (track_ids >= 0) & (track_ids < self.max_tracks)
        safe_ids = track_ids.clamp(0, self.max_tracks - 1)
        onehot = F.one_hot(safe_ids, num_classes=self.max_tracks).float() * in_range.float().unsqueeze(-1)
        if event_mask is not None:
            onehot = onehot * event_mask.float().unsqueeze(-1)
        counts = onehot.sum(dim=1)  # [B, max_tracks]
        active = counts > 0.5
        pooled = torch.einsum("blk,bld->bkd", onehot.to(dec_hidden.dtype), dec_hidden)
        pooled = pooled / counts.clamp_min(1.0).unsqueeze(-1).to(dec_hidden.dtype)

        dc, _ = self.cross_attn(self.norm_q(pooled), memory)
        pooled = pooled + dc
        u = self.out_proj(pooled).float()
        u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        u = torch.where(active.unsqueeze(-1), u, torch.zeros_like(u))
        return u, active


class InstrumentMapper(nn.Module):
    """Decoupled ~8M semantic mapper from song-level track timbre + musical stats to curated & GM classes."""

    def __init__(self, cfg: InstrumentMapperConfig) -> None:
        super().__init__()
        in_dim = cfg.timbre_dim + cfg.stats_dim
        self.in_proj = nn.Linear(in_dim, cfg.hidden_dim)
        self.norms = nn.ModuleList([RMSNorm(cfg.hidden_dim) for _ in range(cfg.num_layers)])
        self.layers = nn.ModuleList([nn.Linear(cfg.hidden_dim, cfg.hidden_dim) for _ in range(cfg.num_layers)])
        self.curated_head = nn.Linear(cfg.hidden_dim, cfg.num_curated_classes)
        self.gm_head = nn.Linear(cfg.hidden_dim, cfg.num_gm_programs)

    def forward(self, timbre_mean: torch.Tensor, stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.silu(self.in_proj(torch.cat([timbre_mean, stats], dim=-1)))
        for norm, layer in zip(self.norms, self.layers):
            x = x + F.silu(layer(norm(x)))
        return self.curated_head(x), self.gm_head(x)
