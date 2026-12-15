"""32 kHz Stereo Dual-Resolution Frontend & Mel-Band Overlapped Subband Stem (PyTorch).

Computes:
  - Mid/Side transform (`(L±R)/sqrt(2)`)
  - Centered dual-resolution STFT (`n_fft=8192` & `512`, `hop=320`, periodic Hann window)
  - Quasi-CQT 384-bin log-frequency filterbanks + 1st-order temporal flux
  - Overlapped Mel-Band subbands with independent per-subband projection weights
  - Asymmetric `"SAME"` stride-2 temporal convolution (`kernel=(3, 1)`, `stride=(2, 1)`)
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import FrontendConfig


def build_log_filterbank(
    n_fft: int,
    sample_rate: int,
    n_bins: int,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Triangular log-frequency filterbank `[n_fft // 2 + 1, n_bins]` (float32)."""
    n_freqs = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    edges = np.geomspace(f_min, f_max, n_bins + 2, dtype=np.float64)
    fb = np.zeros((n_freqs, n_bins), dtype=np.float32)

    for b in range(n_bins):
        left, center, right = edges[b], edges[b + 1], edges[b + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        tri = np.maximum(0.0, np.minimum(up, down))
        if tri.sum() < 1e-6:
            nearest = int(np.argmin(np.abs(freqs - center)))
            tri[nearest] = 1.0
        else:
            tri = tri / tri.sum()
        fb[:, b] = tri.astype(np.float32)
    return fb


def _same_pad_1d(length: int, kernel_size: int, stride: int) -> tuple[int, int]:
    """Compute asymmetric `"SAME"` `(pad_before, pad_after)` along one temporal axis."""
    out_len = math.ceil(length / stride)
    pad_needed = max(0, (out_len - 1) * stride + kernel_size - length)
    pad_before = pad_needed // 2
    pad_after = pad_needed - pad_before
    return pad_before, pad_after


class _FrontendRMSNorm(nn.Module):
    """RMSNorm with FP32 variance accumulation (`eps=1e-6`)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_f * rms) * self.weight.float()
        return out.to(orig_dtype)


def _stft_log_energy(
    ms: torch.Tensor,
    n_fft: int,
    hop: int,
    num_frames: int,
    fb: torch.Tensor,
    window: torch.Tensor,
    chunk_frames: int = 256,
) -> torch.Tensor:
    """Compute centered STFT magnitude projected onto log-frequency filterbank `[B, 2, T, F_bins]`."""
    pad = n_fft // 2
    x_pad = F.pad(ms, (pad, pad))  # [B, 2, N + n_fft]
    inv_sqrt_n = 1.0 / math.sqrt(n_fft)

    # Unfold creates zero-copy strided frames `[B, 2, T_avail, n_fft]`
    frames_all = x_pad.unfold(dimension=-1, size=n_fft, step=hop)[:, :, :num_frames, :]

    if n_fft >= 4096 and num_frames > chunk_frames:
        out_chunks: list[torch.Tensor] = []
        for t0 in range(0, num_frames, chunk_frames):
            chunk = frames_all[:, :, t0 : t0 + chunk_frames, :]
            mag = torch.abs(torch.fft.rfft(chunk * window, dim=-1)) * inv_sqrt_n
            out_chunks.append(torch.matmul(mag, fb))
        return torch.cat(out_chunks, dim=2)

    mag = torch.abs(torch.fft.rfft(frames_all * window, dim=-1)) * inv_sqrt_n
    return torch.matmul(mag, fb)


class DualResMelBandFrontend(nn.Module):
    """Stereo Mid/Side dual-res STFT -> 384 log-bins + Flux -> overlapped Mel-Band subbands."""

    def __init__(self, cfg: FrontendConfig, d_out: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_out = d_out

        fb_long = build_log_filterbank(
            cfg.n_fft_long, cfg.sample_rate, cfg.n_log_bins, cfg.f_min, cfg.f_max
        )
        fb_short = build_log_filterbank(
            cfg.n_fft_short, cfg.sample_rate, cfg.n_log_bins, cfg.f_min, cfg.f_max
        )
        self.register_buffer("fb_long", torch.from_numpy(fb_long), persistent=True)
        self.register_buffer("fb_short", torch.from_numpy(fb_short), persistent=True)

        # Periodic Hann windows for centered dual-resolution STFT
        self.register_buffer(
            "win_long",
            torch.hann_window(cfg.n_fft_long, periodic=True, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "win_short",
            torch.hann_window(cfg.n_fft_short, periodic=True, dtype=torch.float32),
            persistent=False,
        )

        # Precompute subband gather index `[n_subbands, subband_width]`
        starts = torch.arange(cfg.n_subbands, dtype=torch.long) * cfg.subband_stride
        offsets = torch.arange(cfg.subband_width, dtype=torch.long)
        self.register_buffer("f_idx", starts[:, None] + offsets[None, :], persistent=False)

        in_features = cfg.subband_width * 6
        scale = 1.0 / math.sqrt(in_features)
        self.subband_weight = nn.Parameter(
            torch.randn(cfg.n_subbands, in_features, d_out, dtype=torch.float32) * scale
        )
        self.subband_bias = nn.Parameter(torch.zeros(cfg.n_subbands, d_out, dtype=torch.float32))
        self.subband_norm = _FrontendRMSNorm(d_out)

        self.skip_proj = nn.Linear(d_out, cfg.skip_dim, bias=False)

        # Stride-2 temporal downsample 100 Hz -> 50 Hz per frequency subband: Conv2d(k=(3,1), s=(2,1))
        self.time_down = nn.Conv2d(
            in_channels=d_out,
            out_channels=d_out,
            kernel_size=(3, 1),
            stride=(2, 1),
            padding=(0, 0),  # explicit asymmetric SAME padding applied in forward
            bias=False,
        )
        self.out_norm = _FrontendRMSNorm(d_out)

    _FP32_DSP_BUFFERS = ("fb_long", "fb_short", "win_long", "win_short")

    def _apply(self, fn, recurse: bool = True):
        # Preserve exact FP32 precision on STFT Hann windows and log-frequency filterbanks
        # even when the parent model is cast to BF16/FP16 via `.to(dtype=...)`, `.bfloat16()`, or `.half()`.
        orig_bufs = {
            name: self._buffers[name]
            for name in self._FP32_DSP_BUFFERS
            if name in self._buffers and isinstance(self._buffers[name], torch.Tensor)
        }
        super()._apply(fn, recurse=recurse)
        for name, orig in orig_bufs.items():
            cur = self._buffers.get(name)
            if not isinstance(cur, torch.Tensor):
                continue
            target_dev = cur.device
            if orig.device.type != "meta" and target_dev.type != "meta":
                self._buffers[name] = orig.to(device=target_dev, dtype=torch.float32)
            elif cur.dtype != torch.float32:
                self._buffers[name] = cur.to(dtype=torch.float32)
        return self

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract 50 Hz subband tokens, 100 Hz skip features, and 50 Hz band energy.

        Args:
            waveform: `[B, 2, window_samples]` float32 stereo audio (song-level normalized).

        Returns:
            tokens_50hz: `[B, T=512, F=n_subbands, d_out]` (in parameter dtype)
            skip_100hz:  `[B, T=1024, skip_dim]`
            band_energy: `[B, T=512, F=n_subbands]` (float32)
        """
        cfg = self.cfg
        compute_dtype = self.subband_weight.dtype
        x = waveform.float()

        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        mid = (x[:, 0:1, :] + x[:, 1:2, :]) * inv_sqrt2
        side = (x[:, 0:1, :] - x[:, 1:2, :]) * inv_sqrt2
        ms = torch.cat([mid, side], dim=1)  # [B, 2, N]

        t100 = cfg.frames_100hz
        fb_long_energy = _stft_log_energy(
            ms, cfg.n_fft_long, cfg.hop_samples, t100, self.fb_long.float(), self.win_long.float()
        )
        fb_short_energy = _stft_log_energy(
            ms, cfg.n_fft_short, cfg.hop_samples, t100, self.fb_short.float(), self.win_short.float()
        )

        log_long = torch.log(fb_long_energy + cfg.log_floor)
        log_short = torch.log(fb_short_energy + cfg.log_floor)

        zeros = torch.zeros_like(log_long[:, :, :1, :])
        flux = torch.cat([zeros, log_long[:, :, 1:, :] - log_long[:, :, :-1, :]], dim=2)

        spec = torch.cat([log_long, log_short, flux], dim=1).to(compute_dtype)  # [B, 6, T, 384]

        needed_bins = (cfg.n_subbands - 1) * cfg.subband_stride + cfg.subband_width
        pad_f = max(0, needed_bins - cfg.n_log_bins)
        if pad_f > 0:
            # Edge-replicate padding along the frequency axis
            b_sz, c_sz, t_sz, f_sz = spec.shape
            spec_pad = F.pad(spec.reshape(b_sz * c_sz, t_sz, f_sz), (0, pad_f), mode="replicate").reshape(
                b_sz, c_sz, t_sz, f_sz + pad_f
            )
        else:
            spec_pad = spec

        # Gather `[B, 6, T, n_subbands, subband_width]` -> `[B, T, n_subbands, subband_width * 6]`
        patches = spec_pad[:, :, :, self.f_idx]
        batch = x.shape[0]
        flat_patches = patches.permute(0, 2, 3, 4, 1).contiguous().reshape(
            batch, t100, cfg.n_subbands, cfg.subband_width * 6
        )

        mid_energy_100 = fb_long_energy[:, 0, :, :]  # [B, T, 384]
        if pad_f > 0:
            mid_energy_100 = F.pad(mid_energy_100, (0, pad_f), mode="replicate")
        band_energy_100 = mid_energy_100[:, :, self.f_idx].mean(dim=-1)  # [B, T, F]
        band_energy_50 = 0.5 * (band_energy_100[:, 0::2, :] + band_energy_100[:, 1::2, :])

        h100 = torch.einsum("btfk,fkd->btfd", flat_patches, self.subband_weight) + self.subband_bias[None, None, :, :]
        h100 = self.subband_norm(h100)

        skip_100 = self.skip_proj(h100.mean(dim=2))  # [B, T, skip_dim]

        # Conv2d operates on NCHW `[B, D, T, F]` with asymmetric SAME padding along T
        h100_nchw = h100.permute(0, 3, 1, 2).contiguous()
        pad_top, pad_bottom = _same_pad_1d(t100, kernel_size=3, stride=2)
        if pad_top > 0 or pad_bottom > 0:
            h100_nchw = F.pad(h100_nchw, (0, 0, pad_top, pad_bottom))
        h50_nchw = self.time_down(h100_nchw)
        h50 = h50_nchw.permute(0, 2, 3, 1).contiguous()
        h50 = self.out_norm(F.silu(h50))

        return h50, skip_100, band_energy_50
