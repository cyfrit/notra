"""Model and protocol configuration for Notra."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class FrontendConfig:
    sample_rate: int = 32_000
    window_samples: int = 327_680  # 10.24 s @ 32 kHz
    hop_samples: int = 320  # 10.0 ms = 100 Hz -> 1024 frames
    n_fft_long: int = 8192  # 256 ms, df = 3.90625 Hz
    n_fft_short: int = 512  # 16 ms transient resolution
    n_log_bins: int = 384  # 25 Hz .. 16 kHz quasi-CQT / log-freq grid
    f_min: float = 25.0
    f_max: float = 16_000.0
    n_subbands: int = 24
    subband_width: int = 32
    subband_stride: int = 16
    skip_dim: int = 256
    log_floor: float = 1e-5

    @property
    def frames_100hz(self) -> int:
        return self.window_samples // self.hop_samples

    @property
    def frames_50hz(self) -> int:
        return self.frames_100hz // 2

    @property
    def window_duration_s(self) -> float:
        return self.window_samples / float(self.sample_rate)


@dataclass(frozen=True)
class ProtocolConfig:
    max_events: int = 1505
    max_tracks: int = 32
    max_tie_events: int = 64
    num_event_types: int = 16
    num_time_bins: int = 1025
    num_track_tokens: int = 33
    num_pitch_tokens: int = 129
    num_value_tokens: int = 129
    num_drum_classes: int = 24
    num_velocity_bins: int = 32
    num_pedal_bins: int = 8
    num_bend_bins: int = 128
    bend_dp_tolerance_cents: float = 15.0
    bend_min_spacing_bins: int = 3


@dataclass(frozen=True)
class EncoderConfig:
    d_stage_a: int = 1024
    stage_a_layers: int = 4
    stage_a_heads: int = 8
    stage_a_ffn: int = 3072
    stage_a_downsample_after_layer: int = 0

    num_slots: int = 8
    perceiver_layers: int = 2

    d_stage_b: int = 1024
    stage_b_layers: int = 8
    stage_b_heads: int = 8
    stage_b_ffn: int = 3072
    stage_b_ffn_type: Literal["dense", "moe"] = "dense"
    moe_shared_ffn: int = 1536
    moe_num_routed_experts: int = 6
    moe_top_k: int = 2
    moe_expert_ffn: int = 1536

    f0_bins: int = 360
    stem_mask_hidden: int = 256


@dataclass(frozen=True)
class DecoderConfig:
    d_model: int = 1024
    num_layers: int = 16
    num_heads: int = 8
    num_kv_heads: int = 2
    ffn_dim: int = 3072

    depth_dim: int = 512
    depth_layers: int = 3
    depth_heads: int = 4
    depth_ffn: int = 1536

    timbre_dim: int = 256


@dataclass(frozen=True)
class InstrumentMapperConfig:
    timbre_dim: int = 256
    stats_dim: int = 136
    hidden_dim: int = 1536
    num_layers: int = 3
    num_curated_classes: int = 49
    num_gm_programs: int = 129


@dataclass(frozen=True)
class NotraConfig:
    tier: Literal["main", "small", "tiny"] = "main"
    format_version: int = 1
    model_id: str = "notra-1"
    weights_license: str = "Notra-Model-License-1.0"
    include_aux_heads: bool = False
    include_instrument_mapper: bool = True
    frontend: FrontendConfig = field(default_factory=FrontendConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    mapper: InstrumentMapperConfig = field(default_factory=InstrumentMapperConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NotraConfig":
        def _filter_fields(dc_cls: type, raw: dict[str, Any]) -> dict[str, Any]:
            valid = set(dc_cls.__dataclass_fields__.keys())
            return {k: v for k, v in raw.items() if k in valid}

        fe = FrontendConfig(**_filter_fields(FrontendConfig, data.get("frontend", {})))
        proto = ProtocolConfig(**_filter_fields(ProtocolConfig, data.get("protocol", {})))
        enc = EncoderConfig(**_filter_fields(EncoderConfig, data.get("encoder", {})))
        dec = DecoderConfig(**_filter_fields(DecoderConfig, data.get("decoder", {})))
        mapper = InstrumentMapperConfig(**_filter_fields(InstrumentMapperConfig, data.get("mapper", {})))
        top = _filter_fields(
            cls,
            {k: v for k, v in data.items() if k not in {"frontend", "protocol", "encoder", "decoder", "mapper"}},
        )
        return cls(
            **top,
            frontend=fe,
            protocol=proto,
            encoder=enc,
            decoder=dec,
            mapper=mapper,
        )

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "NotraConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def notra_main_config(
    *,
    stage_b_ffn_type: Literal["dense", "moe"] = "dense",
    include_aux_heads: bool = False,
    include_instrument_mapper: bool = True,
) -> NotraConfig:
    return NotraConfig(
        tier="main",
        model_id="notra-1",
        include_aux_heads=include_aux_heads,
        include_instrument_mapper=include_instrument_mapper,
        encoder=EncoderConfig(stage_b_ffn_type=stage_b_ffn_type),
    )


def notra_small_config(
    *,
    stage_b_ffn_type: Literal["dense", "moe"] = "dense",
    include_aux_heads: bool = False,
    include_instrument_mapper: bool = False,
) -> NotraConfig:
    return NotraConfig(
        tier="small",
        model_id="notra-small-v0.1",
        include_aux_heads=include_aux_heads,
        include_instrument_mapper=include_instrument_mapper,
        encoder=EncoderConfig(
            d_stage_a=512,
            stage_a_layers=4,
            stage_a_heads=4,
            stage_a_ffn=1536,
            stage_a_downsample_after_layer=0,
            num_slots=8,
            perceiver_layers=2,
            d_stage_b=512,
            stage_b_layers=4,
            stage_b_heads=4,
            stage_b_ffn=1536,
            stage_b_ffn_type=stage_b_ffn_type,
            moe_shared_ffn=768,
            moe_num_routed_experts=6,
            moe_top_k=2,
            moe_expert_ffn=768,
        ),
        decoder=DecoderConfig(
            d_model=512,
            num_layers=8,
            num_heads=4,
            num_kv_heads=2,
            ffn_dim=1536,
            depth_dim=256,
            depth_layers=2,
            depth_heads=2,
            depth_ffn=768,
            timbre_dim=256,
        ),
        mapper=InstrumentMapperConfig(hidden_dim=512),
    )


def notra_tiny_config(
    *,
    include_aux_heads: bool = False,
    include_instrument_mapper: bool = False,
) -> NotraConfig:
    """Compact CPU-friendly configuration for unit tests."""
    return NotraConfig(
        tier="tiny",
        model_id="notra-tiny-test",
        include_aux_heads=include_aux_heads,
        include_instrument_mapper=include_instrument_mapper,
        frontend=FrontendConfig(
            window_samples=20_480,  # 0.64 s -> 64 frames @ 100 Hz, 32 @ 50 Hz
            hop_samples=320,
            n_fft_long=1024,
            n_fft_short=256,
            n_log_bins=96,
            n_subbands=8,
            subband_width=16,
            subband_stride=12,
            skip_dim=32,
        ),
        protocol=ProtocolConfig(
            max_events=64,
            max_tracks=8,
            max_tie_events=8,
        ),
        encoder=EncoderConfig(
            d_stage_a=64,
            stage_a_layers=1,
            stage_a_heads=2,
            stage_a_ffn=128,
            stage_a_downsample_after_layer=0,
            num_slots=4,
            perceiver_layers=1,
            d_stage_b=64,
            stage_b_layers=1,
            stage_b_heads=2,
            stage_b_ffn=128,
            moe_shared_ffn=64,
            moe_num_routed_experts=4,
            moe_top_k=2,
            moe_expert_ffn=64,
            f0_bins=60,
            stem_mask_hidden=32,
        ),
        decoder=DecoderConfig(
            d_model=64,
            num_layers=2,
            num_heads=2,
            num_kv_heads=1,
            ffn_dim=128,
            depth_dim=32,
            depth_layers=1,
            depth_heads=2,
            depth_ffn=64,
            timbre_dim=32,
        ),
        mapper=InstrumentMapperConfig(timbre_dim=32, hidden_dim=64, num_layers=1),
    )
