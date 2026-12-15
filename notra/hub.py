"""Model registry, local/Hugging Face Hub checkpoint resolution, and lightweight metadata inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from safetensors import safe_open

from .config import NotraConfig


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    tier: str
    params_approx: str
    description: str
    revision: str = "main"


# Official Notra model registry (checkpoints resolved from local paths or Hugging Face Hub).
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "notra-1": ModelSpec(
        name="notra-1",
        repo_id="cyfrit/notra-1",
        tier="main",
        params_approx="556M",
        description="Notra 1: Expressive multi-instrument automatic music transcription model.",
    ),
}


def list_registered_models() -> tuple[ModelSpec, ...]:
    return tuple(MODEL_REGISTRY.values())


def resolve_model_dir(
    model_id_or_path: str | Path,
    *,
    revision: Optional[str] = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: Optional[str] = None,
) -> Path:
    """Resolve a local checkpoint directory, a built-in registry alias, or a Hugging Face repo ID."""
    raw = str(model_id_or_path).strip()
    local_path = Path(raw).expanduser()
    if local_path.exists():
        if local_path.is_file() and local_path.name in {"config.json", "model.safetensors"}:
            return local_path.parent
        if local_path.is_dir():
            return local_path
        raise FileNotFoundError(f"Expected a checkpoint directory or weight file, got: {local_path}")

    spec = MODEL_REGISTRY.get(raw.lower())
    repo_id = spec.repo_id if spec is not None else raw
    eff_rev = revision or (spec.revision if spec is not None else "main")

    # Distinguish typo'd local filesystem path from HF `org/repo` identifier
    if "/" not in repo_id or repo_id.startswith((".", "/", "~")):
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise FileNotFoundError(
            f"Model '{model_id_or_path}' was not found locally and is not a registered alias ({known}) "
            f"or Hugging Face repo ID ('org/repo')."
        )

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            f"Downloading remote model '{repo_id}' requires 'huggingface-hub'. "
            "Install it with: pip install 'notra[hub]' (or pass a local checkpoint directory)."
        ) from exc

    downloaded = snapshot_download(
        repo_id=repo_id,
        revision=eff_rev,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        local_files_only=local_files_only,
        token=token,
        allow_patterns=["config.json", "model.safetensors", "MODEL_LICENSE.md", "README.md"],
    )
    return Path(downloaded)


def inspect_checkpoint(model_dir: str | Path) -> dict[str, Any]:
    """Read checkpoint config and safetensors header metadata without loading weights into RAM."""
    p = resolve_model_dir(model_dir, local_files_only=True) if not Path(model_dir).exists() else Path(model_dir)
    cfg_path = p / "config.json"
    weights_path = p / "model.safetensors"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in {p}")

    cfg = NotraConfig.load_json(cfg_path)
    header_meta: dict[str, str] = {}
    tensor_count = 0
    total_elements = 0
    dtypes: dict[str, int] = {}
    size_mb: Optional[float] = None

    if weights_path.exists():
        size_mb = round(weights_path.stat().st_size / (1024.0 * 1024.0), 2)
        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            header_meta = dict(f.metadata() or {})
            for key in f.keys():
                sl = f.get_slice(key)
                shape = sl.get_shape()
                dt = str(sl.get_dtype())
                n_el = 1
                for dim in shape:
                    n_el *= int(dim)
                tensor_count += 1
                total_elements += n_el
                dtypes[dt] = dtypes.get(dt, 0) + 1

    return {
        "checkpoint_dir": str(p.resolve()),
        "model_id": cfg.model_id,
        "tier": cfg.tier,
        "weights_license": header_meta.get("license", header_meta.get("weights_license", cfg.weights_license)),
        "weights_file_mb": size_mb,
        "tensor_count": tensor_count,
        "total_elements": total_elements,
        "tensor_dtypes": dtypes,
        "safetensors_metadata": header_meta,
        "sample_rate": cfg.frontend.sample_rate,
        "window_duration_s": cfg.frontend.window_duration_s,
        "n_subbands": cfg.frontend.n_subbands,
        "stage_b_ffn_type": cfg.encoder.stage_b_ffn_type,
        "include_aux_heads": cfg.include_aux_heads,
        "include_instrument_mapper": cfg.include_instrument_mapper,
    }
