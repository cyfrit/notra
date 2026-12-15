"""Notra: Expressive Multi-Instrument Automatic Music Transcription (PyTorch)."""

from .config import (
    DecoderConfig,
    EncoderConfig,
    FrontendConfig,
    InstrumentMapperConfig,
    NotraConfig,
    ProtocolConfig,
    notra_main_config,
    notra_small_config,
    notra_tiny_config,
)
from .exporters import (
    SUPPORTED_FORMATS,
    export_audio_preview,
    export_result,
    load_json,
    render_audio_preview,
)
from .hub import MODEL_REGISTRY, ModelSpec, inspect_checkpoint, list_registered_models, resolve_model_dir
from .ir import TrackInfo, TranscriptionMetadata, TranscriptionResult
from .model.notra_model import NotraModel, count_parameters
from .pipeline import NotraTranscriber, TranscribeOptions
from .postprocess import PostProcessOptions, postprocess_result
from .protocol import DrumEvent, EventType, NoteEvent, PedalEvent

__version__ = "0.1.0"

__all__ = [
    "DecoderConfig",
    "DrumEvent",
    "EncoderConfig",
    "EventType",
    "FrontendConfig",
    "InstrumentMapperConfig",
    "MODEL_REGISTRY",
    "ModelSpec",
    "NoteEvent",
    "NotraConfig",
    "NotraModel",
    "NotraTranscriber",
    "PedalEvent",
    "PostProcessOptions",
    "ProtocolConfig",
    "SUPPORTED_FORMATS",
    "TrackInfo",
    "TranscribeOptions",
    "TranscriptionMetadata",
    "TranscriptionResult",
    "__version__",
    "count_parameters",
    "export_audio_preview",
    "export_result",
    "inspect_checkpoint",
    "list_registered_models",
    "load_json",
    "notra_main_config",
    "notra_small_config",
    "notra_tiny_config",
    "postprocess_result",
    "render_audio_preview",
    "resolve_model_dir",
]
