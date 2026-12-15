"""PyTorch implementation of the Notra multi-instrument AMT model."""

from .frontend import DualResMelBandFrontend, build_log_filterbank
from .modules import (
    AuxiliaryHeads,
    AuxiliaryOutputs,
    AxialTFBlock,
    DecoderBlock,
    DepthSubHead,
    FreqSubbandDownsample,
    InstrumentMapper,
    PerceiverTFBottleneck,
    QKNormAttention,
    RMSNorm,
    SlotTimeAxialBlock,
    StageBMoEFFN,
    SwiGLU,
    TrackPoolingHead,
)
from .notra_model import EncoderOutputs, NotraModel, RolloutOutputs, count_parameters

__all__ = [
    "AuxiliaryHeads",
    "AuxiliaryOutputs",
    "AxialTFBlock",
    "DecoderBlock",
    "DepthSubHead",
    "DualResMelBandFrontend",
    "EncoderOutputs",
    "FreqSubbandDownsample",
    "InstrumentMapper",
    "NotraModel",
    "PerceiverTFBottleneck",
    "QKNormAttention",
    "RMSNorm",
    "RolloutOutputs",
    "SlotTimeAxialBlock",
    "StageBMoEFFN",
    "SwiGLU",
    "TrackPoolingHead",
    "build_log_filterbank",
    "count_parameters",
]
