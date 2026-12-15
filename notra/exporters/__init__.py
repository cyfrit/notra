"""Unified exporter registry for Notra (`midi`, `mpe`, `json`, `csv`, optional split tracks & WAV preview)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from ..ir import TranscriptionResult
from .audio_preview import export_audio_preview, render_audio_preview
from .csv_export import export_csv
from .json_export import export_json, from_json_dict, load_json, to_json_dict
from .midi import (
    export_mpe_midi,
    export_split_midi,
    export_split_mpe,
    export_standard_midi,
    to_mpe_midi,
    to_standard_midi,
)

SUPPORTED_FORMATS: tuple[str, ...] = ("midi", "mpe", "json", "csv")


def export_result(
    result: TranscriptionResult,
    output_stem: str | Path,
    *,
    formats: Iterable[str] = ("midi",),
    split_tracks: bool = False,
    preview_wav: bool = False,
    bpm: Optional[float] = None,
    mpe_bend_range: int = 12,
    include_timbres: bool = False,
) -> dict[str, Path | list[Path]]:
    """Export `TranscriptionResult` into one or more formats using a shared output stem."""
    stem = Path(output_stem)
    if stem.suffix.lower() in {".mid", ".midi", ".json", ".csv", ".wav"}:
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)

    normalized: list[str] = []
    for fmt in formats:
        f = fmt.strip().lower()
        if f in {"mid", "smf"}:
            f = "midi"
        if f not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format '{fmt}'. Supported: {', '.join(SUPPORTED_FORMATS)}")
        if f not in normalized:
            normalized.append(f)

    written: dict[str, Path | list[Path]] = {}
    for fmt in normalized:
        if fmt == "midi":
            written["midi"] = export_standard_midi(result, stem.with_suffix(".mid"), bpm=bpm)
        elif fmt == "mpe":
            written["mpe"] = export_mpe_midi(
                result,
                stem.parent / f"{stem.name}.mpe.mid",
                bpm=bpm,
                bend_range_semitones=mpe_bend_range,
            )
        elif fmt == "json":
            written["json"] = export_json(result, stem.with_suffix(".json"), include_timbres=include_timbres)
        elif fmt == "csv":
            written["csv"] = export_csv(result, stem.with_suffix(".csv"))

    if split_tracks:
        written["split_midi"] = export_split_midi(
            result,
            stem.parent / f"{stem.name}_tracks",
            bpm=bpm,
        )
        if "mpe" in normalized:
            written["split_mpe"] = export_split_mpe(
                result,
                stem.parent / f"{stem.name}_mpe_tracks",
                bpm=bpm,
                bend_range_semitones=mpe_bend_range,
            )

    if preview_wav:
        written["preview_wav"] = export_audio_preview(
            result,
            stem.parent / f"{stem.name}.preview.wav",
            sample_rate=result.metadata.sample_rate,
        )

    return written


__all__ = [
    "SUPPORTED_FORMATS",
    "export_audio_preview",
    "export_csv",
    "export_json",
    "export_mpe_midi",
    "export_result",
    "export_split_midi",
    "export_split_mpe",
    "export_standard_midi",
    "from_json_dict",
    "load_json",
    "render_audio_preview",
    "to_json_dict",
    "to_mpe_midi",
    "to_standard_midi",
]
