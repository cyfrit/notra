"""Lossless structured JSON exporter for Piano Roll UIs, APIs, and downstream tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..ir import DEFAULT_COPYRIGHT_NOTICE, TrackInfo, TranscriptionMetadata, TranscriptionResult
from ..protocol import DrumEvent, NoteEvent, PedalEvent, class_to_gm_drum, drum_class_name


def to_json_dict(result: TranscriptionResult, *, include_timbres: bool = False) -> dict[str, Any]:
    """Convert `TranscriptionResult` into a clean, versioned JSON-serializable dictionary."""
    meta = result.metadata
    tracks_payload: list[dict[str, Any]] = []
    for t in result.tracks:
        entry: dict[str, Any] = {
            "track_id": t.track_id,
            "name": t.name,
            "gm_program": int(t.gm_program),
            "curated_class_id": int(t.curated_class_id),
            "curated_class_name": t.curated_class_name,
            "confidence": float(t.confidence),
            "note_count": int(t.note_count),
            "pedal_count": int(t.pedal_count),
            "has_pitch_bend": bool(t.has_pitch_bend),
        }
        if include_timbres and t.timbre_embedding is not None:
            entry["timbre_embedding"] = [round(float(x), 6) for x in t.timbre_embedding]
        tracks_payload.append(entry)

    notes_payload = [
        {
            "track_id": n.source_key,
            "onset_s": round(float(n.onset_s), 4),
            "offset_s": round(float(n.offset_s), 4),
            "pitch": int(n.pitch),
            "velocity": int(n.velocity),
            "bend_points": [[round(float(bt), 4), round(float(bc), 2)] for bt, bc in n.bend_points],
        }
        for n in result.notes
    ]

    drums_payload = [
        {
            "onset_s": round(float(d.onset_s), 4),
            "drum_class": int(d.drum_class),
            "drum_name": drum_class_name(d.drum_class),
            "gm_note": class_to_gm_drum(d.drum_class),
            "velocity": int(d.velocity),
        }
        for d in result.drums
    ]

    pedals_payload = [
        {
            "track_id": p.source_key,
            "time_s": round(float(p.time_s), 4),
            "cc": 64,
            "value": int(p.value),
        }
        for p in result.pedals
    ]

    return {
        "schema_version": "notra.transcription.v1",
        "metadata": {
            "notra_version": meta.notra_version,
            "model_id": meta.model_id,
            "weights_license": meta.weights_license,
            "sample_rate": int(meta.sample_rate),
            "duration_s": round(float(meta.duration_s), 4),
            "source_path": meta.source_path,
            "bpm": float(meta.bpm),
            "num_windows": int(meta.num_windows),
            "truncated_windows": int(meta.truncated_windows),
            "copyright_notice": meta.copyright_notice,
        },
        "summary": result.summary(),
        "tracks": tracks_payload,
        "notes": notes_payload,
        "drums": drums_payload,
        "pedals": pedals_payload,
    }


def export_json(
    result: TranscriptionResult,
    output_path: str | Path,
    *,
    indent: int = 2,
    include_timbres: bool = False,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = to_json_dict(result, include_timbres=include_timbres)
    out.write_text(json.dumps(payload, indent=indent, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def from_json_dict(payload: dict[str, Any]) -> TranscriptionResult:
    """Reconstruct a `TranscriptionResult` from a Notra JSON schema dictionary."""
    m = payload.get("metadata", {})
    meta = TranscriptionMetadata(
        notra_version=str(m.get("notra_version", "0.1.0")),
        model_id=str(m.get("model_id", "unknown")),
        weights_license=str(m.get("weights_license", "Notra-Model-License-1.0")),
        sample_rate=int(m.get("sample_rate", 32_000)),
        duration_s=float(m.get("duration_s", 0.0)),
        source_path=m.get("source_path"),
        bpm=float(m.get("bpm", 120.0)),
        num_windows=int(m.get("num_windows", 0)),
        truncated_windows=int(m.get("truncated_windows", 0)),
        copyright_notice=str(m.get("copyright_notice", DEFAULT_COPYRIGHT_NOTICE)),
    )

    tracks = tuple(
        TrackInfo(
            track_id=str(t["track_id"]),
            name=str(t.get("name", t["track_id"])),
            gm_program=int(t.get("gm_program", 0)),
            curated_class_id=int(t.get("curated_class_id", 48)),
            curated_class_name=str(t.get("curated_class_name", "Unknown")),
            confidence=float(t.get("confidence", 0.0)),
            note_count=int(t.get("note_count", 0)),
            pedal_count=int(t.get("pedal_count", 0)),
            has_pitch_bend=bool(t.get("has_pitch_bend", False)),
            timbre_embedding=(
                tuple(float(v) for v in t["timbre_embedding"])
                if t.get("timbre_embedding") is not None
                else None
            ),
        )
        for t in payload.get("tracks", ())
    )

    notes = tuple(
        NoteEvent(
            onset_s=float(n["onset_s"]),
            offset_s=float(n["offset_s"]),
            pitch=int(n["pitch"]),
            velocity=int(n.get("velocity", 80)),
            source_key=str(n.get("track_id", "track_0")),
            bend_points=tuple((float(bt), float(bc)) for bt, bc in n.get("bend_points", ())),
        )
        for n in payload.get("notes", ())
    )

    drums = tuple(
        DrumEvent(
            onset_s=float(d["onset_s"]),
            drum_class=int(d["drum_class"]),
            velocity=int(d.get("velocity", 96)),
        )
        for d in payload.get("drums", ())
    )

    pedals = tuple(
        PedalEvent(
            time_s=float(p["time_s"]),
            value=int(p["value"]),
            source_key=str(p.get("track_id", "track_0")),
        )
        for p in payload.get("pedals", ())
    )

    return TranscriptionResult(
        tracks=tracks,
        notes=notes,
        drums=drums,
        pedals=pedals,
        metadata=meta,
    )


def load_json(path: str | Path) -> TranscriptionResult:
    """Load a previously exported Notra `.json` file back into `TranscriptionResult`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return from_json_dict(payload)
