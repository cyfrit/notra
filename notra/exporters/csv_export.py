"""Tabular CSV exporter for MIR evaluation, spreadsheet inspection, and Sonic Visualiser."""

from __future__ import annotations

import csv
from pathlib import Path

from ..ir import TranscriptionResult
from ..protocol import class_to_gm_drum, drum_class_name

CSV_HEADER = (
    "event_type",
    "track_id",
    "onset_s",
    "offset_s",
    "pitch_or_class",
    "label",
    "velocity_or_value",
    "bend_count",
)


def export_csv(result: TranscriptionResult, output_path: str | Path) -> Path:
    """Export all notes, drums, and pedal events in chronological CSV format."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[float, int, tuple[object, ...]]] = []
    track_meta = result.track_map()

    for n in result.notes:
        info = track_meta.get(n.source_key)
        label = info.name if info is not None else n.source_key
        rows.append(
            (
                float(n.onset_s),
                0,
                (
                    "note",
                    n.source_key,
                    f"{n.onset_s:.4f}",
                    f"{n.offset_s:.4f}",
                    int(n.pitch),
                    label,
                    int(n.velocity),
                    len(n.bend_points),
                ),
            )
        )

    for d in result.drums:
        rows.append(
            (
                float(d.onset_s),
                1,
                (
                    "drum",
                    "drums",
                    f"{d.onset_s:.4f}",
                    f"{d.onset_s + 0.05:.4f}",
                    class_to_gm_drum(d.drum_class),
                    drum_class_name(d.drum_class),
                    int(d.velocity),
                    0,
                ),
            )
        )

    for p in result.pedals:
        info = track_meta.get(p.source_key)
        label = info.name if info is not None else p.source_key
        rows.append(
            (
                float(p.time_s),
                2,
                (
                    "pedal_cc64",
                    p.source_key,
                    f"{p.time_s:.4f}",
                    f"{p.time_s:.4f}",
                    64,
                    label,
                    int(p.value),
                    0,
                ),
            )
        )

    rows.sort(key=lambda item: (item[0], item[1]))
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for _, _, row in rows:
            writer.writerow(row)
    return out
