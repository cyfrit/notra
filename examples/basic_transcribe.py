"""Minimal end-to-end example demonstrating Notra Python API transcription & multi-format export."""

from __future__ import annotations

import argparse
from pathlib import Path

from notra import NotraTranscriber, TranscribeOptions, export_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", help="Input audio file path (.wav, .flac, .mp3, ...)")
    parser.add_argument("--model", required=True, help="Local checkpoint directory or HF repo ID")
    parser.add_argument("--out", default="./notra_demo_out", help="Output directory")
    parser.add_argument("--accurate", action="store_true", help="Enable Best-of-4 reranking")
    args = parser.parse_args()

    transcriber = NotraTranscriber.from_pretrained(args.model, device="auto", dtype="auto")
    opts = TranscribeOptions.accurate(best_of_n=4) if args.accurate else TranscribeOptions.fast()

    result = transcriber.transcribe(
        args.audio,
        options=opts,
        progress_callback=lambda done, total, stage: print(f"  [{stage}] {done}/{total}"),
    )
    print("Summary:", result.summary())

    stem = Path(args.out) / Path(args.audio).stem
    written = export_result(
        result,
        stem,
        formats=("midi", "mpe", "json", "csv"),
        split_tracks=True,
        preview_wav=True,
    )
    for k, v in written.items():
        print(f"Exported {k}: {v}")


if __name__ == "__main__":
    main()
