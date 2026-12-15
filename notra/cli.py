"""Command-line interface for Notra (`transcribe`, `convert`, `inspect`, `models`, `formats`, `doctor`)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import torch

from . import __version__
from .exporters import SUPPORTED_FORMATS, export_result, load_json
from .hub import inspect_checkpoint, list_registered_models
from .pipeline import NotraTranscriber, TranscribeOptions
from .postprocess import PostProcessOptions, postprocess_result

AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3", ".m4a", ".aac", ".opus", ".wma"}
)


def _collect_audio_inputs(inputs: list[str], *, recursive: bool = False) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw).expanduser()
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            found = sorted(c for c in it if c.is_file() and c.suffix.lower() in AUDIO_EXTENSIONS)
            files.extend(found)
        else:
            raise FileNotFoundError(f"Audio path not found: {p}")
    return files


def _make_progress_printer(label: str, *, quiet: bool = False):
    if quiet:
        return None
    is_tty = sys.stderr.isatty()

    def _cb(done: int, total: int, stage: str) -> None:
        if stage == "done":
            if is_tty:
                sys.stderr.write(f"\r[notra] {label}: {total}/{total} windows (done)          \n")
                sys.stderr.flush()
            return
        if is_tty:
            pct = int(round(100.0 * done / max(1, total)))
            sys.stderr.write(f"\r[notra] {label}: {done}/{total} windows ({pct:3d}%, {stage})")
            sys.stderr.flush()

    return _cb


def _cmd_transcribe(args: argparse.Namespace) -> int:
    audio_files = _collect_audio_inputs(args.audio, recursive=args.recursive)
    if not audio_files:
        print("[notra] No audio files found.", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    transcriber = NotraTranscriber.from_pretrained(
        args.model,
        device=args.device,
        dtype=args.dtype,
        compile_decode=args.compile,
        revision=args.revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    t_load = time.perf_counter() - t0
    if not args.quiet:
        print(
            f"[notra] Loaded {transcriber.model.cfg.model_id} on {transcriber.model.device} "
            f"({transcriber.model.dtype}, compile={args.compile}) in {t_load:.2f}s",
            flush=True,
        )

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    best_of_n = args.best_of_n if args.best_of_n is not None else (4 if args.quality == "accurate" else 1)
    temperature = args.temperature if args.temperature is not None else (0.65 if best_of_n > 1 else 0.0)
    pp = (
        PostProcessOptions.disabled()
        if args.no_postprocess
        else PostProcessOptions(
            min_note_duration_s=args.min_note_ms / 1000.0,
            merge_gap_s=args.merge_gap_ms / 1000.0,
        )
    )
    opts = TranscribeOptions(
        stride_s=args.stride,
        batch_size=args.batch_size,
        max_events_per_window=args.max_events,
        best_of_n=best_of_n,
        temperature=temperature,
        seed=args.seed,
        constrained_decode=not args.unconstrained,
        align_tracks=not args.no_align_tracks,
        serial_track_mem=args.serial_track_mem,
        adaptive_stride=not args.no_adaptive_stride,
        normalize_loudness=not args.no_normalize,
        bpm=args.bpm,
        include_timbres_in_ir=args.include_timbres,
        postprocess=pp,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for audio_path in audio_files:
        t_start = time.perf_counter()
        result = transcriber.transcribe(
            audio_path,
            options=opts,
            progress_callback=_make_progress_printer(audio_path.name, quiet=args.quiet),
        )
        elapsed = time.perf_counter() - t_start
        stem = out_dir / audio_path.stem
        written = export_result(
            result,
            stem,
            formats=formats,
            split_tracks=args.split_tracks,
            preview_wav=args.preview_wav,
            bpm=args.bpm,
            mpe_bend_range=args.mpe_bend_range,
            include_timbres=args.include_timbres,
        )
        if not args.quiet:
            s = result.summary()
            rtf = elapsed / max(result.metadata.duration_s, 1e-3)
            print(
                f"[notra] {audio_path.name}: {s['duration_s']:.2f}s audio -> "
                f"{s['num_tracks']} tracks, {s['num_notes']} notes, {s['num_drums']} drums, "
                f"{s['num_pedals']} pedals ({elapsed:.2f}s, RTF={rtf:.2f}x)",
                flush=True,
            )
            for fmt, path_or_list in written.items():
                if isinstance(path_or_list, list):
                    target = path_or_list[0].parent if path_or_list else out_dir
                    print(f"  - {fmt}: {len(path_or_list)} files in {target}")
                else:
                    print(f"  - {fmt}: {path_or_list}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    result = load_json(args.input_json)
    if args.postprocess:
        result = postprocess_result(
            result,
            PostProcessOptions(
                min_note_duration_s=args.min_note_ms / 1000.0,
                merge_gap_s=args.merge_gap_ms / 1000.0,
            ),
        )
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / Path(args.input_json).stem
    written = export_result(
        result,
        stem,
        formats=formats,
        split_tracks=args.split_tracks,
        preview_wav=args.preview_wav,
        bpm=args.bpm,
        mpe_bend_range=args.mpe_bend_range,
        include_timbres=args.include_timbres,
    )
    for fmt, path_or_list in written.items():
        if isinstance(path_or_list, list):
            target = path_or_list[0].parent if path_or_list else out_dir
            print(f"  - {fmt}: {len(path_or_list)} files in {target}")
        else:
            print(f"  - {fmt}: {path_or_list}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    payload = inspect_checkpoint(args.model)
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_models(_args: argparse.Namespace) -> int:
    for spec in list_registered_models():
        print(f"{spec.name:12s}  {spec.params_approx:6s}  {spec.repo_id:28s}  {spec.description}")
    return 0


def _cmd_formats(_args: argparse.Namespace) -> int:
    descriptions = {
        "midi": "Standard MIDI 1.0 (SMF Type 1 multi-track; add --split-tracks for per-track .mid files)",
        "mpe": "True MPE MIDI (MMA MPE v1.0 dynamic per-note pitch bend; --split-tracks adds 15-voice per-track MPE)",
        "json": "Lossless structured JSON (tracks, notes, bends, drums, pedals, metadata; reloadable via `notra convert`)",
        "csv": "Chronological flat CSV table for MIR evaluation and spreadsheets",
    }
    for fmt in SUPPORTED_FORMATS:
        print(f"{fmt:6s}  {descriptions[fmt]}")
    print("extra   --preview-wav synthesizes a zero-dependency stereo WAV audition preview")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    cuda_avail = bool(torch.cuda.is_available())
    info = {
        "notra_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_device": torch.cuda.get_device_name(0) if cuda_avail else None,
        "mps_available": mps_avail,
        "ffmpeg_on_path": shutil.which("ffmpeg"),
        "huggingface_hub_installed": importlib.util.find_spec("huggingface_hub") is not None,
    }
    print(json.dumps(info, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="notra",
        description="Notra: Expressive Multi-Instrument Automatic Music Transcription CLI (PyTorch)",
    )
    parser.add_argument("--version", action="version", version=f"notra {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # --- transcribe ---
    p_tr = sub.add_parser("transcribe", help="Transcribe audio files or directories into symbolic formats.")
    p_tr.add_argument("audio", nargs="+", help="Input audio file(s) or directory path(s).")
    p_tr.add_argument(
        "-m",
        "--model",
        default="notra-1",
        help="Local checkpoint dir, built-in alias (notra-1), or HF repo ID (default: notra-1).",
    )
    p_tr.add_argument("-o", "--output-dir", default="./notra_out", help="Output directory (default: ./notra_out).")
    p_tr.add_argument(
        "-f",
        "--formats",
        default="midi",
        help=f"Comma-separated output formats from {{{','.join(SUPPORTED_FORMATS)}}} (default: midi).",
    )
    p_tr.add_argument("--recursive", action="store_true", help="Recursively scan input directories for audio files.")
    p_tr.add_argument("--split-tracks", action="store_true", help="Also export per-track .mid (and .mpe.mid if mpe selected).")
    p_tr.add_argument("--preview-wav", action="store_true", help="Also synthesize a stereo .preview.wav audition file.")
    p_tr.add_argument("--quality", choices=("fast", "accurate"), default="fast", help="Preset: fast (N=1 greedy) or accurate (Best-of-4).")
    p_tr.add_argument("--best-of-n", type=int, default=None, help="Override Test-Time Compute candidate count N.")
    p_tr.add_argument("--temperature", type=float, default=None, help="Override sampling temperature (0.0 = greedy).")
    p_tr.add_argument("--device", default="auto", help="Device: auto, cuda, mps, cpu (default: auto).")
    p_tr.add_argument("--dtype", default="auto", help="Compute dtype: auto, bf16, fp16, fp32 (default: auto).")
    p_tr.add_argument("--compile", action="store_true", help="Enable torch.compile on the autoregressive decode step.")
    p_tr.add_argument("--stride", type=float, default=8.0, help="Sliding window stride in seconds (default: 8.0).")
    p_tr.add_argument("--batch-size", type=int, default=4, help="Windows decoded in parallel (default: 4).")
    p_tr.add_argument("--max-events", type=int, default=1280, help="Max compound events per window (default: 1280).")
    p_tr.add_argument("--seed", type=int, default=None, help="Optional RNG seed for stochastic sampling.")
    p_tr.add_argument("--bpm", type=float, default=120.0, help="Nominal tempo written to MIDI header (default: 120.0).")
    p_tr.add_argument("--mpe-bend-range", type=int, default=12, help="MPE member pitch-bend range in semitones (default: 12).")
    p_tr.add_argument("--serial-track-mem", action="store_true", help="Decode windows sequentially carrying <TRACK_MEM> and <TIE>.")
    p_tr.add_argument("--no-adaptive-stride", action="store_true", help="Disable Adaptive Stride recovery on truncated windows.")
    p_tr.add_argument("--no-align-tracks", action="store_true", help="Disable cross-window Hungarian track alignment.")
    p_tr.add_argument("--no-normalize", action="store_true", help="Disable song-level loudness normalization.")
    p_tr.add_argument("--unconstrained", action="store_true", help="Disable finite-state grammar constraints during decoding.")
    p_tr.add_argument("--no-postprocess", action="store_true", help="Disable symbolic micro-note/gap post-processing.")
    p_tr.add_argument("--min-note-ms", type=float, default=20.0, help="Post-processing minimum note duration in ms (default: 20).")
    p_tr.add_argument("--merge-gap-ms", type=float, default=25.0, help="Post-processing max shattering gap merge in ms (default: 25).")
    p_tr.add_argument("--include-timbres", action="store_true", help="Include 256-d track timbre vectors in JSON output.")
    p_tr.add_argument("--revision", default=None, help="Optional Hugging Face Hub git revision.")
    p_tr.add_argument("--cache-dir", default=None, help="Optional Hugging Face Hub cache directory.")
    p_tr.add_argument("--local-files-only", action="store_true", help="Disallow network downloads when resolving model.")
    p_tr.add_argument("-q", "--quiet", action="store_true", help="Suppress progress and summary stdout output.")
    p_tr.set_defaults(func=_cmd_transcribe)

    # --- convert ---
    p_cv = sub.add_parser("convert", help="Re-export a saved Notra .json transcription into MIDI/MPE/CSV/WAV.")
    p_cv.add_argument("input_json", help="Path to a Notra .json transcription file.")
    p_cv.add_argument("-o", "--output-dir", default="./notra_out", help="Output directory (default: ./notra_out).")
    p_cv.add_argument("-f", "--formats", default="midi,mpe", help=f"Comma-separated formats from {{{','.join(SUPPORTED_FORMATS)}}}.")
    p_cv.add_argument("--split-tracks", action="store_true", help="Also export split per-track MIDI / MPE files.")
    p_cv.add_argument("--preview-wav", action="store_true", help="Also synthesize a stereo .preview.wav audition file.")
    p_cv.add_argument("--bpm", type=float, default=None, help="Override nominal MIDI BPM.")
    p_cv.add_argument("--mpe-bend-range", type=int, default=12, help="MPE pitch-bend range in semitones (default: 12).")
    p_cv.add_argument("--postprocess", action="store_true", help="Apply symbolic post-processing before exporting.")
    p_cv.add_argument("--min-note-ms", type=float, default=20.0)
    p_cv.add_argument("--merge-gap-ms", type=float, default=25.0)
    p_cv.add_argument("--include-timbres", action="store_true")
    p_cv.set_defaults(func=_cmd_convert)

    # --- inspect ---
    p_in = sub.add_parser("inspect", help="Inspect checkpoint config, tensor counts, and license metadata.")
    p_in.add_argument("model", help="Path to checkpoint directory (or cached alias).")
    p_in.set_defaults(func=_cmd_inspect)

    # --- models / formats / doctor ---
    p_mo = sub.add_parser("models", help="List built-in Notra model aliases.")
    p_mo.set_defaults(func=_cmd_models)

    p_fm = sub.add_parser("formats", help="List supported export formats.")
    p_fm.set_defaults(func=_cmd_formats)

    p_dr = sub.add_parser("doctor", help="Print local environment diagnostics (PyTorch, CUDA/MPS, ffmpeg, hub).")
    p_dr.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
