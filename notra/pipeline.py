"""High-level `NotraTranscriber` inference pipeline.

Supports:
  - Batched sliding-window inference & serial `<TRACK_MEM>` + `<TIE>` inference
  - Adaptive Stride overflow recovery on ultra-dense musical climaxes
  - Test-Time Compute Best-of-N candidate reranking (shared Encoder pass + AuxHead/energy scoring)
  - Cross-window Hungarian track alignment & boundary-tie stitching
  - Configurable symbolic post-processing & real-time progress callbacks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from .audio import load_audio_stereo, slice_audio_window
from .ir import (
    TrackInfo,
    TranscriptionMetadata,
    TranscriptionResult,
    compute_track_stats,
)
from .model.notra_model import EncoderOutputs, NotraModel
from .postprocess import PostProcessOptions, postprocess_result
from .protocol import (
    CURATED_INSTRUMENT_NAMES,
    GM_PROGRAM_NAMES,
    TIME_NA,
    UNKNOWN_CURATED_ID,
    UNKNOWN_GM_PROGRAM,
    EventType,
    PerformanceWindow,
    curated_to_default_gm,
    decode_window,
    gm_to_curated,
)
from .rerank import select_best_candidate
from .stitching import build_boundary_tie_prefix, compute_window_starts, stitch_sliding_windows

ProgressCallback = Callable[[int, int, str], None]


@dataclass(frozen=True)
class TranscribeOptions:
    stride_s: float = 8.0
    batch_size: int = 4
    max_events_per_window: int = 1280
    best_of_n: int = 1
    temperature: float = 0.0
    seed: Optional[int] = None
    constrained_decode: bool = True
    align_tracks: bool = True
    serial_track_mem: bool = False
    adaptive_stride: bool = True
    min_adaptive_step_s: float = 1.0
    normalize_loudness: bool = True
    bpm: float = 120.0
    include_timbres_in_ir: bool = False
    postprocess: PostProcessOptions = field(default_factory=PostProcessOptions)

    @classmethod
    def fast(cls, *, batch_size: int = 4, bpm: float = 120.0) -> "TranscribeOptions":
        """Fast greedy batched mode (default)."""
        return cls(batch_size=batch_size, best_of_n=1, temperature=0.0, bpm=bpm)

    @classmethod
    def accurate(cls, *, best_of_n: int = 4, temperature: float = 0.65, bpm: float = 120.0) -> "TranscribeOptions":
        """Test-Time Compute Best-of-N reranking mode for maximum transcription fidelity."""
        return cls(
            batch_size=max(1, 4 // max(1, best_of_n)),
            best_of_n=max(2, int(best_of_n)),
            temperature=float(temperature),
            bpm=bpm,
        )

    @classmethod
    def serial(cls, *, bpm: float = 120.0) -> "TranscribeOptions":
        """Sequential window mode carrying `<TRACK_MEM>` embeddings and `<TIE>` prefixes."""
        return cls(serial_track_mem=True, batch_size=1, bpm=bpm)


def _last_committed_rel_time_s(tokens: np.ndarray, window_s: float) -> float:
    """Return the last valid event timestamp (seconds relative to window start) in a `[L, 5]` sequence."""
    last_bin = -1
    for row in tokens:
        et = int(row[0])
        if et == int(EventType.EOS) or et == int(EventType.PAD):
            break
        tb = int(row[1])
        if 0 <= tb < TIME_NA and tb > last_bin:
            last_bin = tb
    if last_bin < 0:
        return window_s
    return min(window_s, last_bin * 0.01)


class NotraTranscriber:
    """End-to-end audio-to-symbolic transcriber built on `NotraModel`."""

    def __init__(self, model: NotraModel) -> None:
        self.model = model
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str | Path,
        *,
        device: str | torch.device = "auto",
        dtype: str | torch.dtype = "auto",
        strict: bool = True,
        compile_decode: bool = False,
        revision: Optional[str] = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        token: Optional[str] = None,
    ) -> "NotraTranscriber":
        model = NotraModel.from_pretrained(
            model_id_or_path,
            device=device,
            dtype=dtype,
            strict=strict,
            compile_decode=compile_decode,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            token=token,
        )
        return cls(model)

    @torch.inference_mode()
    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        *,
        input_sr: Optional[int] = None,
        options: Optional[TranscribeOptions] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file or NumPy waveform into a `TranscriptionResult`."""
        opts = options or TranscribeOptions()
        cfg = self.model.cfg
        fe = cfg.frontend
        sr = fe.sample_rate
        win_samples = fe.window_samples
        win_s = fe.window_duration_s
        stride_s = min(opts.stride_s, win_s)

        source_path = str(audio) if isinstance(audio, (str, Path)) else None
        waveform, duration_s = load_audio_stereo(
            audio,
            target_sr=sr,
            input_sr=input_sr,
            normalize_loudness=opts.normalize_loudness,
        )
        starts_s = compute_window_starts(duration_s, window_s=win_s, stride_s=stride_s)

        if progress_callback is not None:
            progress_callback(0, len(starts_s), "start")

        if opts.serial_track_mem:
            win_preds, win_timbres, truncated_count = self._run_serial(
                waveform,
                starts_s,
                duration_s=duration_s,
                win_samples=win_samples,
                win_s=win_s,
                opts=opts,
                progress_callback=progress_callback,
            )
        else:
            win_preds, win_timbres, truncated_count = self._run_batched(
                waveform,
                starts_s,
                duration_s=duration_s,
                win_samples=win_samples,
                win_s=win_s,
                opts=opts,
                progress_callback=progress_callback,
            )

        if progress_callback is not None:
            progress_callback(len(win_preds), len(win_preds), "stitch")

        stitched = stitch_sliding_windows(
            win_preds,
            win_timbres=win_timbres,
            window_s=win_s,
            total_dur_s=duration_s,
            align_tracks=opts.align_tracks,
        )
        tracks = self._build_track_infos(
            stitched.window,
            stitched.track_timbres,
            duration_s=duration_s,
            include_timbres=opts.include_timbres_in_ir,
        )

        meta = TranscriptionMetadata(
            model_id=cfg.model_id,
            weights_license=cfg.weights_license,
            sample_rate=sr,
            duration_s=duration_s,
            source_path=source_path,
            bpm=opts.bpm,
            num_windows=len(win_preds),
            truncated_windows=truncated_count,
        )
        result = TranscriptionResult(
            tracks=tracks,
            notes=stitched.window.notes,
            drums=stitched.window.drums,
            pedals=stitched.window.pedals,
            metadata=meta,
        )
        if opts.postprocess.enabled:
            result = postprocess_result(result, opts.postprocess)

        if progress_callback is not None:
            progress_callback(len(win_preds), len(win_preds), "done")
        return result

    def _decode_encoded_batch(
        self,
        enc: EncoderOutputs,
        chunk_starts: list[float],
        *,
        win_s: float,
        opts: TranscribeOptions,
        prefix_events: Optional[torch.Tensor] = None,
        prefix_mask: Optional[torch.Tensor] = None,
        track_mem: Optional[torch.Tensor] = None,
        track_mem_mask: Optional[torch.Tensor] = None,
        seed_offset: int = 0,
    ) -> tuple[list[tuple[float, PerformanceWindow]], list[Optional[np.ndarray]], list[bool], list[np.ndarray]]:
        """Decode an encoded batch with optional Best-of-N reranking."""
        b_audio = enc.memory.shape[0]
        n_cand = max(1, int(opts.best_of_n))
        eff_temp = float(opts.temperature if (n_cand > 1 and opts.temperature > 0.0) else (0.65 if n_cand > 1 else opts.temperature))
        dev = enc.memory.device

        if prefix_events is None:
            base = torch.tensor(
                [
                    [int(EventType.BOS), TIME_NA, 32, 128, 128],
                    [int(EventType.TIE_END), TIME_NA, 32, 128, 128],
                ],
                device=dev,
                dtype=torch.int32,
            )
            pref = base.unsqueeze(0).expand(b_audio * n_cand, -1, -1).contiguous()
            pmask = None
            tmem = None
            tmask = None
        else:
            pref = prefix_events.repeat_interleave(n_cand, dim=0) if n_cand > 1 else prefix_events
            pmask = prefix_mask.repeat_interleave(n_cand, dim=0) if (prefix_mask is not None and n_cand > 1) else prefix_mask
            tmem = track_mem.repeat_interleave(n_cand, dim=0) if (track_mem is not None and n_cand > 1) else track_mem
            tmask = track_mem_mask.repeat_interleave(n_cand, dim=0) if (track_mem_mask is not None and n_cand > 1) else track_mem_mask

        roll = self.model.sample_rollout(
            enc.memory,
            prefix_events=pref,
            prefix_mask=pmask,
            track_mem=tmem,
            track_mem_mask=tmask,
            max_steps=opts.max_events_per_window,
            temperature=eff_temp,
            seed=(None if opts.seed is None else opts.seed + seed_offset),
            return_timbres=True,
            constrained_decode=opts.constrained_decode,
        )

        ev_np = roll.events.cpu().numpy()
        lp_np = roll.logps.cpu().numpy()
        timb_np = roll.track_timbres.cpu().numpy() if roll.track_timbres is not None else None
        trunc_np = roll.truncated.cpu().numpy() if roll.truncated is not None else np.zeros((b_audio * n_cand,), dtype=bool)
        be_np = enc.band_energy_50hz.cpu().numpy()
        aux_on = enc.aux.onset_100hz.cpu().numpy() if enc.aux is not None else None
        aux_fr = enc.aux.frame_50hz.cpu().numpy() if enc.aux is not None else None
        aux_dr = enc.aux.drum_100hz.cpu().numpy() if enc.aux is not None else None

        preds: list[tuple[float, PerformanceWindow]] = []
        timbres: list[Optional[np.ndarray]] = []
        truncs: list[bool] = []
        chosen_tokens: list[np.ndarray] = []

        for bi, ws in enumerate(chunk_starts):
            lo = bi * n_cand
            hi = lo + n_cand
            if n_cand == 1:
                tok = ev_np[lo]
                pw = decode_window(tok, window_start_s=ws, window_duration_s=win_s)
                preds.append((ws, pw))
                timbres.append(timb_np[lo] if timb_np is not None else None)
                truncs.append(bool(trunc_np[lo]))
                chosen_tokens.append(tok)
            else:
                best_ci, best_pw, _ = select_best_candidate(
                    ev_np[lo:hi],
                    lp_np[lo:hi],
                    window_start_s=ws,
                    window_duration_s=win_s,
                    band_energy_50hz=be_np[bi],
                    aux_onset_100hz=aux_on[bi] if aux_on is not None else None,
                    aux_frame_50hz=aux_fr[bi] if aux_fr is not None else None,
                    aux_drum_100hz=aux_dr[bi] if aux_dr is not None else None,
                    truncated_n=trunc_np[lo:hi],
                )
                abs_ci = lo + best_ci
                preds.append((ws, best_pw))
                timbres.append(timb_np[abs_ci] if timb_np is not None else None)
                truncs.append(bool(trunc_np[abs_ci]))
                chosen_tokens.append(ev_np[abs_ci])

        return preds, timbres, truncs, chosen_tokens

    def _run_batched(
        self,
        waveform: np.ndarray,
        starts_s: list[float],
        *,
        duration_s: float,
        win_samples: int,
        win_s: float,
        opts: TranscribeOptions,
        progress_callback: Optional[ProgressCallback],
    ) -> tuple[list[tuple[float, PerformanceWindow]], list[Optional[np.ndarray]], int]:
        sr = self.model.cfg.frontend.sample_rate
        dev = self.model.device
        bs = max(1, int(opts.batch_size))
        win_preds: list[tuple[float, PerformanceWindow]] = []
        win_timbres: list[Optional[np.ndarray]] = []
        truncated_count = 0
        recovery_starts: list[float] = []
        done = 0
        total = len(starts_s)

        for i0 in range(0, len(starts_s), bs):
            chunk_starts = starts_s[i0 : i0 + bs]
            slices = [slice_audio_window(waveform, int(round(ts * sr)), win_samples) for ts in chunk_starts]
            batch_wf = torch.from_numpy(np.stack(slices, axis=0)).to(device=dev, dtype=torch.float32)
            enc = self.model.encode(batch_wf)
            c_preds, c_timbs, c_truncs, c_toks = self._decode_encoded_batch(
                enc, chunk_starts, win_s=win_s, opts=opts, seed_offset=i0
            )
            win_preds.extend(c_preds)
            win_timbres.extend(c_timbs)

            for idx_in_chunk, (ws, is_trunc, tok) in enumerate(zip(chunk_starts, c_truncs, c_toks)):
                if is_trunc:
                    truncated_count += 1
                    if opts.adaptive_stride:
                        last_rel = _last_committed_rel_time_s(tok, win_s)
                        next_planned = starts_s[i0 + idx_in_chunk + 1] if (i0 + idx_in_chunk + 1) < len(starts_s) else duration_s
                        # If truncation happened well before the next window's start, schedule a recovery window
                        gap_end = min(duration_s, next_planned)
                        if ws + last_rel < gap_end - 0.50:
                            rec_start = round(max(ws + opts.min_adaptive_step_s, ws + max(0.0, last_rel - 0.50)), 4)
                            if rec_start < duration_s - 0.10:
                                recovery_starts.append(rec_start)

            done += len(chunk_starts)
            if progress_callback is not None:
                progress_callback(done, total, "decode")

        # Run any adaptive-stride recovery windows (at most 1 extra recovery pass to guarantee bounded runtime)
        if recovery_starts:
            unique_rec: list[float] = []
            existing_starts = set(round(s, 2) for s in starts_s)
            for rs in sorted(recovery_starts):
                if round(rs, 2) not in existing_starts and (not unique_rec or rs - unique_rec[-1] >= opts.min_adaptive_step_s):
                    unique_rec.append(rs)
                    existing_starts.add(round(rs, 2))
            for i0 in range(0, len(unique_rec), bs):
                chunk_starts = unique_rec[i0 : i0 + bs]
                slices = [slice_audio_window(waveform, int(round(ts * sr)), win_samples) for ts in chunk_starts]
                batch_wf = torch.from_numpy(np.stack(slices, axis=0)).to(device=dev, dtype=torch.float32)
                enc = self.model.encode(batch_wf)
                c_preds, c_timbs, c_truncs, _ = self._decode_encoded_batch(
                    enc, chunk_starts, win_s=win_s, opts=opts, seed_offset=10_000 + i0
                )
                win_preds.extend(c_preds)
                win_timbres.extend(c_timbs)
                truncated_count += sum(1 for t in c_truncs if t)

        return win_preds, win_timbres, truncated_count

    def _run_serial(
        self,
        waveform: np.ndarray,
        starts_s: list[float],
        *,
        duration_s: float,
        win_samples: int,
        win_s: float,
        opts: TranscribeOptions,
        progress_callback: Optional[ProgressCallback],
    ) -> tuple[list[tuple[float, PerformanceWindow]], list[Optional[np.ndarray]], int]:
        cfg = self.model.cfg
        sr = cfg.frontend.sample_rate
        dev = self.model.device
        max_tracks = cfg.protocol.max_tracks
        timbre_dim = cfg.decoder.timbre_dim
        stride_s = min(opts.stride_s, win_s)

        win_preds: list[tuple[float, PerformanceWindow]] = []
        win_timbres: list[Optional[np.ndarray]] = []
        truncated_count = 0

        ema_timbre = np.zeros((max_tracks, timbre_dim), dtype=np.float32)
        ema_active = np.zeros((max_tracks,), dtype=np.bool_)
        prev_pw: Optional[PerformanceWindow] = None

        ws = starts_s[0] if starts_s else 0.0
        est_total = max(1, len(starts_s))
        step_idx = 0
        max_guard_windows = max(4, int(np.ceil(duration_s / max(opts.min_adaptive_step_s, 0.25))) + 4)

        while step_idx < max_guard_windows:
            sl = slice_audio_window(waveform, int(round(ws * sr)), win_samples)
            wf_t = torch.from_numpy(sl[None, ...]).to(device=dev, dtype=torch.float32)
            enc = self.model.encode(wf_t)

            prefix_t = pmask_t = tmem_t = tmask_t = None
            if prev_pw is not None:
                p_arr, m_arr = build_boundary_tie_prefix(
                    prev_pw,
                    ws,
                    max_tie_events=min(16, cfg.protocol.max_tie_events),
                    pad_to_len=min(18, cfg.protocol.max_tie_events + 2),
                    max_tracks=max_tracks,
                )
                prefix_t = torch.from_numpy(p_arr[None, ...]).to(device=dev)
                pmask_t = torch.from_numpy(m_arr[None, ...]).to(device=dev)
                if ema_active.any():
                    tmem_t = torch.from_numpy(ema_timbre[None, ...]).to(device=dev)
                    tmask_t = torch.from_numpy(ema_active[None, ...]).to(device=dev)

            c_preds, c_timbs, c_truncs, c_toks = self._decode_encoded_batch(
                enc,
                [ws],
                win_s=win_s,
                opts=opts,
                prefix_events=prefix_t,
                prefix_mask=pmask_t,
                track_mem=tmem_t,
                track_mem_mask=tmask_t,
                seed_offset=step_idx,
            )
            _, pw = c_preds[0]
            timb_np = c_timbs[0]
            is_trunc = c_truncs[0]
            tok = c_toks[0]
            if is_trunc:
                truncated_count += 1

            win_preds.append((ws, pw))
            win_timbres.append(timb_np)
            prev_pw = pw
            step_idx += 1

            if timb_np is not None:
                for tid in range(min(max_tracks, timb_np.shape[0])):
                    u_new = timb_np[tid]
                    if float(np.linalg.norm(u_new)) > 1e-5:
                        if ema_active[tid]:
                            upd = 0.65 * ema_timbre[tid] + 0.35 * u_new
                            un = float(np.linalg.norm(upd))
                            ema_timbre[tid] = (upd / un) if un > 1e-6 else ema_timbre[tid]
                        else:
                            ema_timbre[tid] = u_new
                            ema_active[tid] = True

            if progress_callback is not None:
                progress_callback(step_idx, max(est_total, step_idx), "decode")

            if ws + win_s >= duration_s - 1e-4:
                break

            if is_trunc and opts.adaptive_stride:
                last_rel = _last_committed_rel_time_s(tok, win_s)
                next_ws = ws + max(opts.min_adaptive_step_s, min(stride_s, max(0.0, last_rel - 0.50)))
            else:
                next_ws = ws + stride_s

            if next_ws + win_s > duration_s:
                last_ws = max(0.0, round(duration_s - win_s, 4))
                if last_ws <= ws + 0.05:
                    break
                ws = last_ws
            else:
                ws = round(next_ws, 4)

        return win_preds, win_timbres, truncated_count

    def _build_track_infos(
        self,
        window: PerformanceWindow,
        track_timbres: dict[str, np.ndarray],
        *,
        duration_s: float,
        include_timbres: bool,
    ) -> tuple[TrackInfo, ...]:
        notes_by_t: dict[str, list] = {}
        for n in window.notes:
            notes_by_t.setdefault(n.source_key, []).append(n)
        pedals_by_t: dict[str, list] = {}
        for p in window.pedals:
            pedals_by_t.setdefault(p.source_key, []).append(p)

        keys = sorted(set(notes_by_t) | set(pedals_by_t))
        mapper = self.model.instrument_mapper
        dev = self.model.device
        dtype = self.model.dtype

        infos: list[TrackInfo] = []
        for idx, tid in enumerate(keys):
            t_notes = notes_by_t.get(tid, [])
            t_pedals = pedals_by_t.get(tid, [])
            u_vec = track_timbres.get(tid)

            gm_prog = 0
            cur_id = len(CURATED_INSTRUMENT_NAMES) - 1
            cur_name = CURATED_INSTRUMENT_NAMES[cur_id]
            conf = 0.0
            display_name = f"Track {idx + 1}"

            if mapper is not None and u_vec is not None:
                stats = compute_track_stats(t_notes, t_pedals, duration_s)
                u_norm = float(np.linalg.norm(u_vec))
                u_unit = (u_vec / u_norm) if u_norm > 1e-6 else u_vec
                u_t = torch.from_numpy(u_unit[None, ...]).to(device=dev, dtype=dtype)
                s_t = torch.from_numpy(stats[None, ...]).to(device=dev, dtype=dtype)
                cur_logits, gm_logits = mapper(u_t, s_t)
                cur_probs = torch.softmax(cur_logits.float(), dim=-1)[0]
                gm_probs = torch.softmax(gm_logits.float(), dim=-1)[0]
                best_cid = int(torch.argmax(cur_probs[:UNKNOWN_CURATED_ID]).item())
                best_cprob = float(cur_probs[best_cid].item())
                best_gm = int(torch.argmax(gm_probs[:UNKNOWN_GM_PROGRAM]).item())
                best_gprob = float(gm_probs[best_gm].item())

                ood_threshold = 0.22
                is_ood = (best_cprob < ood_threshold) and (best_gprob < ood_threshold)
                if is_ood:
                    cur_id = UNKNOWN_CURATED_ID
                    gm_prog = curated_to_default_gm(best_cid)
                else:
                    cur_id = best_cid
                    if best_gprob < ood_threshold or (
                        best_cprob > best_gprob + 0.25 and gm_to_curated(best_gm) != best_cid
                    ):
                        gm_prog = curated_to_default_gm(best_cid)
                    else:
                        gm_prog = best_gm
                conf = best_gprob
                cur_name = CURATED_INSTRUMENT_NAMES[cur_id]
                gm_name = GM_PROGRAM_NAMES[gm_prog]
                display_name = f"{gm_name} ({idx + 1})" if not is_ood else f"Track {idx + 1}"

            infos.append(
                TrackInfo(
                    track_id=tid,
                    name=display_name,
                    gm_program=gm_prog,
                    curated_class_id=cur_id,
                    curated_class_name=cur_name,
                    confidence=round(conf, 4),
                    note_count=len(t_notes),
                    pedal_count=len(t_pedals),
                    has_pitch_bend=any(bool(n.bend_points) for n in t_notes),
                    timbre_embedding=(tuple(float(v) for v in u_vec) if (include_timbres and u_vec is not None) else None),
                )
            )
        return tuple(infos)
