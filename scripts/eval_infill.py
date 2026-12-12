"""Hide-and-fill infill evaluation harness for comparing MidiMaster engines objectively & by ear."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import symusic
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from midimaster.generate import (
    generate_ranked_infill_variants,
    infill_bar_span_on_midi,
    infill_track_on_midi,
    load_trained_model,
    polish_score_for_notation,
)
from midimaster.instruments import TRACK_ROLES, infer_track_role, resolve_instrument_id


DEFAULT_ENGINES: Dict[str, Path] = {
    "step10000": Path("D:/MidiMaster_Data/checkpoints/medium_step10000/best"),
    "folk_bolero": Path("D:/MidiMaster_Data/checkpoints/medium_folk_bolero/best"),
    "soup_65_35": Path("D:/MidiMaster_Data/checkpoints/medium_soup_65_35/best"),
    "step10000_rerank": Path("D:/MidiMaster_Data/checkpoints/medium_step10000/best"),
    "folk_bolero_rerank": Path("D:/MidiMaster_Data/checkpoints/medium_folk_bolero/best"),
}


def extract_active_window(score: symusic.Score, window_bars: int = 8) -> symusic.Score:
    """Slice an active `window_bars` segment (4/4 equivalent) starting at the densest region."""
    tpq = max(1, int(score.ticks_per_quarter))
    bar_ticks = tpq * 4
    win_ticks = bar_ticks * window_bars

    all_starts = [int(n.start) for tr in score.tracks for n in tr.notes]
    if not all_starts:
        return score.copy()
    first_t = min(all_starts)
    start_bar = max(0, first_t // bar_ticks)
    start_tick = start_bar * bar_ticks
    end_tick = start_tick + win_ticks

    out = symusic.Score(tpq)
    if score.tempos:
        t0 = score.tempos[0]
        out.tempos.append(symusic.Tempo(time=0, qpm=float(t0.qpm)))
    else:
        out.tempos.append(symusic.Tempo(time=0, qpm=96.0))
    out.time_signatures.append(symusic.TimeSignature(time=0, numerator=4, denominator=4))

    for tr in score.tracks:
        ntr = symusic.Track(name=tr.name, program=tr.program, is_drum=tr.is_drum)
        for n in tr.notes:
            if start_tick <= n.start < end_tick:
                dur = min(int(n.duration), max(1, end_tick - int(n.start)))
                ntr.notes.append(
                    symusic.Note(
                        time=int(n.start) - start_tick,
                        duration=dur,
                        pitch=int(n.pitch),
                        velocity=int(n.velocity),
                    )
                )
        if ntr.notes:
            out.tracks.append(ntr)
    return out


def pick_target_track_idx(score: symusic.Score) -> int:
    """Select a non-drum melodic/accompaniment track with >= 8 notes (preferring non-bass)."""
    candidates: List[Tuple[int, int]] = []
    for idx, tr in enumerate(score.tracks):
        if tr.is_drum or len(tr.notes) < 8:
            continue
        mean_pitch = sum(n.pitch for n in tr.notes) / len(tr.notes)
        score_rank = len(tr.notes) + (50 if mean_pitch >= 52 else 0)
        candidates.append((score_rank, idx))
    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]
    for idx, tr in enumerate(score.tracks):
        if tr.notes:
            return idx
    raise ValueError("Score has no non-empty tracks to mask.")


def mask_score_for_task(
    score: symusic.Score,
    task: str,
    target_track_idx: Optional[int] = None,
    bar_start: int = 2,
    bar_end: int = 5,
) -> Tuple[symusic.Score, List[symusic.Note], int, int]:
    """Hide either a full track (`track`) or a bar span (`barspan`) without leaking GT notes."""
    if not score.tracks:
        raise ValueError("Cannot mask empty score.")
    t_idx = pick_target_track_idx(score) if target_track_idx is None else int(target_track_idx)
    if t_idx < 0 or t_idx >= len(score.tracks):
        raise IndexError(f"target_track_idx={t_idx} out of range (0..{len(score.tracks)-1})")

    tpq = max(1, int(score.ticks_per_quarter))
    bar_ticks = tpq * 4
    masked = score.copy()
    target_tr = masked.tracks[t_idx]
    inst_id = resolve_instrument_id(int(target_tr.program), bool(target_tr.is_drum), target_tr.name)

    if task == "track":
        gt_notes = list(target_tr.notes)
        del masked.tracks[t_idx]
        return masked, gt_notes, inst_id, t_idx

    if task == "barspan":
        start_tick = max(0, int(bar_start)) * bar_ticks
        end_tick = max(start_tick + bar_ticks, (int(bar_end) + 1) * bar_ticks)
        kept: List[symusic.Note] = []
        gt_notes: List[symusic.Note] = []
        for n in target_tr.notes:
            if start_tick <= int(n.start) < end_tick:
                gt_notes.append(n)
            else:
                kept.append(n)
        target_tr.notes.clear()
        target_tr.notes.extend(kept)
        return masked, gt_notes, inst_id, t_idx

    raise ValueError(f"Unsupported task: {task!r}")


def _pitch_class_hist(notes: Sequence[symusic.Note]) -> List[float]:
    hist = [0.0] * 12
    for n in notes:
        hist[int(n.pitch) % 12] += max(1, int(n.duration))
    total = sum(hist)
    if total > 0:
        hist = [v / total for v in hist]
    return hist


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(dot / (na * nb))


def compute_infill_metrics(
    pred_notes: Sequence[symusic.Note],
    gt_notes: Sequence[symusic.Note],
    tpq: int = 480,
    context_notes: Optional[Sequence[symusic.Note]] = None,
) -> Dict[str, float]:
    """Compute objective comparison metrics against hidden GT + self-repetition."""
    n_pred = len(pred_notes)
    n_gt = len(gt_notes)
    if n_pred == 0:
        return {
            "note_count": 0.0,
            "gt_note_count": float(n_gt),
            "pitch_class_overlap": 0.0,
            "density_ratio": 0.0,
            "onset_f1_16th": 0.0,
            "ngram_rep3": 1.0,
            "ngram_rep4": 1.0,
            "unique_pitch_classes": 0.0,
            "context_pitch_class_overlap": 0.0,
        }

    pc_sim = _cosine_sim(_pitch_class_hist(pred_notes), _pitch_class_hist(gt_notes))
    density_ratio = float(n_pred) / float(max(1, n_gt))

    grid = max(1, int(round(tpq / 4)))
    pred_onsets = Counter(int(round(n.start / grid)) for n in pred_notes)
    gt_onsets = Counter(int(round(n.start / grid)) for n in gt_notes)
    tp = sum(min(pred_onsets[k], gt_onsets[k]) for k in pred_onsets)
    prec = tp / max(1, sum(pred_onsets.values()))
    rec = tp / max(1, sum(gt_onsets.values()))
    onset_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    ordered = sorted(pred_notes, key=lambda n: (int(n.start), int(n.pitch)))
    tokens = [(int(n.pitch), max(1, int(round(n.duration / grid)))) for n in ordered]

    def _rep_rate(k: int) -> float:
        if len(tokens) < k + 1:
            return 0.0
        grams = [tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]
        seen = set()
        repeats = 0
        for g in grams:
            if g in seen:
                repeats += 1
            else:
                seen.add(g)
        return float(repeats) / float(len(grams))

    unique_pcs = float(len({int(n.pitch) % 12 for n in pred_notes}))
    context_pc_overlap = 0.0
    if context_notes:
        pred_pcs = {int(note.pitch) % 12 for note in pred_notes}
        context_pcs = {int(note.pitch) % 12 for note in context_notes}
        context_pc_overlap = len(pred_pcs & context_pcs) / max(1, len(pred_pcs))
    return {
        "note_count": float(n_pred),
        "gt_note_count": float(n_gt),
        "pitch_class_overlap": round(pc_sim, 4),
        "density_ratio": round(density_ratio, 4),
        "onset_f1_16th": round(onset_f1, 4),
        "ngram_rep3": round(_rep_rate(3), 4),
        "ngram_rep4": round(_rep_rate(4), 4),
        "unique_pitch_classes": unique_pcs,
        "context_pitch_class_overlap": round(context_pc_overlap, 4),
    }


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_eval(
    songs_dir: Path,
    out_dir: Path,
    engines: Sequence[str],
    tasks: Sequence[str],
    variants: int = 3,
    seed: int = 7,
    window_bars: int = 8,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    midi_files = sorted([p for p in songs_dir.rglob("*.mid*") if p.is_file()])
    if not midi_files:
        raise FileNotFoundError(f"No MIDI files found in {songs_dir}")

    device = torch.device("cpu")
    loaded_models: Dict[str, Tuple[object, object]] = {}
    for eng in engines:
        ckpt = DEFAULT_ENGINES.get(eng)
        if ckpt is None or not (ckpt / "model.safetensors").exists():
            raise FileNotFoundError(f"Checkpoint for engine {eng!r} not found at {ckpt}")
        loaded_models[eng] = load_trained_model(ckpt, device=device)

    records: List[Dict[str, object]] = []
    for song_path in midi_files:
        raw_sc = symusic.Score(str(song_path))
        win_sc = extract_active_window(raw_sc, window_bars=window_bars)
        gt_path = out_dir / f"{song_path.stem}__ground_truth.mid"
        win_sc.dump_midi(str(gt_path))

        for task in tasks:
            masked_sc, gt_notes, inst_id, target_idx = mask_score_for_task(win_sc, task=task)
            masked_path = out_dir / f"{song_path.stem}__{task}__masked.mid"
            masked_sc.dump_midi(str(masked_path))

            mean_pitch = sum(int(n.pitch) for n in gt_notes) / max(1, len(gt_notes))
            role_id = infer_track_role(
                inst_id=inst_id,
                is_drum=bool(win_sc.tracks[target_idx].is_drum),
                mean_pitch=mean_pitch,
                polyphony_ratio=0.1,
                notes_per_bar=max(1.0, len(gt_notes) / max(1, window_bars)),
                track_name=win_sc.tracks[target_idx].name,
            )
            r_name = TRACK_ROLES[role_id] if 0 <= role_id < len(TRACK_ROLES) else "MELODY_LEAD"

            for eng in engines:
                model, tok = loaded_models[eng]
                for v in range(1, variants + 1):
                    v_seed = seed + v * 101
                    _seed_all(v_seed)
                    out_mid = out_dir / f"{song_path.stem}__{task}__{eng}__v{v}.mid"
                    t0 = time.time()
                    if out_mid.exists():
                        clean_sc = symusic.Score(str(out_mid))
                        if task == "track":
                            pred_notes = list(clean_sc.tracks[-1].notes) if clean_sc.tracks else []
                        else:
                            tpq = max(1, int(clean_sc.ticks_per_quarter))
                            s_tk, e_tk = 2 * tpq * 4, 6 * tpq * 4
                            pred_notes = (
                                [n for n in clean_sc.tracks[target_idx].notes if s_tk <= n.start < e_tk]
                                if target_idx < len(clean_sc.tracks)
                                else []
                            )
                    elif eng.endswith("_rerank"):
                        ranked = generate_ranked_infill_variants(
                            model,
                            tok,
                            device,
                            input_midi_path=masked_path,
                            task=task,
                            target_inst_id=inst_id,
                            target_role_name=r_name,
                            target_slot_idx=target_idx,
                            bar_start=2,
                            bar_end=5,
                            n_variants=3,
                            base_seed=v_seed,
                        )
                        clean_sc = ranked[0][1]
                        if task == "track":
                            pred_notes = list(clean_sc.tracks[-1].notes) if clean_sc.tracks else []
                        else:
                            tpq = max(1, int(clean_sc.ticks_per_quarter))
                            s_tk, e_tk = 2 * tpq * 4, 6 * tpq * 4
                            pred_notes = (
                                [n for n in clean_sc.tracks[target_idx].notes if s_tk <= n.start < e_tk]
                                if target_idx < len(clean_sc.tracks)
                                else []
                            )
                        clean_sc.dump_midi(str(out_mid))
                    elif task == "track":
                        pred_sc = infill_track_on_midi(
                            model,
                            tok,
                            device,
                            input_midi_path=masked_path,
                            target_inst_id=inst_id,
                            target_role_name=r_name,
                            temperature=0.98,
                        )
                        pred_notes = list(pred_sc.tracks[-1].notes) if pred_sc.tracks else []
                        clean_sc = polish_score_for_notation(pred_sc)
                        clean_sc.dump_midi(str(out_mid))
                    else:
                        res = infill_bar_span_on_midi(
                            model,
                            tok,
                            device,
                            input_source=masked_path,
                            target_slot_idx=target_idx,
                            bar_start=2,
                            bar_end=5,
                            temperature=0.98,
                            seed=v_seed,
                        )
                        pred_sc = res.score
                        tpq = max(1, int(pred_sc.ticks_per_quarter))
                        s_tk, e_tk = 2 * tpq * 4, 6 * tpq * 4
                        pred_notes = (
                            [n for n in pred_sc.tracks[target_idx].notes if s_tk <= n.start < e_tk]
                            if target_idx < len(pred_sc.tracks)
                            else []
                        )
                        clean_sc = polish_score_for_notation(pred_sc)
                        clean_sc.dump_midi(str(out_mid))
                    metrics = compute_infill_metrics(pred_notes, gt_notes, tpq=int(win_sc.ticks_per_quarter))
                    elapsed = round(time.time() - t0, 2)
                    records.append(
                        {
                            "song": song_path.name,
                            "task": task,
                            "engine": eng,
                            "variant": v,
                            "elapsed_s": elapsed,
                            "midi_file": str(out_mid),
                            "gt_file": str(gt_path),
                            **metrics,
                        }
                    )

    csv_path = out_dir / "listening_sheet.csv"
    fieldnames = [
        "song",
        "task",
        "engine",
        "variant",
        "note_count",
        "gt_note_count",
        "pitch_class_overlap",
        "density_ratio",
        "onset_f1_16th",
        "ngram_rep3",
        "ngram_rep4",
        "unique_pitch_classes",
        "context_pitch_class_overlap",
        "elapsed_s",
        "midi_file",
        "gt_file",
        "human_score_1_to_5",
        "notes",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = {k: rec.get(k, "") for k in fieldnames}
            writer.writerow(row)

    summary: Dict[str, Dict[str, float]] = {}
    for eng in engines:
        sub = [r for r in records if r["engine"] == eng]
        if not sub:
            continue
        summary[eng] = {
            "runs": float(len(sub)),
            "avg_pitch_class_overlap": round(sum(float(r["pitch_class_overlap"]) for r in sub) / len(sub), 4),
            "avg_onset_f1_16th": round(sum(float(r["onset_f1_16th"]) for r in sub) / len(sub), 4),
            "avg_ngram_rep3": round(sum(float(r["ngram_rep3"]) for r in sub) / len(sub), 4),
            "avg_unique_pitch_classes": round(sum(float(r["unique_pitch_classes"]) for r in sub) / len(sub), 4),
        }

    payload = {"summary": summary, "records": records, "listening_sheet": str(csv_path)}
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Hide-and-fill MIDI infill benchmark")
    parser.add_argument("--songs", default="D:/MidiMaster_Data/eval/holdout")
    parser.add_argument("--engines", default="step10000,folk_bolero")
    parser.add_argument("--tasks", default="track,barspan")
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--window-bars", type=int, default=8)
    parser.add_argument("--out", default=f"D:/MidiMaster_Data/eval/runs/{int(time.time())}")
    args = parser.parse_args()

    res = run_eval(
        songs_dir=Path(args.songs),
        out_dir=Path(args.out),
        engines=[e.strip() for e in args.engines.split(",") if e.strip()],
        tasks=[t.strip() for t in args.tasks.split(",") if t.strip()],
        variants=args.variants,
        seed=args.seed,
        window_bars=args.window_bars,
    )
    print(json.dumps(res["summary"], indent=2))
    print("Listening sheet:", res["listening_sheet"])


if __name__ == "__main__":
    main()
