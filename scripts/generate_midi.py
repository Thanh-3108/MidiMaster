"""CLI to generate multi-track MIDI arrangements, infill AI tracks, and run quality gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from midimaster.generate import (
    generate_arrangement_slots,
    infill_bar_span_on_midi,
    infill_track_on_midi,
    load_trained_model,
    polish_score_for_notation,
)
from midimaster.metrics import evaluate_midi_quality
from midimaster.train import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate expressive multi-track MIDI with Midi Master")
    parser.add_argument("--ckpt", required=True, help="Checkpoint directory (containing model.safetensors & config.json)")
    parser.add_argument("--out", default="D:/MidiMaster_Data/outputs/generated.mid")
    parser.add_argument("--device", default="cpu", choices=["auto", "cuda", "dml", "cpu"])
    parser.add_argument("--preset", default="image_ensemble", help="Ensemble preset or 'custom'")
    parser.add_argument("--insts", nargs="+", type=int, default=None, help="Explicit instrument IDs (0-139)")
    parser.add_argument("--bpm", type=float, default=96.0)
    parser.add_argument("--time-sig", default="4_4")
    parser.add_argument("--scale", default="PENTATONIC", choices=["MAJOR", "MINOR", "PENTATONIC", "OTHER"])
    parser.add_argument("--root-pc", type=int, default=2, help="Root pitch class 0..11 (2=D)")
    parser.add_argument("--no-scale-lock", action="store_true")
    parser.add_argument("--density", default="MED", choices=["LOW", "MED", "HIGH"])
    parser.add_argument("--bars", type=int, default=12)
    parser.add_argument("--chords", nargs="+", default=None, help="Optional chord progression (e.g. Am7 Fmaj7 C G)")
    parser.add_argument("--temp", type=float, default=0.92)
    parser.add_argument("--top-p", type=float, default=0.94)
    parser.add_argument("--max-tokens", type=int, default=1400)
    parser.add_argument("--infill-midi", default=None, help="Optional input MIDI file to add an AI track onto")
    parser.add_argument("--infill-inst", type=int, default=128, help="Target instrument ID for --infill-midi")
    parser.add_argument("--infill-role", default="DRUMS", help="Target role for --infill-midi")
    parser.add_argument("--infill-slot", type=int, default=None, help="Target slot index for Bar-Span FIM infilling")
    parser.add_argument("--bar-start", type=int, default=0, help="0-based inclusive start bar for Bar-Span FIM")
    parser.add_argument("--bar-end", type=int, default=None, help="0-based inclusive end bar for Bar-Span FIM")
    parser.add_argument("--chord-bias", type=float, default=1.25, help="Chord-tone logit boost during melodic sampling")
    parser.add_argument("--density-bias", type=float, default=0.0, help="Note density logit shaping")
    parser.add_argument("--expression-depth", type=float, default=1.0, help="Expression depth scale (0.0..2.0)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--musescore", action="store_true", help="Snap notes to clean notation grid for MuseScore")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device, dev_desc = resolve_device(args.device)
    print(f"[Generate] Using {dev_desc}")
    model, tok = load_trained_model(args.ckpt, device=device)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.infill_midi:
        if args.bar_end is not None or args.infill_slot is not None:
            target_slot = int(args.infill_slot) if args.infill_slot is not None else 0
            b_end = int(args.bar_end) if args.bar_end is not None else max(args.bar_start, args.bars - 1)
            res = infill_bar_span_on_midi(
                model=model,
                tok=tok,
                device=device,
                input_source=args.infill_midi,
                target_slot_idx=target_slot,
                bar_start=args.bar_start,
                bar_end=b_end,
                chords=args.chords,
                chord_bias=args.chord_bias,
                scale=args.scale,
                root_pc=args.root_pc,
                scale_lock=(not args.no_scale_lock),
                density=args.density,
                density_bias=args.density_bias,
                expression_depth=args.expression_depth,
                temperature=args.temp,
                top_p=args.top_p,
                max_new_tokens=args.max_tokens,
                seed=args.seed,
            )
            out_path.write_bytes(res.midi_bytes)
            score = res.score
            report = res.quality_report
        else:
            score = infill_track_on_midi(
                model,
                tok,
                device,
                input_midi_path=args.infill_midi,
                target_inst_id=args.infill_inst,
                target_role_name=args.infill_role,
                temperature=args.temp,
                top_p=args.top_p,
                chords=args.chords,
                chord_bias=args.chord_bias,
            )
            if args.musescore:
                score = polish_score_for_notation(score)
            score.dump_midi(str(out_path))
            report = evaluate_midi_quality(score, expected_scale=None)
    else:
        preset = None if args.insts else args.preset
        res = generate_arrangement_slots(
            model=model,
            tok=tok,
            device=device,
            inst_ids=args.insts,
            preset=preset,
            bpm=args.bpm,
            time_sig=args.time_sig,
            scale=args.scale,
            root_pc=args.root_pc,
            scale_lock=(not args.no_scale_lock),
            density=args.density,
            density_bias=args.density_bias,
            bars=args.bars,
            chords=args.chords,
            chord_bias=args.chord_bias,
            expression_depth=args.expression_depth,
            temperature=args.temp,
            top_p=args.top_p,
            max_new_tokens=args.max_tokens,
            seed=args.seed,
        )
        score = polish_score_for_notation(res.score) if args.musescore else res.score
        if args.musescore:
            score.dump_midi(str(out_path))
            report = evaluate_midi_quality(score, expected_scale=args.scale)
        else:
            out_path.write_bytes(res.midi_bytes)
            report = res.quality_report

    print(f"[Generate] Saved {out_path} | Tracks: {len(score.tracks)}")
    for t in score.tracks:
        print(f"  - {t.name} (program={t.program}, is_drum={t.is_drum}, notes={len(t.notes)})")
    print(f"[Quality Gate] {json.dumps(report)}")


if __name__ == "__main__":
    main()
