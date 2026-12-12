"""CLI for high-quality generation using pretrained SkyTNT tv2o-medium + optional LoRA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from midimaster.metrics import evaluate_midi_quality
from midimaster.pretrained_engine import (
    IMAGE_ENSEMBLE_CHANNELS,
    PRETRAINED_DIR,
    generate_with_skytnt,
    load_skytnt_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate musical multi-track MIDI using pretrained SkyTNT tv2o-medium")
    parser.add_argument("--model-dir", default=str(PRETRAINED_DIR))
    parser.add_argument("--lora-dir", default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--out", default="D:/MidiMaster_Data/outputs/pro_ensemble.mid")
    parser.add_argument("--bpm", type=int, default=92)
    parser.add_argument("--time-sig", default="4/4")
    parser.add_argument("--key-sf", type=int, default=2, help="Key fifths (-7..+7, e.g. 0=C, 2=D)")
    parser.add_argument("--key-mi", type=int, default=0, help="0=Major, 1=Minor")
    parser.add_argument("--events", type=int, default=640, help="Number of MIDI events to generate")
    parser.add_argument("--temp", type=float, default=0.95)
    parser.add_argument("--top-p", type=float, default=0.96)
    parser.add_argument("--top-k", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-midi", default=None, help="Optional MIDI file to continue from")
    parser.add_argument("--no-pitch-lock", action="store_true")
    args = parser.parse_args()

    model, tokenizer = load_skytnt_model(args.model_dir, lora_dir=args.lora_dir, device="cpu")
    score = generate_with_skytnt(
        model,
        tokenizer,
        channel_specs=IMAGE_ENSEMBLE_CHANNELS,
        bpm=args.bpm,
        time_sig=args.time_sig,
        key_sf=args.key_sf,
        key_mi=args.key_mi,
        max_events=args.events,
        temp=args.temp,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed,
        prompt_midi_path=args.prompt_midi,
        enable_pitch_lock=(not args.no_pitch_lock),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    score.dump_midi(str(out_path))
    print(f"[Pro] Saved {out_path} | TPQ={score.ticks_per_quarter} | Tracks={len(score.tracks)}")
    for tr in score.tracks:
        pitches = [n.pitch for n in tr.notes]
        if not pitches:
            continue
        print(
            f"  - {tr.name or 'Track':38s} prog={tr.program:3d} drum={str(tr.is_drum):5s} "
            f"notes={len(tr.notes):4d} pitch=[{min(pitches)}..{max(pitches)}]"
        )
    report = evaluate_midi_quality(score)
    print(f"[Quality Gate] {json.dumps(report)}")


if __name__ == "__main__":
    main()
