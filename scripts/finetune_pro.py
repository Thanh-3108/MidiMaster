"""CLI to LoRA fine-tune SkyTNT tv2o-medium on Chinese Folk + POP909 + MidiCaps."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from midimaster.finetune_skytnt import finetune_skytnt_lora


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune SkyTNT tv2o-medium on MidiMaster datasets")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-interval", type=int, default=40)
    parser.add_argument("--max-midicaps", type=int, default=8000)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--out", default="D:/MidiMaster_Data/checkpoints/skytnt_lora")
    args = parser.parse_args()

    finetune_skytnt_lora(
        out_lora_dir=args.out,
        max_steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        eval_interval=args.eval_interval,
        max_midicaps=args.max_midicaps,
        device=args.device,
    )


if __name__ == "__main__":
    main()
