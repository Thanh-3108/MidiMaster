"""CLI to train MidiMasterModel locally (CPU AVX-512 bfloat16 / CUDA)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from midimaster.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Midi Master generative MIDI Transformer")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default=None, choices=["tiny", "small", "medium", "large"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "dml", "cpu"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--resume", default=None, help="Path to checkpoint dir to resume from")
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tr = cfg["training"]
    prof_name = args.profile or tr["profile"]
    profile_cfg = cfg["model_profiles"][prof_name]

    train_model(
        processed_dir=cfg["paths"]["processed_dir"],
        checkpoints_dir=Path(cfg["paths"]["checkpoints_dir"]) / prof_name,
        profile_cfg=profile_cfg,
        batch_size=args.batch_size or int(tr["batch_size"]),
        grad_accum_steps=args.grad_accum or int(tr["grad_accum_steps"]),
        max_steps=args.max_steps or int(tr["max_steps"]),
        learning_rate=args.lr or float(tr["learning_rate"]),
        min_lr=float(tr["min_lr"]),
        weight_decay=float(tr["weight_decay"]),
        warmup_steps=int(tr["warmup_steps"]),
        eval_interval=args.eval_interval or int(tr["eval_interval"]),
        eval_batches=args.eval_batches or int(tr["eval_batches"]),
        save_interval=args.save_interval or int(tr["save_interval"]),
        grad_clip=float(tr["grad_clip"]),
        preferred_device=args.device,
        resume_from=args.resume,
        gradient_checkpointing=args.grad_ckpt,
        outputs_dir=cfg["paths"]["outputs_dir"],
    )


if __name__ == "__main__":
    main()
