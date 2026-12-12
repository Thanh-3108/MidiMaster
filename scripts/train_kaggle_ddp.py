"""DDP fine-tuning launcher for Kaggle 2x T4 GPUs (torchrun --nproc_per_node=2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from midimaster.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MidiMaster medium on Kaggle 2x T4 DDP")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--processed-dir", default="/kaggle/working/midimaster_data/processed")
    parser.add_argument("--checkpoints-dir", default="/kaggle/working/checkpoints/medium_finetune")
    parser.add_argument("--base-ckpt", default=None, help="Initial weights dir (with model.safetensors) for fine-tuning")
    parser.add_argument("--profile", default="medium", choices=["small", "medium", "large"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / args.config).read_text(encoding="utf-8"))
    profile_cfg = dict(cfg["model_profiles"][args.profile])

    ckpt_dir = Path(args.checkpoints_dir)
    latest_ckpt = ckpt_dir / "latest"
    resume_path = latest_ckpt if (latest_ckpt / "model.safetensors").exists() else None

    init_weights = None
    if resume_path is None and args.base_ckpt:
        cand = Path(args.base_ckpt)
        if (cand / "model.safetensors").exists():
            init_weights = cand
        else:
            print(f"[KaggleDDP] Warning: base checkpoint not found at {cand}; starting from random init.")

    low_vram = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 20 * (1024**3)
    use_grad_ckpt = (not args.no_grad_ckpt) and (low_vram or args.profile in ("medium", "large"))

    train_model(
        processed_dir=args.processed_dir,
        checkpoints_dir=ckpt_dir,
        profile_cfg=profile_cfg,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        eval_batches=int(cfg["training"]["eval_batches"]),
        save_interval=args.save_interval,
        preferred_device="cuda",
        resume_from=resume_path,
        init_weights_from=init_weights,
        gradient_checkpointing=use_grad_ckpt,
    )


if __name__ == "__main__":
    main()
