"""One-script Cloud GPU (Colab / Kaggle / RunPod / Vast.ai) setup & deep training runner."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale Midi Master deep training on Cloud NVIDIA GPU")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--work-dir", default="/content/MidiMaster_Data")
    parser.add_argument("--profile", default="medium", choices=["small", "medium", "large"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--grad-ckpt", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / args.config).read_text(encoding="utf-8"))
    dcfg = cfg["data"]

    work = Path(args.work_dir)
    raw_dir = work / "raw"
    proc_dir = work / "processed"
    ckpt_dir = work / "checkpoints" / args.profile
    hf_cache = work / "hf_cache"
    os.environ["HF_HOME"] = str(hf_cache)

    if not args.skip_data and not (proc_dir / "train.bin").exists():
        from midimaster.data_pipeline import build_tokenized_dataset, download_datasets

        sources = download_datasets(
            raw_dir=raw_dir,
            hf_cache=hf_cache,
            sources=("pop909", "chinese_folk", "midicaps"),
            extract_midicaps_limit=None,
        )
        build_tokenized_dataset(
            source_dirs=sources,
            processed_dir=proc_dir,
            chunk_bars=int(dcfg["chunk_bars"]),
            stride_bars=int(dcfg["chunk_stride_bars"]),
            max_chunks_per_song=int(dcfg["max_chunks_per_song"]),
            max_chunk_tokens=int(dcfg["max_chunk_tokens"]),
            max_tracks_per_song=int(dcfg["max_tracks_per_song"]),
            min_notes_per_song=int(dcfg["min_notes_per_song"]),
            min_bars_per_song=int(dcfg["min_bars_per_song"]),
            fim_probability=float(dcfg["fim_probability"]),
            val_split_ratio=float(dcfg["val_split_ratio"]),
            pitch_augment_range=int(dcfg["pitch_augment_range"]),
            workers=args.workers,
        )

    import torch
    from midimaster.train import train_model

    profile_cfg = dict(cfg["model_profiles"][args.profile])
    latest_ckpt = ckpt_dir / "latest"
    resume_path = latest_ckpt if (latest_ckpt / "model.safetensors").exists() else None
    low_vram = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 22 * (1024**3)
    use_grad_ckpt = args.grad_ckpt or (args.profile == "large") or (low_vram and args.profile in ("medium", "large"))

    train_model(
        processed_dir=proc_dir,
        checkpoints_dir=ckpt_dir,
        profile_cfg=profile_cfg,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        min_lr=args.lr * 0.1,
        warmup_steps=500,
        eval_interval=500,
        eval_batches=int(cfg["training"]["eval_batches"]),
        save_interval=1000,
        preferred_device="cuda",
        resume_from=resume_path,
        gradient_checkpointing=use_grad_ckpt,
    )


if __name__ == "__main__":
    main()
