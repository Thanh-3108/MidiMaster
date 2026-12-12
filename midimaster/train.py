"""Training engine for MidiMasterModel supporting NVIDIA CUDA and CPU AVX-512/bf16."""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch.nn.parallel import DistributedDataParallel as DDP

from midimaster.model import MidiMasterModel, build_model_from_profile
from midimaster.tokenizer import MidiMasterTokenizer


def resolve_device(preferred: str = "auto") -> Tuple[torch.device, str]:
    """Select best compute device: cuda -> cpu (with AVX-512/bf16); dml only if functional."""
    pref = preferred.lower()
    if pref in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda"), f"cuda ({torch.cuda.get_device_name(0)})"
    if pref in ("dml", "directml"):
        try:
            import torch_directml

            dml = torch_directml.device()
            name = torch_directml.device_name(0)
            return dml, f"directml ({name})"
        except Exception as e:
            raise RuntimeError(
                f"DirectML backend unavailable with installed PyTorch ({torch.__version__}): {e}. "
                "Use --device auto or --device cpu locally, or --device cuda on Cloud GPU."
            ) from e
    torch.set_num_threads(min(12, max(4, (os.cpu_count() or 8) - 2)))
    return torch.device("cpu"), f"cpu ({torch.get_num_threads()} threads, bf16)"


class MemmapTokenDataset:
    """Zero-copy uint16 memmap dataset with document-aligned sampling when offsets exist."""

    def __init__(self, bin_path: str | Path, seq_len: int, pad_id: int = 0) -> None:
        self.path = Path(bin_path)
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.total_tokens = len(self.data)
        if self.total_tokens < 4:
            raise ValueError(f"Dataset {self.path} is empty ({self.total_tokens} tokens).")

        offsets_path = self.path.with_name(f"{self.path.stem}_offsets.npy")
        self.offsets: Optional[np.ndarray] = None
        if offsets_path.exists():
            arr = np.load(offsets_path)
            if len(arr) > 0:
                self.offsets = arr

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.offsets is not None:
            n_docs = len(self.offsets)
            if rng is not None:
                doc_idxs = rng.integers(0, n_docs, size=(batch_size,))
            else:
                doc_idxs = np.random.randint(0, n_docs, size=(batch_size,))

            x_np = np.full((batch_size, self.seq_len), self.pad_id, dtype=np.int64)
            y_np = np.full((batch_size, self.seq_len), self.pad_id, dtype=np.int64)
            max_valid = 1
            for b, idx in enumerate(doc_idxs):
                st, ln = int(self.offsets[idx, 0]), int(self.offsets[idx, 1])
                if ln <= 1:
                    continue
                if ln > self.seq_len + 1:
                    # Slice aligned to start or random offset within same document (never crossing EOS)
                    sub_off = 0 if rng is not None else random.choice([0, random.randint(0, ln - (self.seq_len + 1))])
                    slice_arr = self.data[st + sub_off : st + sub_off + self.seq_len + 1].astype(np.int64)
                else:
                    slice_arr = self.data[st : st + ln].astype(np.int64)
                valid_len = min(self.seq_len, len(slice_arr) - 1)
                x_np[b, :valid_len] = slice_arr[:valid_len]
                y_np[b, :valid_len] = slice_arr[1 : 1 + valid_len]
                if valid_len > max_valid:
                    max_valid = valid_len
            # Trim trailing all-PAD columns (rounded up to multiple of 64) to cut attention VRAM & speed up steps
            trim_len = min(self.seq_len, ((max_valid + 63) // 64) * 64)
            return torch.from_numpy(x_np[:, :trim_len]).to(device), torch.from_numpy(y_np[:, :trim_len]).to(device)

        # Fallback raw sliding window if legacy shard has no offsets file
        if self.total_tokens <= self.seq_len + 2:
            raise ValueError(f"Dataset {self.path} ({self.total_tokens} tokens) smaller than seq_len+2 ({self.seq_len+2}).")
        max_start = self.total_tokens - self.seq_len - 1
        starts = rng.integers(0, max_start, size=(batch_size,)) if rng is not None else np.random.randint(0, max_start, size=(batch_size,))
        x_np = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y_np = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return torch.from_numpy(x_np).to(device), torch.from_numpy(y_np).to(device)


def get_cosine_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_loss(
    model: MidiMasterModel,
    val_ds: MemmapTokenDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    pad_id: int,
    amp_dtype: Optional[torch.dtype] = None,
    seed: int = 2026,
) -> float:
    """Deterministic validation loss evaluation using fixed seeded batches."""
    model.eval()
    losses = []
    amp_dev = "cuda" if device.type == "cuda" else "cpu"
    val_rng = np.random.default_rng(seed)
    for _ in range(eval_batches):
        x, y = val_ds.sample_batch(batch_size, device, rng=val_rng)
        if amp_dtype is not None:
            with torch.amp.autocast(amp_dev, dtype=amp_dtype):
                _, loss, _ = model(x, y, pad_id=pad_id)
        else:
            _, loss, _ = model(x, y, pad_id=pad_id)
        if loss is not None:
            losses.append(float(loss.detach().cpu()))
    model.train()
    return float(sum(losses) / max(1, len(losses)))


def save_checkpoint(
    model: MidiMasterModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    val_loss: float,
    best_val: float,
    out_dir: Path,
    tag: str,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_safetensors(state, str(ckpt_dir / "model.safetensors"))

    meta = {
        "step": step,
        "val_loss": val_loss,
        "best_val": best_val,
        "config": model.cfg.__dict__,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    torch.save(
        {
            "step": step,
            "val_loss": val_loss,
            "best_val": best_val,
            "optimizer": optimizer.state_dict(),
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
        },
        ckpt_dir / "trainer_state.pt",
    )
    return ckpt_dir


def train_model(
    processed_dir: str | Path,
    checkpoints_dir: str | Path,
    profile_cfg: Dict[str, object],
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    max_steps: int = 5000,
    learning_rate: float = 4e-4,
    min_lr: float = 3e-5,
    weight_decay: float = 0.1,
    warmup_steps: int = 100,
    eval_interval: int = 200,
    save_interval: int = 400,
    grad_clip: float = 1.0,
    preferred_device: str = "auto",
    resume_from: Optional[str | Path] = None,
    init_weights_from: Optional[str | Path] = None,
    gradient_checkpointing: bool = False,
    outputs_dir: Optional[str | Path] = None,
    eval_batches: int = 64,
) -> Path:
    """Run document-aligned multi-track MIDI Transformer training loop."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    is_ddp = world_size > 1 and preferred_device.lower() in ("auto", "cuda") and torch.cuda.is_available()
    is_main = rank == 0

    if is_ddp:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dev_desc = f"cuda:{local_rank} ({torch.cuda.get_device_name(local_rank)}) x{world_size} DDP"
    else:
        device, dev_desc = resolve_device(preferred_device)

    is_cuda = device.type == "cuda"
    is_dml = device.type == "privateuseone"
    amp_dev = "cuda" if is_cuda else "cpu"
    if is_cuda:
        has_native_bf16 = torch.cuda.get_device_capability(local_rank if is_ddp else 0)[0] >= 8
        amp_dtype: Optional[torch.dtype] = torch.bfloat16 if has_native_bf16 else torch.float16
    elif device.type == "cpu":
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None
    use_scaler = is_cuda and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tok = MidiMasterTokenizer()
    seq_len = int(profile_cfg["seq_len"])
    proc_path = Path(processed_dir)
    train_ds = MemmapTokenDataset(proc_path / "train.bin", seq_len=seq_len, pad_id=tok.pad_id)
    val_ds = MemmapTokenDataset(proc_path / "val.bin", seq_len=seq_len, pad_id=tok.pad_id)

    raw_model = build_model_from_profile(profile_cfg, vocab_size=tok.vocab_size).to(device)
    if is_main:
        print(f"[Train] Device: {dev_desc} | amp={amp_dtype} | scaler={use_scaler} | doc_aligned={train_ds.offsets is not None}", flush=True)
        print(f"[Train] Model parameters: {raw_model.num_parameters():,} | seq_len={seq_len}", flush=True)
        print(f"[Train] Train tokens: {train_ds.total_tokens:,} | Val tokens: {val_ds.total_tokens:,}", flush=True)

    decay_params = [p for p in raw_model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in raw_model.parameters() if p.requires_grad and p.ndim < 2]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        foreach=(not is_dml),
    )

    start_step = 0
    best_val = float("inf")
    last_val = float("inf")
    if resume_from is not None:
        r_dir = Path(resume_from)
        weights = load_safetensors(str(r_dir / "model.safetensors"))
        if raw_model.cfg.tie_word_embeddings and "lm_head.weight" not in weights:
            weights["lm_head.weight"] = weights["tok_emb.weight"]
        raw_model.load_state_dict(weights, strict=True)
        if raw_model.cfg.tie_word_embeddings:
            raw_model.lm_head.weight = raw_model.tok_emb.weight
        t_state_path = r_dir / "trainer_state.pt"
        if t_state_path.exists():
            t_state = torch.load(t_state_path, map_location="cpu", weights_only=False)
            start_step = int(t_state.get("step", 0))
            last_val = float(t_state.get("val_loss", float("inf")))
            best_val = float(t_state.get("best_val", last_val))
            optimizer.load_state_dict(t_state["optimizer"])
            if "py_rng" in t_state:
                random.setstate(t_state["py_rng"])
            if "np_rng" in t_state:
                np.random.set_state(t_state["np_rng"])
            if "torch_rng" in t_state:
                torch.set_rng_state(t_state["torch_rng"])
        if is_main:
            print(f"[Train] Resumed from {r_dir} at step {start_step} (best_val={best_val:.4f})", flush=True)
    elif init_weights_from is not None:
        w_dir = Path(init_weights_from)
        weights = load_safetensors(str(w_dir / "model.safetensors"))
        if raw_model.cfg.tie_word_embeddings and "lm_head.weight" not in weights:
            weights["lm_head.weight"] = weights["tok_emb.weight"]
        raw_model.load_state_dict(weights, strict=True)
        if raw_model.cfg.tie_word_embeddings:
            raw_model.lm_head.weight = raw_model.tok_emb.weight
        if is_main:
            print(f"[Train] Initialized weights from {w_dir} (fresh optimizer & step=0)", flush=True)

    if is_ddp:
        if rank != 0:
            random.seed(random.randint(0, 2**31 - 1) + rank * 1009)
            np.random.seed((int(np.random.randint(0, 2**31 - 1)) + rank * 1009) % (2**32))
            torch.manual_seed(torch.initial_seed() + rank * 1009)
        model: torch.nn.Module = DDP(raw_model, device_ids=[local_rank], output_device=local_rank)
    else:
        model = raw_model

    ckpt_root = Path(checkpoints_dir)
    if is_main:
        ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_root / "train_log.jsonl"

    model.train()
    t_last = time.time()
    running_loss = 0.0
    last_avg_loss = 0.0
    tokens_per_step = batch_size * grad_accum_steps * seq_len * (world_size if is_ddp else 1)
    cur_step = start_step

    try:
        for step in range(start_step, max_steps):
            cur_step = step
            lr = get_cosine_lr(step, warmup_steps, max_steps, learning_rate, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro_idx in range(grad_accum_steps):
                sync_ctx = model.no_sync() if (is_ddp and micro_idx < grad_accum_steps - 1) else contextlib.nullcontext()
                with sync_ctx:
                    x, y = train_ds.sample_batch(batch_size, device)
                    if amp_dtype is not None:
                        with torch.amp.autocast(amp_dev, dtype=amp_dtype):
                            _, loss, _ = model(x, y, pad_id=tok.pad_id, gradient_checkpointing=gradient_checkpointing)
                    else:
                        _, loss, _ = model(x, y, pad_id=tok.pad_id, gradient_checkpointing=gradient_checkpointing)
                    assert loss is not None
                    scaled = loss / grad_accum_steps
                    if use_scaler:
                        scaler.scale(scaled).backward()
                    else:
                        scaled.backward()
                step_loss += float(loss.detach().cpu()) / grad_accum_steps

            if use_scaler:
                scaler.unscale_(optimizer)
            if grad_clip > 0 and not is_dml:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            running_loss += step_loss

            if is_main and ((step + 1) % 10 == 0 or step == start_step):
                dt = max(1e-4, time.time() - t_last)
                t_last = time.time()
                n_logged = 1 if step == start_step else 10
                last_avg_loss = running_loss / n_logged
                running_loss = 0.0
                tok_s = (tokens_per_step * n_logged) / dt
                print(
                    f"step {step+1:>5d}/{max_steps} | loss={last_avg_loss:.4f} | ppl={math.exp(min(20, last_avg_loss)):.2f} "
                    f"| lr={lr:.2e} | {tok_s:,.0f} tok/s",
                    flush=True,
                )

            if (step + 1) % eval_interval == 0 or (step + 1) == max_steps:
                if is_main:
                    val_loss = evaluate_loss(
                        raw_model, val_ds, batch_size=batch_size, eval_batches=eval_batches,
                        device=device, pad_id=tok.pad_id, amp_dtype=amp_dtype,
                    )
                    last_val = val_loss
                    val_ppl = math.exp(min(20, val_loss))
                    print(f"[Eval] step={step+1} | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}", flush=True)
                    with open(log_path, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps({
                            "step": step + 1,
                            "train_loss": last_avg_loss or step_loss,
                            "val_loss": val_loss,
                            "lr": lr,
                        }) + "\n")
                    if val_loss < best_val:
                        best_val = val_loss
                        save_checkpoint(raw_model, optimizer, step + 1, val_loss, best_val, ckpt_root, "best")
                        print(f"[Save] New best checkpoint saved (val_loss={val_loss:.4f})", flush=True)
                        if outputs_dir is not None:
                            try:
                                from midimaster.generate import generate_from_spec

                                out_mid = Path(outputs_dir) / f"sample_step_{step+1}.mid"
                                out_mid.parent.mkdir(parents=True, exist_ok=True)
                                raw_model.eval()
                                sample_score = generate_from_spec(
                                    raw_model, tok, device,
                                    preset="image_ensemble", bars=8, max_new_tokens=600,
                                )
                                sample_score.dump_midi(str(out_mid))
                                print(f"[Sample] Saved {out_mid} ({len(sample_score.tracks)} tracks)", flush=True)
                            except Exception as sample_err:
                                print(f"[Sample] Skipped sample export ({sample_err})", flush=True)
                            finally:
                                raw_model.train()
                if is_ddp:
                    dist.barrier()

            if (step + 1) % save_interval == 0 or (step + 1) == max_steps:
                if is_main:
                    save_checkpoint(raw_model, optimizer, step + 1, last_val, best_val, ckpt_root, "latest")
                if is_ddp:
                    dist.barrier()
    except KeyboardInterrupt:
        if is_main:
            print("\n[Train] Interrupted by user — saving emergency checkpoint...", flush=True)
            save_checkpoint(raw_model, optimizer, cur_step + 1, last_val, best_val, ckpt_root, "latest")
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()

    return ckpt_root / "best"
