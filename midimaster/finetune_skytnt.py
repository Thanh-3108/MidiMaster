"""LoRA fine-tuning pipeline for SkyTNT midi-model-tv2o-medium on East Asian + Multi-Track MIDI.

Explicitly handles:
  1. East Asian GM patch mapping (Erhu->110, Guzheng->107, Pipa->106, Dizi->75, NewAge->88)
  2. Dual-network LoRA attachment verifying BOTH `net` (event transformer) and `net_token` (attribute decoder)
  3. Track-channel shuffling & random-start slicing so continuation & track addition remain strong
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType
from safetensors.torch import load_file as safe_load_file
from safetensors.torch import save_file as safe_save_file

from midimaster.pretrained_engine import PRETRAINED_DIR, _ensure_skytnt_on_path

EAST_ASIAN_GM_PATCHES = [110, 107, 75, 106, 46, 40, 73]  # Fiddle/Erhu, Koto/Guzheng, PanFlute/Dizi, Shamisen/Pipa, Harp, Violin, Flute


def collect_balanced_midi_paths(
    raw_dir: str | Path = "D:/MidiMaster_Data/raw",
    max_midicaps: int = 8000,
    val_ratio: float = 0.03,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Gather balanced (tag, path) pairs with strict source-level split BEFORE upsampling."""
    raw = Path(raw_dir)
    rng = random.Random(seed)
    train_items: List[Tuple[str, str]] = []
    val_items: List[Tuple[str, str]] = []

    def _split_source(tag: str, paths: List[str], train_upsample: int = 1) -> None:
        paths = list(dict.fromkeys(paths))
        rng.shuffle(paths)
        n_val = max(1, int(len(paths) * val_ratio)) if paths else 0
        val_items.extend((tag, p) for p in paths[:n_val])
        tr = paths[n_val:]
        for _ in range(max(1, train_upsample)):
            train_items.extend((tag, p) for p in tr)

    pop_dir = raw / "pop909_cl" / "POP909_chord_annotated"
    if pop_dir.exists():
        _split_source("pop909", sorted(str(p) for p in pop_dir.glob("*.mid")), train_upsample=3)

    folk_dir = raw / "chinese_folk" / "melody-only"
    if folk_dir.exists():
        _split_source("chinese_folk", sorted(str(p) for p in folk_dir.rglob("*.mid")), train_upsample=1)

    mc_dir = raw / "midicaps" / "extracted"
    if mc_dir.exists():
        mc_files = [str(p) for p in mc_dir.rglob("*.mid")]
        rng.shuffle(mc_files)
        _split_source("midicaps", mc_files[:max_midicaps], train_upsample=1)

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def load_tokenized_sample(
    tag: str,
    path: str,
    tokenizer,
    max_len: int = 512,
    aug: bool = True,
    rng: Optional[random.Random] = None,
) -> Optional[np.ndarray]:
    """Tokenize one MIDI file into SkyTNT V2 event array (T, 8) with East Asian & track augmentation."""
    _ensure_skytnt_on_path()
    import MIDI

    rng = rng or random
    try:
        raw_bytes = Path(path).read_bytes()
        if len(raw_bytes) < 128 or len(raw_bytes) > 384000:
            return None
        score = MIDI.midi2score(raw_bytes)
        if max([0] + [len(tr) for tr in score[1:]]) == 0:
            return None

        # For solo Chinese folk melodies, inject authentic East Asian GM patch & occasional octave doubling
        if tag == "chinese_folk":
            chosen_patch = rng.choice(EAST_ASIAN_GM_PATCHES)
            for tr in score[1:]:
                for ev in tr:
                    if ev[0] == "patch_change":
                        ev[3] = chosen_patch
            # Prepend patch_change if missing
            if score[1:]:
                has_pc = any(ev[0] == "patch_change" for tr in score[1:] for ev in tr)
                if not has_pc:
                    score[1].insert(0, ["patch_change", 0, 0, chosen_patch])

        # Track permutation / channel remapping on 40% of samples to preserve track-addition flexibility
        remap = rng.random() < 0.40
        seq = tokenizer.tokenize(score, cc_eps=4, tempo_eps=4, remap_track_channel=remap)
        if len(seq) < 32:
            return None
        if aug:
            seq = tokenizer.augment(seq)
        arr = np.asarray(seq, dtype=np.int64)
        if arr.shape[0] > max_len:
            start = rng.choice([0, rng.randrange(0, arr.shape[0] - max_len)])
            arr = arr[start : start + max_len]
        return arr
    except Exception:
        return None


def sample_skytnt_batch(
    items: Sequence[Tuple[str, str]],
    tokenizer,
    batch_size: int,
    max_len: int,
    aug: bool,
    device: torch.device,
    rng: Optional[random.Random] = None,
) -> Optional[torch.Tensor]:
    rng = rng or random
    seqs: List[np.ndarray] = []
    attempts = 0
    while len(seqs) < batch_size and attempts < batch_size * 8:
        attempts += 1
        tag, path = rng.choice(items)
        arr = load_tokenized_sample(tag, path, tokenizer, max_len=max_len, aug=aug, rng=rng)
        if arr is not None:
            seqs.append(arr)
    if not seqs:
        return None
    target_len = max(s.shape[0] for s in seqs)
    padded = []
    for s in seqs:
        if s.shape[0] < target_len:
            s = np.pad(s, ((0, target_len - s.shape[0]), (0, 0)), mode="constant", constant_values=tokenizer.pad_id)
        padded.append(torch.from_numpy(s))
    return torch.stack(padded, dim=0).to(device)


def attach_dual_lora(model, r: int = 32, lora_alpha: int = 64, lora_dropout: float = 0.05) -> Dict[str, int]:
    """Attach LoRA adapters to BOTH `net` (event sequence) and `net_token` (note attribute decoder)."""
    model.requires_grad_(False)
    lora_config = LoraConfig(
        r=r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type=TaskType.CAUSAL_LM,
        bias="none",
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
    model.add_adapter(lora_config)

    net_trainable = 0
    net_token_trainable = 0
    total_trainable = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            n = p.numel()
            total_trainable += n
            if name.startswith("net."):
                net_trainable += n
            elif name.startswith("net_token."):
                net_token_trainable += n

    if net_trainable == 0 or net_token_trainable == 0:
        raise RuntimeError(
            f"LoRA must attach to BOTH net and net_token! Got net={net_trainable}, net_token={net_token_trainable}"
        )
    return {
        "total_trainable": total_trainable,
        "net_trainable": net_trainable,
        "net_token_trainable": net_token_trainable,
        "total_params": sum(p.numel() for p in model.parameters()),
    }


def save_lora_adapter(model, out_dir: str | Path) -> Path:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    adapter_name = model.active_adapters()[0]
    adapter_config = model.peft_config[adapter_name]
    adapter_config.save_pretrained(str(out_path))
    state_dict = model.get_adapter_state_dict(adapter_name)
    safe_save_file(state_dict, str(out_path / "adapter_model.safetensors"), metadata={"format": "pt"})
    return out_path


def compute_skytnt_loss(model, batch: torch.Tensor, pad_id: int, vocab_size: int, sample_events: int = 192) -> torch.Tensor:
    """Two-stage SkyTNT causal loss over event sequence (net) and note attributes (net_token)."""
    x = batch[:, :-1].contiguous()
    y = batch[:, 1:].contiguous()
    hidden = model.forward(x)  # (B, T_ev, D)
    if sample_events > 0 and y.shape[1] > sample_events + 2:
        # Subsample events to keep net_token memory fast & bounded while preserving full context in net
        idx = sorted(random.sample(range(y.shape[1]), sample_events))
        hidden = hidden[:, idx]
        y = y[:, idx]
    hidden_flat = hidden.reshape(-1, hidden.shape[-1])
    y_flat = y.reshape(-1, y.shape[-1])
    tok_in = y_flat[:, :-1]
    logits = model.forward_token(hidden_flat, tok_in)
    return F.cross_entropy(logits.view(-1, vocab_size), y_flat.view(-1), ignore_index=pad_id)


def finetune_skytnt_lora(
    model_dir: str | Path = PRETRAINED_DIR,
    raw_dir: str | Path = "D:/MidiMaster_Data/raw",
    out_lora_dir: str | Path = "D:/MidiMaster_Data/checkpoints/skytnt_lora",
    max_steps: int = 200,
    batch_size: int = 2,
    grad_accum: int = 4,
    seq_len: int = 384,
    lr: float = 1e-4,
    eval_interval: int = 50,
    max_midicaps: int = 8000,
    device: str = "auto",
) -> Path:
    """Fine-tune SkyTNT tv2o-medium with dual-network LoRA on Chinese Folk + POP909 + MidiCaps."""
    _ensure_skytnt_on_path()
    from midi_model import MIDIModel, MIDIModelConfig

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda":
        has_native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
        amp_dtype: Optional[torch.dtype] = torch.bfloat16 if has_native_bf16 else torch.float16
    elif dev.type == "cpu":
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None
    if dev.type == "cpu":
        torch.set_num_threads(min(12, max(4, (os.cpu_count() or 8) - 2)))

    m_dir = Path(model_dir)
    config = MIDIModelConfig.from_json_file(str(m_dir / "config.json"))
    model = MIDIModel(config)
    state = safe_load_file(str(m_dir / "model.safetensors"))
    model.load_state_dict(state, strict=True)

    lora_stats = attach_dual_lora(model, r=32, lora_alpha=64, lora_dropout=0.05)
    print(f"[LoRA] Device={dev} amp_dtype={amp_dtype}")
    print(
        f"[LoRA] Trainable={lora_stats['total_trainable']:,} / {lora_stats['total_params']:,} "
        f"(net={lora_stats['net_trainable']:,}, net_token={lora_stats['net_token_trainable']:,})"
    )

    model.to(dev)
    if dev.type == "cpu" and amp_dtype is not None:
        model.to(dtype=amp_dtype)
    elif dev.type == "cuda" and amp_dtype == torch.bfloat16:
        model.to(dtype=torch.bfloat16)
    use_scaler = dev.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_items, val_items = collect_balanced_midi_paths(raw_dir=raw_dir, max_midicaps=max_midicaps)
    print(f"[LoRA] Dataset items: train={len(train_items):,}, val={len(val_items):,}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    tokenizer = config.tokenizer
    out_root = Path(out_lora_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "train_log.jsonl"
    best_val = float("inf")
    t_last = time.time()
    running_loss = 0.0
    last_logged_avg = 0.0

    model.train()
    for step in range(max_steps):
        warmup = min(30, max(5, max_steps // 10))
        if step < warmup:
            cur_lr = lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = lr * 0.1 + 0.5 * (1.0 + math.cos(math.pi * prog)) * (lr * 0.9)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch = sample_skytnt_batch(train_items, tokenizer, batch_size=batch_size, max_len=seq_len, aug=True, device=dev)
            if batch is None:
                continue
            if dev.type == "cuda" and amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    loss = compute_skytnt_loss(model, batch, tokenizer.pad_id, tokenizer.vocab_size, sample_events=192)
            else:
                loss = compute_skytnt_loss(model, batch, tokenizer.pad_id, tokenizer.vocab_size, sample_events=192)
            if use_scaler:
                scaler.scale(loss / grad_accum).backward()
            else:
                (loss / grad_accum).backward()
            step_loss += float(loss.detach().cpu()) / grad_accum

        if use_scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        running_loss += step_loss

        if (step + 1) % 10 == 0 or step == 0:
            dt = max(1e-3, time.time() - t_last)
            t_last = time.time()
            avg_l = running_loss / (1 if step == 0 else 10)
            last_logged_avg = avg_l
            running_loss = 0.0
            print(f"[LoRA] step {step+1:>4d}/{max_steps} | loss={avg_l:.4f} | lr={cur_lr:.2e} | {dt:.1f}s", flush=True)

        if (step + 1) % eval_interval == 0 or (step + 1) == max_steps:
            model.eval()
            val_losses = []
            val_rng = random.Random(2026)
            with torch.no_grad():
                for _ in range(8):
                    vb = sample_skytnt_batch(val_items, tokenizer, batch_size=batch_size, max_len=seq_len, aug=False, device=dev, rng=val_rng)
                    if vb is not None:
                        if dev.type == "cuda" and amp_dtype is not None:
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                vl = compute_skytnt_loss(model, vb, tokenizer.pad_id, tokenizer.vocab_size, sample_events=192)
                        else:
                            vl = compute_skytnt_loss(model, vb, tokenizer.pad_id, tokenizer.vocab_size, sample_events=192)
                        val_losses.append(float(vl.detach().cpu()))
            val_loss = float(sum(val_losses) / max(1, len(val_losses)))
            print(f"[LoRA Eval] step={step+1} | val_loss={val_loss:.4f}", flush=True)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step + 1, "train_loss": last_logged_avg or step_loss, "val_loss": val_loss, "lr": cur_lr}) + "\n")
            if val_loss < best_val:
                best_val = val_loss
                save_lora_adapter(model, out_root / "best")
                torch.save({"step": step + 1, "val_loss": val_loss, "best_val": best_val}, out_root / "best" / "trainer_state.pt")
                print(f"[LoRA Save] Saved best adapter to {out_root / 'best'}", flush=True)
            save_lora_adapter(model, out_root / "latest")
            torch.save({"step": step + 1, "val_loss": val_loss, "best_val": best_val}, out_root / "latest" / "trainer_state.pt")
            model.train()

    return out_root / "best"
