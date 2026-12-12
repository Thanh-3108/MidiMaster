"""Pretrained SkyTNT midi-model-tv2o-medium engine with Pitch Range Lock, East Asian mapping, and LoRA fine-tuning."""

from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import symusic
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safe_load_file
from safetensors.torch import save_file as safe_save_file

SKYTNT_REPO_DIR = Path("D:/MidiMaster_Data/external/skytnt-midi-model")
PRETRAINED_DIR = Path("D:/MidiMaster_Data/pretrained/skytnt-tv2o-medium")


def _ensure_skytnt_on_path() -> None:
    repo_str = str(SKYTNT_REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


@dataclass(frozen=True)
class ChannelSpec:
    channel: int
    label: str
    program: int
    is_drum: bool
    pitch_min: int
    pitch_max: int


# 13-track ensemble matching the user's reference image (fits cleanly in 16 MIDI channels)
IMAGE_ENSEMBLE_CHANNELS: List[ChannelSpec] = [
    ChannelSpec(0,  "Violin, Erhu",                      110, False, 60, 93),  # Fiddle/Erhu
    ChannelSpec(1,  "Piano, Piano",                        0, False, 36, 96),
    ChannelSpec(2,  "Flute, Flute",                       73, False, 60, 96),
    ChannelSpec(3,  "Classical Guitar, Classical Guitar", 24, False, 40, 84),
    ChannelSpec(4,  "Guzheng, Guzheng",                  107, False, 48, 88),  # Koto/Guzheng
    ChannelSpec(5,  "Piano, Guzheng",                     46, False, 48, 88),  # Harp/Guzheng layer
    ChannelSpec(6,  "Violin, Violin",                     40, False, 55, 96),
    ChannelSpec(7,  "Violin, Violin 2",                   48, False, 52, 86),  # Distinct inner register
    ChannelSpec(8,  "Viola, Viola",                       41, False, 48, 81),
    ChannelSpec(9,  "Drum Kit, AI Drums",                  0, True,  35, 81),
    ChannelSpec(10, "Violoncello, Violoncello",           42, False, 36, 72),
    ChannelSpec(11, "Bass Guitar, Bass Guitar",           33, False, 28, 58),  # Locked to true bass register
    ChannelSpec(12, "New Age Synthesizer, AI Counter/Arp", 88, False, 48, 96),
]

# General fallback pitch ranges by GM program family
def default_pitch_range_for_program(program: int, is_drum: bool) -> Tuple[int, int]:
    if is_drum:
        return 35, 81
    if 32 <= program <= 39 or program == 43:  # Basses / Contrabass
        return 28, 60
    if program == 42:  # Cello
        return 36, 74
    if program == 41:  # Viola
        return 48, 81
    if program in (40, 110, 72, 73):  # Violin, Fiddle, Piccolo, Flute
        return 55, 96
    if 24 <= program <= 31:  # Guitars
        return 40, 86
    return 24, 108


def load_skytnt_model(
    model_dir: str | Path = PRETRAINED_DIR,
    lora_dir: Optional[str | Path] = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
):
    """Load pretrained SkyTNT tv2o-medium model and optional LoRA adapter."""
    _ensure_skytnt_on_path()
    from midi_model import MIDIModel, MIDIModelConfig

    m_dir = Path(model_dir)
    config = MIDIModelConfig.from_json_file(str(m_dir / "config.json"))
    model = MIDIModel(config)
    state = safe_load_file(str(m_dir / "model.safetensors"))
    model.load_state_dict(state, strict=True)

    if lora_dir is not None and Path(lora_dir).exists():
        model = model.load_merge_lora(str(lora_dir))

    if device == "cpu":
        torch.set_num_threads(min(12, max(4, (os.cpu_count() or 8) - 2)))
    model.to(device=device, dtype=dtype)
    model.eval()
    return model, config.tokenizer


@torch.inference_mode()
def generate_with_skytnt(
    model,
    tokenizer,
    channel_specs: Sequence[ChannelSpec] = IMAGE_ENSEMBLE_CHANNELS,
    bpm: int = 92,
    time_sig: str = "4/4",
    key_sf: int = 2,   # +2 = D major / B minor (great for pentatonic D/G/A/B/E)
    key_mi: int = 0,   # 0=major, 1=minor
    max_events: int = 768,
    temp: float = 0.95,
    top_p: float = 0.96,
    top_k: int = 24,
    seed: int = 42,
    prompt_midi_path: Optional[str | Path] = None,
    prompt_event_limit: int = 384,
    enable_pitch_lock: bool = True,
) -> symusic.Score:
    """Generate expressive multi-track MIDI using SkyTNT tv2o-medium + Pitch Range Lock."""
    _ensure_skytnt_on_path()
    import MIDI
    from transformers import DynamicCache

    rng_gen = torch.Generator(device=model.device).manual_seed(seed)
    max_token_seq = tokenizer.max_token_seq

    # Build channel -> pitch range map and channel -> label map
    pitch_locks: Dict[int, Tuple[int, int]] = {}
    channel_labels: Dict[int, str] = {}
    channel_progs: Dict[int, Tuple[int, bool]] = {}

    if prompt_midi_path is not None:
        raw_bytes = Path(prompt_midi_path).read_bytes()
        raw_score = MIDI.midi2score(raw_bytes)
        mid = tokenizer.tokenize(raw_score, cc_eps=4, tempo_eps=4)[:prompt_event_limit]
        disable_patch_change = False
        disable_channels: List[int] = []
        # Derive pitch locks from actual prompt MIDI channel->program pairs (never apply IMAGE_ENSEMBLE blindly)
        for ev in mid:
            ev_decoded = tokenizer.tokens2event(ev)
            if ev_decoded and ev_decoded[0] == "patch_change":
                # ["patch_change", t1, t2, track, channel, patch]
                ch = int(ev_decoded[4])
                prog = int(ev_decoded[5])
                pitch_locks[ch] = default_pitch_range_for_program(prog, is_drum=(ch == 9))
        if 9 not in pitch_locks:
            pitch_locks[9] = default_pitch_range_for_program(0, is_drum=True)
    else:
        ts_n, ts_d = [int(x) for x in time_sig.split("/")]
        ts_dd = {2: 1, 4: 2, 8: 3}.get(ts_d, 2)
        mid = [[tokenizer.bos_id] + [tokenizer.pad_id] * (max_token_seq - 1)]
        mid.append(tokenizer.event2tokens(["time_signature", 0, 0, 0, ts_n - 1, ts_dd - 1]))
        mid.append(tokenizer.event2tokens(["key_signature", 0, 0, 0, key_sf + 7, key_mi]))
        mid.append(tokenizer.event2tokens(["set_tempo", 0, 0, 0, max(30, min(250, int(bpm)))]))

        active_channels = set()
        for idx, spec in enumerate(channel_specs):
            mid.append(tokenizer.event2tokens(["patch_change", 0, 0, idx + 1, spec.channel, spec.program]))
            active_channels.add(spec.channel)
            pitch_locks[spec.channel] = (spec.pitch_min, spec.pitch_max)
            channel_labels[spec.channel] = spec.label
            channel_progs[spec.channel] = (spec.program, spec.is_drum)
        disable_patch_change = True
        disable_channels = [c for c in range(16) if c not in active_channels]

    disable_ch_toks = {tokenizer.parameter_ids["channel"][c] for c in disable_channels}
    # Reverse lookup from token_id -> channel number (0..15)
    tok_to_ch = {tid: ch for ch, tid in enumerate(tokenizer.parameter_ids["channel"])}
    pitch_param_ids = tokenizer.parameter_ids["pitch"]  # 0..127
    tok_to_pitch = {tid: p for p, tid in enumerate(pitch_param_ids)}
    recent_ch_pitches: List[Tuple[int, int]] = []

    prompt_arr = np.asarray(mid, dtype=np.int64)
    if prompt_arr.shape[1] < max_token_seq:
        prompt_arr = np.pad(
            prompt_arr,
            ((0, 0), (0, max_token_seq - prompt_arr.shape[1])),
            mode="constant",
            constant_values=tokenizer.pad_id,
        )
    input_tensor = torch.from_numpy(prompt_arr).unsqueeze(0).to(dtype=torch.long, device=model.device)
    input_tensor = input_tensor[:, -3072:]

    mid_seq: List[List[int]] = prompt_arr.tolist()
    cache1 = DynamicCache()
    past_len = 0
    cur_len = input_tensor.shape[1]
    target_len = cur_len + max_events

    t0 = time.time()
    while cur_len < target_len:
        hidden = model.forward(input_tensor[:, past_len:], cache=cache1)[:, -1]
        next_token_seq = None
        event_name = ""
        chosen_channel: Optional[int] = None
        ended = False
        cache2 = DynamicCache()

        for i in range(max_token_seq):
            mask = torch.zeros((1, tokenizer.vocab_size), dtype=torch.float32, device=model.device)
            if i == 0:
                mask_ids = list(tokenizer.event_ids.values()) + [tokenizer.eos_id]
                if disable_patch_change and tokenizer.event_ids["patch_change"] in mask_ids:
                    mask_ids.remove(tokenizer.event_ids["patch_change"])
                if tokenizer.event_ids.get("control_change") in mask_ids:
                    # Allow control_change cleanly
                    pass
                mask[0, mask_ids] = 1.0
            else:
                param_names = tokenizer.events[event_name]
                if i > len(param_names):
                    mask[0, tokenizer.pad_id] = 1.0
                else:
                    p_name = param_names[i - 1]
                    mask_ids = tokenizer.parameter_ids[p_name]
                    if p_name == "channel":
                        mask_ids = [tid for tid in mask_ids if tid not in disable_ch_toks]
                    elif (
                        enable_pitch_lock
                        and p_name == "pitch"
                        and chosen_channel is not None
                        and chosen_channel in pitch_locks
                    ):
                        lo, hi = pitch_locks[chosen_channel]
                        mask_ids = pitch_param_ids[lo : hi + 1]
                    mask[0, mask_ids] = 1.0

            x = next_token_seq
            h_in = hidden
            if i != 0:
                h_in = None
                x = x[:, -1:]
            logits = model.forward_token(h_in, x, cache=cache2)[:, -1:]
            # Mild anti-loop penalty on recently repeated (channel, pitch) combinations
            if i > 0 and event_name == "note" and tokenizer.events[event_name][i - 1] == "pitch" and chosen_channel is not None:
                recent_for_ch = [p for c, p in recent_ch_pitches[-24:] if c == chosen_channel]
                if len(recent_for_ch) >= 4:
                    for p_rep in set(recent_for_ch):
                        cnt = recent_for_ch.count(p_rep)
                        if cnt >= 3:
                            tid_p = pitch_param_ids[p_rep]
                            logits[0, 0, tid_p] = logits[0, 0, tid_p] - 0.35 * (cnt - 2)
            scores = torch.softmax(logits.float() / temp, dim=-1) * mask.unsqueeze(1)
            if scores.sum() <= 0:
                scores = mask.unsqueeze(1)
            samples = model.sample_top_p_k(scores, top_p, top_k, generator=rng_gen)

            if i == 0:
                next_token_seq = samples
                eid = int(samples[0].item())
                if eid == tokenizer.eos_id:
                    ended = True
                    break
                event_name = tokenizer.id_events[eid]
            else:
                next_token_seq = torch.cat([next_token_seq, samples], dim=1)
                cur_p_name = tokenizer.events[event_name][i - 1]
                if cur_p_name == "channel":
                    chosen_channel = tok_to_ch.get(int(samples[0].item()))
                elif cur_p_name == "pitch" and chosen_channel is not None:
                    p_val = tok_to_pitch.get(int(samples[0].item()))
                    if p_val is not None:
                        recent_ch_pitches.append((chosen_channel, p_val))
                        if len(recent_ch_pitches) > 64:
                            recent_ch_pitches.pop(0)
                if len(tokenizer.events[event_name]) == i:
                    break

        if next_token_seq.shape[1] < max_token_seq:
            next_token_seq = F.pad(
                next_token_seq,
                (0, max_token_seq - next_token_seq.shape[1]),
                "constant",
                value=tokenizer.pad_id,
            )
        mid_seq.append(next_token_seq[0].tolist())
        input_tensor = torch.cat([input_tensor, next_token_seq.unsqueeze(1)], dim=1)
        past_len = cur_len
        cur_len += 1
        if ended:
            break

    print(f"[SkyTNT] Generated {len(mid_seq) - len(prompt_arr)} events in {time.time() - t0:.1f}s")
    raw_midi_bytes = MIDI.score2midi(tokenizer.detokenize(mid_seq))
    score = symusic.Score.from_midi(raw_midi_bytes)

    # Restore descriptive track names matching channel_specs
    if channel_labels:
        # Match tracks by (program, is_drum)
        used_labels = set()
        for tr in score.tracks:
            for spec in channel_specs:
                if spec.label in used_labels:
                    continue
                if tr.is_drum == spec.is_drum and (tr.is_drum or tr.program == spec.program):
                    tr.name = spec.label
                    used_labels.add(spec.label)
                    break
    return score
