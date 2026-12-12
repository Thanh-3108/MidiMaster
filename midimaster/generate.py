"""Controllable multi-track MIDI generation, Bar-Span FIM, and Forced Chord Track engine."""

from __future__ import annotations

import copy
import json
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import symusic
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors

from midimaster.chords import (
    chord_token_to_display,
    chord_token_to_pitch_classes,
    estimate_chord_at_tick,
    normalize_chord_symbol,
    parse_chord_symbol,
)
from midimaster.instruments import (
    IMAGE_ENSEMBLE_PRESET,
    ROLE_TO_ID,
    allowed_roles_for_instrument,
    get_instrument_name,
    pitch_range_for_instrument,
)
from midimaster.metrics import evaluate_slots_quality
from midimaster.model import MidiMasterModel, MidiModelConfig
from midimaster.routing import (
    DRUM_CHANNEL,
    MELODIC_CHANNELS,
    TrackSlotSpec,
    allocate_slot_channels,
    calc_bar_ticks,
    detect_chords_from_slots,
    export_slots_to_midi_bytes,
    import_midi_to_slots,
    parse_time_sig,
    score_to_slots,
    slots_to_symusic_score,
)
from midimaster.tokenizer import (
    DENSITY_LABELS,
    DURATION_TICKS,
    MAX_BAR_POS,
    SCALE_LABELS,
    TEMPO_BINS,
    TIME_SIG_LABELS,
    MidiMasterTokenizer,
    _nearest_idx,
)

SCALE_INTERVALS: Dict[str, Tuple[int, ...]] = {
    "PENTATONIC": (0, 2, 4, 7, 9),
    "MAJOR": (0, 2, 4, 5, 7, 9, 11),
    "MINOR": (0, 2, 3, 5, 7, 8, 10),
}

ENSEMBLE_PRESETS: Dict[str, List[Dict[str, object]]] = {
    "image_ensemble": IMAGE_ENSEMBLE_PRESET,
    "east_west_cinematic": [
        {"label": "Erhu", "inst_id": 129, "role": "MELODY_LEAD", "gm_program": 110, "is_drum": False},
        {"label": "Guzheng", "inst_id": 130, "role": "ACCOMPANIMENT", "gm_program": 107, "is_drum": False},
        {"label": "Flute", "inst_id": 73, "role": "MELODY_LEAD", "gm_program": 73, "is_drum": False},
        {"label": "Violin", "inst_id": 40, "role": "ENSEMBLE_INNER", "gm_program": 40, "is_drum": False},
        {"label": "Cello", "inst_id": 42, "role": "ENSEMBLE_INNER", "gm_program": 42, "is_drum": False},
        {"label": "Acoustic Grand Piano", "inst_id": 0, "role": "ACCOMPANIMENT", "gm_program": 0, "is_drum": False},
        {"label": "Orchestral Harp", "inst_id": 46, "role": "COUNTER_ARP", "gm_program": 46, "is_drum": False},
        {"label": "Bass Guitar", "inst_id": 33, "role": "BASS", "gm_program": 33, "is_drum": False},
        {"label": "Drum Kit", "inst_id": 128, "role": "DRUMS", "gm_program": 0, "is_drum": True},
    ],
    "chinese_folk_quintet": [
        {"label": "Erhu", "inst_id": 129, "role": "MELODY_LEAD", "gm_program": 110, "is_drum": False},
        {"label": "Guzheng", "inst_id": 130, "role": "ACCOMPANIMENT", "gm_program": 107, "is_drum": False},
        {"label": "Dizi", "inst_id": 132, "role": "MELODY_LEAD", "gm_program": 75, "is_drum": False},
        {"label": "Pipa", "inst_id": 131, "role": "COUNTER_ARP", "gm_program": 106, "is_drum": False},
        {"label": "Yangqin", "inst_id": 134, "role": "ACCOMPANIMENT", "gm_program": 15, "is_drum": False},
    ],
    "modern_cpop_ballad": [
        {"label": "Acoustic Grand Piano", "inst_id": 0, "role": "ACCOMPANIMENT", "gm_program": 0, "is_drum": False},
        {"label": "Acoustic Guitar (Steel)", "inst_id": 25, "role": "COUNTER_ARP", "gm_program": 25, "is_drum": False},
        {"label": "String Ensemble 1", "inst_id": 48, "role": "HARMONY_PAD", "gm_program": 48, "is_drum": False},
        {"label": "Electric Bass (Finger)", "inst_id": 33, "role": "BASS", "gm_program": 33, "is_drum": False},
        {"label": "Pad 1 (New Age)", "inst_id": 88, "role": "HARMONY_PAD", "gm_program": 88, "is_drum": False},
        {"label": "Drum Kit", "inst_id": 128, "role": "DRUMS", "gm_program": 0, "is_drum": True},
    ],
}

__all__ = [
    "ENSEMBLE_PRESETS",
    "GenerationResult",
    "GrammarMasker",
    "InfillVariant",
    "SCALE_INTERVALS",
    "autoregressive_generate",
    "build_generation_prompt",
    "chord_token_to_display",
    "chord_token_to_pitch_classes",
    "detect_chords_from_slots",
    "generate_arrangement_slots",
    "generate_from_spec",
    "generate_ranked_infill_variants",
    "infill_bar_span_on_midi",
    "infill_track_on_midi",
    "load_trained_model",
    "normalize_chord_symbol",
    "parse_chord_symbol",
    "polish_score_for_notation",
    "polish_slots_for_notation",
    "score_infill_candidate",
]


@dataclass
class GenerationResult:
    """Structured output returned by R1 arrangement & Bar-Span FIM generation APIs."""

    slots: List[TrackSlotSpec]
    score: symusic.Score
    chords_used: List[str]
    quality_report: Dict[str, object]
    tokens_generated: int
    elapsed_ms: float
    tokens_per_sec: float
    midi_bytes: bytes


def load_trained_model(ckpt_dir: str | Path, device: torch.device) -> Tuple[MidiMasterModel, MidiMasterTokenizer]:
    """Load model weights and config from a checkpoint directory."""
    ckpt_path = Path(ckpt_dir)
    meta = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))
    cfg = MidiModelConfig(**meta["config"])
    model = MidiMasterModel(cfg)
    weights = load_safetensors(str(ckpt_path / "model.safetensors"))
    if cfg.tie_word_embeddings and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights["tok_emb.weight"]
    model.load_state_dict(weights, strict=True)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.tok_emb.weight
    model.to(device)
    model.eval()
    return model, MidiMasterTokenizer()


class GrammarMasker:
    """Enforces structurally and musically valid MIDI token transitions during decoding."""

    def __init__(
        self,
        tok: MidiMasterTokenizer,
        allowed_inst_ids: Optional[Set[int]] = None,
        bar_ticks: int = 96,
        scale_pcs: Optional[Set[int]] = None,
        in_fim_middle: bool = False,
        inst_slot_counts: Optional[Dict[int, int]] = None,
        expression_depth: float = 1.0,
    ) -> None:
        self.tok = tok
        self.allowed_inst_ids = allowed_inst_ids
        self.bar_ticks = max(tok.tpb, min(MAX_BAR_POS, bar_ticks))
        self.scale_pcs = scale_pcs
        self.in_fim_middle = in_fim_middle
        self.expression_depth = float(expression_depth)

        self.chord_ids = self._ids_with_prefix("CHORD_")
        all_inst_ids = self._ids_with_prefix("INST_")
        if allowed_inst_ids is not None:
            self.inst_ids = [
                tok.token_to_id[f"INST_{i}"]
                for i in sorted(allowed_inst_ids)
                if f"INST_{i}" in tok.token_to_id
            ]
        else:
            self.inst_ids = all_inst_ids

        if inst_slot_counts is not None:
            self.inst_slot_counts: Dict[int, int] = {int(k): max(1, int(v)) for k, v in inst_slot_counts.items()}
        elif allowed_inst_ids is not None:
            self.inst_slot_counts = {int(i): 1 for i in allowed_inst_ids}
        else:
            self.inst_slot_counts = {int(tok.vocab[tid].split("_")[1]): 1 for tid in all_inst_ids}

        self.role_ids = self._ids_with_prefix("ROLE_")
        self.pos_ids = [
            tok.token_to_id[f"POS_{p}"]
            for p in range(self.bar_ticks)
            if f"POS_{p}" in tok.token_to_id
        ]
        self.pitch_ids = self._ids_with_prefix("PITCH_")
        self.drum_ids = self._ids_with_prefix("DRUM_")
        self.vel_ids = self._ids_with_prefix("VEL_")
        self.dur_ids = self._ids_with_prefix("DUR_")
        self.bend_ids = self._ids_with_prefix("BEND_")
        self.pedal_on_id = tok.token_to_id["PEDAL_1"]
        self.pedal_off_id = tok.token_to_id["PEDAL_0"]

    def _ids_with_prefix(self, prefix: str) -> List[int]:
        return [i for i, t in enumerate(self.tok.vocab) if t.startswith(prefix)]

    def _filtered_pitches(self, inst_id: int) -> List[int]:
        lo, hi = pitch_range_for_instrument(inst_id)
        out = []
        for p in range(lo, hi + 1):
            if self.scale_pcs is not None and (p % 12) not in self.scale_pcs:
                continue
            tid = self.tok.token_to_id.get(f"PITCH_{p}")
            if tid is not None:
                out.append(tid)
        if not out:
            out = [
                self.tok.token_to_id[f"PITCH_{p}"]
                for p in range(lo, hi + 1)
                if f"PITCH_{p}" in self.tok.token_to_id
            ]
        return out or self.pitch_ids

    def valid_next_ids(
        self,
        last_tok: str,
        cur_inst: int,
        cur_pos: int,
        has_note_in_track_bar: bool,
        pedal_is_open: bool,
        bars_generated: int,
        min_bars: int,
        max_bars: int,
        bar_insts_seen: Set[int],
        cur_track_events: int = 0,
        max_events_per_track_bar: int = 18,
        preferred_insts: Optional[List[int]] = None,
        forced_chord_id: Optional[int] = None,
        bar_inst_counts: Optional[Dict[int, int]] = None,
        forced_role_id: Optional[int] = None,
        slot_roles_by_inst: Optional[Dict[int, List[int]]] = None,
        excluded_pitches_at_pos: Optional[Set[int]] = None,
    ) -> Optional[List[int]]:
        counts = bar_inst_counts if bar_inst_counts is not None else {i: 1 for i in bar_insts_seen}

        if last_tok in ("<SEP>", "<FIM_MIDDLE>"):
            return [self.tok.bar_id]
        if last_tok == "BAR":
            if self.in_fim_middle:
                return self.inst_ids or [self.tok.eos_id]
            if forced_chord_id is not None:
                return [forced_chord_id]
            return self.chord_ids
        if last_tok.startswith("CHORD_"):
            if preferred_insts:
                seen_pref: Set[int] = set()
                cand: List[int] = []
                for i in preferred_insts:
                    if i not in seen_pref and f"INST_{i}" in self.tok.token_to_id:
                        seen_pref.add(i)
                        cand.append(self.tok.token_to_id[f"INST_{i}"])
                if cand:
                    return cand
            return self.inst_ids
        if last_tok.startswith("INST_"):
            if forced_role_id is not None and f"ROLE_{forced_role_id}" in self.tok.token_to_id:
                return [self.tok.token_to_id[f"ROLE_{forced_role_id}"]]
            if slot_roles_by_inst and cur_inst in slot_roles_by_inst and slot_roles_by_inst[cur_inst]:
                occ_idx = max(0, counts.get(cur_inst, 1) - 1)
                roles_list = slot_roles_by_inst[cur_inst]
                chosen_r = roles_list[min(occ_idx, len(roles_list) - 1)]
                if f"ROLE_{chosen_r}" in self.tok.token_to_id:
                    return [self.tok.token_to_id[f"ROLE_{chosen_r}"]]
            allowed_r = allowed_roles_for_instrument(cur_inst)
            return [self.tok.token_to_id[f"ROLE_{r}"] for r in allowed_r if f"ROLE_{r}" in self.tok.token_to_id]
        if last_tok.startswith("ROLE_"):
            return self.pos_ids
        if last_tok.startswith("POS_"):
            excl = excluded_pitches_at_pos or set()
            if cur_inst == 128:
                if excl:
                    filtered_drums = [
                        tid for tid in self.drum_ids if int(self.tok.vocab[tid].split("_")[1]) not in excl
                    ]
                    return filtered_drums or self.drum_ids
                return self.drum_ids
            base_pitches = self._filtered_pitches(cur_inst)
            if excl:
                filtered_pitches = [
                    tid for tid in base_pitches if int(self.tok.vocab[tid].split("_")[1]) not in excl
                ]
                choices = filtered_pitches or list(base_pitches)
            else:
                choices = list(base_pitches)
            if has_note_in_track_bar:
                if self.expression_depth > 0.05:
                    choices.extend(self.bend_ids)
                    choices.append(self.pedal_off_id if pedal_is_open else self.pedal_on_id)
                elif pedal_is_open:
                    choices.append(self.pedal_off_id)
            return choices
        if last_tok.startswith("PITCH_") or last_tok.startswith("DRUM_"):
            return self.vel_ids
        if last_tok.startswith("VEL_"):
            if not self.in_fim_middle and max_bars > 0:
                # Do not let a note in the final generated bar extend the exported
                # MIDI beyond the requested arrangement length.
                absolute_pos = max(0, bars_generated - 1) * self.bar_ticks + cur_pos
                remaining_ticks = max(1, max_bars * self.bar_ticks - absolute_pos)
                return [
                    tid
                    for tid in self.dur_ids
                    if int(self.tok.vocab[tid].split("_")[1]) < len(DURATION_TICKS)
                    and DURATION_TICKS[int(self.tok.vocab[tid].split("_")[1])] <= remaining_ticks
                ] or [self.dur_ids[0]]
            return self.dur_ids
        if last_tok.startswith("DUR_") or last_tok.startswith("BEND_") or last_tok.startswith("PEDAL_"):
            if cur_track_events >= max_events_per_track_bar and has_note_in_track_bar:
                return [self.tok.track_end_id]
            mono_pos = [
                self.tok.token_to_id[f"POS_{p}"]
                for p in range(max(0, cur_pos), self.bar_ticks)
                if f"POS_{p}" in self.tok.token_to_id
            ]
            nxt = list(mono_pos)
            if has_note_in_track_bar:
                nxt.append(self.tok.track_end_id)
            return nxt or [self.tok.track_end_id]
        if last_tok == "<TRACK_END>":
            if preferred_insts:
                pref_counts = Counter(preferred_insts)
                missing: List[int] = []
                seen_m: Set[int] = set()
                for i in preferred_insts:
                    if i not in seen_m and counts.get(i, 0) < pref_counts[i] and f"INST_{i}" in self.tok.token_to_id:
                        seen_m.add(i)
                        missing.append(self.tok.token_to_id[f"INST_{i}"])
                if missing:
                    return missing
            remaining_insts = [
                tid
                for tid in self.inst_ids
                if counts.get(int(self.tok.vocab[tid].split("_")[1]), 0)
                < self.inst_slot_counts.get(int(self.tok.vocab[tid].split("_")[1]), 1)
            ]
            nxt = list(remaining_insts) if (not self.in_fim_middle and remaining_insts) else []
            if bars_generated < max_bars:
                nxt.append(self.tok.bar_id)
            if bars_generated >= min_bars:
                nxt.append(self.tok.eos_id)
            return nxt or [self.tok.bar_id, self.tok.eos_id]
        return None


def _sample_next_token(
    logits: torch.Tensor,
    recent_tokens: Sequence[int],
    valid_ids: Optional[List[int]],
    temperature: float = 0.95,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1.08,
    no_penalty_ids: Optional[Set[int]] = None,
    vel_ids: Optional[Set[int]] = None,
    recent_vels: Sequence[int] = (),
) -> int:
    logits = logits.float().clone()

    if repetition_penalty > 1.0 and recent_tokens:
        skip = no_penalty_ids or set()
        for tid in set(recent_tokens[-64:]):
            if tid in skip:
                continue
            if logits[tid] > 0:
                logits[tid] /= repetition_penalty
            else:
                logits[tid] *= repetition_penalty

    if vel_ids and valid_ids and set(valid_ids).issubset(vel_ids) and len(recent_vels) >= 3:
        if len(set(recent_vels[-3:])) == 1:
            stuck_v = recent_vels[-1]
            logits[stuck_v] -= 1.25

    if valid_ids is not None:
        mask = torch.full_like(logits, float("-inf"))
        idx_t = torch.tensor(valid_ids, device=logits.device, dtype=torch.long)
        mask[idx_t] = logits[idx_t]
        logits = mask

    if temperature <= 0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature
    if top_k > 0 and top_k < logits.numel():
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[-1]] = float("-inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(0, sorted_indices, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    if torch.isnan(probs).any() or probs.sum() <= 0:
        return valid_ids[0] if valid_ids else 0
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def autoregressive_generate(
    model: MidiMasterModel,
    tok: MidiMasterTokenizer,
    prompt_ids: List[int],
    device: torch.device,
    max_new_tokens: int = 1200,
    min_bars: int = 8,
    max_bars: int = 16,
    allowed_inst_ids: Optional[Set[int]] = None,
    bar_ticks: int = 96,
    scale_pcs: Optional[Set[int]] = None,
    in_fim_middle: bool = False,
    temperature: float = 0.92,
    top_k: int = 40,
    top_p: float = 0.94,
    repetition_penalty: float = 1.08,
    max_events_per_track_bar: int = 16,
    strict_ensemble: bool = False,
    forced_chord_ids: Optional[List[int]] = None,
    inst_slot_counts: Optional[Dict[int, int]] = None,
    preferred_inst_list: Optional[List[int]] = None,
    forced_role_id: Optional[int] = None,
    slot_roles_by_inst: Optional[Dict[int, List[int]]] = None,
    cycle_chords: bool = True,
    forced_chord_bass_pcs: Optional[List[Optional[int]]] = None,
    chord_bias: float = 0.0,
    local_chord_slots: Optional[Sequence[TrackSlotSpec]] = None,
    local_chord_target_slots: Optional[Set[int]] = None,
    local_chord_start_tick: int = 0,
    local_chord_window_ticks: int = 0,
    local_chord_stride_ticks: int = 0,
    local_chord_exclude_until_tick: int = 0,
    local_chord_bar_ticks: int = 0,
    local_chord_ticks_per_token: float = 1.0,
    density_bias: float = 0.0,
    expression_depth: float = 1.0,
    arranger_guidance: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> List[int]:
    """Generate token continuation with header-preserving sliding window and musical grammar mask."""
    seq = list(prompt_ids)
    masker = GrammarMasker(
        tok,
        allowed_inst_ids=allowed_inst_ids,
        bar_ticks=bar_ticks,
        scale_pcs=scale_pcs,
        in_fim_middle=in_fim_middle,
        inst_slot_counts=inst_slot_counts,
        expression_depth=expression_depth,
    )

    if tok.sep_id in seq:
        header_ids = seq[: seq.index(tok.sep_id) + 1]
    else:
        header_ids = seq[: min(16, len(seq))]

    no_pen = set(masker.pos_ids + masker.vel_ids + masker.dur_ids + masker.inst_ids + masker.role_ids)
    no_pen.update([tok.bar_id, tok.track_end_id])
    vel_set = set(masker.vel_ids)
    chord_none_id = tok.token_to_id["CHORD_NONE"]

    cur_inst = 0
    cur_role = 0
    cur_pos = 0
    bars_seen = 0
    bar_insts_seen: Set[int] = set()
    bar_inst_counts: Dict[int, int] = defaultdict(int)
    used_pitches_at_pos: Set[int] = set()
    cur_track_events = 0
    has_note_in_track_bar = False
    pedal_open: Dict[Tuple[int, int], bool] = defaultdict(bool)
    recent_vels: List[int] = []

    start_counting_idx = seq.index(tok.fim_middle_id) + 1 if tok.fim_middle_id in seq else 0
    for t in seq[start_counting_idx:]:
        name = tok.vocab[t]
        if t == tok.bar_id:
            bars_seen += 1
            bar_insts_seen.clear()
            bar_inst_counts.clear()
            used_pitches_at_pos.clear()
            cur_pos = 0
            cur_track_events = 0
            has_note_in_track_bar = False
        elif name.startswith("INST_"):
            cur_inst = int(name.split("_")[1])
            bar_insts_seen.add(cur_inst)
            bar_inst_counts[cur_inst] += 1
            used_pitches_at_pos.clear()
            cur_pos = 0
            cur_track_events = 0
            has_note_in_track_bar = False
        elif name.startswith("ROLE_"):
            cur_role = int(name.split("_")[1])
        elif name.startswith("POS_"):
            new_pos = int(name.split("_")[1])
            if new_pos != cur_pos:
                used_pitches_at_pos.clear()
            cur_pos = new_pos
        elif name.startswith("PITCH_") or name.startswith("DRUM_"):
            used_pitches_at_pos.add(int(name.split("_")[1]))

    sorted_allowed = sorted(allowed_inst_ids) if allowed_inst_ids else []
    max_ctx = model.cfg.seq_len
    use_kv = device.type != "privateuseone"

    def _window_ctx() -> List[int]:
        if len(seq) <= max_ctx:
            return seq
        tail_budget = max(1, max_ctx - len(header_ids))
        return header_ids + seq[-tail_budget:]

    kv_caches = None
    if use_kv and len(seq) < max_ctx:
        inp = torch.tensor([seq], dtype=torch.long, device=device)
        logits, _, kv_caches = model(inp, use_cache=True)
        next_logits = logits[0, -1]
    else:
        inp = torch.tensor([_window_ctx()], dtype=torch.long, device=device)
        logits, _, _ = model(inp, use_cache=False)
        next_logits = logits[0, -1]

    t0 = time.perf_counter()
    tokens_gen = 0

    for _ in range(max_new_tokens):
        if cancel_event is not None and cancel_event.is_set():
            break

        last_tok = tok.vocab[seq[-1]]
        preferred = None
        if preferred_inst_list:
            preferred = list(preferred_inst_list)
        elif strict_ensemble and sorted_allowed:
            if len(sorted_allowed) <= 6:
                preferred = sorted_allowed
            else:
                k = 5
                offset = ((max(1, bars_seen) - 1) * 3) % len(sorted_allowed)
                preferred = [sorted_allowed[(offset + j) % len(sorted_allowed)] for j in range(k)]

        forced_chord_id = None
        active_chord_idx: Optional[int] = None
        if forced_chord_ids:
            bar_zero_idx = max(0, bars_seen - 1)
            if cycle_chords:
                active_chord_idx = bar_zero_idx % len(forced_chord_ids)
                forced_chord_id = forced_chord_ids[active_chord_idx]
            elif bar_zero_idx < len(forced_chord_ids):
                active_chord_idx = bar_zero_idx
                forced_chord_id = forced_chord_ids[active_chord_idx]
            else:
                forced_chord_id = chord_none_id

        cur_occ_key = (cur_inst, max(0, bar_inst_counts.get(cur_inst, 1) - 1))
        valid_ids = masker.valid_next_ids(
            last_tok=last_tok,
            cur_inst=cur_inst,
            cur_pos=cur_pos,
            has_note_in_track_bar=has_note_in_track_bar,
            pedal_is_open=pedal_open[cur_occ_key],
            bars_generated=bars_seen,
            min_bars=min_bars,
            max_bars=max_bars,
            bar_insts_seen=bar_insts_seen,
            cur_track_events=cur_track_events,
            max_events_per_track_bar=max_events_per_track_bar,
            preferred_insts=preferred,
            forced_chord_id=forced_chord_id,
            bar_inst_counts=bar_inst_counts,
            forced_role_id=forced_role_id,
            slot_roles_by_inst=slot_roles_by_inst,
            excluded_pitches_at_pos=used_pitches_at_pos,
        )

        step_logits = next_logits
        if (
            chord_bias != 0.0
            and last_tok.startswith("POS_")
            and cur_inst != 128
            and active_chord_idx is not None
            and forced_chord_ids is not None
            and not local_chord_slots
        ):
            chord_tok = tok.vocab[forced_chord_ids[active_chord_idx]]
            bass_pc = (
                forced_chord_bass_pcs[active_chord_idx]
                if forced_chord_bass_pcs and active_chord_idx < len(forced_chord_bass_pcs)
                else None
            )
            chord_pcs = chord_token_to_pitch_classes(chord_tok, bass_pc=bass_pc)
            if chord_pcs:
                step_logits = next_logits.float().clone()
                for tid in valid_ids or ():
                    tname = tok.vocab[tid]
                    if tname.startswith("PITCH_"):
                        p = int(tname.split("_")[1])
                        if (p % 12) in chord_pcs:
                            step_logits[tid] += chord_bias
                        if bass_pc is not None and (p % 12) == bass_pc and (cur_role == ROLE_TO_ID["BASS"] or p < 52):
                            step_logits[tid] += 0.5 * chord_bias
                if chord_bias >= 12.0 and last_tok.startswith("POS_") and valid_ids is not None:
                    # At the strong end, chord bias acts as a chord lock. If all
                    # chord tones at this position were already used, end the
                    # track-bar instead of filling the same onset with non-chord tones.
                    chord_pitch_ids = [
                        tid
                        for tid in valid_ids
                        if tok.vocab[tid].startswith("PITCH_")
                        and int(tok.vocab[tid].split("_")[1]) % 12 in chord_pcs
                    ]
                    if chord_pitch_ids:
                        non_pitch_ids = [tid for tid in valid_ids if not tok.vocab[tid].startswith("PITCH_")]
                        valid_ids = chord_pitch_ids + non_pitch_ids
                    elif has_note_in_track_bar:
                        valid_ids = [tok.track_end_id]

        if (
            chord_bias != 0.0
            and local_chord_slots
            and local_chord_window_ticks > 0
            and local_chord_stride_ticks > 0
            and last_tok.startswith("POS_")
            and cur_inst != 128
        ):
            abs_tick = (
                max(0, int(local_chord_start_tick))
                + max(0, int(bars_seen - 1)) * max(1, int(local_chord_bar_ticks or bar_ticks))
                + max(0, int(round(cur_pos * float(local_chord_ticks_per_token))))
            )
            chord_tick = (abs_tick // local_chord_stride_ticks) * local_chord_stride_ticks
            local_symbol = estimate_chord_at_tick(
                local_chord_slots,
                chord_tick,
                local_chord_window_ticks,
                role_weights={ROLE_TO_ID["BASS"]: 1.5},
                exclude_slot_ranges={
                    slot_idx: (int(local_chord_start_tick), int(local_chord_exclude_until_tick))
                    for slot_idx in (local_chord_target_slots or set())
                    if int(local_chord_exclude_until_tick) > int(local_chord_start_tick)
                },
            )
            local_pcs = chord_token_to_pitch_classes(f"CHORD_{local_symbol}")
            if local_pcs and local_symbol != "NONE":
                step_logits = next_logits.float().clone()
                for tid in valid_ids or ():
                    token_name = tok.vocab[tid]
                    if token_name.startswith("PITCH_") and int(token_name.split("_")[1]) % 12 in local_pcs:
                        step_logits[tid] += chord_bias

        if (
            density_bias != 0.0
            and last_tok.startswith(("DUR_", "BEND_", "PEDAL_"))
            and valid_ids is not None
            and tok.track_end_id in valid_ids
        ):
            if step_logits is next_logits:
                step_logits = next_logits.float().clone()
            step_logits[tok.track_end_id] -= float(density_bias)

        if arranger_guidance and valid_ids is not None:
            rhythm_mode = str(arranger_guidance.get("rhythm", "")).lower()
            breathing_bias = float(arranger_guidance.get("breathing_bias", 0.0))
            reg_penalty = float(arranger_guidance.get("register_penalty", 0.0))
            avoid_low = int(arranger_guidance.get("avoid_pitch_low", -1))
            avoid_high = int(arranger_guidance.get("avoid_pitch_high", -1))

            if (
                rhythm_mode
                and last_tok.startswith(("BAR_", "ROLE_", "INST_", "DUR_", "BEND_", "PEDAL_"))
            ):
                if step_logits is next_logits:
                    step_logits = next_logits.float().clone()
                if rhythm_mode in ("syncopated", "bolero"):
                    for tid in valid_ids:
                        tname = tok.vocab[tid]
                        if tname.startswith("POS_") and (int(tname.split("_")[1]) % 4) != 0:
                            step_logits[tid] += 0.35
                elif rhythm_mode == "steady":
                    for tid in valid_ids:
                        tname = tok.vocab[tid]
                        if tname.startswith("POS_") and (int(tname.split("_")[1]) % 4) == 0:
                            step_logits[tid] += 0.35
                if tok.track_end_id in valid_ids:
                    if rhythm_mode == "breathing":
                        step_logits[tok.track_end_id] += 0.25
                    elif rhythm_mode == "dense":
                        step_logits[tok.track_end_id] -= 0.25

            if (
                breathing_bias > 0.0
                and local_chord_slots
                and last_tok.startswith(("DUR_", "BEND_", "PEDAL_"))
                and tok.track_end_id in valid_ids
                and cur_inst != 128
            ):
                abs_tick = (
                    max(0, int(local_chord_start_tick))
                    + max(0, int(bars_seen - 1)) * max(1, int(local_chord_bar_ticks or bar_ticks))
                    + max(0, int(round(cur_pos * float(local_chord_ticks_per_token))))
                )
                win_end = abs_tick + max(1, int(local_chord_window_ticks or 240))
                target_set = local_chord_target_slots or set()
                lead_busy_here = False
                for slot in local_chord_slots:
                    if (
                        int(getattr(slot, "slot_idx", -1)) in target_set
                        or str(getattr(slot, "state", "LOCK")).upper() == "MUTE"
                        or bool(getattr(slot, "is_drum", False))
                    ):
                        continue
                    if int(getattr(slot, "role_id", -1)) not in (ROLE_TO_ID["MELODY_LEAD"], ROLE_TO_ID["COUNTER_ARP"]):
                        continue
                    for note in getattr(slot, "notes", []):
                        ns = int(note.get("start_ticks", 0))
                        ne = ns + max(1, int(note.get("dur_ticks", 1)))
                        if ns < win_end and ne > abs_tick:
                            lead_busy_here = True
                            break
                    if lead_busy_here:
                        break
                if lead_busy_here:
                    if step_logits is next_logits:
                        step_logits = next_logits.float().clone()
                    step_logits[tok.track_end_id] += breathing_bias

            if (
                reg_penalty > 0.0
                and 0 <= avoid_low <= avoid_high
                and last_tok.startswith("POS_")
                and cur_inst != 128
            ):
                if step_logits is next_logits:
                    step_logits = next_logits.float().clone()
                for tid in valid_ids:
                    tname = tok.vocab[tid]
                    if tname.startswith("PITCH_"):
                        p = int(tname.split("_")[1])
                        if avoid_low <= p <= avoid_high:
                            step_logits[tid] -= reg_penalty

        next_id = _sample_next_token(
            step_logits,
            recent_tokens=seq,
            valid_ids=valid_ids,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            no_penalty_ids=no_pen,
            vel_ids=vel_set,
            recent_vels=recent_vels,
        )
        seq.append(next_id)
        tokens_gen += 1
        nxt_name = tok.vocab[next_id]
        if next_id == tok.eos_id:
            break
        if next_id == tok.bar_id:
            bars_seen += 1
            bar_insts_seen.clear()
            bar_inst_counts.clear()
            used_pitches_at_pos.clear()
            cur_pos = 0
            cur_track_events = 0
            has_note_in_track_bar = False
        elif nxt_name.startswith("INST_"):
            cur_inst = int(nxt_name.split("_")[1])
            bar_insts_seen.add(cur_inst)
            bar_inst_counts[cur_inst] += 1
            used_pitches_at_pos.clear()
            cur_pos = 0
            cur_track_events = 0
            has_note_in_track_bar = False
        elif nxt_name.startswith("ROLE_"):
            cur_role = int(nxt_name.split("_")[1])
        elif nxt_name.startswith("POS_"):
            new_pos = int(nxt_name.split("_")[1])
            if new_pos != cur_pos:
                used_pitches_at_pos.clear()
            cur_pos = new_pos
        elif nxt_name.startswith("PITCH_") or nxt_name.startswith("DRUM_"):
            used_pitches_at_pos.add(int(nxt_name.split("_")[1]))
        elif nxt_name.startswith("VEL_"):
            recent_vels.append(next_id)
        elif nxt_name.startswith("DUR_"):
            cur_track_events += 1
            has_note_in_track_bar = True
        elif nxt_name.startswith("BEND_"):
            cur_track_events += 1
        elif nxt_name == "PEDAL_1":
            occ_key = (cur_inst, max(0, bar_inst_counts.get(cur_inst, 1) - 1))
            pedal_open[occ_key] = True
            cur_track_events += 1
        elif nxt_name == "PEDAL_0":
            occ_key = (cur_inst, max(0, bar_inst_counts.get(cur_inst, 1) - 1))
            pedal_open[occ_key] = False
            cur_track_events += 1

        if progress_callback is not None and (tokens_gen % 16 == 0):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tps = tokens_gen / max(1e-6, elapsed_ms / 1000.0)
            progress_callback(
                {
                    "tokens_generated": tokens_gen,
                    "max_tokens": max_new_tokens,
                    "bars_done": bars_seen,
                    "total_bars": max_bars,
                    "tokens_per_sec": round(tps, 2),
                    "elapsed_ms": round(elapsed_ms, 2),
                }
            )

        if use_kv and kv_caches is not None and len(seq) < max_ctx:
            step_in = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, _, kv_caches = model(step_in, kv_caches=kv_caches, use_cache=True)
            next_logits = logits[0, -1]
        else:
            kv_caches = None
            inp = torch.tensor([_window_ctx()], dtype=torch.long, device=device)
            logits, _, _ = model(inp, use_cache=False)
            next_logits = logits[0, -1]

    if progress_callback is not None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tps = tokens_gen / max(1e-6, elapsed_ms / 1000.0)
        progress_callback(
            {
                "tokens_generated": tokens_gen,
                "max_tokens": max_new_tokens,
                "bars_done": bars_seen,
                "total_bars": max_bars,
                "tokens_per_sec": round(tps, 2),
                "elapsed_ms": round(elapsed_ms, 2),
            }
        )

    return seq


def build_generation_prompt(
    tok: MidiMasterTokenizer,
    inst_ids: Sequence[int],
    bpm: float = 100.0,
    time_sig: str = "4_4",
    scale: str = "PENTATONIC",
    density: str = "MED",
) -> List[int]:
    """Create conditioning header prompt for scratch generation."""
    t_idx = _nearest_idx(bpm, TEMPO_BINS)
    _, _, canonical_ts = parse_time_sig(time_sig)
    ts = canonical_ts if canonical_ts in TIME_SIG_LABELS else "4_4"
    sc = scale if scale in SCALE_LABELS else "MAJOR"
    dn = density if density in DENSITY_LABELS else "MED"
    unique_insts = sorted(set(int(i) for i in inst_ids))
    toks = (
        ["<BOS>", f"TEMPO_{t_idx}", f"TIMESIG_{ts}", f"SCALE_{sc}", f"DENSITY_{dn}"]
        + [f"REQ_INST_{i}" for i in unique_insts]
        + ["<SEP>"]
    )
    return [tok.token_to_id[t] for t in toks]


def _apply_expression_depth(
    slot: TrackSlotSpec,
    expression_depth: float,
    span_start_t: Optional[int] = None,
    span_end_t: Optional[int] = None,
) -> None:
    if abs(expression_depth - 1.0) < 1e-4:
        return
    depth = max(0.0, min(2.0, float(expression_depth)))
    for n in slot.notes:
        st = int(n.get("start_ticks", 0))
        if span_start_t is not None and st < span_start_t:
            continue
        if span_end_t is not None and st >= span_end_t:
            continue
        v = int(n.get("velocity", 80))
        n["velocity"] = max(1, min(127, int(round(80 + (v - 80) * depth))))
    if depth <= 0.05:
        slot.pitch_bends = [
            pb
            for pb in slot.pitch_bends
            if (span_start_t is not None and int(pb.get("time_ticks", 0)) < span_start_t)
            or (span_end_t is not None and int(pb.get("time_ticks", 0)) >= span_end_t)
        ]
    else:
        for pb in slot.pitch_bends:
            t = int(pb.get("time_ticks", 0))
            if span_start_t is not None and t < span_start_t:
                continue
            if span_end_t is not None and t >= span_end_t:
                continue
            pb["value"] = max(-8192, min(8191, int(round(int(pb.get("value", 0)) * depth))))


def _slots_from_preset(preset_name: str) -> List[TrackSlotSpec]:
    items = ENSEMBLE_PRESETS.get(preset_name, IMAGE_ENSEMBLE_PRESET)
    slots: List[TrackSlotSpec] = []
    for idx, item in enumerate(items):
        iid = int(item["inst_id"])  # type: ignore[arg-type]
        is_drum = bool(item.get("is_drum", iid == 128))
        role_name = str(item.get("role", "ACCOMPANIMENT"))
        rid = ROLE_TO_ID.get(role_name, allowed_roles_for_instrument(iid)[0])
        slots.append(
            TrackSlotSpec(
                slot_idx=idx,
                label=str(item.get("label", get_instrument_name(iid))),
                inst_id=iid,
                role_id=rid,
                channel_1based=DRUM_CHANNEL if is_drum else MELODIC_CHANNELS[idx % len(MELODIC_CHANNELS)],
                state="INFILL",
                is_drum=is_drum,
            )
        )
    return allocate_slot_channels(slots, strict=False)


def generate_arrangement_slots(
    model: MidiMasterModel,
    tok: MidiMasterTokenizer,
    device: torch.device,
    slots: Optional[Sequence[TrackSlotSpec]] = None,
    preset: Optional[str] = None,
    inst_ids: Optional[Sequence[int]] = None,
    bpm: float = 96.0,
    time_sig: str = "4_4",
    scale: str = "PENTATONIC",
    root_pc: int = 2,
    scale_lock: bool = True,
    density: str = "MED",
    density_bias: float = 0.0,
    bars: int = 12,
    chords: Optional[Sequence[str]] = None,
    chord_bias: float = 0.0,
    expression_depth: float = 1.0,
    temperature: float = 0.92,
    top_p: float = 0.94,
    top_k: int = 40,
    max_new_tokens: int = 1400,
    seed: Optional[int] = None,
    ticks_per_beat: int = 480,
    arranger_guidance: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> GenerationResult:
    """Generate a full multi-track arrangement with explicit 16-channel slots and forced chords."""
    if seed is not None:
        torch.manual_seed(int(seed))

    t0 = time.perf_counter()
    num, den, canonical_ts = parse_time_sig(time_sig)
    bar_ticks_q = max(tok.tpb, min(MAX_BAR_POS, int(round(num * (4.0 / den) * tok.tpb))))

    scale_pcs: Optional[Set[int]] = None
    if scale_lock and scale in SCALE_INTERVALS:
        scale_pcs = {(int(root_pc) + iv) % 12 for iv in SCALE_INTERVALS[scale]}

    if slots is not None:
        base_slots = allocate_slot_channels(slots, strict=False)
    elif preset:
        base_slots = _slots_from_preset(preset)
    elif inst_ids:
        raw_slots: List[TrackSlotSpec] = []
        occ_counts: Dict[int, int] = defaultdict(int)
        for idx, iid in enumerate(inst_ids):
            iid_i = int(iid)
            occ = occ_counts[iid_i]
            occ_counts[iid_i] += 1
            is_drum = iid_i == 128
            rid = ROLE_TO_ID["DRUMS"] if is_drum else allowed_roles_for_instrument(iid_i)[0]
            suffix = f" #{occ + 1}" if occ > 0 else ""
            raw_slots.append(
                TrackSlotSpec(
                    slot_idx=idx,
                    label=f"{get_instrument_name(iid_i)}{suffix}",
                    inst_id=iid_i,
                    role_id=rid,
                    channel_1based=DRUM_CHANNEL if is_drum else MELODIC_CHANNELS[idx % len(MELODIC_CHANNELS)],
                    state="INFILL",
                    is_drum=is_drum,
                )
            )
        base_slots = allocate_slot_channels(raw_slots, strict=False)
    else:
        base_slots = _slots_from_preset("image_ensemble")

    # Hybrid LOCK + INFILL workflow: keep LOCK tracks intact and Bar-Span FIM the INFILL tracks
    has_locked_notes = any(s.state == "LOCK" and len(s.notes) > 0 for s in base_slots)
    infill_slots = [s for s in base_slots if s.state == "INFILL"]
    if slots is not None and has_locked_notes and infill_slots:
        cur_slots = copy.deepcopy(base_slots)
        total_toks = 0
        last_chords: List[str] = []
        for inf_slot in infill_slots:
            if cancel_event is not None and cancel_event.is_set():
                break
            res = infill_bar_span_on_midi(
                model=model,
                tok=tok,
                device=device,
                input_source=cur_slots,
                target_slot_idx=inf_slot.slot_idx,
                bar_start=0,
                bar_end=max(0, bars - 1),
                bpm=bpm,
                time_sig=canonical_ts,
                chords=chords,
                chord_bias=chord_bias,
                scale=scale,
                root_pc=root_pc,
                scale_lock=scale_lock,
                density=density,
                density_bias=density_bias,
                expression_depth=expression_depth,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                ticks_per_beat=ticks_per_beat,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            cur_slots = res.slots
            total_toks += res.tokens_generated
            last_chords = res.chords_used

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tps = total_toks / max(1e-6, elapsed_ms / 1000.0)
        score = slots_to_symusic_score(cur_slots, bpm=bpm, time_sig=canonical_ts, ticks_per_beat=ticks_per_beat)
        midi_bytes = export_slots_to_midi_bytes(cur_slots, bpm=bpm, time_sig=canonical_ts, ticks_per_beat=ticks_per_beat)
        report = evaluate_slots_quality(
            cur_slots,
            total_bars=bars,
            time_sig=canonical_ts,
            ticks_per_beat=ticks_per_beat,
            expected_scale=scale if (scale_lock and scale in SCALE_INTERVALS) else None,
        )
        return GenerationResult(
            slots=cur_slots,
            score=score,
            chords_used=last_chords,
            quality_report=report,
            tokens_generated=total_toks,
            elapsed_ms=elapsed_ms,
            tokens_per_sec=tps,
            midi_bytes=midi_bytes,
        )

    # Scratch multi-track generation
    active_slots = [s for s in base_slots if s.state != "MUTE"]
    if not active_slots:
        active_slots = base_slots

    chosen_insts = [s.inst_id for s in active_slots]
    inst_slot_counts = dict(Counter(chosen_insts))
    slot_roles_by_inst: Dict[int, List[int]] = defaultdict(list)
    for s in active_slots:
        slot_roles_by_inst[s.inst_id].append(s.role_id)

    forced_chord_ids: Optional[List[int]] = None
    forced_bass_pcs: Optional[List[Optional[int]]] = None
    if chords:
        parsed = [parse_chord_symbol(c) for c in chords]
        forced_chord_ids = [tok.token_to_id[c_tok] for c_tok, _ in parsed if c_tok in tok.token_to_id] or None
        forced_bass_pcs = [b_pc for c_tok, b_pc in parsed if c_tok in tok.token_to_id]

    use_strict_subset = bool(preset == "image_ensemble" and slots is None and len(active_slots) > 6)
    preferred_list = None if use_strict_subset else chosen_insts

    prompt = build_generation_prompt(
        tok,
        chosen_insts,
        bpm=bpm,
        time_sig=canonical_ts,
        scale=scale,
        density=density,
    )
    out_ids = autoregressive_generate(
        model,
        tok,
        prompt_ids=prompt,
        device=device,
        max_new_tokens=max_new_tokens,
        min_bars=bars if chords else max(4, bars - 2),
        max_bars=bars,
        allowed_inst_ids=set(chosen_insts),
        bar_ticks=bar_ticks_q,
        scale_pcs=scale_pcs,
        in_fim_middle=False,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_events_per_track_bar=14,
        strict_ensemble=use_strict_subset,
        forced_chord_ids=forced_chord_ids,
        inst_slot_counts=inst_slot_counts,
        preferred_inst_list=preferred_list,
        slot_roles_by_inst=dict(slot_roles_by_inst),
        cycle_chords=True,
        forced_chord_bass_pcs=forced_bass_pcs,
        chord_bias=chord_bias,
        density_bias=density_bias,
        expression_depth=expression_depth,
        arranger_guidance=arranger_guidance,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )

    chords_used: List[str] = []
    after_sep = out_ids[len(prompt) :]
    for idx, tid in enumerate(after_sep):
        if tid == tok.bar_id and idx + 1 < len(after_sep):
            nxt_tok = tok.vocab[after_sep[idx + 1]]
            if nxt_tok.startswith("CHORD_"):
                chords_used.append(nxt_tok)

    template_slots = copy.deepcopy(base_slots)
    for s in template_slots:
        if s.state != "MUTE":
            s.state = "INFILL"

    decoded_slots = tok.decode_tokens_to_slots(
        out_ids,
        base_slots=template_slots,
        default_bpm=bpm,
        default_time_sig=canonical_ts,
        target_ticks_per_beat=ticks_per_beat,
    )
    for s in decoded_slots:
        if s.state == "INFILL":
            _apply_expression_depth(s, expression_depth)

    score = slots_to_symusic_score(decoded_slots, bpm=bpm, time_sig=canonical_ts, ticks_per_beat=ticks_per_beat)
    midi_bytes = export_slots_to_midi_bytes(decoded_slots, bpm=bpm, time_sig=canonical_ts, ticks_per_beat=ticks_per_beat)
    report = evaluate_slots_quality(
        decoded_slots,
        time_sig=canonical_ts,
        ticks_per_beat=ticks_per_beat,
        expected_scale=scale if (scale_lock and scale in SCALE_INTERVALS) else None,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tokens_generated = max(0, len(out_ids) - len(prompt))
    tps = tokens_generated / max(1e-6, elapsed_ms / 1000.0)

    return GenerationResult(
        slots=decoded_slots,
        score=score,
        chords_used=chords_used,
        quality_report=report,
        tokens_generated=tokens_generated,
        elapsed_ms=elapsed_ms,
        tokens_per_sec=tps,
        midi_bytes=midi_bytes,
    )


def generate_from_spec(
    model: MidiMasterModel,
    tok: MidiMasterTokenizer,
    device: torch.device,
    inst_ids: Optional[Sequence[int]] = None,
    preset: Optional[str] = None,
    bpm: float = 96.0,
    time_sig: str = "4_4",
    scale: str = "PENTATONIC",
    root_pc: int = 2,
    scale_lock: bool = True,
    density: str = "MED",
    bars: int = 12,
    chords: Optional[Sequence[str]] = None,
    temperature: float = 0.92,
    top_p: float = 0.94,
    max_new_tokens: int = 1400,
) -> symusic.Score:
    """Generate a full multi-track MIDI Score from musical specification."""
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        preset=preset,
        inst_ids=inst_ids,
        bpm=bpm,
        time_sig=time_sig,
        scale=scale,
        root_pc=root_pc,
        scale_lock=scale_lock,
        density=density,
        bars=bars,
        chords=chords,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
    )
    return res.score


def infill_bar_span_on_midi(
    model: MidiMasterModel,
    tok: MidiMasterTokenizer,
    device: torch.device,
    input_source: str | Path | symusic.Score | Sequence[TrackSlotSpec],
    target_slot_idx: int,
    bar_start: int,
    bar_end: int,
    bpm: Optional[float] = None,
    time_sig: Optional[str] = None,
    chords: Optional[Sequence[str]] = None,
    chord_bias: float = 1.25,
    scale: str = "OTHER",
    root_pc: int = 0,
    scale_lock: bool = False,
    density: str = "MED",
    density_bias: float = 0.0,
    expression_depth: float = 1.0,
    temperature: float = 0.90,
    top_p: float = 0.94,
    top_k: int = 40,
    max_new_tokens: Optional[int] = None,
    seed: Optional[int] = None,
    ticks_per_beat: int = 480,
    arranger_guidance: Optional[Dict[str, Any]] = None,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> GenerationResult:
    """Infill a masked bar span [bar_start..bar_end] on target_slot_idx preserving surrounding context & tracks."""
    if bar_start < 0 or bar_end < bar_start:
        raise ValueError(f"Invalid bar span [{bar_start}, {bar_end}]")

    if seed is not None:
        torch.manual_seed(int(seed))

    t0 = time.perf_counter()

    if isinstance(input_source, (str, Path)):
        arr = import_midi_to_slots(input_source)
        slots = arr.slots
        eff_bpm = bpm if bpm is not None else arr.bpm
        eff_ts = time_sig if time_sig is not None else arr.time_sig
        eff_tpb = arr.ticks_per_beat
        total_bars = max(arr.total_bars, bar_end + 1)
    elif isinstance(input_source, symusic.Score):
        arr = score_to_slots(input_source)
        slots = arr.slots
        eff_bpm = bpm if bpm is not None else arr.bpm
        eff_ts = time_sig if time_sig is not None else arr.time_sig
        eff_tpb = arr.ticks_per_beat
        total_bars = max(arr.total_bars, bar_end + 1)
    else:
        slots = allocate_slot_channels(input_source, strict=False)
        eff_bpm = bpm if bpm is not None else 120.0
        eff_ts = time_sig if time_sig is not None else "4_4"
        eff_tpb = ticks_per_beat
        num_t, den_t, _ = parse_time_sig(eff_ts)
        bt = calc_bar_ticks(num_t, den_t, eff_tpb)
        max_end = max([int(n.get("start_ticks", 0)) + int(n.get("dur_ticks", 1)) for s in slots for n in s.notes] + [0])
        total_bars = max(bar_end + 1, (max_end + bt - 1) // bt, 1)

    num, den, canonical_ts = parse_time_sig(eff_ts)
    bar_ticks_q = max(tok.tpb, min(MAX_BAR_POS, int(round(num * (4.0 / den) * tok.tpb))))
    bar_ticks_out = calc_bar_ticks(num, den, eff_tpb)

    target_slot: Optional[TrackSlotSpec] = None
    for s in slots:
        if s.slot_idx == target_slot_idx:
            target_slot = s
            break
    if target_slot is None:
        raise ValueError(f"target_slot_idx={target_slot_idx} not found in slots")

    span_len = bar_end - bar_start + 1
    span_start_t = int(bar_start) * bar_ticks_out
    span_end_t = int(bar_end + 1) * bar_ticks_out
    full_chords = detect_chords_from_slots(
        slots,
        total_bars=total_bars,
        time_sig=canonical_ts,
        ticks_per_beat=eff_tpb,
        min_chord_confidence=0.35,
        exclude_slot_idxs={int(target_slot_idx)},
    )
    if len(full_chords) < total_bars:
        full_chords.extend(["CHORD_NONE"] * (total_bars - len(full_chords)))

    span_bass_pcs: List[Optional[int]] = [None] * span_len
    if chords:
        if len(chords) == span_len:
            for i, c_str in enumerate(chords):
                c_tok, b_pc = parse_chord_symbol(c_str)
                full_chords[bar_start + i] = c_tok
                span_bass_pcs[i] = b_pc
        elif len(chords) > bar_end:
            for b_idx in range(min(total_bars, len(chords))):
                c_tok, b_pc = parse_chord_symbol(chords[b_idx])
                full_chords[b_idx] = c_tok
                if bar_start <= b_idx <= bar_end:
                    span_bass_pcs[b_idx - bar_start] = b_pc
        else:
            for i in range(span_len):
                c_tok, b_pc = parse_chord_symbol(chords[i % len(chords)])
                full_chords[bar_start + i] = c_tok
                span_bass_pcs[i] = b_pc

    span_chords_used = [normalize_chord_symbol(full_chords[b]) for b in range(bar_start, bar_end + 1)]
    span_chord_ids = [tok.token_to_id[c] for c in span_chords_used if c in tok.token_to_id]

    reserve_tokens = max(128, min(model.cfg.seq_len // 2, span_len * 48))
    prompt_ids = tok.encode_bar_span_fim(
        slots,
        target_slot_idx=target_slot_idx,
        bar_start=bar_start,
        bar_end=bar_end,
        forced_chords=full_chords,
        bpm=eff_bpm,
        time_sig=canonical_ts,
        source_tpb=eff_tpb,
        max_tokens=model.cfg.seq_len,
        include_middle=False,
        reserve_new_tokens=reserve_tokens,
    )

    scale_pcs: Optional[Set[int]] = None
    if scale_lock and scale in SCALE_INTERVALS:
        scale_pcs = {(int(root_pc) + iv) % 12 for iv in SCALE_INTERVALS[scale]}

    gen_budget = (
        int(max_new_tokens)
        if max_new_tokens is not None
        else max(128, min(model.cfg.seq_len - len(prompt_ids) - 4, span_len * 80))
    )
    gen_budget = max(32, min(gen_budget, max(32, model.cfg.seq_len - len(prompt_ids) - 2)))
    max_ev_bar = max(4, min(18, gen_budget // max(1, span_len * 5)))

    target_inst = 128 if target_slot.is_drum else target_slot.inst_id
    target_role = ROLE_TO_ID["DRUMS"] if target_slot.is_drum else target_slot.role_id

    out_ids = autoregressive_generate(
        model,
        tok,
        prompt_ids=prompt_ids,
        device=device,
        max_new_tokens=gen_budget,
        min_bars=span_len,
        max_bars=span_len,
        allowed_inst_ids={target_inst},
        bar_ticks=bar_ticks_q,
        scale_pcs=scale_pcs,
        in_fim_middle=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_events_per_track_bar=max_ev_bar,
        forced_chord_ids=span_chord_ids,
        forced_role_id=target_role,
        cycle_chords=False,
        forced_chord_bass_pcs=span_bass_pcs,
        chord_bias=chord_bias,
        local_chord_slots=slots,
        local_chord_target_slots={int(target_slot_idx)},
        local_chord_start_tick=span_start_t,
        local_chord_window_ticks=max(1, int(round(eff_tpb / 2))),
        local_chord_stride_ticks=max(1, int(round(eff_tpb / 4))),
        local_chord_exclude_until_tick=span_end_t,
        local_chord_bar_ticks=bar_ticks_out,
        local_chord_ticks_per_token=float(eff_tpb) / float(max(1, tok.tpb)),
        density_bias=density_bias,
        expression_depth=expression_depth,
        arranger_guidance=arranger_guidance,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )

    updated_slots = tok.decode_tokens_to_slots(
        out_ids,
        base_slots=slots,
        target_slot_idx=target_slot_idx,
        bar_start=bar_start,
        bar_end=bar_end,
        default_bpm=eff_bpm,
        default_time_sig=canonical_ts,
        target_ticks_per_beat=eff_tpb,
    )

    span_start_t = bar_start * bar_ticks_out
    span_end_t = (bar_end + 1) * bar_ticks_out
    for s in updated_slots:
        if s.slot_idx == target_slot_idx:
            _apply_expression_depth(s, expression_depth, span_start_t=span_start_t, span_end_t=span_end_t)
            break

    score = slots_to_symusic_score(updated_slots, bpm=eff_bpm, time_sig=canonical_ts, ticks_per_beat=eff_tpb)
    midi_bytes = export_slots_to_midi_bytes(updated_slots, bpm=eff_bpm, time_sig=canonical_ts, ticks_per_beat=eff_tpb)
    report = evaluate_slots_quality(
        updated_slots,
        total_bars=total_bars,
        time_sig=canonical_ts,
        ticks_per_beat=eff_tpb,
        expected_scale=scale if (scale_lock and scale in SCALE_INTERVALS) else None,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tokens_generated = max(0, len(out_ids) - len(prompt_ids))
    tps = tokens_generated / max(1e-6, elapsed_ms / 1000.0)

    return GenerationResult(
        slots=updated_slots,
        score=score,
        chords_used=span_chords_used,
        quality_report=report,
        tokens_generated=tokens_generated,
        elapsed_ms=elapsed_ms,
        tokens_per_sec=tps,
        midi_bytes=midi_bytes,
    )


def infill_track_on_midi(
    model: MidiMasterModel,
    tok: MidiMasterTokenizer,
    device: torch.device,
    input_midi_path: str | Path,
    target_inst_id: int,
    target_role_name: str = "DRUMS",
    temperature: float = 0.90,
    top_p: float = 0.94,
    bar_start: int = 0,
    bar_end: Optional[int] = None,
    chords: Optional[Sequence[str]] = None,
    chord_bias: float = 1.25,
) -> symusic.Score:
    """Compose a new instrument track or infill a bar span conditioned on an existing multi-track MIDI file."""
    if bar_start > 0 or bar_end is not None:
        arr = import_midi_to_slots(input_midi_path)
        slots = list(arr.slots)
        role_id = ROLE_TO_ID.get(target_role_name, allowed_roles_for_instrument(target_inst_id)[0])
        is_drum = target_inst_id == 128 or role_id == ROLE_TO_ID["DRUMS"]
        new_idx = max([s.slot_idx for s in slots], default=-1) + 1
        slots.append(
            TrackSlotSpec(
                slot_idx=new_idx,
                label=get_instrument_name(target_inst_id),
                inst_id=128 if is_drum else int(target_inst_id),
                role_id=role_id,
                channel_1based=DRUM_CHANNEL if is_drum else MELODIC_CHANNELS[new_idx % len(MELODIC_CHANNELS)],
                state="INFILL",
                is_drum=is_drum,
            )
        )
        slots = allocate_slot_channels(slots, strict=False)
        eff_end = bar_end if bar_end is not None else max(0, arr.total_bars - 1)
        res = infill_bar_span_on_midi(
            model=model,
            tok=tok,
            device=device,
            input_source=slots,
            target_slot_idx=new_idx,
            bar_start=bar_start,
            bar_end=eff_end,
            bpm=arr.bpm,
            time_sig=arr.time_sig,
            chords=chords,
            chord_bias=chord_bias,
            temperature=temperature,
            top_p=top_p,
        )
        return res.score

    base_score = symusic.Score.from_file(str(input_midi_path))
    extracted = tok._extract_score_events(base_score)
    if extracted is None:
        raise ValueError(f"Could not extract events from {input_midi_path}")

    role_id = ROLE_TO_ID.get(target_role_name, allowed_roles_for_instrument(target_inst_id)[0])
    max_ctx_tokens = int(model.cfg.seq_len * 0.55)
    max_bars_ctx = min(len(extracted.bars), 12)
    prompt_ids: List[int] = []
    header_toks: List[str] = []

    while max_bars_ctx >= 1:
        bar_range = range(max_bars_ctx)
        header_toks = tok._build_chunk_header(extracted, bar_range)
        req_tok = f"REQ_INST_{target_inst_id}"
        if req_tok not in header_toks:
            sep_pos = header_toks.index("<SEP>")
            header_toks.insert(sep_pos, req_tok)

        prefix_toks = list(header_toks) + ["<FIM_PREFIX>"]
        for b in bar_range:
            chord, _, tr_list = extracted.bars[b]
            if not tr_list:
                continue
            prefix_toks.append("BAR")
            prefix_toks.append(f"CHORD_{chord}")
            for meta, evs, _ in tr_list:
                prefix_toks.append(f"INST_{meta.inst_id}")
                prefix_toks.append(f"ROLE_{meta.role_id}")
                prefix_toks.extend(t for _, t in evs)
                prefix_toks.append("<TRACK_END>")

        prompt_toks = (
            prefix_toks
            + ["<FIM_SUFFIX>", f"INST_{target_inst_id}", f"ROLE_{role_id}", "<FIM_MIDDLE>"]
        )
        prompt_ids = [tok.token_to_id[t] for t in prompt_toks if t in tok.token_to_id]
        if len(prompt_ids) <= max_ctx_tokens or max_bars_ctx == 1:
            break
        max_bars_ctx = max(1, max_bars_ctx - 2)

    if len(prompt_ids) > max_ctx_tokens:
        sep_idx = prompt_ids.index(tok.sep_id) + 2
        suffix_tail = prompt_ids[-4:]
        keep_body = max(16, max_ctx_tokens - sep_idx - 4)
        prompt_ids = prompt_ids[:sep_idx] + prompt_ids[-(keep_body + 4) : -4] + suffix_tail

    out_ids = autoregressive_generate(
        model,
        tok,
        prompt_ids=prompt_ids,
        device=device,
        max_new_tokens=max(128, model.cfg.seq_len - len(prompt_ids) - 8),
        min_bars=max_bars_ctx,
        max_bars=max_bars_ctx,
        allowed_inst_ids={target_inst_id},
        bar_ticks=extracted.bar_ticks,
        in_fim_middle=True,
        forced_role_id=role_id,
        temperature=temperature,
        top_p=top_p,
        max_events_per_track_bar=20,
        chord_bias=chord_bias,
    )

    mid_start = out_ids.index(tok.fim_middle_id) + 1 if tok.fim_middle_id in out_ids else len(prompt_ids)
    header_only = [tok.token_to_id[t] for t in header_toks if t in tok.token_to_id]
    new_track_score = tok.decode_tokens_to_score(header_only + out_ids[mid_start:])

    merged = base_score.copy()
    scale_ratio = float(max(1, merged.ticks_per_quarter)) / float(tok.tpb)
    for tr in new_track_score.tracks:
        if not tr.notes:
            continue
        scaled_tr = symusic.Track(name=tr.name, program=tr.program, is_drum=tr.is_drum)
        for n in tr.notes:
            scaled_tr.notes.append(
                symusic.Note(
                    time=int(round(n.time * scale_ratio)),
                    duration=max(1, int(round(n.duration * scale_ratio))),
                    pitch=n.pitch,
                    velocity=n.velocity,
                )
            )
        for pb in tr.pitch_bends:
            scaled_tr.pitch_bends.append(symusic.PitchBend(time=int(round(pb.time * scale_ratio)), value=pb.value))
        for cc in tr.controls:
            scaled_tr.controls.append(symusic.ControlChange(time=int(round(cc.time * scale_ratio)), number=cc.number, value=cc.value))
        merged.tracks.append(scaled_tr)
    return merged


def polish_score_for_notation(score: symusic.Score, subdiv: int = 4) -> symusic.Score:
    """Snap note timings/durations to a clean notation grid and trim overlaps for MuseScore."""
    out = score.copy()
    tpq = max(1, int(out.ticks_per_quarter))
    grid = max(1, tpq // max(1, int(subdiv)))

    for tr in out.tracks:
        if not tr.notes:
            continue
        by_pitch: Dict[int, List[symusic.Note]] = {}
        for n in tr.notes:
            q_start = int(round(n.start / grid)) * grid
            q_dur = max(grid, int(round(n.duration / grid)) * grid)
            snapped = symusic.Note(
                time=max(0, q_start),
                duration=q_dur,
                pitch=n.pitch,
                velocity=n.velocity,
            )
            by_pitch.setdefault(int(n.pitch), []).append(snapped)

        cleaned: List[symusic.Note] = []
        for notes in by_pitch.values():
            notes.sort(key=lambda x: (x.start, x.duration))
            for idx, cur in enumerate(notes):
                if idx + 1 < len(notes):
                    nxt = notes[idx + 1]
                    if cur.end > nxt.start:
                        cur.duration = max(grid, nxt.start - cur.start)
                        if cur.start >= nxt.start:
                            continue
                cleaned.append(cur)
        cleaned.sort(key=lambda x: (x.start, x.pitch))
        tr.notes.clear()
        tr.notes.extend(cleaned)
    return out


def score_infill_candidate(
    candidate_notes: Sequence[symusic.Note],
    context_notes: Sequence[symusic.Note],
    harmony_slots: Optional[Sequence[TrackSlotSpec]] = None,
    harmony_start_tick: int = 0,
    harmony_bar_ticks: int = 0,
    harmony_window_ticks: int = 0,
    harmony_stride_ticks: int = 0,
    harmony_exclude_ranges: Optional[Dict[int, Tuple[int, int]]] = None,
) -> float:
    """Rank an infill candidate higher for harmonic context alignment, melodic variety, and low repetition."""
    n = len(candidate_notes)
    if n < 4:
        return -10.0 + float(n)

    ctx_pcs = {int(x.pitch) % 12 for x in context_notes}
    harmony_configured = bool(harmony_slots) and harmony_bar_ticks > 0
    if ctx_pcs and not harmony_configured:
        in_ctx = sum(1 for x in candidate_notes if (int(x.pitch) % 12) in ctx_pcs) / float(n)
    else:
        in_ctx = 0.5

    unique_pcs = len({int(x.pitch) % 12 for x in candidate_notes}) / 12.0
    ordered = sorted(candidate_notes, key=lambda x: (int(x.start), int(x.pitch)))
    grams = [
        tuple((int(x.pitch), max(1, int(x.duration) // 60)) for x in ordered[i : i + 3])
        for i in range(max(0, len(ordered) - 2))
    ]
    if grams:
        rep3 = 1.0 - (len(set(grams)) / float(len(grams)))
    else:
        rep3 = 0.0

    harmony_alignment = 0.0
    if harmony_slots and harmony_bar_ticks > 0 and harmony_window_ticks > 0 and harmony_stride_ticks > 0:
        aligned_weight = 0.0
        total_weight = 0.0
        for note in candidate_notes:
            absolute_tick = int(note.start)
            local_tick = absolute_tick - int(harmony_start_tick)
            bar_idx = max(0, local_tick // harmony_bar_ticks)
            within_bar = max(0, local_tick % harmony_bar_ticks)
            chord_tick = int(harmony_start_tick) + bar_idx * harmony_bar_ticks
            chord_tick += (within_bar // harmony_stride_ticks) * harmony_stride_ticks
            chord = estimate_chord_at_tick(
                harmony_slots,
                chord_tick,
                harmony_window_ticks,
                role_weights={ROLE_TO_ID["BASS"]: 1.5},
                exclude_slot_ranges=harmony_exclude_ranges,
            )
            chord_pcs = chord_token_to_pitch_classes(f"CHORD_{chord}")
            if chord_pcs:
                weight = max(1, int(note.duration))
                total_weight += weight
                if int(note.pitch) % 12 in chord_pcs:
                    aligned_weight += weight
        if total_weight:
            harmony_alignment = aligned_weight / total_weight

    density_bonus = min(1.0, n / 24.0)
    return round(2.0 * in_ctx + 1.2 * unique_pcs + 0.8 * density_bonus - 1.8 * rep3 + 1.5 * harmony_alignment, 4)


def polish_slots_for_notation(
    slots: Sequence[TrackSlotSpec],
    subdiv: int = 4,
    ticks_per_beat: int = 480,
) -> List[TrackSlotSpec]:
    """Snap slot notes to a clean notation grid, mirroring :func:`polish_score_for_notation`."""
    grid = max(1, int(ticks_per_beat) // max(1, int(subdiv)))
    polished: List[TrackSlotSpec] = []
    for slot in slots:
        by_pitch: Dict[int, List[Dict[str, object]]] = {}
        for note in slot.notes:
            start = max(0, int(round(int(note.get("start_ticks", 0)) / grid)) * grid)
            duration = max(grid, int(round(int(note.get("dur_ticks", grid)) / grid)) * grid)
            snapped = dict(note)
            snapped["start_ticks"] = start
            snapped["dur_ticks"] = duration
            by_pitch.setdefault(int(note.get("pitch", 60)), []).append(snapped)

        cleaned: List[Dict[str, object]] = []
        for notes in by_pitch.values():
            notes.sort(key=lambda n: (int(n["start_ticks"]), int(n["dur_ticks"])))
            for idx, current in enumerate(notes):
                if idx + 1 < len(notes):
                    nxt = notes[idx + 1]
                    cur_start = int(current["start_ticks"])
                    cur_end = cur_start + int(current["dur_ticks"])
                    next_start = int(nxt["start_ticks"])
                    if cur_end > next_start:
                        current["dur_ticks"] = max(grid, next_start - cur_start)
                        if cur_start >= next_start:
                            continue
                cleaned.append(current)
        cleaned.sort(key=lambda n: (int(n["start_ticks"]), int(n["pitch"])))
        slot.notes = cleaned
        polished.append(slot)
    return polished


@dataclass
class InfillVariant:
    """One ranked infill candidate.

    Supports index access (``variant[1]`` -> score) so callers written against the
    original ``(score_value, score)`` tuple keep working.
    """

    score_value: float
    score: symusic.Score
    slots: List[TrackSlotSpec]
    midi_bytes: bytes
    temperature: float
    seed: int
    tokens_generated: int = 0
    elapsed_ms: float = 0.0

    def __getitem__(self, index: int) -> object:
        return (self.score_value, self.score, self.slots, self.midi_bytes)[index]

    def __len__(self) -> int:
        return 4


def _span_context_notes(
    slots: Sequence[TrackSlotSpec],
    target_idxs: Set[int],
    span_start_t: int,
    span_end_t: int,
) -> List[symusic.Note]:
    """Collect note context: non-target slots plus the target outside the masked span."""
    notes: List[symusic.Note] = []
    for slot in slots:
        for note in slot.notes:
            start = int(note.get("start_ticks", 0))
            if slot.slot_idx in target_idxs and span_start_t <= start < span_end_t:
                continue
            notes.append(
                symusic.Note(
                    time=start,
                    duration=max(1, int(note.get("dur_ticks", 1))),
                    pitch=int(note.get("pitch", 60)),
                    velocity=int(note.get("velocity", 80)),
                )
            )
    return notes


def generate_ranked_infill_variants(
    model: MidiMasterModel,
    tok: MidiMasterTokenizer,
    device: torch.device,
    input_midi_path: Optional[str | Path] = None,
    task: str = "track",
    target_inst_id: int = 129,
    target_role_name: str = "MELODY_LEAD",
    target_slot_idx: int = 0,
    bar_start: int = 0,
    bar_end: int = 7,
    n_variants: int = 3,
    base_seed: int = 7,
    input_source: Optional[str | Path | Sequence[TrackSlotSpec]] = None,
    target_slot_idxs: Optional[Sequence[int]] = None,
    bpm: Optional[float] = None,
    time_sig: Optional[str] = None,
    ticks_per_beat: int = 480,
    chords: Optional[Sequence[str]] = None,
    chord_bias: float = 1.25,
    scale: str = "OTHER",
    root_pc: int = 0,
    scale_lock: bool = False,
    density: str = "MED",
    density_bias: float = 0.0,
    expression_depth: float = 1.0,
    temperature: Optional[float] = None,
    arranger_guidance: Optional[Dict[str, Any]] = None,
) -> List[InfillVariant]:
    """Generate K infill variants with diverse temperatures and return them sorted best-first.

    ``input_source`` accepts a MIDI path *or* an in-memory slot list. Slot input is
    what the Sidecar/plugin uses, so the selected bar span can be infilled on more
    than one target slot without a lossy round-trip through a temporary MIDI file.
    """
    source = input_source if input_source is not None else input_midi_path
    if source is None:
        raise ValueError("input_midi_path or input_source is required")
    n = max(1, min(6, int(n_variants)))
    if temperature is not None:
        base_temp = max(0.45, min(1.50, float(temperature)))
        temps = [
            max(0.45, min(1.50, base_temp + offset))
            for offset in (-0.08, 0.0, 0.08, -0.14, 0.04, 0.14)
        ]
    else:
        temps = [0.92, 1.02, 1.10, 0.86, 0.96, 1.06]
    ranked: List[InfillVariant] = []

    if not isinstance(source, (str, Path)):
        base_slots = allocate_slot_channels(source, strict=False)
        targets = sorted({int(i) for i in (target_slot_idxs or [target_slot_idx])})
        available = {int(s.slot_idx) for s in base_slots}
        missing = [t for t in targets if t not in available]
        if missing:
            raise ValueError(f"target_slot_idxs not found in slots: {missing}")
        if bar_start < 0 or bar_end < bar_start:
            raise ValueError(f"Invalid bar span [{bar_start}, {bar_end}]")

        eff_bpm = float(bpm) if bpm is not None else 120.0
        eff_ts = str(time_sig) if time_sig is not None else "4_4"
        num, den, canonical_ts = parse_time_sig(eff_ts)
        bar_ticks_out = calc_bar_ticks(num, den, int(ticks_per_beat))
        span_start_t = int(bar_start) * bar_ticks_out
        span_end_t = (int(bar_end) + 1) * bar_ticks_out
        target_set = set(targets)

        for i in range(n):
            variant_temp = temps[i % len(temps)]
            seed = int(base_seed) + i * 37
            torch.manual_seed(seed)
            working_slots: List[TrackSlotSpec] = copy.deepcopy(base_slots)
            tokens = 0
            elapsed = 0.0
            for target in targets:
                res = infill_bar_span_on_midi(
                    model=model,
                    tok=tok,
                    device=device,
                    input_source=working_slots,
                    target_slot_idx=target,
                    bar_start=int(bar_start),
                    bar_end=int(bar_end),
                    bpm=eff_bpm,
                    time_sig=canonical_ts,
                    chords=chords,
                    chord_bias=chord_bias,
                    scale=scale,
                    root_pc=root_pc,
                    scale_lock=scale_lock,
                    density=density,
                    density_bias=density_bias,
                    expression_depth=expression_depth,
                    temperature=variant_temp,
                    arranger_guidance=arranger_guidance,
                    top_p=0.95,
                    top_k=64,
                    ticks_per_beat=int(ticks_per_beat),
                    seed=seed + target * 101,
                )
                working_slots = res.slots
                tokens += int(res.tokens_generated)
                elapsed += float(res.elapsed_ms)

            # Polish only generated notes; context notes (including notes crossing a
            # boundary) must remain untouched. Clamp after snapping, since snapping
            # can move a generated onset or end outside the requested span.
            for slot in working_slots:
                if slot.slot_idx not in target_set:
                    continue
                context = [
                    note for note in slot.notes
                    if not span_start_t <= int(note.get("start_ticks", 0)) < span_end_t
                ]
                generated = copy.deepcopy(slot)
                generated.notes = [
                    note for note in generated.notes
                    if span_start_t <= int(note.get("start_ticks", 0)) < span_end_t
                ]
                polish_slots_for_notation([generated], subdiv=4, ticks_per_beat=int(ticks_per_beat))
                for note in generated.notes:
                    start = min(span_end_t - 1, max(span_start_t, int(note["start_ticks"])))
                    note["start_ticks"] = start
                    note["dur_ticks"] = min(int(note["dur_ticks"]), span_end_t - start)
                slot.notes = context + generated.notes

            ctx_notes = _span_context_notes(base_slots, target_set, span_start_t, span_end_t)
            cand_notes: List[symusic.Note] = []
            for slot in working_slots:
                if slot.slot_idx not in target_set:
                    continue
                for note in slot.notes:
                    strike = int(note.get("start_ticks", 0))
                    if span_start_t <= strike < span_end_t:
                        cand_notes.append(
                            symusic.Note(
                                time=strike,
                                duration=max(1, int(note.get("dur_ticks", 1))),
                                pitch=int(note.get("pitch", 60)),
                                velocity=int(note.get("velocity", 80)),
                            )
                        )

            polished_slots = working_slots
            clean_score = slots_to_symusic_score(
                polished_slots,
                bpm=eff_bpm,
                time_sig=canonical_ts,
                ticks_per_beat=int(ticks_per_beat),
            )
            midi_bytes = export_slots_to_midi_bytes(
                polished_slots,
                bpm=eff_bpm,
                time_sig=canonical_ts,
                ticks_per_beat=int(ticks_per_beat),
            )
            ranked.append(
                InfillVariant(
                    score_value=score_infill_candidate(
                        cand_notes,
                        ctx_notes,
                        harmony_slots=base_slots,
                        harmony_start_tick=span_start_t,
                        harmony_bar_ticks=bar_ticks_out,
                        harmony_window_ticks=max(1, int(round(ticks_per_beat / 2))),
                        harmony_stride_ticks=max(1, int(round(ticks_per_beat / 4))),
                        harmony_exclude_ranges={
                            slot_idx: (span_start_t, span_end_t) for slot_idx in target_set
                        },
                    ),
                    score=clean_score,
                    slots=polished_slots,
                    midi_bytes=midi_bytes,
                    temperature=temperature,
                    seed=seed,
                    tokens_generated=tokens,
                    elapsed_ms=elapsed,
                )
            )

        ranked.sort(key=lambda variant: variant.score_value, reverse=True)
        return ranked

    # File-backed path (evaluation harness / CLI compatibility).
    src_path = Path(source)
    src_sc = symusic.Score(str(src_path))
    ctx_notes = [note for tr in src_sc.tracks for note in tr.notes]
    targets = sorted({int(i) for i in (target_slot_idxs or [target_slot_idx])})

    for i in range(n):
        temperature = temps[i % len(temps)]
        seed = int(base_seed) + i * 37
        torch.manual_seed(seed)
        variant_slots: List[TrackSlotSpec] = []
        tokens = 0
        elapsed = 0.0
        if task == "track":
            sc = infill_track_on_midi(
                model,
                tok,
                device,
                input_midi_path=src_path,
                target_inst_id=target_inst_id,
                target_role_name=target_role_name,
                temperature=temperature,
                top_p=0.95,
            )
            cand_notes = list(sc.tracks[-1].notes) if sc.tracks else []
        else:
            working = import_midi_to_slots(src_path).slots
            for target in targets:
                res = infill_bar_span_on_midi(
                    model=model,
                    tok=tok,
                    device=device,
                    input_source=working,
                    target_slot_idx=target,
                    bar_start=bar_start,
                    bar_end=bar_end,
                    bpm=bpm,
                    time_sig=time_sig,
                    chords=chords,
                    chord_bias=chord_bias,
                    scale=scale,
                    root_pc=root_pc,
                    scale_lock=scale_lock,
                    density=density,
                    density_bias=density_bias,
                    expression_depth=expression_depth,
                    temperature=variant_temp,
                    arranger_guidance=arranger_guidance,
                    top_p=0.95,
                    top_k=64,
                    ticks_per_beat=int(ticks_per_beat),
                    seed=seed + target * 101,
                )
                working = res.slots
                tokens += int(res.tokens_generated)
                elapsed += float(res.elapsed_ms)
            variant_slots = working
            sc = res.score
            tpq = max(1, int(sc.ticks_per_quarter))
            s_tk, e_tk = bar_start * tpq * 4, (bar_end + 1) * tpq * 4
            cand_notes = [
                note
                for slot in variant_slots
                if slot.slot_idx in set(targets)
                for note in slot.notes
                if s_tk <= int(note.get("start_ticks", 0)) < e_tk
            ]
        ranked.append(
            InfillVariant(
                score_value=score_infill_candidate(cand_notes, ctx_notes),
                score=polish_score_for_notation(sc),
                slots=variant_slots,
                midi_bytes=b"",
                temperature=temperature,
                seed=seed,
                tokens_generated=tokens,
                elapsed_ms=elapsed,
            )
        )

    ranked.sort(key=lambda variant: variant.score_value, reverse=True)
    return ranked
