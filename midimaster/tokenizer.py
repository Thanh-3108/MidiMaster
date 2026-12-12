"""Expressive Multi-Track Compound/Structured MIDI Tokenizer using symusic.

Encodes multi-instrument MIDI scores into bar-major, track-grouped chunks fitting
comfortably within seq_len=1024/2048, capturing:
  - Per-chunk global context: tempo, time signature, scale, per-track density, ensemble roster
  - Harmony: bar-level chord estimation (12 roots x 6 qualities)
  - Track identity: 140 instruments (GM 0-127 + Drum Kit + Erhu/Guzheng/etc.) + 7 Track Roles
  - Expression: 24 ticks/beat timing, 32 velocity levels, 48 duration bins (up to 504 ticks),
    pitch bends (6-tick resolution), and sustain pedal (CC64) with parity cleanup on decode
  - Training modes: standard causal continuation AND length-bounded Track-FIM Infilling
"""

from __future__ import annotations

import copy
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import symusic

from midimaster.chords import (
    CHORD_NAMES,
    CHORD_QUALITIES,
    CHORD_ROOTS,
    add_note_pitch_mass,
    combine_chord_evidence,
    estimate_bar_chord,
    normalize_chord_symbol,
)
from midimaster.instruments import (
    MIDIMASTER_CONTRACT,
    NUM_INSTRUMENTS,
    ROLE_TO_ID,
    TRACK_ROLES,
    allowed_roles_for_instrument,
    get_instrument_name,
    infer_track_role,
    resolve_instrument_id,
    to_gm_playback,
)
from midimaster.routing import (
    DRUM_CHANNEL,
    MELODIC_CHANNELS,
    TrackSlotSpec,
    allocate_slot_channels,
    calc_bar_ticks,
    parse_time_sig,
)

TICKS_PER_BEAT = 24
MAX_BAR_POS = 144  # Supports up to 6/4 time at 24 ticks/beat
NUM_VEL_BINS = 32
NUM_BEND_BINS = 17  # Center = 8 (zero bend)

# 48 duration ticks on 24-TPB grid: dense at short values, extending up to 504 ticks (5.25 bars)
DURATION_TICKS: List[int] = sorted(
    set(
        [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24]
        + [28, 30, 32, 36, 40, 42, 48, 54, 60, 64, 72, 84, 96]
        + [108, 120, 132, 144, 168, 192, 216, 240, 264, 288, 312, 336, 360, 384]
    )
)
while len(DURATION_TICKS) < 48:
    DURATION_TICKS.append(DURATION_TICKS[-1] + 24)
DURATION_TICKS = DURATION_TICKS[:48]

TEMPO_BINS = [40 + i * 6 for i in range(32)]  # 40..226 BPM
TIME_SIG_LABELS = ["4_4", "3_4", "6_8", "2_4", "5_4", "2_2", "3_8", "9_8", "12_8", "6_4", "7_8", "OTHER"]
SCALE_LABELS = ["MAJOR", "MINOR", "PENTATONIC", "OTHER"]
DENSITY_LABELS = ["LOW", "MED", "HIGH"]

DRUM_PITCH_MIN = 27
DRUM_PITCH_MAX = 87


def _nearest_idx(val: float, grid: Sequence[int]) -> int:
    best_i = 0
    best_d = abs(val - grid[0])
    for i, g in enumerate(grid):
        d = abs(val - g)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def estimate_scale_label(pitch_classes: np.ndarray) -> str:
    """Classify tonality including East Asian pentatonic detection."""
    total = pitch_classes.sum()
    if total <= 0:
        return "OTHER"
    probs = pitch_classes / total
    best_score = -1.0
    best_label = "OTHER"
    major_t = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.float32)
    minor_t = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float32)
    pent_t = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0], dtype=np.float32)
    for shift in range(12):
        p_rot = np.roll(probs, -shift)
        pent_mass = float((p_rot * pent_t).sum())
        if pent_mass >= 0.90:
            return "PENTATONIC"
        maj_s = float((p_rot * major_t).sum())
        min_s = float((p_rot * minor_t).sum())
        if maj_s > best_score:
            best_score = maj_s
            best_label = "MAJOR"
        if min_s > best_score:
            best_score = min_s
            best_label = "MINOR"
    return best_label


@dataclass
class TrackMeta:
    track_idx: int
    inst_id: int
    role_id: int
    is_drum: bool
    label: str


@dataclass
class ExtractedScore:
    tempo_idx: int
    ts_str: str
    bar_ticks: int
    bars: Dict[int, Tuple[str, np.ndarray, List[Tuple[TrackMeta, List[Tuple[int, str]], int]]]]


class MidiMasterTokenizer:
    """Structured multi-track symbolic tokenizer with length-bounded chunking & FIM."""

    def __init__(self, ticks_per_beat: int = TICKS_PER_BEAT) -> None:
        self.tpb = ticks_per_beat
        self.vocab: List[str] = []
        self.token_to_id: Dict[str, int] = {}
        self._build_vocab()

    def _add(self, tok: str) -> None:
        if tok not in self.token_to_id:
            self.token_to_id[tok] = len(self.vocab)
            self.vocab.append(tok)

    def _build_vocab(self) -> None:
        for t in (
            "<PAD>", "<BOS>", "<EOS>", "<SEP>",
            "<FIM_PREFIX>", "<FIM_MIDDLE>", "<FIM_SUFFIX>", "<TRACK_END>",
        ):
            self._add(t)

        for i in range(len(TEMPO_BINS)):
            self._add(f"TEMPO_{i}")
        for ts in TIME_SIG_LABELS:
            self._add(f"TIMESIG_{ts}")
        for sc in SCALE_LABELS:
            self._add(f"SCALE_{sc}")
        for dn in DENSITY_LABELS:
            self._add(f"DENSITY_{dn}")
        for i in range(NUM_INSTRUMENTS):
            self._add(f"REQ_INST_{i}")

        self._add("BAR")
        for c in CHORD_NAMES:
            self._add(f"CHORD_{c}")
        for p in range(MAX_BAR_POS):
            self._add(f"POS_{p}")

        for i in range(NUM_INSTRUMENTS):
            self._add(f"INST_{i}")
        for r in range(len(TRACK_ROLES)):
            self._add(f"ROLE_{r}")

        for p in range(128):
            self._add(f"PITCH_{p}")
        for d in range(DRUM_PITCH_MIN, DRUM_PITCH_MAX + 1):
            self._add(f"DRUM_{d}")
        for v in range(NUM_VEL_BINS):
            self._add(f"VEL_{v}")
        for dur in range(len(DURATION_TICKS)):
            self._add(f"DUR_{dur}")
        for b in range(NUM_BEND_BINS):
            self._add(f"BEND_{b}")
        self._add("PEDAL_0")
        self._add("PEDAL_1")

        # Checkpoint compatibility: token IDs are frozen in the project contract.
        if self.token_to_id != MIDIMASTER_CONTRACT["token_ids"]:
            raise RuntimeError(
                "Tokenizer token IDs differ from spec/midimaster_contract.json; "
                "do not change IDs without a checkpoint migration."
            )

        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]
        self.sep_id = self.token_to_id["<SEP>"]
        self.fim_prefix_id = self.token_to_id["<FIM_PREFIX>"]
        self.fim_middle_id = self.token_to_id["<FIM_MIDDLE>"]
        self.fim_suffix_id = self.token_to_id["<FIM_SUFFIX>"]
        self.track_end_id = self.token_to_id["<TRACK_END>"]
        self.bar_id = self.token_to_id["BAR"]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _quantize_velocity(self, vel: int) -> int:
        vel = max(1, min(127, int(vel)))
        return min(NUM_VEL_BINS - 1, (vel * NUM_VEL_BINS) // 128)

    def _dequantize_velocity(self, v_bin: int) -> int:
        return max(1, min(127, int((v_bin + 0.5) * (128 / NUM_VEL_BINS))))

    def _extract_score_events(
        self,
        score: symusic.Score,
        pitch_shift: int = 0,
        max_tracks: int = 15,
        preserve_track_idx: Optional[int] = None,
        min_bars: int = 0,
    ) -> Optional[ExtractedScore]:
        """Resample score to 24 TPB and group quantized events by bar and unique track_idx."""
        if not score.tracks:
            return None

        score_q = score.resample(tpq=self.tpb, min_dur=1)

        bpm = 120.0
        if score_q.tempos:
            bpm = float(score_q.tempos[0].qpm)
        tempo_idx = _nearest_idx(bpm, TEMPO_BINS)

        num, den = 4, 4
        if score_q.time_signatures:
            ts = score_q.time_signatures[0]
            if ts.numerator > 0 and ts.denominator > 0:
                num, den = int(ts.numerator), int(ts.denominator)
        ts_str = f"{num}_{den}"
        if ts_str not in TIME_SIG_LABELS:
            ts_str = "OTHER"
        bar_ticks = max(self.tpb, min(MAX_BAR_POS, int(round(num * (4.0 / den) * self.tpb))))

        parsed_tracks: List[Tuple[TrackMeta, symusic.Track]] = []
        for t_idx, tr in enumerate(score_q.tracks):
            is_preserved = preserve_track_idx is not None and t_idx == preserve_track_idx
            if not tr.notes and not is_preserved:
                continue
            is_drum = bool(tr.is_drum)
            inst_id = resolve_instrument_id(int(tr.program), is_drum, tr.name or "")
            if tr.notes:
                pitches = [n.pitch for n in tr.notes]
                mean_pitch = float(sum(pitches)) / len(pitches)
                onset_counts: Dict[int, int] = defaultdict(int)
                tr_bars = []
                for n in tr.notes:
                    onset_counts[n.time // 2] += 1
                    tr_bars.append(int(n.time // bar_ticks))
                poly_ratio = sum(1 for c in onset_counts.values() if c > 1) / max(1, len(onset_counts))
                active_span = max(1, max(tr_bars) - min(tr_bars) + 1)
                notes_per_bar = len(tr.notes) / active_span
                role_id = infer_track_role(inst_id, is_drum, mean_pitch, poly_ratio, notes_per_bar, tr.name or "")
            else:
                role_id = ROLE_TO_ID["DRUMS"] if is_drum else allowed_roles_for_instrument(inst_id)[0]

            meta = TrackMeta(
                track_idx=t_idx,
                inst_id=inst_id,
                role_id=role_id,
                is_drum=is_drum,
                label=tr.name or "",
            )
            parsed_tracks.append((meta, tr))

        if not parsed_tracks:
            return None

        # Keep up to max_tracks sorted deterministically (always retaining preserve_track_idx)
        preserved_pair = [p for p in parsed_tracks if preserve_track_idx is not None and p[0].track_idx == preserve_track_idx]
        other_pairs = [p for p in parsed_tracks if preserve_track_idx is None or p[0].track_idx != preserve_track_idx]
        other_pairs.sort(key=lambda x: (x[0].role_id, x[0].inst_id, -len(x[1].notes), x[0].track_idx))
        if preserved_pair:
            parsed_tracks = preserved_pair + other_pairs[: max(0, max_tracks - len(preserved_pair))]
        else:
            parsed_tracks = other_pairs[:max_tracks]

        total_notes = 0
        max_bar = 0
        role_pc: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
        bars_data: Dict[int, List[Tuple[TrackMeta, List[Tuple[int, str]], int]]] = defaultdict(list)

        for meta, tr in parsed_tracks:
            tr_bar_events: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
            tr_bar_note_counts: Dict[int, int] = defaultdict(int)

            for n in sorted(tr.notes, key=lambda x: (x.time, x.pitch)):
                b_idx = int(n.time // bar_ticks)
                pos = int(n.time % bar_ticks)
                if pos >= MAX_BAR_POS:
                    continue
                if meta.is_drum:
                    p = max(DRUM_PITCH_MIN, min(DRUM_PITCH_MAX, int(n.pitch)))
                    p_tok = f"DRUM_{p}"
                else:
                    p = max(0, min(127, int(n.pitch) + pitch_shift))
                    p_tok = f"PITCH_{p}"
                    add_note_pitch_mass(
                        role_pc[int(meta.role_id)], int(n.time), int(n.duration), p, bar_ticks
                    )

                v_tok = f"VEL_{self._quantize_velocity(n.velocity)}"
                d_tok = f"DUR_{_nearest_idx(max(1, int(n.duration)), DURATION_TICKS)}"
                tr_bar_events[b_idx].append((pos, f"POS_{pos}"))
                tr_bar_events[b_idx].append((pos, p_tok))
                tr_bar_events[b_idx].append((pos, v_tok))
                tr_bar_events[b_idx].append((pos, d_tok))
                tr_bar_note_counts[b_idx] += 1
                total_notes += 1
                if b_idx > max_bar:
                    max_bar = b_idx

            # Expressive Pitch Bends (6-tick resolution)
            if not meta.is_drum and tr.pitch_bends:
                last_b_bin = 8
                last_t = -999
                for pb in sorted(tr.pitch_bends, key=lambda x: x.time):
                    if pb.time - last_t < 6:
                        continue
                    b_idx = int(pb.time // bar_ticks)
                    pos = int(pb.time % bar_ticks)
                    if pos >= MAX_BAR_POS:
                        continue
                    b_bin = int(round(((float(pb.value) + 8192.0) / 16383.0) * (NUM_BEND_BINS - 1)))
                    b_bin = max(0, min(NUM_BEND_BINS - 1, b_bin))
                    if b_bin != last_b_bin:
                        tr_bar_events[b_idx].append((pos, f"POS_{pos}"))
                        tr_bar_events[b_idx].append((pos, f"BEND_{b_bin}"))
                        last_b_bin = b_bin
                        last_t = pb.time
                        if b_idx > max_bar:
                            max_bar = b_idx

            # Sustain pedal CC64 (sorted by time; keep post-note releases in max_bar)
            if not meta.is_drum and tr.controls:
                pedal_state = -1
                for cc in sorted(tr.controls, key=lambda x: x.time):
                    if cc.number == 64:
                        state = 1 if cc.value >= 64 else 0
                        if state != pedal_state:
                            b_idx = int(cc.time // bar_ticks)
                            pos = int(cc.time % bar_ticks)
                            if pos < MAX_BAR_POS:
                                tr_bar_events[b_idx].append((pos, f"POS_{pos}"))
                                tr_bar_events[b_idx].append((pos, f"PEDAL_{state}"))
                                pedal_state = state
                                if b_idx > max_bar:
                                    max_bar = b_idx

            for b_idx, evs in tr_bar_events.items():
                evs.sort(key=lambda x: x[0])
                cleaned: List[Tuple[int, str]] = []
                last_pos_tok = None
                for pos, tok in evs:
                    if tok.startswith("POS_"):
                        if tok != last_pos_tok:
                            cleaned.append((pos, tok))
                            last_pos_tok = tok
                    else:
                        cleaned.append((pos, tok))
                bars_data[b_idx].append((meta, cleaned, tr_bar_note_counts[b_idx]))

        if preserve_track_idx is None and (total_notes < 16 or max_bar < 2):
            return None

        num_bars = max(max_bar + 1, min_bars, 1)
        structured: Dict[int, Tuple[str, np.ndarray, List[Tuple[TrackMeta, List[Tuple[int, str]], int]]]] = {}
        for b_idx in range(num_bars):
            pc = combine_chord_evidence(role_pc, b_idx)
            chord = estimate_bar_chord(pc)
            tr_list = bars_data.get(b_idx, [])
            tr_list.sort(key=lambda x: (x[0].role_id, x[0].inst_id, x[0].track_idx))
            structured[b_idx] = (chord, pc, tr_list)

        return ExtractedScore(tempo_idx=tempo_idx, ts_str=ts_str, bar_ticks=bar_ticks, bars=structured)

    def _extract_slots_events(
        self,
        slots: Sequence[TrackSlotSpec],
        bpm: float = 120.0,
        time_sig: str = "4_4",
        source_tpb: int = 480,
        pitch_shift: int = 0,
        max_tracks: int = 16,
        preserve_slot_idx: Optional[int] = None,
        total_bars: Optional[int] = None,
    ) -> Optional[ExtractedScore]:
        """Convert TrackSlotSpecs at any TPB into quantized 24-TPB ExtractedScore preserving slot_idx."""
        if not slots:
            return None

        tempo_idx = _nearest_idx(float(bpm), TEMPO_BINS)
        num, den, ts_str = parse_time_sig(time_sig)
        if ts_str not in TIME_SIG_LABELS:
            ts_str = "OTHER"
        bar_ticks = max(self.tpb, min(MAX_BAR_POS, int(round(num * (4.0 / den) * self.tpb))))
        scale = float(self.tpb) / float(max(1, source_tpb))

        active_slots: List[Tuple[TrackMeta, TrackSlotSpec]] = []
        for s in slots:
            is_preserved = preserve_slot_idx is not None and s.slot_idx == preserve_slot_idx
            if s.state == "MUTE" and not is_preserved:
                continue
            if not s.notes and not is_preserved:
                continue
            is_drum = bool(s.is_drum or s.inst_id == 128 or s.role_id == ROLE_TO_ID["DRUMS"])
            meta = TrackMeta(
                track_idx=int(s.slot_idx),
                inst_id=128 if is_drum else int(s.inst_id),
                role_id=ROLE_TO_ID["DRUMS"] if is_drum else int(s.role_id),
                is_drum=is_drum,
                label=str(s.label),
            )
            active_slots.append((meta, s))

        if not active_slots:
            return None

        preserved = [p for p in active_slots if preserve_slot_idx is not None and p[0].track_idx == preserve_slot_idx]
        others = [p for p in active_slots if preserve_slot_idx is None or p[0].track_idx != preserve_slot_idx]
        others.sort(key=lambda x: (x[0].role_id, x[0].inst_id, -len(x[1].notes), x[0].track_idx))
        if preserved:
            active_slots = preserved + others[: max(0, max_tracks - len(preserved))]
        else:
            active_slots = others[:max_tracks]

        max_bar = 0
        role_pc: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)
        bars_data: Dict[int, List[Tuple[TrackMeta, List[Tuple[int, str]], int]]] = defaultdict(list)

        for meta, s in active_slots:
            tr_bar_events: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
            tr_bar_note_counts: Dict[int, int] = defaultdict(int)

            for n in sorted(s.notes, key=lambda x: (int(x.get("start_ticks", 0)), int(x.get("pitch", 60)))):
                t_q = max(0, int(round(int(n.get("start_ticks", 0)) * scale)))
                d_q = max(1, int(round(int(n.get("dur_ticks", 1)) * scale)))
                b_idx = t_q // bar_ticks
                pos = t_q % bar_ticks
                if pos >= MAX_BAR_POS:
                    continue
                raw_pitch = int(n.get("pitch", 60))
                if meta.is_drum:
                    p = max(DRUM_PITCH_MIN, min(DRUM_PITCH_MAX, raw_pitch))
                    p_tok = f"DRUM_{p}"
                else:
                    p = max(0, min(127, raw_pitch + pitch_shift))
                    p_tok = f"PITCH_{p}"
                    add_note_pitch_mass(role_pc[int(meta.role_id)], t_q, d_q, p, bar_ticks)

                vel = int(n.get("velocity", 80))
                v_tok = f"VEL_{self._quantize_velocity(vel)}"
                d_tok = f"DUR_{_nearest_idx(d_q, DURATION_TICKS)}"
                tr_bar_events[b_idx].append((pos, f"POS_{pos}"))
                tr_bar_events[b_idx].append((pos, p_tok))
                tr_bar_events[b_idx].append((pos, v_tok))
                tr_bar_events[b_idx].append((pos, d_tok))
                tr_bar_note_counts[b_idx] += 1
                if b_idx > max_bar:
                    max_bar = b_idx

            if not meta.is_drum and s.pitch_bends:
                last_b_bin = 8
                last_t = -999
                for pb in sorted(s.pitch_bends, key=lambda x: int(x.get("time_ticks", 0))):
                    t_q = max(0, int(round(int(pb.get("time_ticks", 0)) * scale)))
                    if t_q - last_t < 6:
                        continue
                    b_idx = t_q // bar_ticks
                    pos = t_q % bar_ticks
                    if pos >= MAX_BAR_POS:
                        continue
                    val = float(pb.get("value", 0))
                    b_bin = int(round(((val + 8192.0) / 16383.0) * (NUM_BEND_BINS - 1)))
                    b_bin = max(0, min(NUM_BEND_BINS - 1, b_bin))
                    if b_bin != last_b_bin:
                        tr_bar_events[b_idx].append((pos, f"POS_{pos}"))
                        tr_bar_events[b_idx].append((pos, f"BEND_{b_bin}"))
                        last_b_bin = b_bin
                        last_t = t_q
                        if b_idx > max_bar:
                            max_bar = b_idx

            if not meta.is_drum and s.sustain_pedals:
                pedal_state = -1
                for cc in sorted(s.sustain_pedals, key=lambda x: int(x.get("time_ticks", 0))):
                    t_q = max(0, int(round(int(cc.get("time_ticks", 0)) * scale)))
                    state = 1 if int(cc.get("value", 0)) >= 64 else 0
                    if state != pedal_state:
                        b_idx = t_q // bar_ticks
                        pos = t_q % bar_ticks
                        if pos < MAX_BAR_POS:
                            tr_bar_events[b_idx].append((pos, f"POS_{pos}"))
                            tr_bar_events[b_idx].append((pos, f"PEDAL_{state}"))
                            pedal_state = state
                            if b_idx > max_bar:
                                max_bar = b_idx

            for b_idx, evs in tr_bar_events.items():
                evs.sort(key=lambda x: x[0])
                cleaned: List[Tuple[int, str]] = []
                last_pos_tok = None
                for pos, tok in evs:
                    if tok.startswith("POS_"):
                        if tok != last_pos_tok:
                            cleaned.append((pos, tok))
                            last_pos_tok = tok
                    else:
                        cleaned.append((pos, tok))
                bars_data[b_idx].append((meta, cleaned, tr_bar_note_counts[b_idx]))

        num_bars = max(max_bar + 1, int(total_bars or 0), 1)
        structured: Dict[int, Tuple[str, np.ndarray, List[Tuple[TrackMeta, List[Tuple[int, str]], int]]]] = {}
        for b_idx in range(num_bars):
            pc = combine_chord_evidence(role_pc, b_idx)
            chord = estimate_bar_chord(pc)
            tr_list = bars_data.get(b_idx, [])
            tr_list.sort(key=lambda x: (x[0].role_id, x[0].inst_id, x[0].track_idx))
            structured[b_idx] = (chord, pc, tr_list)

        return ExtractedScore(tempo_idx=tempo_idx, ts_str=ts_str, bar_ticks=bar_ticks, bars=structured)

    def _build_chunk_header(self, extracted: ExtractedScore, bar_range: range) -> List[str]:
        chunk_pc = np.zeros(12, dtype=np.float32)
        chunk_insts = set()
        chunk_notes = 0
        active_track_bars = 0
        for b in bar_range:
            _, pc, tr_list = extracted.bars[b]
            chunk_pc += pc
            for meta, _, n_count in tr_list:
                chunk_insts.add(meta.inst_id)
                chunk_notes += n_count
                if n_count > 0:
                    active_track_bars += 1

        avg_per_track_bar = chunk_notes / max(1, active_track_bars)
        density = "LOW" if avg_per_track_bar < 4.5 else ("MED" if avg_per_track_bar < 11.0 else "HIGH")
        scale = estimate_scale_label(chunk_pc)
        return (
            [
                "<BOS>",
                f"TEMPO_{extracted.tempo_idx}",
                f"TIMESIG_{extracted.ts_str}",
                f"SCALE_{scale}",
                f"DENSITY_{density}",
            ]
            + [f"REQ_INST_{i}" for i in sorted(chunk_insts)]
            + ["<SEP>"]
        )

    def encode_bar_span_fim(
        self,
        score_or_slots: symusic.Score | Sequence[TrackSlotSpec],
        target_slot_idx: int,
        bar_start: int,
        bar_end: int,
        *,
        target_inst_id: Optional[int] = None,
        target_role_id: Optional[int] = None,
        forced_chords: Optional[Sequence[str]] = None,
        bpm: float = 120.0,
        time_sig: str = "4_4",
        source_tpb: int = 480,
        chunk_bars: int = 12,
        max_tokens: int = 960,
        include_middle: bool = True,
        reserve_new_tokens: int = 256,
    ) -> List[int]:
        """Encode Bar-Span FIM preserving target track context bars outside [bar_start, bar_end]."""
        if bar_start < 0 or bar_end < bar_start:
            raise ValueError(f"Invalid bar span [{bar_start}, {bar_end}]")

        min_bars_needed = max(bar_end + 1, len(forced_chords) if forced_chords else 0)
        if isinstance(score_or_slots, symusic.Score):
            extracted = self._extract_score_events(
                score_or_slots,
                max_tracks=16,
                preserve_track_idx=target_slot_idx,
                min_bars=min_bars_needed,
            )
            slot_meta: Optional[TrackMeta] = None
            if 0 <= target_slot_idx < len(score_or_slots.tracks):
                tr = score_or_slots.tracks[target_slot_idx]
                is_drum = bool(tr.is_drum)
                iid = resolve_instrument_id(int(tr.program), is_drum, tr.name or "")
                rid = ROLE_TO_ID["DRUMS"] if is_drum else allowed_roles_for_instrument(iid)[0]
                slot_meta = TrackMeta(target_slot_idx, iid, rid, is_drum, tr.name or "")
        else:
            slots_seq = list(score_or_slots)
            extracted = self._extract_slots_events(
                slots_seq,
                bpm=bpm,
                time_sig=time_sig,
                source_tpb=source_tpb,
                max_tracks=16,
                preserve_slot_idx=target_slot_idx,
                total_bars=min_bars_needed,
            )
            slot_meta = None
            for s in slots_seq:
                if s.slot_idx == target_slot_idx:
                    is_drum = bool(s.is_drum or s.inst_id == 128 or s.role_id == ROLE_TO_ID["DRUMS"])
                    iid = 128 if is_drum else int(s.inst_id)
                    rid = ROLE_TO_ID["DRUMS"] if is_drum else int(s.role_id)
                    slot_meta = TrackMeta(int(s.slot_idx), iid, rid, is_drum, str(s.label))
                    break

        if extracted is None:
            raise ValueError("Could not extract events for Bar-Span FIM")

        # Ensure extracted bars cover at least 0..bar_end
        cur_max_bar = max(extracted.bars.keys()) if extracted.bars else -1
        for b in range(cur_max_bar + 1, bar_end + 1):
            extracted.bars[b] = ("NONE", np.zeros(12, dtype=np.float32), [])

        # Resolve target inst/role from extracted metadata or fallback slot_meta
        t_inst = target_inst_id
        t_role = target_role_id
        for b_data in extracted.bars.values():
            for meta, _, _ in b_data[2]:
                if meta.track_idx == target_slot_idx:
                    if t_inst is None:
                        t_inst = meta.inst_id
                    if t_role is None:
                        t_role = meta.role_id
                    break
            if t_inst is not None and t_role is not None:
                break
        if t_inst is None:
            t_inst = slot_meta.inst_id if slot_meta is not None else 0
        if t_role is None:
            t_role = slot_meta.role_id if slot_meta is not None else allowed_roles_for_instrument(t_inst)[0]

        total_bars = len(extracted.bars)
        span_len = bar_end - bar_start + 1
        eff_chunk_bars = max(span_len, chunk_bars)
        extra = eff_chunk_bars - span_len
        left_extra = extra // 2
        cs = max(0, bar_start - left_extra)
        ce = min(total_bars, cs + eff_chunk_bars)
        cs = max(0, ce - eff_chunk_bars)

        def _resolve_chord(b_idx: int, extracted_chord: str) -> str:
            if forced_chords is not None and 0 <= b_idx < len(forced_chords):
                norm = normalize_chord_symbol(forced_chords[b_idx])
                return norm[len("CHORD_") :] if norm.startswith("CHORD_") else norm
            return extracted_chord

        def _build_tokens(w_start: int, w_end: int, drop_tracks: Optional[set] = None) -> List[str]:
            header_toks = self._build_chunk_header(extracted, range(w_start, w_end))
            req_tok = f"REQ_INST_{t_inst}"
            if req_tok not in header_toks:
                sep_idx = header_toks.index("<SEP>")
                header_toks.insert(sep_idx, req_tok)

            prefix_toks: List[str] = ["<FIM_PREFIX>"]
            for b in range(w_start, w_end):
                ex_chord, _, tr_list = extracted.bars[b]
                chord_str = _resolve_chord(b, ex_chord)
                prefix_toks.append("BAR")
                prefix_toks.append(f"CHORD_{chord_str}")
                for meta, evs, _ in tr_list:
                    if meta.track_idx == target_slot_idx:
                        if bar_start <= b <= bar_end:
                            continue
                    elif drop_tracks and meta.track_idx in drop_tracks:
                        continue
                    prefix_toks.append(f"INST_{meta.inst_id}")
                    prefix_toks.append(f"ROLE_{meta.role_id}")
                    prefix_toks.extend(tok for _, tok in evs)
                    prefix_toks.append("<TRACK_END>")

            suffix_toks = ["<FIM_SUFFIX>", f"INST_{t_inst}", f"ROLE_{t_role}", "<FIM_MIDDLE>"]
            toks = header_toks + prefix_toks + suffix_toks
            if include_middle:
                mid_toks: List[str] = []
                for b in range(bar_start, bar_end + 1):
                    mid_toks.append("BAR")
                    for meta, evs, _ in extracted.bars[b][2]:
                        if meta.track_idx == target_slot_idx:
                            mid_toks.append(f"INST_{t_inst}")
                            mid_toks.append(f"ROLE_{t_role}")
                            mid_toks.extend(tok for _, tok in evs)
                            mid_toks.append("<TRACK_END>")
                toks = toks + mid_toks + ["<EOS>"]
            return toks

        budget = max_tokens if include_middle else max(64, max_tokens - reserve_new_tokens)
        toks = _build_tokens(cs, ce)

        # Shrink outer context bars furthest from [bar_start, bar_end] until within budget
        while len(toks) > budget and (cs < bar_start or ce > bar_end + 1):
            left_dist = bar_start - cs
            right_dist = ce - (bar_end + 1)
            if left_dist >= right_dist and cs < bar_start:
                cs += 1
            elif ce > bar_end + 1:
                ce -= 1
            else:
                cs += 1
            toks = _build_tokens(cs, ce)

        # Fallback bounding if minimal [bar_start, bar_end+1) still exceeds budget
        if len(toks) > budget:
            if not include_middle:
                fim_p_idx = toks.index("<FIM_PREFIX>")
                fim_s_idx = toks.index("<FIM_SUFFIX>")
                head = toks[: fim_p_idx + 1]
                tail = toks[fim_s_idx:]
                body = toks[fim_p_idx + 1 : fim_s_idx]
                keep_body = max(0, budget - len(head) - len(tail))
                toks = head + (body[-keep_body:] if keep_body > 0 else []) + tail
            else:
                # Drop lowest-note-count non-target tracks from prefix
                track_counts: Dict[int, int] = defaultdict(int)
                for b in range(cs, ce):
                    for meta, _, n_cnt in extracted.bars[b][2]:
                        if meta.track_idx != target_slot_idx:
                            track_counts[meta.track_idx] += n_cnt
                drop_order = [tid for tid, _ in sorted(track_counts.items(), key=lambda x: x[1])]
                dropped: set = set()
                for tid in drop_order:
                    dropped.add(tid)
                    toks = _build_tokens(cs, ce, drop_tracks=dropped)
                    if len(toks) <= budget:
                        break
                if len(toks) > budget:
                    # Last resort: keep header + suffix + middle fitting budget
                    fim_s_idx = toks.index("<FIM_SUFFIX>")
                    fim_p_idx = toks.index("<FIM_PREFIX>")
                    head = toks[: fim_p_idx + 1]
                    tail_mid = toks[fim_s_idx:]
                    if len(head) + len(tail_mid) <= budget:
                        keep_body = budget - len(head) - len(tail_mid)
                        body = toks[fim_p_idx + 1 : fim_s_idx]
                        toks = head + (body[-keep_body:] if keep_body > 0 else []) + tail_mid
                    else:
                        toks = toks[: max(1, budget - 1)] + ["<EOS>"]

        return [self.token_to_id[t] for t in toks if t in self.token_to_id]

    def _encode_bar_range(
        self,
        extracted: ExtractedScore,
        start_bar: int,
        end_bar: int,
        fim_prob: float,
        max_tokens: int,
        rng: random.Random,
        bar_span_fim_prob: float = 0.5,
    ) -> Optional[List[int]]:
        """Encode [start_bar, end_bar) fitting strictly <= max_tokens (Causal, Track-FIM, or Bar-Span FIM)."""
        cur_end = end_bar
        while cur_end - start_bar >= 2:
            bar_range = range(start_bar, cur_end)
            header_toks = self._build_chunk_header(extracted, bar_range)

            use_fim = fim_prob > 0.0 and rng.random() < fim_prob
            target_track: Optional[Tuple[int, int, int]] = None
            bar_span: Optional[Tuple[int, int]] = None

            if use_fim:
                # Decide between Bar-Span FIM (requires >=4 bars & track active both inside and outside span) and Track-FIM
                try_bar_span = (cur_end - start_bar >= 4) and (bar_span_fim_prob > 0.0) and (rng.random() < bar_span_fim_prob)
                if try_bar_span:
                    win_len = cur_end - start_bar
                    span_len = rng.randint(1, max(1, win_len // 2))
                    b_start = rng.randint(start_bar, cur_end - span_len)
                    b_end = b_start + span_len - 1
                    inside_tracks: Dict[Tuple[int, int, int], int] = defaultdict(int)
                    outside_tracks: Dict[Tuple[int, int, int], int] = defaultdict(int)
                    for b in bar_range:
                        for meta, _, n_cnt in extracted.bars[b][2]:
                            if n_cnt > 0:
                                key = (meta.track_idx, meta.inst_id, meta.role_id)
                                if b_start <= b <= b_end:
                                    inside_tracks[key] += n_cnt
                                else:
                                    outside_tracks[key] += n_cnt
                    span_cands = [k for k in inside_tracks if k in outside_tracks]
                    if span_cands:
                        target_track = rng.choice(span_cands)
                        bar_span = (b_start, b_end)

                if target_track is None:
                    cands = []
                    for b in bar_range:
                        for meta, _, n_cnt in extracted.bars[b][2]:
                            if n_cnt > 0:
                                cands.append((meta.track_idx, meta.inst_id, meta.role_id))
                    unique_cands = list(set(cands))
                    if len(unique_cands) >= 2:
                        target_track = rng.choice(unique_cands)
                    else:
                        use_fim = False

            toks: List[str] = []
            if use_fim and target_track is not None and bar_span is not None:
                t_idx, t_inst, t_role = target_track
                b_start, b_end = bar_span
                prefix_toks = list(header_toks) + ["<FIM_PREFIX>"]
                middle_toks: List[str] = []
                target_note_events = 0
                for b in bar_range:
                    chord, _, tr_list = extracted.bars[b]
                    prefix_toks.append("BAR")
                    prefix_toks.append(f"CHORD_{chord}")
                    in_masked_span = b_start <= b <= b_end
                    if in_masked_span:
                        middle_toks.append("BAR")
                    for meta, evs, _ in tr_list:
                        if meta.track_idx == t_idx:
                            if in_masked_span:
                                middle_toks.append(f"INST_{meta.inst_id}")
                                middle_toks.append(f"ROLE_{meta.role_id}")
                                middle_toks.extend(tok for _, tok in evs)
                                middle_toks.append("<TRACK_END>")
                                target_note_events += 1
                            else:
                                prefix_toks.append(f"INST_{meta.inst_id}")
                                prefix_toks.append(f"ROLE_{meta.role_id}")
                                prefix_toks.extend(tok for _, tok in evs)
                                prefix_toks.append("<TRACK_END>")
                        else:
                            prefix_toks.append(f"INST_{meta.inst_id}")
                            prefix_toks.append(f"ROLE_{meta.role_id}")
                            prefix_toks.extend(tok for _, tok in evs)
                            prefix_toks.append("<TRACK_END>")

                if target_note_events > 0:
                    toks = (
                        prefix_toks
                        + ["<FIM_SUFFIX>", f"INST_{t_inst}", f"ROLE_{t_role}", "<FIM_MIDDLE>"]
                        + middle_toks
                        + ["<EOS>"]
                    )
                else:
                    use_fim = False
            elif use_fim and target_track is not None:
                t_idx, t_inst, t_role = target_track
                prefix_toks = list(header_toks) + ["<FIM_PREFIX>"]
                middle_toks = []
                target_note_events = 0
                for b in bar_range:
                    chord, _, tr_list = extracted.bars[b]
                    if not tr_list:
                        continue
                    prefix_toks.append("BAR")
                    prefix_toks.append(f"CHORD_{chord}")
                    middle_toks.append("BAR")
                    for meta, evs, _ in tr_list:
                        if meta.track_idx == t_idx:
                            middle_toks.append(f"INST_{meta.inst_id}")
                            middle_toks.append(f"ROLE_{meta.role_id}")
                            middle_toks.extend(tok for _, tok in evs)
                            middle_toks.append("<TRACK_END>")
                            target_note_events += 1
                        else:
                            prefix_toks.append(f"INST_{meta.inst_id}")
                            prefix_toks.append(f"ROLE_{meta.role_id}")
                            prefix_toks.extend(tok for _, tok in evs)
                            prefix_toks.append("<TRACK_END>")

                if target_note_events > 0:
                    toks = (
                        prefix_toks
                        + ["<FIM_SUFFIX>", f"INST_{t_inst}", f"ROLE_{t_role}", "<FIM_MIDDLE>"]
                        + middle_toks
                        + ["<EOS>"]
                    )
                else:
                    use_fim = False

            if not use_fim:
                toks = list(header_toks)
                for b in bar_range:
                    chord, _, tr_list = extracted.bars[b]
                    if not tr_list:
                        continue
                    toks.append("BAR")
                    toks.append(f"CHORD_{chord}")
                    for meta, evs, _ in tr_list:
                        toks.append(f"INST_{meta.inst_id}")
                        toks.append(f"ROLE_{meta.role_id}")
                        toks.extend(tok for _, tok in evs)
                        toks.append("<TRACK_END>")
                toks.append("<EOS>")

            if len(toks) <= max_tokens:
                return [self.token_to_id[t] for t in toks]
            cur_end -= max(1, (cur_end - start_bar) // 3)
        return None

    def encode_score_chunks(
        self,
        score: symusic.Score,
        pitch_shift: int = 0,
        chunk_bars: int = 12,
        stride_bars: int = 8,
        max_chunks: int = 4,
        max_tokens: int = 960,
        max_tracks: int = 15,
        fim_prob: float = 0.0,
        rng: Optional[random.Random] = None,
        bar_span_fim_prob: float = 0.5,
    ) -> List[List[int]]:
        """Encode a score into 1..max_chunks token windows, each guaranteed <= max_tokens."""
        extracted = self._extract_score_events(score, pitch_shift=pitch_shift, max_tracks=max_tracks)
        if extracted is None:
            return []
        total_bars = len(extracted.bars)
        if total_bars < 2:
            return []

        rng = rng or random
        starts = list(range(0, max(1, total_bars - chunk_bars + 1), max(1, stride_bars)))
        if len(starts) > max_chunks:
            # Evenly cover intro/body/outro rather than random-only bias
            idxs = np.linspace(0, len(starts) - 1, max_chunks, dtype=int)
            starts = [starts[i] for i in idxs]

        chunks: List[List[int]] = []
        for st in starts:
            en = min(total_bars, st + chunk_bars)
            ids = self._encode_bar_range(
                extracted,
                st,
                en,
                fim_prob=fim_prob,
                max_tokens=max_tokens,
                rng=rng,
                bar_span_fim_prob=bar_span_fim_prob,
            )
            if ids is not None and len(ids) >= 32:
                chunks.append(ids)
        return chunks

    def encode_score(
        self,
        score: symusic.Score,
        pitch_shift: int = 0,
        max_bars: int = 12,
        max_tokens: int = 960,
        fim_prob: float = 0.0,
        rng: Optional[random.Random] = None,
        bar_span_fim_prob: float = 0.5,
    ) -> Optional[List[int]]:
        """Encode a single window from a symusic.Score (convenience wrapper)."""
        chunks = self.encode_score_chunks(
            score,
            pitch_shift=pitch_shift,
            chunk_bars=max_bars,
            stride_bars=max_bars,
            max_chunks=1,
            max_tokens=max_tokens,
            fim_prob=fim_prob,
            rng=rng,
            bar_span_fim_prob=bar_span_fim_prob,
        )
        return chunks[0] if chunks else None

    def decode_tokens_to_score(
        self,
        token_ids: Sequence[int],
        default_bpm: Optional[float] = None,
        bar_start: int = 0,
        bar_end: Optional[int] = None,
    ) -> symusic.Score:
        """Decode token IDs into a channel-safe (<=15 melodic + 1 drum) expressive symusic.Score without collapsing duplicate inst_ids."""
        score = symusic.Score(self.tpb)
        bpm = default_bpm if default_bpm is not None else 120.0
        num, den = 4, 4

        # Key output tracks by (inst_id, occ_idx) so duplicate inst_ids are preserved
        tracks_map: Dict[Tuple[int, int], symusic.Track] = {}
        track_roles: Dict[Tuple[int, int], int] = {}
        pedal_open: Dict[Tuple[int, int], bool] = defaultdict(bool)
        last_event_t: Dict[Tuple[int, int], int] = defaultdict(int)

        bar_idx = -1
        cur_inst = 0
        cur_occ = 0
        cur_role = 0
        cur_pos = 0
        cur_pitch: Optional[int] = None
        cur_is_drum = False
        cur_vel = 80
        bar_inst_occ: Dict[int, int] = defaultdict(int)

        toks = [self.vocab[i] for i in token_ids if 0 <= i < len(self.vocab)]
        in_fim_middle = False
        fim_bar_cursor = -1

        def _get_track(inst_id: int, occ_idx: int, role_id: int) -> Optional[symusic.Track]:
            key = (inst_id, occ_idx)
            if key not in tracks_map:
                non_drum_count = sum(1 for (iid, _) in tracks_map if iid != 128)
                if inst_id != 128 and non_drum_count >= 15:
                    return None
                gm_prog, is_drum = to_gm_playback(inst_id)
                role_name = TRACK_ROLES[role_id] if 0 <= role_id < len(TRACK_ROLES) else "TRACK"
                suffix = f" #{occ_idx + 1}" if occ_idx > 0 else ""
                name = f"{get_instrument_name(inst_id)}{suffix} [{role_name}]"
                tracks_map[key] = symusic.Track(name=name, program=gm_prog, is_drum=is_drum)
                track_roles[key] = role_id
            return tracks_map[key]

        bar_ticks = self.tpb * 4
        for tok in toks:
            if tok in ("<PAD>", "<BOS>", "<SEP>", "<FIM_PREFIX>", "<FIM_SUFFIX>"):
                continue
            if tok == "<EOS>":
                break
            if tok == "<FIM_MIDDLE>":
                in_fim_middle = True
                fim_bar_cursor = -1
                bar_inst_occ.clear()
                continue
            if tok.startswith("TEMPO_") and default_bpm is None:
                idx = int(tok.split("_")[1])
                if 0 <= idx < len(TEMPO_BINS):
                    bpm = float(TEMPO_BINS[idx])
                continue
            if tok.startswith("TIMESIG_"):
                ts_part = tok[len("TIMESIG_"):]
                if "_" in ts_part and ts_part != "OTHER":
                    n_s, d_s = ts_part.split("_")
                    num, den = int(n_s), int(d_s)
                    bar_ticks = max(self.tpb, min(MAX_BAR_POS, int(round(num * (4.0 / den) * self.tpb))))
                continue
            if tok == "BAR":
                if in_fim_middle:
                    fim_bar_cursor += 1
                    bar_idx = bar_start + fim_bar_cursor
                else:
                    bar_idx += 1
                bar_inst_occ.clear()
                cur_pos = 0
                cur_pitch = None
                continue
            if tok.startswith("INST_"):
                cur_inst = int(tok.split("_")[1])
                cur_occ = bar_inst_occ[cur_inst]
                bar_inst_occ[cur_inst] += 1
                cur_pitch = None
                continue
            if tok.startswith("ROLE_"):
                cur_role = int(tok.split("_")[1])
                continue
            if tok == "<TRACK_END>":
                cur_pitch = None
                continue

            if in_fim_middle and bar_end is not None and bar_idx > bar_end:
                continue

            if tok.startswith("POS_"):
                cur_pos = min(bar_ticks - 1, int(tok.split("_")[1]))
                cur_pitch = None
                continue
            if tok.startswith("PITCH_"):
                cur_pitch = int(tok.split("_")[1])
                cur_is_drum = False
                continue
            if tok.startswith("DRUM_"):
                cur_pitch = int(tok.split("_")[1])
                cur_is_drum = True
                continue
            if tok.startswith("VEL_"):
                cur_vel = self._dequantize_velocity(int(tok.split("_")[1]))
                continue
            if tok.startswith("DUR_"):
                if cur_pitch is not None and bar_idx >= 0:
                    d_idx = int(tok.split("_")[1])
                    dur = DURATION_TICKS[max(0, min(len(DURATION_TICKS) - 1, d_idx))]
                    abs_t = bar_idx * bar_ticks + cur_pos
                    inst_id = 128 if cur_is_drum else cur_inst
                    occ_id = cur_occ if inst_id == cur_inst else 0
                    key = (inst_id, occ_id)
                    tr = _get_track(inst_id, occ_id, cur_role)
                    if tr is not None:
                        tr.notes.append(symusic.Note(time=abs_t, duration=dur, pitch=cur_pitch, velocity=cur_vel))
                        last_event_t[key] = max(last_event_t[key], abs_t + dur)
                    cur_pitch = None
                continue
            if tok.startswith("BEND_") and bar_idx >= 0:
                b_idx = int(tok.split("_")[1])
                val = int(round((b_idx / max(1, NUM_BEND_BINS - 1)) * 16383.0 - 8192.0))
                abs_t = bar_idx * bar_ticks + cur_pos
                key = (cur_inst, cur_occ)
                tr = _get_track(cur_inst, cur_occ, cur_role)
                if tr is not None:
                    tr.pitch_bends.append(symusic.PitchBend(time=abs_t, value=val))
                    last_event_t[key] = max(last_event_t[key], abs_t)
                continue
            if tok.startswith("PEDAL_") and bar_idx >= 0:
                state = int(tok.split("_")[1])
                abs_t = bar_idx * bar_ticks + cur_pos
                key = (cur_inst, cur_occ)
                if state == 1 and not pedal_open[key]:
                    tr = _get_track(cur_inst, cur_occ, cur_role)
                    if tr is not None:
                        tr.controls.append(symusic.ControlChange(time=abs_t, number=64, value=127))
                        pedal_open[key] = True
                        last_event_t[key] = max(last_event_t[key], abs_t)
                elif state == 0 and pedal_open[key]:
                    tr = _get_track(cur_inst, cur_occ, cur_role)
                    if tr is not None:
                        tr.controls.append(symusic.ControlChange(time=abs_t, number=64, value=0))
                        pedal_open[key] = False
                        last_event_t[key] = max(last_event_t[key], abs_t)
                continue

        score.tempos.append(symusic.Tempo(time=0, qpm=bpm))
        score.time_signatures.append(symusic.TimeSignature(time=0, numerator=num, denominator=den))
        for key in sorted(tracks_map.keys(), key=lambda k: (track_roles.get(k, 0), k[0], k[1])):
            tr = tracks_map[key]
            if not tr.notes:
                continue
            if pedal_open.get(key, False):
                rel_t = max(last_event_t.get(key, 0), max(n.time + n.duration for n in tr.notes))
                tr.controls.append(symusic.ControlChange(time=rel_t, number=64, value=0))
            tr.notes.sort(key=lambda n: (n.time, n.pitch))
            tr.pitch_bends.sort(key=lambda pb: pb.time)
            tr.controls.sort(key=lambda cc: (cc.time, cc.number))
            score.tracks.append(tr)
        return score

    def decode_tokens_to_slots(
        self,
        token_ids: Sequence[int],
        base_slots: Optional[Sequence[TrackSlotSpec]] = None,
        target_slot_idx: Optional[int] = None,
        bar_start: int = 0,
        bar_end: Optional[int] = None,
        default_bpm: Optional[float] = None,
        default_time_sig: Optional[str] = None,
        target_ticks_per_beat: int = 480,
    ) -> List[TrackSlotSpec]:
        """Decode tokens into TrackSlotSpecs, supporting Bar-Span FIM splicing and duplicate inst_ids."""
        toks = [self.vocab[i] for i in token_ids if 0 <= i < len(self.vocab)]
        out_tpb = max(1, int(target_ticks_per_beat))
        scale = float(out_tpb) / float(self.tpb)

        # Parse time signature from header or default
        num, den, _ = parse_time_sig(default_time_sig or "4_4")
        for tok in toks:
            if tok == "<FIM_MIDDLE>":
                break
            if tok.startswith("TIMESIG_"):
                ts_part = tok[len("TIMESIG_"):]
                if "_" in ts_part and ts_part != "OTHER":
                    num, den, _ = parse_time_sig(ts_part)
                break

        bar_ticks_q = max(self.tpb, min(MAX_BAR_POS, int(round(num * (4.0 / den) * self.tpb))))
        bar_ticks_out = calc_bar_ticks(num, den, out_tpb)

        # Case 1: Bar-Span / Track FIM non-destructive splice into a single target slot
        if base_slots is not None and target_slot_idx is not None:
            out_slots = copy.deepcopy(list(base_slots))
            target_slot: Optional[TrackSlotSpec] = None
            for s in out_slots:
                if s.slot_idx == target_slot_idx:
                    target_slot = s
                    break
            if target_slot is None:
                raise ValueError(f"target_slot_idx={target_slot_idx} not found in base_slots")

            start_idx = toks.index("<FIM_MIDDLE>") + 1 if "<FIM_MIDDLE>" in toks else 0
            span_start_t = bar_start * bar_ticks_out
            span_end_t = (bar_end + 1) * bar_ticks_out if bar_end is not None else None

            new_notes: List[Dict[str, Any]] = []
            new_bends: List[Dict[str, Any]] = []
            new_pedals: List[Dict[str, Any]] = []

            bar_cursor = -1
            bar_idx = bar_start
            cur_pos = 0
            cur_pitch: Optional[int] = None
            cur_vel = 80
            pedal_open = False
            last_infill_t = span_start_t

            for tok in toks[start_idx:]:
                if tok == "<EOS>":
                    break
                if tok == "BAR":
                    bar_cursor += 1
                    bar_idx = bar_start + bar_cursor
                    cur_pos = 0
                    cur_pitch = None
                    continue
                if bar_end is not None and bar_idx > bar_end:
                    continue
                if bar_cursor < 0:
                    continue
                if tok.startswith(("INST_", "ROLE_")) or tok == "<TRACK_END>":
                    cur_pitch = None
                    continue
                if tok.startswith("POS_"):
                    cur_pos = min(bar_ticks_q - 1, int(tok.split("_")[1]))
                    cur_pitch = None
                    continue
                if tok.startswith(("PITCH_", "DRUM_")):
                    cur_pitch = int(tok.split("_")[1])
                    continue
                if tok.startswith("VEL_"):
                    cur_vel = self._dequantize_velocity(int(tok.split("_")[1]))
                    continue
                if tok.startswith("DUR_") and cur_pitch is not None:
                    d_idx = int(tok.split("_")[1])
                    dur_q = DURATION_TICKS[max(0, min(len(DURATION_TICKS) - 1, d_idx))]
                    start_out = int(round((bar_idx * bar_ticks_q + cur_pos) * scale))
                    dur_out = max(1, int(round(dur_q * scale)))
                    if start_out >= span_start_t and (span_end_t is None or start_out < span_end_t):
                        if span_end_t is not None:
                            dur_out = max(1, min(dur_out, span_end_t - start_out))
                        new_notes.append(
                            {
                                "start_ticks": start_out,
                                "dur_ticks": dur_out,
                                "pitch": cur_pitch,
                                "velocity": cur_vel,
                                "bar": start_out // bar_ticks_out,
                                "pos_ticks": start_out % bar_ticks_out,
                                "source": "INFILL",
                            }
                        )
                        last_infill_t = max(last_infill_t, start_out + dur_out)
                    cur_pitch = None
                    continue
                if tok.startswith("BEND_") and not target_slot.is_drum:
                    b_idx = int(tok.split("_")[1])
                    val = int(round((b_idx / max(1, NUM_BEND_BINS - 1)) * 16383.0 - 8192.0))
                    t_out = int(round((bar_idx * bar_ticks_q + cur_pos) * scale))
                    if t_out >= span_start_t and (span_end_t is None or t_out < span_end_t):
                        new_bends.append({"time_ticks": t_out, "value": val})
                        last_infill_t = max(last_infill_t, t_out)
                    continue
                if tok.startswith("PEDAL_") and not target_slot.is_drum:
                    state = int(tok.split("_")[1])
                    t_out = int(round((bar_idx * bar_ticks_q + cur_pos) * scale))
                    if t_out >= span_start_t and (span_end_t is None or t_out < span_end_t):
                        if state == 1 and not pedal_open:
                            new_pedals.append({"time_ticks": t_out, "value": 127})
                            pedal_open = True
                            last_infill_t = max(last_infill_t, t_out)
                        elif state == 0 and pedal_open:
                            new_pedals.append({"time_ticks": t_out, "value": 0})
                            pedal_open = False
                            last_infill_t = max(last_infill_t, t_out)
                    continue

            if pedal_open:
                close_t = last_infill_t
                if span_end_t is not None:
                    close_t = min(span_end_t - 1, max(span_start_t, last_infill_t))
                new_pedals.append({"time_ticks": close_t, "value": 0})

            def _outside_span(t_val: int) -> bool:
                if t_val < span_start_t:
                    return True
                if span_end_t is not None and t_val >= span_end_t:
                    return True
                return False

            kept_notes = [n for n in target_slot.notes if _outside_span(int(n.get("start_ticks", 0)))]
            kept_bends = [pb for pb in target_slot.pitch_bends if _outside_span(int(pb.get("time_ticks", 0)))]
            kept_pedals = [cc for cc in target_slot.sustain_pedals if _outside_span(int(cc.get("time_ticks", 0)))]

            # Ensure pre-span pedal doesn't remain stuck open if its release fell inside the replaced span
            pre_open = False
            for cc in sorted(kept_pedals, key=lambda c: int(c.get("time_ticks", 0))):
                if int(cc.get("time_ticks", 0)) < span_start_t:
                    pre_open = int(cc.get("value", 0)) >= 64
            if pre_open and not (new_pedals and int(new_pedals[0].get("value", 0)) < 64):
                new_pedals.insert(0, {"time_ticks": span_start_t, "value": 0})

            target_slot.notes = sorted(kept_notes + new_notes, key=lambda n: (int(n["start_ticks"]), int(n["pitch"])))
            target_slot.pitch_bends = sorted(kept_bends + new_bends, key=lambda pb: int(pb["time_ticks"]))
            target_slot.sustain_pedals = sorted(kept_pedals + new_pedals, key=lambda cc: int(cc["time_ticks"]))
            return allocate_slot_channels(out_slots, strict=False)

        # Case 2: Full / multi-slot decode keyed by (inst_id, occ_idx)
        events_by_key: Dict[Tuple[int, int], Dict[str, Any]] = {}
        bar_inst_occ: Dict[int, int] = defaultdict(int)
        pedal_open_map: Dict[Tuple[int, int], bool] = defaultdict(bool)
        last_t_map: Dict[Tuple[int, int], int] = defaultdict(int)

        in_fim_middle = False
        fim_bar_cursor = -1
        bar_idx = -1
        cur_inst = 0
        cur_occ = 0
        cur_role = 0
        cur_pos = 0
        cur_pitch = None
        cur_is_drum = False
        cur_vel = 80

        def _ensure_bucket(iid: int, occ: int, rid: int) -> Dict[str, Any]:
            key = (iid, occ)
            if key not in events_by_key:
                events_by_key[key] = {
                    "inst_id": iid,
                    "occ_idx": occ,
                    "role_id": rid,
                    "is_drum": (iid == 128),
                    "notes": [],
                    "pitch_bends": [],
                    "sustain_pedals": [],
                }
            return events_by_key[key]

        for tok in toks:
            if tok in ("<PAD>", "<BOS>", "<SEP>", "<FIM_PREFIX>", "<FIM_SUFFIX>"):
                continue
            if tok == "<EOS>":
                break
            if tok == "<FIM_MIDDLE>":
                in_fim_middle = True
                fim_bar_cursor = -1
                bar_inst_occ.clear()
                continue
            if tok.startswith(("TEMPO_", "TIMESIG_", "SCALE_", "DENSITY_", "REQ_INST_", "CHORD_")):
                continue
            if tok == "BAR":
                if in_fim_middle:
                    fim_bar_cursor += 1
                    bar_idx = bar_start + fim_bar_cursor
                else:
                    bar_idx += 1
                bar_inst_occ.clear()
                cur_pos = 0
                cur_pitch = None
                continue
            if tok.startswith("INST_"):
                cur_inst = int(tok.split("_")[1])
                cur_occ = bar_inst_occ[cur_inst]
                bar_inst_occ[cur_inst] += 1
                cur_pitch = None
                continue
            if tok.startswith("ROLE_"):
                cur_role = int(tok.split("_")[1])
                continue
            if tok == "<TRACK_END>":
                cur_pitch = None
                continue
            if in_fim_middle and bar_end is not None and bar_idx > bar_end:
                continue
            if tok.startswith("POS_"):
                cur_pos = min(bar_ticks_q - 1, int(tok.split("_")[1]))
                cur_pitch = None
                continue
            if tok.startswith("PITCH_"):
                cur_pitch = int(tok.split("_")[1])
                cur_is_drum = False
                continue
            if tok.startswith("DRUM_"):
                cur_pitch = int(tok.split("_")[1])
                cur_is_drum = True
                continue
            if tok.startswith("VEL_"):
                cur_vel = self._dequantize_velocity(int(tok.split("_")[1]))
                continue
            if tok.startswith("DUR_") and cur_pitch is not None and bar_idx >= 0:
                d_idx = int(tok.split("_")[1])
                dur_q = DURATION_TICKS[max(0, min(len(DURATION_TICKS) - 1, d_idx))]
                st_out = int(round((bar_idx * bar_ticks_q + cur_pos) * scale))
                dur_out = max(1, int(round(dur_q * scale)))
                iid = 128 if cur_is_drum else cur_inst
                occ = cur_occ if iid == cur_inst else 0
                bkt = _ensure_bucket(iid, occ, cur_role)
                bkt["notes"].append(
                    {
                        "start_ticks": st_out,
                        "dur_ticks": dur_out,
                        "pitch": cur_pitch,
                        "velocity": cur_vel,
                        "bar": st_out // bar_ticks_out,
                        "pos_ticks": st_out % bar_ticks_out,
                        "source": "INFILL",
                    }
                )
                last_t_map[(iid, occ)] = max(last_t_map[(iid, occ)], st_out + dur_out)
                cur_pitch = None
                continue
            if tok.startswith("BEND_") and bar_idx >= 0:
                b_idx = int(tok.split("_")[1])
                val = int(round((b_idx / max(1, NUM_BEND_BINS - 1)) * 16383.0 - 8192.0))
                t_out = int(round((bar_idx * bar_ticks_q + cur_pos) * scale))
                bkt = _ensure_bucket(cur_inst, cur_occ, cur_role)
                bkt["pitch_bends"].append({"time_ticks": t_out, "value": val})
                last_t_map[(cur_inst, cur_occ)] = max(last_t_map[(cur_inst, cur_occ)], t_out)
                continue
            if tok.startswith("PEDAL_") and bar_idx >= 0:
                state = int(tok.split("_")[1])
                t_out = int(round((bar_idx * bar_ticks_q + cur_pos) * scale))
                key = (cur_inst, cur_occ)
                bkt = _ensure_bucket(cur_inst, cur_occ, cur_role)
                if state == 1 and not pedal_open_map[key]:
                    bkt["sustain_pedals"].append({"time_ticks": t_out, "value": 127})
                    pedal_open_map[key] = True
                    last_t_map[key] = max(last_t_map[key], t_out)
                elif state == 0 and pedal_open_map[key]:
                    bkt["sustain_pedals"].append({"time_ticks": t_out, "value": 0})
                    pedal_open_map[key] = False
                    last_t_map[key] = max(last_t_map[key], t_out)
                continue

        for key, is_open in pedal_open_map.items():
            if is_open and key in events_by_key:
                bkt = events_by_key[key]
                max_end = max([int(n["start_ticks"]) + int(n["dur_ticks"]) for n in bkt["notes"]] + [0])
                rel_t = max(last_t_map[key], max_end)
                bkt["sustain_pedals"].append({"time_ticks": rel_t, "value": 0})

        if base_slots is not None:
            out_slots = copy.deepcopy(list(base_slots))
            by_inst_slots: Dict[int, List[TrackSlotSpec]] = defaultdict(list)
            for s in out_slots:
                if s.state != "MUTE":
                    by_inst_slots[128 if s.is_drum else s.inst_id].append(s)
            for key, bkt in events_by_key.items():
                iid, occ = key
                cands = by_inst_slots.get(iid, [])
                if occ < len(cands):
                    slot = cands[occ]
                    if slot.state != "LOCK":
                        slot.notes = sorted(bkt["notes"], key=lambda n: (n["start_ticks"], n["pitch"]))
                        slot.pitch_bends = sorted(bkt["pitch_bends"], key=lambda pb: pb["time_ticks"])
                        slot.sustain_pedals = sorted(bkt["sustain_pedals"], key=lambda cc: cc["time_ticks"])
            return allocate_slot_channels(out_slots, strict=False)

        slots_out: List[TrackSlotSpec] = []
        sorted_keys = sorted(
            events_by_key.keys(),
            key=lambda k: (events_by_key[k]["role_id"], k[0], k[1]),
        )
        for idx, key in enumerate(sorted_keys):
            bkt = events_by_key[key]
            if not bkt["notes"]:
                continue
            iid = bkt["inst_id"]
            occ = bkt["occ_idx"]
            is_drum = iid == 128
            suffix = f" #{occ + 1}" if occ > 0 else ""
            slots_out.append(
                TrackSlotSpec(
                    slot_idx=len(slots_out),
                    label=f"{get_instrument_name(iid)}{suffix}",
                    inst_id=iid,
                    role_id=bkt["role_id"],
                    channel_1based=DRUM_CHANNEL if is_drum else MELODIC_CHANNELS[len(slots_out) % len(MELODIC_CHANNELS)],
                    state="INFILL",
                    is_drum=is_drum,
                    notes=sorted(bkt["notes"], key=lambda n: (n["start_ticks"], n["pitch"])),
                    pitch_bends=sorted(bkt["pitch_bends"], key=lambda pb: pb["time_ticks"]),
                    sustain_pedals=sorted(bkt["sustain_pedals"], key=lambda cc: cc["time_ticks"]),
                )
            )
        return allocate_slot_channels(slots_out, strict=False)
