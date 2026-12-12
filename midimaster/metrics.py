"""Objective MIDI Evaluation Gate for verifying generated & infilled scores."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import symusic

from midimaster.instruments import ROLE_TO_ID, pitch_range_for_instrument, resolve_instrument_id
from midimaster.routing import DRUM_CHANNEL, MELODIC_CHANNELS, TrackSlotSpec, calc_bar_ticks, parse_time_sig


def _best_scale_adherence(pitch_classes: np.ndarray, scale: str = "PENTATONIC") -> float:
    total = float(pitch_classes.sum())
    if total <= 0:
        return 0.0
    probs = pitch_classes / total
    if scale == "PENTATONIC":
        tmpl = np.array([1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0], dtype=np.float32)
    elif scale == "MINOR":
        tmpl = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float32)
    else:
        tmpl = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.float32)
    return max(float((np.roll(probs, -shift) * tmpl).sum()) for shift in range(12))


def evaluate_slots_quality(
    slots: Sequence[TrackSlotSpec],
    total_bars: Optional[int] = None,
    time_sig: str = "4_4",
    ticks_per_beat: int = 480,
    expected_scale: Optional[str] = None,
) -> Dict[str, object]:
    """Compute objective structural, harmonic, expressive, register, and Ch 1..16 routing metrics for TrackSlotSpecs."""
    num, den, _ = parse_time_sig(time_sig)
    bar_ticks = calc_bar_ticks(num, den, ticks_per_beat)

    active_slots = [s for s in slots if s.state != "MUTE"]
    if total_bars is None:
        max_end = max(
            [int(n.get("start_ticks", 0)) + int(n.get("dur_ticks", 1)) for s in active_slots for n in s.notes] + [0]
        )
        n_bars = max(1, (max_end + bar_ticks - 1) // bar_ticks)
    else:
        n_bars = max(1, int(total_bars))

    drum_role_id = ROLE_TO_ID["DRUMS"]
    seen_melodic_channels: Set[int] = set()
    valid_melodic = set(MELODIC_CHANNELS)
    channel_collisions = 0
    for s in active_slots:
        is_drum = bool(s.is_drum or s.inst_id == 128 or s.role_id == drum_role_id)
        if is_drum:
            if int(s.channel_1based) != DRUM_CHANNEL:
                channel_collisions += 1
        else:
            ch = int(s.channel_1based)
            if ch not in valid_melodic or ch in seen_melodic_channels:
                channel_collisions += 1
            else:
                seen_melodic_channels.add(ch)

    stuck_pedals = 0
    register_violations = 0
    overlap_notes = 0
    duplicate_notes = 0
    all_vels: List[int] = []
    mel_vels: List[int] = []
    pc_hist = np.zeros(12, dtype=np.float32)
    bar_has_note = [False] * n_bars
    total_notes = 0
    active_note_tracks = 0

    for s in active_slots:
        if not s.notes:
            continue
        active_note_tracks += 1
        is_drum = bool(s.is_drum or s.inst_id == 128 or s.role_id == drum_role_id)
        lo, hi = pitch_range_for_instrument(128 if is_drum else int(s.inst_id))

        pedal_down = False
        for cc in sorted(s.sustain_pedals, key=lambda c: int(c.get("time_ticks", 0))):
            pedal_down = int(cc.get("value", 0)) >= 64
        if pedal_down:
            stuck_pedals += 1

        last_end_by_pitch: Dict[int, int] = {}
        seen_onsets = set()
        for n in sorted(s.notes, key=lambda x: (int(x.get("start_ticks", 0)), int(x.get("pitch", 60)))):
            st = int(n.get("start_ticks", 0))
            dur = max(1, int(n.get("dur_ticks", 1)))
            pitch = int(n.get("pitch", 60))
            vel = int(n.get("velocity", 80))

            total_notes += 1
            all_vels.append(vel)
            b_idx = min(n_bars - 1, max(0, st // bar_ticks))
            bar_has_note[b_idx] = True

            if not is_drum:
                mel_vels.append(vel)
                pc_hist[pitch % 12] += 1.0
                if pitch < lo or pitch > hi:
                    register_violations += 1

            key = (st, pitch)
            if key in seen_onsets:
                duplicate_notes += 1
            seen_onsets.add(key)

            prev_end = last_end_by_pitch.get(pitch, -1)
            if st < prev_end:
                overlap_notes += 1
            last_end_by_pitch[pitch] = max(prev_end, st + dur)

    empty_bars = sum(1 for has in bar_has_note if not has)
    scale_adherence = _best_scale_adherence(pc_hist, expected_scale or "MAJOR") if pc_hist.sum() > 0 else 0.0
    unique_vels = len(set(all_vels))
    mel_unique_vels = len(set(mel_vels))

    passed = (
        total_notes >= 16
        and channel_collisions == 0
        and stuck_pedals == 0
        and register_violations == 0
        and duplicate_notes == 0
        and (expected_scale is None or scale_adherence >= 0.85)
    )

    return {
        "total_tracks": active_note_tracks,
        "total_notes": total_notes,
        "total_bars": n_bars,
        "empty_bars": empty_bars,
        "channel_collisions": channel_collisions,
        "stuck_pedals": stuck_pedals,
        "register_violations": register_violations,
        "overlap_notes": overlap_notes,
        "duplicate_notes": duplicate_notes,
        "unique_velocities": unique_vels,
        "melodic_unique_velocities": mel_unique_vels,
        "scale_adherence": round(scale_adherence, 4),
        "passed_gate": passed,
    }


def evaluate_midi_quality(
    score_or_path: symusic.Score | Sequence[TrackSlotSpec] | str | Path,
    expected_scale: Optional[str] = None,
    time_sig: Optional[str] = None,
    ticks_per_beat: int = 480,
) -> Dict[str, object]:
    """Compute objective structural, harmonic, expressive, and register metrics for a MIDI file or slots."""
    if isinstance(score_or_path, (list, tuple)) and (
        not score_or_path or isinstance(score_or_path[0], TrackSlotSpec)
    ):
        return evaluate_slots_quality(
            score_or_path,
            time_sig=time_sig or "4_4",
            ticks_per_beat=ticks_per_beat,
            expected_scale=expected_scale,
        )

    if isinstance(score_or_path, (str, Path)):
        score = symusic.Score.from_file(str(score_or_path))
    else:
        score = score_or_path

    tpq = max(1, int(score.ticks_per_quarter))
    if time_sig is not None:
        num, den, _ = parse_time_sig(time_sig)
    elif score.time_signatures and score.time_signatures[0].numerator > 0 and score.time_signatures[0].denominator > 0:
        num = int(score.time_signatures[0].numerator)
        den = int(score.time_signatures[0].denominator)
    else:
        num, den = 4, 4

    bar_ticks = calc_bar_ticks(num, den, tpq)
    total_bars = max(1, (int(score.end()) + bar_ticks - 1) // bar_ticks)

    non_drum_tracks = sum(1 for tr in score.tracks if not tr.is_drum and tr.notes)
    channel_collisions = max(0, non_drum_tracks - 15)

    stuck_pedals = 0
    register_violations = 0
    overlap_notes = 0
    duplicate_notes = 0
    all_vels: List[int] = []
    mel_vels: List[int] = []
    pc_hist = np.zeros(12, dtype=np.float32)
    bar_has_note = [False] * total_bars
    total_notes = 0

    for tr in score.tracks:
        if not tr.notes:
            continue
        inst_id = resolve_instrument_id(int(tr.program), bool(tr.is_drum), tr.name or "")
        lo, hi = pitch_range_for_instrument(inst_id)

        # Pedal parity check
        pedal_down = False
        for cc in sorted(tr.controls, key=lambda c: c.time):
            if cc.number == 64:
                pedal_down = cc.value >= 64
        if pedal_down:
            stuck_pedals += 1

        # Note metrics
        last_end_by_pitch: Dict[int, int] = {}
        seen_onsets = set()
        for n in sorted(tr.notes, key=lambda x: (x.time, x.pitch)):
            total_notes += 1
            all_vels.append(int(n.velocity))
            b_idx = min(total_bars - 1, int(n.time // bar_ticks))
            bar_has_note[b_idx] = True

            if not tr.is_drum:
                mel_vels.append(int(n.velocity))
                pc_hist[int(n.pitch) % 12] += 1.0
                if n.pitch < lo or n.pitch > hi:
                    register_violations += 1

            key = (int(n.time), int(n.pitch))
            if key in seen_onsets:
                duplicate_notes += 1
            seen_onsets.add(key)

            prev_end = last_end_by_pitch.get(int(n.pitch), -1)
            if n.time < prev_end:
                overlap_notes += 1
            last_end_by_pitch[int(n.pitch)] = max(prev_end, int(n.time + n.duration))

    empty_bars = sum(1 for has in bar_has_note if not has)
    scale_adherence = _best_scale_adherence(pc_hist, expected_scale or "MAJOR") if pc_hist.sum() > 0 else 0.0
    unique_vels = len(set(all_vels))
    mel_unique_vels = len(set(mel_vels))

    passed = (
        total_notes >= 16
        and channel_collisions == 0
        and stuck_pedals == 0
        and register_violations == 0
        and duplicate_notes == 0
        and (expected_scale is None or scale_adherence >= 0.85)
    )

    return {
        "total_tracks": len([t for t in score.tracks if t.notes]),
        "total_notes": total_notes,
        "total_bars": total_bars,
        "empty_bars": empty_bars,
        "channel_collisions": channel_collisions,
        "stuck_pedals": stuck_pedals,
        "register_violations": register_violations,
        "overlap_notes": overlap_notes,
        "duplicate_notes": duplicate_notes,
        "unique_velocities": unique_vels,
        "melodic_unique_velocities": mel_unique_vels,
        "scale_adherence": round(scale_adherence, 4),
        "passed_gate": passed,
    }
