"""Explicit 16-channel MIDI slot routing, SMF import/export via mido, and chord detection."""

from __future__ import annotations

import io
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import mido
import numpy as np
import symusic

from midimaster.chords import (
    add_note_pitch_mass,
    chord_token_to_display,
    combine_chord_evidence,
    estimate_bar_chord,
    estimate_bar_chord_with_confidence,
)
from midimaster.instruments import (
    ROLE_TO_ID,
    get_instrument_name,
    infer_track_role,
    resolve_instrument_id,
    to_gm_playback,
)

MELODIC_CHANNELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16)
DRUM_CHANNEL: int = 10

_VALID_STATES = {"LOCK", "INFILL", "MUTE"}


@dataclass
class TrackSlotSpec:
    """Explicit 16-channel track slot preserving duplicate inst_id tracks."""

    slot_idx: int
    label: str
    inst_id: int
    role_id: int
    channel_1based: int
    state: str = "LOCK"  # "LOCK" | "INFILL" | "MUTE"
    is_drum: bool = False
    notes: List[Dict[str, Any]] = field(default_factory=list)
    pitch_bends: List[Dict[str, Any]] = field(default_factory=list)
    sustain_pedals: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ImportedArrangement:
    """Structured multi-channel arrangement extracted from a MIDI file."""

    bpm: float
    time_sig: str  # e.g. "2_4", "4_4"
    time_sig_num: int
    time_sig_den: int
    ticks_per_beat: int
    total_bars: int
    detected_chords: List[str]
    slots: List[TrackSlotSpec]
    key_sig: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def parse_time_sig(time_sig: str) -> Tuple[int, int, str]:
    """Parse '2_4' or '2/4' into (numerator, denominator, canonical_underscore_str)."""
    raw = (time_sig or "4_4").strip()
    sep = "/" if "/" in raw else ("_" if "_" in raw else "")
    if sep:
        parts = raw.split(sep, 1)
        try:
            num = max(1, int(parts[0]))
            den = max(1, int(parts[1]))
            return num, den, f"{num}_{den}"
        except ValueError:
            pass
    return 4, 4, "4_4"


def calc_bar_ticks(num: int, den: int, ticks_per_beat: int) -> int:
    """Compute exact ticks per bar from time signature and ticks_per_beat."""
    return max(1, int(round(num * (4.0 / max(1, den)) * max(1, ticks_per_beat))))


def _clone_slot(slot: TrackSlotSpec, **overrides: Any) -> TrackSlotSpec:
    state = slot.state if slot.state in _VALID_STATES else "LOCK"
    data = {
        "slot_idx": int(slot.slot_idx),
        "label": str(slot.label),
        "inst_id": int(slot.inst_id),
        "role_id": int(slot.role_id),
        "channel_1based": int(slot.channel_1based),
        "state": state,
        "is_drum": bool(slot.is_drum),
        "notes": [dict(n) for n in slot.notes],
        "pitch_bends": [dict(pb) for pb in slot.pitch_bends],
        "sustain_pedals": [dict(cc) for cc in slot.sustain_pedals],
    }
    data.update(overrides)
    return TrackSlotSpec(**data)


def allocate_slot_channels(
    slots: Sequence[TrackSlotSpec],
    strict: bool = False,
) -> List[TrackSlotSpec]:
    """Assign collision-free Ch 1..16 (Ch 10 reserved exclusively for drums) across slots."""
    drum_role_id = ROLE_TO_ID["DRUMS"]
    out: List[Optional[TrackSlotSpec]] = [None] * len(slots)
    melodic_indices: List[int] = []

    # Separate drums first (forced onto Ch 10)
    for idx, s in enumerate(slots):
        is_drum = bool(s.is_drum or s.inst_id == 128 or s.role_id == drum_role_id)
        if is_drum:
            out[idx] = _clone_slot(
                s,
                is_drum=True,
                inst_id=128,
                role_id=drum_role_id,
                channel_1based=DRUM_CHANNEL,
            )
        else:
            melodic_indices.append(idx)

    # Prioritize active (non-MUTE) slots before MUTE slots so muted slots don't steal channels
    ordered_melodic = sorted(
        melodic_indices,
        key=lambda i: (1 if slots[i].state == "MUTE" else 0, i),
    )

    used_melodic: Set[int] = set()
    assigned_ch: Dict[int, int] = {}

    # Pass 1: preserve valid unclaimed requested channels
    for idx in ordered_melodic:
        req = int(slots[idx].channel_1based)
        if req in MELODIC_CHANNELS and req not in used_melodic:
            used_melodic.add(req)
            assigned_ch[idx] = req

    # Pass 2: assign lowest unused melodic channel to remaining/colliding slots
    overflow_counter = 0
    for idx in ordered_melodic:
        if idx in assigned_ch:
            continue
        free = [ch for ch in MELODIC_CHANNELS if ch not in used_melodic]
        if free:
            ch = free[0]
            used_melodic.add(ch)
            assigned_ch[idx] = ch
        else:
            if strict:
                raise ValueError("More than 15 non-drum slots exceed MIDI 16-channel capacity")
            assigned_ch[idx] = MELODIC_CHANNELS[overflow_counter % len(MELODIC_CHANNELS)]
            overflow_counter += 1

    for idx in melodic_indices:
        out[idx] = _clone_slot(slots[idx], is_drum=False, channel_1based=assigned_ch[idx])

    return [s for s in out if s is not None]


def detect_chords_from_slots(
    slots: Sequence[TrackSlotSpec],
    total_bars: int,
    time_sig: str = "4_4",
    ticks_per_beat: int = 480,
    only_locked: bool = False,
    locked_only: Optional[bool] = None,
    display: bool = False,
    min_chord_confidence: Optional[float] = None,
    exclude_slot_idxs: Optional[Set[int]] = None,
) -> List[str]:
    """Estimate per-bar CHORD_* tokens across [0..total_bars-1] using actual time_sig bar_ticks."""
    n_bars = max(1, int(total_bars))
    num, den, _ = parse_time_sig(time_sig)
    bar_ticks = calc_bar_ticks(num, den, ticks_per_beat)
    use_locked_only = locked_only if locked_only is not None else only_locked
    excluded_slots = exclude_slot_idxs or set()
    drum_role_id = ROLE_TO_ID["DRUMS"]

    role_histograms: Dict[int, Dict[int, np.ndarray]] = {}
    for slot in slots:
        if int(slot.slot_idx) in excluded_slots:
            continue
        if slot.state == "MUTE":
            continue
        if use_locked_only and slot.state != "LOCK":
            continue
        if slot.is_drum or slot.inst_id == 128 or slot.role_id == drum_role_id:
            continue
        role_hist = role_histograms.setdefault(int(slot.role_id), {})
        for note in slot.notes:
            start_t = max(0, int(note.get("start_ticks", 0)))
            pitch = int(note.get("pitch", 60))
            add_note_pitch_mass(
                role_hist, start_t, int(note.get("dur_ticks", 1)), pitch, bar_ticks
            )

    chords: List[str] = []
    for b_idx in range(n_bars):
        bar_pc = combine_chord_evidence(
            role_histograms,
            b_idx,
            role_weights={ROLE_TO_ID["BASS"]: 1.5},
        )
        evidence_roles = sum(
            int(b_idx in histograms and float(histograms[b_idx].sum()) > 0)
            for histograms in role_histograms.values()
        )
        min_evidence = 0.75 if evidence_roles == 1 else 0.35
        if min_chord_confidence is None:
            est = estimate_bar_chord(bar_pc, min_evidence=min_evidence)
        else:
            est, confidence = estimate_bar_chord_with_confidence(bar_pc, min_evidence=min_evidence)
            # One role alone is weak corroboration: a held guitar/bass note can
            # make a sparse bar histogram look like a complete chord.
            role_support = 1.0 if evidence_roles >= 2 else 0.25
            if confidence * role_support < float(min_chord_confidence):
                est = "NONE"
        tok = "CHORD_NONE" if est == "NONE" else f"CHORD_{est}"
        chords.append(chord_token_to_display(tok) if display else tok)
    return chords


def _build_slot_from_raw_events(
    slot_idx: int,
    tr_name: str,
    raw_notes: List[Tuple[int, int, int, int, int]],  # (start_t, dur_t, pitch, vel, ch0)
    raw_bends: List[Tuple[int, int]],
    raw_pedals: List[Tuple[int, int]],
    prog_by_ch: Dict[int, int],
    first_prog: Optional[int],
    bar_ticks: int,
    src_tpb: int,
    out_tpb: int,
) -> TrackSlotSpec:
    ch_counts = Counter(n[4] for n in raw_notes)
    dominant_ch0 = ch_counts.most_common(1)[0][0]
    is_drum = dominant_ch0 == 9
    raw_prog = prog_by_ch.get(dominant_ch0, first_prog if first_prog is not None else 0)
    inst_id = resolve_instrument_id(raw_prog, is_drum, tr_name)

    scale = float(out_tpb) / float(max(1, src_tpb))
    scaled_bar_ticks = max(1, int(round(bar_ticks * scale)))

    notes_out: List[Dict[str, Any]] = []
    pitches: List[int] = []
    onset_counts: Dict[int, int] = defaultdict(int)
    tr_bars: List[int] = []
    onset_quant = max(1, out_tpb // 12)

    for st, dur, pitch, vel, _ in sorted(raw_notes, key=lambda x: (x[0], x[2])):
        st_s = max(0, int(round(st * scale)))
        dur_s = max(1, int(round(dur * scale)))
        b_idx = st_s // scaled_bar_ticks
        pos_t = st_s % scaled_bar_ticks
        notes_out.append(
            {
                "start_ticks": st_s,
                "dur_ticks": dur_s,
                "pitch": int(pitch),
                "velocity": max(1, min(127, int(vel))),
                "bar": int(b_idx),
                "pos_ticks": int(pos_t),
                "source": "LOCK",
            }
        )
        pitches.append(int(pitch))
        onset_counts[st_s // onset_quant] += 1
        tr_bars.append(int(b_idx))

    bends_out = [
        {"time_ticks": max(0, int(round(t * scale))), "value": max(-8192, min(8191, int(val)))}
        for t, val in sorted(raw_bends, key=lambda x: x[0])
    ]
    pedals_out = [
        {"time_ticks": max(0, int(round(t * scale))), "value": max(0, min(127, int(val)))}
        for t, val in sorted(raw_pedals, key=lambda x: x[0])
    ]

    mean_pitch = float(sum(pitches)) / len(pitches)
    poly_ratio = sum(1 for c in onset_counts.values() if c > 1) / max(1, len(onset_counts))
    active_span = max(1, max(tr_bars) - min(tr_bars) + 1)
    notes_per_bar = len(notes_out) / active_span
    role_id = infer_track_role(inst_id, is_drum, mean_pitch, poly_ratio, notes_per_bar, tr_name)
    label = tr_name.strip() or get_instrument_name(inst_id)
    req_ch = DRUM_CHANNEL if is_drum else (dominant_ch0 + 1)

    return TrackSlotSpec(
        slot_idx=slot_idx,
        label=label,
        inst_id=inst_id,
        role_id=role_id,
        channel_1based=req_ch,
        state="LOCK",
        is_drum=is_drum,
        notes=notes_out,
        pitch_bends=bends_out,
        sustain_pedals=pedals_out,
    )


def import_midi_to_slots(
    midi_path_or_bytes: str | Path | bytes,
    target_tpb: Optional[int] = None,
) -> ImportedArrangement:
    """Parse SMF (.mid path or bytes), filter empty tracks, preserve duplicate inst_ids, and route Ch 1..16."""
    if isinstance(midi_path_or_bytes, (bytes, bytearray)):
        mid = mido.MidiFile(file=io.BytesIO(bytes(midi_path_or_bytes)))
    else:
        mid = mido.MidiFile(str(midi_path_or_bytes))

    src_tpb = max(1, int(mid.ticks_per_beat or 480))
    out_tpb = max(1, int(target_tpb)) if target_tpb is not None else src_tpb

    bpm: Optional[float] = None
    num, den = 4, 4
    found_timesig = False
    key_sig: Optional[str] = None

    # First pass for global metadata (tempo, time_sig, key_sig)
    for tr in mid.tracks:
        for msg in tr:
            if msg.is_meta:
                if msg.type == "set_tempo" and bpm is None:
                    bpm = float(mido.tempo2bpm(msg.tempo))
                elif msg.type == "time_signature" and not found_timesig:
                    if msg.numerator > 0 and msg.denominator > 0:
                        num, den = int(msg.numerator), int(msg.denominator)
                        found_timesig = True
                elif msg.type == "key_signature" and key_sig is None:
                    key_sig = str(msg.key)

    if bpm is None:
        bpm = 120.0
    ts_str = f"{num}_{den}"
    src_bar_ticks = calc_bar_ticks(num, den, src_tpb)
    out_bar_ticks = calc_bar_ticks(num, den, out_tpb)

    raw_slots: List[TrackSlotSpec] = []
    skipped_empty_tracks = 0

    for tr in mid.tracks:
        tr_name = ""
        abs_t = 0
        # For Type-0 files, bucket events by channel; for Type-1+, keep single track stream
        bucket_notes: Dict[int, List[Tuple[int, int, int, int, int]]] = defaultdict(list)
        bucket_bends: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        bucket_pedals: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        open_notes: Dict[Tuple[int, int], Deque[Tuple[int, int]]] = defaultdict(deque)
        prog_by_ch: Dict[int, int] = {}
        first_prog: Optional[int] = None

        for msg in tr:
            abs_t += int(msg.time)
            if msg.is_meta:
                if msg.type == "track_name" and not tr_name:
                    tr_name = str(msg.name)
                continue

            ch = int(getattr(msg, "channel", 0))
            bucket_key = ch if mid.type == 0 else 0

            if msg.type == "program_change":
                prog_by_ch[ch] = int(msg.program)
                if first_prog is None:
                    first_prog = int(msg.program)
            elif msg.type == "note_on" and msg.velocity > 0:
                open_notes[(ch, int(msg.note))].append((abs_t, int(msg.velocity)))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                q = open_notes.get((ch, int(msg.note)))
                if q:
                    st_t, vel = q.popleft()
                    dur = max(1, abs_t - st_t)
                    bucket_notes[bucket_key].append((st_t, dur, int(msg.note), vel, ch))
            elif msg.type == "control_change" and msg.control == 64:
                bucket_pedals[bucket_key].append((abs_t, int(msg.value)))
            elif msg.type == "pitchwheel":
                bucket_bends[bucket_key].append((abs_t, int(msg.pitch)))

        # Close any unclosed notes at track end
        for (ch, note_num), q in open_notes.items():
            bucket_key = ch if mid.type == 0 else 0
            while q:
                st_t, vel = q.popleft()
                dur = max(1, max(abs_t, st_t + src_tpb // 2) - st_t)
                bucket_notes[bucket_key].append((st_t, dur, note_num, vel, ch))

        if mid.type == 0:
            active_keys = [k for k in sorted(bucket_notes.keys()) if bucket_notes[k]]
            if not active_keys:
                skipped_empty_tracks += 1
                continue
            for k in active_keys:
                slot = _build_slot_from_raw_events(
                    slot_idx=len(raw_slots),
                    tr_name=tr_name,
                    raw_notes=bucket_notes[k],
                    raw_bends=bucket_bends[k],
                    raw_pedals=bucket_pedals[k],
                    prog_by_ch=prog_by_ch,
                    first_prog=prog_by_ch.get(k, first_prog),
                    bar_ticks=src_bar_ticks,
                    src_tpb=src_tpb,
                    out_tpb=out_tpb,
                )
                raw_slots.append(slot)
        else:
            notes = bucket_notes.get(0, [])
            if not notes:
                skipped_empty_tracks += 1
                continue
            slot = _build_slot_from_raw_events(
                slot_idx=len(raw_slots),
                tr_name=tr_name,
                raw_notes=notes,
                raw_bends=bucket_bends.get(0, []),
                raw_pedals=bucket_pedals.get(0, []),
                prog_by_ch=prog_by_ch,
                first_prog=first_prog,
                bar_ticks=src_bar_ticks,
                src_tpb=src_tpb,
                out_tpb=out_tpb,
            )
            raw_slots.append(slot)

    routed_slots = allocate_slot_channels(raw_slots, strict=False)
    max_end = max([int(n["start_ticks"]) + int(n["dur_ticks"]) for s in routed_slots for n in s.notes] + [0])
    total_bars = max(1, (max_end + out_bar_ticks - 1) // out_bar_ticks)
    detected_chords = detect_chords_from_slots(
        routed_slots,
        total_bars=total_bars,
        time_sig=ts_str,
        ticks_per_beat=out_tpb,
    )

    return ImportedArrangement(
        bpm=float(bpm),
        time_sig=ts_str,
        time_sig_num=num,
        time_sig_den=den,
        ticks_per_beat=out_tpb,
        total_bars=total_bars,
        detected_chords=detected_chords,
        slots=routed_slots,
        key_sig=key_sig,
        metadata={
            "midi_type": int(mid.type),
            "source_tracks": len(mid.tracks),
            "skipped_empty_tracks": skipped_empty_tracks,
        },
    )


def score_to_slots(score: symusic.Score) -> ImportedArrangement:
    """Convert an in-memory symusic.Score into an ImportedArrangement with Ch 1..16 routing."""
    tpb = max(1, int(score.ticks_per_quarter or 480))
    bpm = float(score.tempos[0].qpm) if score.tempos else 120.0
    num, den = 4, 4
    if score.time_signatures:
        ts = score.time_signatures[0]
        if ts.numerator > 0 and ts.denominator > 0:
            num, den = int(ts.numerator), int(ts.denominator)
    ts_str = f"{num}_{den}"
    bar_ticks = calc_bar_ticks(num, den, tpb)

    raw_slots: List[TrackSlotSpec] = []
    for tr_idx, tr in enumerate(score.tracks):
        if not tr.notes:
            continue
        is_drum = bool(tr.is_drum)
        inst_id = resolve_instrument_id(int(tr.program), is_drum, tr.name or "")
        pitches = [int(n.pitch) for n in tr.notes]
        mean_pitch = float(sum(pitches)) / len(pitches)
        onset_quant = max(1, tpb // 12)
        onset_counts: Dict[int, int] = defaultdict(int)
        tr_bars: List[int] = []
        notes_out: List[Dict[str, Any]] = []

        for n in sorted(tr.notes, key=lambda x: (x.time, x.pitch)):
            st = max(0, int(n.time))
            dur = max(1, int(n.duration))
            b_idx = st // bar_ticks
            notes_out.append(
                {
                    "start_ticks": st,
                    "dur_ticks": dur,
                    "pitch": int(n.pitch),
                    "velocity": max(1, min(127, int(n.velocity))),
                    "bar": int(b_idx),
                    "pos_ticks": int(st % bar_ticks),
                    "source": "LOCK",
                }
            )
            onset_counts[st // onset_quant] += 1
            tr_bars.append(int(b_idx))

        poly_ratio = sum(1 for c in onset_counts.values() if c > 1) / max(1, len(onset_counts))
        active_span = max(1, max(tr_bars) - min(tr_bars) + 1)
        notes_per_bar = len(notes_out) / active_span
        role_id = infer_track_role(inst_id, is_drum, mean_pitch, poly_ratio, notes_per_bar, tr.name or "")
        bends_out = [
            {"time_ticks": max(0, int(pb.time)), "value": max(-8192, min(8191, int(pb.value)))}
            for pb in sorted(tr.pitch_bends, key=lambda x: x.time)
        ]
        pedals_out = [
            {"time_ticks": max(0, int(cc.time)), "value": max(0, min(127, int(cc.value)))}
            for cc in sorted(tr.controls, key=lambda x: x.time)
            if cc.number == 64
        ]
        raw_slots.append(
            TrackSlotSpec(
                slot_idx=len(raw_slots),
                label=(tr.name or "").strip() or get_instrument_name(inst_id),
                inst_id=inst_id,
                role_id=role_id,
                channel_1based=DRUM_CHANNEL if is_drum else MELODIC_CHANNELS[min(len(raw_slots), len(MELODIC_CHANNELS) - 1)],
                state="LOCK",
                is_drum=is_drum,
                notes=notes_out,
                pitch_bends=bends_out,
                sustain_pedals=pedals_out,
            )
        )

    routed = allocate_slot_channels(raw_slots, strict=False)
    max_end = max([int(n["start_ticks"]) + int(n["dur_ticks"]) for s in routed for n in s.notes] + [int(score.end()), 0])
    total_bars = max(1, (max_end + bar_ticks - 1) // bar_ticks)
    detected_chords = detect_chords_from_slots(routed, total_bars=total_bars, time_sig=ts_str, ticks_per_beat=tpb)
    return ImportedArrangement(
        bpm=bpm,
        time_sig=ts_str,
        time_sig_num=num,
        time_sig_den=den,
        ticks_per_beat=tpb,
        total_bars=total_bars,
        detected_chords=detected_chords,
        slots=routed,
    )


def export_slots_to_midi_bytes(
    slots: Sequence[TrackSlotSpec],
    bpm: float = 120.0,
    time_sig: str = "4_4",
    ticks_per_beat: int = 480,
    target_slot_idx: Optional[int] = None,
) -> bytes:
    """Export TrackSlotSpecs to SMF Type-1 bytes via mido with exact 0-based channel = channel_1based - 1."""
    num, den, _ = parse_time_sig(time_sig)
    tpb = max(1, int(ticks_per_beat))

    if target_slot_idx is not None:
        selected = [s for s in slots if s.slot_idx == target_slot_idx]
    else:
        selected = [s for s in slots if s.state != "MUTE"]

    routed = allocate_slot_channels(selected, strict=False)

    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(10.0, float(bpm))), time=0))
    conductor.append(
        mido.MetaMessage(
            "time_signature",
            numerator=num,
            denominator=den,
            clocks_per_click=24,
            notated_32nd_notes_per_beat=8,
            time=0,
        )
    )
    conductor.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(conductor)

    for slot in routed:
        tr = mido.MidiTrack()
        ch0 = 9 if slot.is_drum else max(0, min(15, int(slot.channel_1based) - 1))
        gm_prog, is_drum = to_gm_playback(slot.inst_id)
        name = slot.label or get_instrument_name(slot.inst_id)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        tr.append(mido.Message("program_change", channel=ch0, program=(0 if is_drum else gm_prog), time=0))

        events: List[Tuple[int, int, mido.Message]] = []
        for cc in slot.sustain_pedals:
            t = max(0, int(cc.get("time_ticks", 0)))
            val = max(0, min(127, int(cc.get("value", 0))))
            events.append((t, 1, mido.Message("control_change", channel=ch0, control=64, value=val, time=0)))

        for pb in slot.pitch_bends:
            t = max(0, int(pb.get("time_ticks", 0)))
            val = max(-8192, min(8191, int(pb.get("value", 0))))
            events.append((t, 1, mido.Message("pitchwheel", channel=ch0, pitch=val, time=0)))

        for note in slot.notes:
            st = max(0, int(note.get("start_ticks", 0)))
            dur = max(1, int(note.get("dur_ticks", 1)))
            pitch = max(0, min(127, int(note.get("pitch", 60))))
            vel = max(1, min(127, int(note.get("velocity", 80))))
            events.append((st, 2, mido.Message("note_on", channel=ch0, note=pitch, velocity=vel, time=0)))
            events.append((st + dur, 0, mido.Message("note_off", channel=ch0, note=pitch, velocity=0, time=0)))

        events.sort(key=lambda item: (item[0], item[1]))
        prev_t = 0
        for tick, _, msg in events:
            delta = max(0, tick - prev_t)
            prev_t = tick
            tr.append(msg.copy(time=delta))

        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


def slots_to_symusic_score(
    slots: Sequence[TrackSlotSpec],
    bpm: float = 120.0,
    time_sig: str = "4_4",
    ticks_per_beat: int = 480,
    include_muted: bool = False,
) -> symusic.Score:
    """Convert TrackSlotSpecs into a symusic.Score preserving distinct duplicate tracks."""
    num, den, _ = parse_time_sig(time_sig)
    tpb = max(1, int(ticks_per_beat))
    score = symusic.Score(tpb)
    score.tempos.append(symusic.Tempo(time=0, qpm=max(10.0, float(bpm))))
    score.time_signatures.append(symusic.TimeSignature(time=0, numerator=num, denominator=den))

    for slot in slots:
        if not include_muted and slot.state == "MUTE":
            continue
        gm_prog, is_drum = to_gm_playback(slot.inst_id)
        is_drum = bool(is_drum or slot.is_drum)
        tr = symusic.Track(
            name=slot.label or get_instrument_name(slot.inst_id),
            program=(0 if is_drum else gm_prog),
            is_drum=is_drum,
        )
        for n in slot.notes:
            st = max(0, int(n.get("start_ticks", 0)))
            dur = max(1, int(n.get("dur_ticks", 1)))
            pitch = max(0, min(127, int(n.get("pitch", 60))))
            vel = max(1, min(127, int(n.get("velocity", 80))))
            tr.notes.append(symusic.Note(time=st, duration=dur, pitch=pitch, velocity=vel))
        for pb in slot.pitch_bends:
            t = max(0, int(pb.get("time_ticks", 0)))
            val = max(-8192, min(8191, int(pb.get("value", 0))))
            tr.pitch_bends.append(symusic.PitchBend(time=t, value=val))
        for cc in slot.sustain_pedals:
            t = max(0, int(cc.get("time_ticks", 0)))
            val = max(0, min(127, int(cc.get("value", 0))))
            tr.controls.append(symusic.ControlChange(time=t, number=64, value=val))
        tr.notes.sort(key=lambda x: (x.time, x.pitch))
        tr.pitch_bends.sort(key=lambda x: x.time)
        tr.controls.sort(key=lambda x: (x.time, x.number))
        score.tracks.append(tr)
    return score
