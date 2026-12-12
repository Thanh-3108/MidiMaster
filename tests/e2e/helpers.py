"""Shared opaque-box E2E helpers for Midi Master (pure stdlib + mido).

Top-level imports are intentionally restricted to Python stdlib and `mido` so
that pytest collection and infrastructure utilities never fail or stall when
optional runtime components (`fastapi`, `uvicorn`, `httpx`, `websockets`,
`sidecar`, `plugin`, `torch`, `symusic`, `midimaster.routing`) are absent.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Deque, Dict, List, NoReturn, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.parse
import urllib.request
import uuid

import mido

# ---------------------------------------------------------------------------
# Canonical Paths & Specification Constants
# ---------------------------------------------------------------------------

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PYTHON_EXE: Path = Path(r"D:\MidiMaster_Env\Scripts\python.exe")
CONFIG_PATH: Path = REPO_ROOT / "configs" / "default.yaml"
BUILD_ROOT: Path = Path(os.environ.get("MIDIMASTER_BUILD_ROOT", r"D:\MidiMaster_Build"))
VST3_USER_BUNDLE_PATH: Path = (
    Path(os.environ.get("LOCALAPPDATA", ""))
    / "Programs"
    / "Common"
    / "VST3"
    / "MidiMaster.vst3"
)
UNTITLED_SCORE_PATH: Path = Path(
    r"C:/Users/LENOVO/.gemini/antigravity/brain/ab13f631-8aaf-4f8c-bec5-b06b241c3e1c/"
    r".user_uploaded/media_1796884671096_b170ccf3.mid"
)
SIDECAR_DEFAULT_PORT: int = 8765

TRACK_ROLES_EXPECTED: List[str] = [
    "MELODY_LEAD",
    "COUNTER_ARP",
    "HARMONY_PAD",
    "ACCOMPANIMENT",
    "ENSEMBLE_INNER",
    "BASS",
    "DRUMS",
]

ENSEMBLE_PRESETS_EXPECTED: List[str] = [
    "Image Ensemble 13-Track",
    "East-West Cinematic",
    "Chinese Folk Quintet",
    "Modern C-Pop Ballad",
]

UI_SPEC_CONSTANTS: Dict[str, Any] = {
    "width": 1120,
    "height": 720,
    "zones": {
        "top_header": (1120, 56),
        "chord_mask_ruler": (1120, 68),
        "arrangement_matrix_and_roll": (1120, 508),
        "bottom_dock": (1120, 88),
    },
    "zone3_split": {
        "track_header_width": 290,
        "piano_roll_width": 830,
    },
    "colors": {
        "lock": "#2DD4BF",
        "infill": "#F59E0B",
        "expression": "#A78BFA",
    },
    "bars_options": [4, 8, 16, 32],
    "modes": ["New Arrangement", "FIM Infill"],
    "track_states": ["LOCK", "INFILL", "MUTE"],
    "roles": list(TRACK_ROLES_EXPECTED),
    "presets": list(ENSEMBLE_PRESETS_EXPECTED),
    "instrument_count": 140,
    "max_channels": 16,
    "drum_channel": 10,
}

UNTITLED_SCORE_TRUTH: Dict[str, Any] = {
    "smf_type": 1,
    "ticks_per_beat": 480,
    "num_tracks": 13,
    "non_empty_track_count": 12,
    "empty_track_count": 1,
    "empty_track_indices": [7],
    "empty_track_names": ["Women"],
    "total_notes": 1774,
    "primary_bpm": 80.0,
    "primary_time_sig": (2, 4),
    "bar_ticks": 960.0,
    "total_bars": 116,
    "total_cc64": 0,
    "total_cc2": 1517,
    "total_pitch_bends": 0,
    "has_ch10_drums": False,
    "colliding_note_channels": {7: [5, 6], 11: [1, 2], 12: [8, 10]},
    "note_channel_collisions": 3,
}


def get_python_exe() -> Path:
    """Prefer the repo-local runtime; use the legacy environment only as fallback."""
    local_python = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if local_python.is_file():
        return local_python
    if PYTHON_EXE.exists():
        return PYTHON_EXE
    return Path(sys.executable)


def _fail(message: str) -> NoReturn:
    """Trigger pytest.fail inside pytest runs, or raise RuntimeError standalone."""
    try:
        import pytest  # lazy import so helpers.py has zero pytest dependency at top level
    except ImportError:
        raise RuntimeError(message)
    pytest.fail(message)


# ---------------------------------------------------------------------------
# Pure-mido Synthetic SMF Builder & Inspector
# ---------------------------------------------------------------------------

def _resolve_track_channel(
    spec: Dict[str, Any],
    next_non_drum_pool: List[int],
    used_non_drum: set[int],
) -> Tuple[int, int, bool]:
    """Return (ch_1based, ch_0based, is_drum) with strict 1..16 / 0..15 validation."""
    explicit_is_drum = bool(spec.get("is_drum", False))

    if "channel_0based" in spec and spec["channel_0based"] is not None:
        ch0 = int(spec["channel_0based"])
        if not (0 <= ch0 <= 15):
            raise ValueError(f"channel_0based must be in 0..15, got {ch0}")
        ch1 = ch0 + 1
        if "channel" in spec and spec["channel"] is not None:
            given_ch1 = int(spec["channel"])
            if given_ch1 != ch1:
                raise ValueError(
                    f"Conflicting channel ({given_ch1}) and channel_0based ({ch0})"
                )
        return ch1, ch0, explicit_is_drum or (ch1 == 10)

    if "channel" in spec and spec["channel"] is not None:
        ch1 = int(spec["channel"])
        if not (1 <= ch1 <= 16):
            raise ValueError(f"channel must be 1-based in 1..16, got {ch1}")
        ch0 = ch1 - 1
        return ch1, ch0, explicit_is_drum or (ch1 == 10)

    if explicit_is_drum:
        return 10, 9, True

    for candidate in next_non_drum_pool:
        if candidate not in used_non_drum:
            used_non_drum.add(candidate)
            return candidate, candidate - 1, False

    # Fallback cyclically if > 15 non-drum tracks are created without explicit channels
    fallback = next_non_drum_pool[len(used_non_drum) % len(next_non_drum_pool)]
    return fallback, fallback - 1, False


def build_synthetic_midi_bytes(
    tracks_spec: Sequence[Dict[str, Any]],
    bpm: float = 120.0,
    time_sig: Tuple[int, int] = (4, 4),
    tpq: int = 480,
    bars: int = 8,
) -> bytes:
    """Build a standard MIDI File (Type 1) purely with `mido`.

    Emits Track 0 ("Meta") containing `set_tempo` and `time_signature` at tick 0,
    plus one track per entry in `tracks_spec`.
    """
    if tpq <= 0:
        raise ValueError(f"tpq must be positive, got {tpq}")
    if bpm <= 0:
        raise ValueError(f"bpm must be positive, got {bpm}")
    ts_num, ts_den = int(time_sig[0]), int(time_sig[1])
    if ts_num <= 0 or ts_den <= 0 or (ts_den & (ts_den - 1)) != 0:
        raise ValueError(f"Invalid time signature {time_sig}; denominator must be power of 2")

    mid = mido.MidiFile(type=1, ticks_per_beat=int(tpq))

    meta_track = mido.MidiTrack()
    meta_track.append(mido.MetaMessage("track_name", name="Meta", time=0))
    meta_track.append(mido.MetaMessage("set_tempo", tempo=int(round(mido.bpm2tempo(bpm))), time=0))
    meta_track.append(
        mido.MetaMessage(
            "time_signature",
            numerator=ts_num,
            denominator=ts_den,
            clocks_per_click=24,
            notated_32nd_notes_per_beat=8,
            time=0,
        )
    )
    mid.tracks.append(meta_track)

    bar_ticks = max(1, int(round(tpq * 4 * ts_num / ts_den)))
    beat_ticks = max(1, int(round(tpq * 4 / ts_den)))
    non_drum_pool = [c for c in range(1, 17) if c != 10]
    used_non_drum: set[int] = set()

    # Reserve explicitly requested non-drum channels first so auto-assigned tracks avoid them
    for spec in tracks_spec:
        if spec.get("channel") is not None:
            c1 = int(spec["channel"])
            if 1 <= c1 <= 16 and c1 != 10:
                used_non_drum.add(c1)
        elif spec.get("channel_0based") is not None:
            c0 = int(spec["channel_0based"])
            if 0 <= c0 <= 15 and c0 != 9:
                used_non_drum.add(c0 + 1)

    for idx, spec in enumerate(tracks_spec):
        track_name = str(spec.get("name", f"Track {idx}"))
        _ch1, ch0, is_drum = _resolve_track_channel(spec, non_drum_pool, used_non_drum)

        program = int(spec.get("program", 0))
        if not (0 <= program <= 127):
            raise ValueError(f"program must be in 0..127, got {program}")

        skip_program_change = bool(spec.get("skip_program_change", False))
        is_empty = bool(spec.get("empty", False))

        # (abs_tick, order, seq, msg)
        # order: 0=track_name, 1=program_change, 2=cc/pitchwheel, 3=note_off, 4=note_on
        events: List[Tuple[int, int, int, mido.Message | mido.MetaMessage]] = []
        seq = 0

        def _add_ev(abs_tick: int, order: int, msg: Any) -> None:
            nonlocal seq
            if abs_tick < 0:
                raise ValueError(f"Negative tick {abs_tick} in track '{track_name}'")
            events.append((int(abs_tick), order, seq, msg))
            seq += 1

        _add_ev(0, 0, mido.MetaMessage("track_name", name=track_name, time=0))
        if not skip_program_change:
            _add_ev(0, 1, mido.Message("program_change", channel=ch0, program=program, time=0))

        # Controls
        for ctrl in spec.get("controls") or []:
            tick_c, cc_num, val = int(ctrl[0]), int(ctrl[1]), int(ctrl[2])
            if not (0 <= cc_num <= 127 and 0 <= val <= 127):
                raise ValueError(f"Invalid control_change ({cc_num}, {val})")
            _add_ev(
                tick_c,
                2,
                mido.Message("control_change", channel=ch0, control=cc_num, value=val, time=0),
            )

        # Sustain pedal CC64
        for sustain in spec.get("cc64") or []:
            tick_s, val_s = int(sustain[0]), int(sustain[1])
            if not (0 <= val_s <= 127):
                raise ValueError(f"Invalid CC64 value {val_s}")
            _add_ev(
                tick_s,
                2,
                mido.Message("control_change", channel=ch0, control=64, value=val_s, time=0),
            )

        # Pitch bends (-8192..8191)
        for pb in spec.get("pitch_bends") or []:
            if isinstance(pb, dict):
                tick_pb = int(pb["tick"])
                val_pb = int(pb.get("value", pb.get("pitch", 0)))
            else:
                tick_pb, val_pb = int(pb[0]), int(pb[1])
            if not (-8192 <= val_pb <= 8191):
                raise ValueError(f"pitchwheel value must be in -8192..8191, got {val_pb}")
            _add_ev(
                tick_pb,
                2,
                mido.Message("pitchwheel", channel=ch0, pitch=val_pb, time=0),
            )

        # Notes
        if not is_empty:
            raw_notes = spec.get("notes")
            resolved_notes: List[Tuple[int, int, int, int]] = []
            if raw_notes is None:
                active_bars = spec.get("active_bars", range(max(0, int(bars))))
                default_pitches = [36, 38, 42, 38] if is_drum else [60, 64, 67, 72]
                pitches = list(spec.get("pitches", default_pitches)) or default_pitches
                vel = int(spec.get("velocity", 90))
                dur_tick = int(spec.get("note_duration_ticks", max(1, beat_ticks // 2)))
                for b in active_bars:
                    b_int = int(b)
                    for beat_idx in range(ts_num):
                        start_t = b_int * bar_ticks + beat_idx * beat_ticks
                        p = int(pitches[(b_int * ts_num + beat_idx) % len(pitches)])
                        resolved_notes.append((start_t, dur_tick, p, vel))
            else:
                for n in raw_notes:
                    if isinstance(n, dict):
                        st = int(n["start_tick"])
                        dur = int(n.get("duration_tick", n.get("dur_tick", n.get("duration", 240))))
                        p = int(n["pitch"])
                        v = int(n.get("velocity", 90))
                    elif len(n) == 4:
                        st, dur, p, v = int(n[0]), int(n[1]), int(n[2]), int(n[3])
                    elif len(n) == 5:
                        bar_i, beat_off, dur_beats, p, v = (
                            int(n[0]),
                            float(n[1]),
                            float(n[2]),
                            int(n[3]),
                            int(n[4]),
                        )
                        st = int(round(bar_i * bar_ticks + beat_off * beat_ticks))
                        dur = max(1, int(round(dur_beats * beat_ticks)))
                    else:
                        raise ValueError(f"Unsupported note spec format: {n!r}")
                    resolved_notes.append((st, dur, p, v))

            for st, dur, p, v in resolved_notes:
                if dur < 1:
                    raise ValueError(f"Note duration must be >= 1 tick, got {dur}")
                if not (0 <= p <= 127):
                    raise ValueError(f"MIDI pitch must be in 0..127, got {p}")
                if not (1 <= v <= 127):
                    raise ValueError(f"MIDI note_on velocity must be in 1..127, got {v}")
                _add_ev(st, 4, mido.Message("note_on", channel=ch0, note=p, velocity=v, time=0))
                _add_ev(st + dur, 3, mido.Message("note_off", channel=ch0, note=p, velocity=0, time=0))

        events.sort(key=lambda item: (item[0], item[1], item[2]))
        trk = mido.MidiTrack()
        prev_tick = 0
        for abs_tick, _order, _seq, msg in events:
            delta = abs_tick - prev_tick
            prev_tick = abs_tick
            trk.append(msg.copy(time=delta))
        mid.tracks.append(trk)

    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


def inspect_midi_bytes(midi_bytes: bytes) -> Dict[str, Any]:
    """Parse SMF bytes via `mido` and return comprehensive per-track and global stats."""
    mid = mido.MidiFile(file=io.BytesIO(midi_bytes))
    tpq = int(mid.ticks_per_beat)

    tempos: List[Tuple[int, float]] = []
    time_signatures: List[Tuple[int, int, int]] = []
    tracks_summary: List[Dict[str, Any]] = []

    max_tick = 0
    max_note_tick = 0
    total_notes = 0
    total_cc64 = 0
    total_cc2 = 0
    total_pitch_bends = 0

    note_channels_global: set[int] = set()
    all_channels_global: set[int] = set()
    note_ch_to_tracks: Dict[int, List[int]] = {}
    raw_ch_to_tracks: Dict[int, List[int]] = {}

    for tr_idx, tr in enumerate(mid.tracks):
        abs_tick = 0
        name = ""
        note_count = 0
        note_off_count = 0
        note_chs_0: set[int] = set()
        all_chs_0: set[int] = set()
        programs: Dict[int, int] = {}
        cc64_count = 0
        cc2_count = 0
        pitch_bend_count = 0
        min_pitch: Optional[int] = None
        max_pitch: Optional[int] = None
        first_note_tick: Optional[int] = None
        last_note_tick: Optional[int] = None
        last_cc64_by_ch: Dict[int, int] = {}

        for msg in tr:
            abs_tick += int(msg.time)
            if abs_tick > max_tick:
                max_tick = abs_tick

            if msg.is_meta:
                if msg.type == "track_name" and not name:
                    name = str(msg.name)
                elif msg.type == "set_tempo":
                    tempos.append((abs_tick, float(mido.tempo2bpm(msg.tempo))))
                elif msg.type == "time_signature":
                    time_signatures.append((abs_tick, int(msg.numerator), int(msg.denominator)))
                continue

            if hasattr(msg, "channel"):
                ch0 = int(msg.channel)
                all_chs_0.add(ch0)
                all_channels_global.add(ch0 + 1)

                if msg.type == "note_on" and int(msg.velocity) > 0:
                    note_count += 1
                    total_notes += 1
                    note_chs_0.add(ch0)
                    note_channels_global.add(ch0 + 1)
                    pitch = int(msg.note)
                    min_pitch = pitch if min_pitch is None else min(min_pitch, pitch)
                    max_pitch = pitch if max_pitch is None else max(max_pitch, pitch)
                    if first_note_tick is None or abs_tick < first_note_tick:
                        first_note_tick = abs_tick
                    if last_note_tick is None or abs_tick > last_note_tick:
                        last_note_tick = abs_tick
                    if abs_tick > max_note_tick:
                        max_note_tick = abs_tick
                elif msg.type == "note_off" or (msg.type == "note_on" and int(msg.velocity) == 0):
                    note_off_count += 1
                    if last_note_tick is None or abs_tick > last_note_tick:
                        last_note_tick = abs_tick
                    if abs_tick > max_note_tick:
                        max_note_tick = abs_tick
                elif msg.type == "program_change":
                    programs[ch0 + 1] = int(msg.program)
                elif msg.type == "control_change":
                    ctrl_num = int(msg.control)
                    ctrl_val = int(msg.value)
                    if ctrl_num == 64:
                        cc64_count += 1
                        total_cc64 += 1
                        last_cc64_by_ch[ch0] = ctrl_val
                    elif ctrl_num == 2:
                        cc2_count += 1
                        total_cc2 += 1
                elif msg.type == "pitchwheel":
                    pitch_bend_count += 1
                    total_pitch_bends += 1

        note_chs_0_sorted = sorted(note_chs_0)
        all_chs_0_sorted = sorted(all_chs_0)
        note_chs_1_sorted = [c + 1 for c in note_chs_0_sorted]
        all_chs_1_sorted = [c + 1 for c in all_chs_0_sorted]
        stuck_cc64 = any(val >= 64 for val in last_cc64_by_ch.values())
        is_empty = note_count == 0

        for ch1 in note_chs_1_sorted:
            note_ch_to_tracks.setdefault(ch1, []).append(tr_idx)
        for ch1 in all_chs_1_sorted:
            raw_ch_to_tracks.setdefault(ch1, []).append(tr_idx)

        tracks_summary.append(
            {
                "track_idx": tr_idx,
                "name": name,
                "note_count": note_count,
                "note_off_count": note_off_count,
                "note_channels_1based": note_chs_1_sorted,
                "all_channels_1based": all_chs_1_sorted,
                "note_channels_0based": note_chs_0_sorted,
                "all_channels_0based": all_chs_0_sorted,
                "programs": programs,
                "cc64_count": cc64_count,
                "cc2_count": cc2_count,
                "pitch_bend_count": pitch_bend_count,
                "has_drum_ch10": 10 in note_chs_1_sorted,
                "min_pitch": min_pitch,
                "max_pitch": max_pitch,
                "first_note_tick": first_note_tick,
                "last_note_tick": last_note_tick,
                "end_tick": abs_tick,
                "stuck_cc64": stuck_cc64,
                "is_empty": is_empty,
            }
        )

    tempos.sort(key=lambda item: item[0])
    time_signatures.sort(key=lambda item: item[0])

    primary_bpm = tempos[0][1] if tempos else 120.0
    primary_time_sig = (time_signatures[0][1], time_signatures[0][2]) if time_signatures else (4, 4)
    bar_ticks = float(tpq) * 4.0 * float(primary_time_sig[0]) / float(primary_time_sig[1])

    total_bars = int(math.ceil(max_note_tick / bar_ticks)) if max_note_tick > 0 else 0
    total_bars_with_meta = int(math.ceil(max_tick / bar_ticks)) if max_tick > 0 else 0

    non_empty_track_count = sum(1 for t in tracks_summary if not t["is_empty"])
    empty_track_count = len(tracks_summary) - non_empty_track_count

    colliding_note_channels = {
        ch1: idxs for ch1, idxs in sorted(note_ch_to_tracks.items()) if len(idxs) > 1
    }
    colliding_non_drum_note_channels = {
        ch1: idxs for ch1, idxs in colliding_note_channels.items() if ch1 != 10
    }
    note_channel_collisions = sum(
        len(idxs) - 1 for idxs in colliding_non_drum_note_channels.values()
    )

    colliding_raw_channels = {
        ch1: idxs for ch1, idxs in sorted(raw_ch_to_tracks.items()) if len(idxs) > 1
    }
    raw_channel_collisions = sum(
        len(idxs) - 1 for ch1, idxs in colliding_raw_channels.items() if ch1 != 10
    )

    stuck_pedal_tracks = sum(1 for t in tracks_summary if t["stuck_cc64"])

    return {
        "smf_type": int(mid.type),
        "ticks_per_beat": tpq,
        "tempos": tempos,
        "primary_bpm": primary_bpm,
        "time_signatures": time_signatures,
        "primary_time_sig": primary_time_sig,
        "bar_ticks": bar_ticks,
        "num_tracks": len(tracks_summary),
        "non_empty_track_count": non_empty_track_count,
        "empty_track_count": empty_track_count,
        "total_notes": total_notes,
        "max_note_tick": max_note_tick,
        "max_tick": max_tick,
        "total_bars": total_bars,
        "total_bars_with_meta": total_bars_with_meta,
        "note_channels_used": sorted(note_channels_global),
        "all_channels_used": sorted(all_channels_global),
        "has_ch10_drums": 10 in note_channels_global,
        "colliding_note_channels": colliding_note_channels,
        "colliding_non_drum_note_channels": colliding_non_drum_note_channels,
        "note_channel_collisions": note_channel_collisions,
        "colliding_raw_channels": colliding_raw_channels,
        "raw_channel_collisions": raw_channel_collisions,
        "total_cc64": total_cc64,
        "total_cc2": total_cc2,
        "total_pitch_bends": total_pitch_bends,
        "stuck_pedal_tracks": stuck_pedal_tracks,
        "tracks": tracks_summary,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib HTTP, Multipart & RFC 6455 WebSocket Helpers
# ---------------------------------------------------------------------------

def find_free_port() -> int:
    """Bind an ephemeral localhost TCP port and return the assigned port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


@dataclass
class HttpResponse:
    """Minimal HTTP response container."""

    status_code: int
    headers: Dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)


def http_request(
    method: str,
    url: str,
    json_body: Any = None,
    data: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
) -> HttpResponse:
    """Perform an HTTP request using urllib, capturing 4xx/5xx into HttpResponse."""
    req_headers: Dict[str, str] = dict(headers or {})
    payload_bytes: Optional[bytes] = data
    if json_body is not None:
        if data is not None:
            raise ValueError("Provide either json_body or data, not both")
        payload_bytes = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req_headers.setdefault("Accept", "application/json, */*")

    req = urllib.request.Request(
        url=url,
        data=payload_bytes,
        headers=req_headers,
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return HttpResponse(
                status_code=int(resp.status),
                headers=resp_headers,
                body=resp.read(),
            )
    except urllib.error.HTTPError as err:
        resp_headers = {k.lower(): v for k, v in (err.headers.items() if err.headers else [])}
        return HttpResponse(
            status_code=int(err.code),
            headers=resp_headers,
            body=err.read(),
        )


def http_get_json(url: str, timeout: float = 30.0) -> Tuple[int, Any]:
    """Perform HTTP GET and return (status_code, decoded_json_or_text)."""
    resp = http_request("GET", url, timeout=timeout)
    if not resp.body:
        return resp.status_code, None
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, resp.text


def http_post_json(url: str, payload: Any, timeout: float = 60.0) -> HttpResponse:
    """Perform HTTP POST with a JSON payload."""
    return http_request("POST", url, json_body=payload, timeout=timeout)


def http_post_multipart(
    url: str,
    field_name: str,
    filename: str,
    content: bytes,
    content_type: str = "audio/midi",
    extra_fields: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
) -> HttpResponse:
    """Perform an RFC 7578 multipart/form-data POST using stdlib only."""
    boundary = f"----MidiMasterBoundary{uuid.uuid4().hex}"
    chunks: List[bytes] = []

    if extra_fields:
        for k, v in extra_fields.items():
            chunks.append(f"--{boundary}\r\n".encode("ascii"))
            chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
            chunks.append(str(v).encode("utf-8"))
            chunks.append(b"\r\n")

    chunks.append(f"--{boundary}\r\n".encode("ascii"))
    chunks.append(
        (
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
    )
    chunks.append(content)
    chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))

    body = b"".join(chunks)
    return http_request(
        "POST",
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        timeout=timeout,
    )


class StdlibWebSocketClient:
    """Minimal RFC 6455 WebSocket client over TCP sockets using Python stdlib only."""

    _GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self.url = url
        self.timeout = float(timeout)
        self._sock: Optional[socket.socket] = None
        self._buf = bytearray()
        self._closed = False

    def __enter__(self) -> "StdlibWebSocketClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> None:
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme != "ws":
            raise ValueError(f"Only ws:// URLs are supported, got {self.url!r}")
        host = parsed.hostname or "127.0.0.1"
        port = int(parsed.port or 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        sock = socket.create_connection((host, port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        self._sock = sock

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_header = f"{host}:{port}" if parsed.port else host
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ).encode("ascii")
        sock.sendall(handshake)

        raw = bytearray()
        while b"\r\n\r\n" not in raw:
            chunk = sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake failed: unexpected EOF")
            raw.extend(chunk)

        sep_idx = raw.index(b"\r\n\r\n") + 4
        header_bytes = bytes(raw[:sep_idx])
        extra_bytes = bytes(raw[sep_idx:])
        if extra_bytes:
            self._buf.extend(extra_bytes)

        header_text = header_bytes.decode("latin-1")
        lines = header_text.split("\r\n")
        status_line = lines[0]
        if " 101 " not in status_line:
            raise ConnectionError(f"WebSocket handshake rejected: {status_line}")

        headers_map: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers_map[k.strip().lower()] = v.strip()

        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + self._GUID).encode("ascii")).digest()
        ).decode("ascii")
        if headers_map.get("sec-websocket-accept") != expected_accept:
            raise ConnectionError(
                f"Invalid Sec-WebSocket-Accept: {headers_map.get('sec-websocket-accept')!r}"
            )
        self._closed = False

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise EOFError("WebSocket stream closed unexpectedly")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._sock is None or self._closed:
            raise ConnectionError("WebSocket is closed")
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length <= 125:
            header.append(0x80 | length)
        elif length <= 0xFFFF:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_json(self, obj: Any) -> None:
        self.send_text(json.dumps(obj))

    def recv_frame(self) -> Optional[Tuple[int, bytes]]:
        """Receive the next complete data frame, handling ping/pong/close automatically."""
        if self._sock is None or self._closed:
            return None

        assembled_opcode: Optional[int] = None
        assembled_chunks: List[bytes] = []

        while True:
            try:
                b1, b2 = self._recv_exact(2)
            except EOFError:
                self._closed = True
                return None

            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F

            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]

            mask_key = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length) if length > 0 else b""
            if masked:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                if not self._closed:
                    try:
                        self._send_frame(0x8, payload[:2])
                    except OSError:
                        pass
                self._closed = True
                return None
            if opcode == 0x9:  # Ping -> Pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue

            if opcode != 0x0:
                assembled_opcode = opcode
                assembled_chunks = [payload]
            else:
                assembled_chunks.append(payload)

            if fin:
                return (assembled_opcode if assembled_opcode is not None else 0x1, b"".join(assembled_chunks))

    def recv_text(self) -> Optional[str]:
        frame = self.recv_frame()
        if frame is None:
            return None
        _opcode, payload = frame
        return payload.decode("utf-8", errors="replace")

    def recv_json(self) -> Optional[Any]:
        text = self.recv_text()
        if text is None:
            return None
        return json.loads(text)

    def close(self) -> None:
        if self._sock is not None:
            if not self._closed:
                try:
                    self._send_frame(0x8, struct.pack("!H", 1000))
                except OSError:
                    pass
                self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


def ws_collect_until_terminal(
    ws_url: str,
    terminal_statuses: Sequence[str] = ("completed", "failed", "cancelled"),
    timeout: float = 60.0,
) -> List[Dict[str, Any]]:
    """Connect to a sidecar WebSocket endpoint and collect JSON frames until terminal."""
    frames: List[Dict[str, Any]] = []
    deadline = time.monotonic() + float(timeout)
    with StdlibWebSocketClient(ws_url, timeout=max(1.0, float(timeout))) as client:
        while time.monotonic() < deadline:
            remaining = max(0.5, deadline - time.monotonic())
            if client._sock is not None:
                client._sock.settimeout(remaining)
            msg = client.recv_json()
            if msg is None:
                break
            if isinstance(msg, dict):
                frames.append(msg)
                if msg.get("status") in terminal_statuses:
                    break
            else:
                frames.append({"data": msg})
    return frames


# ---------------------------------------------------------------------------
# Sidecar Server Process Lifecycle
# ---------------------------------------------------------------------------

@dataclass
class SidecarServerHandle:
    """Lifecycle and HTTP/WS client wrapper for the FastAPI sidecar process."""

    base_url: str
    port: int
    process: Optional[subprocess.Popen[str]] = None
    startup_timeout: float = 25.0
    external: bool = False
    _stdout_lines: Deque[str] = field(default_factory=lambda: deque(maxlen=400))
    _stderr_lines: Deque[str] = field(default_factory=lambda: deque(maxlen=400))
    _threads: List[threading.Thread] = field(default_factory=list)

    @property
    def ws_base_url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://") :]
        if self.base_url.startswith("http://"):
            return "ws://" + self.base_url[len("http://") :]
        return self.base_url

    @property
    def stdout_text(self) -> str:
        return "".join(self._stdout_lines)

    @property
    def stderr_text(self) -> str:
        return "".join(self._stderr_lines)

    def _start_stream_drainers(self) -> None:
        if self.process is None:
            return
        for stream, target in (
            (self.process.stdout, self._stdout_lines),
            (self.process.stderr, self._stderr_lines),
        ):
            if stream is None:
                continue

            def _drain(s: Any = stream, buf: Deque[str] = target) -> None:
                try:
                    for line in iter(s.readline, ""):
                        buf.append(line)
                except ValueError:
                    pass
                finally:
                    try:
                        s.close()
                    except OSError:
                        pass

            t = threading.Thread(target=_drain, daemon=True)
            t.start()
            self._threads.append(t)

    def wait_until_healthy(self) -> None:
        deadline = time.monotonic() + float(self.startup_timeout)
        last_err: Optional[str] = None
        health_url = f"{self.base_url.rstrip('/')}/health"

        while time.monotonic() < deadline:
            if self.process is not None:
                rc = self.process.poll()
                if rc is not None:
                    for t in self._threads:
                        t.join(timeout=1.0)
                    _fail(
                        f"Sidecar server exited prematurely with code {rc}.\n"
                        f"URL: {self.base_url}\n"
                        f"--- STDOUT ---\n{self.stdout_text or '<empty>'}\n"
                        f"--- STDERR ---\n{self.stderr_text or '<empty>'}"
                    )
            try:
                resp = http_request("GET", health_url, timeout=2.0)
                if resp.status_code == 200:
                    return
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(0.2)

        self.stop()
        _fail(
            f"Sidecar server failed to become healthy within {self.startup_timeout}s at {health_url}.\n"
            f"Last error: {last_err}\n"
            f"--- STDOUT ---\n{self.stdout_text or '<empty>'}\n"
            f"--- STDERR ---\n{self.stderr_text or '<empty>'}"
        )

    def url(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"{self.base_url.rstrip('/')}{path}"

    def ws_url(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"{self.ws_base_url.rstrip('/')}{path}"

    def get(self, path: str, timeout: float = 30.0) -> HttpResponse:
        return http_request("GET", self.url(path), timeout=timeout)

    def get_json(self, path: str, timeout: float = 30.0) -> Tuple[int, Any]:
        return http_get_json(self.url(path), timeout=timeout)

    def post_json(self, path: str, payload: Any, timeout: float = 60.0) -> HttpResponse:
        return http_post_json(self.url(path), payload, timeout=timeout)

    def post_multipart(
        self,
        path: str,
        field_name: str,
        filename: str,
        content: bytes,
        content_type: str = "audio/midi",
        extra_fields: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ) -> HttpResponse:
        return http_post_multipart(
            self.url(path),
            field_name=field_name,
            filename=filename,
            content=content,
            content_type=content_type,
            extra_fields=extra_fields,
            timeout=timeout,
        )

    def ws_collect(
        self,
        path: str,
        terminal_statuses: Sequence[str] = ("completed", "failed", "cancelled"),
        timeout: float = 60.0,
    ) -> List[Dict[str, Any]]:
        return ws_collect_until_terminal(
            self.ws_url(path),
            terminal_statuses=terminal_statuses,
            timeout=timeout,
        )

    def stop(self) -> None:
        if self.external or self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.0)
        for t in self._threads:
            t.join(timeout=1.0)


def start_sidecar_server(
    python_exe: Optional[Path] = None,
    port: Optional[int] = None,
    startup_timeout: float = 25.0,
    extra_args: Optional[Sequence[str]] = None,
    extra_env: Optional[Dict[str, str]] = None,
    allow_external_override: bool = True,
) -> SidecarServerHandle:
    """Start `python -m sidecar --port <port>` or connect to `MIDIMASTER_SIDECAR_URL`."""
    override_url = os.environ.get("MIDIMASTER_SIDECAR_URL", "").strip()
    if allow_external_override and override_url:
        parsed = urllib.parse.urlparse(override_url)
        ext_port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
        handle = SidecarServerHandle(
            base_url=override_url.rstrip("/"),
            port=ext_port,
            process=None,
            startup_timeout=startup_timeout,
            external=True,
        )
        handle.wait_until_healthy()
        return handle

    py = python_exe or get_python_exe()
    chosen_port = int(port if port is not None else find_free_port())
    base_url = f"http://127.0.0.1:{chosen_port}"

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    env["MIDIMASTER_SIDECAR_PORT"] = str(chosen_port)
    env["PYTHONUNBUFFERED"] = "1"
    if extra_env:
        env.update(extra_env)

    cmd = [
        str(py),
        "-m",
        "sidecar",
        "--host",
        "127.0.0.1",
        "--port",
        str(chosen_port),
    ]
    if extra_args:
        cmd.extend(extra_args)

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    handle = SidecarServerHandle(
        base_url=base_url,
        port=chosen_port,
        process=proc,
        startup_timeout=startup_timeout,
        external=False,
    )
    handle._start_stream_drainers()
    handle.wait_until_healthy()
    return handle


# ---------------------------------------------------------------------------
# VST3 Bundle, Host Probe & UI Probe Discovery / Execution Helpers
# ---------------------------------------------------------------------------

def _is_ignored_build_artifact(path: Path) -> bool:
    parts = {p.lower() for p in path.parts}
    if "cmakefiles" in parts or "compilerid" in parts:
        return True
    if any(part.endswith("-subbuild") for part in parts):
        return True
    return False


def _rank_build_candidate(path: Path) -> Tuple[int, int, str]:
    lowered = str(path).lower()
    if "\\release\\" in lowered or "/release/" in lowered:
        cfg_rank = 0
    elif "\\relwithdebinfo\\" in lowered or "/relwithdebinfo/" in lowered:
        cfg_rank = 1
    elif "\\debug\\" in lowered or "/debug/" in lowered:
        cfg_rank = 2
    else:
        cfg_rank = 3
    return (cfg_rank, len(str(path)), str(path))


def _is_valid_vst3_bundle(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_file():
        return path.suffix.lower() == ".vst3"
    win_bin = path / "Contents" / "x86_64-win" / "MidiMaster.vst3"
    if win_bin.is_file():
        return True
    return any((path / "Contents").glob("x86_64-win/*.vst3")) if (path / "Contents").is_dir() else False


def find_vst3_bundle() -> Optional[Path]:
    """Locate `MidiMaster.vst3` in env override, user/system VST3 dirs, or build trees."""
    env_override = os.environ.get("MIDIMASTER_VST3_PATH", "").strip()
    if env_override:
        p = Path(env_override)
        if _is_valid_vst3_bundle(p):
            return p

    direct_candidates = [
        VST3_USER_BUNDLE_PATH,
        Path(r"C:\Program Files\Common Files\VST3\MidiMaster.vst3"),
    ]
    for cand in direct_candidates:
        if _is_valid_vst3_bundle(cand):
            return cand

    search_roots = [
        BUILD_ROOT,
        REPO_ROOT / "plugin" / "build",
        REPO_ROOT / "vst3" / "build",
    ]
    found: List[Path] = []
    for root in search_roots:
        if not root.is_dir():
            continue
        for cand in root.rglob("MidiMaster.vst3"):
            if _is_ignored_build_artifact(cand):
                continue
            if _is_valid_vst3_bundle(cand):
                found.append(cand)

    if not found:
        return None
    found.sort(key=_rank_build_candidate)
    return found[0]


def _scan_executables(roots: Sequence[Path], patterns: Sequence[str]) -> Optional[Path]:
    matches: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            for cand in root.rglob(pat):
                if cand.is_file() and not _is_ignored_build_artifact(cand):
                    matches.append(cand)
    if not matches:
        return None
    matches.sort(key=_rank_build_candidate)
    return matches[0]


def find_vst3_host_binary(kind: str = "any") -> Optional[Path]:
    """Discover a compiled VST3/UI probe or Steinberg validator / pluginval binary."""
    valid_kinds = {"any", "juce_probe", "validator", "pluginval", "ui_probe"}
    if kind not in valid_kinds:
        raise ValueError(f"Unsupported probe binary kind {kind!r}; expected one of {sorted(valid_kinds)}")

    env_map = {
        "juce_probe": "MIDIMASTER_VST3_HOST_BIN",
        "ui_probe": "MIDIMASTER_UI_PROBE_BIN",
        "validator": "MIDIMASTER_VALIDATOR_BIN",
        "pluginval": "MIDIMASTER_PLUGINVAL_BIN",
    }
    if kind in env_map:
        val = os.environ.get(env_map[kind], "").strip()
        if val and Path(val).is_file():
            return Path(val)
    elif kind == "any":
        for var in env_map.values():
            val = os.environ.get(var, "").strip()
            if val and Path(val).is_file():
                return Path(val)

    search_roots = [BUILD_ROOT, REPO_ROOT / "plugin"]
    juce_patterns = [
        "MidiMasterProbe.exe",
        "MidiMasterVst3Probe.exe",
        "MidiMasterHostTest.exe",
        "MidiMasterTests.exe",
        "vst3_probe.exe",
        "*vst3*probe*.exe",
        "*host*test*.exe",
    ]
    ui_patterns = [
        "MidiMasterUIProbe.exe",
        "MidiMasterEditorProbe.exe",
        "ui_probe.exe",
        "*ui*probe*.exe",
        "*editor*probe*.exe",
    ]

    if kind == "juce_probe":
        return _scan_executables(search_roots, juce_patterns)

    if kind == "ui_probe":
        hit = _scan_executables(search_roots, ui_patterns)
        if hit is not None:
            return hit
        return _scan_executables(search_roots, juce_patterns)

    if kind == "validator":
        which_val = shutil.which("validator") or shutil.which("validator.exe")
        if which_val:
            return Path(which_val)
        return _scan_executables(
            [BUILD_ROOT, Path(r"C:\Program Files\Steinberg"), REPO_ROOT / "plugin"],
            ["validator.exe"],
        )

    if kind == "pluginval":
        which_pv = shutil.which("pluginval") or shutil.which("pluginval.exe")
        if which_pv:
            return Path(which_pv)
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        return _scan_executables(
            [BUILD_ROOT, Path(r"C:\Program Files\pluginval"), local_app / "pluginval"],
            ["pluginval.exe"],
        )

    # kind == "any"
    for subkind in ("juce_probe", "validator", "pluginval", "ui_probe"):
        hit = find_vst3_host_binary(subkind)
        if hit is not None:
            return hit
    return None


def find_ui_probe_binary() -> Optional[Path]:
    """Shortcut for `find_vst3_host_binary('ui_probe')`."""
    return find_vst3_host_binary("ui_probe")


def run_vst3_probe(
    args: Optional[Sequence[str]] = None,
    vst3_path: Optional[Path] = None,
    host_bin: Optional[Path] = None,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    """Execute the compiled VST3 host/validator probe against `MidiMaster.vst3`."""
    resolved_vst3 = vst3_path or find_vst3_bundle()
    resolved_bin = host_bin or find_vst3_host_binary("any")

    if resolved_vst3 is None:
        _fail(
            "MidiMaster.vst3 bundle not found. Checked MIDIMASTER_VST3_PATH, "
            f"{VST3_USER_BUNDLE_PATH}, C:\\Program Files\\Common Files\\VST3\\MidiMaster.vst3, "
            f"and {BUILD_ROOT}."
        )
    if resolved_bin is None:
        _fail(
            "VST3 host/validator probe binary not found. Checked MIDIMASTER_VST3_HOST_BIN, "
            f"MIDIMASTER_VALIDATOR_BIN, MIDIMASTER_PLUGINVAL_BIN, {BUILD_ROOT}, and {REPO_ROOT / 'plugin'}."
        )

    cmd_args = list(args) if args is not None else ["--vst3", str(resolved_vst3)]
    cmd = [str(resolved_bin), *cmd_args]
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _extract_json_from_stdout(stdout_text: str) -> Any:
    stripped = stdout_text.strip()
    if not stripped:
        raise ValueError("UI probe produced empty stdout")
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    # Fallback: scan lines from the bottom or first '{'
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        return json.loads(stripped[first_brace : last_brace + 1])
    raise ValueError(f"Could not parse JSON from UI probe stdout: {stripped[:400]!r}")


def inspect_ui_probe(
    args: Optional[Sequence[str]] = None,
    ui_bin: Optional[Path] = None,
    output_png: Optional[Path] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Invoke the compiled JUCE Editor/UI probe binary and parse its JSON report."""
    resolved_bin = ui_bin or find_ui_probe_binary()
    if resolved_bin is None:
        _fail(
            "UI probe binary not found. Checked MIDIMASTER_UI_PROBE_BIN, "
            f"MIDIMASTER_VST3_HOST_BIN, {BUILD_ROOT}, and {REPO_ROOT / 'plugin'}."
        )

    cmd_args = list(args) if args is not None else ["--json"]
    if output_png is not None:
        cmd_args.extend(["--output-png", str(output_png)])

    proc = subprocess.run(
        [str(resolved_bin), *cmd_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        _fail(
            f"UI probe exited with code {proc.returncode}: {' '.join([str(resolved_bin), *cmd_args])}\n"
            f"--- STDOUT ---\n{proc.stdout or '<empty>'}\n"
            f"--- STDERR ---\n{proc.stderr or '<empty>'}"
        )

    try:
        parsed = _extract_json_from_stdout(proc.stdout)
    except ValueError as exc:
        _fail(f"Failed to parse UI probe JSON: {exc}\n--- STDERR ---\n{proc.stderr or '<empty>'}")

    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "data": parsed,
        "binary": str(resolved_bin),
    }


render_or_inspect_ui_probe = inspect_ui_probe


def validate_ui_geometry(ui_data: Dict[str, Any]) -> None:
    """Validate 1120x720 4-zone geometry, 290/830 Zone-3 split, and Studio Dark hex colors."""
    width = ui_data.get("width", ui_data.get("bounds", {}).get("width"))
    height = ui_data.get("height", ui_data.get("bounds", {}).get("height"))
    assert int(width) == UI_SPEC_CONSTANTS["width"], f"Expected width 1120, got {width!r}"
    assert int(height) == UI_SPEC_CONSTANTS["height"], f"Expected height 720, got {height!r}"

    zones = ui_data.get("zones", {})
    expected_zones = UI_SPEC_CONSTANTS["zones"]
    if isinstance(zones, dict):
        for z_name, (exp_w, exp_h) in expected_zones.items():
            assert z_name in zones, f"Missing UI zone {z_name!r} in {list(zones.keys())}"
            z_obj = zones[z_name]
            zw = z_obj.get("width", z_obj.get("w")) if isinstance(z_obj, dict) else z_obj[0]
            zh = z_obj.get("height", z_obj.get("h")) if isinstance(z_obj, dict) else z_obj[1]
            assert int(zw) == exp_w and int(zh) == exp_h, (
                f"Zone {z_name!r} expected ({exp_w}, {exp_h}), got ({zw}, {zh})"
            )
    elif isinstance(zones, list):
        assert len(zones) == 4, f"Expected 4 zones, got {len(zones)}"
        heights = [int(z.get("height", z.get("h"))) for z in zones]
        assert heights == [56, 68, 508, 88], f"Unexpected zone heights: {heights}"
    else:
        raise AssertionError(f"Unexpected zones payload type: {type(zones).__name__}")

    split = ui_data.get("zone3_split", ui_data.get("zone3", {}))
    if split:
        left_w = split.get("track_header_width", split.get("left_width"))
        right_w = split.get("piano_roll_width", split.get("right_width"))
        if left_w is not None:
            assert int(left_w) == 290, f"Expected Zone 3 track header width 290, got {left_w}"
        if right_w is not None:
            assert int(right_w) == 830, f"Expected Zone 3 piano roll width 830, got {right_w}"

    colors = ui_data.get("colors", {})
    if colors:
        serialized = json.dumps(colors).upper()
        for token in ("#2DD4BF", "#F59E0B", "#A78BFA"):
            assert token in serialized, f"Expected Studio Dark color token {token} in {colors!r}"


@dataclass
class VST3ProbeEnv:
    """Discovered VST3/UI probe environment returned by `vst3_probe_env` fixture."""

    bundle_path: Optional[Path]
    host_binary: Optional[Path]
    ui_probe_binary: Optional[Path]
    validator_binary: Optional[Path]
    pluginval_binary: Optional[Path]
    build_root: Path
    user_vst3_dir: Path

    @classmethod
    def discover(cls, build_root: Optional[Path] = None) -> "VST3ProbeEnv":
        resolved_build_root = build_root or BUILD_ROOT
        return cls(
            bundle_path=find_vst3_bundle(),
            host_binary=find_vst3_host_binary("juce_probe"),
            ui_probe_binary=find_vst3_host_binary("ui_probe"),
            validator_binary=find_vst3_host_binary("validator"),
            pluginval_binary=find_vst3_host_binary("pluginval"),
            build_root=resolved_build_root,
            user_vst3_dir=VST3_USER_BUNDLE_PATH.parent,
        )

    def require_bundle(self) -> Path:
        if self.bundle_path is None:
            _fail(
                "MidiMaster.vst3 bundle not found. Checked MIDIMASTER_VST3_PATH, "
                f"{VST3_USER_BUNDLE_PATH}, and {self.build_root}."
            )
        return self.bundle_path

    def require_host(self, kind: str = "any") -> Path:
        mapping = {
            "juce_probe": self.host_binary,
            "ui_probe": self.ui_probe_binary,
            "validator": self.validator_binary,
            "pluginval": self.pluginval_binary,
            "any": self.host_binary or self.validator_binary or self.pluginval_binary or self.ui_probe_binary,
        }
        cand = mapping.get(kind) or find_vst3_host_binary(kind)
        if cand is None:
            _fail(f"Required VST3 probe binary ({kind}) not found under {self.build_root} or plugin/.")
        return cand

    def require_ui_probe(self) -> Path:
        return self.require_host("ui_probe")

    def run_probe(
        self,
        args: Optional[Sequence[str]] = None,
        kind: str = "any",
        timeout: float = 60.0,
    ) -> subprocess.CompletedProcess[str]:
        bundle = self.require_bundle()
        host = self.require_host(kind)
        return run_vst3_probe(args=args, vst3_path=bundle, host_bin=host, timeout=timeout)

    def inspect_ui(
        self,
        args: Optional[Sequence[str]] = None,
        output_png: Optional[Path] = None,
        timeout: float = 60.0,
    ) -> Dict[str, Any]:
        ui_bin = self.require_ui_probe()
        probe_args = list(args) if args is not None else ["--json"]
        if "--vst3" not in probe_args:
            probe_args = ["--vst3", str(self.require_bundle()), *probe_args]
        if "--case" not in probe_args:
            probe_args.extend(["--case", "ui"])
        return inspect_ui_probe(args=probe_args, ui_bin=ui_bin, output_png=output_png, timeout=timeout)


# ---------------------------------------------------------------------------
# Infrastructure Self-Check
# ---------------------------------------------------------------------------

def run_infra_self_check() -> Dict[str, Any]:
    """Verify pure-mido MIDI builder/inspector and Untitled_score.mid ground truth."""
    # 1. Synthetic SMF round-trip (melodic + Ch 10 drums + CC64 + pitchwheel + empty track)
    syn_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {
                "name": "Erhu Lead",
                "channel": 1,
                "program": 110,
                "pitch_bends": [(0, -8192), (240, 0), (480, 8191)],
                "cc64": [(0, 127), (960, 0)],
            },
            {
                "name": "Empty Vocal Placeholder",
                "channel": 5,
                "program": 52,
                "empty": True,
            },
            {
                "name": "Drum Kit",
                "is_drum": True,
                "program": 0,
            },
        ],
        bpm=96.0,
        time_sig=(4, 4),
        tpq=480,
        bars=4,
    )
    syn_info = inspect_midi_bytes(syn_bytes)
    assert syn_info["smf_type"] == 1
    assert syn_info["ticks_per_beat"] == 480
    assert abs(syn_info["primary_bpm"] - 96.0) < 0.05
    assert syn_info["primary_time_sig"] == (4, 4)
    assert syn_info["num_tracks"] == 4  # Track 0 Meta + 3 spec tracks
    assert syn_info["non_empty_track_count"] == 2
    assert syn_info["empty_track_count"] == 2  # Track 0 Meta + Track 2 Empty Vocal Placeholder
    assert syn_info["tracks"][0]["name"] == "Meta"
    assert syn_info["tracks"][0]["is_empty"] is True
    assert syn_info["tracks"][2]["is_empty"] is True
    assert syn_info["tracks"][3]["has_drum_ch10"] is True
    assert syn_info["has_ch10_drums"] is True
    assert syn_info["total_cc64"] == 2
    assert syn_info["total_pitch_bends"] == 3
    assert syn_info["stuck_pedal_tracks"] == 0
    assert syn_info["note_channel_collisions"] == 0
    assert syn_info["total_bars"] == 4

    # 2. Collision + stuck CC64 detection check
    col_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Piano A", "channel": 3, "program": 0, "cc64": [(0, 127)]},
            {"name": "Piano B", "channel": 3, "program": 0},
        ],
        bpm=120.0,
        time_sig=(4, 4),
        tpq=480,
        bars=2,
    )
    col_info = inspect_midi_bytes(col_bytes)
    assert col_info["note_channel_collisions"] == 1
    assert col_info["colliding_non_drum_note_channels"] == {3: [1, 2]}
    assert col_info["stuck_pedal_tracks"] == 1

    # 3. Untitled_score.mid ground-truth verification
    assert UNTITLED_SCORE_PATH.is_file(), f"Missing ground-truth fixture: {UNTITLED_SCORE_PATH}"
    untitled_info = inspect_midi_bytes(UNTITLED_SCORE_PATH.read_bytes())
    assert untitled_info["smf_type"] == UNTITLED_SCORE_TRUTH["smf_type"]
    assert untitled_info["ticks_per_beat"] == UNTITLED_SCORE_TRUTH["ticks_per_beat"]
    assert untitled_info["num_tracks"] == UNTITLED_SCORE_TRUTH["num_tracks"]
    assert untitled_info["non_empty_track_count"] == UNTITLED_SCORE_TRUTH["non_empty_track_count"]
    assert untitled_info["empty_track_count"] == UNTITLED_SCORE_TRUTH["empty_track_count"]
    assert untitled_info["tracks"][7]["name"] == "Women"
    assert untitled_info["tracks"][7]["is_empty"] is True
    assert untitled_info["total_notes"] == UNTITLED_SCORE_TRUTH["total_notes"]
    assert abs(untitled_info["primary_bpm"] - UNTITLED_SCORE_TRUTH["primary_bpm"]) < 1e-6
    assert untitled_info["primary_time_sig"] == UNTITLED_SCORE_TRUTH["primary_time_sig"]
    assert abs(untitled_info["bar_ticks"] - UNTITLED_SCORE_TRUTH["bar_ticks"]) < 1e-6
    assert untitled_info["total_bars"] == UNTITLED_SCORE_TRUTH["total_bars"]
    assert untitled_info["total_cc64"] == UNTITLED_SCORE_TRUTH["total_cc64"]
    assert untitled_info["total_cc2"] == UNTITLED_SCORE_TRUTH["total_cc2"]
    assert untitled_info["total_pitch_bends"] == UNTITLED_SCORE_TRUTH["total_pitch_bends"]
    assert untitled_info["has_ch10_drums"] is UNTITLED_SCORE_TRUTH["has_ch10_drums"]
    assert untitled_info["colliding_note_channels"] == UNTITLED_SCORE_TRUTH["colliding_note_channels"]
    assert untitled_info["note_channel_collisions"] == UNTITLED_SCORE_TRUTH["note_channel_collisions"]

    return {
        "synthetic_bars": syn_info["total_bars"],
        "synthetic_notes": syn_info["total_notes"],
        "collision_detected": col_info["note_channel_collisions"],
        "untitled_tracks": untitled_info["num_tracks"],
        "untitled_non_empty_tracks": untitled_info["non_empty_track_count"],
        "untitled_notes": untitled_info["total_notes"],
        "untitled_bpm": untitled_info["primary_bpm"],
        "untitled_time_sig": untitled_info["primary_time_sig"],
        "untitled_bars": untitled_info["total_bars"],
        "untitled_note_collisions": untitled_info["note_channel_collisions"],
    }


if __name__ == "__main__":
    summary = run_infra_self_check()
    print("SELF_CHECK_OK", json.dumps(summary, sort_keys=True))
