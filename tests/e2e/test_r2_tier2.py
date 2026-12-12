"""Tier 2 opaque-box E2E tests for R2 FastAPI Python Sidecar (Features #10-#15).

Covers boundary, malformed-input, error-handling, and corner cases across all 6 R2
features (36 tests: 6 per feature):
- #10: HTTP/WS boundary, method, content-type, and bad-request burst recovery
- #11: Missing, corrupt, incomplete, invalid-profile, and legacy 846-vocab checkpoints
- #12: Corrupt/empty/truncated MIDI import, Type-0 split, odd time signatures
- #13: Invalid FIM spans, missing/OOB target slots, all-MUTE, channel conflicts, bad modes
- #14: Invalid export slot_idx, empty/OOB slots, zero-note slot, odd 2/4 & TPQ=960
- #15: Unknown job IDs, double cancel, cancel after completion, WS late subscription

Top-level imports are strictly restricted to Python stdlib, `pytest`, `mido`, and
`tests.e2e.helpers` so collection succeeds cleanly even before `sidecar/` exists.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import mido
import pytest

from tests.e2e.helpers import (
    SidecarServerHandle,
    StdlibWebSocketClient,
    build_synthetic_midi_bytes,
    http_request,
    inspect_midi_bytes,
)

pytestmark = [pytest.mark.tier2, pytest.mark.r2]

_LEGACY_846_CKPT_DIR = Path(r"D:\MidiMaster_Data\checkpoints\small_v1_archive\best")

_DEFAULT_SAMPLING: Dict[str, Any] = {
    "temperature": 0.85,
    "top_p": 0.94,
    "top_k": 40,
    "density": "MED",
    "density_bias": 0.0,
    "chord_bias": 1.0,
    "expression_depth": 1.0,
    "seed": 42,
}


def _slot_ch(slot: Dict[str, Any]) -> int:
    """Return 1-based channel from serialized slot payload."""
    return int(slot.get("channel_1based", slot.get("channel")))


def _make_slot(
    slot_idx: int,
    *,
    label: str = "Acoustic Grand Piano",
    inst_id: int = 0,
    role_id: int = 3,
    channel_1based: int = 1,
    state: str = "LOCK",
    is_drum: bool = False,
    notes: Optional[List[Dict[str, Any]]] = None,
    pitch_bends: Optional[List[Dict[str, Any]]] = None,
    sustain_pedals: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a canonical TrackSlotSpec JSON payload matching midimaster/routing.py."""
    return {
        "slot_idx": slot_idx,
        "label": label,
        "inst_id": inst_id,
        "role_id": role_id,
        "channel_1based": channel_1based,
        "state": state,
        "is_drum": is_drum,
        "notes": list(notes or []),
        "pitch_bends": list(pitch_bends or []),
        "sustain_pedals": list(sustain_pedals or []),
    }


def _make_beat_notes(
    bars: Union[Sequence[int], int],
    pitches: List[int],
    *,
    beats_per_bar: int = 4,
    tpb: int = 480,
    velocity: int = 84,
    dur_ticks: int = 240,
    source: str = "LOCK",
) -> List[Dict[str, Any]]:
    """Build deterministic beat-aligned notes across the given bar indices."""
    bar_indices = list(range(bars)) if isinstance(bars, int) else list(bars)
    bar_ticks = tpb * beats_per_bar
    out: List[Dict[str, Any]] = []
    for b in bar_indices:
        for beat in range(beats_per_bar):
            st = b * bar_ticks + beat * tpb
            p = pitches[(b * beats_per_bar + beat) % len(pitches)]
            out.append(
                {
                    "start_ticks": st,
                    "dur_ticks": dur_ticks,
                    "pitch": p,
                    "velocity": velocity,
                    "bar": b,
                    "pos_ticks": beat * tpb,
                    "source": source,
                }
            )
    return out


def _tiny_config_dict(*, vocab_size: int = 852) -> Dict[str, Any]:
    return {
        "vocab_size": vocab_size,
        "n_layer": 6,
        "n_head": 6,
        "n_kv_head": 6,
        "n_embd": 384,
        "seq_len": 1024,
        "dropout": 0.1,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
    }


def _write_temp_tiny_checkpoint(ckpt_dir: Path, *, vocab_size: int = 852, seed: int = 123) -> Path:
    """Lazily import midimaster.model & safetensors inside test body to write a checkpoint."""
    import torch
    from safetensors.torch import save_file

    from midimaster.model import MidiMasterModel, MidiModelConfig

    torch.manual_seed(seed)
    cfg = MidiModelConfig(**_tiny_config_dict(vocab_size=vocab_size))
    model = MidiMasterModel(cfg)
    model.eval()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights = {k: v.cpu() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(weights, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps({"step": 1, "val_loss": 1.0, "best_val": 1.0, "config": _tiny_config_dict(vocab_size=vocab_size)}),
        encoding="utf-8",
    )
    return ckpt_dir


def _assert_json_error(resp: Any, allowed_codes: Sequence[int]) -> None:
    """Verify HTTP error response matches expected 4xx status and returns structured JSON."""
    assert resp.status_code in allowed_codes, (
        f"Expected status in {tuple(allowed_codes)}, got {resp.status_code}: {resp.text}"
    )
    parsed = resp.json()
    assert isinstance(parsed, dict)
    assert "detail" in parsed or "error" in parsed or "message" in parsed


def _poll_job_until_terminal(
    handle: SidecarServerHandle,
    job_id: str,
    *,
    timeout: float = 120.0,
    poll_interval: float = 0.25,
) -> Dict[str, Any]:
    """Poll GET /jobs/{job_id} until status reaches a terminal state."""
    deadline = time.monotonic() + timeout
    last_data: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        status_code, data = handle.get_json(f"/jobs/{job_id}", timeout=15.0)
        assert status_code == 200, f"GET /jobs/{job_id} returned {status_code}: {data}"
        assert isinstance(data, dict)
        last_data = data
        if data.get("status") in ("completed", "failed", "cancelled"):
            return data
        time.sleep(poll_interval)
    pytest.fail(f"Job {job_id} did not reach terminal state within {timeout}s; last={last_data}")


def _assert_healthy(handle: SidecarServerHandle) -> None:
    code, data = handle.get_json("/health", timeout=15.0)
    assert code == 200
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["vocab_size"] == 852


# ===========================================================================
# Feature #10 — HTTP/WS Boundary & Malformed Requests (6 tests)
# ===========================================================================


def test_r2_f10_t2_unknown_route_404(sidecar_server: SidecarServerHandle) -> None:
    """GET on an unknown route returns 404 JSON and leaves sidecar healthy."""
    resp = sidecar_server.get("/nonexistent_route_xyz")
    _assert_json_error(resp, (404,))
    _assert_healthy(sidecar_server)


def test_r2_f10_t2_method_not_allowed_405(sidecar_server: SidecarServerHandle) -> None:
    """Unsupported HTTP methods on /health and /presets return 405 without affecting health."""
    r1 = http_request("POST", sidecar_server.url("/health"), json_body={})
    r2 = http_request("DELETE", sidecar_server.url("/presets"))
    _assert_json_error(r1, (405,))
    _assert_json_error(r2, (405,))
    _assert_healthy(sidecar_server)


def test_r2_f10_t2_malformed_json_body_422_or_400(sidecar_server: SidecarServerHandle) -> None:
    """Malformed JSON bytes sent to /generate and /models/load return 400/422 JSON error."""
    for path in ("/generate", "/models/load"):
        resp = http_request(
            "POST",
            sidecar_server.url(path),
            data=b"{bad_json",
            headers={"Content-Type": "application/json"},
        )
        _assert_json_error(resp, (400, 422))
    _assert_healthy(sidecar_server)


def test_r2_f10_t2_missing_required_fields_422(sidecar_server: SidecarServerHandle) -> None:
    """Empty JSON objects on /midi/export and /midi/detect-chords return 422/400 validation errors."""
    r1 = sidecar_server.post_json("/midi/export", {})
    r2 = sidecar_server.post_json("/midi/detect-chords", {})
    _assert_json_error(r1, (400, 422))
    _assert_json_error(r2, (400, 422))


def test_r2_f10_t2_wrong_content_type_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate with text/plain Content-Type returns 4xx cleanly."""
    resp = http_request(
        "POST",
        sidecar_server.url("/generate"),
        data=b"plain text payload",
        headers={"Content-Type": "text/plain"},
    )
    assert 400 <= resp.status_code < 500, f"Expected 4xx, got {resp.status_code}: {resp.text}"
    _assert_healthy(sidecar_server)


def test_r2_f10_t2_recovery_after_bad_request_burst(sidecar_server: SidecarServerHandle) -> None:
    """Burst of 10 mixed invalid requests returns 4xx without leaking active_jobs or crashing."""
    bad_calls = [
        lambda: sidecar_server.get("/missing_a"),
        lambda: http_request("DELETE", sidecar_server.url("/health")),
        lambda: http_request("POST", sidecar_server.url("/generate"), data=b"{", headers={"Content-Type": "application/json"}),
        lambda: sidecar_server.post_json("/midi/detect-chords", {}),
        lambda: sidecar_server.post_multipart("/midi/import", "file", "bad.mid", b"NOPE"),
    ]
    for i in range(10):
        resp = bad_calls[i % len(bad_calls)]()
        assert 400 <= resp.status_code < 500, f"Call {i} returned {resp.status_code}: {resp.text}"

    code, health = sidecar_server.get_json("/health")
    assert code == 200
    assert health["model_loaded"] is True
    assert health["active_jobs"] == 0


# ===========================================================================
# Feature #11 — Checkpoint Hot-Load & Fallback Edge Cases (6 tests)
# ===========================================================================


def test_r2_f11_t2_missing_ckpt_dir_4xx_keeps_model(fresh_sidecar_server: Any) -> None:
    """POST /models/load with non-existent ckpt_dir returns 4xx and keeps active model healthy."""
    handle = fresh_sidecar_server()
    resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": "D:/no_such_ckpt_99999", "fallback": False, "device": "cpu"},
    )
    _assert_json_error(resp, (400, 404, 422))
    _assert_healthy(handle)


def test_r2_f11_t2_corrupt_safetensors_4xx_keeps_model(
    fresh_sidecar_server: Any,
    tmp_path: Path,
) -> None:
    """POST /models/load with corrupt model.safetensors returns 4xx and preserves loaded model."""
    handle = fresh_sidecar_server()
    bad_dir = tmp_path / "corrupt_ckpt"
    bad_dir.mkdir(parents=True)
    (bad_dir / "config.json").write_text(
        json.dumps({"config": _tiny_config_dict(vocab_size=852)}),
        encoding="utf-8",
    )
    (bad_dir / "model.safetensors").write_bytes(b"CORRUPT_SAFETENSORS_HEADER_BYTES")

    resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": str(bad_dir), "fallback": False, "device": "cpu"},
    )
    _assert_json_error(resp, (400, 422))
    _assert_healthy(handle)


def test_r2_f11_t2_legacy_846_vocab_ckpt_rejected_strict(
    fresh_sidecar_server: Any,
    tmp_path: Path,
) -> None:
    """POST /models/load rejects legacy vocab_size=846 checkpoint under strict=True compatibility."""
    handle = fresh_sidecar_server()
    if _LEGACY_846_CKPT_DIR.is_dir() and (_LEGACY_846_CKPT_DIR / "model.safetensors").is_file():
        legacy_dir = _LEGACY_846_CKPT_DIR
    else:
        legacy_dir = _write_temp_tiny_checkpoint(tmp_path / "legacy_846", vocab_size=846, seed=11)

    resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": str(legacy_dir), "fallback": False, "device": "cpu"},
        timeout=60.0,
    )
    _assert_json_error(resp, (400, 422))
    _assert_healthy(handle)


def test_r2_f11_t2_incomplete_ckpt_dir_4xx(
    fresh_sidecar_server: Any,
    tmp_path: Path,
) -> None:
    """POST /models/load rejects checkpoint directories missing model.safetensors or config.json."""
    handle = fresh_sidecar_server()
    only_cfg = tmp_path / "only_cfg"
    only_cfg.mkdir(parents=True)
    (only_cfg / "config.json").write_text(
        json.dumps({"config": _tiny_config_dict(vocab_size=852)}),
        encoding="utf-8",
    )

    only_weights = tmp_path / "only_weights"
    only_weights.mkdir(parents=True)
    (only_weights / "model.safetensors").write_bytes(b"placeholder")

    r1 = handle.post_json("/models/load", {"ckpt_dir": str(only_cfg), "fallback": False})
    r2 = handle.post_json("/models/load", {"ckpt_dir": str(only_weights), "fallback": False})
    _assert_json_error(r1, (400, 404, 422))
    _assert_json_error(r2, (400, 404, 422))
    _assert_healthy(handle)


def test_r2_f11_t2_invalid_profile_or_device_4xx(fresh_sidecar_server: Any) -> None:
    """POST /models/load rejects unsupported profile names and unknown device strings with 4xx."""
    handle = fresh_sidecar_server()
    r1 = handle.post_json(
        "/models/load",
        {"ckpt_dir": None, "fallback": True, "profile": "giant_99", "device": "cpu"},
    )
    r2 = handle.post_json(
        "/models/load",
        {"ckpt_dir": None, "fallback": True, "profile": "tiny", "device": "tpu_0"},
    )
    _assert_json_error(r1, (400, 422))
    _assert_json_error(r2, (400, 422))
    _assert_healthy(handle)


def test_r2_f11_t2_null_ckpt_with_fallback_false_4xx(fresh_sidecar_server: Any) -> None:
    """POST /models/load with ckpt_dir=None and fallback=False returns 4xx and keeps active model."""
    handle = fresh_sidecar_server()
    resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": None, "fallback": False, "profile": "tiny", "device": "cpu"},
    )
    _assert_json_error(resp, (400, 422))
    _assert_healthy(handle)


# ===========================================================================
# Feature #12 — MIDI Import Boundary & Malformed Input Cases (6 tests)
# ===========================================================================


def test_r2_f12_t2_import_zero_byte_midi_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/import with 0-byte upload returns 400/422 without crashing."""
    resp = sidecar_server.post_multipart("/midi/import", "file", "empty.mid", b"")
    _assert_json_error(resp, (400, 422))
    _assert_healthy(sidecar_server)


def test_r2_f12_t2_import_non_midi_garbage_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/import with non-SMF bytes returns 400/422 JSON error."""
    resp = sidecar_server.post_multipart(
        "/midi/import",
        "file",
        "garbage.mid",
        b"RIFF_NOT_A_VALID_MIDI_FILE_DATA",
    )
    _assert_json_error(resp, (400, 422))


def test_r2_f12_t2_import_truncated_mthd_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/import with truncated MThd header returns 400/422 JSON error."""
    resp = sidecar_server.post_multipart(
        "/midi/import",
        "file",
        "truncated.mid",
        b"MThd\x00\x00\x00\x06\x00\x01\x00\x02",
    )
    _assert_json_error(resp, (400, 422))


def test_r2_f12_t2_import_missing_file_path_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/import JSON with non-existent file_path returns 400/404/422 JSON error."""
    resp = sidecar_server.post_json(
        "/midi/import",
        {"file_path": "C:/does_not_exist_12345/missing.mid"},
    )
    _assert_json_error(resp, (400, 404, 422))


def test_r2_f12_t2_import_type0_multichannel_and_all_empty_safe(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/import splits Type-0 multi-channel SMF and handles 0-note SMF safely."""
    mid0 = mido.MidiFile(type=0, ticks_per_beat=480)
    tr0 = mido.MidiTrack()
    tr0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120.0), time=0))
    tr0.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr0.append(mido.Message("program_change", channel=0, program=0, time=0))
    tr0.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    tr0.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
    tr0.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    tr0.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=0))
    tr0.append(mido.MetaMessage("end_of_track", time=0))
    mid0.tracks.append(tr0)

    buf = io.BytesIO()
    mid0.save(file=buf)
    r_type0 = sidecar_server.post_multipart("/midi/import", "file", "type0.mid", buf.getvalue())
    assert r_type0.status_code == 200, r_type0.text
    slots0 = r_type0.json()["slots"]
    assert len(slots0) == 2
    assert any(s.get("is_drum") and _slot_ch(s) == 10 for s in slots0)
    assert any((not s.get("is_drum")) and _slot_ch(s) == 1 for s in slots0)

    empty_smf = build_synthetic_midi_bytes([{"name": "Silent", "channel": 1, "empty": True}], bars=2)
    r_empty = sidecar_server.post_multipart("/midi/import", "file", "silent.mid", empty_smf)
    assert r_empty.status_code != 500, r_empty.text
    assert (r_empty.status_code == 200 and r_empty.json().get("slots") == []) or (
        400 <= r_empty.status_code < 500
    )


def test_r2_f12_t2_import_odd_timesig_and_empty_detect_chords(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/import handles 3/4 time signature and /midi/detect-chords handles empty slots."""
    midi_3_4 = build_synthetic_midi_bytes(
        [{"name": "Piano", "channel": 1, "program": 0, "pitches": [60, 64, 67]}],
        bpm=96.0,
        time_sig=(3, 4),
        tpq=480,
        bars=4,
    )
    r_imp = sidecar_server.post_multipart("/midi/import", "file", "waltz.mid", midi_3_4)
    assert r_imp.status_code == 200, r_imp.text
    imp_data = r_imp.json()
    assert str(imp_data["time_sig"]).replace("/", "_") == "3_4"
    assert int(imp_data["total_bars"]) == 4

    r_det = sidecar_server.post_json(
        "/midi/detect-chords",
        {"slots": [], "total_bars": 4, "time_sig": "3_4", "ticks_per_beat": 480},
    )
    assert r_det.status_code == 200, r_det.text
    chords = r_det.json()["detected_chords"]
    assert len(chords) == 4
    assert all(c in ("CHORD_NONE", "NC") for c in chords)


# ===========================================================================
# Feature #13 — Generation & FIM Boundary / Corner Cases (6 tests)
# ===========================================================================


def _base_fim_payload(
    *,
    mask_span: Optional[Dict[str, int]],
    target_slot_idx: Optional[int],
    bars: int = 4,
) -> Dict[str, Any]:
    return {
        "mode": "fim_infill",
        "bars": bars,
        "bpm": 120.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": mask_span,
        "chords": ["C", "G", "Am", "F"],
        "target_slot_idx": target_slot_idx,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="LOCK", notes=_make_beat_notes(bars, [60, 64, 67, 72])),
            _make_slot(1, label="Violin", inst_id=40, role_id=0, channel_1based=2, state="INFILL", notes=_make_beat_notes([0, 3], [72, 74, 76, 79])),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }


def test_r2_f13_t2_fim_bar_start_gt_bar_end_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate fim_infill rejects bar_start > bar_end with 400/422."""
    resp = sidecar_server.post_json(
        "/generate",
        _base_fim_payload(mask_span={"bar_start": 3, "bar_end": 1}, target_slot_idx=1),
    )
    _assert_json_error(resp, (400, 422))


def test_r2_f13_t2_fim_negative_and_oob_bar_span_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate fim_infill rejects negative bar_start and bar_end >= bars with 400/422."""
    r1 = sidecar_server.post_json(
        "/generate",
        _base_fim_payload(mask_span={"bar_start": -1, "bar_end": 1}, target_slot_idx=1, bars=4),
    )
    r2 = sidecar_server.post_json(
        "/generate",
        _base_fim_payload(mask_span={"bar_start": 8, "bar_end": 10}, target_slot_idx=1, bars=4),
    )
    _assert_json_error(r1, (400, 422))
    _assert_json_error(r2, (400, 422))


def test_r2_f13_t2_fim_missing_or_invalid_target_slot_idx_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate fim_infill rejects target_slot_idx=None and out-of-range target_slot_idx."""
    r1 = sidecar_server.post_json(
        "/generate",
        _base_fim_payload(mask_span={"bar_start": 1, "bar_end": 2}, target_slot_idx=None),
    )
    r2 = sidecar_server.post_json(
        "/generate",
        _base_fim_payload(mask_span={"bar_start": 1, "bar_end": 2}, target_slot_idx=99),
    )
    _assert_json_error(r1, (400, 404, 422))
    _assert_json_error(r2, (400, 404, 422))


def test_r2_f13_t2_all_slots_muted_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate rejects requests where every slot has state='MUTE' with 400/422."""
    payload = {
        "mode": "new_arrangement",
        "bars": 4,
        "bpm": 100.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": None,
        "chords": None,
        "target_slot_idx": None,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="MUTE"),
            _make_slot(1, label="Bass", inst_id=33, role_id=5, channel_1based=2, state="MUTE"),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }
    resp = sidecar_server.post_json("/generate", payload)
    _assert_json_error(resp, (400, 422))


def test_r2_f13_t2_channel_conflict_or_oob_channel_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate rejects duplicate active channels and out-of-range channels (>16) with 4xx."""
    base = {
        "mode": "new_arrangement",
        "bars": 2,
        "bpm": 100.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": None,
        "chords": None,
        "target_slot_idx": None,
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }
    conflict_payload = dict(
        base,
        slots=[
            _make_slot(0, label="Piano 1", inst_id=0, role_id=3, channel_1based=1, state="INFILL"),
            _make_slot(1, label="Piano 2", inst_id=0, role_id=0, channel_1based=1, state="INFILL"),
        ],
    )
    oob_payload = dict(
        base,
        slots=[
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=17, state="INFILL"),
        ],
    )
    r1 = sidecar_server.post_json("/generate", conflict_payload)
    r2 = sidecar_server.post_json("/generate", oob_payload)
    _assert_json_error(r1, (400, 422))
    _assert_json_error(r2, (400, 422))


def test_r2_f13_t2_invalid_mode_or_zero_bars_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate rejects unknown mode values and non-positive bar counts with 400/422."""
    slots = [_make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="INFILL")]
    r1 = sidecar_server.post_json(
        "/generate",
        {
            "mode": "bad_mode",
            "bars": 4,
            "bpm": 120.0,
            "time_sig": "4_4",
            "scale": "MAJOR",
            "root_pc": 0,
            "scale_lock": True,
            "slots": slots,
            "sampling": dict(_DEFAULT_SAMPLING),
            "async_job": False,
        },
    )
    r2 = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 0,
            "bpm": 120.0,
            "time_sig": "4_4",
            "scale": "MAJOR",
            "root_pc": 0,
            "scale_lock": True,
            "slots": slots,
            "sampling": dict(_DEFAULT_SAMPLING),
            "async_job": False,
        },
    )
    _assert_json_error(r1, (400, 422))
    _assert_json_error(r2, (400, 422))


# ===========================================================================
# Feature #14 — Export Boundary & Corner Cases (6 tests)
# ===========================================================================


def test_r2_f14_t2_export_invalid_slot_idx_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export rejects out-of-range positive and negative slot_idx values with 4xx."""
    slots = [_make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, notes=_make_beat_notes([0], [60, 64]))]
    r1 = sidecar_server.post_json(
        "/midi/export",
        {"slots": slots, "bpm": 120.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": 99},
    )
    r2 = sidecar_server.post_json(
        "/midi/export",
        {"slots": slots, "bpm": 120.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": -1},
    )
    _assert_json_error(r1, (400, 404, 422))
    _assert_json_error(r2, (400, 404, 422))


def test_r2_f14_t2_export_empty_slots_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export with an empty slots list returns 400/422 JSON error."""
    resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": [], "bpm": 120.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    _assert_json_error(resp, (400, 422))


def test_r2_f14_t2_export_channel_out_of_range_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export rejects channel_1based=0 and channel_1based=17 with 400/422."""
    r1 = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": [_make_slot(0, channel_1based=0, notes=_make_beat_notes([0], [60]))],
            "bpm": 120.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
        },
    )
    r2 = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": [_make_slot(0, channel_1based=17, notes=_make_beat_notes([0], [60]))],
            "bpm": 120.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
        },
    )
    _assert_json_error(r1, (400, 422))
    _assert_json_error(r2, (400, 422))


def test_r2_f14_t2_export_zero_note_slot_safe(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export handles a single active slot containing zero notes without 500 error."""
    resp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": [_make_slot(0, label="Empty Piano", inst_id=0, role_id=3, channel_1based=1, notes=[])],
            "bpm": 120.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
            "slot_idx": 0,
        },
    )
    assert resp.status_code != 500, resp.text
    if resp.status_code == 200:
        info = inspect_midi_bytes(resp.body)
        assert info["total_notes"] == 0
    else:
        _assert_json_error(resp, (400, 422))


def test_r2_f14_t2_export_invalid_inst_or_bpm_4xx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export rejects out-of-range inst_id (999) and negative bpm (-10.0) with 4xx."""
    r1 = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": [_make_slot(0, inst_id=999, channel_1based=1, notes=_make_beat_notes([0], [60]))],
            "bpm": 120.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
        },
    )
    r2 = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": [_make_slot(0, inst_id=0, channel_1based=1, notes=_make_beat_notes([0], [60]))],
            "bpm": -10.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
        },
    )
    _assert_json_error(r1, (400, 422))
    _assert_json_error(r2, (400, 422))


def test_r2_f14_t2_export_2_4_timesig_and_tpq_960(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export accurately encodes 2/4 time signature, 80.0 BPM, and TPQ=960."""
    notes = _make_beat_notes([0, 1], [60, 64], beats_per_bar=2, tpb=960, dur_ticks=480)
    resp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": [_make_slot(0, label="Erhu", inst_id=129, role_id=0, channel_1based=1, notes=notes)],
            "bpm": 80.0,
            "time_sig": "2_4",
            "ticks_per_beat": 960,
            "slot_idx": None,
        },
    )
    assert resp.status_code == 200, resp.text
    info = inspect_midi_bytes(resp.body)
    assert info["ticks_per_beat"] == 960
    assert info["primary_time_sig"] == (2, 4)
    assert abs(info["primary_bpm"] - 80.0) < 0.1
    assert abs(info["bar_ticks"] - 1920.0) < 1e-6


# ===========================================================================
# Feature #15 — Async Jobs, WebSocket & Cancellation Corner Cases (6 tests)
# ===========================================================================


def _async_generate_payload(bars: int = 2) -> Dict[str, Any]:
    return {
        "mode": "new_arrangement",
        "bars": bars,
        "bpm": 110.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": None,
        "chords": None,
        "target_slot_idx": None,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="INFILL"),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": True,
    }


def test_r2_f15_t2_get_unknown_job_id_404(sidecar_server: SidecarServerHandle) -> None:
    """GET /jobs/{unknown_id} returns 404 JSON error."""
    resp = sidecar_server.get("/jobs/unknown_job_99999")
    _assert_json_error(resp, (404,))


def test_r2_f15_t2_cancel_unknown_job_id_404(sidecar_server: SidecarServerHandle) -> None:
    """POST /jobs/{unknown_id}/cancel returns 404 JSON error."""
    resp = sidecar_server.post_json("/jobs/unknown_job_99999/cancel", {})
    _assert_json_error(resp, (404,))


def test_r2_f15_t2_ws_unknown_job_id_fails_or_closes_cleanly(sidecar_server: SidecarServerHandle) -> None:
    """WS /ws/jobs/{unknown_id} either rejects handshake (404) or emits failed/error and closes."""
    ws_url = sidecar_server.ws_url("/ws/jobs/unknown_job_99999")
    try:
        with StdlibWebSocketClient(ws_url, timeout=5.0) as ws:
            msg = ws.recv_json()
            if msg is not None:
                assert isinstance(msg, dict)
                assert msg.get("status") == "failed" or "error" in msg or "detail" in msg
    except (ConnectionError, EOFError, OSError):
        pass
    _assert_healthy(sidecar_server)


def test_r2_f15_t2_double_cancel_idempotent_safe(sidecar_server: SidecarServerHandle) -> None:
    """Calling POST /jobs/{id}/cancel twice on a running job succeeds safely without 500."""
    payload = _async_generate_payload(bars=32)
    payload["slots"].append(
        _make_slot(1, label="Violin", inst_id=40, role_id=0, channel_1based=2, state="INFILL")
    )
    r_sub = sidecar_server.post_json("/generate", payload, timeout=30.0)
    assert r_sub.status_code in (200, 202), r_sub.text
    job_id = r_sub.json()["job_id"]

    c1 = sidecar_server.post_json(f"/jobs/{job_id}/cancel", {}, timeout=15.0)
    assert c1.status_code == 200, c1.text
    assert c1.json()["status"] == "cancelled"

    c2 = sidecar_server.post_json(f"/jobs/{job_id}/cancel", {}, timeout=15.0)
    assert c2.status_code in (200, 400, 409), c2.text

    final = _poll_job_until_terminal(sidecar_server, job_id, timeout=30.0)
    assert final["status"] == "cancelled"


def test_r2_f15_t2_cancel_completed_job_safe(sidecar_server: SidecarServerHandle) -> None:
    """POST /jobs/{id}/cancel after job completion returns 200/400/409 without crashing."""
    r_sub = sidecar_server.post_json("/generate", _async_generate_payload(bars=2), timeout=30.0)
    assert r_sub.status_code in (200, 202), r_sub.text
    job_id = r_sub.json()["job_id"]

    final = _poll_job_until_terminal(sidecar_server, job_id, timeout=120.0)
    assert final["status"] == "completed"

    c_resp = sidecar_server.post_json(f"/jobs/{job_id}/cancel", {}, timeout=15.0)
    assert c_resp.status_code in (200, 400, 409), c_resp.text

    code, job_after = sidecar_server.get_json(f"/jobs/{job_id}")
    assert code == 200
    assert job_after["status"] in ("completed", "cancelled")


def test_r2_f15_t2_ws_late_subscribe_completed_job_returns_terminal(sidecar_server: SidecarServerHandle) -> None:
    """Subscribing to WS /ws/jobs/{id} after completion immediately yields completed without hanging."""
    r_sub = sidecar_server.post_json("/generate", _async_generate_payload(bars=2), timeout=30.0)
    assert r_sub.status_code in (200, 202), r_sub.text
    job_id = r_sub.json()["job_id"]

    final = _poll_job_until_terminal(sidecar_server, job_id, timeout=120.0)
    assert final["status"] == "completed"

    frames = sidecar_server.ws_collect(f"/ws/jobs/{job_id}", timeout=5.0)
    assert len(frames) >= 1
    assert frames[-1]["status"] == "completed"
