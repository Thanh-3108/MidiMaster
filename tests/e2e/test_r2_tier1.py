"""Tier 1 opaque-box E2E tests for R2 FastAPI Python Sidecar (Features #10-#15).

Covers primary happy-path behaviors across all 6 R2 features (36 tests: 6 per feature):
- #10: Localhost FastAPI HTTP + WebSocket Service
- #11: Checkpoint Hot-Loading & Fallback Init
- #12: MIDI Import & Slot Analysis Endpoint
- #13: Generation & Bar-Span/Track FIM Endpoints
- #14: Multi-Channel `.mid` Export (Full & Active Track)
- #15: Progress & Throughput Streaming

Top-level imports are strictly restricted to Python stdlib, `pytest`, and
`tests.e2e.helpers` so collection succeeds cleanly even before `sidecar/` exists.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pytest

from tests.e2e.helpers import (
    ENSEMBLE_PRESETS_EXPECTED,
    TRACK_ROLES_EXPECTED,
    UNTITLED_SCORE_TRUTH,
    SidecarServerHandle,
    StdlibWebSocketClient,
    build_synthetic_midi_bytes,
    find_free_port,
    inspect_midi_bytes,
)

pytestmark = [pytest.mark.tier1, pytest.mark.r2]

_MEDIUM_BEST_DIR = Path(r"D:\MidiMaster_Data\checkpoints\medium\best")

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


def _write_temp_tiny_checkpoint(ckpt_dir: Path, *, vocab_size: int = 852, seed: int = 123) -> Path:
    """Lazily import midimaster.model & safetensors inside test body to write a tiny checkpoint."""
    import torch
    from safetensors.torch import save_file

    from midimaster.model import MidiMasterModel, MidiModelConfig

    torch.manual_seed(seed)
    cfg = MidiModelConfig(
        vocab_size=vocab_size,
        n_layer=6,
        n_head=6,
        n_kv_head=6,
        n_embd=384,
        seq_len=1024,
        dropout=0.1,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = MidiMasterModel(cfg)
    model.eval()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights = {k: v.cpu() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(weights, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "step": 1,
                "val_loss": 1.0,
                "best_val": 1.0,
                "config": {
                    "vocab_size": cfg.vocab_size,
                    "n_layer": cfg.n_layer,
                    "n_head": cfg.n_head,
                    "n_kv_head": cfg.n_kv_head,
                    "n_embd": cfg.n_embd,
                    "seq_len": cfg.seq_len,
                    "dropout": cfg.dropout,
                    "rope_theta": cfg.rope_theta,
                    "tie_word_embeddings": cfg.tie_word_embeddings,
                },
            }
        ),
        encoding="utf-8",
    )
    return ckpt_dir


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


def _extract_job_result(job_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Return the final result dict from either top-level or nested `result` field."""
    if isinstance(job_payload.get("result"), dict):
        return job_payload["result"]
    return job_payload


# ===========================================================================
# Feature #10 — Localhost FastAPI HTTP + WS Service (6 tests)
# ===========================================================================


def test_r2_f10_t1_health_endpoint_contract(sidecar_server: SidecarServerHandle) -> None:
    """GET /health returns 200 with all required sidecar status and model metadata fields."""
    status_code, data = sidecar_server.get_json("/health")
    assert status_code == 200
    assert isinstance(data, dict)
    assert data["status"] == "ok"
    # "privateuseone" is PyTorch's device type for the DirectML backend.
    assert data["device"] in {"cpu", "cuda", "privateuseone"}
    assert data["model_loaded"] is True
    assert isinstance(data["is_fallback"], bool)
    assert data["checkpoint_path"] is None or isinstance(data["checkpoint_path"], str)
    assert data["vocab_size"] == 852
    assert data["profile"] in {"tiny", "small", "medium"}
    assert isinstance(data["active_jobs"], int) and data["active_jobs"] >= 0


def test_r2_f10_t1_presets_endpoint_contract(sidecar_server: SidecarServerHandle) -> None:
    """GET /presets returns 4 ensemble presets, 140 instruments (0..139), and 7 canonical roles."""
    status_code, data = sidecar_server.get_json("/presets")
    assert status_code == 200
    assert isinstance(data, dict)

    presets = data["presets"]
    assert isinstance(presets, list) and len(presets) >= 4
    preset_tokens = set()
    for p in presets:
        if isinstance(p, dict):
            for key in ("id", "name", "label", "key"):
                if p.get(key):
                    preset_tokens.add(str(p[key]).lower().replace("-", " ").replace("_", " "))
        else:
            preset_tokens.add(str(p).lower().replace("-", " ").replace("_", " "))
    for expected in ENSEMBLE_PRESETS_EXPECTED:
        norm = expected.lower().replace("-", " ").replace("_", " ")
        assert any(norm in tok or tok in norm for tok in preset_tokens), (
            f"Expected preset {expected!r} not found in {presets!r}"
        )

    instruments = data["instruments"]
    assert isinstance(instruments, list) and len(instruments) == 140
    by_id: Dict[int, str] = {}
    for idx, inst in enumerate(instruments):
        if isinstance(inst, dict):
            iid = int(inst.get("id", inst.get("inst_id", idx)))
            iname = str(inst.get("name", inst.get("label", "")))
        else:
            iid = idx
            iname = str(inst)
        by_id[iid] = iname
    assert set(by_id.keys()) == set(range(140))
    assert "piano" in by_id[0].lower()
    assert "drum" in by_id[128].lower()
    assert "erhu" in by_id[129].lower()
    assert "guzheng" in by_id[130].lower()

    roles = data["roles"]
    assert isinstance(roles, list) and len(roles) == 7
    role_names = [
        str(r.get("name", r.get("id", r.get("label", r))) if isinstance(r, dict) else r)
        for r in roles
    ]
    assert role_names == TRACK_ROLES_EXPECTED


def test_r2_f10_t1_cli_port_and_localhost_binding(fresh_sidecar_server: Any) -> None:
    """Sidecar binds to a custom ephemeral port passed via --port and responds on 127.0.0.1."""
    free_port = find_free_port()
    handle = fresh_sidecar_server(port=free_port)
    assert handle.port == free_port
    assert handle.base_url == f"http://127.0.0.1:{free_port}"
    status_code, data = handle.get_json("/health")
    assert status_code == 200
    assert data["status"] == "ok"
    assert data["vocab_size"] == 852


def test_r2_f10_t1_json_content_type_headers(sidecar_server: SidecarServerHandle) -> None:
    """GET /health and GET /presets both return application/json Content-Type headers."""
    for path in ("/health", "/presets"):
        resp = sidecar_server.get(path)
        assert resp.status_code == 200
        ctype = resp.headers.get("content-type", "").lower()
        assert "application/json" in ctype, f"{path} returned unexpected content-type: {ctype!r}"


def test_r2_f10_t1_concurrent_read_requests_stable(sidecar_server: SidecarServerHandle) -> None:
    """Concurrent GET /health and GET /presets requests complete cleanly without errors."""

    def _call(idx: int) -> Tuple[int, int, Dict[str, Any]]:
        path = "/health" if idx % 2 == 0 else "/presets"
        code, body = sidecar_server.get_json(path, timeout=20.0)
        return idx, code, body

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_call, range(8)))

    for idx, code, body in results:
        assert code == 200
        if idx % 2 == 0:
            assert body["vocab_size"] == 852
        else:
            assert len(body["instruments"]) == 140


def test_r2_f10_t1_multi_instance_port_isolation(fresh_sidecar_server: Any) -> None:
    """Two isolated sidecar instances run simultaneously on distinct localhost ports."""
    p1 = find_free_port()
    p2 = find_free_port()
    while p2 == p1:
        p2 = find_free_port()

    s1 = fresh_sidecar_server(port=p1)
    s2 = fresh_sidecar_server(port=p2)
    assert s1.port != s2.port

    c1, h1 = s1.get_json("/health")
    c2, h2 = s2.get_json("/health")
    assert c1 == 200 and c2 == 200
    assert h1["status"] == "ok" and h2["status"] == "ok"
    assert h1["vocab_size"] == 852 and h2["vocab_size"] == 852


# ===========================================================================
# Feature #11 — Checkpoint Hot-Loading & Fallback Init (6 tests)
# ===========================================================================


def test_r2_f11_t1_startup_default_fallback_valid(fresh_sidecar_server: Any) -> None:
    """Fresh sidecar initializes a valid 852-vocab model on boot (fallback when medium/best absent)."""
    handle = fresh_sidecar_server()
    code, data = handle.get_json("/health")
    assert code == 200
    assert data["model_loaded"] is True
    assert data["vocab_size"] == 852
    assert data["profile"] in {"tiny", "small", "medium"}
    if not _MEDIUM_BEST_DIR.is_dir():
        assert data["is_fallback"] is True
        assert data["checkpoint_path"] is None


def test_r2_f11_t1_load_fallback_tiny_profile(fresh_sidecar_server: Any) -> None:
    """POST /models/load initializes deterministic tiny fallback model on CPU."""
    handle = fresh_sidecar_server()
    resp = handle.post_json(
        "/models/load",
        {
            "ckpt_dir": None,
            "fallback": True,
            "profile": "tiny",
            "device": "cpu",
            "seed": 42,
        },
        timeout=60.0,
    )
    assert resp.status_code == 200, resp.text
    meta = resp.json()
    assert meta["model_loaded"] is True
    assert meta["is_fallback"] is True
    assert meta["profile"] == "tiny"
    assert meta["device"] == "cpu"
    assert meta["vocab_size"] == 852

    code, health = handle.get_json("/health")
    assert code == 200
    assert health["profile"] == "tiny"
    assert health["is_fallback"] is True
    assert health["vocab_size"] == 852


def test_r2_f11_t1_load_fallback_small_profile(fresh_sidecar_server: Any) -> None:
    """POST /models/load switches cleanly to small fallback profile and reflects it in /health."""
    handle = fresh_sidecar_server()
    resp = handle.post_json(
        "/models/load",
        {
            "ckpt_dir": None,
            "fallback": True,
            "profile": "small",
            "device": "cpu",
            "seed": 123,
        },
        timeout=60.0,
    )
    assert resp.status_code == 200, resp.text
    meta = resp.json()
    assert meta["model_loaded"] is True
    assert meta["profile"] == "small"
    assert meta["is_fallback"] is True
    assert meta["vocab_size"] == 852

    code, health = handle.get_json("/health")
    assert code == 200
    assert health["profile"] == "small"
    assert health["is_fallback"] is True


def test_r2_f11_t1_load_fallback_medium_profile(fresh_sidecar_server: Any) -> None:
    """POST /models/load initializes medium fallback profile with vocab_size=852."""
    handle = fresh_sidecar_server()
    resp = handle.post_json(
        "/models/load",
        {
            "ckpt_dir": None,
            "fallback": True,
            "profile": "medium",
            "device": "cpu",
            "seed": 7,
        },
        timeout=90.0,
    )
    assert resp.status_code == 200, resp.text
    meta = resp.json()
    assert meta["model_loaded"] is True
    assert meta["profile"] == "medium"
    assert meta["is_fallback"] is True
    assert meta["vocab_size"] == 852

    code, health = handle.get_json("/health")
    assert code == 200
    assert health["profile"] == "medium"


def test_r2_f11_t1_hot_load_checkpoint_strict_true(
    fresh_sidecar_server: Any,
    tmp_path: Path,
) -> None:
    """POST /models/load hot-loads a local 852-vocab safetensors checkpoint with is_fallback=False."""
    handle = fresh_sidecar_server()
    if _MEDIUM_BEST_DIR.is_dir() and (_MEDIUM_BEST_DIR / "model.safetensors").is_file():
        ckpt_dir = _MEDIUM_BEST_DIR
    else:
        ckpt_dir = _write_temp_tiny_checkpoint(tmp_path / "tiny_ckpt_852", vocab_size=852, seed=321)

    resp = handle.post_json(
        "/models/load",
        {
            "ckpt_dir": str(ckpt_dir),
            "fallback": False,
            "device": "cpu",
        },
        timeout=60.0,
    )
    assert resp.status_code == 200, resp.text
    meta = resp.json()
    assert meta["model_loaded"] is True
    assert meta["is_fallback"] is False
    assert meta["vocab_size"] == 852
    assert meta["checkpoint_path"] and ckpt_dir.name in str(meta["checkpoint_path"])

    code, health = handle.get_json("/health")
    assert code == 200
    assert health["is_fallback"] is False
    assert health["vocab_size"] == 852


def test_r2_f11_t1_deterministic_seed_reload_reproducible(fresh_sidecar_server: Any) -> None:
    """Reloading fallback tiny model with identical seed produces identical generation outputs."""
    handle = fresh_sidecar_server()
    load_payload = {
        "ckpt_dir": None,
        "fallback": True,
        "profile": "tiny",
        "device": "cpu",
        "seed": 777,
    }
    gen_payload = {
        "mode": "new_arrangement",
        "bars": 2,
        "bpm": 110.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": None,
        "chords": ["C", "G"],
        "target_slot_idx": None,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="INFILL"),
        ],
        "sampling": {
            "temperature": 0.8,
            "top_p": 0.94,
            "top_k": 40,
            "density": "MED",
            "density_bias": 0.0,
            "chord_bias": 1.0,
            "expression_depth": 1.0,
            "seed": 777,
        },
        "async_job": False,
    }

    r1 = handle.post_json("/models/load", load_payload, timeout=60.0)
    assert r1.status_code == 200, r1.text
    g1 = handle.post_json("/generate", gen_payload, timeout=120.0)
    assert g1.status_code == 200, g1.text
    d1 = g1.json()

    r2 = handle.post_json("/models/load", load_payload, timeout=60.0)
    assert r2.status_code == 200, r2.text
    g2 = handle.post_json("/generate", gen_payload, timeout=120.0)
    assert g2.status_code == 200, g2.text
    d2 = g2.json()

    assert d1["tokens_generated"] > 0
    assert d1["tokens_generated"] == d2["tokens_generated"]

    notes1 = [
        (int(n["start_ticks"]), int(n["pitch"]), int(n["velocity"]))
        for s in d1["slots"]
        for n in s["notes"]
    ]
    notes2 = [
        (int(n["start_ticks"]), int(n["pitch"]), int(n["velocity"]))
        for s in d2["slots"]
        for n in s["notes"]
    ]
    assert notes1 == notes2


# ===========================================================================
# Feature #12 — MIDI Import & Slot Analysis Endpoint (6 tests)
# ===========================================================================


def test_r2_f12_t1_import_multipart_untitled_score(
    sidecar_server: SidecarServerHandle,
    untitled_score_path: Path,
) -> None:
    """POST /midi/import multipart on Untitled_score.mid extracts exact BPM, 2/4, 116 bars, 12 slots."""
    raw = untitled_score_path.read_bytes()
    resp = sidecar_server.post_multipart(
        "/midi/import",
        field_name="file",
        filename="Untitled_score.mid",
        content=raw,
        timeout=60.0,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert abs(float(data["bpm"]) - UNTITLED_SCORE_TRUTH["primary_bpm"]) < 0.1
    assert str(data["time_sig"]).replace("/", "_") == "2_4"
    assert int(data["ticks_per_beat"]) == UNTITLED_SCORE_TRUTH["ticks_per_beat"]
    assert int(data["total_bars"]) == UNTITLED_SCORE_TRUTH["total_bars"]
    assert len(data["detected_chords"]) == UNTITLED_SCORE_TRUTH["total_bars"]

    slots = data["slots"]
    assert len(slots) == UNTITLED_SCORE_TRUTH["non_empty_track_count"]
    assert all(str(s.get("label", "")).lower() != "women" for s in slots)
    assert sum(len(s["notes"]) for s in slots) == UNTITLED_SCORE_TRUTH["total_notes"]
    channels = [_slot_ch(s) for s in slots]
    assert len(set(channels)) == len(slots)


def test_r2_f12_t1_import_preserves_duplicate_inst_ids(
    sidecar_server: SidecarServerHandle,
    untitled_score_path: Path,
) -> None:
    """POST /midi/import keeps duplicate Piano (0) and Guzheng (130) tracks on distinct channels."""
    resp = sidecar_server.post_multipart(
        "/midi/import",
        field_name="file",
        filename="Untitled_score.mid",
        content=untitled_score_path.read_bytes(),
        timeout=60.0,
    )
    assert resp.status_code == 200, resp.text
    slots = resp.json()["slots"]

    pianos = [s for s in slots if int(s["inst_id"]) == 0]
    guzhengs = [s for s in slots if int(s["inst_id"]) == 130]
    assert len(pianos) == 2
    assert len(guzhengs) == 2

    slot_indices = [int(s["slot_idx"]) for s in slots]
    assert slot_indices == list(range(len(slots)))

    channels = [_slot_ch(s) for s in slots]
    assert len(set(channels)) == len(slots)
    assert all(1 <= ch <= 16 and ch != 10 for ch in channels)


def test_r2_f12_t1_import_json_file_path(
    sidecar_server: SidecarServerHandle,
    untitled_score_path: Path,
) -> None:
    """POST /midi/import JSON file_path mode matches multipart extraction on Untitled_score.mid."""
    resp = sidecar_server.post_json(
        "/midi/import",
        {"file_path": str(untitled_score_path)},
        timeout=60.0,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert abs(float(data["bpm"]) - 80.0) < 0.1
    assert str(data["time_sig"]).replace("/", "_") == "2_4"
    assert int(data["total_bars"]) == 116
    assert len(data["slots"]) == 12
    assert sum(len(s["notes"]) for s in data["slots"]) == 1774


def test_r2_f12_t1_import_synthetic_ch10_and_expression(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/import recognizes Ch 10 drums and extracts pitch_bends and sustain_pedals."""
    midi_bytes = build_synthetic_midi_bytes(
        [
            {
                "name": "Erhu",
                "channel": 1,
                "program": 110,
                "pitch_bends": [(120, -2048), (600, 2048)],
                "cc64": [(0, 127), (900, 0)],
            },
            {
                "name": "Piano",
                "channel": 2,
                "program": 0,
            },
            {
                "name": "Drum Kit",
                "is_drum": True,
                "program": 0,
            },
        ],
        bpm=108.0,
        time_sig=(4, 4),
        tpq=480,
        bars=4,
    )
    resp = sidecar_server.post_multipart(
        "/midi/import",
        field_name="file",
        filename="synthetic_expr.mid",
        content=midi_bytes,
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert abs(float(data["bpm"]) - 108.0) < 0.2
    assert str(data["time_sig"]).replace("/", "_") == "4_4"
    assert int(data["total_bars"]) == 4

    slots = data["slots"]
    assert len(slots) == 3

    drums = [s for s in slots if s.get("is_drum")]
    assert len(drums) == 1
    assert _slot_ch(drums[0]) == 10
    assert int(drums[0]["inst_id"]) == 128

    erhu = [s for s in slots if "erhu" in str(s.get("label", "")).lower()][0]
    assert len(erhu["pitch_bends"]) >= 2
    assert len(erhu["sustain_pedals"]) >= 2


def test_r2_f12_t1_detect_chords_cmaj_amin(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/detect-chords identifies C major and A minor triads across 2 bars."""
    tpb = 480
    bar_ticks = tpb * 4
    notes: List[Dict[str, Any]] = []
    for beat in range(4):
        for p in (60, 64, 67):  # Bar 0: C major
            notes.append(
                {
                    "start_ticks": beat * tpb,
                    "dur_ticks": 360,
                    "pitch": p,
                    "velocity": 90,
                    "bar": 0,
                    "pos_ticks": beat * tpb,
                    "source": "LOCK",
                }
            )
        for p in (57, 60, 64):  # Bar 1: A minor
            notes.append(
                {
                    "start_ticks": bar_ticks + beat * tpb,
                    "dur_ticks": 360,
                    "pitch": p,
                    "velocity": 90,
                    "bar": 1,
                    "pos_ticks": beat * tpb,
                    "source": "LOCK",
                }
            )

    resp = sidecar_server.post_json(
        "/midi/detect-chords",
        {
            "slots": [_make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="LOCK", notes=notes)],
            "total_bars": 2,
            "time_sig": "4_4",
            "ticks_per_beat": tpb,
        },
    )
    assert resp.status_code == 200, resp.text
    chords = resp.json()["detected_chords"]
    assert len(chords) == 2
    assert chords[0] in ("CHORD_C_maj", "C")
    assert chords[1] in ("CHORD_A_min", "Am")


def test_r2_f12_t1_detect_chords_ignores_muted_slots(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/detect-chords ignores MUTE slots when estimating per-bar harmony."""
    tpb = 480
    c_notes = _make_beat_notes([0], [60, 64, 67, 60], tpb=tpb)
    clash_notes = _make_beat_notes([0], [54, 58, 61, 54], tpb=tpb) + _make_beat_notes([0], [66, 70, 73, 66], tpb=tpb)
    resp = sidecar_server.post_json(
        "/midi/detect-chords",
        {
            "slots": [
                _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="LOCK", notes=c_notes),
                _make_slot(1, label="Muted Pad", inst_id=48, role_id=2, channel_1based=2, state="MUTE", notes=clash_notes),
            ],
            "total_bars": 1,
            "time_sig": "4_4",
            "ticks_per_beat": tpb,
        },
    )
    assert resp.status_code == 200, resp.text
    chords = resp.json()["detected_chords"]
    assert len(chords) == 1
    assert chords[0] in ("CHORD_C_maj", "C")


# ===========================================================================
# Feature #13 — Generation & Bar-Span/Track FIM Endpoints (6 tests)
# ===========================================================================


def test_r2_f13_t1_new_arrangement_sync_basic(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate sync new_arrangement produces completed result, metrics, and valid SMF."""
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
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="INFILL"),
            _make_slot(1, label="Bass", inst_id=33, role_id=5, channel_1based=2, state="INFILL"),
            _make_slot(2, label="Drum Kit", inst_id=128, role_id=6, channel_1based=10, state="INFILL", is_drum=True),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }
    resp = sidecar_server.post_json("/generate", payload, timeout=120.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert isinstance(data["job_id"], str) and len(data["job_id"]) > 0
    assert data["status"] == "completed"
    assert float(data["elapsed_ms"]) > 0.0
    assert int(data["tokens_generated"]) > 0
    assert float(data["tokens_per_sec"]) > 0.0
    assert isinstance(data["quality_report"], dict)
    assert isinstance(data["slots"], list) and len(data["slots"]) == 3

    midi_raw = base64.b64decode(data["midi_base64"])
    info = inspect_midi_bytes(midi_raw)
    assert info["total_notes"] > 0
    assert abs(info["primary_bpm"] - 100.0) < 0.2


def test_r2_f13_t1_new_arrangement_forced_extended_slash_chords(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate enforces extended/slash chord sequence mapped to canonical CHORD_* tokens."""
    payload = {
        "mode": "new_arrangement",
        "bars": 4,
        "bpm": 96.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": False,
        "mask_span": None,
        "chords": ["Am7", "Fmaj7", "Cadd9", "G/B"],
        "target_slot_idx": None,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="INFILL"),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }
    resp = sidecar_server.post_json("/generate", payload, timeout=120.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["chords_used"][:4] == [
        "CHORD_A_min7",
        "CHORD_F_maj7",
        "CHORD_C_maj",
        "CHORD_G_maj",
    ]


def test_r2_f13_t1_fim_infill_bar_span_preserves_context(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate fim_infill infills [1..2] on target_slot_idx while preserving context & LOCK tracks."""
    tpb = 480
    bar_ticks = tpb * 4
    lock_notes = _make_beat_notes([0, 1, 2, 3], [48, 55, 60, 64], tpb=tpb)
    ctx_notes = _make_beat_notes([0, 3], [72, 74, 76, 79], tpb=tpb)

    payload = {
        "mode": "fim_infill",
        "bars": 4,
        "bpm": 120.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": {"bar_start": 1, "bar_end": 2},
        "chords": ["C", "Am", "F", "G"],
        "target_slot_idx": 1,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="LOCK", notes=lock_notes),
            _make_slot(1, label="Violin", inst_id=40, role_id=0, channel_1based=2, state="INFILL", notes=ctx_notes),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }
    resp = sidecar_server.post_json("/generate", payload, timeout=120.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["chord_conditioning"]["source"] == "manual_progression"
    slots = {int(s["slot_idx"]): s for s in data["slots"]}

    got_lock = [(int(n["start_ticks"]), int(n["pitch"]), int(n["velocity"])) for n in slots[0]["notes"]]
    want_lock = [(int(n["start_ticks"]), int(n["pitch"]), int(n["velocity"])) for n in lock_notes]
    assert got_lock == want_lock

    target_notes = slots[1]["notes"]
    bar0_got = [(int(n["start_ticks"]), int(n["pitch"]), int(n["velocity"])) for n in target_notes if int(n["start_ticks"]) < bar_ticks]
    bar3_got = [(int(n["start_ticks"]), int(n["pitch"]), int(n["velocity"])) for n in target_notes if int(n["start_ticks"]) >= 3 * bar_ticks]
    bar0_want = [(int(n["start_ticks"]), int(n["pitch"]), int(n["velocity"])) for n in ctx_notes if int(n["start_ticks"]) < bar_ticks]
    bar3_want = [(int(n["start_ticks"]), int(n["pitch"]), int(n["velocity"])) for n in ctx_notes if int(n["start_ticks"]) >= 3 * bar_ticks]
    assert bar0_got == bar0_want
    assert bar3_got == bar3_want

    infilled_span = [n for n in target_notes if bar_ticks <= int(n["start_ticks"]) < 3 * bar_ticks]
    assert len(infilled_span) > 0


def test_r2_f13_t1_ranked_infill_variants_multitarget(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate with variants=true returns 3 ranked, polished options for multiple targets.

    This is the Phase-4 contract used by the Standalone UI: the user ticks more than
    one instrument, and the Sidecar answers with the best-first variant list while
    keeping the legacy top-level slots/midi_base64 keys pointing at the best one.
    """
    tpb = 480
    bar_ticks = tpb * 4
    lock_notes = _make_beat_notes([0, 1, 2, 3], [48, 55, 60, 64], tpb=tpb)
    payload = {
        "mode": "fim_infill",
        "bars": 4,
        "bpm": 112.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": {"bar_start": 1, "bar_end": 2},
        "chords": ["C", "Am", "F", "G"],
        "target_slot_idx": 1,
        "target_slot_idxs": [1, 2],
        "n_variants": 3,
        "variants": True,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="LOCK", notes=lock_notes),
            _make_slot(1, label="Violin", inst_id=40, role_id=0, channel_1based=2, state="INFILL"),
            _make_slot(2, label="Erhu", inst_id=129, role_id=0, channel_1based=3, state="INFILL"),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }
    resp = sidecar_server.post_json("/generate", payload, timeout=180.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["mode"] == "infill_variants"
    assert data["chord_conditioning"]["source"] == "manual_progression"
    assert data["best_variant_index"] == 0
    assert data["target_slot_idxs"] == [1, 2]
    assert len(data["variants"]) == 3

    scores = [float(v["score"]) for v in data["variants"]]
    assert scores == sorted(scores, reverse=True)

    for variant in data["variants"]:
        slots = {int(s["slot_idx"]): s for s in variant["slots"]}
        assert set(slots) == {0, 1, 2}
        assert slots[0]["notes"] == lock_notes  # LOCK context preserved verbatim
        assert slots[1]["state"] == "INFILL" and slots[2]["state"] == "INFILL"
        assert int(variant["generated_note_count"]) == len(slots[1]["notes"]) + len(slots[2]["notes"])
        assert len(base64.b64decode(variant["midi_base64"])) > 0

    best = data["variants"][0]
    assert [(s["slot_idx"], len(s["notes"])) for s in data["slots"]] == [
        (s["slot_idx"], len(s["notes"])) for s in best["slots"]
    ]
    assert data["midi_base64"] == best["midi_base64"]
    assert data["quality_report"]["channel_collisions"] == 0


def test_standalone_infill_defaults_to_three_variants(sidecar_server: SidecarServerHandle) -> None:
    payload = {
        "mode": "infill", "bars": 1, "time_sig": "4_4",
        "target_slot_idx": 1, "mask_span": {"bar_start": 0, "bar_end": 0},
        "slots": [
            _make_slot(0, inst_id=0, channel_1based=1, state="LOCK",
                       notes=_make_beat_notes([0], [60])),
            _make_slot(1, inst_id=40, channel_1based=2, state="INFILL"),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
    }
    response = sidecar_server.post_json("/generate", payload, timeout=180.0)
    assert response.status_code == 200, response.text
    data = response.json()
    assert len(data["variants"]) == 3
    assert data["slots"] == data["variants"][0]["slots"]
    assert data["midi_base64"] == data["variants"][0]["midi_base64"]


def test_r2_f13_t1_fim_infill_single_track_drum_regen(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate fim_infill regenerates Ch 10 drum slot while keeping LOCK Piano intact."""
    piano_notes = _make_beat_notes([0, 1, 2, 3], [60, 64, 67, 72])
    payload = {
        "mode": "fim_infill",
        "bars": 4,
        "bpm": 116.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": False,
        "mask_span": {"bar_start": 0, "bar_end": 3},
        "chords": ["C", "G", "Am", "F"],
        "target_slot_idx": 1,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="LOCK", notes=piano_notes),
            _make_slot(1, label="Drum Kit", inst_id=128, role_id=6, channel_1based=10, state="INFILL", is_drum=True),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }
    resp = sidecar_server.post_json("/generate", payload, timeout=120.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    slots = {int(s["slot_idx"]): s for s in data["slots"]}

    assert len(slots[0]["notes"]) == len(piano_notes)
    assert slots[1]["is_drum"] is True
    assert _slot_ch(slots[1]) == 10
    assert len(slots[1]["notes"]) > 0

    info = inspect_midi_bytes(base64.b64decode(data["midi_base64"]))
    assert info["has_ch10_drums"] is True


def test_r2_f13_t1_mute_excluded_and_duplicate_inst_preserved(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate preserves duplicate inst_id slots on distinct channels and excludes MUTE slots."""
    muted_notes = _make_beat_notes([0, 1, 2, 3], [55, 59, 62, 67])
    payload = {
        "mode": "new_arrangement",
        "bars": 4,
        "bpm": 104.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": None,
        "chords": ["C", "G", "Am", "F"],
        "target_slot_idx": None,
        "slots": [
            _make_slot(0, label="Piano Lead", inst_id=0, role_id=0, channel_1based=1, state="INFILL"),
            _make_slot(1, label="Piano Comp", inst_id=0, role_id=3, channel_1based=2, state="INFILL"),
            _make_slot(2, label="Strings Muted", inst_id=48, role_id=2, channel_1based=3, state="MUTE", notes=muted_notes),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": False,
    }
    resp = sidecar_server.post_json("/generate", payload, timeout=120.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()

    pianos = [s for s in data["slots"] if int(s["inst_id"]) == 0 and s["state"] != "MUTE"]
    assert len(pianos) == 2
    assert {_slot_ch(s) for s in pianos} == {1, 2}

    info = inspect_midi_bytes(base64.b64decode(data["midi_base64"]))
    assert info["note_channel_collisions"] == 0
    assert 3 not in info["note_channels_used"]


def test_r2_f13_t1_expression_depth_zero_suppresses_bends(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate respects expression_depth=0.0 by emitting zero pitch bends on active slots."""
    payload = {
        "mode": "new_arrangement",
        "bars": 2,
        "bpm": 100.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": None,
        "chords": ["C", "G"],
        "target_slot_idx": None,
        "slots": [
            _make_slot(0, label="Erhu", inst_id=129, role_id=0, channel_1based=1, state="INFILL"),
            _make_slot(1, label="Piano", inst_id=0, role_id=3, channel_1based=2, state="INFILL"),
        ],
        "sampling": {
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 20,
            "density": "HIGH",
            "density_bias": 0.5,
            "chord_bias": 1.5,
            "expression_depth": 0.0,
            "seed": 99,
        },
        "async_job": False,
    }
    resp = sidecar_server.post_json("/generate", payload, timeout=120.0)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "completed"
    for slot in data["slots"]:
        assert slot["pitch_bends"] == []


# ===========================================================================
# Feature #14 — Multi-Channel `.mid` Export (Full & Active Track) (6 tests)
# ===========================================================================


def _export_sample_slots() -> List[Dict[str, Any]]:
    return [
        _make_slot(
            0,
            label="Erhu",
            inst_id=129,
            role_id=0,
            channel_1based=1,
            state="LOCK",
            notes=_make_beat_notes([0, 1], [69, 71, 72, 74]),
        ),
        _make_slot(
            1,
            label="Piano",
            inst_id=0,
            role_id=3,
            channel_1based=2,
            state="LOCK",
            notes=_make_beat_notes([0, 1], [60, 64, 67, 64]),
        ),
        _make_slot(
            2,
            label="Drum Kit",
            inst_id=128,
            role_id=6,
            channel_1based=10,
            state="LOCK",
            is_drum=True,
            notes=_make_beat_notes([0, 1], [36, 42, 38, 42]),
        ),
    ]


def test_r2_f14_t1_export_full_smf_type1_and_channels(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export returns valid SMF Type-1 audio/midi preserving channels and GM programs."""
    resp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": _export_sample_slots(),
            "bpm": 92.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
            "slot_idx": None,
        },
    )
    assert resp.status_code == 200, resp.text
    assert "audio/midi" in resp.headers.get("content-type", "").lower()
    assert resp.body.startswith(b"MThd")

    info = inspect_midi_bytes(resp.body)
    assert info["smf_type"] == 1
    assert info["ticks_per_beat"] == 480
    assert abs(info["primary_bpm"] - 92.0) < 0.1
    assert info["note_channels_used"] == [1, 2, 10]
    assert info["note_channel_collisions"] == 0

    ch_progs: Dict[int, int] = {}
    for tr in info["tracks"]:
        ch_progs.update(tr["programs"])
    assert ch_progs[1] == 110  # Erhu -> GM Fiddle 110
    assert ch_progs[2] == 0    # Acoustic Grand Piano -> 0


def test_r2_f14_t1_export_active_track_only_slot_idx(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export with slot_idx exports only the requested single active track."""
    slots = _export_sample_slots()
    resp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": slots,
            "bpm": 92.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
            "slot_idx": 1,
        },
    )
    assert resp.status_code == 200, resp.text
    info = inspect_midi_bytes(resp.body)
    assert info["non_empty_track_count"] == 1
    assert info["note_channels_used"] == [2]
    assert info["total_notes"] == len(slots[1]["notes"])


def test_r2_f14_t1_export_duplicate_inst_ids_distinct_channels(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export writes duplicate inst_id slots as separate tracks on distinct channels."""
    slots = [
        _make_slot(0, label="Piano A", inst_id=0, role_id=0, channel_1based=3, notes=_make_beat_notes([0], [60, 64, 67, 72])),
        _make_slot(1, label="Piano B", inst_id=0, role_id=3, channel_1based=11, notes=_make_beat_notes([0], [48, 52, 55, 60])),
        _make_slot(2, label="Guzheng A", inst_id=130, role_id=1, channel_1based=5, notes=_make_beat_notes([0], [72, 74, 76, 79])),
        _make_slot(3, label="Guzheng B", inst_id=130, role_id=3, channel_1based=7, notes=_make_beat_notes([0], [60, 62, 64, 67])),
    ]
    resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": slots, "bpm": 88.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert resp.status_code == 200, resp.text
    info = inspect_midi_bytes(resp.body)
    assert info["non_empty_track_count"] == 4
    assert info["note_channels_used"] == [3, 5, 7, 11]
    assert info["note_channel_collisions"] == 0


def test_r2_f14_t1_export_preserves_cc64_and_pitch_bends(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export preserves sustain pedal CC64 and pitchwheel bends on the target channel."""
    slots = [
        _make_slot(
            0,
            label="Erhu",
            inst_id=129,
            role_id=0,
            channel_1based=4,
            notes=_make_beat_notes([0, 1], [69, 71, 72, 74]),
            pitch_bends=[{"time_ticks": 120, "value": -4096}, {"time_ticks": 600, "value": 4096}],
            sustain_pedals=[{"time_ticks": 0, "value": 127}, {"time_ticks": 1800, "value": 0}],
        ),
    ]
    resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": slots, "bpm": 100.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert resp.status_code == 200, resp.text
    info = inspect_midi_bytes(resp.body)
    assert info["total_pitch_bends"] == 2
    assert info["total_cc64"] == 2
    assert info["stuck_pedal_tracks"] == 0
    assert info["note_channels_used"] == [4]


def test_r2_f14_t1_export_excludes_muted_slots_in_full_mode(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export with slot_idx=None excludes MUTE slots from the exported SMF."""
    slots = [
        _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="LOCK", notes=_make_beat_notes([0], [60, 64, 67, 72])),
        _make_slot(1, label="Muted Synth", inst_id=88, role_id=2, channel_1based=4, state="MUTE", notes=_make_beat_notes([0], [48, 52, 55, 60])),
    ]
    resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": slots, "bpm": 120.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert resp.status_code == 200, resp.text
    info = inspect_midi_bytes(resp.body)
    assert info["note_channels_used"] == [1]
    assert 4 not in info["note_channels_used"]


def test_r2_f14_t1_export_all_16_channels_full_capacity(sidecar_server: SidecarServerHandle) -> None:
    """POST /midi/export supports 15 melodic slots + 1 Ch 10 drum slot with zero channel collisions."""
    slots: List[Dict[str, Any]] = []
    melodic_chs = [c for c in range(1, 17) if c != 10]
    for idx, ch in enumerate(melodic_chs):
        slots.append(
            _make_slot(
                idx,
                label=f"Voice {idx + 1}",
                inst_id=idx,
                role_id=3,
                channel_1based=ch,
                state="LOCK",
                notes=_make_beat_notes([0], [60 + (idx % 12)]),
            )
        )
    slots.append(
        _make_slot(
            15,
            label="Drum Kit",
            inst_id=128,
            role_id=6,
            channel_1based=10,
            state="LOCK",
            is_drum=True,
            notes=_make_beat_notes([0], [36, 38, 42, 38]),
        )
    )
    resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": slots, "bpm": 120.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert resp.status_code == 200, resp.text
    info = inspect_midi_bytes(resp.body)
    assert info["non_empty_track_count"] == 16
    assert info["note_channels_used"] == list(range(1, 17))
    assert info["note_channel_collisions"] == 0
    assert info["has_ch10_drums"] is True


# ===========================================================================
# Feature #15 — Progress & Throughput Streaming (6 tests)
# ===========================================================================


def _async_generate_payload(bars: int = 4) -> Dict[str, Any]:
    return {
        "mode": "new_arrangement",
        "bars": bars,
        "bpm": 100.0,
        "time_sig": "4_4",
        "scale": "MAJOR",
        "root_pc": 0,
        "scale_lock": True,
        "mask_span": None,
        "chords": None,
        "target_slot_idx": None,
        "slots": [
            _make_slot(0, label="Piano", inst_id=0, role_id=3, channel_1based=1, state="INFILL"),
            _make_slot(1, label="Bass", inst_id=33, role_id=5, channel_1based=2, state="INFILL"),
        ],
        "sampling": dict(_DEFAULT_SAMPLING),
        "async_job": True,
    }


def test_r2_f15_t1_async_generate_poll_to_completed(sidecar_server: SidecarServerHandle) -> None:
    """POST /generate with async_job=True queues a job and GET /jobs/{id} reaches completed."""
    resp = sidecar_server.post_json("/generate", _async_generate_payload(bars=4), timeout=30.0)
    assert resp.status_code in (200, 202), resp.text
    init = resp.json()
    job_id = init["job_id"]
    assert isinstance(job_id, str) and len(job_id) > 0
    assert init["status"] in {"queued", "running", "completed"}

    final = _poll_job_until_terminal(sidecar_server, job_id, timeout=120.0)
    assert final["status"] == "completed"
    res = _extract_job_result(final)
    assert int(res["tokens_generated"]) > 0
    assert float(res["tokens_per_sec"]) > 0.0
    assert len(res["slots"]) == 2
    info = inspect_midi_bytes(base64.b64decode(res["midi_base64"]))
    assert info["total_notes"] > 0


def test_r2_f15_t1_ws_progress_frames_monotonic_until_completed(sidecar_server: SidecarServerHandle) -> None:
    """WS /ws/jobs/{id} emits monotonic progress frames ending with status=completed."""
    resp = sidecar_server.post_json("/generate", _async_generate_payload(bars=4), timeout=30.0)
    assert resp.status_code in (200, 202), resp.text
    job_id = resp.json()["job_id"]

    frames = sidecar_server.ws_collect(f"/ws/jobs/{job_id}", timeout=120.0)
    assert len(frames) >= 1
    assert frames[-1]["status"] == "completed"

    prev_tokens = -1
    prev_elapsed = -1.0
    for frame in frames:
        assert frame["job_id"] == job_id
        assert frame["status"] in {"queued", "running", "completed"}
        toks = int(frame["tokens_generated"])
        elapsed = float(frame["elapsed_ms"])
        assert toks >= 0 and toks >= prev_tokens
        assert elapsed >= 0.0 and elapsed >= prev_elapsed
        assert int(frame["bars_done"]) >= 0
        assert float(frame["tokens_per_sec"]) >= 0.0
        prev_tokens = toks
        prev_elapsed = elapsed


def test_r2_f15_t1_ws_and_job_result_throughput_fields(sidecar_server: SidecarServerHandle) -> None:
    """Terminal WS frame and GET /jobs/{id} expose throughput metrics and valid MIDI output."""
    resp = sidecar_server.post_json("/generate", _async_generate_payload(bars=4), timeout=30.0)
    assert resp.status_code in (200, 202), resp.text
    job_id = resp.json()["job_id"]

    frames = sidecar_server.ws_collect(f"/ws/jobs/{job_id}", timeout=120.0)
    term = frames[-1]
    assert term["status"] == "completed"
    assert int(term["tokens_generated"]) > 0
    assert int(term["max_tokens"]) > 0
    assert int(term["total_bars"]) >= 1
    assert float(term["tokens_per_sec"]) > 0.0
    assert float(term["elapsed_ms"]) > 0.0

    code, job_data = sidecar_server.get_json(f"/jobs/{job_id}")
    assert code == 200
    res = _extract_job_result(job_data)
    assert isinstance(res["slots"], list) and len(res["slots"]) == 2
    assert inspect_midi_bytes(base64.b64decode(res["midi_base64"]))["total_notes"] > 0


def test_r2_f15_t1_cancel_running_job_http(sidecar_server: SidecarServerHandle) -> None:
    """POST /jobs/{id}/cancel cancels an active 32-bar job and transitions status to cancelled."""
    payload = _async_generate_payload(bars=32)
    payload["slots"].append(
        _make_slot(2, label="Violin", inst_id=40, role_id=0, channel_1based=3, state="INFILL")
    )
    resp = sidecar_server.post_json("/generate", payload, timeout=30.0)
    assert resp.status_code in (200, 202), resp.text
    job_id = resp.json()["job_id"]

    cancel_resp = sidecar_server.post_json(f"/jobs/{job_id}/cancel", {}, timeout=15.0)
    assert cancel_resp.status_code == 200, cancel_resp.text
    cancel_data = cancel_resp.json()
    assert cancel_data["job_id"] == job_id
    assert cancel_data["status"] == "cancelled"

    final = _poll_job_until_terminal(sidecar_server, job_id, timeout=30.0)
    assert final["status"] == "cancelled"


def test_r2_f15_t1_ws_observes_cancelled_terminal_frame(sidecar_server: SidecarServerHandle) -> None:
    """WS /ws/jobs/{id} terminates with status=cancelled when job cancellation is triggered."""
    payload = _async_generate_payload(bars=32)
    payload["slots"].append(
        _make_slot(2, label="Violin", inst_id=40, role_id=0, channel_1based=3, state="INFILL")
    )
    resp = sidecar_server.post_json("/generate", payload, timeout=30.0)
    assert resp.status_code in (200, 202), resp.text
    job_id = resp.json()["job_id"]

    frames: List[Dict[str, Any]] = []
    with StdlibWebSocketClient(sidecar_server.ws_url(f"/ws/jobs/{job_id}"), timeout=20.0) as ws:
        cancel_resp = sidecar_server.post_json(f"/jobs/{job_id}/cancel", {}, timeout=15.0)
        assert cancel_resp.status_code == 200, cancel_resp.text
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            msg = ws.recv_json()
            if msg is None:
                break
            if isinstance(msg, dict):
                frames.append(msg)
                if msg.get("status") in ("cancelled", "completed", "failed"):
                    break

    assert len(frames) >= 1
    assert frames[-1]["status"] == "cancelled"


def test_r2_f15_t1_health_active_jobs_returns_to_zero(sidecar_server: SidecarServerHandle) -> None:
    """GET /health reports active_jobs == 0 after an async generation job completes."""
    resp = sidecar_server.post_json("/generate", _async_generate_payload(bars=2), timeout=30.0)
    assert resp.status_code in (200, 202), resp.text
    job_id = resp.json()["job_id"]
    final = _poll_job_until_terminal(sidecar_server, job_id, timeout=120.0)
    assert final["status"] == "completed"

    code, health = sidecar_server.get_json("/health")
    assert code == 200
    assert health["active_jobs"] == 0
