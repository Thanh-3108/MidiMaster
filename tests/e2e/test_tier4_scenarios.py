"""Tier 4 Real-World Application Scenarios Opaque-Box E2E Tests (12 Scenarios).

Exercises end-to-end studio, sidecar, ML, and VST3/UI workflows across R1, R2, and R3:
  1. Untitled_score.mid import -> AI Drum & Counter-Arp Bar-Span FIM -> forced chords -> export
  2. East-West Cinematic 13-track full arrangement generation & multi-channel export
  3. Chinese Folk Quintet arrangement + multi-track Bar-Span FIM regeneration
  4. Modern C-Pop Ballad LOCK/INFILL/MUTE + CC64/PitchBend + Full vs Active Track export
  5. Sidecar checkpoint hot-loading + deterministic fallback + WS streaming + cancel/retry
  6. VST3 host session (AudioPlayHead sync, multi-block processBlock, state persistence, SF2/fallback)
  7. 4-Zone 1120x720 Studio Dark UI E2E (presets, Untitled_score.mid drag-in, Regen, drag-out)
  8. Non-4/4 time signatures (3/4 & 6/8) multi-track import, Bar-Span FIM, and scratch generation
  9. 16-channel max-slot ensemble stress test (15 melodic + Ch 10 drums)
 10. VST3 offline/unreachable sidecar graceful degradation
 11. strict=True small (24M) & medium (101.3M) checkpoint compatibility + inference & sidecar load
 12. Sequential multi-span iterative FIM composition preserving prior edits

Top-level imports are strictly restricted to Python stdlib, `mido`, `pytest`,
and `tests.e2e.helpers` so `--collect-only` works cleanly regardless of optional
runtime modules (`midimaster`, `torch`, `yaml`, `safetensors`, `sidecar`, `plugin`).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import socket
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mido
import pytest

from tests.e2e.helpers import (
    ENSEMBLE_PRESETS_EXPECTED,
    TRACK_ROLES_EXPECTED,
    UI_SPEC_CONSTANTS,
    UNTITLED_SCORE_TRUTH,
    build_synthetic_midi_bytes,
    find_free_port,
    inspect_midi_bytes,
    validate_ui_geometry,
)


# ---------------------------------------------------------------------------
# Local Lazy Helpers (no top-level midimaster/torch/yaml/safetensors imports)
# ---------------------------------------------------------------------------


def _assert_ui_payload_complete(ui_data: Dict[str, Any]) -> None:
    """Validate 1120x720 4-zone geometry AND require non-empty zone3_split/zone3 & colors."""
    validate_ui_geometry(ui_data)
    assert bool(ui_data.get("zone3_split") or ui_data.get("zone3")), (
        f"Expected non-empty zone3_split/zone3 in UI probe payload: {ui_data!r}"
    )
    assert bool(ui_data.get("colors")), (
        f"Expected non-empty Studio Dark colors in UI probe payload: {ui_data!r}"
    )


def _vst3_probe_args(host_bin: Path, bundle: Path, extra_flags: List[str]) -> List[str]:
    if host_bin.name.lower() == "vst3hosttest.exe":
        return [str(bundle), *extra_flags]
    return ["--vst3", str(bundle), *extra_flags]


def _extract_json_payload(stdout_text: str) -> Dict[str, Any]:
    stripped = (stdout_text or "").strip()
    assert stripped, "Probe produced empty stdout"
    try:
        data = json.loads(stripped)
    except ValueError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        assert start != -1 and end > start, f"Could not extract JSON from stdout: {stripped[:400]!r}"
        data = json.loads(stripped[start : end + 1])
    assert isinstance(data, dict)
    return data


def _extract_job_result(job_payload: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(job_payload.get("result"), dict):
        return job_payload["result"]
    return job_payload


def _poll_job_until_terminal(
    handle: Any,
    job_id: str,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    import time

    deadline = time.monotonic() + timeout
    last_data: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        code, data = handle.get_json(f"/jobs/{job_id}", timeout=15.0)
        assert code == 200, f"GET /jobs/{job_id} returned {code}: {data}"
        last_data = data
        if data.get("status") in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.25)
    pytest.fail(f"Job {job_id} did not reach terminal state within {timeout}s; last={last_data}")


def _build_preset_sidecar_slots(preset_key: str, state: str = "INFILL") -> List[Dict[str, Any]]:
    from midimaster.generate import ENSEMBLE_PRESETS
    from midimaster.instruments import IMAGE_ENSEMBLE_PRESET, ROLE_TO_ID, get_instrument_name
    from midimaster.routing import DRUM_CHANNEL, MELODIC_CHANNELS

    items = ENSEMBLE_PRESETS.get(preset_key, IMAGE_ENSEMBLE_PRESET)
    slots: List[Dict[str, Any]] = []
    mel_idx = 0
    for idx, item in enumerate(items):
        iid = int(item["inst_id"])  # type: ignore[arg-type]
        is_drum = bool(item.get("is_drum", iid == 128))
        role_name = str(item.get("role", "ACCOMPANIMENT"))
        role_id = ROLE_TO_ID[role_name]
        if is_drum:
            ch = DRUM_CHANNEL
        else:
            ch = MELODIC_CHANNELS[mel_idx % len(MELODIC_CHANNELS)]
            mel_idx += 1
        slots.append(
            {
                "slot_idx": idx,
                "label": str(item.get("label", get_instrument_name(iid))),
                "inst_id": iid,
                "role_id": role_id,
                "channel_1based": ch,
                "state": state,
                "is_drum": is_drum,
                "notes": [],
                "pitch_bends": [],
                "sustain_pedals": [],
            }
        )
    return slots


def _save_profile_safetensors_ckpt(
    ckpt_dir: Path,
    default_config_path: Path,
    profile_name: str,
    seed: int,
) -> Tuple[Any, Any, Dict[str, Any]]:
    import torch
    import yaml
    from safetensors.torch import save_file
    from midimaster.model import build_model_from_profile
    from midimaster.tokenizer import MidiMasterTokenizer

    cfg_yaml = yaml.safe_load(default_config_path.read_text(encoding="utf-8"))
    tok = MidiMasterTokenizer()
    torch.manual_seed(seed)
    model = build_model_from_profile(cfg_yaml["model_profiles"][profile_name], tok.vocab_size)
    model.eval()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Omit tied lm_head.weight when saving safetensors
    weights = {k: v.cpu() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(weights, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "step": 1,
                "val_loss": 1.0,
                "best_val": 1.0,
                "config": {
                    "vocab_size": model.cfg.vocab_size,
                    "n_layer": model.cfg.n_layer,
                    "n_head": model.cfg.n_head,
                    "n_kv_head": model.cfg.n_kv_head,
                    "n_embd": model.cfg.n_embd,
                    "seq_len": model.cfg.seq_len,
                    "dropout": model.cfg.dropout,
                    "rope_theta": model.cfg.rope_theta,
                    "tie_word_embeddings": model.cfg.tie_word_embeddings,
                },
            }
        ),
        encoding="utf-8",
    )
    return model, tok, cfg_yaml


def _note_sig_list(notes: Sequence[Dict[str, Any]], bar_start: Optional[int] = None, bar_end: Optional[int] = None, bar_ticks: int = 1920) -> List[Tuple[int, int, int, int]]:
    out: List[Tuple[int, int, int, int]] = []
    for n in notes:
        st = int(n["start_ticks"])
        if bar_start is not None and st < bar_start * bar_ticks:
            continue
        if bar_end is not None and st >= (bar_end + 1) * bar_ticks:
            continue
        out.append((st, int(n["dur_ticks"]), int(n["pitch"]), int(n["velocity"])))
    return sorted(out)


# ===========================================================================
# Scenario 1: Untitled_score.mid -> Drum & Counter-Arp FIM -> Export
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r1
@pytest.mark.r2
def test_t4_untitled_score_roundtrip_drum_arp_fim_forced_chords_export(
    untitled_score_path: Path,
    sidecar_server: Any,
    tmp_midi_dir: Path,
) -> None:
    """MuseScore Untitled_score.mid import -> AI Drum (Ch 10) & Counter-Arp Bar-Span FIM -> export."""
    imp_resp = sidecar_server.post_multipart(
        "/midi/import",
        field_name="file",
        filename="Untitled_score.mid",
        content=untitled_score_path.read_bytes(),
    )
    assert imp_resp.status_code == 200, imp_resp.text
    imp = imp_resp.json()

    assert int(imp["total_bars"]) == UNTITLED_SCORE_TRUTH["total_bars"] == 116
    assert abs(float(imp["bpm"]) - UNTITLED_SCORE_TRUTH["primary_bpm"]) < 0.1
    assert str(imp["time_sig"]).replace("/", "_") == "2_4"
    slots = imp["slots"]
    assert len(slots) == UNTITLED_SCORE_TRUTH["non_empty_track_count"] == 12
    assert all("women" not in str(s.get("label", "")).lower() for s in slots)
    assert sum(1 for s in slots if int(s["inst_id"]) == 0) == 2
    assert sum(1 for s in slots if int(s["inst_id"]) == 130) == 2
    assert len({int(s["channel_1based"]) for s in slots}) == 12

    for s in slots:
        s["state"] = "LOCK"

    used_channels = {int(s["channel_1based"]) for s in slots}
    free_mel_ch = next(ch for ch in (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16) if ch not in used_channels)

    drum_slot_idx = max(int(s["slot_idx"]) for s in slots) + 1
    arp_slot_idx = drum_slot_idx + 1
    slots_14 = list(slots) + [
        {
            "slot_idx": drum_slot_idx,
            "label": "AI Drum Kit",
            "inst_id": 128,
            "role_id": 6,
            "channel_1based": 10,
            "state": "INFILL",
            "is_drum": True,
            "notes": [],
            "pitch_bends": [],
            "sustain_pedals": [],
        },
        {
            "slot_idx": arp_slot_idx,
            "label": "AI Counter/Arp",
            "inst_id": 136,
            "role_id": 1,
            "channel_1based": free_mel_ch,
            "state": "INFILL",
            "is_drum": False,
            "notes": [],
            "pitch_bends": [],
            "sustain_pedals": [],
        },
    ]

    # Step 4: Bar-Span FIM for AI Drums on bars 4..7
    drum_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "fim_infill",
            "bars": 116,
            "bpm": 80.0,
            "time_sig": "2_4",
            "scale": "MAJOR",
            "root_pc": 0,
            "scale_lock": False,
            "target_slot_idx": drum_slot_idx,
            "mask_span": {"bar_start": 4, "bar_end": 7},
            "chords": ["Am7", "Fmaj7", "C", "G/B"],
            "slots": slots_14,
            "sampling": {
                "temperature": 0.9,
                "top_p": 0.94,
                "top_k": 40,
                "density": "MED",
                "density_bias": 0.0,
                "chord_bias": 1.5,
                "expression_depth": 1.0,
                "seed": 42,
            },
            "async_job": False,
        },
        timeout=120.0,
    )
    assert drum_resp.status_code == 200, drum_resp.text
    drum_gen = drum_resp.json()
    assert drum_gen["chords_used"][:4] == ["CHORD_A_min7", "CHORD_F_maj7", "CHORD_C_maj", "CHORD_G_maj"]

    bar_ticks_24 = 960
    step1_slots = drum_gen["slots"]
    drum_out = next(s for s in step1_slots if int(s["slot_idx"]) == drum_slot_idx)
    assert len(drum_out["notes"]) > 0
    assert all(4 * bar_ticks_24 <= int(n["start_ticks"]) < 8 * bar_ticks_24 for n in drum_out["notes"])
    drum_out["state"] = "LOCK"

    # Step 5: Bar-Span FIM for AI Counter/Arp on bars 8..11
    arp_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "fim_infill",
            "bars": 116,
            "bpm": 80.0,
            "time_sig": "2_4",
            "scale": "MAJOR",
            "root_pc": 0,
            "scale_lock": False,
            "target_slot_idx": arp_slot_idx,
            "mask_span": {"bar_start": 8, "bar_end": 11},
            "chords": ["Dm9", "G/B", "Cmaj7", "Am7"],
            "slots": step1_slots,
            "sampling": {
                "temperature": 0.9,
                "top_p": 0.94,
                "top_k": 40,
                "density": "MED",
                "density_bias": 0.0,
                "chord_bias": 1.5,
                "expression_depth": 1.0,
                "seed": 43,
            },
            "async_job": False,
        },
        timeout=120.0,
    )
    assert arp_resp.status_code == 200, arp_resp.text
    arp_gen = arp_resp.json()
    assert arp_gen["chords_used"][:4] == ["CHORD_D_min7", "CHORD_G_maj", "CHORD_C_maj7", "CHORD_A_min7"]

    final_slots = arp_gen["slots"]
    arp_out = next(s for s in final_slots if int(s["slot_idx"]) == arp_slot_idx)
    assert len(arp_out["notes"]) > 0
    assert all(8 * bar_ticks_24 <= int(n["start_ticks"]) < 12 * bar_ticks_24 for n in arp_out["notes"])

    # Step 6: Export full multi-channel MIDI
    exp_resp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": final_slots,
            "bpm": 80.0,
            "time_sig": "2_4",
            "ticks_per_beat": 480,
            "slot_idx": None,
        },
    )
    assert exp_resp.status_code == 200, exp_resp.text
    out_mid = tmp_midi_dir / "untitled_arranged.mid"
    out_mid.write_bytes(exp_resp.body)

    info = inspect_midi_bytes(exp_resp.body)
    assert info["smf_type"] == 1
    assert info["total_bars"] == 116
    assert info["primary_time_sig"] == (2, 4)
    assert abs(info["primary_bpm"] - 80.0) < 0.1
    assert info["non_empty_track_count"] == 14
    assert info["has_ch10_drums"] is True
    assert info["note_channel_collisions"] == 0

    piano_chs = [int(s["channel_1based"]) for s in final_slots if int(s["inst_id"]) == 0]
    guzheng_chs = [int(s["channel_1based"]) for s in final_slots if int(s["inst_id"]) == 130]
    assert len(set(piano_chs)) == 2
    assert len(set(guzheng_chs)) == 2


# ===========================================================================
# Scenario 2: East-West Cinematic 13-Track Full Arrangement & Export
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r1
@pytest.mark.r2
def test_t4_east_west_cinematic_13track_arrangement_export(
    sidecar_server: Any,
    tmp_midi_dir: Path,
) -> None:
    """East-West Cinematic 13-track full arrangement generation and SMF export."""
    st_p, presets_payload = sidecar_server.get_json("/presets")
    assert st_p == 200
    assert len(presets_payload["instruments"]) == 140
    assert len(presets_payload["roles"]) == 7

    preset_tokens = set()
    for item in presets_payload["presets"]:
        if isinstance(item, dict):
            for k in ("name", "label", "id", "key"):
                if item.get(k):
                    preset_tokens.add(str(item[k]).lower().replace("-", " ").replace("_", " "))
        else:
            preset_tokens.add(str(item).lower().replace("-", " ").replace("_", " "))
    for expected in ENSEMBLE_PRESETS_EXPECTED:
        norm = expected.lower().replace("-", " ").replace("_", " ")
        assert any(norm in tok or tok in norm for tok in preset_tokens)

    slots_13 = _build_preset_sidecar_slots("image_ensemble", state="INFILL")
    assert len(slots_13) == 13

    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 8,
            "bpm": 92.0,
            "time_sig": "4_4",
            "scale": "PENTATONIC",
            "root_pc": 2,
            "scale_lock": True,
            "chords": ["Dm7", "Bb", "C", "Am7", "Gm7", "C7sus4", "Fmaj7", "A7"],
            "slots": slots_13,
            "sampling": {
                "temperature": 0.9,
                "top_p": 0.94,
                "top_k": 40,
                "density": "LOW",
                "density_bias": -1.5,
                "chord_bias": 2.0,
                "expression_depth": 1.0,
                "seed": 77,
            },
            "async_job": False,
        },
        timeout=120.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen_data = gen_resp.json()
    assert len(gen_data["slots"]) == 13
    assert all(len(s["notes"]) > 0 for s in gen_data["slots"])
    assert len({int(s["channel_1based"]) for s in gen_data["slots"]}) == 13

    qr = gen_data["quality_report"]
    assert qr["channel_collisions"] == 0
    assert qr["register_violations"] == 0
    assert qr["duplicate_notes"] == 0
    assert qr["stuck_pedals"] == 0

    exp_resp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": gen_data["slots"],
            "bpm": 92.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
            "slot_idx": None,
        },
    )
    assert exp_resp.status_code == 200, exp_resp.text
    (tmp_midi_dir / "east_west_cinematic_13.mid").write_bytes(exp_resp.body)

    info = inspect_midi_bytes(exp_resp.body)
    assert info["non_empty_track_count"] == 13
    assert info["has_ch10_drums"] is True
    assert info["note_channel_collisions"] == 0
    assert 1 <= info["total_bars"] <= 8
    assert abs(info["primary_bpm"] - 92.0) < 0.5


# ===========================================================================
# Scenario 3: Chinese Folk Quintet Arrangement + Bar-Span FIM Regeneration
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r1
@pytest.mark.r2
def test_t4_chinese_folk_quintet_bar_span_fim_regeneration(
    sidecar_server: Any,
    tmp_midi_dir: Path,
) -> None:
    """Chinese Folk Quintet arrangement -> sequential Erhu/Guzheng/Pipa/Dizi Bar-Span FIM -> export."""
    folk_slots = _build_preset_sidecar_slots("chinese_folk_quintet", state="INFILL")
    assert len(folk_slots) == 5

    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 8,
            "bpm": 84.0,
            "time_sig": "4_4",
            "scale": "PENTATONIC",
            "root_pc": 2,
            "scale_lock": True,
            "chords": ["Dm7", "G7sus4", "Cadd9", "Am7", "Dm7", "G", "Am7", "Dm7"],
            "slots": folk_slots,
            "sampling": {
                "temperature": 0.9,
                "top_p": 0.94,
                "top_k": 40,
                "density": "MED",
                "density_bias": 0.0,
                "chord_bias": 2.0,
                "expression_depth": 1.0,
                "seed": 101,
            },
            "async_job": False,
        },
        timeout=120.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    base_slots = gen_resp.json()["slots"]
    assert len(base_slots) == 5

    orig_by_inst = {int(s["inst_id"]): list(s["notes"]) for s in base_slots}
    cur_slots = [dict(s, notes=list(s["notes"])) for s in base_slots]
    for s in cur_slots:
        s["state"] = "LOCK"

    bar_ticks = 1920
    last_qr: Dict[str, Any] = {}
    for target_iid in (129, 130, 131, 132):  # Erhu, Guzheng, Pipa, Dizi (Yangqin 134 untouched)
        target_slot = next(s for s in cur_slots if int(s["inst_id"]) == target_iid)
        target_slot["state"] = "INFILL"
        fim_resp = sidecar_server.post_json(
            "/generate",
            {
                "mode": "fim_infill",
                "bars": 8,
                "bpm": 84.0,
                "time_sig": "4_4",
                "scale": "PENTATONIC",
                "root_pc": 2,
                "scale_lock": True,
                "target_slot_idx": int(target_slot["slot_idx"]),
                "mask_span": {"bar_start": 2, "bar_end": 5},
                "chords": ["Dm7", "G7sus4", "Cadd9", "Am7"],
                "slots": cur_slots,
                "sampling": {
                    "temperature": 0.9,
                    "top_p": 0.94,
                    "top_k": 40,
                    "density": "MED",
                    "density_bias": 0.0,
                    "chord_bias": 2.0,
                    "expression_depth": 1.0,
                    "seed": 110 + target_iid,
                },
                "async_job": False,
            },
            timeout=120.0,
        )
        assert fim_resp.status_code == 200, fim_resp.text
        fim_data = fim_resp.json()
        assert fim_data["chords_used"][:4] == ["CHORD_D_min7", "CHORD_G_sus", "CHORD_C_maj", "CHORD_A_min7"]
        last_qr = fim_data["quality_report"]
        cur_slots = fim_data["slots"]
        for s in cur_slots:
            s["state"] = "LOCK"

    # Verify outer bars [0..1] & [6..7] preserved verbatim and bars [2..5] infilled
    for target_iid in (129, 130, 131, 132):
        slot_after = next(s for s in cur_slots if int(s["inst_id"]) == target_iid)
        assert _note_sig_list(slot_after["notes"], 0, 1, bar_ticks) == _note_sig_list(orig_by_inst[target_iid], 0, 1, bar_ticks)
        assert _note_sig_list(slot_after["notes"], 6, 7, bar_ticks) == _note_sig_list(orig_by_inst[target_iid], 6, 7, bar_ticks)
        inner = [n for n in slot_after["notes"] if 2 * bar_ticks <= int(n["start_ticks"]) < 6 * bar_ticks]
        assert len(inner) > 0
        assert all(n.get("source") == "INFILL" for n in inner)

    # Verify Yangqin (134) untouched across all 8 bars
    yangqin_after = next(s for s in cur_slots if int(s["inst_id"]) == 134)
    assert _note_sig_list(yangqin_after["notes"]) == _note_sig_list(orig_by_inst[134])

    exp_resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": cur_slots, "bpm": 84.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert exp_resp.status_code == 200, exp_resp.text
    (tmp_midi_dir / "chinese_folk_quintet.mid").write_bytes(exp_resp.body)

    info = inspect_midi_bytes(exp_resp.body)
    assert info["non_empty_track_count"] == 5
    assert info["has_ch10_drums"] is False
    assert info["note_channel_collisions"] == 0
    assert float(last_qr["scale_adherence"]) >= 0.85
    assert int(last_qr["register_violations"]) == 0


# ===========================================================================
# Scenario 4: Modern C-Pop Ballad LOCK/INFILL/MUTE + Expression + Exports
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r1
@pytest.mark.r2
def test_t4_modern_cpop_ballad_lock_infill_mute_expression_export(
    sidecar_server: Any,
    tmp_midi_dir: Path,
) -> None:
    """Modern C-Pop Ballad LOCK/INFILL/MUTE + CC64/PitchBend + Full vs Active Track export."""
    raw_mid = build_synthetic_midi_bytes(
        tracks_spec=[
            {
                "name": "Acoustic Grand Piano",
                "channel": 1,
                "program": 0,
                "cc64": [(0, 127), (1800, 0), (1920, 127), (3700, 0)],
                "pitch_bends": [(240, 2048), (480, 0)],
                "pitches": [60, 64, 67, 72],
            },
            {"name": "Acoustic Guitar (Steel)", "channel": 2, "program": 25, "pitches": [52, 55, 60, 64]},
            {"name": "String Ensemble 1", "channel": 3, "program": 48, "pitches": [60, 64, 67, 71]},
            {"name": "Bass Guitar", "channel": 4, "program": 33, "pitches": [36, 40, 43, 48]},
            {"name": "Pad 1 (New Age)", "channel": 5, "program": 88, "pitches": [60, 64, 67, 72]},
            {"name": "Drum Kit", "is_drum": True, "channel": 10, "program": 0},
        ],
        bpm=72.0,
        time_sig=(4, 4),
        tpq=480,
        bars=4,
    )
    imp_resp = sidecar_server.post_multipart("/midi/import", "file", "cpop_ballad.mid", raw_mid)
    assert imp_resp.status_code == 200, imp_resp.text
    imp = imp_resp.json()
    assert len(imp["slots"]) == 6

    piano_orig = imp["slots"][0]
    bass_orig = imp["slots"][3]
    assert len(piano_orig["sustain_pedals"]) == 4
    assert len(piano_orig["pitch_bends"]) == 2

    state_map = {0: "LOCK", 1: "INFILL", 2: "MUTE", 3: "LOCK", 4: "INFILL", 5: "INFILL"}
    configured = []
    for s in imp["slots"]:
        s_copy = dict(s)
        s_copy["state"] = state_map[int(s["slot_idx"])]
        configured.append(s_copy)

    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 4,
            "bpm": 72.0,
            "time_sig": "4_4",
            "scale": "MAJOR",
            "root_pc": 0,
            "scale_lock": True,
            "chords": ["Cmaj9", "G/B", "Am7", "Fmaj7"],
            "slots": configured,
            "sampling": {
                "temperature": 0.9,
                "top_p": 0.94,
                "top_k": 40,
                "density": "MED",
                "density_bias": 0.0,
                "chord_bias": 2.0,
                "expression_depth": 1.25,
                "seed": 55,
            },
            "async_job": False,
        },
        timeout=120.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()
    slots_by_idx = {int(s["slot_idx"]): s for s in gen["slots"]}

    # LOCK slots preserved verbatim
    assert _note_sig_list(slots_by_idx[0]["notes"]) == _note_sig_list(piano_orig["notes"])
    assert slots_by_idx[0]["sustain_pedals"] == piano_orig["sustain_pedals"]
    assert slots_by_idx[0]["pitch_bends"] == piano_orig["pitch_bends"]
    assert _note_sig_list(slots_by_idx[3]["notes"]) == _note_sig_list(bass_orig["notes"])

    # INFILL slots populated
    for inf_idx in (1, 4, 5):
        assert len(slots_by_idx[inf_idx]["notes"]) > 0

    # Full Arrangement export excludes MUTE slot (channel 3)
    full_exp = sidecar_server.post_json(
        "/midi/export",
        {"slots": gen["slots"], "bpm": 72.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert full_exp.status_code == 200, full_exp.text
    (tmp_midi_dir / "ballad_full.mid").write_bytes(full_exp.body)
    full_info = inspect_midi_bytes(full_exp.body)
    assert full_info["non_empty_track_count"] == 5
    assert 3 not in full_info["note_channels_used"]
    assert full_info["has_ch10_drums"] is True
    assert full_info["stuck_pedal_tracks"] == 0

    # Active Track export (Piano slot 0)
    active_exp = sidecar_server.post_json(
        "/midi/export",
        {"slots": gen["slots"], "bpm": 72.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": 0},
    )
    assert active_exp.status_code == 200, active_exp.text
    (tmp_midi_dir / "ballad_piano_active.mid").write_bytes(active_exp.body)
    active_info = inspect_midi_bytes(active_exp.body)
    assert active_info["num_tracks"] == 2
    assert active_info["non_empty_track_count"] == 1
    assert active_info["tracks"][1]["note_channels_1based"] == [1]
    assert active_info["total_cc64"] == 4
    assert active_info["total_pitch_bends"] == 2
    assert active_info["stuck_pedal_tracks"] == 0


# ===========================================================================
# Scenario 5: Sidecar Hot-Load + Fallback + WS Streaming + Cancel/Retry
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r2
def test_t4_sidecar_checkpoint_hotload_fallback_ws_cancel_retry(
    fresh_sidecar_server: Any,
    default_config_path: Path,
    tmp_path: Path,
) -> None:
    """Sidecar hot-load, deterministic fallback, WS progress streaming, and cancel/retry resilience."""
    handle = fresh_sidecar_server()
    st_h, health0 = handle.get_json("/health")
    assert st_h == 200
    assert health0["status"] == "ok"
    assert health0["vocab_size"] == 852
    assert health0["model_loaded"] is True

    # Load tiny fallback
    fb_resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": None, "fallback": True, "profile": "tiny", "device": "cpu", "seed": 42},
        timeout=45.0,
    )
    assert fb_resp.status_code == 200, fb_resp.text
    fb_data = fb_resp.json()
    assert fb_data["is_fallback"] is True
    assert fb_data["profile"] == "tiny"

    # Build small (24M) checkpoint on disk and hot-load
    ckpt_small = tmp_path / "ckpt_small"
    _save_profile_safetensors_ckpt(ckpt_small, default_config_path, profile_name="small", seed=123)
    hl_resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": str(ckpt_small), "fallback": False, "profile": "small", "device": "cpu"},
        timeout=60.0,
    )
    assert hl_resp.status_code == 200, hl_resp.text

    st_h2, health_small = handle.get_json("/health")
    assert st_h2 == 200
    assert health_small["is_fallback"] is False
    assert health_small["profile"] == "small"
    assert "ckpt_small" in str(health_small.get("checkpoint_path", ""))

    # Switch back to tiny fallback for fast WS/cancel cycle
    fb2_resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": None, "fallback": True, "profile": "tiny", "device": "cpu", "seed": 42},
        timeout=45.0,
    )
    assert fb2_resp.status_code == 200

    folk_slots = _build_preset_sidecar_slots("chinese_folk_quintet", state="INFILL")
    async_resp = handle.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 6,
            "bpm": 92.0,
            "time_sig": "4_4",
            "scale": "PENTATONIC",
            "root_pc": 2,
            "scale_lock": True,
            "slots": folk_slots,
            "sampling": {"density": "MED", "seed": 7},
            "async_job": True,
        },
        timeout=30.0,
    )
    assert async_resp.status_code in (200, 202), async_resp.text
    job_id = async_resp.json()["job_id"]

    frames = handle.ws_collect(f"/ws/jobs/{job_id}", timeout=90.0)
    assert len(frames) >= 1
    assert frames[-1]["status"] == "completed"
    assert float(frames[-1].get("tokens_per_sec", 0.0)) > 0.0
    assert int(frames[-1].get("tokens_generated", 0)) > 0
    assert float(frames[-1].get("elapsed_ms", 0.0)) > 0.0

    _, polled = handle.get_json(f"/jobs/{job_id}")
    res1 = _extract_job_result(polled)
    assert inspect_midi_bytes(base64.b64decode(res1["midi_base64"]))["total_notes"] > 0

    # Long job cancellation + immediate retry
    long_resp = handle.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 32,
            "bpm": 100.0,
            "time_sig": "4_4",
            "slots": folk_slots,
            "sampling": {"density": "HIGH", "seed": 8},
            "async_job": True,
        },
        timeout=30.0,
    )
    assert long_resp.status_code in (200, 202), long_resp.text
    cancel_id = long_resp.json()["job_id"]

    cancel_resp = handle.post_json(f"/jobs/{cancel_id}/cancel", {}, timeout=15.0)
    assert cancel_resp.status_code == 200, cancel_resp.text
    assert cancel_resp.json()["status"] == "cancelled"
    final_cancel = _poll_job_until_terminal(handle, cancel_id, timeout=30.0)
    assert final_cancel["status"] == "cancelled"

    retry_resp = handle.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 4,
            "bpm": 96.0,
            "time_sig": "4_4",
            "slots": folk_slots,
            "sampling": {"density": "LOW", "seed": 9},
            "async_job": True,
        },
        timeout=30.0,
    )
    assert retry_resp.status_code in (200, 202), retry_resp.text
    retry_id = retry_resp.json()["job_id"]
    retry_frames = handle.ws_collect(f"/ws/jobs/{retry_id}", timeout=90.0)
    assert retry_frames[-1]["status"] == "completed"

    _, retry_job = handle.get_json(f"/jobs/{retry_id}")
    retry_res = _extract_job_result(retry_job)
    assert inspect_midi_bytes(base64.b64decode(retry_res["midi_base64"]))["total_notes"] > 0


# ===========================================================================
# Scenario 6: VST3 End-to-End Host Session
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r3
def test_t4_vst3_end_to_end_host_session_sync_process_state_audio_midi(
    vst3_probe_env: Any,
) -> None:
    """Compiled MidiMaster.vst3 host session: AudioPlayHead sync, processBlock, state, SF2/fallback."""
    bundle = vst3_probe_env.require_bundle()
    host_bin = vst3_probe_env.require_host("juce_probe")
    args = _vst3_probe_args(
        host_bin,
        bundle,
        [
            "--json",
            "--test-playhead",
            "--bpm",
            "128",
            "--time-sig",
            "3/4",
            "--test-process-block",
            "--blocks",
            "24",
            "--test-state-roundtrip",
            "--test-sf2-fallback",
        ],
    )
    proc = vst3_probe_env.run_probe(args=args, kind="juce_probe", timeout=90.0)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    payload = _extract_json_payload(proc.stdout)
    assert payload.get("name") == "MidiMaster"
    assert payload.get("isInstrument") is True
    assert payload.get("acceptsMidi") is True
    assert payload.get("producesMidi") is True
    assert payload.get("isMidiEffect") is False
    assert int(payload.get("numOutputChannels", 0)) == 2

    assert abs(float(payload.get("synced_bpm", 0.0)) - 128.0) < 0.05
    assert payload.get("synced_time_sig") in ("3/4", [3, 4], "3_4")
    assert int(payload.get("blocks_processed", 0)) >= 24
    assert payload.get("non_finite_samples", 0) == 0
    assert float(payload.get("audition_play_peak", 0.0)) > 0.0
    assert payload.get("state_roundtrip_passed") is True

    if vst3_probe_env.validator_binary is not None:
        v_proc = vst3_probe_env.run_probe(args=[str(bundle)], kind="validator", timeout=120.0)
        assert v_proc.returncode == 0, f"Validator failed:\n{v_proc.stdout}\n{v_proc.stderr}"
    elif vst3_probe_env.pluginval_binary is not None:
        p_proc = vst3_probe_env.run_probe(
            args=["--validate", str(bundle), "--strictness-level", "5"],
            kind="pluginval",
            timeout=120.0,
        )
        assert p_proc.returncode == 0, f"pluginval failed:\n{p_proc.stdout}\n{p_proc.stderr}"


# ===========================================================================
# Scenario 7: 4-Zone 1120x720 UI E2E (Preset, Untitled Import, Regen, Export)
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r2
@pytest.mark.r3
def test_t4_ui_4zone_1120x720_preset_untitled_drag_in_regen_drag_out(
    vst3_probe_env: Any,
    sidecar_server: Any,
    untitled_score_path: Path,
    tmp_path: Path,
) -> None:
    """4-Zone 1120x720 Studio Dark UI E2E: preset switch, Untitled_score.mid drag-in, Regen, drag-out."""
    png_out = tmp_path / "ui_4zone.png"
    mid_out = tmp_path / "drag_out.mid"

    res = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--sidecar-url",
            sidecar_server.base_url,
            "--select-preset",
            "Chinese Folk Quintet",
            "--import-midi",
            str(untitled_score_path),
            "--regen-slot",
            "0",
            "--set-mask-span",
            "0:3",
            "--export-full",
            str(mid_out),
        ],
        output_png=png_out,
        timeout=90.0,
    )
    ui_data = res["data"]
    _assert_ui_payload_complete(ui_data)

    colors_serialized = json.dumps(ui_data["colors"]).upper()
    for token in ("#2DD4BF", "#F59E0B", "#A78BFA"):
        assert token in colors_serialized

    assert png_out.is_file() and png_out.stat().st_size > 1024
    png_bytes = png_out.read_bytes()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    w, h = struct.unpack("!II", png_bytes[16:24])
    assert (w, h) == (1120, 720)

    total_bars = ui_data.get("total_bars", ui_data.get("zone2", {}).get("mask_span", {}).get("total_bars"))
    bpm = ui_data.get("bpm", ui_data.get("zone1", {}).get("bpm"))
    slot_count = ui_data.get("slot_count", len(ui_data.get("zone3", {}).get("slots", [])))
    assert int(total_bars) == 116
    assert abs(float(bpm) - 80.0) < 0.1
    assert int(slot_count) == 12

    assert mid_out.is_file() and mid_out.stat().st_size > 0
    info = inspect_midi_bytes(mid_out.read_bytes())
    assert info["total_bars"] == 116
    assert info["primary_time_sig"] == (2, 4)
    assert info["note_channel_collisions"] == 0
    assert info["non_empty_track_count"] == 12


# ===========================================================================
# Scenario 8: Non-4/4 Time Signatures (3/4 and 6/8) Multi-Track
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r1
@pytest.mark.r2
def test_t4_non_4_4_time_signatures_3_4_and_6_8_multitrack(
    sidecar_server: Any,
    tmp_midi_dir: Path,
) -> None:
    """3/4 and 6/8 multi-track import, Bar-Span FIM, scratch generation, and SMF export."""
    cpop_slots = _build_preset_sidecar_slots("modern_cpop_ballad", state="INFILL")

    cases = [
        ((3, 4), "3_4", 108.0, 1440),
        ((6, 8), "6_8", 68.0, 1440),
    ]
    for ts_tuple, ts_str, bpm, exp_bar_ticks in cases:
        raw_mid = build_synthetic_midi_bytes(
            tracks_spec=[
                {"name": "Piano", "channel": 1, "program": 0, "pitches": [60, 64, 67]},
                {"name": "Flute", "channel": 2, "program": 73, "pitches": [72, 74, 76]},
                {"name": "Drum Kit", "is_drum": True, "channel": 10, "program": 0},
            ],
            bpm=bpm,
            time_sig=ts_tuple,
            tpq=480,
            bars=8,
        )
        imp_resp = sidecar_server.post_multipart("/midi/import", "file", f"meter_{ts_str}.mid", raw_mid)
        assert imp_resp.status_code == 200, imp_resp.text
        imp = imp_resp.json()
        assert str(imp["time_sig"]).replace("/", "_") == ts_str
        assert int(imp["total_bars"]) == 8
        assert abs(float(imp["bpm"]) - bpm) < 0.5

        orig_flute = list(imp["slots"][1]["notes"])
        fim_resp = sidecar_server.post_json(
            "/generate",
            {
                "mode": "fim_infill",
                "bars": 8,
                "bpm": bpm,
                "time_sig": ts_str,
                "scale": "MAJOR",
                "root_pc": 0,
                "scale_lock": True,
                "target_slot_idx": imp["slots"][1]["slot_idx"],
                "mask_span": {"bar_start": 2, "bar_end": 5},
                "chords": ["C", "Am", "Dm7", "G7"],
                "slots": imp["slots"],
                "sampling": {"density": "MED", "chord_bias": 1.5, "seed": 42},
                "async_job": False,
            },
            timeout=120.0,
        )
        assert fim_resp.status_code == 200, fim_resp.text
        fim_slots = fim_resp.json()["slots"]
        flute_after = fim_slots[1]["notes"]

        assert _note_sig_list(flute_after, 0, 1, exp_bar_ticks) == _note_sig_list(orig_flute, 0, 1, exp_bar_ticks)
        assert _note_sig_list(flute_after, 6, 7, exp_bar_ticks) == _note_sig_list(orig_flute, 6, 7, exp_bar_ticks)
        inner = [n for n in flute_after if 2 * exp_bar_ticks <= int(n["start_ticks"]) < 6 * exp_bar_ticks]
        assert len(inner) > 0

        exp_resp = sidecar_server.post_json(
            "/midi/export",
            {"slots": fim_slots, "bpm": bpm, "time_sig": ts_str, "ticks_per_beat": 480, "slot_idx": None},
        )
        assert exp_resp.status_code == 200
        (tmp_midi_dir / f"fim_{ts_str}.mid").write_bytes(exp_resp.body)
        info = inspect_midi_bytes(exp_resp.body)
        assert info["primary_time_sig"] == ts_tuple
        assert abs(info["bar_ticks"] - exp_bar_ticks) < 1e-6
        assert info["total_bars"] == 8
        assert info["note_channel_collisions"] == 0
        assert info["has_ch10_drums"] is True

        # Scratch generation in odd meter
        scr_resp = sidecar_server.post_json(
            "/generate",
            {
                "mode": "new_arrangement",
                "bars": 4,
                "bpm": bpm,
                "time_sig": ts_str,
                "scale": "MAJOR",
                "root_pc": 0,
                "scale_lock": True,
                "slots": cpop_slots,
                "sampling": {"density": "LOW", "seed": 44},
                "async_job": False,
            },
            timeout=120.0,
        )
        assert scr_resp.status_code == 200, scr_resp.text
        scr_info = inspect_midi_bytes(base64.b64decode(scr_resp.json()["midi_base64"]))
        assert scr_info["primary_time_sig"] == ts_tuple
        assert scr_info["total_notes"] > 0


# ===========================================================================
# Scenario 9: 16-Channel Max-Slot Ensemble Stress Test
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r1
@pytest.mark.r2
def test_t4_16_channel_max_slot_ensemble_stress(
    sidecar_server: Any,
    tmp_midi_dir: Path,
) -> None:
    """16-channel dense ensemble max-slot stress test (15 melodic w/ duplicates + Ch 10 drums)."""
    from midimaster.instruments import ROLE_TO_ID, get_instrument_name
    from midimaster.routing import TrackSlotSpec, allocate_slot_channels

    spec_defs = [
        (0, "MELODY_LEAD"),
        (0, "ACCOMPANIMENT"),
        (130, "ACCOMPANIMENT"),
        (130, "COUNTER_ARP"),
        (40, "MELODY_LEAD"),
        (40, "ENSEMBLE_INNER"),
        (129, "MELODY_LEAD"),
        (73, "MELODY_LEAD"),
        (24, "ACCOMPANIMENT"),
        (131, "COUNTER_ARP"),
        (132, "MELODY_LEAD"),
        (41, "ENSEMBLE_INNER"),
        (42, "ENSEMBLE_INNER"),
        (33, "BASS"),
        (136, "COUNTER_ARP"),
        (128, "DRUMS"),
    ]
    raw_slots = [
        TrackSlotSpec(
            slot_idx=idx,
            label=f"{get_instrument_name(iid)} #{idx}",
            inst_id=iid,
            role_id=ROLE_TO_ID[rname],
            channel_1based=1,  # deliberate collision before allocation
            state="INFILL",
            is_drum=(iid == 128),
        )
        for idx, (iid, rname) in enumerate(spec_defs)
    ]
    routed = allocate_slot_channels(raw_slots, strict=True)
    assert len(routed) == 16
    assert {s.channel_1based for s in routed} == set(range(1, 17))
    assert next(s for s in routed if s.inst_id == 128).channel_1based == 10

    slots_json = [
        {
            "slot_idx": s.slot_idx,
            "label": s.label,
            "inst_id": s.inst_id,
            "role_id": s.role_id,
            "channel_1based": s.channel_1based,
            "state": "INFILL",
            "is_drum": s.is_drum,
            "notes": [],
            "pitch_bends": [],
            "sustain_pedals": [],
        }
        for s in routed
    ]

    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 4,
            "bpm": 100.0,
            "time_sig": "4_4",
            "scale": "MAJOR",
            "root_pc": 0,
            "scale_lock": True,
            "slots": slots_json,
            "sampling": {
                "temperature": 0.9,
                "top_p": 0.94,
                "top_k": 40,
                "density": "LOW",
                "density_bias": -1.5,
                "chord_bias": 1.0,
                "expression_depth": 1.0,
                "seed": 33,
            },
            "async_job": False,
        },
        timeout=150.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()
    assert len(gen["slots"]) == 16
    assert all(len(s["notes"]) > 0 for s in gen["slots"])

    exp_resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": gen["slots"], "bpm": 100.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert exp_resp.status_code == 200, exp_resp.text
    (tmp_midi_dir / "stress_16ch.mid").write_bytes(exp_resp.body)

    info = inspect_midi_bytes(exp_resp.body)
    assert info["num_tracks"] == 17
    assert info["non_empty_track_count"] == 16
    assert info["note_channels_used"] == list(range(1, 17))
    assert info["has_ch10_drums"] is True
    assert info["note_channel_collisions"] == 0


# ===========================================================================
# Scenario 10: VST3 Offline / Unreachable Sidecar Graceful Degradation
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r2
@pytest.mark.r3
def test_t4_vst3_offline_unreachable_sidecar_graceful_degradation(
    vst3_probe_env: Any,
) -> None:
    """VST3 plugin degrades gracefully when sidecar URL is closed/unreachable without hanging or crashing."""
    dead_port = find_free_port()
    dead_url = f"http://127.0.0.1:{dead_port}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        with pytest.raises(OSError):
            sock.connect(("127.0.0.1", dead_port))

    bundle = vst3_probe_env.require_bundle()
    host_bin = vst3_probe_env.require_host("juce_probe")
    args = _vst3_probe_args(
        host_bin,
        bundle,
        [
            "--json",
            "--sidecar-url",
            dead_url,
            "--test-offline-sidecar",
            "--test-process-block",
            "--blocks",
            "16",
            "--test-state-roundtrip",
        ],
    )
    proc = vst3_probe_env.run_probe(args=args, kind="juce_probe", timeout=30.0)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    payload = _extract_json_payload(proc.stdout)
    assert payload.get("sidecar_connected") is False
    assert payload.get("non_finite_samples", 0) == 0
    assert int(payload.get("blocks_processed", 0)) >= 16
    assert payload.get("audio_thread_violations", 0) == 0
    assert payload.get("state_roundtrip_passed") is True


# ===========================================================================
# Scenario 11: Strict Checkpoint Compatibility (small 24M & medium 101.3M)
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r1
@pytest.mark.r2
def test_t4_strict_checkpoint_compat_small_24m_medium_101m_inference(
    default_config_path: Path,
    fresh_sidecar_server: Any,
    tmp_path: Path,
) -> None:
    """strict=True small (24M) & medium (101.3M) checkpoint save/reload, inference, and sidecar load."""
    import torch
    from midimaster.generate import (
        generate_arrangement_slots,
        infill_bar_span_on_midi,
        load_trained_model,
    )
    from midimaster.routing import TrackSlotSpec

    small_dir = tmp_path / "small"
    med_dir = tmp_path / "medium"
    m_small_orig, tok, _ = _save_profile_safetensors_ckpt(small_dir, default_config_path, "small", seed=11)
    m_med_orig, _, _ = _save_profile_safetensors_ckpt(med_dir, default_config_path, "medium", seed=12)

    assert tok.vocab_size == 852
    assert m_small_orig.num_parameters() == 24_037_888
    assert m_med_orig.num_parameters() == 101_342_976

    cpu = torch.device("cpu")
    m_small, _ = load_trained_model(small_dir, cpu)
    m_med, _ = load_trained_model(med_dir, cpu)

    assert m_small.lm_head.weight.data_ptr() == m_small.tok_emb.weight.data_ptr()
    assert m_med.lm_head.weight.data_ptr() == m_med.tok_emb.weight.data_ptr()

    test_in = torch.tensor([[tok.bos_id, tok.bar_id, tok.token_to_id["CHORD_C_maj"]]], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(m_small_orig(test_in)[0], m_small(test_in)[0], atol=1e-6)
        assert torch.allclose(m_med_orig(test_in)[0], m_med(test_in)[0], atol=1e-6)

    small_res = generate_arrangement_slots(
        model=m_small,
        tok=tok,
        device=cpu,
        inst_ids=[0, 33, 128],
        bars=2,
        max_new_tokens=96,
        seed=12,
    )
    assert small_res.quality_report["channel_collisions"] == 0
    assert inspect_midi_bytes(small_res.midi_bytes)["total_notes"] > 0

    base_slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Piano",
            inst_id=0,
            role_id=3,
            channel_1based=1,
            state="LOCK",
            notes=[
                {"start_ticks": 0, "dur_ticks": 480, "pitch": 60, "velocity": 80, "bar": 0, "pos_ticks": 0, "source": "LOCK"},
                {"start_ticks": 1920, "dur_ticks": 480, "pitch": 64, "velocity": 80, "bar": 1, "pos_ticks": 0, "source": "LOCK"},
            ],
        ),
        TrackSlotSpec(
            slot_idx=1,
            label="Erhu",
            inst_id=129,
            role_id=0,
            channel_1based=2,
            state="INFILL",
            notes=[],
        ),
    ]
    med_res = infill_bar_span_on_midi(
        model=m_med,
        tok=tok,
        device=cpu,
        input_source=base_slots,
        target_slot_idx=1,
        bar_start=0,
        bar_end=1,
        bpm=100.0,
        time_sig="4_4",
        max_new_tokens=64,
        seed=13,
    )
    assert med_res.quality_report["channel_collisions"] == 0
    assert inspect_midi_bytes(med_res.midi_bytes)["total_notes"] > 0

    # Hot-load small checkpoint into isolated sidecar and generate/export
    handle = fresh_sidecar_server()
    hl_resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": str(small_dir), "fallback": False, "profile": "small", "device": "cpu"},
        timeout=60.0,
    )
    assert hl_resp.status_code == 200, hl_resp.text
    st_h, health = handle.get_json("/health")
    assert st_h == 200
    assert health["is_fallback"] is False
    assert health["profile"] == "small"

    folk_slots = _build_preset_sidecar_slots("chinese_folk_quintet", state="INFILL")
    gen_resp = handle.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 2,
            "bpm": 96.0,
            "time_sig": "4_4",
            "scale": "PENTATONIC",
            "root_pc": 2,
            "scale_lock": True,
            "slots": folk_slots,
            "sampling": {"density": "LOW", "seed": 14},
            "async_job": False,
        },
        timeout=120.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    exp_resp = handle.post_json(
        "/midi/export",
        {"slots": gen_resp.json()["slots"], "bpm": 96.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert exp_resp.status_code == 200
    assert inspect_midi_bytes(exp_resp.body)["smf_type"] == 1


# ===========================================================================
# Scenario 12: Sequential Multi-Span Iterative FIM Composition
# ===========================================================================


@pytest.mark.tier4
@pytest.mark.r1
@pytest.mark.r2
def test_t4_sequential_multispan_iterative_fim_composition(
    sidecar_server: Any,
    tmp_midi_dir: Path,
) -> None:
    """Sequential multi-span iterative FIM across tracks & adjacent bar spans preserving prior edits."""
    raw_mid = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Erhu", "channel": 1, "program": 110, "pitches": [69, 71, 72, 74]},
            {"name": "Guzheng", "channel": 2, "program": 107, "pitches": [60, 62, 64, 67]},
            {"name": "Bass", "channel": 3, "program": 33, "pitches": [36, 40, 43, 45]},
            {"name": "Drum Kit", "is_drum": True, "channel": 10, "program": 0},
        ],
        bpm=90.0,
        time_sig=(4, 4),
        tpq=480,
        bars=8,
    )
    imp_resp = sidecar_server.post_multipart("/midi/import", "file", "iterative_8bar.mid", raw_mid)
    assert imp_resp.status_code == 200, imp_resp.text
    imp = imp_resp.json()
    assert len(imp["slots"]) == 4

    slots_0 = [dict(s, state="LOCK") for s in imp["slots"]]
    orig_erhu = list(slots_0[0]["notes"])
    orig_bass = list(slots_0[2]["notes"])
    orig_drums = list(slots_0[3]["notes"])
    bar_ticks = 1920

    # Pass 1: Guzheng bars 0..3
    p1 = sidecar_server.post_json(
        "/generate",
        {
            "mode": "fim_infill",
            "bars": 8,
            "bpm": 90.0,
            "time_sig": "4_4",
            "target_slot_idx": 1,
            "mask_span": {"bar_start": 0, "bar_end": 3},
            "chords": ["Am7", "Fmaj7", "C", "G/B"],
            "slots": slots_0,
            "sampling": {"seed": 201, "chord_bias": 1.5},
            "async_job": False,
        },
        timeout=120.0,
    )
    assert p1.status_code == 200, p1.text
    slots_1 = [dict(s, state="LOCK") for s in p1.json()["slots"]]
    guzheng_pass1_bars_0_3 = _note_sig_list(slots_1[1]["notes"], 0, 3, bar_ticks)
    assert len(guzheng_pass1_bars_0_3) > 0

    # Pass 2: Guzheng bars 4..7 (must preserve Pass 1 bars 0..3)
    p2 = sidecar_server.post_json(
        "/generate",
        {
            "mode": "fim_infill",
            "bars": 8,
            "bpm": 90.0,
            "time_sig": "4_4",
            "target_slot_idx": 1,
            "mask_span": {"bar_start": 4, "bar_end": 7},
            "chords": ["Dm9", "G7", "Cmaj7", "E7"],
            "slots": slots_1,
            "sampling": {"seed": 202, "chord_bias": 1.5},
            "async_job": False,
        },
        timeout=120.0,
    )
    assert p2.status_code == 200, p2.text
    slots_2 = [dict(s, state="LOCK") for s in p2.json()["slots"]]
    assert _note_sig_list(slots_2[1]["notes"], 0, 3, bar_ticks) == guzheng_pass1_bars_0_3
    guzheng_pass2_bars_4_7 = _note_sig_list(slots_2[1]["notes"], 4, 7, bar_ticks)
    assert len(guzheng_pass2_bars_4_7) > 0

    # Pass 3: Bass bars 2..5 (must preserve Guzheng 0..7, Erhu 0..7, Drums 0..7, Bass 0..1 & 6..7)
    p3 = sidecar_server.post_json(
        "/generate",
        {
            "mode": "fim_infill",
            "bars": 8,
            "bpm": 90.0,
            "time_sig": "4_4",
            "target_slot_idx": 2,
            "mask_span": {"bar_start": 2, "bar_end": 5},
            "chords": ["C/E", "G/B", "Dm9", "G7"],
            "slots": slots_2,
            "sampling": {"seed": 203, "chord_bias": 1.5},
            "async_job": False,
        },
        timeout=120.0,
    )
    assert p3.status_code == 200, p3.text
    slots_3 = p3.json()["slots"]

    assert _note_sig_list(slots_3[0]["notes"]) == _note_sig_list(orig_erhu)
    assert _note_sig_list(slots_3[1]["notes"], 0, 3, bar_ticks) == guzheng_pass1_bars_0_3
    assert _note_sig_list(slots_3[1]["notes"], 4, 7, bar_ticks) == guzheng_pass2_bars_4_7
    assert _note_sig_list(slots_3[3]["notes"]) == _note_sig_list(orig_drums)
    assert _note_sig_list(slots_3[2]["notes"], 0, 1, bar_ticks) == _note_sig_list(orig_bass, 0, 1, bar_ticks)
    assert _note_sig_list(slots_3[2]["notes"], 6, 7, bar_ticks) == _note_sig_list(orig_bass, 6, 7, bar_ticks)
    assert len(_note_sig_list(slots_3[2]["notes"], 2, 5, bar_ticks)) > 0

    exp_resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": slots_3, "bpm": 90.0, "time_sig": "4_4", "ticks_per_beat": 480, "slot_idx": None},
    )
    assert exp_resp.status_code == 200
    (tmp_midi_dir / "iterative_final.mid").write_bytes(exp_resp.body)
    info = inspect_midi_bytes(exp_resp.body)
    assert info["non_empty_track_count"] == 4
    assert info["total_bars"] == 8
    assert info["has_ch10_drums"] is True
    assert info["note_channel_collisions"] == 0

    reimp_resp = sidecar_server.post_multipart("/midi/import", "file", "iterative_final.mid", exp_resp.body)
    assert reimp_resp.status_code == 200
    assert len(reimp_resp.json()["detected_chords"]) == 8
