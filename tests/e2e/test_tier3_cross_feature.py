"""Tier 3 Cross-Feature Pairwise Opaque-Box E2E Tests (25 Tests).

Covers pairwise combinations across all 6 requirement-area pairs:
  - R1 x R1 (5 tests): Features #1-#9
  - R1 x R2 (5 tests): Features #1-#9 x #10-#14
  - R2 x R2 (3 tests): Features #10-#15
  - R1 x R3 (3 tests): Features #1,#3,#8 x #16,#19,#21,#22
  - R2 x R3 (4 tests): Features #10,#12-#15 x #17-#21
  - R3 x R3 (5 tests): Features #16-#22

Top-level imports are strictly restricted to Python stdlib, `mido`, `pytest`,
and `tests.e2e.helpers` so `--collect-only` works cleanly regardless of optional
runtime modules (`midimaster`, `torch`, `yaml`, `safetensors`, `sidecar`, `plugin`).
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import struct
from typing import Any, Dict, List, Tuple

import mido
import pytest

from tests.e2e.helpers import (
    ENSEMBLE_PRESETS_EXPECTED,
    TRACK_ROLES_EXPECTED,
    UI_SPEC_CONSTANTS,
    UNTITLED_SCORE_TRUTH,
    StdlibWebSocketClient,
    build_synthetic_midi_bytes,
    inspect_midi_bytes,
    validate_ui_geometry,
)


# ---------------------------------------------------------------------------
# Local Lazy Helpers (no top-level midimaster/torch/yaml/safetensors imports)
# ---------------------------------------------------------------------------


def _make_tiny_r1_model(seq_len: int = 1024, seed: int = 42) -> Tuple[Any, Any, Any]:
    import torch
    from midimaster.model import MidiMasterModel, MidiModelConfig
    from midimaster.tokenizer import MidiMasterTokenizer

    torch.manual_seed(seed)
    tok = MidiMasterTokenizer()
    cfg = MidiModelConfig(
        vocab_size=tok.vocab_size,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        seq_len=seq_len,
        dropout=0.0,
    )
    model = MidiMasterModel(cfg)
    model.eval()
    return model, tok, torch.device("cpu")


def _slot_to_sidecar_dict(slot: Any) -> Dict[str, Any]:
    return {
        "slot_idx": int(slot.slot_idx),
        "label": str(slot.label),
        "inst_id": int(slot.inst_id),
        "role_id": int(slot.role_id),
        "channel_1based": int(slot.channel_1based),
        "state": str(slot.state),
        "is_drum": bool(slot.is_drum),
        "notes": [dict(n) for n in slot.notes],
        "pitch_bends": [dict(pb) for pb in slot.pitch_bends],
        "sustain_pedals": [dict(cc) for cc in slot.sustain_pedals],
    }


def _assert_ui_payload_complete(ui_data: Dict[str, Any]) -> None:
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


def _save_tiny_safetensors_ckpt(
    ckpt_dir: Path,
    default_config_path: Path,
    profile_name: str = "tiny",
    seed: int = 123,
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
    # Tied embeddings share storage; omit lm_head.weight when writing safetensors
    weights = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(weights, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps({"config": model.cfg.__dict__}),
        encoding="utf-8",
    )
    (ckpt_dir / "config.yaml").write_text(
        yaml.safe_dump({"model_profile": profile_name, "config": model.cfg.__dict__}),
        encoding="utf-8",
    )
    return model, tok, cfg_yaml


def _extract_presets_by_name(presets_payload: Any) -> Dict[str, Dict[str, Any]]:
    raw_presets = presets_payload.get("presets", []) if isinstance(presets_payload, dict) else presets_payload
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_presets, dict):
        for k, v in raw_presets.items():
            if isinstance(v, dict):
                name = str(v.get("name", v.get("label", k)))
                out[name] = v
                out[str(k)] = v
    elif isinstance(raw_presets, list):
        for item in raw_presets:
            if isinstance(item, dict):
                for key_field in ("name", "label", "title", "id"):
                    if item.get(key_field):
                        out[str(item[key_field])] = item
    return out


# ===========================================================================
# Pair A: R1 x R1 (5 Tests)
# ===========================================================================


@pytest.mark.tier3
@pytest.mark.r1
def test_t3_r1xr1_bar_span_fim_forced_chords_duplicate_inst_channels() -> None:
    """Combo A: Bar-Span FIM + Forced Chord Track + 16-ch duplicate inst_ids."""
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.routing import export_slots_to_midi_bytes, import_midi_to_slots

    model, tok, device = _make_tiny_r1_model(seq_len=1024, seed=11)
    assert tok.vocab_size == 852

    midi_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Piano A", "channel": 1, "program": 0, "pitches": [60, 64, 67, 72]},
            {"name": "Piano B", "channel": 1, "program": 0, "pitches": [48, 55, 60, 64]},
            {"name": "Guzheng A", "channel": 2, "program": 107, "pitches": [62, 67, 69, 74]},
            {"name": "Guzheng B", "channel": 2, "program": 107, "pitches": [57, 62, 64, 69]},
            {"name": "Drum Kit", "is_drum": True, "channel": 10, "program": 0},
        ],
        bpm=110.0,
        time_sig=(4, 4),
        tpq=480,
        bars=6,
    )

    arr = import_midi_to_slots(midi_bytes)
    assert len(arr.slots) == 5
    channels = [s.channel_1based for s in arr.slots]
    assert len(set(channels)) == 5
    assert 10 in channels
    assert sum(1 for s in arr.slots if s.inst_id == 0) == 2
    assert sum(1 for s in arr.slots if s.inst_id == 130) == 2

    bar_ticks = 480 * 4
    span_start_t = 2 * bar_ticks
    span_end_t = 4 * bar_ticks

    orig_slot1_outer = [
        dict(n)
        for n in arr.slots[1].notes
        if int(n["start_ticks"]) < span_start_t or int(n["start_ticks"]) >= span_end_t
    ]
    orig_other_slots = {
        s.slot_idx: [dict(n) for n in s.notes]
        for s in arr.slots
        if s.slot_idx != 1
    }

    res = infill_bar_span_on_midi(
        model=model,
        tok=tok,
        device=device,
        input_source=arr.slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=3,
        bpm=arr.bpm,
        time_sig=arr.time_sig,
        chords=["Am7", "Fmaj7"],
        chord_bias=1.5,
        seed=17,
    )

    assert res.chords_used == ["CHORD_A_min7", "CHORD_F_maj7"]
    slot1 = next(s for s in res.slots if s.slot_idx == 1)
    infilled_inner = [
        n for n in slot1.notes if span_start_t <= int(n["start_ticks"]) < span_end_t
    ]
    assert len(infilled_inner) > 0
    assert all(n.get("source") == "INFILL" for n in infilled_inner)

    after_slot1_outer = [
        dict(n)
        for n in slot1.notes
        if int(n["start_ticks"]) < span_start_t or int(n["start_ticks"]) >= span_end_t
    ]
    assert after_slot1_outer == orig_slot1_outer

    for s in res.slots:
        if s.slot_idx != 1:
            assert s.notes == orig_other_slots[s.slot_idx]

    exported = export_slots_to_midi_bytes(res.slots, bpm=arr.bpm, time_sig=arr.time_sig)
    info = inspect_midi_bytes(exported)
    assert info["note_channel_collisions"] == 0
    assert info["has_ch10_drums"] is True
    assert info["non_empty_track_count"] == 5


@pytest.mark.tier3
@pytest.mark.r1
def test_t3_r1xr1_extended_slash_chords_logit_bias_autodetect_odd_meters() -> None:
    """Combo C: Extended/Slash chords + Chord-Tone Logit Bias + Auto-Detect on 2/4 & 3/4."""
    from midimaster.chords import chord_token_to_pitch_classes, parse_chord_symbol
    from midimaster.generate import (
        GrammarMasker,
        autoregressive_generate,
        build_generation_prompt,
        generate_arrangement_slots,
    )
    from midimaster.routing import detect_chords_from_slots, import_midi_to_slots

    model, tok, device = _make_tiny_r1_model(seq_len=1024, seed=21)

    # (1) 2/4 and 3/4 odd-meter auto-detection
    def _chord_bar_notes(chord_pcs_per_bar: List[List[int]], bar_ticks: int, beat_ticks: int, beats: int) -> List[tuple]:
        notes = []
        for b_idx, pcs in enumerate(chord_pcs_per_bar):
            for beat in range(beats):
                st = b_idx * bar_ticks + beat * beat_ticks
                for p in pcs:
                    notes.append((st, max(120, beat_ticks // 2), p, 90))
        return notes

    midi_2_4 = build_synthetic_midi_bytes(
        tracks_spec=[
            {
                "name": "Piano 2/4",
                "channel": 1,
                "program": 0,
                "notes": _chord_bar_notes(
                    [[60, 64, 67], [57, 60, 64], [53, 57, 60], [55, 59, 62, 65]],
                    bar_ticks=960,
                    beat_ticks=480,
                    beats=2,
                ),
            }
        ],
        bpm=96.0,
        time_sig=(2, 4),
        tpq=480,
        bars=4,
    )
    arr_24 = import_midi_to_slots(midi_2_4)
    assert arr_24.total_bars == 4
    assert arr_24.time_sig == "2_4"
    chords_24 = detect_chords_from_slots(arr_24.slots, total_bars=4, time_sig="2_4", ticks_per_beat=480)
    assert chords_24 == ["CHORD_C_maj", "CHORD_A_min", "CHORD_F_maj", "CHORD_G_7"]

    midi_3_4 = build_synthetic_midi_bytes(
        tracks_spec=[
            {
                "name": "Piano 3/4",
                "channel": 1,
                "program": 0,
                "notes": _chord_bar_notes(
                    [[62, 65, 69, 72], [55, 59, 62, 65], [60, 64, 67, 71], [64, 67, 71, 74]],
                    bar_ticks=1440,
                    beat_ticks=480,
                    beats=3,
                ),
            }
        ],
        bpm=108.0,
        time_sig=(3, 4),
        tpq=480,
        bars=4,
    )
    arr_34 = import_midi_to_slots(midi_3_4)
    assert arr_34.total_bars == 4
    assert arr_34.time_sig == "3_4"
    chords_34 = detect_chords_from_slots(arr_34.slots, total_bars=4, time_sig="3_4", ticks_per_beat=480)
    assert chords_34 == ["CHORD_D_min7", "CHORD_G_7", "CHORD_C_maj7", "CHORD_E_min7"]

    # (2) Extended / slash chord mapping
    expected_mappings = {
        "G/B": ("CHORD_G_maj", 11),
        "Dm9": ("CHORD_D_min7", None),
        "Bdim": ("CHORD_B_min", None),
        "Caug": ("CHORD_C_maj", None),
        "Bm7b5": ("CHORD_B_min7", None),
        "Dsus2": ("CHORD_D_sus", None),
        "Cadd9": ("CHORD_C_maj", None),
    }
    for sym, exp in expected_mappings.items():
        c_tok, b_pc = parse_chord_symbol(sym)
        assert (c_tok, b_pc) == exp
        assert c_tok in tok.token_to_id

    # (3) Chord-tone logit bias shift via GrammarMasker + autoregressive_generate
    masker = GrammarMasker(tok, allowed_inst_ids={0}, bar_ticks=72, scale_pcs=None)
    valid_pitches = masker.valid_next_ids("POS_0", 0, 0, False, False, 1, 1, 4, {0})
    assert valid_pitches is not None and len(valid_pitches) > 12

    g_b_pcs = chord_token_to_pitch_classes("CHORD_G_maj", bass_pc=11)
    assert g_b_pcs == {2, 7, 11}

    prompt = build_generation_prompt(tok, [0], bpm=108.0, time_sig="3_4", scale="MAJOR", density="MED")
    c_maj_id = tok.token_to_id["CHORD_C_maj"]
    c_pcs = chord_token_to_pitch_classes("CHORD_C_maj")

    def _chord_tone_ratio(bias_val: float) -> float:
        import torch

        torch.manual_seed(77)
        out_ids = autoregressive_generate(
            model=model,
            tok=tok,
            prompt_ids=prompt,
            device=device,
            max_new_tokens=220,
            min_bars=4,
            max_bars=4,
            allowed_inst_ids={0},
            bar_ticks=72,
            forced_chord_ids=[c_maj_id],
            preferred_inst_list=[0],
            chord_bias=bias_val,
            temperature=0.8,
        )
        pitches = [
            int(tok.vocab[tid].split("_")[1])
            for tid in out_ids[len(prompt) :]
            if tok.vocab[tid].startswith("PITCH_")
        ]
        assert len(pitches) > 0
        return sum(1 for p in pitches if (p % 12) in c_pcs) / len(pitches)

    ratio_zero = _chord_tone_ratio(0.0)
    ratio_boosted = _chord_tone_ratio(6.0)
    assert ratio_boosted > ratio_zero and ratio_boosted >= 0.75

    # (4) Full arrangement in 3/4 with forced extended/slash chords
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        inst_ids=[0, 33],
        bpm=108.0,
        time_sig="3_4",
        scale="MAJOR",
        root_pc=0,
        scale_lock=False,
        bars=4,
        chords=["G/B", "Dm9", "Bm7b5", "Cadd9"],
        chord_bias=2.0,
        max_new_tokens=600,
        seed=23,
    )
    assert res.chords_used[:4] == ["CHORD_G_maj", "CHORD_D_min7", "CHORD_B_min7", "CHORD_C_maj"]
    info_gen = inspect_midi_bytes(res.midi_bytes)
    assert info_gen["primary_time_sig"] == (3, 4)
    assert info_gen["total_notes"] > 0


@pytest.mark.tier3
@pytest.mark.r1
def test_t3_r1xr1_strict_checkpoint_vocab852_roundtrip_into_bar_span_fim(
    tmp_path: Path,
    default_config_path: Path,
) -> None:
    """Features #1, #2, #3, #9: vocab_size=852 + strict=True checkpoint roundtrip -> Bar-Span FIM."""
    import torch
    import yaml
    from safetensors.torch import load_file, save_file
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.model import build_model_from_profile
    from midimaster.routing import import_midi_to_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    assert tok.vocab_size == 852
    assert tok.token_to_id["<PAD>"] == 0
    assert tok.token_to_id["PEDAL_1"] == 851

    cfg_yaml = yaml.safe_load(default_config_path.read_text(encoding="utf-8"))
    med_cfg = cfg_yaml["model_profiles"]["medium"]
    assert int(med_cfg["n_layer"]) == 16
    assert int(med_cfg["n_embd"]) == 768

    torch.manual_seed(31)
    m_small = build_model_from_profile(cfg_yaml["model_profiles"]["small"], tok.vocab_size)
    assert m_small.num_parameters() == 24_037_888

    ckpt_file = tmp_path / "small.safetensors"
    weights = {k: v for k, v in m_small.state_dict().items() if k != "lm_head.weight"}
    save_file(weights, str(ckpt_file))

    m_reloaded = build_model_from_profile(cfg_yaml["model_profiles"]["small"], tok.vocab_size)
    loaded_weights = load_file(str(ckpt_file))
    loaded_weights["lm_head.weight"] = loaded_weights["tok_emb.weight"]
    incompatible = m_reloaded.load_state_dict(loaded_weights, strict=True)
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys
    m_reloaded.lm_head.weight = m_reloaded.tok_emb.weight
    m_reloaded.eval()

    syn_mid = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Piano", "channel": 1, "program": 0},
            {"name": "Violin", "channel": 2, "program": 40},
        ],
        bpm=100.0,
        time_sig=(4, 4),
        tpq=480,
        bars=4,
    )
    arr = import_midi_to_slots(syn_mid)
    res = infill_bar_span_on_midi(
        model=m_reloaded,
        tok=tok,
        device=torch.device("cpu"),
        input_source=arr.slots,
        target_slot_idx=1,
        bar_start=1,
        bar_end=2,
        bpm=arr.bpm,
        time_sig=arr.time_sig,
        chords=["Am7", "G"],
        max_new_tokens=120,
        seed=33,
    )
    slot1 = next(s for s in res.slots if s.slot_idx == 1)
    assert any(n.get("source") == "INFILL" for n in slot1.notes)
    assert inspect_midi_bytes(res.midi_bytes)["total_notes"] > 0


@pytest.mark.tier3
@pytest.mark.r1
def test_t3_r1xr1_untitled_score_import_autodetect_bar_span_fim_16ch_export(
    untitled_score_path: Path,
) -> None:
    """Features #2, #3, #7, #8: Untitled_score.mid import + auto-detect + Bar-Span FIM + 16ch export."""
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.metrics import evaluate_slots_quality
    from midimaster.routing import import_midi_to_slots

    model, tok, device = _make_tiny_r1_model(seq_len=1024, seed=41)
    arr = import_midi_to_slots(untitled_score_path)

    assert abs(arr.bpm - UNTITLED_SCORE_TRUTH["primary_bpm"]) < 0.05
    assert arr.time_sig == "2_4"
    assert arr.total_bars == UNTITLED_SCORE_TRUTH["total_bars"]
    assert len(arr.slots) == UNTITLED_SCORE_TRUTH["non_empty_track_count"]
    assert len(arr.detected_chords) == UNTITLED_SCORE_TRUTH["total_bars"]
    assert len({s.channel_1based for s in arr.slots}) == 12
    assert all("women" not in s.label.lower() for s in arr.slots)

    guzheng_slot = next(s for s in arr.slots if s.inst_id == 130)
    res = infill_bar_span_on_midi(
        model=model,
        tok=tok,
        device=device,
        input_source=arr.slots,
        target_slot_idx=guzheng_slot.slot_idx,
        bar_start=4,
        bar_end=5,
        bpm=arr.bpm,
        time_sig=arr.time_sig,
        seed=43,
    )

    assert res.quality_report["channel_collisions"] == 0
    assert res.quality_report["stuck_pedals"] == 0
    post_q = evaluate_slots_quality(res.slots, total_bars=arr.total_bars, time_sig=arr.time_sig)
    assert post_q["channel_collisions"] == 0
    assert post_q["stuck_pedals"] == 0

    info = inspect_midi_bytes(res.midi_bytes)
    assert info["note_channel_collisions"] == 0
    assert info["primary_time_sig"] == (2, 4)
    assert abs(info["primary_bpm"] - 80.0) < 0.05
    assert info["non_empty_track_count"] == 12


@pytest.mark.tier3
@pytest.mark.r1
def test_t3_r1xr1_cc64_pitchbend_bar_span_splice_and_quality_metrics() -> None:
    """Features #2, #3, #8: CC64 pedal parity + Pitch Bend preservation across Bar-Span FIM splice."""
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.metrics import evaluate_slots_quality
    from midimaster.routing import import_midi_to_slots

    model, tok, device = _make_tiny_r1_model(seq_len=1024, seed=51)

    erhu_bends = [(240, 2048), (2160, -1500), (8000, 1200), (10000, 0)]
    piano_cc64 = [(2400, 127), (4000, 0), (9600, 127), (11000, 0)]

    syn_mid = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Erhu", "channel": 1, "program": 110, "pitch_bends": erhu_bends},
            {"name": "Piano", "channel": 2, "program": 0, "cc64": piano_cc64},
        ],
        bpm=120.0,
        time_sig=(4, 4),
        tpq=480,
        bars=6,
    )
    arr = import_midi_to_slots(syn_mid)
    erhu_slot = next(s for s in arr.slots if s.inst_id == 129)
    piano_slot = next(s for s in arr.slots if s.inst_id == 0)
    orig_erhu_bends = [dict(pb) for pb in erhu_slot.pitch_bends]

    res = infill_bar_span_on_midi(
        model=model,
        tok=tok,
        device=device,
        input_source=arr.slots,
        target_slot_idx=piano_slot.slot_idx,
        bar_start=2,
        bar_end=3,
        bpm=arr.bpm,
        time_sig=arr.time_sig,
        expression_depth=1.0,
        seed=53,
    )

    after_erhu = next(s for s in res.slots if s.slot_idx == erhu_slot.slot_idx)
    assert after_erhu.pitch_bends == orig_erhu_bends

    q = evaluate_slots_quality(res.slots, total_bars=6, time_sig="4_4", ticks_per_beat=480)
    assert q["stuck_pedals"] == 0
    assert res.quality_report["stuck_pedals"] == 0

    info = inspect_midi_bytes(res.midi_bytes)
    assert info["stuck_pedal_tracks"] == 0
    assert info["note_channel_collisions"] == 0
    assert info["total_pitch_bends"] >= len(erhu_bends)


# ===========================================================================
# Pair B: R1 x R2 (5 Tests)
# ===========================================================================


@pytest.mark.tier3
@pytest.mark.r1
@pytest.mark.r2
def test_t3_r1xr2_sidecar_import_untitled_bar_span_fim_multichannel_export(
    sidecar_server: Any,
    untitled_score_path: Path,
) -> None:
    """Combo B: Sidecar /midi/import Untitled_score.mid + Bar-Span FIM + Multi-channel /midi/export."""
    st_h, health = sidecar_server.get_json("/health")
    assert st_h == 200
    assert health["vocab_size"] == 852
    assert health["model_loaded"] is True

    imp_resp = sidecar_server.post_multipart(
        "/midi/import",
        field_name="file",
        filename="Untitled_score.mid",
        content=untitled_score_path.read_bytes(),
    )
    assert imp_resp.status_code == 200, imp_resp.text
    imp = imp_resp.json()
    assert abs(float(imp["bpm"]) - 80.0) < 0.1
    assert imp["total_bars"] == 116
    assert len(imp["slots"]) == 12
    assert len(imp["detected_chords"]) == 116
    assert len({s["channel_1based"] for s in imp["slots"]}) == 12

    guzheng_slot = next(s for s in imp["slots"] if s["inst_id"] == 130)
    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "fim_infill",
            "bars": 116,
            "bpm": imp["bpm"],
            "time_sig": imp["time_sig"],
            "target_slot_idx": guzheng_slot["slot_idx"],
            "mask_span": {"bar_start": 4, "bar_end": 5},
            "chords": ["Am7", "G/B"],
            "slots": imp["slots"],
            "sampling": {"seed": 42, "chord_bias": 1.5, "density": "MED"},
            "async_job": False,
        },
        timeout=90.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()
    assert gen["status"] == "completed"
    assert gen["chords_used"][:2] == ["CHORD_A_min7", "CHORD_G_maj"]

    full_exp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": gen["slots"],
            "bpm": imp["bpm"],
            "time_sig": imp["time_sig"],
            "ticks_per_beat": imp.get("ticks_per_beat", 480),
            "slot_idx": None,
        },
    )
    assert full_exp.status_code == 200
    full_info = inspect_midi_bytes(full_exp.body)
    assert full_info["note_channel_collisions"] == 0
    assert full_info["primary_time_sig"] == (2, 4)
    assert full_info["non_empty_track_count"] >= 11

    single_exp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": gen["slots"],
            "bpm": imp["bpm"],
            "time_sig": imp["time_sig"],
            "ticks_per_beat": imp.get("ticks_per_beat", 480),
            "slot_idx": guzheng_slot["slot_idx"],
        },
    )
    assert single_exp.status_code == 200
    single_info = inspect_midi_bytes(single_exp.body)
    assert single_info["non_empty_track_count"] == 1
    assert single_info["note_channels_used"] == [guzheng_slot["channel_1based"]]


@pytest.mark.tier3
@pytest.mark.r1
@pytest.mark.r2
def test_t3_r1xr2_sidecar_detect_chords_odd_meter_and_forced_extended_slash_generate(
    sidecar_server: Any,
) -> None:
    """Features #4,#5,#6,#7 x #12,#13: Sidecar chord detection in 3/4 + extended/slash forced generate."""
    bar_ticks = 480 * 3
    chord_notes = []
    bars_pcs = [
        [62, 65, 69],      # Dm
        [55, 59, 62, 65],  # G7
        [60, 64, 67, 71],  # Cmaj7
        [57, 60, 64, 67],  # Am7
    ]
    for b_idx, pcs in enumerate(bars_pcs):
        for beat in range(3):
            st = b_idx * bar_ticks + beat * 480
            for p in pcs:
                chord_notes.append((st, 240, p, 90))

    midi_3_4 = build_synthetic_midi_bytes(
        tracks_spec=[{"name": "Piano 3/4", "channel": 1, "program": 0, "notes": chord_notes}],
        bpm=104.0,
        time_sig=(3, 4),
        tpq=480,
        bars=4,
    )

    imp_resp = sidecar_server.post_multipart("/midi/import", "file", "waltz.mid", midi_3_4)
    assert imp_resp.status_code == 200, imp_resp.text
    imp = imp_resp.json()
    assert imp["total_bars"] == 4

    det_resp = sidecar_server.post_json(
        "/midi/detect-chords",
        {
            "slots": imp["slots"],
            "total_bars": 4,
            "time_sig": "3_4",
            "ticks_per_beat": 480,
        },
    )
    assert det_resp.status_code == 200, det_resp.text
    det = det_resp.json()
    assert len(det["detected_chords"]) == 4

    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 4,
            "bpm": 104.0,
            "time_sig": "3_4",
            "scale": "MAJOR",
            "root_pc": 0,
            "scale_lock": False,
            "chords": ["G/B", "Dm9", "Bm7b5", "Cadd9"],
            "slots": [
                {
                    "slot_idx": 0,
                    "label": "Piano",
                    "inst_id": 0,
                    "role_id": 3,
                    "channel_1based": 1,
                    "state": "INFILL",
                    "is_drum": False,
                    "notes": [],
                    "pitch_bends": [],
                    "sustain_pedals": [],
                },
                {
                    "slot_idx": 1,
                    "label": "Bass",
                    "inst_id": 33,
                    "role_id": 5,
                    "channel_1based": 2,
                    "state": "INFILL",
                    "is_drum": False,
                    "notes": [],
                    "pitch_bends": [],
                    "sustain_pedals": [],
                },
            ],
            "sampling": {
                "temperature": 0.9,
                "top_p": 0.94,
                "top_k": 40,
                "density": "MED",
                "density_bias": 0.0,
                "chord_bias": 1.8,
                "expression_depth": 1.0,
                "seed": 61,
            },
            "async_job": False,
        },
        timeout=90.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()
    assert gen["chords_used"][:4] == ["CHORD_G_maj", "CHORD_D_min7", "CHORD_B_min7", "CHORD_C_maj"]
    info = inspect_midi_bytes(base64.b64decode(gen["midi_base64"]))
    assert info["primary_time_sig"] == (3, 4)
    assert info["total_notes"] > 0


@pytest.mark.tier3
@pytest.mark.r1
@pytest.mark.r2
def test_t3_r1xr2_sidecar_hotload_local_checkpoint_strict_vocab852_and_generate(
    fresh_sidecar_server: Any,
    default_config_path: Path,
    tmp_path: Path,
) -> None:
    """Features #1,#9 x #11,#13: Hot-load local strict vocab_size=852 safetensors ckpt in sidecar."""
    ckpt_dir = tmp_path / "ckpt_tiny"
    _save_tiny_safetensors_ckpt(ckpt_dir, default_config_path, profile_name="tiny", seed=123)

    handle = fresh_sidecar_server()
    load_resp = handle.post_json(
        "/models/load",
        {
            "ckpt_dir": str(ckpt_dir),
            "fallback": False,
            "profile": "tiny",
            "device": "cpu",
            "seed": 123,
        },
        timeout=60.0,
    )
    assert load_resp.status_code == 200, load_resp.text

    st_h, health = handle.get_json("/health")
    assert st_h == 200
    assert health["model_loaded"] is True
    assert health["is_fallback"] is False
    assert health["vocab_size"] == 852
    assert "ckpt_tiny" in str(health.get("checkpoint_path", ""))

    gen_resp = handle.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 4,
            "bpm": 100.0,
            "time_sig": "4_4",
            "scale": "PENTATONIC",
            "root_pc": 2,
            "scale_lock": True,
            "sampling": {"seed": 123, "density": "LOW"},
            "async_job": False,
        },
        timeout=90.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()
    assert gen["tokens_generated"] > 0
    mid_bytes = base64.b64decode(gen["midi_base64"])
    assert inspect_midi_bytes(mid_bytes)["total_notes"] > 0


@pytest.mark.tier3
@pytest.mark.r1
@pytest.mark.r2
def test_t3_r1xr2_sidecar_16_channel_saturation_and_ch10_drum_routing_export(
    sidecar_server: Any,
) -> None:
    """Features #8 x #12,#13,#14: 16-track saturated channel collision import -> FIM -> export."""
    tracks_spec: List[Dict[str, Any]] = [
        {"name": "Piano 1", "channel": 1, "program": 0},
        {"name": "Piano 2", "channel": 1, "program": 0},
        {"name": "Piano 3", "channel": 1, "program": 0},
        {"name": "Piano 4", "channel": 1, "program": 0},
        {"name": "Violin 1", "channel": 1, "program": 40},
        {"name": "Violin 2", "channel": 1, "program": 40},
        {"name": "Violin 3", "channel": 1, "program": 40},
        {"name": "Flute", "channel": 1, "program": 73},
        {"name": "Guitar", "channel": 1, "program": 24},
        {"name": "Bass", "channel": 1, "program": 33},
        {"name": "Cello", "channel": 1, "program": 42},
        {"name": "Viola", "channel": 1, "program": 41},
        {"name": "Harp", "channel": 1, "program": 46},
        {"name": "Guzheng", "channel": 1, "program": 107},
        {"name": "Erhu", "channel": 1, "program": 110},
        {"name": "Drum Kit", "is_drum": True, "channel": 10, "program": 0},
    ]
    raw_16 = build_synthetic_midi_bytes(tracks_spec, bpm=115.0, time_sig=(4, 4), tpq=480, bars=4)

    imp_resp = sidecar_server.post_multipart("/midi/import", "file", "sat16.mid", raw_16)
    assert imp_resp.status_code == 200, imp_resp.text
    imp = imp_resp.json()
    assert len(imp["slots"]) == 16
    assert {s["channel_1based"] for s in imp["slots"]} == set(range(1, 17))
    drum_slot = next(s for s in imp["slots"] if s["is_drum"])
    assert drum_slot["channel_1based"] == 10

    target_idx = imp["slots"][15]["slot_idx"]
    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "fim_infill",
            "bars": 4,
            "bpm": imp["bpm"],
            "time_sig": imp["time_sig"],
            "target_slot_idx": target_idx,
            "mask_span": {"bar_start": 1, "bar_end": 2},
            "slots": imp["slots"],
            "sampling": {"density": "LOW", "density_bias": -1.5, "seed": 88},
            "async_job": False,
        },
        timeout=120.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()

    exp_resp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": gen["slots"],
            "bpm": imp["bpm"],
            "time_sig": imp["time_sig"],
            "ticks_per_beat": 480,
            "slot_idx": None,
        },
    )
    assert exp_resp.status_code == 200
    info = inspect_midi_bytes(exp_resp.body)
    assert info["note_channel_collisions"] == 0
    assert info["has_ch10_drums"] is True
    assert info["note_channels_used"] == list(range(1, 17))


@pytest.mark.tier3
@pytest.mark.r1
@pytest.mark.r2
def test_t3_r1xr2_sidecar_presets_instruments_roles_alignment_with_r1_ontology(
    sidecar_server: Any,
) -> None:
    """Features #1,#8 x #10,#13: Sidecar /presets ontology aligns with R1 140 instruments & 7 roles."""
    from midimaster.instruments import NUM_INSTRUMENTS, TRACK_ROLES, get_instrument_name

    st_p, presets_data = sidecar_server.get_json("/presets")
    assert st_p == 200
    assert len(presets_data["instruments"]) == NUM_INSTRUMENTS == 140
    assert len(presets_data["roles"]) == len(TRACK_ROLES) == 7

    # Verify canonical instrument names/IDs alignment
    inst_entries = presets_data["instruments"]
    if isinstance(inst_entries[0], dict):
        assert len({int(item["id"]) for item in inst_entries}) == 140
        by_id = {int(item["id"]): str(item["name"]) for item in inst_entries}
        for iid in (0, 128, 129, 130, 139):
            assert by_id[iid] == get_instrument_name(iid)

    presets_map = _extract_presets_by_name(presets_data)
    for preset_name in ENSEMBLE_PRESETS_EXPECTED:
        assert preset_name in presets_map, f"Missing preset {preset_name!r} in {list(presets_map.keys())}"

    folk = presets_map["Chinese Folk Quintet"]
    folk_slots = folk.get("slots", folk.get("tracks", []))
    assert len(folk_slots) == 5

    expected_insts = [int(s["inst_id"]) for s in folk_slots]
    expected_roles = [int(s["role_id"]) for s in folk_slots]

    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 4,
            "bpm": 88.0,
            "time_sig": "4_4",
            "scale": "PENTATONIC",
            "root_pc": 2,
            "scale_lock": True,
            "slots": folk_slots,
            "sampling": {"seed": 91, "density": "MED"},
            "async_job": False,
        },
        timeout=90.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()
    assert len(gen["slots"]) == 5
    assert [int(s["inst_id"]) for s in gen["slots"]] == expected_insts
    assert [int(s["role_id"]) for s in gen["slots"]] == expected_roles
    assert len({int(s["channel_1based"]) for s in gen["slots"]}) == 5


# ===========================================================================
# Pair C: R2 x R2 (3 Tests)
# ===========================================================================


@pytest.mark.tier3
@pytest.mark.r2
def test_t3_r2xr2_models_load_fallback_ws_streaming_and_job_cancellation(
    fresh_sidecar_server: Any,
) -> None:
    """Combo D: Sidecar /models/load fallback + WebSocket /ws/jobs/{id} + /jobs/{id}/cancel."""
    handle = fresh_sidecar_server()
    load_resp = handle.post_json(
        "/models/load",
        {"ckpt_dir": None, "fallback": True, "profile": "tiny", "device": "cpu", "seed": 99},
        timeout=45.0,
    )
    assert load_resp.status_code == 200, load_resp.text
    load_data = load_resp.json()
    assert load_data["is_fallback"] is True
    assert load_data["vocab_size"] == 852

    sub_resp = handle.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 16,
            "bpm": 100.0,
            "time_sig": "4_4",
            "sampling": {"density": "HIGH", "seed": 99},
            "async_job": True,
        },
    )
    assert sub_resp.status_code in (200, 202), sub_resp.text
    job_info = sub_resp.json()
    job_id = job_info["job_id"]
    assert job_info["status"] in ("queued", "running")

    with StdlibWebSocketClient(handle.ws_url(f"/ws/jobs/{job_id}"), timeout=30.0) as ws:
        first_frame = ws.recv_json()
        assert isinstance(first_frame, dict)
        assert "tokens_generated" in first_frame or "status" in first_frame

        cancel_resp = handle.post_json(f"/jobs/{job_id}/cancel", {})
        assert cancel_resp.status_code == 200, cancel_resp.text
        assert cancel_resp.json()["status"] == "cancelled"

        terminal_status = first_frame.get("status")
        while terminal_status not in ("cancelled", "completed", "failed"):
            nxt = ws.recv_json()
            if nxt is None:
                break
            terminal_status = nxt.get("status")

    st_j, job_final = handle.get_json(f"/jobs/{job_id}")
    assert st_j == 200
    assert job_final["status"] == "cancelled"

    st_h, health_after = handle.get_json("/health")
    assert st_h == 200
    assert health_after["active_jobs"] == 0

    followup = handle.post_json(
        "/generate",
        {"mode": "new_arrangement", "bars": 4, "bpm": 100.0, "time_sig": "4_4", "async_job": False},
        timeout=90.0,
    )
    assert followup.status_code == 200, followup.text
    assert followup.json()["status"] == "completed"


@pytest.mark.tier3
@pytest.mark.r2
def test_t3_r2xr2_async_generate_ws_throughput_matches_poll_and_export(
    sidecar_server: Any,
) -> None:
    """Features #10,#13,#14,#15: Async WS progress streaming matches GET /jobs/{id} and /midi/export."""
    sub_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 4,
            "bpm": 96.0,
            "time_sig": "4_4",
            "scale": "MAJOR",
            "root_pc": 0,
            "scale_lock": True,
            "sampling": {"density": "MED", "seed": 105},
            "async_job": True,
        },
    )
    assert sub_resp.status_code in (200, 202), sub_resp.text
    job_id = sub_resp.json()["job_id"]

    frames = sidecar_server.ws_collect(f"/ws/jobs/{job_id}", timeout=90.0)
    assert len(frames) >= 1
    assert frames[-1]["status"] == "completed"

    tok_counts = [int(f.get("tokens_generated", 0)) for f in frames]
    assert tok_counts == sorted(tok_counts), f"Expected monotonic tokens_generated, got {tok_counts}"
    assert float(frames[-1].get("tokens_per_sec", 0.0)) > 0.0
    assert float(frames[-1].get("elapsed_ms", 0.0)) > 0.0

    st_j, polled = sidecar_server.get_json(f"/jobs/{job_id}")
    assert st_j == 200
    assert polled["status"] == "completed"
    result = polled.get("result", polled)
    assert result["tokens_generated"] == frames[-1]["tokens_generated"]

    exp_resp = sidecar_server.post_json(
        "/midi/export",
        {
            "slots": result["slots"],
            "bpm": 96.0,
            "time_sig": "4_4",
            "ticks_per_beat": 480,
            "slot_idx": None,
        },
    )
    assert exp_resp.status_code == 200
    exp_info = inspect_midi_bytes(exp_resp.body)
    gen_info = inspect_midi_bytes(base64.b64decode(result["midi_base64"]))
    assert exp_info["non_empty_track_count"] == gen_info["non_empty_track_count"]
    assert exp_info["note_channels_used"] == gen_info["note_channels_used"]


@pytest.mark.tier3
@pytest.mark.r2
def test_t3_r2xr2_import_detect_chords_fim_infill_export_roundtrip_idempotence(
    sidecar_server: Any,
) -> None:
    """Features #12,#13,#14: Sidecar import -> detect-chords -> fim_infill -> export -> re-import."""
    raw_mid = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Piano", "channel": 1, "program": 0, "pitches": [60, 64, 67, 72]},
            {"name": "Bass", "channel": 2, "program": 33, "pitches": [36, 40, 43, 48]},
            {"name": "Drum Kit", "is_drum": True, "channel": 10, "program": 0},
        ],
        bpm=120.0,
        time_sig=(4, 4),
        tpq=480,
        bars=4,
    )

    imp_resp = sidecar_server.post_multipart("/midi/import", "file", "roundtrip.mid", raw_mid)
    assert imp_resp.status_code == 200, imp_resp.text
    imp = imp_resp.json()
    assert len(imp["slots"]) == 3

    det_resp = sidecar_server.post_json(
        "/midi/detect-chords",
        {
            "slots": imp["slots"],
            "total_bars": imp["total_bars"],
            "time_sig": imp["time_sig"],
            "ticks_per_beat": imp["ticks_per_beat"],
        },
    )
    assert det_resp.status_code == 200
    detected = det_resp.json()["detected_chords"]
    assert len(detected) == 4

    orig_bass_count = len(imp["slots"][1]["notes"])
    orig_drum_count = len(imp["slots"][2]["notes"])

    gen_resp = sidecar_server.post_json(
        "/generate",
        {
            "mode": "fim_infill",
            "bars": 4,
            "bpm": 120.0,
            "time_sig": imp["time_sig"],
            "target_slot_idx": imp["slots"][0]["slot_idx"],
            "mask_span": {"bar_start": 1, "bar_end": 2},
            "chords": detected,
            "slots": imp["slots"],
            "sampling": {"seed": 42},
            "async_job": False,
        },
        timeout=90.0,
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen = gen_resp.json()

    exp_resp = sidecar_server.post_json(
        "/midi/export",
        {"slots": gen["slots"], "bpm": 120.0, "time_sig": imp["time_sig"], "ticks_per_beat": 480, "slot_idx": None},
    )
    assert exp_resp.status_code == 200
    reimp_resp = sidecar_server.post_multipart("/midi/import", "file", "reimported.mid", exp_resp.body)
    assert reimp_resp.status_code == 200
    reimp = reimp_resp.json()
    assert abs(float(reimp["bpm"]) - 120.0) < 0.1
    assert reimp["total_bars"] == 4
    assert len(reimp["slots"]) == 3
    assert [s["channel_1based"] for s in reimp["slots"]] == [1, 2, 10]
    assert len(reimp["slots"][1]["notes"]) == orig_bass_count
    assert len(reimp["slots"][2]["notes"]) == orig_drum_count


# ===========================================================================
# Pair D: R1 x R3 (3 Tests)
# ===========================================================================


@pytest.mark.tier3
@pytest.mark.r1
@pytest.mark.r3
def test_t3_r1xr3_vst3_state_persistence_and_r1_16ch_slot_fidelity(
    vst3_probe_env: Any,
    untitled_score_path: Path,
) -> None:
    """Features #8 x #16,#22: R1 12-channel slot import fidelity + VST3 APVTS/slot state roundtrip."""
    from midimaster.routing import import_midi_to_slots

    arr = import_midi_to_slots(untitled_score_path)
    assert len(arr.slots) == 12
    assert len({s.channel_1based for s in arr.slots}) == 12

    bundle = vst3_probe_env.require_bundle()
    host_bin = vst3_probe_env.require_host("juce_probe")
    args = _vst3_probe_args(
        host_bin,
        bundle,
        ["--json", "--import-midi", str(untitled_score_path), "--verify-state-roundtrip"],
    )
    proc = vst3_probe_env.run_probe(args=args, kind="juce_probe", timeout=60.0)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    payload = json.loads(proc.stdout[proc.stdout.find("{") : proc.stdout.rfind("}") + 1])
    assert payload.get("state_roundtrip_passed") is True
    assert int(payload.get("slot_count", 0)) == 12
    channels = payload.get("slot_channels", [])
    assert len(set(channels)) == 12


@pytest.mark.tier3
@pytest.mark.r1
@pytest.mark.r3
def test_t3_r1xr3_ui_instrument_role_ontology_matches_r1_140_instruments_7_roles(
    vst3_probe_env: Any,
) -> None:
    """Features #1,#8 x #19: UI Zone 3 instrument/role ontology matches R1 140 instruments & 7 roles."""
    from midimaster.instruments import EXTENDED_INSTRUMENTS, GM_PROGRAM_NAMES, NUM_INSTRUMENTS, TRACK_ROLES

    res = vst3_probe_env.inspect_ui(args=["--json", "--dump-ontology"], timeout=60.0)
    ui_data = res["data"]
    _assert_ui_payload_complete(ui_data)

    assert int(ui_data["instrument_count"]) == NUM_INSTRUMENTS == 140
    assert ui_data["roles"] == TRACK_ROLES == TRACK_ROLES_EXPECTED
    assert int(ui_data["max_channels"]) == UI_SPEC_CONSTANTS["max_channels"] == 16
    assert int(ui_data["drum_channel"]) == UI_SPEC_CONSTANTS["drum_channel"] == 10

    ui_insts = ui_data.get("instruments", [])
    assert len(ui_insts) == 140
    assert str(ui_insts[0]["name"] if isinstance(ui_insts[0], dict) else ui_insts[0]) == GM_PROGRAM_NAMES[0]
    for ext_id in (128, 129, 130, 139):
        entry = ui_insts[ext_id]
        name = entry["name"] if isinstance(entry, dict) else entry
        assert name == EXTENDED_INSTRUMENTS[ext_id]


@pytest.mark.tier3
@pytest.mark.r1
@pytest.mark.r3
def test_t3_r1xr3_r1_generated_multichannel_midi_processed_by_vst3_lockfree_engine(
    vst3_probe_env: Any,
    tmp_midi_dir: Path,
) -> None:
    """Features #3,#8 x #21: R1 multi-channel arrangement fed into VST3 lock-free processBlock."""
    from midimaster.generate import generate_arrangement_slots

    model, tok, device = _make_tiny_r1_model(seq_len=1024, seed=71)
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        inst_ids=[129, 130, 0, 128],  # Erhu, Guzheng, Piano, Drum Kit Ch 10
        bpm=96.0,
        time_sig="4_4",
        scale="PENTATONIC",
        root_pc=2,
        scale_lock=True,
        bars=4,
        max_new_tokens=600,
        seed=71,
    )
    info = inspect_midi_bytes(res.midi_bytes)
    assert info["note_channel_collisions"] == 0
    assert info["has_ch10_drums"] is True

    midi_file = tmp_midi_dir / "r1_gen.mid"
    midi_file.write_bytes(res.midi_bytes)

    bundle = vst3_probe_env.require_bundle()
    host_bin = vst3_probe_env.require_host("juce_probe")
    args = _vst3_probe_args(
        host_bin,
        bundle,
        ["--json", "--import-midi", str(midi_file), "--test-process-block", "--blocks", "24"],
    )
    proc = vst3_probe_env.run_probe(args=args, kind="juce_probe", timeout=60.0)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    payload = json.loads(proc.stdout[proc.stdout.find("{") : proc.stdout.rfind("}") + 1])
    assert payload.get("non_finite_samples", 0) == 0
    assert int(payload.get("blocks_processed", 0)) >= 24
    assert payload.get("audio_thread_violations", 0) == 0


# ===========================================================================
# Pair E: R2 x R3 (4 Tests)
# ===========================================================================


@pytest.mark.tier3
@pytest.mark.r2
@pytest.mark.r3
def test_t3_r2xr3_ui_zone1_sidecar_status_and_generate_from_sidecar(
    sidecar_server: Any,
    vst3_probe_env: Any,
) -> None:
    """Features #10,#13 x #17,#20: UI Zone 1 Sidecar status + Zone 4 GENERATE triggers /generate."""
    st_h, health = sidecar_server.get_json("/health")
    assert st_h == 200 and health["status"] == "ok"

    res = vst3_probe_env.inspect_ui(
        args=["--json", "--sidecar-url", sidecar_server.base_url, "--trigger-generate"],
        timeout=90.0,
    )
    ui_data = res["data"]
    _assert_ui_payload_complete(ui_data)

    assert ui_data.get("sidecar_connected") is True
    assert "Local Sidecar" in str(ui_data.get("sidecar_status_text", ""))
    assert float(ui_data.get("tokens_per_sec", 0.0)) > 0.0
    assert int(ui_data.get("generated_note_count", 0)) > 0


@pytest.mark.tier3
@pytest.mark.r2
@pytest.mark.r3
def test_t3_r2xr3_ui_4zone_drag_drop_import_export_and_chord_mask_ruler(
    sidecar_server: Any,
    vst3_probe_env: Any,
    untitled_score_path: Path,
    tmp_midi_dir: Path,
) -> None:
    """Combo F: UI 4-Zone 1120x720 geometry + Drag-Drop Import/Export + Chord & Mask Ruler."""
    export_path = tmp_midi_dir / "ui_drag_export.mid"
    res = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--sidecar-url",
            sidecar_server.base_url,
            "--import-midi",
            str(untitled_score_path),
            "--mask-span",
            "4-5",
            "--export-midi",
            str(export_path),
        ],
        timeout=90.0,
    )
    ui_data = res["data"]
    _assert_ui_payload_complete(ui_data)

    assert int(ui_data["total_bars"]) == 116
    assert ui_data.get("mask_span") in ([4, 5], {"bar_start": 4, "bar_end": 5}, "4-5")
    assert len(ui_data.get("chords", [])) == 116

    assert export_path.is_file() and export_path.stat().st_size > 0
    info = inspect_midi_bytes(export_path.read_bytes())
    assert info["smf_type"] == 1
    assert info["primary_time_sig"] == (2, 4)
    assert abs(info["primary_bpm"] - 80.0) < 0.1
    assert info["note_channel_collisions"] == 0


@pytest.mark.tier3
@pytest.mark.r2
@pytest.mark.r3
def test_t3_r2xr3_7role_matrix_lock_infill_mute_regen_ch10_zone4_and_sidecar_generate(
    sidecar_server: Any,
    vst3_probe_env: Any,
    tmp_midi_dir: Path,
) -> None:
    """Combo G: 7-Role Matrix LOCK/INFILL/MUTE + Regen + Ch 10 drums + Zone 4 Sampling -> Sidecar."""
    input_mid = tmp_midi_dir / "combo_g_in.mid"
    input_mid.write_bytes(
        build_synthetic_midi_bytes(
            tracks_spec=[
                {"name": "Piano", "channel": 1, "program": 0},
                {"name": "Guzheng", "channel": 2, "program": 107},
                {"name": "Strings", "channel": 3, "program": 48},
                {"name": "Drum Kit", "is_drum": True, "channel": 10, "program": 0},
            ],
            bpm=100.0,
            time_sig=(4, 4),
            tpq=480,
            bars=4,
        )
    )
    export_mid = tmp_midi_dir / "combo_g_out.mid"
    orig_piano_notes = inspect_midi_bytes(input_mid.read_bytes())["tracks"][1]["note_count"]

    res = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--sidecar-url",
            sidecar_server.base_url,
            "--import-midi",
            str(input_mid),
            "--slot-states",
            "0=LOCK,1=INFILL,2=MUTE,3=INFILL",
            "--creativity",
            "0.85",
            "--density",
            "MED",
            "--expression-depth",
            "1.2",
            "--regen-slot",
            "3",
            "--trigger-generate",
            "--export-midi",
            str(export_mid),
        ],
        timeout=90.0,
    )
    ui_data = res["data"]
    _assert_ui_payload_complete(ui_data)

    assert export_mid.is_file()
    out_info = inspect_midi_bytes(export_mid.read_bytes())
    assert out_info["note_channel_collisions"] == 0
    assert out_info["has_ch10_drums"] is True
    # Muted Strings track (Ch 3) excluded from export
    assert 3 not in out_info["note_channels_used"]
    ch1_tracks = [t for t in out_info["tracks"] if 1 in t["note_channels_1based"]]
    assert len(ch1_tracks) == 1
    assert ch1_tracks[0]["note_count"] == orig_piano_notes


@pytest.mark.tier3
@pytest.mark.r2
@pytest.mark.r3
def test_t3_r2xr3_sidecar_async_ws_progress_feeds_vst3_lockfree_audition_buffer(
    sidecar_server: Any,
    vst3_probe_env: Any,
    tmp_midi_dir: Path,
) -> None:
    """Features #15 x #20,#21: Sidecar WS async generation feeds VST3 LockFreeMidiTransfer + audition."""
    sub = sidecar_server.post_json(
        "/generate",
        {
            "mode": "new_arrangement",
            "bars": 4,
            "bpm": 100.0,
            "time_sig": "4_4",
            "sampling": {"density": "LOW", "seed": 202},
            "async_job": True,
        },
    )
    assert sub.status_code in (200, 202)
    job_id = sub.json()["job_id"]
    frames = sidecar_server.ws_collect(f"/ws/jobs/{job_id}", timeout=90.0)
    assert frames[-1]["status"] == "completed"
    assert float(frames[-1].get("tokens_per_sec", 0.0)) > 0.0

    _, job_data = sidecar_server.get_json(f"/jobs/{job_id}")
    result = job_data.get("result", job_data)
    ws_mid = tmp_midi_dir / "ws_audition.mid"
    ws_mid.write_bytes(base64.b64decode(result["midi_base64"]))

    bundle = vst3_probe_env.require_bundle()
    host_bin = vst3_probe_env.require_host("juce_probe")
    args = _vst3_probe_args(
        host_bin,
        bundle,
        ["--json", "--import-midi", str(ws_mid), "--test-lockfree-swap", "--test-audition", "--blocks", "32"],
    )
    proc = vst3_probe_env.run_probe(args=args, kind="juce_probe", timeout=60.0)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    payload = json.loads(proc.stdout[proc.stdout.find("{") : proc.stdout.rfind("}") + 1])
    assert payload.get("lockfree_swap_ok") is True
    assert payload.get("non_finite_samples", 0) == 0


# ===========================================================================
# Pair F: R3 x R3 (5 Tests)
# ===========================================================================


@pytest.mark.tier3
@pytest.mark.r3
def test_t3_r3xr3_vst3_state_persistence_cubase_playhead_sync_and_lockfree_processblock(
    vst3_probe_env: Any,
) -> None:
    """Combo E: VST3 State Persistence APVTS/ValueTree + Cubase AudioPlayHead Sync + Lock-free processBlock."""
    bundle = vst3_probe_env.require_bundle()
    host_bin = vst3_probe_env.require_host("juce_probe")
    args = _vst3_probe_args(
        host_bin,
        bundle,
        [
            "--json",
            "--test-state-roundtrip",
            "--test-playhead",
            "--bpm",
            "134",
            "--time-sig",
            "3/4",
            "--test-process-block",
            "--test-lockfree-swap",
            "--blocks",
            "64",
        ],
    )
    proc = vst3_probe_env.run_probe(args=args, kind="juce_probe", timeout=60.0)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    payload = json.loads(proc.stdout[proc.stdout.find("{") : proc.stdout.rfind("}") + 1])
    assert payload.get("state_roundtrip_passed") is True
    assert abs(float(payload.get("synced_bpm", 0.0)) - 134.0) < 0.05
    assert payload.get("synced_time_sig") in ("3/4", [3, 4], "3_4")
    assert int(payload.get("blocks_processed", 0)) >= 64
    assert payload.get("non_finite_samples", 0) == 0
    assert float(payload.get("max_abs_sample", 0.0)) <= 2.0
    assert payload.get("lockfree_swap_ok") is True


@pytest.mark.tier3
@pytest.mark.r3
def test_t3_r3xr3_ui_4zone_1120x720_geometry_and_studio_dark_tokens_under_resize_dpi(
    vst3_probe_env: Any,
    tmp_path: Path,
) -> None:
    """Features #16,#17,#18,#19,#20: Exact 1120x720 4-zone geometry, colors, and PNG IHDR check."""
    png_path = tmp_path / "ui_1120x720.png"
    res = vst3_probe_env.inspect_ui(args=["--json"], output_png=png_path, timeout=60.0)
    ui_data = res["data"]
    _assert_ui_payload_complete(ui_data)

    assert png_path.is_file() and png_path.stat().st_size > 1024
    png_bytes = png_path.read_bytes()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    w, h = struct.unpack("!II", png_bytes[16:24])
    assert (w, h) == (UI_SPEC_CONSTANTS["width"], UI_SPEC_CONSTANTS["height"]) == (1120, 720)


@pytest.mark.tier3
@pytest.mark.r3
def test_t3_r3xr3_zone1_daw_sync_preset_selector_propagates_to_zone3_matrix_and_zone2_ruler(
    vst3_probe_env: Any,
) -> None:
    """Features #17,#18,#19: Zone 1 preset/bars/mode/DAW Sync propagates to Zone 2 & Zone 3."""
    res_folk = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--preset",
            "Chinese Folk Quintet",
            "--bars",
            "16",
            "--mode",
            "FIM Infill",
            "--daw-sync",
            "1",
        ],
        timeout=60.0,
    )
    ui_folk = res_folk["data"]
    _assert_ui_payload_complete(ui_folk)
    assert int(ui_folk["slot_count"]) == 5
    assert int(ui_folk["bars"]) == 16
    assert ui_folk["mode"] == "FIM Infill"
    assert ui_folk["daw_sync"] is True
    assert ui_folk.get("fim_mask_active") is True

    res_img = vst3_probe_env.inspect_ui(
        args=["--json", "--preset", "Image Ensemble 13-Track", "--bars", "8", "--mode", "New Arrangement"],
        timeout=60.0,
    )
    ui_img = res_img["data"]
    _assert_ui_payload_complete(ui_img)
    assert int(ui_img["slot_count"]) == 13
    assert int(ui_img["bars"]) == 8
    assert ui_img["mode"] == "New Arrangement"


@pytest.mark.tier3
@pytest.mark.r3
def test_t3_r3xr3_zone3_track_expansion_channel_edit_and_piano_roll_expression_overlays(
    vst3_probe_env: Any,
) -> None:
    """Features #19,#20: Zone 3 '+' sub-track expansion, channel routing, expression overlays & Zone 4 export."""
    res = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--preset",
            "Modern C-Pop Ballad",
            "--add-subtrack",
            "0",
            "--toggle-state",
            "0=LOCK,1=INFILL",
            "--show-expression-overlays",
            "1",
        ],
        timeout=60.0,
    )
    ui_data = res["data"]
    _assert_ui_payload_complete(ui_data)

    slots = ui_data.get("slots", [])
    assert len(slots) == 7
    channels = [int(s["channel_1based"]) for s in slots]
    assert len(set(channels)) == 7
    assert ui_data.get("expression_overlays_visible") is True
    assert ui_data.get("export_full_enabled") is True
    assert ui_data.get("export_active_enabled") is True


@pytest.mark.tier3
@pytest.mark.r3
def test_t3_r3xr3_zone1_audition_transport_drives_sf2_fallback_synth_without_audio_thread_blocking(
    vst3_probe_env: Any,
) -> None:
    """Features #17,#21,#22: Zone 1 Audition Play/Stop drives SF2/fallback synth + APVTS persistence."""
    bundle = vst3_probe_env.require_bundle()
    host_bin = vst3_probe_env.require_host("juce_probe")
    args = _vst3_probe_args(
        host_bin,
        bundle,
        ["--json", "--test-audition", "--test-sf2-fallback", "--test-state-roundtrip", "--blocks", "32"],
    )
    proc = vst3_probe_env.run_probe(args=args, kind="juce_probe", timeout=60.0)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    payload = json.loads(proc.stdout[proc.stdout.find("{") : proc.stdout.rfind("}") + 1])
    assert payload.get("non_finite_samples", 0) == 0
    assert float(payload.get("audition_play_peak", 0.0)) > 0.0
    assert float(payload.get("audition_stop_peak", 1.0)) < 1e-4
    assert payload.get("audio_thread_violations", 0) == 0
    assert payload.get("state_roundtrip_passed") is True
