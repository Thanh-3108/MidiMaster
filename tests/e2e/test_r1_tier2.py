"""Tier 2 Opaque-Box Boundary, Corner & Negative E2E Tests for R1 (`midimaster/`).

Covers Features #1-#9 from PROJECT.md with >= 5 boundary/malformed/corner tests per feature.
Top-level imports are strictly restricted to Python stdlib, mido, pytest, and tests.e2e.helpers
so pytest collection completes in < 1s with zero warnings even before optional dependencies load.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Sequence

import mido
import pytest

from tests.e2e.helpers import (
    build_synthetic_midi_bytes,
    inspect_midi_bytes,
)

pytestmark = [pytest.mark.tier2, pytest.mark.r1]


# ---------------------------------------------------------------------------
# Lazy-import local helpers (never imported at module collection time)
# ---------------------------------------------------------------------------


def _tiny_cpu_model(seq_len: int = 512, seed: int = 1234):
    import torch
    from midimaster.model import MidiMasterModel, MidiModelConfig

    torch.manual_seed(seed)
    cfg = MidiModelConfig(
        vocab_size=852,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=64,
        seq_len=seq_len,
        dropout=0.0,
    )
    model = MidiMasterModel(cfg)
    model.eval()
    return model, torch.device("cpu")


def _make_note(
    bar_idx: int,
    beat_offset: float,
    dur_beats: float,
    pitch: int,
    vel: int = 90,
    tpb: int = 480,
    beats_per_bar: float = 4.0,
) -> Dict[str, Any]:
    bar_ticks = int(round(beats_per_bar * tpb))
    start_t = int(round(bar_idx * bar_ticks + beat_offset * tpb))
    dur_t = max(1, int(round(dur_beats * tpb)))
    return {
        "start_ticks": start_t,
        "dur_ticks": dur_t,
        "pitch": int(pitch),
        "velocity": int(vel),
        "bar": int(bar_idx),
        "pos_ticks": int(start_t % bar_ticks),
        "source": "LOCK",
    }


def _make_8bar_3slot_arrangement():
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec

    piano_notes = []
    erhu_notes = []
    bass_notes = []
    roots = [60, 65, 67, 60, 62, 67, 60, 60]
    for b in range(8):
        root = roots[b]
        for beat in range(4):
            piano_notes.append(_make_note(b, beat, 0.5, root + (0 if beat % 2 == 0 else 4), 88))
        erhu_notes.append(_make_note(b, 0.0, 1.0, root + 12, 92))
        erhu_notes.append(_make_note(b, 2.0, 1.0, root + 16, 86))
        bass_notes.append(_make_note(b, 0.0, 2.0, root - 24, 96))

    return [
        TrackSlotSpec(
            slot_idx=0,
            label="Piano",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
            notes=piano_notes,
        ),
        TrackSlotSpec(
            slot_idx=1,
            label="Erhu",
            inst_id=129,
            role_id=ROLE_TO_ID["MELODY_LEAD"],
            channel_1based=2,
            state="INFILL",
            notes=erhu_notes,
        ),
        TrackSlotSpec(
            slot_idx=2,
            label="Bass",
            inst_id=33,
            role_id=ROLE_TO_ID["BASS"],
            channel_1based=3,
            state="LOCK",
            notes=bass_notes,
        ),
    ]


def _extract_fim_sections(vocab: Sequence[str], token_ids: Sequence[int]) -> Dict[str, List[str]]:
    toks = [vocab[i] for i in token_ids]
    p_idx = toks.index("<FIM_PREFIX>")
    s_idx = toks.index("<FIM_SUFFIX>")
    m_idx = toks.index("<FIM_MIDDLE>")
    return {
        "header": toks[:p_idx],
        "prefix": toks[p_idx + 1 : s_idx],
        "suffix": toks[s_idx + 1 : m_idx],
        "middle": toks[m_idx + 1 :],
    }


def _split_bars(tokens: Sequence[str]) -> List[List[str]]:
    bars: List[List[str]] = []
    cur: List[str] = []
    for t in tokens:
        if t == "BAR":
            if cur:
                bars.append(cur)
            cur = ["BAR"]
        elif cur:
            cur.append(t)
    if cur:
        bars.append(cur)
    return bars


# ===========================================================================
# Feature #1: Boundary & Corner Cases (5 tests)
# ===========================================================================


def test_f01_t2_tpb_override_preserves_vocab_852() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok_default = MidiMasterTokenizer()
    tok_48 = MidiMasterTokenizer(ticks_per_beat=48)
    assert tok_48.vocab_size == 852
    assert tok_48.vocab == tok_default.vocab
    assert tok_48.token_to_id == tok_default.token_to_id


def test_f01_t2_out_of_range_token_ids_ignored_on_decode() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    valid = [
        tok.bos_id,
        tok.token_to_id["TEMPO_10"],
        tok.token_to_id["TIMESIG_4_4"],
        tok.sep_id,
        -1,
        852,
        9999,
        tok.bar_id,
        tok.token_to_id["CHORD_C_maj"],
        tok.token_to_id["INST_0"],
        tok.token_to_id["ROLE_3"],
        tok.token_to_id["POS_0"],
        -42,
        tok.token_to_id["PITCH_60"],
        tok.token_to_id["VEL_20"],
        tok.token_to_id["DUR_15"],
        tok.track_end_id,
        123456,
        tok.eos_id,
    ]
    slots = tok.decode_tokens_to_slots(valid, target_ticks_per_beat=480)
    assert len(slots) == 1
    assert len(slots[0].notes) == 1
    assert slots[0].notes[0]["pitch"] == 60

    score = tok.decode_tokens_to_score(valid)
    assert len(score.tracks) == 1
    assert score.tracks[0].notes[0].pitch == 60


def test_f01_t2_drum_pitch_and_velocity_clamping() -> None:
    import symusic
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    score = symusic.Score(480)
    score.tempos.append(symusic.Tempo(time=0, qpm=120.0))
    score.time_signatures.append(symusic.TimeSignature(time=0, numerator=4, denominator=4))
    drum_tr = symusic.Track(name="Drums", program=0, is_drum=True)
    drum_tr.notes.append(symusic.Note(time=0, duration=120, pitch=10, velocity=0))
    drum_tr.notes.append(symusic.Note(time=480, duration=120, pitch=110, velocity=127))
    score.tracks.append(drum_tr)

    ids = tok.encode_bar_span_fim(score, target_slot_idx=0, bar_start=0, bar_end=0, include_middle=True)
    names = [tok.vocab[i] for i in ids]
    assert "DRUM_27" in names
    assert "DRUM_87" in names
    assert "DRUM_10" not in tok.token_to_id
    assert "DRUM_110" not in tok.token_to_id
    for v_bin in (0, 31):
        deq = tok._dequantize_velocity(v_bin)
        assert 1 <= deq <= 127


def test_f01_t2_max_bar_pos_144_in_6_4_and_7_4() -> None:
    import symusic
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()

    # 6/4 at 24 TPB = 144 positions (POS_0..POS_143 valid)
    score_6_4 = symusic.Score(24)
    score_6_4.time_signatures.append(symusic.TimeSignature(time=0, numerator=6, denominator=4))
    tr_6 = symusic.Track(name="Piano", program=0, is_drum=False)
    tr_6.notes.append(symusic.Note(time=143, duration=1, pitch=60, velocity=80))
    score_6_4.tracks.append(tr_6)
    ids_6 = tok.encode_bar_span_fim(score_6_4, target_slot_idx=0, bar_start=0, bar_end=0, include_middle=True)
    assert "POS_143" in [tok.vocab[i] for i in ids_6]

    # 7/4 at 24 TPB = 168 positions; positions >= 144 are dropped safely without invalid POS_144+ tokens
    score_7_4 = symusic.Score(24)
    score_7_4.time_signatures.append(symusic.TimeSignature(time=0, numerator=7, denominator=4))
    tr_7 = symusic.Track(name="Piano", program=0, is_drum=False)
    tr_7.notes.append(symusic.Note(time=0, duration=12, pitch=60, velocity=80))
    tr_7.notes.append(symusic.Note(time=150, duration=12, pitch=64, velocity=80))
    score_7_4.tracks.append(tr_7)
    ids_7 = tok.encode_bar_span_fim(score_7_4, target_slot_idx=0, bar_start=0, bar_end=0, include_middle=True)
    assert all(0 <= i < 852 for i in ids_7)
    assert "POS_144" not in tok.token_to_id


def test_f01_t2_duration_bounds_and_independent_instances() -> None:
    from midimaster.tokenizer import DURATION_TICKS, MidiMasterTokenizer

    t1 = MidiMasterTokenizer()
    t2 = MidiMasterTokenizer()
    assert t1.vocab == t2.vocab
    assert t1.token_to_id == t2.token_to_id
    assert DURATION_TICKS[0] == 1
    assert DURATION_TICKS[-1] == 504
    assert t1.vocab[0] == "<PAD>"
    assert t1.vocab[851] == "PEDAL_1"


# ===========================================================================
# Feature #2: Boundary & Corner Cases (6 tests)
# ===========================================================================


def test_f02_t2_invalid_bar_span_raises_value_error() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    with pytest.raises(ValueError):
        tok.encode_bar_span_fim(slots, target_slot_idx=1, bar_start=-1, bar_end=2)
    with pytest.raises(ValueError):
        tok.encode_bar_span_fim(slots, target_slot_idx=1, bar_start=4, bar_end=2)


def test_f02_t2_empty_score_or_slots_raises_value_error() -> None:
    import symusic
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    with pytest.raises(ValueError):
        tok.encode_bar_span_fim([], target_slot_idx=0, bar_start=0, bar_end=1)
    with pytest.raises(ValueError):
        tok.encode_bar_span_fim(symusic.Score(480), target_slot_idx=0, bar_start=0, bar_end=1)


def test_f02_t2_single_bar_span_bar0_and_last_bar() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()

    ids_bar0 = tok.encode_bar_span_fim(slots, target_slot_idx=1, bar_start=0, bar_end=0, chunk_bars=8, max_tokens=1500)
    sec0 = _extract_fim_sections(tok.vocab, ids_bar0)
    prefix0 = _split_bars(sec0["prefix"])
    assert len(prefix0) == 8
    assert "INST_129" not in prefix0[0]
    assert all("INST_129" in prefix0[b] for b in range(1, 8))
    assert len(_split_bars(sec0["middle"][:-1])) == 1

    ids_bar7 = tok.encode_bar_span_fim(slots, target_slot_idx=1, bar_start=7, bar_end=7, chunk_bars=8, max_tokens=1500)
    sec7 = _extract_fim_sections(tok.vocab, ids_bar7)
    prefix7 = _split_bars(sec7["prefix"])
    assert len(prefix7) == 8
    assert "INST_129" not in prefix7[7]
    assert all("INST_129" in prefix7[b] for b in range(0, 7))
    assert len(_split_bars(sec7["middle"][:-1])) == 1


def test_f02_t2_muted_empty_target_slot_still_emits_suffix() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    slots[1] = TrackSlotSpec(
        slot_idx=1,
        label="Empty Erhu",
        inst_id=129,
        role_id=ROLE_TO_ID["MELODY_LEAD"],
        channel_1based=2,
        state="MUTE",
        notes=[],
    )
    ids = tok.encode_bar_span_fim(slots, target_slot_idx=1, bar_start=2, bar_end=3, include_middle=False)
    sec = _extract_fim_sections(tok.vocab, ids)
    assert "REQ_INST_129" in sec["header"]
    assert sec["suffix"] == ["INST_129", "ROLE_0"]
    assert tok.vocab[ids[-1]] == "<FIM_MIDDLE>"


def test_f02_t2_tight_max_tokens_budget_shrinks_context() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    ids = tok.encode_bar_span_fim(
        slots,
        target_slot_idx=1,
        bar_start=3,
        bar_end=4,
        chunk_bars=8,
        max_tokens=160,
        include_middle=True,
    )
    assert len(ids) <= 160
    assert tok.fim_prefix_id in ids
    assert tok.fim_suffix_id in ids
    assert tok.fim_middle_id in ids


def test_f02_t2_full_chunk_span_omits_target_from_all_prefix_bars() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    ids = tok.encode_bar_span_fim(
        slots,
        target_slot_idx=1,
        bar_start=0,
        bar_end=7,
        chunk_bars=8,
        max_tokens=2000,
        include_middle=True,
    )
    sec = _extract_fim_sections(tok.vocab, ids)
    prefix_bars = _split_bars(sec["prefix"])
    assert len(prefix_bars) == 8
    assert all("INST_129" not in b for b in prefix_bars)
    assert all("INST_0" in b for b in prefix_bars)
    assert len(_split_bars(sec["middle"][:-1])) == 8


# ===========================================================================
# Feature #3: Boundary & Corner Cases (5 tests)
# ===========================================================================


def test_f03_t2_unknown_target_slot_idx_raises_value_error() -> None:
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    fim_ids = [tok.fim_middle_id, tok.bar_id, tok.eos_id]
    with pytest.raises(ValueError):
        tok.decode_tokens_to_slots(fim_ids, base_slots=slots, target_slot_idx=999, bar_start=1, bar_end=2)

    model, device = _tiny_cpu_model(seq_len=256, seed=5)
    with pytest.raises(ValueError):
        infill_bar_span_on_midi(
            model=model,
            tok=tok,
            device=device,
            input_source=slots,
            target_slot_idx=999,
            bar_start=1,
            bar_end=2,
        )


def test_f03_t2_empty_fim_middle_clears_span_preserves_outside() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    base = _make_8bar_3slot_arrangement()
    orig_outside = [
        copy.deepcopy(n)
        for n in base[1].notes
        if n["start_ticks"] < 2 * 1920 or n["start_ticks"] >= 4 * 1920
    ]
    fim_ids = [tok.fim_middle_id, tok.bar_id, tok.bar_id, tok.eos_id]
    merged = tok.decode_tokens_to_slots(
        fim_ids,
        base_slots=base,
        target_slot_idx=1,
        bar_start=2,
        bar_end=3,
        default_time_sig="4_4",
        target_ticks_per_beat=480,
    )
    span_notes = [n for n in merged[1].notes if 2 * 1920 <= n["start_ticks"] < 4 * 1920]
    assert span_notes == []
    assert merged[1].notes == orig_outside


def test_f03_t2_excess_bars_ignored_and_long_duration_clamped() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    base = _make_8bar_3slot_arrangement()
    orig_bar3_onward = [copy.deepcopy(n) for n in base[1].notes if n["start_ticks"] >= 3 * 1920]

    # Decode 4 BAR blocks for bar_start=1, bar_end=2 with DUR_47 (504 ticks at 24 TPB = 10080 ticks at 480 TPB)
    fim_toks = [
        "<FIM_MIDDLE>",
        "BAR", "INST_129", "ROLE_0", "POS_0", "PITCH_72", "VEL_20", "DUR_15", "<TRACK_END>",
        "BAR", "INST_129", "ROLE_0", "POS_72", "PITCH_74", "VEL_20", "DUR_47", "<TRACK_END>",
        "BAR", "INST_129", "ROLE_0", "POS_0", "PITCH_88", "VEL_20", "DUR_15", "<TRACK_END>",
        "BAR", "INST_129", "ROLE_0", "POS_0", "PITCH_89", "VEL_20", "DUR_15", "<TRACK_END>",
        "<EOS>",
    ]
    merged = tok.decode_tokens_to_slots(
        [tok.token_to_id[t] for t in fim_toks],
        base_slots=base,
        target_slot_idx=1,
        bar_start=1,
        bar_end=2,
        default_time_sig="4_4",
        target_ticks_per_beat=480,
    )
    span_end_t = 3 * 1920
    infilled = [n for n in merged[1].notes if n["source"] == "INFILL"]
    assert len(infilled) == 2
    assert all(n["start_ticks"] + n["dur_ticks"] <= span_end_t for n in infilled)
    assert all(n["pitch"] not in (88, 89) for n in merged[1].notes)
    after_span = [n for n in merged[1].notes if n["start_ticks"] >= span_end_t]
    assert after_span == orig_bar3_onward


def test_f03_t2_sustain_pedal_parity_across_splice_boundary() -> None:
    from midimaster.routing import export_slots_to_midi_bytes
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    base = _make_8bar_3slot_arrangement()
    # Pre-span pedal pressed at tick 480 (bar 0), released inside replaced span at tick 2 * 1920 + 240
    base[0].sustain_pedals = [
        {"time_ticks": 480, "value": 127},
        {"time_ticks": 2 * 1920 + 240, "value": 0},
    ]
    # Unclosed PEDAL_1 inside <FIM_MIDDLE> for bar_start=2, bar_end=3
    fim_toks = [
        "<FIM_MIDDLE>",
        "BAR", "INST_0", "ROLE_3", "POS_0", "PEDAL_1", "PITCH_60", "VEL_20", "DUR_15", "<TRACK_END>",
        "BAR", "INST_0", "ROLE_3", "POS_0", "PITCH_64", "VEL_20", "DUR_15", "<TRACK_END>",
        "<EOS>",
    ]
    merged = tok.decode_tokens_to_slots(
        [tok.token_to_id[t] for t in fim_toks],
        base_slots=base,
        target_slot_idx=0,
        bar_start=2,
        bar_end=3,
        default_time_sig="4_4",
        target_ticks_per_beat=480,
    )
    pedals = merged[0].sustain_pedals
    # First release closes pre-span pedal at span_start_t (3840), last release closes infill pedal <= 4*1920 - 1
    assert pedals[0] == {"time_ticks": 480, "value": 127}
    assert any(cc["time_ticks"] == 2 * 1920 and cc["value"] == 0 for cc in pedals)
    assert pedals[-1]["value"] == 0
    assert pedals[-1]["time_ticks"] < 4 * 1920

    exported = export_slots_to_midi_bytes(merged, bpm=120.0, time_sig="4_4", ticks_per_beat=480)
    assert inspect_midi_bytes(exported)["stuck_pedal_tracks"] == 0


def test_f03_t2_drum_slot_splice_ignores_bends_and_pedals() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    base = [
        TrackSlotSpec(
            slot_idx=0,
            label="Drums",
            inst_id=128,
            role_id=ROLE_TO_ID["DRUMS"],
            channel_1based=10,
            state="INFILL",
            is_drum=True,
            notes=[_make_note(0, 0.0, 0.5, 36)],
        )
    ]
    fim_toks = [
        "<FIM_MIDDLE>",
        "BAR", "INST_128", "ROLE_6", "POS_0", "PEDAL_1", "BEND_12", "DRUM_38", "VEL_24", "DUR_5", "<TRACK_END>",
        "<EOS>",
    ]
    merged = tok.decode_tokens_to_slots(
        [tok.token_to_id[t] for t in fim_toks],
        base_slots=base,
        target_slot_idx=0,
        bar_start=1,
        bar_end=1,
        default_time_sig="4_4",
        target_ticks_per_beat=480,
    )
    assert merged[0].pitch_bends == []
    assert merged[0].sustain_pedals == []
    infilled = [n for n in merged[0].notes if n["source"] == "INFILL"]
    assert len(infilled) == 1
    assert infilled[0]["pitch"] == 38
    assert infilled[0]["bar"] == 1


# ===========================================================================
# Feature #4: Boundary & Corner Cases (5 tests)
# ===========================================================================


def test_f04_t2_short_chords_cycle_true_vs_false() -> None:
    from midimaster.generate import autoregressive_generate, build_generation_prompt
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    prompt = build_generation_prompt(tok, inst_ids=[0], bpm=120.0, time_sig="4_4", scale="MAJOR")
    c_id = tok.token_to_id["CHORD_C_maj"]

    m_cyc, d_cyc = _tiny_cpu_model(seq_len=512, seed=13)
    out_cyc = autoregressive_generate(
        model=m_cyc,
        tok=tok,
        prompt_ids=prompt,
        device=d_cyc,
        max_new_tokens=120,
        min_bars=4,
        max_bars=4,
        allowed_inst_ids={0},
        forced_chord_ids=[c_id],
        cycle_chords=True,
        max_events_per_track_bar=2,
        temperature=0.0,
    )
    after_cyc = out_cyc[len(prompt) :]
    chords_cyc = [tok.vocab[after_cyc[i + 1]] for i, tid in enumerate(after_cyc[:-1]) if tid == tok.bar_id]
    assert chords_cyc[:4] == ["CHORD_C_maj"] * 4

    m_nocyc, d_nocyc = _tiny_cpu_model(seq_len=512, seed=13)
    out_nocyc = autoregressive_generate(
        model=m_nocyc,
        tok=tok,
        prompt_ids=prompt,
        device=d_nocyc,
        max_new_tokens=120,
        min_bars=4,
        max_bars=4,
        allowed_inst_ids={0},
        forced_chord_ids=[c_id],
        cycle_chords=False,
        max_events_per_track_bar=2,
        temperature=0.0,
    )
    after_nocyc = out_nocyc[len(prompt) :]
    chords_nocyc = [tok.vocab[after_nocyc[i + 1]] for i, tid in enumerate(after_nocyc[:-1]) if tid == tok.bar_id]
    assert chords_nocyc[:4] == ["CHORD_C_maj", "CHORD_NONE", "CHORD_NONE", "CHORD_NONE"]


def test_f04_t2_more_chords_than_bars_truncates_cleanly() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=19)
    tok = MidiMasterTokenizer()
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        inst_ids=[0],
        bars=3,
        chords=["C", "D", "E", "F", "G", "A", "B", "Cmaj7"],
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=120,
        seed=19,
    )
    assert len(res.chords_used) == 3
    assert res.chords_used == ["CHORD_C_maj", "CHORD_D_maj", "CHORD_E_maj"]


def test_f04_t2_none_synonyms_and_whitespace_map_to_chord_none() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=23)
    tok = MidiMasterTokenizer()
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        inst_ids=[0],
        bars=4,
        chords=["", "N.C.", "-", "NO CHORD"],
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=120,
        seed=23,
    )
    assert res.chords_used == ["CHORD_NONE"] * 4


def test_f04_t2_infill_chord_list_modes_span_full_and_short() -> None:
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()

    # Case A: len(chords) > bar_end -> full-song bar indexing
    m1, d1 = _tiny_cpu_model(seq_len=512, seed=29)
    full_chords = ["C", "D", "Em7", "Fmaj7", "G7", "Am", "Bdim", "C"]
    res_full = infill_bar_span_on_midi(
        model=m1,
        tok=tok,
        device=d1,
        input_source=slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=4,
        chords=full_chords,
        max_new_tokens=80,
        temperature=0.0,
        seed=29,
    )
    assert res_full.chords_used == ["CHORD_E_min7", "CHORD_F_maj7", "CHORD_G_7"]

    # Case B: len(chords) < span_len -> cycles over span
    m2, d2 = _tiny_cpu_model(seq_len=512, seed=29)
    res_short = infill_bar_span_on_midi(
        model=m2,
        tok=tok,
        device=d2,
        input_source=slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=4,
        chords=["Am", "F"],
        max_new_tokens=80,
        temperature=0.0,
        seed=29,
    )
    assert res_short.chords_used == ["CHORD_A_min", "CHORD_F_maj", "CHORD_A_min"]


def test_f04_t2_cancel_event_halts_autoregressive_generate() -> None:
    from midimaster.generate import autoregressive_generate, build_generation_prompt
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=256, seed=31)
    tok = MidiMasterTokenizer()
    prompt = build_generation_prompt(tok, inst_ids=[0], bpm=120.0)
    cancel = threading.Event()
    cancel.set()
    out = autoregressive_generate(
        model=model,
        tok=tok,
        prompt_ids=prompt,
        device=device,
        max_new_tokens=64,
        cancel_event=cancel,
    )
    assert out == prompt


# ===========================================================================
# Feature #5: Boundary & Corner Cases (5 tests)
# ===========================================================================


def test_f05_t2_6_9_chords_not_split_as_slash_bass() -> None:
    from midimaster.chords import parse_chord_symbol

    assert parse_chord_symbol("C6/9") == ("CHORD_C_maj", None)
    assert parse_chord_symbol("Cm6/9") == ("CHORD_C_min", None)
    assert parse_chord_symbol("G6/9") == ("CHORD_G_maj", None)


def test_f05_t2_double_accidentals_and_slash_double_accidentals() -> None:
    from midimaster.chords import parse_chord_symbol

    assert parse_chord_symbol("C##") == ("CHORD_D_maj", None)
    assert parse_chord_symbol("Dbbm7") == ("CHORD_C_min7", None)
    assert parse_chord_symbol("G/F##") == ("CHORD_G_maj", 7)
    assert parse_chord_symbol("C/Bbb") == ("CHORD_C_maj", 9)


def test_f05_t2_case_whitespace_and_parenthesized_alterations() -> None:
    from midimaster.chords import parse_chord_symbol

    assert parse_chord_symbol("  am7(b5)  ") == ("CHORD_A_min7", None)
    assert parse_chord_symbol("f#m(maj7)") == ("CHORD_Fs_min", None)
    assert parse_chord_symbol("C7(b9,#11)") == ("CHORD_C_7", None)
    assert parse_chord_symbol("g7(alt)/b") == ("CHORD_G_7", 11)
    assert parse_chord_symbol("EM9") == ("CHORD_E_maj7", None)


def test_f05_t2_null_empty_and_malformed_inputs_never_raise() -> None:
    from midimaster.chords import VALID_CHORD_TOKENS, parse_chord_symbol

    for bad in ("", "   ", "-", "NC", "N/C", "N.C.", "NO CHORD", "???", "Hmaj7", "123/B"):
        tok, bass = parse_chord_symbol(bad)  # type: ignore[arg-type]
        assert tok == "CHORD_NONE"
        assert tok in VALID_CHORD_TOKENS
        assert bass is None or (0 <= bass <= 11)

    assert parse_chord_symbol(None) == ("CHORD_NONE", None)  # type: ignore[arg-type]
    assert parse_chord_symbol("C/Z") == ("CHORD_C_maj", None)
    assert parse_chord_symbol("G/") == ("CHORD_G_maj", None)


def test_f05_t2_all_73_canonical_tokens_roundtrip() -> None:
    from midimaster.chords import chord_token_to_display, normalize_chord_symbol, parse_chord_symbol
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    chord_vocab = tok.vocab[200:273]
    assert len(chord_vocab) == 73
    for c_tok in chord_vocab:
        parsed_tok, bass_pc = parse_chord_symbol(c_tok)
        assert parsed_tok == c_tok
        assert bass_pc is None
        assert normalize_chord_symbol(c_tok) == c_tok
        disp = chord_token_to_display(c_tok)
        assert isinstance(disp, str) and len(disp) >= 1
        if c_tok == "CHORD_NONE":
            assert disp == "NC"
        else:
            assert normalize_chord_symbol(disp) == c_tok


# ===========================================================================
# Feature #6: Boundary & Corner Cases (5 tests)
# ===========================================================================


def test_f06_t2_negative_chord_bias_repels_chord_tones() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    m_neg, d_neg = _tiny_cpu_model(seq_len=512, seed=41)
    r_neg = generate_arrangement_slots(
        model=m_neg,
        tok=tok,
        device=d_neg,
        inst_ids=[0],
        bars=4,
        chords=["C"],
        chord_bias=-15.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=140,
        seed=41,
    )
    m_pos, d_pos = _tiny_cpu_model(seq_len=512, seed=41)
    r_pos = generate_arrangement_slots(
        model=m_pos,
        tok=tok,
        device=d_pos,
        inst_ids=[0],
        bars=4,
        chords=["C"],
        chord_bias=15.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=140,
        seed=41,
    )
    c_pcs = {0, 4, 7}
    neg_notes = [n for s in r_neg.slots for n in s.notes]
    pos_notes = [n for s in r_pos.slots for n in s.notes]
    assert len(neg_notes) > 0 and len(pos_notes) > 0
    neg_ratio = sum(1 for n in neg_notes if (n["pitch"] % 12) in c_pcs) / len(neg_notes)
    pos_ratio = sum(1 for n in pos_notes if (n["pitch"] % 12) in c_pcs) / len(pos_notes)
    assert neg_ratio < pos_ratio
    assert neg_ratio <= 0.15
    assert pos_ratio >= 0.90


def test_f06_t2_extreme_chord_bias_stays_finite_and_valid() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=43)
    tok = MidiMasterTokenizer()
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        inst_ids=[0],
        bars=2,
        chords=["G7"],
        chord_bias=100.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=90,
        seed=43,
    )
    notes = [n for s in res.slots for n in s.notes]
    assert len(notes) > 0
    assert all(0 <= n["pitch"] <= 127 for n in notes)
    assert all((n["pitch"] % 12) in {7, 11, 2, 5} for n in notes)


def test_f06_t2_scale_lock_true_vs_false_on_chromatic_chord() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    # F# major = {6, 10, 1} has zero overlap with C major = {0, 2, 4, 5, 7, 9, 11}
    c_major_pcs = {0, 2, 4, 5, 7, 9, 11}
    fs_major_pcs = {6, 10, 1}

    m_lock, d_lock = _tiny_cpu_model(seq_len=512, seed=47)
    r_lock = generate_arrangement_slots(
        model=m_lock,
        tok=tok,
        device=d_lock,
        inst_ids=[0],
        bars=2,
        chords=["F#"],
        scale="MAJOR",
        root_pc=0,
        scale_lock=True,
        chord_bias=12.0,
        temperature=0.0,
        max_new_tokens=90,
        seed=47,
    )
    lock_pcs = {n["pitch"] % 12 for s in r_lock.slots for n in s.notes}
    assert len(lock_pcs) > 0
    assert lock_pcs.issubset(c_major_pcs)

    m_free, d_free = _tiny_cpu_model(seq_len=512, seed=47)
    r_free = generate_arrangement_slots(
        model=m_free,
        tok=tok,
        device=d_free,
        inst_ids=[0],
        bars=2,
        chords=["F#"],
        scale="MAJOR",
        root_pc=0,
        scale_lock=False,
        chord_bias=12.0,
        temperature=0.0,
        max_new_tokens=90,
        seed=47,
    )
    free_pcs = {n["pitch"] % 12 for s in r_free.slots for n in s.notes}
    assert len(free_pcs) > 0
    assert free_pcs.issubset(fs_major_pcs)


def test_f06_t2_slash_bass_low_vs_high_register_slots() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    m_bass, d_bass = _tiny_cpu_model(seq_len=512, seed=53)
    r_bass = generate_arrangement_slots(
        model=m_bass,
        tok=tok,
        device=d_bass,
        inst_ids=[33],  # Bass Guitar (ROLE_BASS)
        bars=2,
        chords=["G/B"],
        chord_bias=12.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=80,
        seed=53,
    )
    bass_notes = [n for s in r_bass.slots for n in s.notes]
    assert len(bass_notes) > 0
    assert all((n["pitch"] % 12) in {7, 11, 2} for n in bass_notes)
    assert 11 in [n["pitch"] % 12 for n in bass_notes]

    m_flute, d_flute = _tiny_cpu_model(seq_len=512, seed=53)
    r_flute = generate_arrangement_slots(
        model=m_flute,
        tok=tok,
        device=d_flute,
        inst_ids=[73],  # Flute (ROLE_MELODY_LEAD)
        bars=2,
        chords=["G/B"],
        chord_bias=12.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=80,
        seed=53,
    )
    flute_notes = [n for s in r_flute.slots for n in s.notes]
    assert len(flute_notes) > 0
    assert all((n["pitch"] % 12) in {7, 11, 2} for n in flute_notes)


def test_f06_t2_all_73_chord_tokens_pitch_class_sets() -> None:
    from midimaster.chords import chord_token_to_pitch_classes
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    assert chord_token_to_pitch_classes("CHORD_NONE") == set()
    for c_tok in tok.vocab[201:273]:
        pcs = chord_token_to_pitch_classes(c_tok)
        assert len(pcs) in (3, 4)
        assert all(0 <= pc <= 11 for pc in pcs)


# ===========================================================================
# Feature #7: Boundary & Corner Cases (5 tests)
# ===========================================================================


def test_f07_t2_empty_slots_and_single_note_bar_return_chord_none() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots

    assert detect_chords_from_slots([], total_bars=3, time_sig="4_4") == ["CHORD_NONE"] * 3

    slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Piano",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
            notes=[_make_note(0, 0.0, 1.0, 60)],  # only 1 note in bar 0 -> histogram sum < 2.0
        )
    ]
    assert detect_chords_from_slots(slots, total_bars=2, time_sig="4_4") == ["CHORD_NONE", "CHORD_NONE"]


def test_f07_t2_chromatic_cluster_below_threshold_returns_none() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots

    # 8 distinct chromatic pitch classes in bar 0 => max chord score < 0.45
    slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Cluster",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
            notes=[_make_note(0, i * 0.25, 0.25, 60 + i) for i in range(8)],
        )
    ]
    assert detect_chords_from_slots(slots, total_bars=1, time_sig="4_4") == ["CHORD_NONE"]


def test_f07_t2_note_just_before_vs_on_bar_boundary_2_4() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots

    # 2/4 at 480 TPB => bar_ticks = 960. Tick 959 is bar 0; tick 960 is bar 1.
    notes = [
        {"start_ticks": 0, "dur_ticks": 240, "pitch": 60, "velocity": 90},
        {"start_ticks": 480, "dur_ticks": 240, "pitch": 64, "velocity": 90},
        {"start_ticks": 959, "dur_ticks": 120, "pitch": 67, "velocity": 90},    # bar 0 -> C major
        {"start_ticks": 960, "dur_ticks": 240, "pitch": 62, "velocity": 90},    # bar 1 -> D minor
        {"start_ticks": 1200, "dur_ticks": 240, "pitch": 65, "velocity": 90},
        {"start_ticks": 1440, "dur_ticks": 240, "pitch": 69, "velocity": 90},
    ]
    slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Piano",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
            notes=notes,
        )
    ]
    assert detect_chords_from_slots(slots, total_bars=2, time_sig="2_4", ticks_per_beat=480) == [
        "CHORD_C_maj",
        "CHORD_D_min",
    ]


def test_f07_t2_non_480_tpb_960_and_240() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots

    for tpb in (240, 960):
        bar_ticks = 4 * tpb
        notes = [
            {"start_ticks": 0, "dur_ticks": tpb, "pitch": 60, "velocity": 90},
            {"start_ticks": tpb, "dur_ticks": tpb, "pitch": 64, "velocity": 90},
            {"start_ticks": 2 * tpb, "dur_ticks": tpb, "pitch": 67, "velocity": 90},
            {"start_ticks": bar_ticks, "dur_ticks": tpb, "pitch": 67, "velocity": 90},
            {"start_ticks": bar_ticks + tpb, "dur_ticks": tpb, "pitch": 71, "velocity": 90},
            {"start_ticks": bar_ticks + 2 * tpb, "dur_ticks": tpb, "pitch": 74, "velocity": 90},
        ]
        slots = [
            TrackSlotSpec(
                slot_idx=0,
                label="Piano",
                inst_id=0,
                role_id=ROLE_TO_ID["ACCOMPANIMENT"],
                channel_1based=1,
                state="LOCK",
                notes=notes,
            )
        ]
        assert detect_chords_from_slots(slots, total_bars=2, time_sig="4_4", ticks_per_beat=tpb) == [
            "CHORD_C_maj",
            "CHORD_G_maj",
        ]


def test_f07_t2_odd_time_sigs_5_4_7_8_and_locked_only_alias() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots, import_midi_to_slots

    # 5/4 at 480 TPB = 2400 ticks/bar
    raw_5_4 = build_synthetic_midi_bytes(
        [
            {
                "name": "Piano",
                "program": 0,
                "channel": 1,
                "notes": [
                    (0, 480, 60, 90), (0, 480, 64, 90), (0, 480, 67, 90),
                    (2400, 480, 65, 90), (2400, 480, 69, 90), (2400, 480, 72, 90),
                ],
            }
        ],
        time_sig=(5, 4),
        tpq=480,
        bars=2,
    )
    arr_5_4 = import_midi_to_slots(raw_5_4)
    assert arr_5_4.time_sig == "5_4"
    assert arr_5_4.detected_chords == ["CHORD_C_maj", "CHORD_F_maj"]

    # 7/8 at 480 TPB = 1680 ticks/bar + total_bars=0 clamping + locked_only alias
    slots_7_8 = [
        TrackSlotSpec(
            slot_idx=0,
            label="Lock",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
            notes=[
                {"start_ticks": 0, "dur_ticks": 240, "pitch": 69, "velocity": 90},
                {"start_ticks": 240, "dur_ticks": 240, "pitch": 72, "velocity": 90},
                {"start_ticks": 480, "dur_ticks": 240, "pitch": 76, "velocity": 90},
                {"start_ticks": 1680, "dur_ticks": 240, "pitch": 67, "velocity": 90},
                {"start_ticks": 1920, "dur_ticks": 240, "pitch": 71, "velocity": 90},
                {"start_ticks": 2160, "dur_ticks": 240, "pitch": 74, "velocity": 90},
                {"start_ticks": 99999, "dur_ticks": 240, "pitch": 61, "velocity": 90},  # past end
            ],
        ),
        TrackSlotSpec(
            slot_idx=1,
            label="Infill",
            inst_id=40,
            role_id=ROLE_TO_ID["MELODY_LEAD"],
            channel_1based=2,
            state="INFILL",
            notes=[{"start_ticks": 0, "dur_ticks": 480, "pitch": 66, "velocity": 90}] * 6,
        ),
    ]
    c_only = detect_chords_from_slots(slots_7_8, total_bars=2, time_sig="7_8", only_locked=True)
    c_alias = detect_chords_from_slots(slots_7_8, total_bars=2, time_sig="7_8", locked_only=True)
    assert c_only == c_alias == ["CHORD_A_min", "CHORD_G_maj"]
    assert len(detect_chords_from_slots(slots_7_8, total_bars=0, time_sig="7_8", only_locked=True)) == 1


# ===========================================================================
# Feature #8: Boundary & Corner Cases (6 tests)
# ===========================================================================


def test_f08_t2_16_melodic_slots_strict_raises_non_strict_ok() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, allocate_slot_channels

    slots = [
        TrackSlotSpec(
            slot_idx=i,
            label=f"Voice {i}",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=(i % 15) + 1,
        )
        for i in range(16)
    ]
    with pytest.raises(ValueError):
        allocate_slot_channels(slots, strict=True)

    routed = allocate_slot_channels(slots, strict=False)
    assert len(routed) == 16
    assert all(s.channel_1based != 10 for s in routed)


def test_f08_t2_muted_slot_does_not_steal_active_channel() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, allocate_slot_channels

    slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Muted Piano",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="MUTE",
        ),
        TrackSlotSpec(
            slot_idx=1,
            label="Active Piano",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
        ),
    ]
    routed = allocate_slot_channels(slots, strict=True)
    assert routed[1].channel_1based == 1
    assert routed[0].channel_1based != 1
    assert routed[0].channel_1based != 10


def test_f08_t2_out_of_range_and_non_drum_ch10_reassigned() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import MELODIC_CHANNELS, TrackSlotSpec, allocate_slot_channels

    slots = [
        TrackSlotSpec(slot_idx=0, label="Ch0", inst_id=0, role_id=0, channel_1based=0),
        TrackSlotSpec(slot_idx=1, label="ChNeg", inst_id=1, role_id=0, channel_1based=-1),
        TrackSlotSpec(slot_idx=2, label="Ch10Melodic", inst_id=2, role_id=0, channel_1based=10),
        TrackSlotSpec(slot_idx=3, label="Ch99", inst_id=3, role_id=0, channel_1based=99),
        TrackSlotSpec(slot_idx=4, label="DrumByRole", inst_id=0, role_id=ROLE_TO_ID["DRUMS"], channel_1based=4),
    ]
    routed = allocate_slot_channels(slots, strict=True)
    for i in range(4):
        assert routed[i].channel_1based in MELODIC_CHANNELS
    assert len({routed[i].channel_1based for i in range(4)}) == 4
    assert routed[4].is_drum is True
    assert routed[4].channel_1based == 10


def test_f08_t2_type0_multichannel_and_unclosed_note_import() -> None:
    import io
    from midimaster.routing import import_midi_to_slots

    mid = mido.MidiFile(type=0, ticks_per_beat=480)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(100.0), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.Message("program_change", channel=0, program=0, time=0))
    tr.append(mido.Message("program_change", channel=1, program=40, time=0))
    tr.append(mido.Message("note_on", channel=0, note=60, velocity=90, time=0))
    tr.append(mido.Message("note_on", channel=1, note=72, velocity=85, time=0))
    tr.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
    tr.append(mido.Message("note_off", channel=0, note=60, velocity=0, time=480))
    tr.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=0))
    # Intentionally omit note_off for channel=1 note=72 (dangling note)
    tr.append(mido.MetaMessage("end_of_track", time=480))
    mid.tracks.append(tr)

    buf = io.BytesIO()
    mid.save(file=buf)
    arr = import_midi_to_slots(buf.getvalue())
    assert arr.metadata["midi_type"] == 0
    assert len(arr.slots) == 3
    assert [s.channel_1based for s in arr.slots] == [1, 2, 10]
    assert arr.slots[2].is_drum is True
    assert arr.slots[1].notes[0]["pitch"] == 72
    assert arr.slots[1].notes[0]["dur_ticks"] >= 1


def test_f08_t2_export_all_muted_vs_target_muted_slot() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, export_slots_to_midi_bytes

    slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Muted A",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="MUTE",
            notes=[_make_note(0, 0.0, 1.0, 60)],
        ),
        TrackSlotSpec(
            slot_idx=1,
            label="Muted B",
            inst_id=73,
            role_id=ROLE_TO_ID["MELODY_LEAD"],
            channel_1based=5,
            state="MUTE",
            notes=[_make_note(0, 0.0, 1.0, 72)],
        ),
    ]
    all_muted_bytes = export_slots_to_midi_bytes(slots, bpm=120.0, time_sig="4_4", ticks_per_beat=480)
    info_all = inspect_midi_bytes(all_muted_bytes)
    assert info_all["smf_type"] == 1
    assert info_all["total_notes"] == 0

    single_muted_bytes = export_slots_to_midi_bytes(
        slots, bpm=120.0, time_sig="4_4", ticks_per_beat=480, target_slot_idx=1
    )
    info_single = inspect_midi_bytes(single_muted_bytes)
    assert info_single["non_empty_track_count"] == 1
    assert info_single["note_channels_used"] == [5]


def test_f08_t2_corrupt_midi_bytes_and_missing_file_raise(tmp_path: Path) -> None:
    from midimaster.routing import import_midi_to_slots

    with pytest.raises(Exception):
        import_midi_to_slots(b"NOT_A_MIDI_FILE")
    with pytest.raises(FileNotFoundError):
        import_midi_to_slots(tmp_path / "does_not_exist.mid")


# ===========================================================================
# Feature #9: Boundary & Corner Cases (5 tests)
# ===========================================================================


def test_f09_t2_invalid_model_config_raises_value_error() -> None:
    from midimaster.model import MidiModelConfig

    with pytest.raises(ValueError, match="n_embd"):
        MidiModelConfig(vocab_size=852, n_layer=2, n_head=5, n_kv_head=5, n_embd=64)
    with pytest.raises(ValueError, match="head_dim"):
        MidiModelConfig(vocab_size=852, n_layer=2, n_head=4, n_kv_head=2, n_embd=60)  # head_dim=15 odd
    with pytest.raises(ValueError, match="n_kv_head"):
        MidiModelConfig(vocab_size=852, n_layer=2, n_head=4, n_kv_head=3, n_embd=64)


def test_f09_t2_vocab_mismatch_strict_load_fails(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file as save_safetensors
    from midimaster.generate import load_trained_model
    from midimaster.model import MidiMasterModel, MidiModelConfig

    legacy_cfg = MidiModelConfig(vocab_size=846, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, seq_len=128)
    legacy_model = MidiMasterModel(legacy_cfg)

    ckpt_dir = tmp_path / "legacy_846"
    ckpt_dir.mkdir()
    state = {k: v.detach().cpu().contiguous() for k, v in legacy_model.state_dict().items() if k != "lm_head.weight"}
    save_safetensors(state, str(ckpt_dir / "model.safetensors"))

    # Claim vocab_size=852 in config.json while weights have 846 rows -> strict load_state_dict must fail
    bad_cfg = MidiModelConfig(vocab_size=852, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, seq_len=128)
    (ckpt_dir / "config.json").write_text(
        json.dumps({"step": 1, "config": bad_cfg.__dict__}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError):
        load_trained_model(ckpt_dir, torch.device("cpu"))


def test_f09_t2_profile_mismatch_strict_load_fails(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
    from midimaster.model import MidiMasterModel, MidiModelConfig

    tiny_cfg = MidiModelConfig(vocab_size=852, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, seq_len=128)
    tiny_model = MidiMasterModel(tiny_cfg)
    weights_path = tmp_path / "tiny.safetensors"
    save_safetensors(
        {k: v.detach().cpu().contiguous() for k, v in tiny_model.state_dict().items() if k != "lm_head.weight"},
        str(weights_path),
    )

    with torch.device("meta"):
        bigger_cfg = MidiModelConfig(vocab_size=852, n_layer=4, n_head=4, n_kv_head=2, n_embd=128, seq_len=128)
        bigger_model = MidiMasterModel(bigger_cfg)
    loaded_weights = load_safetensors(str(weights_path))
    loaded_weights["lm_head.weight"] = loaded_weights["tok_emb.weight"]
    with pytest.raises(RuntimeError):
        bigger_model.load_state_dict(loaded_weights, strict=True)


def test_f09_t2_missing_or_extra_key_strict_load_fails(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save_file as save_safetensors
    from midimaster.generate import load_trained_model
    from midimaster.model import MidiMasterModel, MidiModelConfig

    cfg = MidiModelConfig(vocab_size=852, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, seq_len=128)
    model = MidiMasterModel(cfg)
    base_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}

    # Missing key
    missing_dir = tmp_path / "missing_key"
    missing_dir.mkdir()
    missing_state = {k: v for k, v in base_state.items() if k != "norm_f.weight"}
    save_safetensors(missing_state, str(missing_dir / "model.safetensors"))
    (missing_dir / "config.json").write_text(json.dumps({"config": cfg.__dict__}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_trained_model(missing_dir, torch.device("cpu"))

    # Extra key
    extra_dir = tmp_path / "extra_key"
    extra_dir.mkdir()
    extra_state = dict(base_state)
    extra_state["unexpected.bogus"] = torch.zeros(4)
    save_safetensors(extra_state, str(extra_dir / "model.safetensors"))
    (extra_dir / "config.json").write_text(json.dumps({"config": cfg.__dict__}), encoding="utf-8")
    with pytest.raises(RuntimeError):
        load_trained_model(extra_dir, torch.device("cpu"))


def test_f09_t2_rope_limit_grad_ckpt_and_missing_dir_errors(tmp_path: Path) -> None:
    import torch
    from midimaster.generate import load_trained_model

    model, device = _tiny_cpu_model(seq_len=32, seed=71)

    # T = 1 and T = seq_len succeed; T = seq_len * 2 + 1 exceeds RoPE buffer limit (seq_len * 2 = 64)
    with torch.no_grad():
        ok_1, _, _ = model(torch.ones((1, 1), dtype=torch.long, device=device))
        ok_32, _, _ = model(torch.ones((1, 32), dtype=torch.long, device=device))
        assert ok_1.shape == (1, 1, 852)
        assert ok_32.shape == (1, 32, 852)
        with pytest.raises(ValueError, match="RoPE"):
            model(torch.ones((1, 65), dtype=torch.long, device=device))

    model.train()
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        model(torch.ones((1, 4), dtype=torch.long, device=device), use_cache=True, gradient_checkpointing=True)

    with pytest.raises(FileNotFoundError):
        load_trained_model(tmp_path / "nonexistent_ckpt", device)
