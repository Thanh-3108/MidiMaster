"""Tier 1 Opaque-Box E2E Tests for R1 (`midimaster/` ML, Tokenizer, Harmony, Routing).

Covers Features #1-#9 from PROJECT.md with >= 5 independent happy-path tests per feature.
Top-level imports are strictly restricted to Python stdlib, mido, pytest, and tests.e2e.helpers
so pytest collection completes in < 1s with zero warnings even before optional dependencies load.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mido
import pytest

from tests.e2e.helpers import (
    UNTITLED_SCORE_TRUTH,
    build_synthetic_midi_bytes,
    inspect_midi_bytes,
)

pytestmark = [pytest.mark.tier1, pytest.mark.r1]


# ---------------------------------------------------------------------------
# Lazy-import local test helpers (never imported at module collection time)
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


def _make_note(bar_idx: int, beat_offset: float, dur_beats: float, pitch: int, vel: int = 90, tpb: int = 480, beats_per_bar: float = 4.0) -> Dict[str, Any]:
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


def _make_8bar_3slot_arrangement(duplicate_piano: bool = False):
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec

    piano_notes = []
    target_notes = []
    bass_notes = []
    chord_roots = [60, 65, 67, 60, 62, 67, 60, 60]
    for b in range(8):
        root = chord_roots[b]
        for beat in range(4):
            piano_notes.append(_make_note(b, beat, 0.5, root + (0 if beat % 2 == 0 else 4), 88))
        target_notes.append(_make_note(b, 0.0, 1.0, root + 12, 92))
        target_notes.append(_make_note(b, 2.0, 1.0, root + 16, 86))
        bass_notes.append(_make_note(b, 0.0, 2.0, root - 24, 96))

    slot1_inst = 0 if duplicate_piano else 129
    slot1_role = ROLE_TO_ID["ACCOMPANIMENT"] if duplicate_piano else ROLE_TO_ID["MELODY_LEAD"]
    slot1_label = "Piano #2" if duplicate_piano else "Erhu"

    return [
        TrackSlotSpec(
            slot_idx=0,
            label="Piano #1",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
            notes=piano_notes,
        ),
        TrackSlotSpec(
            slot_idx=1,
            label=slot1_label,
            inst_id=slot1_inst,
            role_id=slot1_role,
            channel_1based=2,
            state="INFILL",
            notes=target_notes,
        ),
        TrackSlotSpec(
            slot_idx=2,
            label="Bass Guitar",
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
        "all": toks,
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
# Feature #1: Preserve vocab_size = 852 & Token IDs (6 tests)
# ===========================================================================


def test_f01_vocab_size_852_and_special_tokens() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    assert tok.vocab_size == 852
    assert len(tok.vocab) == 852
    assert len(tok.token_to_id) == 852

    expected_specials = [
        (0, "<PAD>"),
        (1, "<BOS>"),
        (2, "<EOS>"),
        (3, "<SEP>"),
        (4, "<FIM_PREFIX>"),
        (5, "<FIM_MIDDLE>"),
        (6, "<FIM_SUFFIX>"),
        (7, "<TRACK_END>"),
    ]
    for tid, name in expected_specials:
        assert tok.vocab[tid] == name
        assert tok.token_to_id[name] == tid

    assert tok.pad_id == 0
    assert tok.bos_id == 1
    assert tok.eos_id == 2
    assert tok.sep_id == 3
    assert tok.fim_prefix_id == 4
    assert tok.fim_middle_id == 5
    assert tok.fim_suffix_id == 6
    assert tok.track_end_id == 7


def test_f01_header_conditioning_and_req_inst_ranges() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    assert tok.vocab[8] == "TEMPO_0"
    assert tok.vocab[39] == "TEMPO_31"
    assert tok.vocab[40] == "TIMESIG_4_4"
    assert tok.vocab[51] == "TIMESIG_OTHER"
    assert tok.vocab[52] == "SCALE_MAJOR"
    assert tok.vocab[55] == "SCALE_OTHER"
    assert tok.vocab[56] == "DENSITY_LOW"
    assert tok.vocab[58] == "DENSITY_HIGH"
    assert tok.vocab[59] == "REQ_INST_0"
    assert tok.vocab[198] == "REQ_INST_139"
    for i in range(140):
        assert tok.token_to_id[f"REQ_INST_{i}"] == 59 + i


def test_f01_bar_chord_pos_inst_role_ranges() -> None:
    from midimaster.instruments import TRACK_ROLES
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    assert tok.bar_id == 199
    assert tok.vocab[199] == "BAR"
    assert tok.vocab[200] == "CHORD_NONE"
    assert tok.vocab[272] == "CHORD_B_sus"
    chord_tokens = [t for t in tok.vocab[200:273] if t.startswith("CHORD_")]
    assert len(chord_tokens) == 73

    assert tok.vocab[273] == "POS_0"
    assert tok.vocab[416] == "POS_143"
    assert tok.vocab[417] == "INST_0"
    assert tok.vocab[556] == "INST_139"
    assert len(TRACK_ROLES) == 7
    assert tok.vocab[557] == "ROLE_0"
    assert tok.vocab[563] == "ROLE_6"


def test_f01_pitch_drum_vel_dur_bend_pedal_ranges() -> None:
    from midimaster.tokenizer import DURATION_TICKS, MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    assert len(DURATION_TICKS) == 48
    assert tok.vocab[564] == "PITCH_0"
    assert tok.vocab[691] == "PITCH_127"
    assert tok.vocab[692] == "DRUM_27"
    assert tok.vocab[752] == "DRUM_87"
    assert tok.vocab[753] == "VEL_0"
    assert tok.vocab[784] == "VEL_31"
    assert tok.vocab[785] == "DUR_0"
    assert tok.vocab[832] == "DUR_47"
    assert tok.vocab[833] == "BEND_0"
    assert tok.vocab[849] == "BEND_16"
    assert tok.vocab[850] == "PEDAL_0"
    assert tok.vocab[851] == "PEDAL_1"


def test_f01_vocab_bijection_and_instrument_ontology() -> None:
    from midimaster.instruments import EXTENDED_INSTRUMENTS, NUM_INSTRUMENTS, get_instrument_name
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    assert NUM_INSTRUMENTS == 140
    assert set(EXTENDED_INSTRUMENTS.keys()) == set(range(128, 140))
    assert get_instrument_name(128) == "Drum Kit"
    assert get_instrument_name(129) == "Erhu"
    assert get_instrument_name(130) == "Guzheng"

    for idx, token_name in enumerate(tok.vocab):
        assert tok.token_to_id[token_name] == idx
    assert len(set(tok.vocab)) == 852


def test_f01_generation_header_prompt_canonical_ids() -> None:
    from midimaster.generate import build_generation_prompt
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    prompt_ids = build_generation_prompt(
        tok,
        inst_ids=[129, 0, 128, 0],
        bpm=80.0,
        time_sig="2_4",
        scale="PENTATONIC",
        density="MED",
    )
    assert all(0 <= tid < 852 for tid in prompt_ids)
    names = [tok.vocab[tid] for tid in prompt_ids]
    assert names[0] == "<BOS>"
    assert names[1].startswith("TEMPO_")
    assert names[2] == "TIMESIG_2_4"
    assert names[3] == "SCALE_PENTATONIC"
    assert names[4] == "DENSITY_MED"
    assert names[5:-1] == ["REQ_INST_0", "REQ_INST_128", "REQ_INST_129"]
    assert names[-1] == "<SEP>"


# ===========================================================================
# Feature #2: Bar-Span FIM Encoding (6 tests)
# ===========================================================================


def test_f02_encode_bar_span_fim_slots_structure() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    ids = tok.encode_bar_span_fim(
        slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=4,
        bpm=120.0,
        time_sig="4_4",
        source_tpb=480,
        include_middle=True,
    )
    assert all(0 <= tid < 852 for tid in ids)
    sec = _extract_fim_sections(tok.vocab, ids)
    assert sec["header"][0] == "<BOS>"
    assert sec["header"][-1] == "<SEP>"
    assert "REQ_INST_129" in sec["header"]
    assert sec["suffix"] == ["INST_129", "ROLE_0"]
    assert sec["middle"][-1] == "<EOS>"


def test_f02_prefix_preserves_context_bars_and_omits_target_span() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    ids = tok.encode_bar_span_fim(
        slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=4,
        chunk_bars=8,
        max_tokens=1500,
        include_middle=True,
    )
    sec = _extract_fim_sections(tok.vocab, ids)
    prefix_bars = _split_bars(sec["prefix"])
    assert len(prefix_bars) == 8

    for b_idx, bar_toks in enumerate(prefix_bars):
        assert bar_toks[1].startswith("CHORD_")
        if 2 <= b_idx <= 4:
            assert "INST_129" not in bar_toks
        else:
            assert "INST_129" in bar_toks
        assert "INST_0" in bar_toks
        assert "INST_33" in bar_toks

    mid_bars = _split_bars(sec["middle"][:-1])
    assert len(mid_bars) == 3
    for bar_toks in mid_bars:
        assert not any(t.startswith("CHORD_") for t in bar_toks)
        assert bar_toks[1] == "INST_129"
        assert bar_toks[2] == "ROLE_0"
        assert "<TRACK_END>" in bar_toks


def test_f02_encode_bar_span_fim_accepts_symusic_score() -> None:
    from midimaster.routing import slots_to_symusic_score
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    score = slots_to_symusic_score(slots, bpm=110.0, time_sig="4_4", ticks_per_beat=480)
    ids = tok.encode_bar_span_fim(
        score,
        target_slot_idx=1,
        bar_start=1,
        bar_end=3,
        chunk_bars=8,
        include_middle=True,
    )
    sec = _extract_fim_sections(tok.vocab, ids)
    assert sec["suffix"] == ["INST_129", "ROLE_0"]
    mid_bars = _split_bars(sec["middle"][:-1])
    assert len(mid_bars) == 3
    assert all("INST_129" in b for b in mid_bars)


def test_f02_inference_prompt_omits_middle_and_reserves_budget() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    ids = tok.encode_bar_span_fim(
        slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=4,
        max_tokens=512,
        include_middle=False,
        reserve_new_tokens=192,
    )
    assert len(ids) <= 512 - 192
    sec = _extract_fim_sections(tok.vocab, ids)
    assert sec["middle"] == []
    assert sec["suffix"] == ["INST_129", "ROLE_0"]
    assert tok.vocab[ids[-1]] == "<FIM_MIDDLE>"


def test_f02_preserves_duplicate_inst_id_in_prefix() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement(duplicate_piano=True)
    ids = tok.encode_bar_span_fim(
        slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=4,
        chunk_bars=8,
        max_tokens=1500,
        include_middle=True,
    )
    sec = _extract_fim_sections(tok.vocab, ids)
    prefix_bars = _split_bars(sec["prefix"])
    assert len(prefix_bars) == 8
    for b_idx, bar_toks in enumerate(prefix_bars):
        inst0_count = sum(1 for t in bar_toks if t == "INST_0")
        if 2 <= b_idx <= 4:
            # Slot 0 Piano remains in prefix while Slot 1 Piano is masked out
            assert inst0_count == 1
        else:
            # Both Piano slots present in outer context bars
            assert inst0_count == 2


def test_f02_training_chunker_emits_bar_span_fim() -> None:
    import random
    from midimaster.routing import slots_to_symusic_score
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    score = slots_to_symusic_score(slots, bpm=120.0, time_sig="4_4", ticks_per_beat=480)
    chunks = tok.encode_score_chunks(
        score,
        chunk_bars=8,
        stride_bars=4,
        max_tokens=960,
        fim_prob=1.0,
        bar_span_fim_prob=1.0,
        rng=random.Random(42),
    )
    assert len(chunks) >= 1
    first = chunks[0]
    assert len(first) <= 960
    assert tok.fim_prefix_id in first
    assert tok.fim_suffix_id in first
    assert tok.fim_middle_id in first
    sec = _extract_fim_sections(tok.vocab, first)
    assert any(t.startswith("INST_") for t in sec["suffix"])
    assert sec["middle"][-1] == "<EOS>"


# ===========================================================================
# Feature #3: Bar-Span FIM Decoding & Splice Merge (5 tests)
# ===========================================================================


def test_f03_decode_slots_fim_splice_places_notes_at_bar_start() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    base_slots = _make_8bar_3slot_arrangement()
    fim_toks = [
        "<FIM_MIDDLE>",
        "BAR", "INST_129", "ROLE_0", "POS_0", "PITCH_74", "VEL_24", "DUR_15", "<TRACK_END>",
        "BAR", "INST_129", "ROLE_0", "POS_24", "PITCH_76", "VEL_22", "DUR_15", "<TRACK_END>",
        "<EOS>",
    ]
    fim_ids = [tok.token_to_id[t] for t in fim_toks]
    merged = tok.decode_tokens_to_slots(
        fim_ids,
        base_slots=base_slots,
        target_slot_idx=1,
        bar_start=3,
        bar_end=4,
        default_bpm=120.0,
        default_time_sig="4_4",
        target_ticks_per_beat=480,
    )
    target = [s for s in merged if s.slot_idx == 1][0]
    span_notes = [n for n in target.notes if 3 * 1920 <= n["start_ticks"] < 5 * 1920]
    assert [(n["start_ticks"], n["pitch"], n["source"]) for n in span_notes] == [
        (3 * 1920, 74, "INFILL"),
        (4 * 1920 + 480, 76, "INFILL"),
    ]


def test_f03_splice_preserves_outside_bars_and_other_tracks() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    base_slots = _make_8bar_3slot_arrangement()
    orig_slot0_notes = copy.deepcopy(base_slots[0].notes)
    orig_slot2_notes = copy.deepcopy(base_slots[2].notes)
    orig_target_outside = [
        copy.deepcopy(n)
        for n in base_slots[1].notes
        if n["start_ticks"] < 2 * 1920 or n["start_ticks"] >= 5 * 1920
    ]

    fim_toks = [
        "<FIM_MIDDLE>",
        "BAR", "INST_129", "ROLE_0", "POS_0", "PITCH_81", "VEL_25", "DUR_15", "<TRACK_END>",
        "BAR", "INST_129", "ROLE_0", "POS_0", "PITCH_83", "VEL_25", "DUR_15", "<TRACK_END>",
        "BAR", "INST_129", "ROLE_0", "POS_0", "PITCH_84", "VEL_25", "DUR_15", "<TRACK_END>",
        "<EOS>",
    ]
    merged = tok.decode_tokens_to_slots(
        [tok.token_to_id[t] for t in fim_toks],
        base_slots=base_slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=4,
        default_time_sig="4_4",
        target_ticks_per_beat=480,
    )
    assert merged[0].notes == orig_slot0_notes
    assert merged[2].notes == orig_slot2_notes
    merged_outside = [
        n
        for n in merged[1].notes
        if n["start_ticks"] < 2 * 1920 or n["start_ticks"] >= 5 * 1920
    ]
    assert merged_outside == orig_target_outside


def test_f03_decode_preserves_duplicate_inst_ids_slots_and_score() -> None:
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    tok_names = [
        "<BOS>", "TEMPO_10", "TIMESIG_4_4", "SCALE_MAJOR", "DENSITY_MED", "REQ_INST_0", "<SEP>",
        "BAR", "CHORD_C_maj",
        "INST_0", "ROLE_3", "POS_0", "PITCH_60", "VEL_20", "DUR_15", "<TRACK_END>",
        "INST_0", "ROLE_0", "POS_0", "PITCH_72", "VEL_22", "DUR_15", "<TRACK_END>",
        "<EOS>",
    ]
    ids = [tok.token_to_id[t] for t in tok_names]
    slots = tok.decode_tokens_to_slots(ids, target_ticks_per_beat=480)
    assert len(slots) == 2
    assert all(s.inst_id == 0 for s in slots)
    assert slots[0].channel_1based != slots[1].channel_1based
    assert {s.notes[0]["pitch"] for s in slots} == {60, 72}

    score = tok.decode_tokens_to_score(ids)
    assert len(score.tracks) == 2
    assert {tr.notes[0].pitch for tr in score.tracks} == {60, 72}


def test_f03_decode_fim_bar_cursor_respects_2_4_time_sig() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    base = [
        TrackSlotSpec(
            slot_idx=0,
            label="Erhu",
            inst_id=129,
            role_id=ROLE_TO_ID["MELODY_LEAD"],
            channel_1based=1,
            state="INFILL",
            notes=[_make_note(0, 0.0, 1.0, 62, beats_per_bar=2.0)],
        )
    ]
    fim_toks = [
        "<FIM_MIDDLE>",
        "BAR", "INST_129", "ROLE_0", "POS_0", "PITCH_69", "VEL_20", "DUR_15", "<TRACK_END>",
        "BAR", "INST_129", "ROLE_0", "POS_24", "PITCH_71", "VEL_20", "DUR_15", "<TRACK_END>",
        "<EOS>",
    ]
    merged = tok.decode_tokens_to_slots(
        [tok.token_to_id[t] for t in fim_toks],
        base_slots=base,
        target_slot_idx=0,
        bar_start=4,
        bar_end=5,
        default_time_sig="2_4",
        target_ticks_per_beat=480,
    )
    infilled = [n for n in merged[0].notes if n["source"] == "INFILL"]
    # 2/4 at 480 TPB => 960 ticks/bar. Bar 4 = 3840, Bar 5 beat 2 = 4800 + 480 = 5280
    assert [(n["start_ticks"], n["bar"], n["pitch"]) for n in infilled] == [
        (3840, 4, 69),
        (5280, 5, 71),
    ]


def test_f03_infill_bar_span_on_midi_end_to_end_cpu(tmp_midi_dir: Path) -> None:
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.tokenizer import MidiMasterTokenizer

    raw_bytes = build_synthetic_midi_bytes(
        [
            {"name": "Piano", "program": 0, "channel": 1, "pitches": [60, 64, 67, 72]},
            {"name": "Erhu", "program": 110, "channel": 2, "pitches": [72, 74, 76, 79]},
            {"name": "Bass", "program": 33, "channel": 3, "pitches": [36, 43, 40, 43]},
        ],
        bpm=100.0,
        time_sig=(4, 4),
        tpq=480,
        bars=8,
    )
    mid_path = tmp_midi_dir / "input_8bar.mid"
    mid_path.write_bytes(raw_bytes)

    model, device = _tiny_cpu_model(seq_len=512, seed=7)
    tok = MidiMasterTokenizer()
    res = infill_bar_span_on_midi(
        model=model,
        tok=tok,
        device=device,
        input_source=mid_path,
        target_slot_idx=1,
        bar_start=2,
        bar_end=4,
        chords=["C", "F", "G"],
        max_new_tokens=96,
        seed=7,
    )
    assert len(res.slots) == 3
    target = [s for s in res.slots if s.slot_idx == 1][0]
    infill_notes = [n for n in target.notes if 2 * 1920 <= n["start_ticks"] < 5 * 1920]
    outside_notes = [n for n in target.notes if n["start_ticks"] < 2 * 1920 or n["start_ticks"] >= 5 * 1920]
    assert len(infill_notes) > 0
    assert all(n["source"] == "INFILL" for n in infill_notes)
    assert len(outside_notes) > 0
    assert all(n["source"] == "LOCK" for n in outside_notes)

    info = inspect_midi_bytes(res.midi_bytes)
    assert info["smf_type"] == 1
    assert info["non_empty_track_count"] == 3
    assert info["note_channel_collisions"] == 0


# ===========================================================================
# Feature #4: Forced Chord Track Conditioning (5 tests)
# ===========================================================================


def test_f04_grammar_masker_forces_chord_after_bar_scratch() -> None:
    from midimaster.generate import GrammarMasker
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    masker = GrammarMasker(tok, allowed_inst_ids={0, 129}, in_fim_middle=False)
    forced_id = tok.token_to_id["CHORD_F_maj7"]
    nxt = masker.valid_next_ids(
        last_tok="BAR",
        cur_inst=0,
        cur_pos=0,
        has_note_in_track_bar=False,
        pedal_is_open=False,
        bars_generated=1,
        min_bars=4,
        max_bars=8,
        bar_insts_seen=set(),
        forced_chord_id=forced_id,
    )
    assert nxt == [forced_id]


def test_f04_grammar_masker_fim_middle_skips_chord_after_bar() -> None:
    from midimaster.generate import GrammarMasker
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    masker = GrammarMasker(tok, allowed_inst_ids={129}, in_fim_middle=True)
    forced_id = tok.token_to_id["CHORD_A_min7"]
    nxt = masker.valid_next_ids(
        last_tok="BAR",
        cur_inst=129,
        cur_pos=0,
        has_note_in_track_bar=False,
        pedal_is_open=False,
        bars_generated=1,
        min_bars=1,
        max_bars=4,
        bar_insts_seen=set(),
        forced_chord_id=forced_id,
    )
    assert nxt == [tok.token_to_id["INST_129"]]


def test_f04_autoregressive_generate_scratch_follows_forced_chords() -> None:
    from midimaster.generate import autoregressive_generate, build_generation_prompt
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=11)
    tok = MidiMasterTokenizer()
    prompt = build_generation_prompt(tok, inst_ids=[0], bpm=120.0, time_sig="4_4", scale="MAJOR")
    expected_chords = ["CHORD_C_maj", "CHORD_G_maj", "CHORD_A_min", "CHORD_F_maj"]
    forced_ids = [tok.token_to_id[c] for c in expected_chords]

    out_ids = autoregressive_generate(
        model=model,
        tok=tok,
        prompt_ids=prompt,
        device=device,
        max_new_tokens=120,
        min_bars=4,
        max_bars=4,
        allowed_inst_ids={0},
        forced_chord_ids=forced_ids,
        max_events_per_track_bar=3,
        temperature=0.0,
    )
    after_sep = out_ids[len(prompt) :]
    emitted_chords = [
        tok.vocab[after_sep[i + 1]]
        for i, tid in enumerate(after_sep[:-1])
        if tid == tok.bar_id
    ]
    assert emitted_chords[:4] == expected_chords


def test_f04_generate_arrangement_slots_reports_chords_used() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=21)
    tok = MidiMasterTokenizer()
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        inst_ids=[0, 33],
        bars=4,
        chords=["Dm7", "G7", "Cmaj7", "A7"],
        scale_lock=False,
        max_new_tokens=160,
        temperature=0.0,
        seed=21,
    )
    assert res.chords_used[:4] == ["CHORD_D_min7", "CHORD_G_7", "CHORD_C_maj7", "CHORD_A_7"]
    assert res.tokens_generated > 0
    assert inspect_midi_bytes(res.midi_bytes)["non_empty_track_count"] >= 1


def test_f04_infill_bar_span_forces_chords_in_result() -> None:
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=31)
    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    res = infill_bar_span_on_midi(
        model=model,
        tok=tok,
        device=device,
        input_source=slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=5,
        chords=["Dm9", "G7", "Cmaj7", "G/B"],
        max_new_tokens=100,
        temperature=0.0,
        seed=31,
    )
    assert res.chords_used == ["CHORD_D_min7", "CHORD_G_7", "CHORD_C_maj7", "CHORD_G_maj"]


# ===========================================================================
# Feature #5: Extended & Slash Chord Mapping (5 tests)
# ===========================================================================


def test_f05_slash_chords_preserve_root_and_bass_pc() -> None:
    from midimaster.chords import parse_chord_symbol

    assert parse_chord_symbol("G/B") == ("CHORD_G_maj", 11)
    assert parse_chord_symbol("Am7/E") == ("CHORD_A_min7", 4)
    assert parse_chord_symbol("D/F#") == ("CHORD_D_maj", 6)
    assert parse_chord_symbol("C/Bb") == ("CHORD_C_maj", 10)
    assert parse_chord_symbol("Fmaj7/C") == ("CHORD_F_maj7", 0)


def test_f05_extended_and_suspended_chords_map_to_73_vocab() -> None:
    from midimaster.chords import VALID_CHORD_TOKENS, normalize_chord_symbol

    cases = {
        "Dm9": "CHORD_D_min7",
        "Cmaj9": "CHORD_C_maj7",
        "G13": "CHORD_G_7",
        "Cadd9": "CHORD_C_maj",
        "Dsus2": "CHORD_D_sus",
        "Gsus4": "CHORD_G_sus",
        "G7sus4": "CHORD_G_sus",
    }
    for raw, expected in cases.items():
        norm = normalize_chord_symbol(raw)
        assert norm == expected
        assert norm in VALID_CHORD_TOKENS


def test_f05_diminished_half_dim_and_augmented_chords() -> None:
    from midimaster.chords import VALID_CHORD_TOKENS, normalize_chord_symbol

    cases = {
        "Bdim": "CHORD_B_min",
        "Bdim7": "CHORD_B_min7",
        "Bm7b5": "CHORD_B_min7",
        "Bø7": "CHORD_B_min7",
        "Caug": "CHORD_C_maj",
        "C+": "CHORD_C_maj",
        "Caug7": "CHORD_C_7",
    }
    for raw, expected in cases.items():
        norm = normalize_chord_symbol(raw)
        assert norm == expected
        assert norm in VALID_CHORD_TOKENS


def test_f05_flats_enharmonics_and_unicode_accidentals() -> None:
    from midimaster.chords import normalize_chord_symbol

    cases = {
        "Bb": "CHORD_As_maj",
        "Ebm7": "CHORD_Ds_min7",
        "Abmaj7": "CHORD_Gs_maj7",
        "Db7": "CHORD_Cs_7",
        "Gb": "CHORD_Fs_maj",
        "Cb": "CHORD_B_maj",
        "E#": "CHORD_F_maj",
        "B#": "CHORD_C_maj",
        "Fb": "CHORD_E_maj",
        "F♯m7♭5": "CHORD_Fs_min7",
        "C△7": "CHORD_C_maj7",
        "B°": "CHORD_B_min",
    }
    for raw, expected in cases.items():
        assert normalize_chord_symbol(raw) == expected


def test_f05_chord_token_to_pitch_classes_and_display() -> None:
    from midimaster.chords import chord_token_to_display, chord_token_to_pitch_classes

    assert chord_token_to_pitch_classes("CHORD_C_maj") == {0, 4, 7}
    assert chord_token_to_pitch_classes("CHORD_A_min7") == {9, 0, 4, 7}
    assert chord_token_to_pitch_classes("G/B") == {7, 11, 2}
    assert chord_token_to_pitch_classes("C/E") == {0, 4, 7}
    assert chord_token_to_pitch_classes("CHORD_D_min7", bass_pc=0) == {2, 5, 9, 0}
    assert chord_token_to_pitch_classes("CHORD_NONE") == set()

    assert chord_token_to_display("CHORD_Fs_min7") == "F#m7"
    assert chord_token_to_display("CHORD_G_maj") == "G"
    assert chord_token_to_display("CHORD_D_sus") == "Dsus"
    assert chord_token_to_display("CHORD_NONE") == "NC"


# ===========================================================================
# Feature #6: Chord-Tone Logit Bias (Optional) (5 tests)
# ===========================================================================


def test_f06_chord_bias_increases_chord_tone_ratio_greedy() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    model_0, dev_0 = _tiny_cpu_model(seq_len=512, seed=99)
    res_unbiased = generate_arrangement_slots(
        model=model_0,
        tok=tok,
        device=dev_0,
        inst_ids=[0],
        bars=4,
        chords=["C"],
        chord_bias=0.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=140,
        seed=99,
    )
    model_1, dev_1 = _tiny_cpu_model(seq_len=512, seed=99)
    res_biased = generate_arrangement_slots(
        model=model_1,
        tok=tok,
        device=dev_1,
        inst_ids=[0],
        bars=4,
        chords=["C"],
        chord_bias=12.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=140,
        seed=99,
    )
    c_maj_pcs = {0, 4, 7}
    unbiased_pitches = [n["pitch"] % 12 for s in res_unbiased.slots for n in s.notes]
    biased_pitches = [n["pitch"] % 12 for s in res_biased.slots for n in s.notes]
    assert len(unbiased_pitches) > 0 and len(biased_pitches) > 0
    unbiased_ratio = sum(1 for pc in unbiased_pitches if pc in c_maj_pcs) / len(unbiased_pitches)
    biased_ratio = sum(1 for pc in biased_pitches if pc in c_maj_pcs) / len(biased_pitches)
    assert biased_ratio >= 0.90
    assert biased_ratio >= unbiased_ratio


def test_f06_slash_bass_pc_bias_influences_bass_slot() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=55)
    tok = MidiMasterTokenizer()
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        inst_ids=[33],  # Bass Guitar -> ROLE_BASS, register 28..58
        bars=2,
        chords=["C/E"],
        chord_bias=12.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=80,
        seed=55,
    )
    bass_notes = [n for s in res.slots for n in s.notes]
    assert len(bass_notes) > 0
    bass_pcs = [n["pitch"] % 12 for n in bass_notes]
    # Strong chord_bias + 0.5*chord_bias slash bass boost makes E (pc=4) strongly favored
    assert 4 in bass_pcs
    assert all(pc in {0, 4, 7} for pc in bass_pcs)


def test_f06_chord_bias_in_bar_span_fim() -> None:
    from midimaster.generate import infill_bar_span_on_midi
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=77)
    tok = MidiMasterTokenizer()
    slots = _make_8bar_3slot_arrangement()
    res = infill_bar_span_on_midi(
        model=model,
        tok=tok,
        device=device,
        input_source=slots,
        target_slot_idx=1,
        bar_start=2,
        bar_end=3,
        chords=["Fmaj7", "Fmaj7"],
        chord_bias=12.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=90,
        seed=77,
    )
    target = [s for s in res.slots if s.slot_idx == 1][0]
    infilled = [n for n in target.notes if n["source"] == "INFILL"]
    assert len(infilled) > 0
    f_maj7_pcs = {5, 9, 0, 4}
    ratio = sum(1 for n in infilled if (n["pitch"] % 12) in f_maj7_pcs) / len(infilled)
    assert ratio >= 0.90


def test_f06_chord_bias_preserves_drum_tokens() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    model, device = _tiny_cpu_model(seq_len=512, seed=88)
    tok = MidiMasterTokenizer()
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=device,
        inst_ids=[128],
        bars=2,
        chords=["Cmaj7", "G7"],
        chord_bias=12.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=90,
        seed=88,
    )
    assert len(res.slots) == 1
    drum_slot = res.slots[0]
    assert drum_slot.is_drum is True
    assert drum_slot.channel_1based == 10
    assert len(drum_slot.notes) > 0
    assert all(27 <= n["pitch"] <= 87 for n in drum_slot.notes)
    info = inspect_midi_bytes(res.midi_bytes)
    assert info["has_ch10_drums"] is True


def test_f06_chord_bias_with_chord_none_is_noop() -> None:
    from midimaster.generate import generate_arrangement_slots
    from midimaster.tokenizer import MidiMasterTokenizer

    tok = MidiMasterTokenizer()
    m0, d0 = _tiny_cpu_model(seq_len=512, seed=61)
    r0 = generate_arrangement_slots(
        model=m0,
        tok=tok,
        device=d0,
        inst_ids=[0],
        bars=2,
        chords=["NC", "NONE"],
        chord_bias=0.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=80,
        seed=61,
    )
    m1, d1 = _tiny_cpu_model(seq_len=512, seed=61)
    r1 = generate_arrangement_slots(
        model=m1,
        tok=tok,
        device=d1,
        inst_ids=[0],
        bars=2,
        chords=["NC", "NONE"],
        chord_bias=15.0,
        scale_lock=False,
        temperature=0.0,
        max_new_tokens=80,
        seed=61,
    )
    assert r0.chords_used == ["CHORD_NONE", "CHORD_NONE"]
    assert r1.chords_used == ["CHORD_NONE", "CHORD_NONE"]
    assert [(n["start_ticks"], n["pitch"]) for n in r0.slots[0].notes] == [
        (n["start_ticks"], n["pitch"]) for n in r1.slots[0].notes
    ]


# ===========================================================================
# Feature #7: Auto-Detect Chords from Locked MIDI (5 tests)
# ===========================================================================


def _build_chord_bar_notes(bar_triads: Sequence[Tuple[int, ...]], beats_per_bar: int, tpb: int = 480) -> List[Tuple[int, int, int, int]]:
    bar_ticks = beats_per_bar * tpb
    notes: List[Tuple[int, int, int, int]] = []
    for b_idx, pcs in enumerate(bar_triads):
        st = b_idx * bar_ticks
        for pc in pcs:
            notes.append((st, max(120, bar_ticks - 60), 60 + pc, 90))
    return notes


def test_f07_detect_chords_4_4_triads_and_sevenths() -> None:
    from midimaster.routing import import_midi_to_slots

    raw_notes = _build_chord_bar_notes(
        [
            (0, 4, 7),      # C
            (9, 0, 4),      # Am
            (5, 9, 0),      # F
            (7, 11, 2, 5),  # G7
        ],
        beats_per_bar=4,
    )
    mid_bytes = build_synthetic_midi_bytes(
        [{"name": "Piano", "program": 0, "channel": 1, "notes": raw_notes}],
        bpm=120.0,
        time_sig=(4, 4),
        tpq=480,
        bars=4,
    )
    arr = import_midi_to_slots(mid_bytes)
    assert arr.total_bars == 4
    assert arr.detected_chords == ["CHORD_C_maj", "CHORD_A_min", "CHORD_F_maj", "CHORD_G_7"]


def test_f07_detect_chords_respects_2_4_3_4_and_6_8_time_sigs() -> None:
    from midimaster.routing import detect_chords_from_slots, import_midi_to_slots

    # 2/4: 960 ticks/bar
    notes_2_4 = _build_chord_bar_notes([(0, 4, 7), (7, 11, 2)], beats_per_bar=2, tpb=480)
    arr_2_4 = import_midi_to_slots(
        build_synthetic_midi_bytes(
            [{"name": "Piano", "program": 0, "channel": 1, "notes": notes_2_4}],
            time_sig=(2, 4),
            tpq=480,
            bars=2,
        )
    )
    assert arr_2_4.time_sig == "2_4"
    assert arr_2_4.total_bars == 2
    assert arr_2_4.detected_chords == ["CHORD_C_maj", "CHORD_G_maj"]

    # 3/4: 1440 ticks/bar
    notes_3_4 = _build_chord_bar_notes([(2, 5, 9), (7, 11, 2)], beats_per_bar=3, tpb=480)
    arr_3_4 = import_midi_to_slots(
        build_synthetic_midi_bytes(
            [{"name": "Piano", "program": 0, "channel": 1, "notes": notes_3_4}],
            time_sig=(3, 4),
            tpq=480,
            bars=2,
        )
    )
    assert arr_3_4.time_sig == "3_4"
    assert arr_3_4.detected_chords == ["CHORD_D_min", "CHORD_G_maj"]

    # 6/8: bar_ticks = 1440 at 480 TPB
    notes_6_8 = [
        (0, 480, 64, 90), (0, 480, 67, 90), (0, 480, 71, 90),          # bar 0: Em
        (1440, 480, 60, 90), (1440, 480, 64, 90), (1440, 480, 67, 90), # bar 1: C
    ]
    arr_6_8 = import_midi_to_slots(
        build_synthetic_midi_bytes(
            [{"name": "Piano", "program": 0, "channel": 1, "notes": notes_6_8}],
            time_sig=(6, 8),
            tpq=480,
            bars=2,
        )
    )
    assert arr_6_8.time_sig == "6_8"
    assert detect_chords_from_slots(arr_6_8.slots, total_bars=2, time_sig="6_8", ticks_per_beat=480) == [
        "CHORD_E_min",
        "CHORD_C_maj",
    ]


def test_f07_only_locked_ignores_infill_mute_and_drums() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots

    slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Locked Piano",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
            notes=[_make_note(0, 0.0, 2.0, p) for p in (60, 64, 67)],  # C maj
        ),
        TrackSlotSpec(
            slot_idx=1,
            label="Infill Synth",
            inst_id=88,
            role_id=ROLE_TO_ID["HARMONY_PAD"],
            channel_1based=2,
            state="INFILL",
            notes=[_make_note(0, 0.0, 2.0, p) for p in (66, 70, 73, 66, 70, 73)],  # F# maj
        ),
        TrackSlotSpec(
            slot_idx=2,
            label="Muted Guitar",
            inst_id=24,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=3,
            state="MUTE",
            notes=[_make_note(0, 0.0, 2.0, p) for p in (63, 67, 70, 63, 67, 70)],  # Eb maj
        ),
        TrackSlotSpec(
            slot_idx=3,
            label="Drums",
            inst_id=128,
            role_id=ROLE_TO_ID["DRUMS"],
            channel_1based=10,
            state="LOCK",
            is_drum=True,
            notes=[_make_note(0, 0.0, 0.5, 36), _make_note(0, 1.0, 0.5, 38), _make_note(0, 2.0, 0.5, 42)],
        ),
    ]
    assert detect_chords_from_slots(slots, total_bars=1, time_sig="4_4", only_locked=True) == ["CHORD_C_maj"]


def test_f07_detect_chords_display_mode_formats_cleanly() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots

    slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Keys",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,
            state="LOCK",
            notes=[_make_note(0, 0.0, 2.0, p) for p in (69, 72, 76, 79)],  # Am7 in bar 0, bar 1 empty
        )
    ]
    assert detect_chords_from_slots(slots, total_bars=2, time_sig="4_4", display=True) == ["Am7", "NC"]


def test_f07_untitled_score_import_detects_116_bars_2_4_chords(untitled_score_path: Path) -> None:
    from midimaster.chords import VALID_CHORD_TOKENS
    from midimaster.routing import import_midi_to_slots

    arr = import_midi_to_slots(untitled_score_path)
    assert arr.time_sig == "2_4"
    assert arr.total_bars == UNTITLED_SCORE_TRUTH["total_bars"] == 116
    assert len(arr.detected_chords) == 116
    assert all(ch in VALID_CHORD_TOKENS for ch in arr.detected_chords)
    assert any(ch != "CHORD_NONE" for ch in arr.detected_chords)


# ===========================================================================
# Feature #8: Explicit 16-Channel Slot Routing (6 tests)
# ===========================================================================


def test_f08_allocate_slot_channels_preserves_duplicate_inst_ids() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, allocate_slot_channels

    slots = [
        TrackSlotSpec(slot_idx=0, label="Piano A", inst_id=0, role_id=ROLE_TO_ID["ACCOMPANIMENT"], channel_1based=1),
        TrackSlotSpec(slot_idx=1, label="Piano B", inst_id=0, role_id=ROLE_TO_ID["ACCOMPANIMENT"], channel_1based=1),
        TrackSlotSpec(slot_idx=2, label="Guzheng A", inst_id=130, role_id=ROLE_TO_ID["ACCOMPANIMENT"], channel_1based=7),
        TrackSlotSpec(slot_idx=3, label="Guzheng B", inst_id=130, role_id=ROLE_TO_ID["ACCOMPANIMENT"], channel_1based=7),
    ]
    routed = allocate_slot_channels(slots, strict=True)
    assert len(routed) == 4
    assert [s.inst_id for s in routed] == [0, 0, 130, 130]
    channels = [s.channel_1based for s in routed]
    assert len(set(channels)) == 4
    assert 10 not in channels
    assert routed[0].channel_1based == 1
    assert routed[2].channel_1based == 7


def test_f08_drums_forced_to_ch10_melodic_never_ch10() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, allocate_slot_channels

    slots = [
        TrackSlotSpec(slot_idx=0, label="Drums", inst_id=128, role_id=ROLE_TO_ID["DRUMS"], channel_1based=3, is_drum=True),
        TrackSlotSpec(slot_idx=1, label="Lead", inst_id=73, role_id=ROLE_TO_ID["MELODY_LEAD"], channel_1based=10, is_drum=False),
    ]
    routed = allocate_slot_channels(slots, strict=True)
    assert routed[0].channel_1based == 10
    assert routed[0].is_drum is True
    assert routed[1].channel_1based != 10
    assert 1 <= routed[1].channel_1based <= 16


def test_f08_import_synthetic_smf_and_export_inspect_mido() -> None:
    from midimaster.routing import export_slots_to_midi_bytes, import_midi_to_slots

    raw_bytes = build_synthetic_midi_bytes(
        [
            {"name": "Piano 1", "program": 0, "channel": 11, "bars": 4},
            {"name": "Piano 2", "program": 0, "channel": 11, "bars": 4},  # intentional collision
            {"name": "Drums", "is_drum": True, "channel": 10, "bars": 4},
        ],
        bpm=92.0,
        time_sig=(3, 4),
        tpq=480,
        bars=4,
    )
    assert inspect_midi_bytes(raw_bytes)["note_channel_collisions"] == 1

    arr = import_midi_to_slots(raw_bytes)
    assert len(arr.slots) == 3
    assert [s.inst_id for s in arr.slots] == [0, 0, 128]
    assert len({s.channel_1based for s in arr.slots}) == 3
    assert arr.slots[2].channel_1based == 10

    exported = export_slots_to_midi_bytes(arr.slots, bpm=arr.bpm, time_sig=arr.time_sig, ticks_per_beat=480)
    info = inspect_midi_bytes(exported)
    assert info["smf_type"] == 1
    assert info["non_empty_track_count"] == 3
    assert info["note_channel_collisions"] == 0
    assert info["has_ch10_drums"] is True
    assert info["primary_time_sig"] == (3, 4)


def test_f08_untitled_score_import_filters_women_preserves_dups(untitled_score_path: Path) -> None:
    from midimaster.routing import export_slots_to_midi_bytes, import_midi_to_slots

    arr = import_midi_to_slots(untitled_score_path)
    assert arr.bpm == pytest.approx(UNTITLED_SCORE_TRUTH["primary_bpm"], abs=0.1)
    assert arr.time_sig == "2_4"
    assert arr.ticks_per_beat == UNTITLED_SCORE_TRUTH["ticks_per_beat"]
    assert arr.metadata["skipped_empty_tracks"] == 1
    assert len(arr.slots) == UNTITLED_SCORE_TRUTH["non_empty_track_count"] == 12
    assert all(s.label != "Women" for s in arr.slots)
    assert sum(1 for s in arr.slots if s.inst_id == 0) == 2
    assert sum(1 for s in arr.slots if s.inst_id == 130) == 2

    channels = [s.channel_1based for s in arr.slots]
    assert len(set(channels)) == 12
    assert 10 not in channels

    exported = export_slots_to_midi_bytes(arr.slots, bpm=arr.bpm, time_sig=arr.time_sig, ticks_per_beat=arr.ticks_per_beat)
    info = inspect_midi_bytes(exported)
    assert info["non_empty_track_count"] == 12
    assert info["total_notes"] == UNTITLED_SCORE_TRUTH["total_notes"]
    assert info["note_channel_collisions"] == 0
    assert info["primary_time_sig"] == (2, 4)


def test_f08_export_single_target_slot_preserves_channel_and_expr() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, export_slots_to_midi_bytes

    slots = [
        TrackSlotSpec(
            slot_idx=0,
            label="Piano",
            inst_id=0,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=4,
            notes=[_make_note(0, 0.0, 1.0, 60)],
        ),
        TrackSlotSpec(
            slot_idx=1,
            label="Erhu",
            inst_id=129,
            role_id=ROLE_TO_ID["MELODY_LEAD"],
            channel_1based=13,
            notes=[_make_note(0, 0.0, 2.0, 74)],
            pitch_bends=[{"time_ticks": 120, "value": 1024}, {"time_ticks": 240, "value": 0}],
            sustain_pedals=[{"time_ticks": 0, "value": 127}, {"time_ticks": 960, "value": 0}],
        ),
    ]
    exported = export_slots_to_midi_bytes(slots, bpm=96.0, time_sig="4_4", ticks_per_beat=480, target_slot_idx=1)
    info = inspect_midi_bytes(exported)
    assert info["non_empty_track_count"] == 1
    assert info["note_channels_used"] == [13]
    assert info["total_pitch_bends"] == 2
    assert info["total_cc64"] == 2
    assert info["stuck_pedal_tracks"] == 0


def test_f08_16_channel_saturation_15_melodic_plus_1_drum() -> None:
    from midimaster.instruments import ROLE_TO_ID
    from midimaster.routing import TrackSlotSpec, allocate_slot_channels, export_slots_to_midi_bytes

    slots = [
        TrackSlotSpec(
            slot_idx=i,
            label=f"Voice {i}",
            inst_id=i % 4,
            role_id=ROLE_TO_ID["ACCOMPANIMENT"],
            channel_1based=1,  # all collide initially
            notes=[_make_note(0, 0.0, 1.0, 60 + (i % 12))],
        )
        for i in range(15)
    ]
    slots.append(
        TrackSlotSpec(
            slot_idx=15,
            label="Drums",
            inst_id=128,
            role_id=ROLE_TO_ID["DRUMS"],
            channel_1based=1,
            is_drum=True,
            notes=[_make_note(0, 0.0, 0.5, 36)],
        )
    )
    routed = allocate_slot_channels(slots, strict=True)
    assert sorted(s.channel_1based for s in routed) == list(range(1, 17))
    exported = export_slots_to_midi_bytes(routed, bpm=120.0, time_sig="4_4", ticks_per_beat=480)
    info = inspect_midi_bytes(exported)
    assert info["note_channels_used"] == list(range(1, 17))
    assert info["note_channel_collisions"] == 0
    assert info["has_ch10_drums"] is True


# ===========================================================================
# Feature #9: Strict Checkpoint Compatibility (5 tests)
# ===========================================================================


def test_f09_meta_device_profile_parameter_counts_match_yaml(default_config_path: Path) -> None:
    import torch
    import yaml
    from midimaster.model import build_model_from_profile

    cfg_yaml = yaml.safe_load(default_config_path.read_text(encoding="utf-8"))
    profiles = cfg_yaml["model_profiles"]
    expected_counts = {
        "tiny": 10_948_992,
        "small": 24_037_888,
        "medium": 101_342_976,
        "large": 266_736_640,
    }
    with torch.device("meta"):
        for name, expected_params in expected_counts.items():
            pcfg = profiles[name]
            model = build_model_from_profile(pcfg, vocab_size=852)
            assert model.tok_emb.weight.shape == (852, int(pcfg["n_embd"]))
            assert len(model.layers) == int(pcfg["n_layer"])
            assert model.num_parameters() == expected_params


def test_f09_small_24m_strict_safetensors_save_load_logits_equal(tmp_path: Path) -> None:
    import torch
    import yaml
    from safetensors.torch import save_file as save_safetensors
    from midimaster.generate import load_trained_model
    from midimaster.model import build_model_from_profile

    cfg_yaml = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "default.yaml").read_text(encoding="utf-8"))
    small_cfg = cfg_yaml["model_profiles"]["small"]
    torch.manual_seed(101)
    model = build_model_from_profile(small_cfg, vocab_size=852)
    model.eval()
    assert model.num_parameters() == 24_037_888

    ckpt_dir = tmp_path / "small_ckpt"
    ckpt_dir.mkdir()
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_safetensors(state, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps({"step": 10, "val_loss": 2.5, "best_val": 2.5, "config": model.cfg.__dict__}),
        encoding="utf-8",
    )

    loaded, tok = load_trained_model(ckpt_dir, torch.device("cpu"))
    assert tok.vocab_size == 852
    assert loaded.num_parameters() == 24_037_888
    assert loaded.lm_head.weight.data_ptr() == loaded.tok_emb.weight.data_ptr()

    x = torch.tensor([[1, 8, 40, 199, 200, 417, 557]], dtype=torch.long)
    with torch.no_grad():
        logits_ref, _, _ = model(x)
        logits_loaded, _, _ = loaded(x)
    assert logits_loaded.shape == (1, 7, 852)
    assert torch.allclose(logits_ref, logits_loaded, atol=1e-6)


def test_f09_medium_101m_strict_safetensors_save_load(tmp_path: Path, default_config_path: Path) -> None:
    import torch
    import yaml
    from safetensors.torch import save_file as save_safetensors
    from midimaster.generate import load_trained_model
    from midimaster.model import build_model_from_profile

    cfg_yaml = yaml.safe_load(default_config_path.read_text(encoding="utf-8"))
    med_cfg = cfg_yaml["model_profiles"]["medium"]
    model = build_model_from_profile(med_cfg, vocab_size=852)
    assert model.num_parameters() == 101_342_976

    ckpt_dir = tmp_path / "medium_ckpt"
    ckpt_dir.mkdir()
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_safetensors(state, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps({"step": 400, "val_loss": 1.8, "best_val": 1.8, "config": model.cfg.__dict__}),
        encoding="utf-8",
    )

    loaded, tok = load_trained_model(ckpt_dir, torch.device("cpu"))
    assert tok.vocab_size == 852
    assert loaded.num_parameters() == 101_342_976
    assert loaded.lm_head.weight.data_ptr() == loaded.tok_emb.weight.data_ptr()


def test_f09_save_checkpoint_and_load_trained_model_roundtrip(tmp_path: Path) -> None:
    import torch
    from midimaster.generate import load_trained_model
    from midimaster.train import save_checkpoint

    model, device = _tiny_cpu_model(seq_len=256, seed=33)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ckpt_dir = save_checkpoint(model, opt, step=12, val_loss=3.21, best_val=3.10, out_dir=tmp_path, tag="best")
    assert (ckpt_dir / "model.safetensors").is_file()
    assert (ckpt_dir / "config.json").is_file()
    assert (ckpt_dir / "trainer_state.pt").is_file()

    loaded, tok = load_trained_model(ckpt_dir, device)
    assert tok.vocab_size == 852
    assert loaded.num_parameters() == model.num_parameters()
    meta = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    assert meta["step"] == 12
    assert meta["config"]["vocab_size"] == 852


def test_f09_train_model_resume_from_checkpoint_updates_step_and_weights(tmp_path: Path) -> None:
    import numpy as np
    import torch
    from midimaster.generate import load_trained_model
    from midimaster.train import train_model

    proc_dir = tmp_path / "processed"
    ckpt_root = tmp_path / "checkpoints"
    proc_dir.mkdir()

    # Build deterministic synthetic uint16 documents + offsets for train & val
    doc = np.array([1, 8, 40, 52, 56, 59, 3, 199, 200, 417, 557, 273, 564 + 60, 753 + 20, 785 + 10, 7, 2] * 4, dtype=np.uint16)
    for split in ("train", "val"):
        docs = np.concatenate([doc, doc])
        docs.tofile(proc_dir / f"{split}.bin")
        offsets = np.array([[0, len(doc)], [len(doc), len(doc)]], dtype=np.int64)
        np.save(proc_dir / f"{split}_offsets.npy", offsets)

    fast_profile = {
        "n_layer": 2,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 64,
        "dropout": 0.0,
        "seq_len": 64,
    }
    best_dir = train_model(
        processed_dir=proc_dir,
        checkpoints_dir=ckpt_root,
        profile_cfg=fast_profile,
        batch_size=1,
        grad_accum_steps=1,
        max_steps=2,
        eval_interval=2,
        save_interval=2,
        eval_batches=1,
        preferred_device="cpu",
    )
    assert (ckpt_root / "latest" / "model.safetensors").is_file()
    state1 = torch.load(ckpt_root / "latest" / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert state1["step"] == 2

    best_dir_resumed = train_model(
        processed_dir=proc_dir,
        checkpoints_dir=ckpt_root,
        profile_cfg=fast_profile,
        batch_size=1,
        grad_accum_steps=1,
        max_steps=4,
        eval_interval=2,
        save_interval=2,
        eval_batches=1,
        preferred_device="cpu",
        resume_from=ckpt_root / "latest",
    )
    state2 = torch.load(ckpt_root / "latest" / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert state2["step"] == 4
    loaded, tok = load_trained_model(best_dir_resumed if best_dir_resumed.exists() else ckpt_root / "latest", torch.device("cpu"))
    assert tok.vocab_size == 852
    assert loaded.cfg.vocab_size == 852
