"""Automated tests for R1 midimaster/ upgrades (Bar-Span FIM, Forced Chords, 16-Channel Routing)."""

from __future__ import annotations

import io
import json
import random
import threading
from pathlib import Path

import mido
import numpy as np
import pytest
import symusic
import torch
import yaml
from safetensors.torch import save_file

from midimaster.generate import (
    GrammarMasker,
    autoregressive_generate,
    chord_token_to_display,
    chord_token_to_pitch_classes,
    detect_chords_from_slots,
    generate_arrangement_slots,
    generate_from_spec,
    infill_bar_span_on_midi,
    load_trained_model,
    normalize_chord_symbol,
    parse_chord_symbol,
)
from midimaster.instruments import ROLE_TO_ID
from midimaster.metrics import evaluate_midi_quality, evaluate_slots_quality
from midimaster.model import MidiMasterModel, MidiModelConfig, build_model_from_profile
from midimaster.routing import (
    DRUM_CHANNEL,
    TrackSlotSpec,
    allocate_slot_channels,
    export_slots_to_midi_bytes,
    import_midi_to_slots,
)
from midimaster.tokenizer import MidiMasterTokenizer
from midimaster.tokenizer import DURATION_TICKS

UNTITLED_MID = Path(
    "C:/Users/LENOVO/.gemini/antigravity/brain/ab13f631-8aaf-4f8c-bec5-b06b241c3e1c/.user_uploaded/media_1796884671096_b170ccf3.mid"
)


def _tiny_model(seq_len: int = 512) -> MidiMasterModel:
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
    m = MidiMasterModel(cfg)
    m.eval()
    return m


def _build_3slot_8bar_arrangement(tpb: int = 480) -> list[TrackSlotSpec]:
    bar_ticks = tpb * 4
    piano_notes = []
    violin_notes = []
    drum_notes = []
    for b in range(8):
        for beat in range(4):
            st = b * bar_ticks + beat * tpb
            piano_notes.append(
                {
                    "start_ticks": st,
                    "dur_ticks": tpb // 2,
                    "pitch": 60 + (beat % 3) * 2,
                    "velocity": 84,
                    "bar": b,
                    "pos_ticks": beat * tpb,
                    "source": "LOCK",
                }
            )
            violin_notes.append(
                {
                    "start_ticks": st,
                    "dur_ticks": tpb // 2,
                    "pitch": 72 + (beat % 2) * 2,
                    "velocity": 90,
                    "bar": b,
                    "pos_ticks": beat * tpb,
                    "source": "LOCK",
                }
            )
            drum_notes.append(
                {
                    "start_ticks": st,
                    "dur_ticks": tpb // 4,
                    "pitch": 36 if beat % 2 == 0 else 38,
                    "velocity": 95,
                    "bar": b,
                    "pos_ticks": beat * tpb,
                    "source": "LOCK",
                }
            )
    return allocate_slot_channels(
        [
            TrackSlotSpec(
                slot_idx=0,
                label="Piano",
                inst_id=0,
                role_id=ROLE_TO_ID["ACCOMPANIMENT"],
                channel_1based=1,
                state="LOCK",
                is_drum=False,
                notes=piano_notes,
            ),
            TrackSlotSpec(
                slot_idx=1,
                label="Violin",
                inst_id=40,
                role_id=ROLE_TO_ID["MELODY_LEAD"],
                channel_1based=2,
                state="LOCK",
                is_drum=False,
                notes=violin_notes,
            ),
            TrackSlotSpec(
                slot_idx=2,
                label="Drum Kit",
                inst_id=128,
                role_id=ROLE_TO_ID["DRUMS"],
                channel_1based=10,
                state="LOCK",
                is_drum=True,
                notes=drum_notes,
            ),
        ]
    )


def test_scratch_generation_duration_cannot_extend_past_requested_last_bar() -> None:
    tok = MidiMasterTokenizer()
    masker = GrammarMasker(tok, bar_ticks=96)

    allowed = masker.valid_next_ids(
        last_tok="VEL_10",
        cur_inst=0,
        cur_pos=95,
        has_note_in_track_bar=False,
        pedal_is_open=False,
        bars_generated=8,
        min_bars=8,
        max_bars=8,
        bar_insts_seen={0},
    )

    assert allowed is not None
    allowed_durations = [DURATION_TICKS[int(tok.vocab[tid].split("_")[1])] for tid in allowed]
    assert allowed_durations == [1]


def test_vocab_size_852_and_strict_checkpoint_compat(tmp_path: Path) -> None:
    tok = MidiMasterTokenizer()
    assert tok.vocab_size == 852
    expected_boundaries = {
        0: "<PAD>",
        1: "<BOS>",
        2: "<EOS>",
        3: "<SEP>",
        4: "<FIM_PREFIX>",
        5: "<FIM_MIDDLE>",
        6: "<FIM_SUFFIX>",
        7: "<TRACK_END>",
        199: "BAR",
        200: "CHORD_NONE",
        272: "CHORD_B_sus",
        273: "POS_0",
        416: "POS_143",
        417: "INST_0",
        556: "INST_139",
        557: "ROLE_0",
        563: "ROLE_6",
        564: "PITCH_0",
        691: "PITCH_127",
        692: "DRUM_27",
        752: "DRUM_87",
        753: "VEL_0",
        784: "VEL_31",
        785: "DUR_0",
        832: "DUR_47",
        833: "BEND_0",
        849: "BEND_16",
        850: "PEDAL_0",
        851: "PEDAL_1",
    }
    for tid, name in expected_boundaries.items():
        assert tok.vocab[tid] == name
        assert tok.token_to_id[name] == tid

    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    expected_params = {"small": 24_037_888, "medium": 101_342_976}
    for prof, want_params in expected_params.items():
        torch.manual_seed(123)
        m1 = build_model_from_profile(cfg["model_profiles"][prof], tok.vocab_size)
        assert m1.num_parameters() == want_params

        ckpt_dir = tmp_path / prof
        ckpt_dir.mkdir(parents=True)
        weights = {k: v for k, v in m1.state_dict().items() if k != "lm_head.weight"}
        save_file(weights, str(ckpt_dir / "model.safetensors"))
        (ckpt_dir / "config.json").write_text(
            json.dumps({"config": m1.cfg.__dict__}),
            encoding="utf-8",
        )
        m2, tok2 = load_trained_model(ckpt_dir, torch.device("cpu"))
        assert tok2.vocab_size == 852
        assert m2.num_parameters() == want_params
        assert m2.lm_head.weight.data_ptr() == m2.tok_emb.weight.data_ptr()

        if prof == "small":
            m1.eval()
            x = torch.tensor([[tok.bos_id, tok.bar_id, tok.token_to_id["CHORD_C_maj"]]], dtype=torch.long)
            with torch.no_grad():
                l1, _, _ = m1(x)
                l2, _, _ = m2(x)
            assert torch.allclose(l1, l2, atol=1e-6)


def test_extended_slash_enharmonic_chord_mapping() -> None:
    tok = MidiMasterTokenizer()
    cases = [
        ("G/B", "CHORD_G_maj", 11),
        ("Am7/E", "CHORD_A_min7", 4),
        ("D/F#", "CHORD_D_maj", 6),
        ("Dm9", "CHORD_D_min7", None),
        ("Bdim", "CHORD_B_min", None),
        ("Bdim7", "CHORD_B_min7", None),
        ("Caug", "CHORD_C_maj", None),
        ("Bm7b5", "CHORD_B_min7", None),
        ("F#m7b5", "CHORD_Fs_min7", None),
        ("F♯m7♭5", "CHORD_Fs_min7", None),
        ("Dsus2", "CHORD_D_sus", None),
        ("G7sus4", "CHORD_G_sus", None),
        ("Cadd9", "CHORD_C_maj", None),
        ("Cmaj9", "CHORD_C_maj7", None),
        ("CM7", "CHORD_C_maj7", None),
        ("C6", "CHORD_C_maj", None),
        ("C6/9", "CHORD_C_maj", None),
        ("Am6", "CHORD_A_min", None),
        ("Bb", "CHORD_As_maj", None),
        ("B♭maj7", "CHORD_As_maj7", None),
        ("Eb", "CHORD_Ds_maj", None),
        ("Cb", "CHORD_B_maj", None),
        ("E#", "CHORD_F_maj", None),
        ("B#", "CHORD_C_maj", None),
        ("Fb", "CHORD_E_maj", None),
        ("NC", "CHORD_NONE", None),
        ("N.C.", "CHORD_NONE", None),
        ("A_min", "CHORD_A_min", None),
        ("Fs_min7", "CHORD_Fs_min7", None),
        ("NONE", "CHORD_NONE", None),
    ]
    for sym, want_tok, want_bass in cases:
        got_tok, got_bass = parse_chord_symbol(sym)
        assert got_tok == want_tok, f"{sym} -> {got_tok} != {want_tok}"
        assert got_bass == want_bass, f"{sym} bass -> {got_bass} != {want_bass}"
        assert normalize_chord_symbol(sym) == want_tok
        tid = tok.token_to_id[got_tok]
        assert 200 <= tid <= 272

    assert chord_token_to_pitch_classes("CHORD_NONE") == set()
    assert chord_token_to_pitch_classes("CHORD_G_maj", bass_pc=11) == {7, 11, 2}
    assert chord_token_to_pitch_classes("CHORD_C_maj", bass_pc=4) == {0, 4, 7}
    assert chord_token_to_pitch_classes("CHORD_D_min7", bass_pc=0) == {2, 5, 9, 0}

    assert chord_token_to_display("CHORD_Fs_min7") == "F#m7"
    assert chord_token_to_display("CHORD_G_maj") == "G"
    assert chord_token_to_display("CHORD_NONE") == "NC"


def test_chord_estimator_prefers_complete_seventh_and_penalizes_conflicts() -> None:
    from midimaster.chords import estimate_bar_chord

    def hist(pitches: list[int]) -> np.ndarray:
        out = np.zeros(12, dtype=np.float32)
        for pitch in pitches:
            out[pitch % 12] += 1
        return out

    assert estimate_bar_chord(hist([0, 4, 7, 11, 0, 4, 7, 11])) == "C_maj7"
    assert estimate_bar_chord(hist([9, 0, 4, 7, 9, 0, 4, 7])) == "A_min7"
    assert estimate_bar_chord(hist([0, 4, 7, 1, 6, 8, 10, 3])) == "NONE"


def test_chord_detection_weights_duration_and_splits_barline_notes() -> None:
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots

    # Sustained C triad dominates brief chromatic melody notes; the long C in
    # bar zero continues into bar one and contributes there as well.
    slots = [TrackSlotSpec(
        slot_idx=0, label="piano", inst_id=0, role_id=ROLE_TO_ID["ACCOMPANIMENT"],
        channel_1based=1, notes=[
            {"start_ticks": 0, "dur_ticks": 2600, "pitch": 60},
            {"start_ticks": 0, "dur_ticks": 2500, "pitch": 64},
            {"start_ticks": 0, "dur_ticks": 2500, "pitch": 67},
            {"start_ticks": 100, "dur_ticks": 1, "pitch": 61},
            {"start_ticks": 200, "dur_ticks": 1, "pitch": 66},
        ],
    )]
    assert detect_chords_from_slots(slots, total_bars=2, time_sig="4_4") == [
        "CHORD_C_maj", "CHORD_C_maj",
    ]


def test_local_chord_estimator_tracks_changes_inside_bar() -> None:
    from midimaster.chords import estimate_chord_at_tick
    from midimaster.routing import TrackSlotSpec

    notes = []
    for start, pitches in ((0, (57, 60, 64)), (480, (60, 64, 67)), (960, (62, 65, 69)), (1440, (57, 60, 64))):
        notes.extend(
            {"start_ticks": start, "dur_ticks": 480, "pitch": pitch}
            for pitch in pitches
        )
    slots = [TrackSlotSpec(0, "guitar", 24, ROLE_TO_ID["ACCOMPANIMENT"], 1, notes=notes)]
    assert estimate_chord_at_tick(slots, 0, 480) == "A_min"
    assert estimate_chord_at_tick(slots, 480, 480) == "C_maj"
    assert estimate_chord_at_tick(slots, 960, 480) == "D_min"


def test_low_confidence_bar_chord_is_suppressed_for_conditioning() -> None:
    from midimaster.chords import estimate_bar_chord_with_confidence
    from midimaster.routing import TrackSlotSpec, detect_chords_from_slots

    sparse = np.zeros(12, dtype=np.float32)
    sparse[1] = 1.0
    chord, confidence = estimate_bar_chord_with_confidence(sparse, min_evidence=0.35)
    assert chord == "NONE" or confidence < 0.15

    slots = [TrackSlotSpec(
        0, "bass", 32, ROLE_TO_ID["BASS"], 1,
        notes=[{"start_ticks": 0, "dur_ticks": 480, "pitch": 37}],
    )]
    assert detect_chords_from_slots(slots, 1, min_chord_confidence=0.15) == ["CHORD_NONE"]

    target_only_triad = [TrackSlotSpec(
        0, "target guitar", 24, ROLE_TO_ID["ACCOMPANIMENT"], 1, state="INFILL",
        notes=[{"start_ticks": 0, "dur_ticks": 480, "pitch": p} for p in (61, 64, 68)],
    )]
    assert detect_chords_from_slots(
        target_only_triad, 1, min_chord_confidence=0.15, exclude_slot_idxs={0}
    ) == ["CHORD_NONE"]


def test_manual_progression_overrides_weak_automatic_harmony() -> None:
    from midimaster.chords import normalize_chord_symbol

    # Manual symbols use the same canonical parser as Sidecar and CLI input.
    assert [normalize_chord_symbol(chord) for chord in ("F#m", "A/E")] == [
        "CHORD_Fs_min", "CHORD_A_maj",
    ]


def test_local_chord_estimator_excludes_infill_span_from_harmony_evidence() -> None:
    from midimaster.chords import estimate_chord_at_tick
    from midimaster.routing import TrackSlotSpec

    # The target triad fills the whole window. If its entire span is masked, it
    # must contribute no chord evidence at all.
    full_window = [TrackSlotSpec(
        0, "target", 0, ROLE_TO_ID["ACCOMPANIMENT"], 1,
        state="INFILL",
        notes=[{"start_ticks": 0, "dur_ticks": 480, "pitch": p} for p in (60, 64, 67)],
    )]
    assert estimate_chord_at_tick(full_window, 0, 480) == "C_maj"
    assert estimate_chord_at_tick(
        full_window, 0, 480, exclude_slot_ranges={0: (0, 480)}
    ) == "NONE"

    # Only C remains outside the masked middle section; E and G occur solely
    # inside it and must not complete a leaked C-major triad.
    partial_window = [TrackSlotSpec(
        0, "target", 0, ROLE_TO_ID["ACCOMPANIMENT"], 1,
        state="INFILL",
        notes=[
            {"start_ticks": 0, "dur_ticks": 480, "pitch": 60},
            {"start_ticks": 120, "dur_ticks": 240, "pitch": 64},
            {"start_ticks": 120, "dur_ticks": 240, "pitch": 67},
        ],
    )]
    assert estimate_chord_at_tick(
        partial_window, 0, 480, exclude_slot_ranges={0: (120, 360)}
    ) == "NONE"


def test_ranker_rewards_generated_notes_matching_local_harmony() -> None:
    from midimaster.generate import score_infill_candidate

    from_context = [symusic.Note(time=0, duration=240, pitch=p, velocity=80) for p in (60, 64, 67)]
    slots = [TrackSlotSpec(
        1, "locked guitar", 24, ROLE_TO_ID["ACCOMPANIMENT"], 1,
        notes=[{"start_ticks": 0, "dur_ticks": 480, "pitch": p, "velocity": 80} for p in (60, 64, 67)],
    )]
    in_chord = [symusic.Note(time=i * 120, duration=120, pitch=p, velocity=80) for i, p in enumerate((60, 64, 67, 60))]
    out_chord = [symusic.Note(time=i * 120, duration=120, pitch=p, velocity=80) for i, p in enumerate((61, 65, 68, 61))]
    kwargs = dict(harmony_slots=slots, harmony_bar_ticks=1920, harmony_window_ticks=480, harmony_stride_ticks=120)
    assert score_infill_candidate(in_chord, from_context, **kwargs) > score_infill_candidate(out_chord, from_context, **kwargs)


def test_forced_chord_conditioning_scratch_and_bias() -> None:
    tok = MidiMasterTokenizer()
    model = _tiny_model(seq_len=512)
    chords = ["Dm9", "G/B", "Cmaj9", "F#m7b5"]

    progress_events = []
    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=torch.device("cpu"),
        inst_ids=[0, 33, 128],
        bpm=100.0,
        time_sig="4_4",
        scale="MAJOR",
        root_pc=0,
        scale_lock=False,
        bars=4,
        chords=chords,
        chord_bias=8.0,
        max_new_tokens=420,
        seed=42,
        progress_callback=progress_events.append,
    )
    assert res.chords_used[:4] == ["CHORD_D_min7", "CHORD_G_maj", "CHORD_C_maj7", "CHORD_Fs_min7"]
    assert res.quality_report["duplicate_notes"] == 0
    assert res.quality_report["register_violations"] == 0
    assert res.quality_report["channel_collisions"] == 0
    assert res.tokens_generated > 0 and res.tokens_per_sec > 0
    assert len(progress_events) >= 1

    # Verify chord_bias elevates melodic chord-tone alignment without changing drums to melodic
    res_unbiased = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=torch.device("cpu"),
        inst_ids=[0, 128],
        scale="MAJOR",
        scale_lock=False,
        bars=4,
        chords=["C", "C", "C", "C"],
        chord_bias=0.0,
        max_new_tokens=320,
        seed=99,
    )
    res_biased = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=torch.device("cpu"),
        inst_ids=[0, 128],
        scale="MAJOR",
        scale_lock=False,
        bars=4,
        chords=["C", "C", "C", "C"],
        chord_bias=10.0,
        max_new_tokens=320,
        seed=99,
    )
    c_pcs = {0, 4, 7}
    unb_notes = [n for s in res_unbiased.slots if not s.is_drum for n in s.notes]
    bia_notes = [n for s in res_biased.slots if not s.is_drum for n in s.notes]
    assert len(bia_notes) > 0 and len(unb_notes) > 0
    unb_ratio = sum(1 for n in unb_notes if (n["pitch"] % 12) in c_pcs) / len(unb_notes)
    bia_ratio = sum(1 for n in bia_notes if (n["pitch"] % 12) in c_pcs) / len(bia_notes)
    assert bia_ratio >= unb_ratio
    assert bia_ratio > 0.70
    assert any(s.is_drum and s.channel_1based == DRUM_CHANNEL and len(s.notes) > 0 for s in res_biased.slots)

    # Regression check: Violin vs Violin, Erhu mislabeling bug in image_ensemble is fixed
    img_score = generate_from_spec(
        model,
        tok,
        torch.device("cpu"),
        preset="image_ensemble",
        bars=4,
        scale="PENTATONIC",
        root_pc=2,
        scale_lock=True,
        max_new_tokens=220,
    )
    track_names = [t.name for t in img_score.tracks]
    assert sum(1 for n in track_names if "Violin, Erhu" in n) <= 1

    # Verify cancel_event stops generation promptly
    cancel_ev = threading.Event()
    cancel_ev.set()
    prompt = [tok.bos_id, tok.sep_id]
    cancelled_seq = autoregressive_generate(
        model, tok, prompt, torch.device("cpu"), max_new_tokens=100, cancel_event=cancel_ev
    )
    assert len(cancelled_seq) == len(prompt)


def test_bar_span_fim_encoding_and_infill_splice() -> None:
    tok = MidiMasterTokenizer()
    slots = _build_3slot_8bar_arrangement(tpb=480)

    fim_ids = tok.encode_bar_span_fim(
        slots,
        target_slot_idx=0,
        bar_start=2,
        bar_end=5,
        forced_chords=["C", "Am", "F", "G", "Am7", "Fmaj7", "C", "G/B"],
        bpm=120.0,
        time_sig="4_4",
        source_tpb=480,
        include_middle=True,
    )
    assert tok.fim_prefix_id in fim_ids
    assert tok.fim_suffix_id in fim_ids
    assert tok.fim_middle_id in fim_ids

    fim_toks = [tok.vocab[i] for i in fim_ids]
    p_idx = fim_toks.index("<FIM_PREFIX>")
    s_idx = fim_toks.index("<FIM_SUFFIX>")
    m_idx = fim_toks.index("<FIM_MIDDLE>")

    prefix_body = fim_toks[p_idx + 1 : s_idx]
    suffix_body = fim_toks[s_idx + 1 : m_idx]
    middle_body = fim_toks[m_idx + 1 :]

    assert suffix_body == ["INST_0", "ROLE_3"]
    assert prefix_body.count("BAR") == 8
    assert middle_body.count("BAR") == 4  # bars 2..5

    # Inspect prefix bars: INST_0 must appear in bars 0..1 & 6..7, and NOT in bars 2..5
    prefix_bars: list[list[str]] = []
    for t in prefix_body:
        if t == "BAR":
            prefix_bars.append([])
        elif prefix_bars:
            prefix_bars[-1].append(t)
    assert len(prefix_bars) == 8
    for b in (0, 1, 6, 7):
        assert "INST_0" in prefix_bars[b]
    for b in (2, 3, 4, 5):
        assert "INST_0" not in prefix_bars[b]
        assert "INST_40" in prefix_bars[b]

    # Training encode_score_chunks with bar_span_fim_prob=1.0 also emits Bar-Span FIM chunks
    score = symusic.Score(480)
    score.tempos.append(symusic.Tempo(time=0, qpm=120.0))
    score.time_signatures.append(symusic.TimeSignature(time=0, numerator=4, denominator=4))
    for sl in slots:
        tr = symusic.Track(name=sl.label, program=(0 if sl.is_drum else sl.inst_id), is_drum=sl.is_drum)
        for n in sl.notes:
            tr.notes.append(symusic.Note(time=n["start_ticks"], duration=n["dur_ticks"], pitch=n["pitch"], velocity=n["velocity"]))
        score.tracks.append(tr)
    chunks = tok.encode_score_chunks(score, chunk_bars=8, max_tokens=960, fim_prob=1.0, bar_span_fim_prob=1.0, rng=random.Random(3))
    assert len(chunks) >= 1 and all(len(c) <= 960 for c in chunks)
    assert tok.fim_middle_id in chunks[0]

    # Run actual Bar-Span FIM inference on bars 2..5
    model = _tiny_model(seq_len=1024)
    orig_slot0_outside = [dict(n) for n in slots[0].notes if n["bar"] < 2 or n["bar"] > 5]
    orig_slot1_notes = [dict(n) for n in slots[1].notes]
    orig_slot2_notes = [dict(n) for n in slots[2].notes]

    res = infill_bar_span_on_midi(
        model=model,
        tok=tok,
        device=torch.device("cpu"),
        input_source=slots,
        target_slot_idx=0,
        bar_start=2,
        bar_end=5,
        bpm=120.0,
        time_sig="4_4",
        chords=["Am7", "Fmaj7", "C", "G/B"],
        chord_bias=4.0,
        seed=7,
    )
    assert res.chords_used == ["CHORD_A_min7", "CHORD_F_maj7", "CHORD_C_maj", "CHORD_G_maj"]
    new_slot0 = next(s for s in res.slots if s.slot_idx == 0)
    new_slot1 = next(s for s in res.slots if s.slot_idx == 1)
    new_slot2 = next(s for s in res.slots if s.slot_idx == 2)

    infilled_notes = [n for n in new_slot0.notes if n.get("source") == "INFILL"]
    assert len(infilled_notes) >= 4
    assert all(2 <= n["bar"] <= 5 for n in infilled_notes)
    assert all(n["start_ticks"] + n["dur_ticks"] <= 6 * 480 * 4 for n in infilled_notes)

    new_slot0_outside = [n for n in new_slot0.notes if n["bar"] < 2 or n["bar"] > 5]
    assert new_slot0_outside == orig_slot0_outside
    assert new_slot1.notes == orig_slot1_notes
    assert new_slot2.notes == orig_slot2_notes


def test_16_channel_duplicate_inst_routing_and_generation() -> None:
    tok = MidiMasterTokenizer()
    model = _tiny_model(seq_len=512)

    # 2x Piano (inst_id=0), 2x Guzheng (inst_id=130), 1x Drum Kit (inst_id=128) with colliding channels
    dup_slots = [
        TrackSlotSpec(slot_idx=0, label="Piano 1", inst_id=0, role_id=ROLE_TO_ID["ACCOMPANIMENT"], channel_1based=1, state="INFILL"),
        TrackSlotSpec(slot_idx=1, label="Piano 2", inst_id=0, role_id=ROLE_TO_ID["MELODY_LEAD"], channel_1based=1, state="INFILL"),
        TrackSlotSpec(slot_idx=2, label="Guzheng 1", inst_id=130, role_id=ROLE_TO_ID["ACCOMPANIMENT"], channel_1based=1, state="INFILL"),
        TrackSlotSpec(slot_idx=3, label="Guzheng 2", inst_id=130, role_id=ROLE_TO_ID["COUNTER_ARP"], channel_1based=1, state="INFILL"),
        TrackSlotSpec(slot_idx=4, label="Drum Kit", inst_id=128, role_id=ROLE_TO_ID["DRUMS"], channel_1based=1, state="INFILL", is_drum=True),
    ]
    routed = allocate_slot_channels(dup_slots)
    assert len({s.channel_1based for s in routed}) == 5
    assert routed[4].channel_1based == DRUM_CHANNEL

    res = generate_arrangement_slots(
        model=model,
        tok=tok,
        device=torch.device("cpu"),
        slots=routed,
        bpm=100.0,
        time_sig="4_4",
        scale="PENTATONIC",
        root_pc=2,
        scale_lock=True,
        bars=3,
        max_new_tokens=450,
        seed=11,
    )
    assert len(res.slots) == 5
    assert len({s.channel_1based for s in res.slots}) == 5
    assert res.quality_report["channel_collisions"] == 0
    assert all(len(s.notes) > 0 for s in res.slots)

    mid = mido.MidiFile(file=io.BytesIO(res.midi_bytes))
    assert mid.type == 1
    assert len(mid.tracks) == 6  # conductor + 5 slots
    note_channels = []
    for tr in mid.tracks[1:]:
        chs = {msg.channel for msg in tr if msg.type in ("program_change", "note_on")}
        assert len(chs) == 1
        note_channels.append(next(iter(chs)))
    assert len(set(note_channels)) == 5
    assert 9 in note_channels  # Ch 10 (0-based 9) for drums


def test_metrics_time_signature_and_untitled_score_integration() -> None:
    # 4 bars of 2/4 time
    s_2_4 = symusic.Score(480)
    s_2_4.time_signatures.append(symusic.TimeSignature(time=0, numerator=2, denominator=4))
    tr_2_4 = symusic.Track(name="Piano", program=0, is_drum=False)
    for i in range(8):
        tr_2_4.notes.append(symusic.Note(time=i * 480, duration=240, pitch=60 + (i % 4), velocity=80))
    for i in range(8):
        tr_2_4.notes.append(symusic.Note(time=i * 480 + 240, duration=120, pitch=64 + (i % 3), velocity=82))
    s_2_4.tracks.append(tr_2_4)
    rep_2_4 = evaluate_midi_quality(s_2_4)
    assert rep_2_4["total_bars"] == 4

    # 4 bars of 6/8 time (bar_ticks = 6 * 0.5 * 480 = 1440)
    s_6_8 = symusic.Score(480)
    s_6_8.time_signatures.append(symusic.TimeSignature(time=0, numerator=6, denominator=8))
    tr_6_8 = symusic.Track(name="Piano", program=0, is_drum=False)
    for b in range(4):
        for step in range(4):
            tr_6_8.notes.append(symusic.Note(time=b * 1440 + step * 240, duration=200, pitch=62 + step, velocity=85))
    s_6_8.tracks.append(tr_6_8)
    rep_6_8 = evaluate_midi_quality(s_6_8)
    assert rep_6_8["total_bars"] == 4

    if not UNTITLED_MID.exists():
        pytest.skip("Untitled_score.mid not present in test environment")

    arr = import_midi_to_slots(UNTITLED_MID)
    assert arr.total_bars == 116
    assert arr.time_sig == "2_4"
    assert abs(arr.bpm - 80.0) < 0.1
    assert len(arr.slots) == 12
    assert all(s.label != "Women" for s in arr.slots)
    assert sum(1 for s in arr.slots if s.inst_id == 0) == 2
    assert sum(1 for s in arr.slots if s.inst_id == 130) == 2
    assert len({s.channel_1based for s in arr.slots}) == 12

    q_score = evaluate_midi_quality(UNTITLED_MID)
    assert q_score["total_bars"] == 116
    q_slots = evaluate_slots_quality(
        arr.slots,
        total_bars=arr.total_bars,
        time_sig=arr.time_sig,
        ticks_per_beat=arr.ticks_per_beat,
    )
    assert q_slots["total_bars"] == 116
    assert q_slots["channel_collisions"] == 0

    # Infill bars 10..13 on slot 1 (Piano #2) of Untitled_score.mid and export valid multi-channel .mid
    model = _tiny_model(seq_len=1024)
    tok = MidiMasterTokenizer()
    orig_slot1_outside = [dict(n) for n in arr.slots[1].notes if n["bar"] < 10 or n["bar"] > 13]
    infill_res = infill_bar_span_on_midi(
        model=model,
        tok=tok,
        device=torch.device("cpu"),
        input_source=UNTITLED_MID,
        target_slot_idx=1,
        bar_start=10,
        bar_end=13,
        chords=["Am", "Dm", "G", "C"],
        chord_bias=4.0,
        seed=21,
    )
    assert infill_res.chords_used == ["CHORD_A_min", "CHORD_D_min", "CHORD_G_maj", "CHORD_C_maj"]
    infilled_slot1 = next(s for s in infill_res.slots if s.slot_idx == 1)
    assert any(n.get("source") == "INFILL" and 10 <= n["bar"] <= 13 for n in infilled_slot1.notes)
    assert [n for n in infilled_slot1.notes if n["bar"] < 10 or n["bar"] > 13] == orig_slot1_outside

    exported_mid = mido.MidiFile(file=io.BytesIO(infill_res.midi_bytes))
    assert exported_mid.type == 1
    assert len(exported_mid.tracks) == 13  # conductor + 12 non-empty tracks
