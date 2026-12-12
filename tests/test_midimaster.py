"""Comprehensive unit and regression tests for MidiMaster fixes."""

from __future__ import annotations

import random

import numpy as np
import pytest
import symusic
import torch

from midimaster.finetune_skytnt import collect_balanced_midi_paths
from midimaster.generate import generate_from_spec, infill_track_on_midi, normalize_chord_symbol
from midimaster.instruments import (
    IMAGE_ENSEMBLE_PRESET,
    ROLE_TO_ID,
    get_instrument_name,
    infer_track_role,
    pitch_range_for_instrument,
    resolve_instrument_id,
)
from midimaster.metrics import evaluate_midi_quality
from midimaster.model import MidiMasterModel, MidiModelConfig
from midimaster.tokenizer import MidiMasterTokenizer
from midimaster.train import MemmapTokenDataset


def _build_synthetic_image_ensemble_score(bars: int = 8) -> symusic.Score:
    """Create a multi-track score matching all 13 instruments/roles from the reference image."""
    score = symusic.Score(480)
    score.tempos.append(symusic.Tempo(time=0, qpm=96.0))
    score.time_signatures.append(symusic.TimeSignature(time=0, numerator=4, denominator=4))

    for idx, item in enumerate(IMAGE_ENSEMBLE_PRESET):
        inst_id = int(item["inst_id"])  # type: ignore[arg-type]
        lo, hi = pitch_range_for_instrument(inst_id)
        tr = symusic.Track(
            name=str(item["label"]),
            program=int(item["gm_program"]),  # type: ignore[arg-type]
            is_drum=bool(item["is_drum"]),
        )
        base_pitch = 36 if bool(item["is_drum"]) else min(hi - 4, max(lo, lo + 4))
        for bar in range(bars):
            for beat in range(4):
                t = (bar * 4 + beat) * 480
                tr.notes.append(symusic.Note(time=t, duration=240, pitch=base_pitch + (beat % 3), velocity=85))
        if not bool(item["is_drum"]) and idx in (0, 4):
            tr.pitch_bends.append(symusic.PitchBend(time=240, value=2048))
            tr.pitch_bends.append(symusic.PitchBend(time=480, value=0))
        if idx == 1:
            # Includes post-last-note pedal release
            tr.controls.append(symusic.ControlChange(time=0, number=64, value=127))
            tr.controls.append(symusic.ControlChange(time=(bars * 4 + 2) * 480, number=64, value=0))
        score.tracks.append(tr)
    return score


def test_instrument_resolution_and_no_substring_collisions() -> None:
    assert resolve_instrument_id(40, False, "Violin, Erhu") == 129
    assert resolve_instrument_id(0, False, "Guzheng, Guzheng") == 130
    assert resolve_instrument_id(40, False, "Violin, Violin 2") == 135
    assert resolve_instrument_id(88, False, "New Age Synthesizer, AI Counter/Arp") == 136
    assert resolve_instrument_id(0, True, "Drum Kit, AI Drums") == 128
    assert resolve_instrument_id(0, False, "Flute") == 73
    assert resolve_instrument_id(0, False, "Violin") == 40

    # Regression: "arp" must NOT catch Harp or Harpsichord
    assert resolve_instrument_id(46, False, "Orchestral Harp") == 46
    assert resolve_instrument_id(6, False, "Harpsichord") == 6
    # Regression: "bass" must NOT catch Bassoon; low Cello must remain ENSEMBLE_INNER
    assert infer_track_role(70, False, 50.0, 0.0, 4.0, "Bassoon") == ROLE_TO_ID["MELODY_LEAD"]
    assert infer_track_role(42, False, 42.0, 0.1, 4.0, "Cello") == ROLE_TO_ID["ENSEMBLE_INNER"]

    # All 13 IMAGE_ENSEMBLE_PRESET tracks have distinct inst_ids
    preset_ids = [int(x["inst_id"]) for x in IMAGE_ENSEMBLE_PRESET]  # type: ignore[arg-type]
    assert len(preset_ids) == 13 and len(set(preset_ids)) == 13
    assert get_instrument_name(129) == "Erhu"


def test_chunked_tokenizer_bounds_and_channel_safe_decode() -> None:
    tok = MidiMasterTokenizer()
    score = _build_synthetic_image_ensemble_score(bars=24)

    # Causal chunks fit <= 960 tokens
    causal_chunks = tok.encode_score_chunks(score, chunk_bars=12, stride_bars=8, max_chunks=4, max_tokens=960, fim_prob=0.0)
    assert len(causal_chunks) >= 2
    assert all(len(c) <= 960 for c in causal_chunks)

    # FIM chunks also fit <= 960 tokens and match BAR -> INST_* inside <FIM_MIDDLE>
    fim_chunks = tok.encode_score_chunks(score, chunk_bars=12, stride_bars=8, max_chunks=4, max_tokens=960, fim_prob=1.0, rng=random.Random(7))
    assert len(fim_chunks) >= 2
    assert all(len(c) <= 960 for c in fim_chunks)
    assert all(tok.fim_prefix_id in c and tok.fim_middle_id in c for c in fim_chunks)

    decoded = tok.decode_tokens_to_score(causal_chunks[0])
    mel_tracks = [t for t in decoded.tracks if not t.is_drum]
    assert len(mel_tracks) <= 15
    assert any(t.is_drum for t in decoded.tracks)

    # Post-note pedal release preserved and balanced (no stuck pedal)
    report = evaluate_midi_quality(decoded)
    assert report["stuck_pedals"] == 0
    assert report["channel_collisions"] == 0


def test_model_config_bounds_and_doc_aligned_dataset(tmp_path) -> None:
    with pytest.raises(ValueError):
        MidiModelConfig(vocab_size=846, n_layer=2, n_head=5, n_kv_head=2, n_embd=64, seq_len=64)

    tok = MidiMasterTokenizer()
    cfg = MidiModelConfig(vocab_size=tok.vocab_size, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, seq_len=128)
    model = MidiMasterModel(cfg)
    with pytest.raises(ValueError):
        model(torch.randint(0, tok.vocab_size, (1, 32)), torch.randint(0, tok.vocab_size, (1, 32)), gradient_checkpointing=True, use_cache=True)

    # Verify MemmapTokenDataset with offsets never crosses document boundaries
    docs = [[tok.bos_id, 10, 11, 12, tok.eos_id], [tok.bos_id, 20, 21, tok.eos_id]]
    flat = np.asarray([t for d in docs for t in d], dtype=np.uint16)
    offsets = np.asarray([[0, 5], [5, 4]], dtype=np.int64)
    bin_p = tmp_path / "mini.bin"
    bin_p.write_bytes(flat.tobytes())
    np.save(tmp_path / "mini_offsets.npy", offsets)

    ds = MemmapTokenDataset(bin_p, seq_len=8, pad_id=tok.pad_id)
    x, y = ds.sample_batch(4, torch.device("cpu"))
    assert x.shape == (4, 8) and y.shape == (4, 8)
    # Every sample starts with BOS and pads trailing positions
    assert torch.all(x[:, 0] == tok.bos_id)
    assert torch.all(x[:, 5:] == tok.pad_id)


def test_generation_constraints_and_quality_gate(tmp_path) -> None:
    tok = MidiMasterTokenizer()
    assert normalize_chord_symbol("Am7") == "CHORD_A_min7"
    assert normalize_chord_symbol("Fmaj7") == "CHORD_F_maj7"
    assert normalize_chord_symbol("G/B") == "CHORD_G_maj"

    cfg = MidiModelConfig(vocab_size=tok.vocab_size, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, seq_len=256)
    model = MidiMasterModel(cfg)

    gen_score = generate_from_spec(
        model, tok, torch.device("cpu"),
        preset="image_ensemble", bars=6, scale="PENTATONIC", root_pc=2, scale_lock=True,
        chords=["Am7", "Fmaj7", "C", "G/B"], max_new_tokens=220,
    )
    report = evaluate_midi_quality(gen_score, expected_scale="PENTATONIC")
    assert report["channel_collisions"] == 0
    assert report["stuck_pedals"] == 0
    assert report["register_violations"] == 0
    assert report["scale_adherence"] >= 0.99

    sample_mid = tmp_path / "sample.mid"
    _build_synthetic_image_ensemble_score(bars=4).dump_midi(str(sample_mid))
    infilled = infill_track_on_midi(
        model, tok, torch.device("cpu"),
        input_midi_path=sample_mid,
        target_inst_id=128,
        target_role_name="DRUMS",
    )
    assert infilled.ticks_per_quarter == 480


def test_skytnt_split_no_leakage(tmp_path) -> None:
    pop = tmp_path / "pop909_cl" / "POP909_chord_annotated"
    pop.mkdir(parents=True)
    for i in range(40):
        (pop / f"{i:03d}.mid").write_bytes(b"MThd")
    tr, va = collect_balanced_midi_paths(raw_dir=tmp_path, max_midicaps=0, val_ratio=0.1, seed=42)
    tr_paths = {p for _, p in tr}
    va_paths = {p for _, p in va}
    assert len(va_paths) == 4
    assert tr_paths.isdisjoint(va_paths)
