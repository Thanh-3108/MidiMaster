"""Tests for the hide-and-fill evaluation harness (no model weights required)."""

from __future__ import annotations

import symusic

from scripts.eval_infill import compute_infill_metrics, mask_score_for_task


def _make_synthetic_score(tpq: int = 480) -> symusic.Score:
    sc = symusic.Score(tpq)
    sc.tempos.append(symusic.Tempo(time=0, qpm=90.0))
    sc.time_signatures.append(symusic.TimeSignature(time=0, numerator=4, denominator=4))

    tr_piano = symusic.Track(name="Piano", program=0, is_drum=False)
    tr_melody = symusic.Track(name="Erhu", program=40, is_drum=False)

    # 8 bars of distinct pitches in melody & steady chords in piano
    mel_pitches = [60, 62, 64, 67, 69, 67, 64, 62]
    for bar in range(8):
        b_tick = bar * tpq * 4
        tr_piano.notes.append(symusic.Note(time=b_tick, duration=tpq * 2, pitch=48, velocity=80))
        for step in range(4):
            p = mel_pitches[(bar + step) % len(mel_pitches)]
            tr_melody.notes.append(
                symusic.Note(time=b_tick + step * tpq, duration=tpq // 2, pitch=p, velocity=90)
            )
    sc.tracks.append(tr_piano)
    sc.tracks.append(tr_melody)
    return sc


def test_mask_track_does_not_leak_ground_truth() -> None:
    sc = _make_synthetic_score()
    masked, gt_notes, _, t_idx = mask_score_for_task(sc, task="track", target_track_idx=1)
    assert t_idx == 1
    assert len(gt_notes) == 32
    assert len(masked.tracks) == 1
    assert masked.tracks[0].name == "Piano"


def test_mask_barspan_hides_only_requested_bars() -> None:
    sc = _make_synthetic_score()
    tpq = sc.ticks_per_quarter
    masked, gt_notes, _, _ = mask_score_for_task(
        sc, task="barspan", target_track_idx=1, bar_start=2, bar_end=5
    )
    assert len(gt_notes) == 16  # 4 bars * 4 notes
    remaining = masked.tracks[1].notes
    assert len(remaining) == 16
    s_tk, e_tk = 2 * tpq * 4, 6 * tpq * 4
    assert all(not (s_tk <= n.start < e_tk) for n in remaining)


def test_metrics_separate_exact_match_from_monotone_repetition() -> None:
    sc = _make_synthetic_score()
    gt = list(sc.tracks[1].notes)

    exact = compute_infill_metrics(gt, gt, tpq=sc.ticks_per_quarter)
    assert exact["pitch_class_overlap"] == 1.0
    assert exact["onset_f1_16th"] == 1.0

    # Monotone single-note repetition on every beat
    mono = [
        symusic.Note(time=i * sc.ticks_per_quarter, duration=sc.ticks_per_quarter // 2, pitch=60, velocity=80)
        for i in range(32)
    ]
    rep = compute_infill_metrics(mono, gt, tpq=sc.ticks_per_quarter)
    assert rep["ngram_rep3"] > 0.85
    assert rep["unique_pitch_classes"] == 1.0
    assert rep["pitch_class_overlap"] < exact["pitch_class_overlap"]


def test_metrics_report_local_context_pitch_alignment() -> None:
    pred = [symusic.Note(time=0, duration=240, pitch=p, velocity=80) for p in (60, 64, 67)]
    context = [symusic.Note(time=0, duration=240, pitch=p, velocity=80) for p in (48, 60, 64, 67)]
    report = compute_infill_metrics(pred, pred, tpq=480, context_notes=context)
    assert report["context_pitch_class_overlap"] == 1.0


def test_pitch_class_histogram_is_duration_weighted() -> None:
    short = [symusic.Note(time=0, duration=120, pitch=60, velocity=80)]
    long = [symusic.Note(time=0, duration=480, pitch=64, velocity=80)]
    from scripts.eval_infill import _pitch_class_hist

    hist = _pitch_class_hist(short + long)
    assert hist[4] > hist[0]
