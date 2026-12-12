"""Ranked in-memory infill preserves untouched notes without model inference."""

import copy
import io
from types import SimpleNamespace

import mido

from midimaster.generate import generate_ranked_infill_variants
from midimaster.routing import TrackSlotSpec


def note(start, duration, pitch):
    return {"start_ticks": start, "dur_ticks": duration, "pitch": pitch, "velocity": 87}


def test_ranked_infill_polishes_only_generated_notes_within_span(monkeypatch):
    # 3/8, 481 TPB: bar is 722 ticks; grid is 120 ticks.
    start, end = 722, 1444
    slots = [
        TrackSlotSpec(0, "lead", 0, 0, 1, notes=[note(701, 80, 60), note(800, 40, 61), note(1451, 83, 62)],
                      pitch_bends=[{"time_ticks": 731, "value": 300}]),
        TrackSlotSpec(1, "harmony", 1, 0, 2, notes=[note(701, 90, 50), note(790, 79, 52)],
                      sustain_pedals=[{"time_ticks": 733, "value": 127}]),
        TrackSlotSpec(2, "second", 2, 0, 3, notes=[note(713, 40, 65), note(810, 40, 66), note(1461, 20, 67)]),
    ]
    original = copy.deepcopy(slots)

    def fake_infill(**kwargs):
        working = copy.deepcopy(kwargs["input_source"])
        target = next(s for s in working if s.slot_idx == kwargs["target_slot_idx"])
        target.notes = [n for n in target.notes if not start <= n["start_ticks"] < end]
        target.notes += [note(start + 1, 41, 70 + target.slot_idx), note(end - 1, 300, 75 + target.slot_idx)]
        return SimpleNamespace(slots=working, tokens_generated=3, elapsed_ms=2.0)

    monkeypatch.setattr("midimaster.generate.infill_bar_span_on_midi", fake_infill)
    variants = generate_ranked_infill_variants(
        None, None, None, input_source=slots, target_slot_idxs=[0, 2],
        bar_start=1, bar_end=1, time_sig="3_8", ticks_per_beat=481, n_variants=2,
    )
    assert slots == original
    assert len(variants) == 2
    for variant in variants:
        assert variant.tokens_generated == 6
        assert variant.slots[1] == original[1]
        for idx in (0, 2):
            actual = variant.slots[idx]
            outside = [n for n in original[idx].notes if not start <= n["start_ticks"] < end]
            assert [n for n in actual.notes if not start <= n["start_ticks"] < end] == outside
            generated = [n for n in actual.notes if n["pitch"] in (70 + idx, 75 + idx)]
            assert len(generated) == 2
            assert all(start <= n["start_ticks"] < n["start_ticks"] + n["dur_ticks"] <= end for n in generated)
            assert actual.pitch_bends == original[idx].pitch_bends
            assert actual.sustain_pedals == original[idx].sustain_pedals
        for slot, track in zip(variant.slots, variant.score.tracks):
            expected = sorted((n["start_ticks"], n["dur_ticks"], n["pitch"], n["velocity"]) for n in slot.notes)
            assert sorted((n.start, n.duration, n.pitch, n.velocity) for n in track.notes) == expected
        midi = mido.MidiFile(file=io.BytesIO(variant.midi_bytes))
        for slot, track in zip(variant.slots, midi.tracks[1:]):
            time = 0
            events = []
            ends = []
            for message in track:
                time += message.time
                if message.type == "note_on" and message.velocity:
                    events.append((time, message.note, message.velocity))
                elif message.type == "note_off" or (message.type == "note_on" and not message.velocity):
                    ends.append((time, message.note))
            assert sorted(events) == sorted((n["start_ticks"], n["pitch"], n["velocity"]) for n in slot.notes)
            assert sorted(ends) == sorted((n["start_ticks"] + n["dur_ticks"], n["pitch"]) for n in slot.notes)
    variants[0].slots[0].notes[0]["pitch"] = 1
    assert variants[1].slots[0].notes[0]["pitch"] != 1
