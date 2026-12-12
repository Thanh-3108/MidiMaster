"""Regression checks for the initial shared Midi Master contract snapshot."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from midimaster.instruments import (
    EXTENDED_INSTRUMENTS,
    EXTENDED_TO_GM_PLAYBACK,
    GM_PROGRAM_NAMES,
    IMAGE_ENSEMBLE_PRESET,
    NUM_INSTRUMENTS,
    TRACK_ROLES,
    allowed_roles_for_instrument,
    get_instrument_name,
    pitch_range_for_instrument,
    to_gm_playback,
)
from midimaster.tokenizer import MidiMasterTokenizer


def test_contract_mirrors_instrument_ontology_and_checkpoint_vocabulary() -> None:
    contract_path = Path(__file__).resolve().parents[1] / "spec" / "midimaster_contract.json"
    schema_path = Path(__file__).resolve().parents[1] / "spec" / "midimaster_contract.schema.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(contract)

    assert contract["model_spec"]["vocab_size"] == 852
    assert contract["token_ids"] == MidiMasterTokenizer().token_to_id
    assert contract["gm_program_names"] == GM_PROGRAM_NAMES
    assert contract["extended_instruments"] == {
        str(key): value for key, value in EXTENDED_INSTRUMENTS.items()
    }
    assert contract["extended_to_gm_playback"] == {
        str(key): {"gm_program": value[0], "is_drum": value[1]}
        for key, value in EXTENDED_TO_GM_PLAYBACK.items()
    }
    assert contract["image_ensemble_preset"] == IMAGE_ENSEMBLE_PRESET
    assert contract["roles"] == [{"id": i, "name": role} for i, role in enumerate(TRACK_ROLES)]
    assert len(contract["instruments"]) == NUM_INSTRUMENTS == 140

    for item in contract["instruments"]:
        instrument_id = item["instrument_id"]
        assert item["name"] == get_instrument_name(instrument_id)
        assert item["gm_program"] == to_gm_playback(instrument_id)[0]
        assert item["is_drum"] is to_gm_playback(instrument_id)[1]
        assert item["pitch_range_midi"]["hard"] == list(pitch_range_for_instrument(instrument_id))
        assert item["pitch_range_midi"]["review_status"] == "provisional_legacy_mapping"
        assert item["allowed_roles"] == [
            {"id": role_id, "name": TRACK_ROLES[role_id]}
            for role_id in allowed_roles_for_instrument(instrument_id)
        ]
