"""Instrument, General MIDI, Traditional East Asian, Pitch-Register, and Track-Role ontology.

Supports all 128 General MIDI melodic programs (0-127), GM Percussion (Drum Kit),
plus extended expressive/traditional/ensemble instruments and track roles matching
multi-track arrangements such as:
  - Violin / Erhu, Violin, Violin 2, Viola, Violoncello
  - Piano, Guzheng, Piano/Guzheng Harp layer
  - Flute, Classical Guitar, Bass Guitar
  - New Age Synthesizer (AI Counter/Arp), Drum Kit (AI Drums)
"""

from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Tuple

# Load the reviewed project ontology from the shared contract snapshot.
_CONTRACT_PATH = Path(__file__).resolve().parents[1] / "spec" / "midimaster_contract.json"
with _CONTRACT_PATH.open("r", encoding="utf-8") as _contract_file:
    MIDIMASTER_CONTRACT = json.load(_contract_file)

if MIDIMASTER_CONTRACT.get("schema_version") != "1.0.0":
    raise RuntimeError(f"Unsupported Midi Master contract schema in {_CONTRACT_PATH}")
_token_map_bytes = json.dumps(
    MIDIMASTER_CONTRACT.get("token_ids", {}), sort_keys=True, separators=(",", ":")
).encode("utf-8")
_token_map_sha256 = hashlib.sha256(_token_map_bytes).hexdigest()
_token_map_spec = MIDIMASTER_CONTRACT.get("model_spec", {})
if len(MIDIMASTER_CONTRACT.get("token_ids", {})) != int(_token_map_spec.get("vocab_size", -1)):
    raise RuntimeError(f"Contract token map size does not match vocab_size in {_CONTRACT_PATH}")
if _token_map_sha256 != _token_map_spec.get("token_ids_sha256"):
    raise RuntimeError(f"Contract token ID checksum mismatch in {_CONTRACT_PATH}")

GM_PROGRAM_NAMES: List[str] = list(MIDIMASTER_CONTRACT["gm_program_names"])
EXTENDED_INSTRUMENTS: Dict[int, str] = {
    int(key): value for key, value in MIDIMASTER_CONTRACT["extended_instruments"].items()
}
EXTENDED_TO_GM_PLAYBACK: Dict[int, Tuple[int, bool]] = {
    int(key): (int(value["gm_program"]), bool(value["is_drum"]))
    for key, value in MIDIMASTER_CONTRACT["extended_to_gm_playback"].items()
}
TRACK_ROLES: List[str] = [item["name"] for item in MIDIMASTER_CONTRACT["roles"]]
ROLE_TO_ID: Dict[str, int] = {r: i for i, r in enumerate(TRACK_ROLES)}
NUM_INSTRUMENTS = len(MIDIMASTER_CONTRACT["instruments"])
INSTRUMENTS_BY_ID = {
    int(item["instrument_id"]): item for item in MIDIMASTER_CONTRACT["instruments"]
}

# Word-boundary aliases are data in the contract; matching/inference remains code.
_NAME_ALIAS_FLAGS = {"IGNORECASE": re.IGNORECASE}
NAME_TO_EXTENDED_PATTERNS: List[Tuple[re.Pattern[str], int]] = [
    (
        re.compile(
            item["pattern"],
            _NAME_ALIAS_FLAGS.get(item.get("flags", ""), 0),
        ),
        int(item["target_instrument_id"]),
    )
    for item in MIDIMASTER_CONTRACT["instrument_name_alias_patterns"]
]

_RE_ARP = re.compile(r"\b(arp|arpeggio|counter/arp|counter arp|ostinato)\b", re.I)
_RE_BASS = re.compile(r"\b(bass|contrabass|double bass|bass guitar)\b", re.I)
_RE_PAD = re.compile(r"\b(pad|string ensemble|strings|choir)\b", re.I)
_RE_INNER = re.compile(r"\b(violin\s*2|viola|cello|violoncello)\b", re.I)
_RE_LEAD = re.compile(r"\b(melody|vocal|lead|solo|erhu|flute|dizi)\b", re.I)


def get_instrument_name(inst_id: int) -> str:
    """Return human-readable name for any GM (0-127) or extended (128-139) ID."""
    if 0 <= inst_id < 128:
        return GM_PROGRAM_NAMES[inst_id]
    return EXTENDED_INSTRUMENTS.get(inst_id, f"Instrument_{inst_id}")


def to_gm_playback(inst_id: int) -> Tuple[int, bool]:
    """Convert canonical inst_id (0-139) to (gm_program, is_drum) for MIDI export."""
    if 0 <= inst_id < 128:
        return inst_id, False
    return EXTENDED_TO_GM_PLAYBACK.get(inst_id, (0, False))


def resolve_instrument_id(program: int, is_drum: bool, track_name: str = "") -> int:
    """Map raw MIDI program + drum flag + track name to canonical inst_id (0-139)."""
    if is_drum:
        return 128
    cleaned = (track_name or "").strip()
    if cleaned:
        for pat, target_id in NAME_TO_EXTENDED_PATTERNS:
            if pat.search(cleaned):
                return target_id
    if 0 <= program < 128:
        return program
    return 0


def infer_track_role(
    inst_id: int,
    is_drum: bool,
    mean_pitch: float,
    polyphony_ratio: float,
    notes_per_bar: float,
    track_name: str = "",
) -> int:
    """Infer semantic track role ID cleanly without substring/register misclassifications."""
    if is_drum or inst_id == 128:
        return ROLE_TO_ID["DRUMS"]

    name = (track_name or "").strip()
    if name:
        if _RE_ARP.search(name):
            return ROLE_TO_ID["COUNTER_ARP"]
        if _RE_BASS.search(name):
            return ROLE_TO_ID["BASS"]
        if _RE_PAD.search(name):
            return ROLE_TO_ID["HARMONY_PAD"]
        if _RE_LEAD.search(name):
            return ROLE_TO_ID["MELODY_LEAD"]
        if _RE_INNER.search(name):
            return ROLE_TO_ID["ENSEMBLE_INNER"]

    # Explicit program families take precedence over pitch heuristics
    if 32 <= inst_id <= 39 or inst_id == 43:
        return ROLE_TO_ID["BASS"]
    if inst_id in (41, 42, 135, 137):
        return ROLE_TO_ID["ENSEMBLE_INNER"]
    if inst_id == 136 or (80 <= inst_id <= 95 and notes_per_bar >= 6.0 and polyphony_ratio < 0.35):
        return ROLE_TO_ID["COUNTER_ARP"]
    if (48 <= inst_id <= 55) or (88 <= inst_id <= 95):
        return ROLE_TO_ID["HARMONY_PAD"]
    if inst_id in (129, 132, 133, 139, 40, 72, 73, 75, 77, 110) or (64 <= inst_id <= 87):
        return ROLE_TO_ID["MELODY_LEAD"]

    # Fallback pitch/polyphony heuristics for generic Piano/Guitar/Harp/Ethnic
    if mean_pitch < 45 and polyphony_ratio < 0.20:
        return ROLE_TO_ID["BASS"]
    if polyphony_ratio < 0.20 and mean_pitch >= 60:
        return ROLE_TO_ID["MELODY_LEAD"]
    if notes_per_bar >= 8.0 and polyphony_ratio < 0.30:
        return ROLE_TO_ID["COUNTER_ARP"]
    return ROLE_TO_ID["ACCOMPANIMENT"]


def pitch_range_for_instrument(inst_id: int) -> Tuple[int, int]:
    """Return the current contract hard range (provisional until reviewed)."""
    item = INSTRUMENTS_BY_ID.get(int(inst_id))
    if item is None:
        return 24, 108
    lo, hi = item["pitch_range_midi"]["hard"]
    return int(lo), int(hi)


def allowed_roles_for_instrument(inst_id: int) -> List[int]:
    """Return valid TrackRole IDs for a given canonical instrument ID."""
    item = INSTRUMENTS_BY_ID.get(int(inst_id))
    if item is None:
        return [i for i in range(len(TRACK_ROLES)) if i != ROLE_TO_ID["DRUMS"]]
    return [int(role["id"]) for role in item["allowed_roles"]]


# 13-track ensemble matching the user's reference image (13 distinct inst_ids)
IMAGE_ENSEMBLE_PRESET: List[Dict[str, object]] = list(
    MIDIMASTER_CONTRACT["image_ensemble_preset"]
)
