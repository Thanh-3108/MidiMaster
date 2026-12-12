"""Chord symbol normalization, extended/slash chord mapping, and bar chord estimation.

Maps arbitrary user/DAW chord inputs (extended, altered, suspended, diminished,
augmented, slash chords, enharmonics, and Unicode accidentals) deterministically
onto the 73 canonical CHORD_* tokens in MidiMasterTokenizer while preserving
optional slash bass pitch classes for chord-tone logit biasing.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

CHORD_ROOTS = ["C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B"]
CHORD_QUALITIES: Dict[str, Tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "sus": (0, 5, 7),
}
CHORD_NAMES = ["NONE"] + [f"{r}_{q}" for r in CHORD_ROOTS for q in CHORD_QUALITIES]
VALID_CHORD_TOKENS: Set[str] = {f"CHORD_{name}" for name in CHORD_NAMES}

_BASE_LETTER_PC: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_BASS_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]{0,2})$")
_CANONICAL_UNDERSCORE_RE = re.compile(r"^([A-Ga-g][#bs]?)_(.+)$")
_PAREN_ALT_RE = re.compile(r"\((?:b|#|\+|-)?(?:5|9|11|13|alt|no3|no5)[^)]*\)", re.IGNORECASE)

_DISPLAY_QUAL_MAP: Dict[str, str] = {
    "maj": "",
    "min": "m",
    "7": "7",
    "maj7": "maj7",
    "min7": "m7",
    "sus": "sus",
}


def estimate_bar_chord(pitch_hist: np.ndarray, min_evidence: float = 2.0) -> str:
    """Estimate best matching chord name for a single bar's pitch-class histogram."""
    total = float(pitch_hist.sum())
    if total < float(min_evidence):
        return "NONE"
    best_name = "NONE"
    best_score = 0.0
    for r_idx, root in enumerate(CHORD_ROOTS):
        for qual, intervals in CHORD_QUALITIES.items():
            in_chord = sum(float(pitch_hist[(r_idx + iv) % 12]) for iv in intervals)
            # Reward coverage while explicitly penalizing evidence outside the
            # candidate chord. The previous length-only penalty could prefer a
            # triad even when a seventh chord explained every observed pitch.
            coverage = in_chord / total
            conflict = (total - in_chord) / total
            score = coverage - 0.5 * conflict - 0.04 * (len(intervals) - 3)
            if score > best_score:
                best_score = score
                best_name = f"{root}_{qual}"
    threshold = 0.0 if min_evidence < 1.0 else 0.45
    return best_name if best_score >= threshold else "NONE"


def estimate_bar_chord_with_confidence(
    pitch_hist: np.ndarray, min_evidence: float = 2.0
) -> Tuple[str, float]:
    """Return a chord estimate and a conservative evidence confidence in [0, 1].

    Confidence combines absolute fit, evidence volume, pitch-class diversity, and
    separation from the runner-up. Sparse single-note evidence therefore cannot
    create a confident chord token even when that note belongs to many chords.
    """
    hist = np.asarray(pitch_hist, dtype=np.float32)
    total = float(hist.sum())
    if total < float(min_evidence):
        return "NONE", 0.0
    ranked: List[Tuple[float, str]] = []
    for r_idx, root in enumerate(CHORD_ROOTS):
        for qual, intervals in CHORD_QUALITIES.items():
            in_chord = sum(float(hist[(r_idx + iv) % 12]) for iv in intervals)
            coverage = in_chord / max(total, 1e-8)
            conflict = (total - in_chord) / max(total, 1e-8)
            score = coverage - 0.5 * conflict - 0.04 * (len(intervals) - 3)
            ranked.append((score, f"{root}_{qual}"))
    ranked.sort(reverse=True)
    best_score, best_name = ranked[0]
    runner_up = ranked[1][0]
    diversity = int(np.count_nonzero(hist > 0))
    margin = max(0.0, best_score - runner_up)
    evidence_factor = min(1.0, total / max(float(min_evidence) * 2.0, 1e-8))
    diversity_factor = min(1.0, diversity / 3.0)
    margin_factor = min(1.0, margin / 0.12)
    fit_factor = min(1.0, max(0.0, (best_score - 0.2) / 0.6))
    confidence = evidence_factor * diversity_factor * margin_factor * fit_factor
    threshold = 0.0 if min_evidence < 1.0 else 0.45
    if best_score < threshold:
        return "NONE", 0.0
    return best_name, float(max(0.0, min(1.0, confidence)))


def add_note_pitch_mass(
    histograms: Dict[int, np.ndarray], start: int, duration: int, pitch: int, bar_ticks: int
) -> None:
    """Add note-onset pitch mass to its bar and split duration mass across bars.

    Onset mass preserves evidence for short melodic events; duration mass gives
    sustained chord tones greater influence without letting a single drone erase
    harmonic changes. Callers can aggregate by musical role before combining.
    """
    onset = max(0, int(start))
    duration = max(1, int(duration))
    end = onset + duration
    bar_ticks = max(1, int(bar_ticks))
    pc = int(pitch) % 12
    onset_bar = onset // bar_ticks
    histograms.setdefault(onset_bar, np.zeros(12, dtype=np.float32))[pc] += 1.0
    while onset < end:
        bar = onset // bar_ticks
        overlap = min(end, (bar + 1) * bar_ticks) - onset
        # Normalize duration so one typical bar-long tone has comparable
        # influence to one onset, while retaining shorter-note evidence.
        histograms.setdefault(bar, np.zeros(12, dtype=np.float32))[pc] += float(overlap) / bar_ticks
        onset += overlap


def combine_chord_evidence(
    role_histograms: Dict[int, Dict[int, np.ndarray]],
    bar_idx: int,
    excluded_roles: Set[int] = frozenset(),
    role_weights: Optional[Dict[int, float]] = None,
) -> np.ndarray:
    """Combine per-role evidence with capped role influence and onset support.

    Multiple tracks with the same role form one evidence group, preventing a
    repeated guitar pattern from overwhelming a quieter independent bass part.
    """
    combined = np.zeros(12, dtype=np.float32)
    role_weights = role_weights or {}
    for role, histograms in role_histograms.items():
        if role in excluded_roles:
            continue
        hist = histograms.get(bar_idx)
        if hist is None or float(hist.sum()) <= 0:
            continue
        normalized = hist / max(float(hist.sum()), 1e-8)
        combined += normalized * float(role_weights.get(role, 1.0))
    return combined


def estimate_chord_at_tick(
    slots: Sequence[object],
    tick: int,
    window_ticks: int,
    role_weights: Optional[Dict[int, float]] = None,
    exclude_slot_ranges: Optional[Dict[int, Tuple[int, int]]] = None,
) -> str:
    """Estimate a local chord from note overlap in a short timeline window."""
    start = max(0, int(tick))
    end = start + max(1, int(window_ticks))
    role_hist: Dict[int, np.ndarray] = {}
    role_note_counts: Dict[int, int] = {}
    active_role_notes: Dict[int, List[Tuple[int, int, int]]] = {}
    role_weights = role_weights or {}
    exclude_slot_ranges = exclude_slot_ranges or {}
    for slot in slots:
        if getattr(slot, "state", "LOCK") == "MUTE":
            continue
        if bool(getattr(slot, "is_drum", False)) or int(getattr(slot, "inst_id", 0)) == 128:
            continue
        role = int(getattr(slot, "role_id", -1))
        weight = float((role_weights or {}).get(role, 1.0))
        if weight <= 0:
            continue
        role_notes = active_role_notes.setdefault(role, [])
        hist = role_hist.setdefault(role, np.zeros(12, dtype=np.float32))
        for note in getattr(slot, "notes", []):
            note_start = max(0, int(note.get("start_ticks", 0)))
            note_end = note_start + max(1, int(note.get("dur_ticks", 1)))
            overlap_start = max(start, note_start)
            overlap_end = min(end, note_end)
            visible_segments = [(overlap_start, overlap_end)] if overlap_end > overlap_start else []
            masked_start, masked_end = exclude_slot_ranges.get(
                int(getattr(slot, "slot_idx", -1)), (-1, -1)
            )
            if masked_end > masked_start and visible_segments:
                unmasked_segments = []
                for segment_start, segment_end in visible_segments:
                    if masked_start >= segment_end or masked_end <= segment_start:
                        unmasked_segments.append((segment_start, segment_end))
                        continue
                    if segment_start < masked_start:
                        unmasked_segments.append((segment_start, min(segment_end, masked_start)))
                    if masked_end < segment_end:
                        unmasked_segments.append((max(segment_start, masked_end), segment_end))
                visible_segments = unmasked_segments
            if visible_segments:
                pc = int(note.get("pitch", 60)) % 12
                role_notes.extend((pc, segment_start, segment_end) for segment_start, segment_end in visible_segments)
                role_note_counts[role] = role_note_counts.get(role, 0) + 1
    for role, notes in active_role_notes.items():
        # Count simultaneous chord tones once per short frame, so layered
        # duplicate tracks do not overpower the harmonic snapshot.
        frame = max(1, min(max(1, end - start), int(window_ticks) // 4 or 1))
        for frame_start in range(start, end, frame):
            frame_end = min(end, frame_start + frame)
            pitch_classes = {
                pc for pc, note_start, note_end in notes
                if note_start < frame_end and note_end > frame_start
            }
            for pc in pitch_classes:
                role_hist[role][pc] += 1.0
    combined = np.zeros(12, dtype=np.float32)
    for role, hist in role_hist.items():
        if hist.sum() > 0:
            combined += hist / float(hist.sum()) * float(role_weights.get(role, 1.0))
    min_evidence = 0.75 if len(role_note_counts) <= 1 else 0.35
    if sum(float(np.sum(hist > 0)) for hist in role_hist.values()) < 2:
        return "NONE"
    return estimate_bar_chord(combined, min_evidence=min_evidence)


def _clean_unicode(text: str) -> str:
    return (
        text.replace("♯", "#")
        .replace("♭", "b")
        .replace("△", "maj")
        .replace("Δ", "maj")
        .replace("ø", "m7b5")
        .replace("Ø", "m7b5")
        .replace("°", "dim")
        .replace("º", "dim")
    )


def _letter_acc_to_pc(letter: str, acc: str) -> int:
    pc = _BASE_LETTER_PC[letter.upper()]
    for ch in acc:
        if ch == "#":
            pc += 1
        elif ch == "b":
            pc -= 1
    return pc % 12


def _map_quality(rest: str) -> str:
    q = rest.strip()
    if not q:
        return "maj"

    # Handle minor-major7 before lowercasing ('m(maj7)', 'mM7', 'mmaj7')
    if q in ("m(maj7)", "mmaj7", "mM7", "min(maj7)", "minmaj7", "-maj7", "-(maj7)"):
        return "min"

    # Case-sensitive uppercase M7/M9/M11/M13 -> maj7, M -> maj
    if re.match(r"^M(?:aj)?(?:7|9|11|13)(?:[^a-zA-Z]|$)", q) or re.match(r"^M(?:7|9|11|13)", q):
        return "maj7"
    if q in ("M", "Maj", "Maj6"):
        return "maj"

    # Strip parenthesized alterations after minor-maj7 check
    q_stripped = _PAREN_ALT_RE.sub("", q).replace("(", "").replace(")", "").strip()
    r = q_stripped.lower()

    if not r:
        return "maj"

    if "sus" in r:
        return "sus"

    if r.startswith("maj"):
        if r in ("maj", "maj6"):
            return "maj"
        return "maj7"

    if (
        r in ("dim7", "o7")
        or r.startswith(
            ("m7", "min7", "-7", "m9", "min9", "-9", "m11", "min11", "m13", "min13", "m7b5", "min7b5", "m7-5")
        )
    ):
        return "min7"

    if (
        r in ("dim", "o", "m", "min", "-", "m6", "min6", "madd9", "m(add9)")
        or r.startswith(("m", "min", "dim"))
    ):
        return "min"

    if r.startswith(("7", "dom7", "9", "11", "13", "aug7", "+7")):
        return "7"

    if r in ("aug", "+", "add9", "add2", "add4", "add11", "6", "6/9", "69", "5"):
        return "maj"

    return "maj"


def parse_chord_symbol(symbol: str) -> Tuple[str, Optional[int]]:
    """Parse extended/slash/enharmonic chord symbol into (CHORD_* token, optional bass pitch class 0..11)."""
    raw = _clean_unicode((symbol or "").strip())
    if not raw or raw.upper() in ("NONE", "NC", "N.C.", "N/C", "-", "NO CHORD"):
        return "CHORD_NONE", None

    if raw.startswith("CHORD_"):
        candidate = raw
        if candidate in VALID_CHORD_TOKENS:
            return candidate, None
        raw = raw[len("CHORD_") :]
        if raw.upper() in ("", "NONE", "NC"):
            return "CHORD_NONE", None

    if raw in CHORD_NAMES:
        return ("CHORD_NONE" if raw == "NONE" else f"CHORD_{raw}"), None

    # Split slash bass ONLY when right-hand side is a valid note name (preserves C6/9, Cm6/9)
    bass_pc: Optional[int] = None
    body = raw
    if "/" in body:
        left, right = body.rsplit("/", 1)
        m_bass = _BASS_NOTE_RE.match(right.strip())
        if m_bass and left.strip() and left.strip()[0].upper() in _BASE_LETTER_PC:
            bass_pc = _letter_acc_to_pc(m_bass.group(1), m_bass.group(2))
            body = left.strip()

    # Support underscored forms like "Fs_min7" or "A_m9"
    m_under = _CANONICAL_UNDERSCORE_RE.match(body)
    if m_under:
        r_part, q_part = m_under.group(1), m_under.group(2)
        if r_part in CHORD_ROOTS and q_part in CHORD_QUALITIES:
            return f"CHORD_{r_part}_{q_part}", bass_pc
        if r_part in CHORD_ROOTS:
            qual = _map_quality(q_part)
            return f"CHORD_{r_part}_{qual}", bass_pc
        body = r_part + q_part

    if not body or body[0].upper() not in _BASE_LETTER_PC:
        return "CHORD_NONE", bass_pc

    letter = body[0].upper()
    rest = body[1:]
    acc = ""
    while len(acc) < 2 and rest and rest[0] in ("#", "b"):
        acc += rest[0]
        rest = rest[1:]

    pc = _letter_acc_to_pc(letter, acc)
    root = CHORD_ROOTS[pc]
    qual = _map_quality(rest)
    tok = f"CHORD_{root}_{qual}"
    if tok not in VALID_CHORD_TOKENS:
        tok = f"CHORD_{root}_maj"
    return tok, bass_pc


def normalize_chord_symbol(symbol: str) -> str:
    """Return canonical CHORD_* token from the 73-token vocabulary."""
    tok, _ = parse_chord_symbol(symbol)
    return tok


def chord_token_to_pitch_classes(chord_token: str, bass_pc: Optional[int] = None) -> Set[int]:
    """Return pitch classes {0..11} for a CHORD_* token (plus optional slash bass_pc). Empty set for CHORD_NONE."""
    tok = chord_token.strip() if chord_token else ""
    parsed_bass: Optional[int] = None
    if tok not in VALID_CHORD_TOKENS:
        tok, parsed_bass = parse_chord_symbol(tok)
    if bass_pc is None:
        bass_pc = parsed_bass
    if tok == "CHORD_NONE" or not tok.startswith("CHORD_"):
        return set()
    body = tok[len("CHORD_") :]
    if "_" not in body:
        return set()
    root_str, qual = body.split("_", 1)
    if root_str not in CHORD_ROOTS or qual not in CHORD_QUALITIES:
        return set()
    root_pc = CHORD_ROOTS.index(root_str)
    pcs = {(root_pc + iv) % 12 for iv in CHORD_QUALITIES[qual]}
    if bass_pc is not None:
        pcs.add(int(bass_pc) % 12)
    return pcs


def chord_token_to_display(chord_token: str) -> str:
    """Convert 'CHORD_Fs_min7' -> 'F#m7', 'CHORD_G_maj' -> 'G', 'CHORD_NONE' -> 'NC'."""
    tok = (chord_token or "").strip()
    if tok not in VALID_CHORD_TOKENS:
        tok = normalize_chord_symbol(tok)
    if tok == "CHORD_NONE":
        return "NC"
    body = tok[len("CHORD_") :]
    if "_" not in body:
        return "NC"
    root_str, qual = body.split("_", 1)
    root_disp = root_str.replace("s", "#")
    qual_disp = _DISPLAY_QUAL_MAP.get(qual, qual)
    return f"{root_disp}{qual_disp}"
