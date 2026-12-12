"""Tier 1 (Feature Coverage) opaque-box E2E tests for Requirement Area 3 (Features #16-#22).

Covers:
  - Feature #16: Windows JUCE C++ VST3 Bundle & Toolchain (6 tests)
  - Feature #17: Zone 1 - Top Header Bar 1120x56 px (6 tests)
  - Feature #18: Zone 2 - Chord & Mask Ruler 1120x68 px (5 tests)
  - Feature #19: Zone 3 - 7-Role Matrix & Piano Roll 1120x508 px (7 tests)
  - Feature #20: Zone 4 - Expression, Sampling & Export Dock 1120x88 px (6 tests)
  - Feature #21: Thread-Safe Audio/MIDI Engine & .sf2 Audition (6 tests)
  - Feature #22: Plugin Parameter & State Persistence (6 tests)

Total: 42 Tier 1 tests (>= 35 required, >= 5 per feature).
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple
import zlib

import pytest

from tests.e2e.helpers import (
    ENSEMBLE_PRESETS_EXPECTED,
    TRACK_ROLES_EXPECTED,
    UI_SPEC_CONSTANTS,
    UNTITLED_SCORE_TRUTH,
    VST3_USER_BUNDLE_PATH,
    SidecarServerHandle,
    VST3ProbeEnv,
    build_synthetic_midi_bytes,
    inspect_midi_bytes,
    validate_ui_geometry,
)

pytestmark = [pytest.mark.tier1, pytest.mark.r3]

IMAGE_ENSEMBLE_EXPECTED_INST_IDS: List[int] = [
    129,  # Erhu
    0,    # Acoustic Grand Piano
    73,   # Flute
    24,   # Classical Guitar
    130,  # Guzheng
    46,   # Orchestral Harp (Piano/Guzheng layer)
    40,   # Violin
    135,  # Violin 2
    41,   # Viola
    42,   # Cello
    33,   # Electric Bass (Finger)
    136,  # New Age Synth Counter/Arp
    128,  # Drum Kit (Ch 10)
]


def _assert_full_ui_geometry(ui_data: Dict[str, Any]) -> None:
    """Enforce complete 1120x720 4-zone, Zone-3 290/830 split, and Studio Dark color checks."""
    assert "zone3_split" in ui_data and bool(ui_data["zone3_split"]), (
        f"Missing or empty 'zone3_split' in UI probe payload: {list(ui_data.keys())}"
    )
    assert "colors" in ui_data and bool(ui_data["colors"]), (
        f"Missing or empty 'colors' in UI probe payload: {list(ui_data.keys())}"
    )
    split = ui_data["zone3_split"]
    left_w = split.get("track_header_width", split.get("left_width"))
    right_w = split.get("piano_roll_width", split.get("right_width"))
    assert left_w is not None and int(left_w) == 290, (
        f"Expected Zone 3 track_header_width/left_width == 290, got {left_w!r}"
    )
    assert right_w is not None and int(right_w) == 830, (
        f"Expected Zone 3 piano_roll_width/right_width == 830, got {right_w!r}"
    )
    assert int(left_w) + int(right_w) == 1120
    validate_ui_geometry(ui_data)


def _extract_zone_dims(zones: Any, zone_key: str, index: int) -> Tuple[int, int, Optional[int]]:
    """Return (width, height, optional_y) from either dict or list zone representations."""
    if isinstance(zones, dict):
        z = zones[zone_key]
        if isinstance(z, dict):
            w = int(z.get("width", z.get("w")))
            h = int(z.get("height", z.get("h")))
            y = int(z["y"]) if "y" in z and z["y"] is not None else None
            return w, h, y
        return int(z[0]), int(z[1]), (int(z[2]) if len(z) > 2 else None)
    if isinstance(zones, list):
        z = zones[index]
        w = int(z.get("width", z.get("w")))
        h = int(z.get("height", z.get("h")))
        y = int(z["y"]) if "y" in z and z["y"] is not None else None
        return w, h, y
    raise AssertionError(f"Unsupported zones container type: {type(zones).__name__}")


def _assert_valid_studio_dark_png(
    png_path: Path,
    expected_w: int = 1120,
    expected_h: int = 720,
) -> None:
    """Validate PNG signature, CRC, IHDR dimensions, and non-blank IDAT pixel diversity via stdlib."""
    assert png_path.is_file(), f"Expected rendered UI PNG at {png_path}"
    raw = png_path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "Rendered output does not start with PNG signature"

    pos = 8
    ihdr_wh: Optional[Tuple[int, int]] = None
    idat_chunks: List[bytes] = []
    saw_iend = False

    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        chunk_type = raw[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        assert data_end + 4 <= len(raw), f"Truncated PNG chunk {chunk_type!r}"
        chunk_data = raw[data_start:data_end]
        expected_crc = struct.unpack(">I", raw[data_end : data_end + 4])[0]
        actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        assert actual_crc == expected_crc, f"PNG CRC mismatch in chunk {chunk_type!r}"

        if chunk_type == b"IHDR":
            assert length == 13, f"Invalid IHDR length {length}"
            w, h, bit_depth, color_type = struct.unpack(">IIBB", chunk_data[:10])
            assert bit_depth in (8, 16) and color_type in (2, 4, 6), (
                f"Unexpected PNG bit_depth={bit_depth}, color_type={color_type}"
            )
            ihdr_wh = (w, h)
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            saw_iend = True
            break
        pos = data_end + 4

    assert ihdr_wh == (expected_w, expected_h), f"Expected PNG {expected_w}x{expected_h}, got {ihdr_wh}"
    assert idat_chunks and saw_iend, "PNG missing IDAT or IEND chunk"
    decompressed = zlib.decompress(b"".join(idat_chunks))
    assert len(decompressed) > expected_w * expected_h, "Decompressed PNG IDAT payload unexpectedly small"

    stride = max(1, len(decompressed) // 32768)
    sampled = decompressed[::stride]
    assert len(set(sampled)) > 6, "Rendered UI PNG appears blank or single-color"


def _run_json_probe(
    vst3_probe_env: VST3ProbeEnv,
    case_name: str,
    extra_args: Optional[List[str]] = None,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Run structured M3.2/M4 host probe case and parse required status='ok' JSON."""
    bundle = vst3_probe_env.require_bundle()
    args = ["--vst3", str(bundle), "--case", case_name, "--json"]
    if extra_args:
        args.extend(extra_args)
    proc = vst3_probe_env.run_probe(args=args, kind="juce_probe", timeout=timeout)
    assert proc.returncode == 0, (
        f"VST3 probe case {case_name!r} failed (exit={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    stripped = (proc.stdout or "").strip()
    assert stripped, f"VST3 probe case {case_name!r} produced empty stdout"
    try:
        data = json.loads(stripped)
    except ValueError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        assert start != -1 and end > start, (
            f"VST3 probe case {case_name!r} did not emit JSON:\n{stripped[:500]}"
        )
        data = json.loads(stripped[start : end + 1])
    assert isinstance(data, dict), f"Expected JSON object from {case_name!r}, got {type(data).__name__}"
    assert data.get("status") == "ok", f"Expected status=='ok' for case {case_name!r}, got {data!r}"
    return data


# ===========================================================================
# Feature #16: Windows JUCE C++ VST3 Bundle & Toolchain (6 tests)
# ===========================================================================


def test_f16_vst3_bundle_layout_and_pe_binary(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify compiled MidiMaster.vst3 bundle structure and valid Windows PE binary header."""
    bundle = vst3_probe_env.require_bundle()
    binary = bundle / "Contents" / "x86_64-win" / "MidiMaster.vst3"
    resources = bundle / "Contents" / "Resources"

    assert binary.is_file(), f"Expected x86_64-win VST3 binary at {binary}"
    assert binary.stat().st_size > 65536, f"VST3 binary suspiciously small: {binary.stat().st_size} bytes"
    with binary.open("rb") as fh:
        magic = fh.read(2)
    assert magic == b"MZ", f"Expected PE 'MZ' magic in {binary}, got {magic!r}"
    assert resources.is_dir(), f"Expected Contents/Resources directory at {resources}"


def test_f16_vst3_installed_in_user_vst3_directory() -> None:
    """Verify MidiMaster.vst3 is installed in user-writable %LOCALAPPDATA%\\Programs\\Common\\VST3."""
    assert VST3_USER_BUNDLE_PATH.exists(), (
        f"MidiMaster.vst3 not installed in user VST3 directory: {VST3_USER_BUNDLE_PATH}"
    )
    user_bin = VST3_USER_BUNDLE_PATH / "Contents" / "x86_64-win" / "MidiMaster.vst3"
    assert user_bin.is_file(), f"Missing x86_64-win binary in user VST3 install: {user_bin}"
    with user_bin.open("rb") as fh:
        assert fh.read(2) == b"MZ", f"Invalid PE header in {user_bin}"


def test_f16_vst3_moduleinfo_manifest_valid(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Contents/Resources/moduleinfo.json is non-empty valid JSON advertising MidiMaster."""
    bundle = vst3_probe_env.require_bundle()
    manifest_path = bundle / "Contents" / "Resources" / "moduleinfo.json"
    assert manifest_path.is_file(), f"Missing moduleinfo.json at {manifest_path}"
    raw = manifest_path.read_text(encoding="utf-8").strip()
    assert len(raw) > 0, f"moduleinfo.json is empty (0 bytes) at {manifest_path}"
    manifest = json.loads(raw)
    assert isinstance(manifest, dict)
    classes = manifest.get("Classes") or manifest.get("classes")
    assert isinstance(classes, list) and len(classes) >= 1, (
        f"Expected non-empty Classes list in moduleinfo.json: {manifest!r}"
    )
    assert "MidiMaster" in json.dumps(manifest), (
        f"Expected 'MidiMaster' plugin identity in moduleinfo.json: {manifest!r}"
    )


def test_f16_vst3_host_scan_metadata_and_bus_caps(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify headless JUCE VST3 host scans MidiMaster.vst3 metadata, synth role, and stereo bus."""
    bundle = vst3_probe_env.require_bundle()
    vst3_probe_env.require_host("juce_probe")
    proc = vst3_probe_env.run_probe(args=[str(bundle)], kind="juce_probe")
    assert proc.returncode == 0, (
        f"Vst3HostTest failed (exit={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    assert "MidiMaster" in proc.stdout
    assert "isInstrument=true" in proc.stdout
    assert "numOutputChannels=2" in proc.stdout
    assert "[PASS] Plugin metadata, parameters & MIDI/bus capabilities verified" in proc.stdout


def test_f16_vst3_tsf_runtime_smoke_via_host_probe(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify TinySoundFont (tsf.h) compiles, links, and passes null-input runtime smoke check."""
    bundle = vst3_probe_env.require_bundle()
    vst3_probe_env.require_host("juce_probe")
    proc = vst3_probe_env.run_probe(args=[str(bundle)], kind="juce_probe")
    assert proc.returncode == 0, f"Host probe failed:\n{proc.stdout}\n{proc.stderr}"
    assert "[PASS] tsf.h compile & null-input smoke check" in proc.stdout


def test_f16_vst3_validator_or_pluginval_compliance(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify VST3 specification compliance via Steinberg validator, pluginval, or internal suite."""
    bundle = vst3_probe_env.require_bundle()
    if vst3_probe_env.validator_binary is not None:
        proc = vst3_probe_env.run_probe(args=[str(bundle)], kind="validator", timeout=120.0)
        assert proc.returncode == 0, (
            f"Steinberg validator failed (exit={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    elif vst3_probe_env.pluginval_binary is not None:
        proc = vst3_probe_env.run_probe(
            args=["--validate", str(bundle), "--strictness-level", "5"],
            kind="pluginval",
            timeout=120.0,
        )
        assert proc.returncode == 0, (
            f"pluginval failed (exit={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    else:
        data = _run_json_probe(vst3_probe_env, "validator", timeout=120.0)
        assert data.get("passed") is True


# ===========================================================================
# Feature #17: Zone 1 - Top Header Bar (1120 x 56 px) (6 tests)
# ===========================================================================


def test_f17_zone1_geometry_and_studio_dark_render(
    vst3_probe_env: VST3ProbeEnv,
    tmp_path: Path,
) -> None:
    """Verify 1120x720 geometry, Zone 1 (1120x56 at y=0), and rendered Studio Dark PNG."""
    png_path = tmp_path / "ui_snapshot.png"
    res = vst3_probe_env.inspect_ui(args=["--json"], output_png=png_path)
    ui_data = res["data"]
    _assert_full_ui_geometry(ui_data)

    w, h, y = _extract_zone_dims(ui_data["zones"], "top_header", 0)
    assert (w, h) == (1120, 56)
    if y is not None:
        assert y == 0

    _assert_valid_studio_dark_png(png_path, expected_w=1120, expected_h=720)


def test_f17_ensemble_presets_populate_slots(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify all 4 Ensemble Presets are exposed and Image Ensemble 13-Track populates 13 slots."""
    base = vst3_probe_env.inspect_ui(args=["--json"])["data"]
    _assert_full_ui_geometry(base)
    assert base["zone1"]["presets"] == ENSEMBLE_PRESETS_EXPECTED

    img_res = vst3_probe_env.inspect_ui(
        args=["--json", "--select-preset", "Image Ensemble 13-Track"]
    )["data"]
    _assert_full_ui_geometry(img_res)
    assert img_res["zone1"]["selected_preset"] == "Image Ensemble 13-Track"

    slots = img_res["zone3"]["slots"]
    assert len(slots) == 13
    inst_ids = [int(s["inst_id"]) for s in slots]
    assert len(set(inst_ids)) == 13, f"Expected 13 distinct inst_ids, got {inst_ids}"
    assert set(inst_ids) == set(IMAGE_ENSEMBLE_EXPECTED_INST_IDS)

    drum_slots = [s for s in slots if int(s["inst_id"]) == 128]
    assert len(drum_slots) == 1
    assert int(drum_slots[0]["channel"]) == 10

    for preset_name in ENSEMBLE_PRESETS_EXPECTED[1:]:
        p_data = vst3_probe_env.inspect_ui(
            args=["--json", "--select-preset", preset_name]
        )["data"]
        assert p_data["zone1"]["selected_preset"] == preset_name
        assert len(p_data["zone3"]["slots"]) >= 1
        assert int(p_data["zone3"]["channel_collisions"]) == 0


def test_f17_mode_and_bars_controls(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Mode switcher (New Arrangement / FIM Infill) and Bars selector (4/8/16/32)."""
    base = vst3_probe_env.inspect_ui(args=["--json"])["data"]
    assert base["zone1"]["modes"] == UI_SPEC_CONSTANTS["modes"]
    assert [int(b) for b in base["zone1"]["bars_options"]] == UI_SPEC_CONSTANTS["bars_options"]

    for mode_name in ("FIM Infill", "New Arrangement"):
        for bars_val in (4, 8, 16, 32):
            ui_data = vst3_probe_env.inspect_ui(
                args=["--json", "--set-mode", mode_name, "--set-bars", str(bars_val)]
            )["data"]
            assert ui_data["zone1"]["active_mode"] == mode_name
            assert int(ui_data["zone1"]["active_bars"]) == bars_val
            assert int(ui_data["zone2"]["mask_span"]["total_bars"]) == bars_val


def test_f17_daw_sync_bpm_and_timesig_update(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify DAW Sync adopts host BPM/time-sig when enabled and isolates manual tempo when disabled."""
    synced = vst3_probe_env.inspect_ui(
        args=["--json", "--set-daw-sync", "1", "--host-bpm", "92.5", "--host-timesig", "3/4"]
    )["data"]
    assert synced["zone1"]["daw_sync"] is True
    assert float(synced["zone1"]["bpm"]) == pytest.approx(92.5, abs=0.05)
    assert synced["zone1"]["time_sig"] == "3/4"

    unsynced = vst3_probe_env.inspect_ui(
        args=["--json", "--set-daw-sync", "0", "--host-bpm", "150.0", "--host-timesig", "6/8"]
    )["data"]
    assert unsynced["zone1"]["daw_sync"] is False
    assert float(unsynced["zone1"]["bpm"]) != pytest.approx(150.0, abs=0.05)


def test_f17_audition_play_stop_and_fallback_synth_status(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Zone 1 Audition Play/Stop button presence, fallback synth readiness, and toggle."""
    base = vst3_probe_env.inspect_ui(args=["--json"])["data"]
    audition = base["zone1"]["audition"]
    assert audition["has_play_stop"] is True
    assert audition["fallback_synth_ready"] is True
    initial_playing = bool(audition["playing"])

    toggled = vst3_probe_env.inspect_ui(args=["--json", "--toggle-audition"])["data"]
    assert bool(toggled["zone1"]["audition"]["playing"]) is (not initial_playing)


def test_f17_drag_drop_midi_import_and_sidecar_status(
    vst3_probe_env: VST3ProbeEnv,
    sidecar_server: SidecarServerHandle,
    untitled_score_path: Path,
) -> None:
    """Verify Zone 1 MIDI drop import of Untitled_score.mid and live Sidecar status display."""
    ui_data = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--sidecar-url",
            sidecar_server.base_url,
            "--import-midi",
            str(untitled_score_path),
        ]
    )["data"]
    _assert_full_ui_geometry(ui_data)

    assert ui_data["zone1"]["import_drop_target"] is True
    status = ui_data["zone1"]["sidecar_status"]
    assert status["connected"] is True
    assert any(tok in str(status["backend"]).upper() for tok in ("CPU", "CUDA", "LOCAL SIDECAR", "SIDECAR"))
    assert float(ui_data["zone1"]["bpm"]) == pytest.approx(UNTITLED_SCORE_TRUTH["primary_bpm"], abs=0.1)
    assert ui_data["zone1"]["time_sig"] == "2/4"
    assert int(ui_data["zone2"]["mask_span"]["total_bars"]) == UNTITLED_SCORE_TRUTH["total_bars"]


# ===========================================================================
# Feature #18: Zone 2 - Chord & Mask Ruler (1120 x 68 px) (5 tests)
# ===========================================================================


def test_f18_zone2_geometry_and_ruler_alignment(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Zone 2 geometry (1120x68 at y=56) and Auto-Detect Chords control."""
    ui_data = vst3_probe_env.inspect_ui(args=["--json"])["data"]
    _assert_full_ui_geometry(ui_data)

    w, h, y = _extract_zone_dims(ui_data["zones"], "chord_mask_ruler", 1)
    assert (w, h) == (1120, 68)
    if y is not None:
        assert y == 56

    assert ui_data["zone2"]["has_auto_detect_button"] is True


def test_f18_bar_span_mask_selection(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Zone 2 interactive bar-span mask selection updates start/end bar bounds."""
    ui_data = vst3_probe_env.inspect_ui(
        args=["--json", "--set-bars", "16", "--set-mask-span", "5:8"]
    )["data"]
    _assert_full_ui_geometry(ui_data)

    span = ui_data["zone2"]["mask_span"]
    b_start = int(span["bar_start"])
    b_end = int(span["bar_end"])
    assert b_start <= b_end
    assert (b_end - b_start + 1) == 4
    assert 0 <= b_start <= 15 and 0 <= b_end <= 16


def test_f18_chord_conditioning_lane_basic_progression(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify manual chord lane parses standard 4-bar progression into CHORD_* tokens."""
    ui_data = vst3_probe_env.inspect_ui(
        args=["--json", "--set-bars", "4", "--set-chords", "Am7 | Fmaj7 | C | G"]
    )["data"]
    assert len(ui_data["zone2"]["chords"]) == 4
    assert ui_data["zone2"]["normalized_chords"] == [
        "CHORD_A_min7",
        "CHORD_F_maj7",
        "CHORD_C_maj",
        "CHORD_G_maj",
    ]


def test_f18_extended_and_slash_chord_normalization_in_ui(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify slash, extended, diminished, augmented, half-dim, sus2, and flat chords normalize."""
    ui_data = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--set-bars",
            "8",
            "--set-chords",
            "G/B | Dm9 | Bdim | Caug | Bm7b5 | Dsus2 | Bbmaj7 | Cadd9",
        ]
    )["data"]
    assert ui_data["zone2"]["normalized_chords"] == [
        "CHORD_G_maj",
        "CHORD_D_min7",
        "CHORD_B_min",
        "CHORD_C_maj",
        "CHORD_B_min7",
        "CHORD_D_sus",
        "CHORD_As_maj7",
        "CHORD_C_maj",
    ]


def test_f18_auto_detect_chords_from_imported_midi(
    vst3_probe_env: VST3ProbeEnv,
    sidecar_server: SidecarServerHandle,
    tmp_midi_dir: Path,
) -> None:
    """Verify Auto-Detect Chords identifies C, Am, F, G across 4 bars of imported MIDI."""
    bar_notes = [
        # Bar 0: C major (C4, E4, G4)
        (0, 0.0, 3.5, 60, 96), (0, 0.0, 3.5, 64, 96), (0, 0.0, 3.5, 67, 96),
        # Bar 1: A minor (A3, C4, E4)
        (1, 0.0, 3.5, 57, 96), (1, 0.0, 3.5, 60, 96), (1, 0.0, 3.5, 64, 96),
        # Bar 2: F major (F3, A3, C4)
        (2, 0.0, 3.5, 53, 96), (2, 0.0, 3.5, 57, 96), (2, 0.0, 3.5, 60, 96),
        # Bar 3: G major (G3, B3, D4)
        (3, 0.0, 3.5, 55, 96), (3, 0.0, 3.5, 59, 96), (3, 0.0, 3.5, 62, 96),
    ]
    mid_bytes = build_synthetic_midi_bytes(
        tracks_spec=[{"name": "Piano Chords", "channel": 1, "program": 0, "notes": bar_notes}],
        bpm=120.0,
        time_sig=(4, 4),
        bars=4,
    )
    mid_path = tmp_midi_dir / "chords_4bars.mid"
    mid_path.write_bytes(mid_bytes)

    ui_data = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--sidecar-url",
            sidecar_server.base_url,
            "--import-midi",
            str(mid_path),
            "--auto-detect-chords",
        ]
    )["data"]
    chords = ui_data["zone2"]["normalized_chords"]
    assert chords[:4] == ["CHORD_C_maj", "CHORD_A_min", "CHORD_F_maj", "CHORD_G_maj"]


# ===========================================================================
# Feature #19: Zone 3 - 7-Role Matrix & Piano Roll (1120 x 508 px) (7 tests)
# ===========================================================================


def test_f19_zone3_split_geometry_and_colors(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Zone 3 (1120x508 at y=124), 290/830 split, and Studio Dark hex tokens."""
    ui_data = vst3_probe_env.inspect_ui(args=["--json"])["data"]
    _assert_full_ui_geometry(ui_data)

    w, h, y = _extract_zone_dims(ui_data["zones"], "arrangement_matrix_and_roll", 2)
    assert (w, h) == (1120, 508)
    if y is not None:
        assert y == 124

    colors = ui_data["colors"]
    serialized = json.dumps(colors).upper()
    assert "#2DD4BF" in serialized
    assert "#F59E0B" in serialized
    assert "#A78BFA" in serialized


def test_f19_seven_track_roles_and_subtrack_expansion(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify exact 7 track roles and '+' sub-track expansion adding an ACCOMPANIMENT slot."""
    base = vst3_probe_env.inspect_ui(args=["--json"])["data"]
    _assert_full_ui_geometry(base)
    assert base["zone3"]["roles"] == TRACK_ROLES_EXPECTED
    initial_count = len(base["zone3"]["slots"])
    assert all(bool(s.get("has_expand_button")) for s in base["zone3"]["slots"])

    expanded = vst3_probe_env.inspect_ui(
        args=["--json", "--add-subtrack", "ACCOMPANIMENT"]
    )["data"]
    slots = expanded["zone3"]["slots"]
    assert len(slots) == initial_count + 1
    new_slot = slots[-1]
    assert new_slot["role"] == "ACCOMPANIMENT"
    assert 1 <= int(new_slot["channel"]) <= 16
    assert int(new_slot["channel"]) != 10
    assert int(expanded["zone3"]["channel_collisions"]) == 0


def test_f19_140_instrument_catalog_and_filter(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify 140-instrument catalog (0..139) and interactive filter query matching Guzheng."""
    catalog = vst3_probe_env.inspect_ui(args=["--json", "--list-instruments"])["data"]
    assert int(catalog["zone3"]["instrument_count"]) == UI_SPEC_CONSTANTS["instrument_count"]
    instruments = catalog["zone3"]["instruments"]
    assert len(instruments) == 140

    by_id = {int(item["id"]): str(item["name"]) for item in instruments}
    assert by_id[0] == "Acoustic Grand Piano"
    assert by_id[128] == "Drum Kit"
    assert by_id[129] == "Erhu"
    assert by_id[130] == "Guzheng"
    assert by_id[135] == "Violin 2"
    assert by_id[136] == "New Age Synth Counter/Arp"
    assert by_id[139] == "Suona"

    filtered = vst3_probe_env.inspect_ui(
        args=["--json", "--filter-instruments", "Guzheng"]
    )["data"]
    filtered_ids = {int(item["id"]) for item in filtered["zone3"]["instruments"]}
    assert 130 in filtered_ids
    assert 0 not in filtered_ids


def test_f19_three_state_track_toggle_lock_infill_mute(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify 3-state track toggle (LOCK / INFILL / MUTE) updates slot state cleanly."""
    for state_name in UI_SPEC_CONSTANTS["track_states"]:
        ui_data = vst3_probe_env.inspect_ui(
            args=["--json", "--set-slot", "0", "--set-state", state_name]
        )["data"]
        slot0 = ui_data["zone3"]["slots"][0]
        assert slot0["state"] == state_name


def test_f19_explicit_16_channel_routing_and_drum_ch10(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify duplicate inst_id slots keep distinct channels and Drum Kit routes to Ch 10."""
    ui_data = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--select-preset",
            "Chinese Folk Quintet",
            "--set-slot",
            "0",
            "--set-inst",
            "0",
            "--set-channel",
            "1",
            "--add-subtrack",
            "ACCOMPANIMENT",
            "--set-slot",
            "1",
            "--set-inst",
            "0",
            "--set-channel",
            "2",
        ]
    )["data"]
    slots = ui_data["zone3"]["slots"]
    assert int(slots[0]["inst_id"]) == 0 and int(slots[0]["channel"]) == 1
    assert int(slots[1]["inst_id"]) == 0 and int(slots[1]["channel"]) == 2
    assert int(slots[0]["slot_idx"]) != int(slots[1]["slot_idx"])
    assert int(ui_data["zone3"]["channel_collisions"]) == 0

    drum_slots = [s for s in slots if s.get("is_drum") or int(s["inst_id"]) == 128]
    for ds in drum_slots:
        assert int(ds["channel"]) == 10


def test_f19_piano_roll_note_bend_sustain_and_fim_mask_overlays(
    vst3_probe_env: VST3ProbeEnv,
    tmp_midi_dir: Path,
) -> None:
    """Verify Piano Roll renders notes, purple pitch bend & CC64 sustain overlays, and dashed FIM mask."""
    mid_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {
                "name": "Erhu Expressive",
                "channel": 1,
                "program": 110,
                "pitch_bends": [(0, -8192), (240, 0), (480, 8191)],
                "cc64": [(0, 127), (960, 0)],
            }
        ],
        bpm=120.0,
        time_sig=(4, 4),
        bars=4,
    )
    mid_path = tmp_midi_dir / "expressive_erhu.mid"
    mid_path.write_bytes(mid_bytes)

    ui_data = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--import-midi",
            str(mid_path),
            "--set-mode",
            "FIM Infill",
            "--set-slot",
            "0",
            "--set-state",
            "INFILL",
            "--set-mask-span",
            "2:4",
        ]
    )["data"]
    _assert_full_ui_geometry(ui_data)

    roll = ui_data["zone3"]["piano_roll"]
    assert roll["has_pitch_bend_overlay"] is True
    assert roll["has_sustain_lane"] is True
    assert roll["fim_mask_dashed"] is True
    assert int(roll["rendered_note_rects"]) > 0
    assert int(roll["rendered_bend_points"]) >= 3
    assert int(roll["rendered_sustain_events"]) >= 2
    assert str(roll["expression_color"]).upper() == "#A78BFA"


def test_f19_per_track_regen_button_triggers_single_slot_fim(
    vst3_probe_env: VST3ProbeEnv,
    sidecar_server: SidecarServerHandle,
    tmp_midi_dir: Path,
) -> None:
    """Verify per-track Regen infills target INFILL slot without modifying LOCK slot."""
    mid_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Piano Lock", "channel": 1, "program": 0, "pitches": [60, 64, 67, 72]},
            {"name": "Erhu Regen", "channel": 2, "program": 110, "pitches": [74, 76, 79, 81]},
        ],
        bpm=120.0,
        time_sig=(4, 4),
        bars=4,
    )
    mid_path = tmp_midi_dir / "two_track_regen.mid"
    mid_path.write_bytes(mid_bytes)

    before = vst3_probe_env.inspect_ui(
        args=["--json", "--import-midi", str(mid_path)]
    )["data"]
    assert all(bool(s.get("has_regen_button")) for s in before["zone3"]["slots"])
    lock_notes_before = int(before["zone3"]["slots"][0]["note_count"])

    after = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--sidecar-url",
            sidecar_server.base_url,
            "--import-midi",
            str(mid_path),
            "--set-slot",
            "0",
            "--set-state",
            "LOCK",
            "--set-slot",
            "1",
            "--set-state",
            "INFILL",
            "--regen-slot",
            "1",
        ]
    )["data"]
    assert int(after["zone3"]["slots"][0]["note_count"]) == lock_notes_before
    assert int(after["zone3"]["slots"][1]["note_count"]) > 0


# ===========================================================================
# Feature #20: Zone 4 - Expression, Sampling & Export Dock (1120 x 88 px) (6 tests)
# ===========================================================================


def test_f20_zone4_geometry_and_controls_present(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Zone 4 geometry (1120x88 at y=632) and all expression/export controls."""
    ui_data = vst3_probe_env.inspect_ui(args=["--json"])["data"]
    _assert_full_ui_geometry(ui_data)

    w, h, y = _extract_zone_dims(ui_data["zones"], "bottom_dock", 3)
    assert (w, h) == (1120, 88)
    if y is not None:
        assert y == 632

    z4 = ui_data["zone4"]
    assert "creativity" in z4
    assert "note_density" in z4
    assert "expression_depth" in z4
    assert "generate_button" in z4
    assert "export" in z4
    assert "full_arrangement_enabled" in z4["export"]
    assert "active_track_enabled" in z4["export"]


def test_f20_sampling_and_expression_sliders_update(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Zone 4 Creativity, Note Density, and Expression Depth controls update accurately."""
    ui_data = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--set-creativity",
            "0.82",
            "--set-density",
            "HIGH",
            "--set-expression",
            "0.90",
        ]
    )["data"]
    z4 = ui_data["zone4"]
    assert float(z4["creativity"]) == pytest.approx(0.82, abs=0.02)
    assert str(z4["note_density"]["label"]).upper() == "HIGH"
    assert float(z4["expression_depth"]) == pytest.approx(0.90, abs=0.02)


def test_f20_export_full_arrangement_multichannel_mid(
    vst3_probe_env: VST3ProbeEnv,
    tmp_midi_dir: Path,
) -> None:
    """Verify Drag Full Arrangement exports valid Type-1 .mid preserving Ch 1, 2, 10 and CCs."""
    in_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {
                "name": "Piano A",
                "channel": 1,
                "program": 0,
                "cc64": [(0, 127), (960, 0)],
            },
            {
                "name": "Piano B",
                "channel": 2,
                "program": 0,
                "pitch_bends": [(0, -4096), (480, 4096)],
            },
            {"name": "Drum Kit", "is_drum": True, "program": 0},
        ],
        bpm=112.0,
        time_sig=(4, 4),
        bars=4,
    )
    in_path = tmp_midi_dir / "multi_in.mid"
    out_path = tmp_midi_dir / "full_out.mid"
    in_path.write_bytes(in_bytes)

    ui_data = vst3_probe_env.inspect_ui(
        args=["--json", "--import-midi", str(in_path), "--export-full", str(out_path)]
    )["data"]
    assert ui_data["zone4"]["export"]["full_arrangement_enabled"] is True
    assert out_path.is_file() and out_path.stat().st_size > 0

    info = inspect_midi_bytes(out_path.read_bytes())
    assert info["smf_type"] == 1
    assert info["total_notes"] > 0
    assert info["note_channel_collisions"] == 0
    assert info["has_ch10_drums"] is True
    assert set(info["note_channels_used"]) == {1, 2, 10}
    assert info["total_cc64"] >= 2
    assert info["total_pitch_bends"] >= 2


def test_f20_export_active_track_single_slot_mid(
    vst3_probe_env: VST3ProbeEnv,
    tmp_midi_dir: Path,
) -> None:
    """Verify Drag Active Track exports only the selected active slot's channel and notes."""
    in_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Piano", "channel": 1, "program": 0},
            {"name": "Erhu", "channel": 3, "program": 110},
        ],
        bpm=98.0,
        time_sig=(3, 4),
        bars=4,
    )
    in_path = tmp_midi_dir / "two_tracks.mid"
    out_path = tmp_midi_dir / "active_erhu.mid"
    in_path.write_bytes(in_bytes)

    vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--import-midi",
            str(in_path),
            "--active-slot",
            "1",
            "--export-active",
            str(out_path),
        ]
    )
    assert out_path.is_file()
    info = inspect_midi_bytes(out_path.read_bytes())
    assert info["note_channels_used"] == [3]
    assert info["total_notes"] > 0
    assert info["primary_bpm"] == pytest.approx(98.0, abs=0.5)
    assert info["primary_time_sig"] == (3, 4)


def test_f20_generate_button_progress_and_throughput_with_sidecar(
    vst3_probe_env: VST3ProbeEnv,
    sidecar_server: SidecarServerHandle,
) -> None:
    """Verify GENERATE / INFILL streams completion, tok/s > 0, and populates Piano Roll notes."""
    ui_data = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--sidecar-url",
            sidecar_server.base_url,
            "--select-preset",
            "Chinese Folk Quintet",
            "--set-bars",
            "4",
            "--generate",
        ],
        timeout=90.0,
    )["data"]
    gen_btn = ui_data["zone4"]["generate_button"]
    assert float(gen_btn["progress"]) == pytest.approx(1.0, abs=0.05)
    assert float(gen_btn["tokens_per_sec"]) > 0.0
    assert int(ui_data["zone3"]["piano_roll"]["rendered_note_rects"]) > 0


def test_f20_untitled_score_import_and_full_export_roundtrip(
    vst3_probe_env: VST3ProbeEnv,
    untitled_score_path: Path,
    tmp_midi_dir: Path,
) -> None:
    """Verify Untitled_score.mid import -> full export preserves 12 non-empty tracks without collisions."""
    out_path = tmp_midi_dir / "untitled_roundtrip.mid"
    vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--import-midi",
            str(untitled_score_path),
            "--export-full",
            str(out_path),
        ]
    )
    assert out_path.is_file()
    info = inspect_midi_bytes(out_path.read_bytes())
    assert info["non_empty_track_count"] == UNTITLED_SCORE_TRUTH["non_empty_track_count"]
    assert info["note_channel_collisions"] == 0
    assert info["primary_bpm"] == pytest.approx(UNTITLED_SCORE_TRUTH["primary_bpm"], abs=0.1)
    assert info["primary_time_sig"] == UNTITLED_SCORE_TRUTH["primary_time_sig"]
    assert info["total_bars"] == UNTITLED_SCORE_TRUTH["total_bars"]


# ===========================================================================
# Feature #21: Thread-Safe Audio/MIDI Engine & .sf2 Audition (6 tests)
# ===========================================================================


def test_f21_multiblock_process_block_finite_audio_and_midi(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify baseline multi-block processBlock runs cleanly with MIDI events and finite audio."""
    bundle = vst3_probe_env.require_bundle()
    vst3_probe_env.require_host("juce_probe")
    proc = vst3_probe_env.run_probe(args=[str(bundle)], kind="juce_probe")
    assert proc.returncode == 0, f"Host probe failed:\n{proc.stdout}\n{proc.stderr}"
    assert "[PASS] Multi-block processBlock with MIDI executed cleanly" in proc.stdout


def test_f21_audio_playhead_bpm_and_timesig_sync(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify AudioPlayHead mock updates processor host BPM, time signature, and play state."""
    data = _run_json_probe(
        vst3_probe_env,
        "playhead-sync",
        extra_args=["--bpm", "80", "--time-sig", "2/4", "--playing", "1"],
    )
    assert float(data["host_bpm"]) == pytest.approx(80.0, abs=0.01)
    assert int(data["time_sig_num"]) == 2
    assert int(data["time_sig_den"]) == 4
    assert data["is_playing"] is True


def test_f21_lockfree_midi_transfer_worker_to_process_block(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify off-audio-thread compilation swaps lock-free into processBlock with 0 allocs/locks."""
    data = _run_json_probe(vst3_probe_env, "lockfree-midi-transfer")
    assert int(data["emitted_note_count"]) > 0
    channels = [int(ch) for ch in data["channels_seen"]]
    assert len(channels) > 0 and set(channels).issubset(set(range(1, 17)))
    assert int(data["audio_thread_allocations"]) == 0
    assert int(data["audio_thread_locks"]) == 0


def test_f21_fallback_audition_synth_produces_audible_stereo_output(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify built-in fallback audition synth renders non-silent finite stereo audio."""
    data = _run_json_probe(vst3_probe_env, "audition-fallback")
    assert int(data["non_finite_samples"]) == 0
    assert float(data["rms_left"]) > 1e-4
    assert float(data["rms_right"]) > 1e-4
    assert float(data["peak"]) <= 1.0


def test_f21_sf2_audition_load_and_render(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify TinySoundFont (.sf2) audition engine initializes and renders finite audio."""
    data = _run_json_probe(vst3_probe_env, "sf2-audition")
    assert data["sf2_engine_ready"] is True
    assert int(data["non_finite_samples"]) == 0
    assert float(data["peak"]) > 1e-4


def test_f21_process_block_latency_bounded_during_background_swap(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify processBlock execution latency stays well under 512@44.1kHz budget (11.6ms)."""
    data = _run_json_probe(
        vst3_probe_env,
        "worker-nonblocking",
        extra_args=["--sample-rate", "44100", "--block-size", "512"],
    )
    assert float(data["max_block_ms"]) < 11.6
    assert int(data["non_finite_samples"]) == 0


# ===========================================================================
# Feature #22: Plugin Parameter & State Persistence (6 tests)
# ===========================================================================


def test_f22_creativity_state_roundtrip_same_and_fresh_instance(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify baseline APVTS Creativity parameter state round-trip on same and fresh instance."""
    bundle = vst3_probe_env.require_bundle()
    vst3_probe_env.require_host("juce_probe")
    proc = vst3_probe_env.run_probe(args=[str(bundle)], kind="juce_probe")
    assert proc.returncode == 0, f"Host probe failed:\n{proc.stdout}\n{proc.stderr}"
    assert "[PASS] State persistence round-trip verified (same + fresh instance)" in proc.stdout


def test_f22_all_six_apvts_parameters_roundtrip_fresh_instance(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify all 6 APVTS parameters persist across getStateInformation/setStateInformation."""
    data = _run_json_probe(vst3_probe_env, "state-all-params")
    restored = data["restored"]
    assert float(restored["creativity"]) == pytest.approx(0.91, abs=0.02)
    assert float(restored["noteDensity"]) == pytest.approx(0.22, abs=0.02)
    assert float(restored["expressionDepth"]) == pytest.approx(0.88, abs=0.02)
    assert restored["dawSync"] is False
    assert str(restored["bars"]) == "32"
    assert restored["mode"] == "FIM Infill"


def test_f22_arrangement_slots_channels_and_states_roundtrip(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify ArrangementModel slots (duplicate inst_id, Ch 10 drum, LOCK/INFILL/MUTE) persist."""
    data = _run_json_probe(vst3_probe_env, "state-arrangement")
    assert data["expected_slots"] == data["restored_slots"]
    restored = data["restored_slots"]
    assert len(restored) >= 3
    channels = [int(s["channel"]) for s in restored]
    assert len(set(channels)) == len(channels)


def test_f22_chord_track_and_mask_span_roundtrip(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify forced chord track array and [maskBarStart, maskBarEnd] persist in plugin state."""
    data = _run_json_probe(vst3_probe_env, "state-chords-mask")
    assert data["restored_chords"] == ["Am7", "Fmaj7", "C", "G/B"]
    assert int(data["restored_mask_start"]) == 2
    assert int(data["restored_mask_end"]) == 5


def test_f22_state_blob_non_empty_and_idempotent_reserialization(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify repeated getStateInformation -> setStateInformation -> getStateInformation is lossless."""
    data = _run_json_probe(vst3_probe_env, "state-idempotent")
    assert int(data["blob_bytes_1"]) > 0
    assert int(data["blob_bytes_2"]) > 0
    assert data["params_match"] is True


def test_f22_apvts_default_values_match_spec(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify fresh MidiMaster plugin instance exposes expected APVTS defaults."""
    data = _run_json_probe(vst3_probe_env, "params-defaults")
    defaults = data["defaults"]
    assert float(defaults["creativity"]) == pytest.approx(0.55, abs=0.02)
    assert float(defaults["noteDensity"]) == pytest.approx(0.50, abs=0.02)
    assert float(defaults["expressionDepth"]) == pytest.approx(0.70, abs=0.02)
    assert defaults["dawSync"] is True
    assert str(defaults["bars"]) == "8"
    assert defaults["mode"] == "New Arrangement"
