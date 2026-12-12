"""Tier 2 (Boundary & Corner Cases) opaque-box E2E tests for Requirement Area 3 (Features #16-#22).

Covers:
  - Feature #16: Windows JUCE C++ VST3 Bundle & Toolchain (6 tests)
  - Feature #17: Zone 1 - Top Header Bar 1120x56 px (6 tests)
  - Feature #18: Zone 2 - Chord & Mask Ruler 1120x68 px (6 tests)
  - Feature #19: Zone 3 - 7-Role Matrix & Piano Roll 1120x508 px (7 tests)
  - Feature #20: Zone 4 - Expression, Sampling & Export Dock 1120x88 px (6 tests)
  - Feature #21: Thread-Safe Audio/MIDI Engine & .sf2 Audition (6 tests)
  - Feature #22: Plugin Parameter & State Persistence (6 tests)

Total: 43 Tier 2 tests (>= 35 required, >= 5 per feature).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import pytest

from tests.e2e.helpers import (
    ENSEMBLE_PRESETS_EXPECTED,
    REPO_ROOT,
    UI_SPEC_CONSTANTS,
    UNTITLED_SCORE_TRUTH,
    SidecarServerHandle,
    VST3ProbeEnv,
    build_synthetic_midi_bytes,
    find_free_port,
    inspect_midi_bytes,
    validate_ui_geometry,
)

pytestmark = [pytest.mark.tier2, pytest.mark.r3]

_WINDOWS_CRASH_CODES = {
    3221225477,   # 0xC0000005 unsigned
    -1073741819,  # 0xC0000005 signed
    3221225725,   # 0xC00000FD stack overflow unsigned
    -1073741571,  # 0xC00000FD stack overflow signed
}


def _assert_not_crashed(proc: subprocess.CompletedProcess[str], context: str) -> None:
    """Assert subprocess exited cleanly (no negative signal or Windows access violation)."""
    assert proc.returncode >= 0 and proc.returncode not in _WINDOWS_CRASH_CODES, (
        f"{context} crashed with returncode={proc.returncode}:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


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


def _try_parse_json(stdout_text: str) -> Optional[Dict[str, Any]]:
    stripped = (stdout_text or "").strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(stripped[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                return None
    return None


def _require_genuine_ui_probe(vst3_probe_env: VST3ProbeEnv) -> Path:
    """Guard against find_vst3_host_binary('ui_probe') falling back to Vst3HostTest.exe.

    Verifies the discovered UI probe binary actually supports '--json' and emits valid
    1120x720 4-zone Studio Dark geometry before running negative CLI boundary tests.
    """
    ui_bin = vst3_probe_env.require_ui_probe()
    baseline = vst3_probe_env.inspect_ui(args=["--json"])
    _assert_full_ui_geometry(baseline["data"])
    return ui_bin


def _run_ui_cli_raw(
    vst3_probe_env: VST3ProbeEnv,
    ui_args: List[str],
    timeout: float = 30.0,
) -> Tuple[subprocess.CompletedProcess[str], Optional[Dict[str, Any]]]:
    """Execute a genuine UI probe CLI command, returning (proc, optional_parsed_json)."""
    ui_bin = _require_genuine_ui_probe(vst3_probe_env)
    proc = subprocess.run(
        [str(ui_bin), *ui_args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    _assert_not_crashed(proc, f"UI probe CLI {ui_args!r}")
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert "Usage: Vst3HostTest" not in combined, (
        f"UI probe accidentally resolved to Vst3HostTest.exe fallback: {ui_bin}"
    )
    assert "VST3 path does not exist" not in combined, (
        f"UI probe accidentally resolved to Vst3HostTest.exe fallback: {ui_bin}"
    )
    parsed = _try_parse_json(proc.stdout)
    return proc, parsed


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
    _assert_not_crashed(proc, f"VST3 probe case {case_name!r}")
    assert proc.returncode == 0, (
        f"VST3 probe case {case_name!r} failed (exit={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    data = _try_parse_json(proc.stdout)
    assert data is not None, (
        f"VST3 probe case {case_name!r} did not emit JSON object:\n{(proc.stdout or '')[:500]}"
    )
    assert data.get("status") == "ok", f"Expected status=='ok' for case {case_name!r}, got {data!r}"
    return data


# ===========================================================================
# Feature #16: Windows JUCE C++ VST3 Bundle & Toolchain (6 tests)
# ===========================================================================


def test_f16_t2_missing_vst3_path_returns_nonzero(
    vst3_probe_env: VST3ProbeEnv,
    tmp_path: Path,
) -> None:
    """Verify host probe rejects non-existent .vst3 path cleanly with exit code 1."""
    host = vst3_probe_env.require_host("juce_probe")
    missing = tmp_path / "DoesNotExist.vst3"
    proc = subprocess.run(
        [str(host), str(missing)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        check=False,
    )
    _assert_not_crashed(proc, "Missing VST3 probe")
    assert proc.returncode == 1
    assert "does not exist" in (proc.stdout + proc.stderr).lower()


def test_f16_t2_corrupt_vst3_binary_rejected_cleanly(
    vst3_probe_env: VST3ProbeEnv,
    tmp_path: Path,
) -> None:
    """Verify host probe rejects a corrupt non-PE .vst3 DLL without crashing."""
    host = vst3_probe_env.require_host("juce_probe")
    corrupt_bundle = tmp_path / "Corrupt.vst3"
    bad_bin = corrupt_bundle / "Contents" / "x86_64-win" / "MidiMaster.vst3"
    bad_bin.parent.mkdir(parents=True, exist_ok=True)
    bad_bin.write_bytes(b"NOT_A_VALID_PE_DLL" * 16)

    proc = subprocess.run(
        [str(host), str(corrupt_bundle)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        check=False,
    )
    _assert_not_crashed(proc, "Corrupt VST3 binary probe")
    assert proc.returncode == 1
    assert (proc.stdout + proc.stderr).strip() != ""


def test_f16_t2_empty_directory_vst3_rejected_cleanly(
    vst3_probe_env: VST3ProbeEnv,
    tmp_path: Path,
) -> None:
    """Verify host probe rejects an empty directory pretending to be a .vst3 bundle."""
    host = vst3_probe_env.require_host("juce_probe")
    empty_vst3 = tmp_path / "Empty.vst3"
    empty_vst3.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        [str(host), str(empty_vst3)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        check=False,
    )
    _assert_not_crashed(proc, "Empty VST3 directory probe")
    assert proc.returncode == 1
    assert "No VST3 plugin types found" in (proc.stdout + proc.stderr)


def test_f16_t2_host_probe_no_args_returns_usage_nonzero(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify host probe invoked with zero arguments returns exit code 2 and Usage text."""
    host = vst3_probe_env.require_host("juce_probe")
    proc = subprocess.run(
        [str(host)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        check=False,
    )
    _assert_not_crashed(proc, "Host probe no-args")
    assert proc.returncode == 2
    assert "Usage:" in (proc.stdout + proc.stderr)


def test_f16_t2_pe_coff_machine_is_x86_64(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify MidiMaster.vst3 PE/COFF header targets x86_64 (AMD64, 0x8664)."""
    bundle = vst3_probe_env.require_bundle()
    binary = bundle / "Contents" / "x86_64-win" / "MidiMaster.vst3"
    raw = binary.read_bytes()
    assert len(raw) >= 0x40
    assert raw[:2] == b"MZ"
    e_lfanew = struct.unpack_from("<I", raw, 0x3C)[0]
    assert e_lfanew + 6 <= len(raw), f"Invalid PE e_lfanew offset {e_lfanew}"
    assert raw[e_lfanew : e_lfanew + 4] == b"PE\x00\x00"
    coff_machine = struct.unpack_from("<H", raw, e_lfanew + 4)[0]
    assert coff_machine == 0x8664, f"Expected x86_64 COFF Machine 0x8664, got {hex(coff_machine)}"


def test_f16_t2_repeated_sequential_probe_invocations_stable(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify 3 sequential host probe runs against MidiMaster.vst3 stay deterministic and clean."""
    bundle = vst3_probe_env.require_bundle()
    vst3_probe_env.require_host("juce_probe")
    for idx in range(3):
        proc = vst3_probe_env.run_probe(args=[str(bundle)], kind="juce_probe")
        _assert_not_crashed(proc, f"Sequential probe run #{idx + 1}")
        assert proc.returncode == 0, f"Run #{idx + 1} failed:\n{proc.stdout}\n{proc.stderr}"
        assert "MidiMaster" in proc.stdout
        assert "[PASS] State persistence round-trip verified" in proc.stdout


# ===========================================================================
# Feature #17: Zone 1 - Top Header Bar (1120 x 56 px) (6 tests)
# ===========================================================================


def test_f17_bva_invalid_preset_name_rejected_or_preserved(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify unknown Ensemble Preset name is rejected or preserves a valid preset cleanly."""
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--select-preset", "NonExistentPreset_XYZ"],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        _assert_full_ui_geometry(data)
        assert data["zone1"]["selected_preset"] in ENSEMBLE_PRESETS_EXPECTED
        assert data.get("error") or data.get("warning") or data["zone1"].get("error")


def test_f17_bva_out_of_range_bars_clamped_or_rejected(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify out-of-range --set-bars values (0, -4, 999) are rejected or safely clamped."""
    for bad_bars in ("0", "-4", "999"):
        proc, data = _run_ui_cli_raw(
            vst3_probe_env,
            ["--json", "--set-bars", bad_bars],
        )
        if proc.returncode != 0:
            assert (proc.stdout + proc.stderr).strip() != ""
        else:
            assert data is not None
            _assert_full_ui_geometry(data)
            active_bars = int(data["zone1"]["active_bars"])
            assert 1 <= active_bars <= 128, f"Unclamped active_bars={active_bars} for {bad_bars}"


def test_f17_bva_extreme_daw_bpm_and_weird_timesig(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify boundary DAW BPMs (20, 300), odd meters (7/8, 12/8), and negative BPM handling."""
    for bpm_val, ts_str in (("20.0", "7/8"), ("300.0", "12/8")):
        ui_data = vst3_probe_env.inspect_ui(
            args=[
                "--json",
                "--set-daw-sync",
                "1",
                "--host-bpm",
                bpm_val,
                "--host-timesig",
                ts_str,
            ]
        )["data"]
        _assert_full_ui_geometry(ui_data)
        assert 20.0 <= float(ui_data["zone1"]["bpm"]) <= 300.0
        assert ui_data["zone1"]["time_sig"] == ts_str

    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--set-daw-sync", "1", "--host-bpm", "-10.0"],
    )
    if proc.returncode == 0:
        assert data is not None
        _assert_full_ui_geometry(data)
        assert float(data["zone1"]["bpm"]) > 0.0


def test_f17_bva_disconnected_sidecar_warning_no_freeze(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify unreachable sidecar URL reports disconnected status quickly without hanging UI."""
    dead_port = find_free_port()
    dead_url = f"http://127.0.0.1:{dead_port}"
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--sidecar-url", dead_url],
        timeout=15.0,
    )
    if proc.returncode == 0:
        assert data is not None
        _assert_full_ui_geometry(data)
        assert data["zone1"]["sidecar_status"]["connected"] is False


def test_f17_bva_corrupt_and_empty_midi_import_rejected(
    vst3_probe_env: VST3ProbeEnv,
    tmp_midi_dir: Path,
) -> None:
    """Verify corrupt and 0-byte .mid drops are rejected cleanly without crashing UI."""
    corrupt_path = tmp_midi_dir / "corrupt.mid"
    corrupt_path.write_bytes(b"NOT_A_MIDI_FILE_HEADER")
    empty_path = tmp_midi_dir / "empty.mid"
    empty_path.write_bytes(b"")

    for bad_file in (corrupt_path, empty_path):
        proc, data = _run_ui_cli_raw(
            vst3_probe_env,
            ["--json", "--import-midi", str(bad_file)],
        )
        if proc.returncode != 0:
            assert (proc.stdout + proc.stderr).strip() != ""
        else:
            assert data is not None
            assert data.get("error") or data["zone1"].get("import_error")


def test_f17_bva_non_midi_extension_drop_rejected(
    vst3_probe_env: VST3ProbeEnv,
    tmp_path: Path,
) -> None:
    """Verify non-.mid files (.txt / .wav) dropped onto Zone 1 are rejected cleanly."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("C4 D4 E4 F4", encoding="utf-8")
    wav_file = tmp_path / "audio.wav"
    wav_file.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    for non_mid in (txt_file, wav_file):
        proc, data = _run_ui_cli_raw(
            vst3_probe_env,
            ["--json", "--import-midi", str(non_mid)],
        )
        if proc.returncode != 0:
            assert (proc.stdout + proc.stderr).strip() != ""
        else:
            assert data is not None
            assert data.get("error") or data["zone1"].get("import_error")


# ===========================================================================
# Feature #18: Zone 2 - Chord & Mask Ruler (1120 x 68 px) (6 tests)
# ===========================================================================


def test_f18_bva_inverted_bar_span_clamped_or_rejected(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify inverted bar span (7:2) is rejected or normalized so bar_start <= bar_end."""
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--set-bars", "8", "--set-mask-span", "7:2"],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        _assert_full_ui_geometry(data)
        span = data["zone2"]["mask_span"]
        assert int(span["bar_start"]) <= int(span["bar_end"])


def test_f18_bva_out_of_bounds_bar_span_clamped(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify out-of-bounds mask spans (0:999, -5:3) clamp safely within total_bars."""
    for bad_span in ("0:999", "-5:3"):
        proc, data = _run_ui_cli_raw(
            vst3_probe_env,
            ["--json", "--set-bars", "8", "--set-mask-span", bad_span],
        )
        if proc.returncode != 0:
            assert (proc.stdout + proc.stderr).strip() != ""
        else:
            assert data is not None
            _assert_full_ui_geometry(data)
            span = data["zone2"]["mask_span"]
            b_start = int(span["bar_start"])
            b_end = int(span["bar_end"])
            assert 0 <= b_start <= b_end <= 8


def test_f18_bva_single_bar_mask_span(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify minimal 1-bar span (4:4) and full-length span (1:8) stay within bounds."""
    single = vst3_probe_env.inspect_ui(
        args=["--json", "--set-bars", "8", "--set-mask-span", "4:4"]
    )["data"]
    _assert_full_ui_geometry(single)
    s_span = single["zone2"]["mask_span"]
    assert int(s_span["bar_start"]) == int(s_span["bar_end"])

    full = vst3_probe_env.inspect_ui(
        args=["--json", "--set-bars", "8", "--set-mask-span", "1:8"]
    )["data"]
    _assert_full_ui_geometry(full)
    f_span = full["zone2"]["mask_span"]
    assert 0 <= int(f_span["bar_start"]) <= int(f_span["bar_end"]) <= 8


def test_f18_bva_short_or_long_chord_string_handling(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify chord lane pads/cycles short strings and truncates long strings to active_bars."""
    short_data = vst3_probe_env.inspect_ui(
        args=["--json", "--set-bars", "8", "--set-chords", "Am7 | Fmaj7"]
    )["data"]
    _assert_full_ui_geometry(short_data)
    assert len(short_data["zone2"]["chords"]) == 8
    assert len(short_data["zone2"]["normalized_chords"]) == 8

    long_chords = " | ".join(["C", "G", "Am", "F"] * 3)
    long_data = vst3_probe_env.inspect_ui(
        args=["--json", "--set-bars", "4", "--set-chords", long_chords]
    )["data"]
    _assert_full_ui_geometry(long_data)
    assert len(long_data["zone2"]["chords"]) == 4
    assert len(long_data["zone2"]["normalized_chords"]) == 4


def test_f18_bva_nonsense_and_empty_chord_tokens(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify blank, N.C., NONE, and nonsense chord tokens safely map to CHORD_NONE or error."""
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--set-bars", "4", "--set-chords", " | N.C. | ZZZ99# | NONE"],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        _assert_full_ui_geometry(data)
        norm = data["zone2"]["normalized_chords"]
        assert len(norm) == 4
        assert all(str(tok).startswith("CHORD_") for tok in norm)
        assert norm[0] == "CHORD_NONE"
        assert norm[1] == "CHORD_NONE"
        assert norm[3] == "CHORD_NONE"


def test_f18_bva_auto_detect_chords_on_untitled_score_intro_rests(
    vst3_probe_env: VST3ProbeEnv,
    untitled_score_path: Path,
) -> None:
    """Verify Auto-Detect Chords on Untitled_score.mid covers 116 bars with silent intro as NONE."""
    ui_data = vst3_probe_env.inspect_ui(
        args=[
            "--json",
            "--import-midi",
            str(untitled_score_path),
            "--auto-detect-chords",
        ]
    )["data"]
    _assert_full_ui_geometry(ui_data)
    chords = ui_data["zone2"]["chords"]
    norm = ui_data["zone2"]["normalized_chords"]
    assert len(chords) == UNTITLED_SCORE_TRUTH["total_bars"]
    assert len(norm) == UNTITLED_SCORE_TRUTH["total_bars"]
    # First 9 bars (ticks 0..8639 at 960 ticks/bar in 2/4) contain zero notes
    assert all(tok == "CHORD_NONE" for tok in norm[:9]), f"Expected silent intro bars NONE, got {norm[:9]}"


# ===========================================================================
# Feature #19: Zone 3 - 7-Role Matrix & Piano Roll (1120 x 508 px) (7 tests)
# ===========================================================================


def test_f19_bva_channel_collision_prevented_or_flagged(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify assigning two non-drum slots to Ch 3 either auto-resolves or flags collision."""
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        [
            "--json",
            "--select-preset",
            "Chinese Folk Quintet",
            "--set-slot",
            "0",
            "--set-channel",
            "3",
            "--set-slot",
            "1",
            "--set-channel",
            "3",
        ],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        _assert_full_ui_geometry(data)
        slots = data["zone3"]["slots"]
        assert len(slots) >= 2
        collisions = int(data["zone3"]["channel_collisions"])
        if collisions == 0:
            assert int(slots[0]["channel"]) != int(slots[1]["channel"])
        else:
            assert collisions > 0


def test_f19_bva_drum_channel_10_enforcement(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify DRUMS slot stays on Ch 10 and melodic slot cannot silently hijack Ch 10."""
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        [
            "--json",
            "--select-preset",
            "Image Ensemble 13-Track",
            "--set-slot",
            "12",
            "--set-channel",
            "1",
            "--set-slot",
            "0",
            "--set-channel",
            "10",
        ],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        _assert_full_ui_geometry(data)
        slots = data["zone3"]["slots"]
        drum_slots = [s for s in slots if s.get("is_drum") or int(s["inst_id"]) == 128]
        assert len(drum_slots) == 1
        assert int(drum_slots[0]["channel"]) == 10
        assert int(slots[0]["channel"]) != 10


def test_f19_bva_max_16_channel_overflow_expansion(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify expanding beyond 16 slots enforces 1..16 bounds without crash or collapse."""
    args = ["--json", "--select-preset", "Image Ensemble 13-Track"]
    for _ in range(5):  # 13 + 5 = 18 attempted slots
        args.extend(["--add-subtrack", "ACCOMPANIMENT"])

    proc, data = _run_ui_cli_raw(vst3_probe_env, args)
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        _assert_full_ui_geometry(data)
        slots = data["zone3"]["slots"]
        assert len(slots) <= 16
        assert all(1 <= int(s["channel"]) <= 16 for s in slots)
        slot_indices = [int(s["slot_idx"]) for s in slots]
        assert len(set(slot_indices)) == len(slots)


def test_f19_bva_instrument_filter_empty_and_no_match(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify empty filter returns all 140 instruments, nonsense filter returns 0, invalid inst rejected."""
    all_res = vst3_probe_env.inspect_ui(args=["--json", "--filter-instruments", ""])["data"]
    _assert_full_ui_geometry(all_res)
    assert len(all_res["zone3"]["instruments"]) == UI_SPEC_CONSTANTS["instrument_count"]

    none_res = vst3_probe_env.inspect_ui(
        args=["--json", "--filter-instruments", "ZZZ_NO_MATCH_999"]
    )["data"]
    assert len(none_res["zone3"]["instruments"]) == 0

    for bad_inst in ("-1", "140"):
        proc, data = _run_ui_cli_raw(
            vst3_probe_env,
            ["--json", "--set-slot", "0", "--set-inst", bad_inst],
        )
        if proc.returncode != 0:
            assert (proc.stdout + proc.stderr).strip() != ""
        else:
            assert data is not None
            inst_id = int(data["zone3"]["slots"][0]["inst_id"])
            assert 0 <= inst_id < 140


def test_f19_bva_untitled_score_import_preserves_12_tracks_and_resolves_collisions(
    vst3_probe_env: VST3ProbeEnv,
    untitled_score_path: Path,
) -> None:
    """Verify Untitled_score.mid import keeps all 12 note tracks (no duplicate collapse) with 0 collisions."""
    ui_data = vst3_probe_env.inspect_ui(
        args=["--json", "--import-midi", str(untitled_score_path)]
    )["data"]
    _assert_full_ui_geometry(ui_data)

    slots = ui_data["zone3"]["slots"]
    assert len(slots) == UNTITLED_SCORE_TRUTH["non_empty_track_count"]
    assert int(ui_data["zone3"]["channel_collisions"]) == 0
    channels = [int(s["channel"]) for s in slots]
    assert len(set(channels)) == 12
    assert all(1 <= ch <= 16 for ch in channels)


def test_f19_bva_invalid_slot_index_or_state_rejected(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify out-of-range --set-slot 999 and invalid --set-state are rejected or ignored safely."""
    for bad_args in (
        ["--json", "--set-slot", "999", "--set-state", "LOCK"],
        ["--json", "--set-slot", "0", "--set-state", "INVALID_STATE"],
    ):
        proc, data = _run_ui_cli_raw(vst3_probe_env, bad_args)
        if proc.returncode != 0:
            assert (proc.stdout + proc.stderr).strip() != ""
        else:
            assert data is not None
            _assert_full_ui_geometry(data)
            for slot in data["zone3"]["slots"]:
                assert slot["state"] in UI_SPEC_CONSTANTS["track_states"]


def test_f19_bva_all_tracks_muted_regen_rejected(
    vst3_probe_env: VST3ProbeEnv,
    sidecar_server: SidecarServerHandle,
    tmp_midi_dir: Path,
) -> None:
    """Verify Regen/Generate when all slots are MUTE returns clean error or safe no-op."""
    in_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Piano", "channel": 1, "program": 0},
            {"name": "Bass", "channel": 2, "program": 33},
        ],
        bpm=120.0,
        time_sig=(4, 4),
        bars=4,
    )
    mid_path = tmp_midi_dir / "all_muted.mid"
    mid_path.write_bytes(in_bytes)

    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        [
            "--json",
            "--sidecar-url",
            sidecar_server.base_url,
            "--import-midi",
            str(mid_path),
            "--set-slot",
            "0",
            "--set-state",
            "MUTE",
            "--set-slot",
            "1",
            "--set-state",
            "MUTE",
            "--regen-slot",
            "0",
        ],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        assert data.get("error") or all(s["state"] == "MUTE" for s in data["zone3"]["slots"])


# ===========================================================================
# Feature #20: Zone 4 - Expression, Sampling & Export Dock (1120 x 88 px) (6 tests)
# ===========================================================================


def test_f20_bva_slider_extremes_clamped(vst3_probe_env: VST3ProbeEnv) -> None:
    """Verify Creativity and Expression Depth sliders clamp extreme values strictly to [0.0, 1.0]."""
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--set-creativity", "-0.5", "--set-expression", "2.5"],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        _assert_full_ui_geometry(data)
        c_val = float(data["zone4"]["creativity"])
        e_val = float(data["zone4"]["expression_depth"])
        assert math.isfinite(c_val) and 0.0 <= c_val <= 1.0
        assert math.isfinite(e_val) and 0.0 <= e_val <= 1.0

    bounds = vst3_probe_env.inspect_ui(
        args=["--json", "--set-creativity", "0.0", "--set-expression", "1.0"]
    )["data"]
    assert float(bounds["zone4"]["creativity"]) == pytest.approx(0.0, abs=0.01)
    assert float(bounds["zone4"]["expression_depth"]) == pytest.approx(1.0, abs=0.01)


def test_f20_bva_export_disabled_when_arrangement_has_zero_notes(
    vst3_probe_env: VST3ProbeEnv,
    tmp_midi_dir: Path,
) -> None:
    """Verify empty 0-note arrangement disables export or rejects --export-full cleanly."""
    empty_in = build_synthetic_midi_bytes(
        tracks_spec=[{"name": "Silent", "channel": 1, "program": 0, "empty": True}],
        bpm=120.0,
        time_sig=(4, 4),
        bars=4,
    )
    in_path = tmp_midi_dir / "zero_notes.mid"
    out_path = tmp_midi_dir / "should_not_export.mid"
    in_path.write_bytes(empty_in)

    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--import-midi", str(in_path), "--export-full", str(out_path)],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
        assert not out_path.exists()
    else:
        assert data is not None
        exp = data["zone4"]["export"]
        assert exp["full_arrangement_enabled"] is False or bool(data.get("error"))
        assert not out_path.exists()


def test_f20_bva_export_active_track_when_active_slot_is_empty_or_muted(
    vst3_probe_env: VST3ProbeEnv,
    tmp_midi_dir: Path,
) -> None:
    """Verify --export-active refuses muted/empty active slot instead of leaking another slot's MIDI."""
    in_bytes = build_synthetic_midi_bytes(
        tracks_spec=[
            {"name": "Slot 0 Muted", "channel": 1, "program": 0},
            {"name": "Slot 1 Active", "channel": 3, "program": 110},
        ],
        bpm=120.0,
        time_sig=(4, 4),
        bars=4,
    )
    in_path = tmp_midi_dir / "muted_slot0.mid"
    out_path = tmp_midi_dir / "active_muted_out.mid"
    in_path.write_bytes(in_bytes)

    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        [
            "--json",
            "--import-midi",
            str(in_path),
            "--set-slot",
            "0",
            "--set-state",
            "MUTE",
            "--active-slot",
            "0",
            "--export-active",
            str(out_path),
        ],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
        assert not out_path.exists()
    else:
        assert data is not None
        exp = data["zone4"]["export"]
        assert exp["active_track_enabled"] is False or bool(data.get("error"))
        if out_path.is_file():
            info = inspect_midi_bytes(out_path.read_bytes())
            assert 3 not in info["note_channels_used"]


def test_f20_bva_export_to_unwritable_or_missing_directory(
    vst3_probe_env: VST3ProbeEnv,
    tmp_midi_dir: Path,
) -> None:
    """Verify exporting to a missing/unwritable destination surfaces an error without crashing."""
    in_bytes = build_synthetic_midi_bytes(
        tracks_spec=[{"name": "Piano", "channel": 1, "program": 0}],
        bpm=120.0,
        time_sig=(4, 4),
        bars=4,
    )
    in_path = tmp_midi_dir / "valid_for_bad_export.mid"
    in_path.write_bytes(in_bytes)

    bad_out = tmp_midi_dir / "nonexistent_parent_dir" / "locked" / "out.mid"
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--import-midi", str(in_path), "--export-full", str(bad_out)],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        assert data.get("error") or data["zone4"]["export"].get("error")


def test_f20_bva_generate_while_sidecar_offline_surfaces_error(
    vst3_probe_env: VST3ProbeEnv,
    tmp_midi_dir: Path,
) -> None:
    """Verify clicking Generate with offline sidecar fails gracefully without wiping LOCK notes."""
    in_bytes = build_synthetic_midi_bytes(
        tracks_spec=[{"name": "Piano Lock", "channel": 1, "program": 0}],
        bpm=120.0,
        time_sig=(4, 4),
        bars=4,
    )
    in_path = tmp_midi_dir / "lock_before_offline.mid"
    in_path.write_bytes(in_bytes)
    dead_url = f"http://127.0.0.1:{find_free_port()}"

    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        [
            "--json",
            "--sidecar-url",
            dead_url,
            "--import-midi",
            str(in_path),
            "--set-slot",
            "0",
            "--set-state",
            "LOCK",
            "--generate",
        ],
        timeout=15.0,
    )
    if proc.returncode == 0:
        assert data is not None
        _assert_full_ui_geometry(data)
        assert data["zone1"]["sidecar_status"]["connected"] is False
        assert int(data["zone3"]["slots"][0]["note_count"]) > 0


def test_f20_bva_invalid_density_label_rejected_or_clamped(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify invalid Note Density label is rejected or preserves LOW/MED/HIGH."""
    proc, data = _run_ui_cli_raw(
        vst3_probe_env,
        ["--json", "--set-density", "INVALID_DENSITY"],
    )
    if proc.returncode != 0:
        assert (proc.stdout + proc.stderr).strip() != ""
    else:
        assert data is not None
        _assert_full_ui_geometry(data)
        assert str(data["zone4"]["note_density"]["label"]).upper() in {"LOW", "MED", "HIGH"}


# ===========================================================================
# Feature #21: Thread-Safe Audio/MIDI Engine & .sf2 Audition (6 tests)
# ===========================================================================


def test_f21_t2_sample_rate_and_block_size_matrix(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify processBlock handles 44.1/48/96 kHz x 64/128/512/2048 block sizes cleanly."""
    data = _run_json_probe(
        vst3_probe_env,
        "audio-matrix",
        extra_args=[
            "--sample-rates",
            "44100,48000,96000",
            "--block-sizes",
            "64,128,512,2048",
        ],
        timeout=90.0,
    )
    results = data["results"]
    assert len(results) == 12
    for entry in results:
        assert int(entry["non_finite_samples"]) == 0
        assert float(entry["peak"]) <= 1.0


def test_f21_t2_silent_idle_blocks_zero_dc_offset(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify idle processBlock with no MIDI input or audition produces near-zero DC offset."""
    data = _run_json_probe(
        vst3_probe_env,
        "idle-silence",
        extra_args=["--blocks", "20"],
    )
    assert int(data["non_finite_samples"]) == 0
    assert float(data["peak"]) < 1e-6


def test_f21_t2_missing_or_corrupt_sf2_falls_back_gracefully(
    vst3_probe_env: VST3ProbeEnv,
    tmp_path: Path,
) -> None:
    """Verify corrupt and missing .sf2 paths fall back to built-in synth without crashing."""
    corrupt_sf2 = tmp_path / "corrupt.sf2"
    corrupt_sf2.write_bytes(b"NOT_RIFF_SF2_DATA")
    missing_sf2 = tmp_path / "missing.sf2"

    for sf2_path in (corrupt_sf2, missing_sf2):
        data = _run_json_probe(
            vst3_probe_env,
            "sf2-load",
            extra_args=["--sf2-path", str(sf2_path)],
        )
        assert data["sf2_loaded"] is False
        assert data["fallback_active"] is True
        assert int(data["non_finite_samples"]) == 0


def test_f21_t2_null_audio_playhead_uses_safe_defaults(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify nullptr AudioPlayHead falls back to positive safe BPM and valid time signature."""
    data = _run_json_probe(vst3_probe_env, "playhead-null")
    assert float(data["host_bpm"]) > 0.0
    assert int(data["time_sig_num"]) >= 1
    assert int(data["time_sig_den"]) >= 1
    assert int(data["non_finite_samples"]) == 0


def test_f21_t2_concurrent_lockfree_swap_stress(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify 200 concurrent worker swaps against 200 processBlock calls produce 0 corrupt events."""
    data = _run_json_probe(
        vst3_probe_env,
        "lockfree-stress",
        extra_args=["--swaps", "200", "--blocks", "200"],
        timeout=90.0,
    )
    assert int(data["corrupt_events"]) == 0
    assert int(data["non_finite_samples"]) == 0


def test_f21_t2_stop_audition_and_all_notes_off_clears_voices(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify stopping audition / All-Notes-Off silences active voices cleanly."""
    data = _run_json_probe(vst3_probe_env, "panic-stop")
    assert float(data["tail_rms"]) < 1e-4
    assert int(data["active_voices_after_stop"]) == 0


# ===========================================================================
# Feature #22: Plugin Parameter & State Persistence (6 tests)
# ===========================================================================


def test_f22_t2_set_state_zero_bytes_ignored_safely(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify setStateInformation(nullptr, 0) ignores empty blob without crash or NaN params."""
    data = _run_json_probe(
        vst3_probe_env,
        "state-corrupt",
        extra_args=["--corrupt-mode", "empty"],
    )
    assert data["crashed"] is False
    assert data["params_finite"] is True


def test_f22_t2_set_state_random_and_truncated_bytes_safe(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify setStateInformation with garbage/truncated bytes preserves existing valid state."""
    data = _run_json_probe(
        vst3_probe_env,
        "state-corrupt",
        extra_args=["--corrupt-mode", "garbage"],
    )
    assert data["state_preserved"] is True
    assert data["params_finite"] is True


def test_f22_t2_set_state_wrong_xml_root_tag_ignored(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify setStateInformation with unrelated XML root tag preserves existing plugin state."""
    data = _run_json_probe(
        vst3_probe_env,
        "state-corrupt",
        extra_args=["--corrupt-mode", "wrong-tag"],
    )
    assert data["state_preserved"] is True


def test_f22_t2_parameter_extremes_clamped_and_persisted(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify out-of-range float parameters clamp to [0.0, 1.0] and 0.0/1.0 extremes persist."""
    data = _run_json_probe(vst3_probe_env, "params-boundary")
    readbacks = [float(v) for v in data["readbacks"]]
    assert len(readbacks) > 0
    assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in readbacks)
    assert float(data["restored_min"]) == pytest.approx(0.0, abs=0.01)
    assert float(data["restored_max"]) == pytest.approx(1.0, abs=0.01)


def test_f22_t2_max_16_slots_32_bars_state_roundtrip(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify maximum 16-slot x 32-bar ArrangementModel round-trips intact through plugin state."""
    data = _run_json_probe(
        vst3_probe_env,
        "state-max-slots",
        extra_args=["--slots", "16", "--bars", "32"],
    )
    assert int(data["restored_slot_count"]) == 16
    assert int(data["restored_chord_count"]) == 32


def test_f22_t2_state_overwrite_clears_stale_slots(
    vst3_probe_env: VST3ProbeEnv,
) -> None:
    """Verify overwriting a 4-slot state with a 1-slot state clears all stale prior slots."""
    data = _run_json_probe(vst3_probe_env, "state-overwrite")
    assert int(data["restored_slot_count"]) == 1
