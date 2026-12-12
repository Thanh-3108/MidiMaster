"""Shared pytest configuration and fixtures for Midi Master opaque-box E2E tests.

Top-level imports are strictly restricted to stdlib + pytest + tests.e2e.helpers.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, Iterator, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.e2e.helpers import (  # noqa: E402
    BUILD_ROOT,
    CONFIG_PATH,
    UNTITLED_SCORE_PATH,
    SidecarServerHandle,
    VST3ProbeEnv,
    get_python_exe,
    start_sidecar_server,
)

_E2E_MARKERS = (
    "tier1: Tier 1 - Feature Coverage tests (>= 5 per feature, >= 110 total)",
    "tier2: Tier 2 - Boundary and Corner Cases tests (>= 5 per feature, >= 110 total)",
    "tier3: Tier 3 - Cross-Feature Pairwise Combination tests (>= 22 total)",
    "tier4: Tier 4 - Real-World Application Scenario tests (>= 11 total)",
    "r1: Requirement Area 1 - midimaster ML, Tokenizer, Harmony and 16-Channel Routing",
    "r2: Requirement Area 2 - FastAPI Python Sidecar HTTP and WebSocket Service",
    "r3: Requirement Area 3 - JUCE C++ VST3 Plugin Bundle and 4-Zone 1120x720 Studio UI",
)


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E markers idempotently so bare `pytest` runs cleanly under --strict-markers."""
    existing = {
        line.split(":", 1)[0].strip()
        for line in config.getini("markers")
        if line.strip()
    }
    for marker_line in _E2E_MARKERS:
        marker_name = marker_line.split(":", 1)[0].strip()
        if marker_name not in existing:
            config.addinivalue_line("markers", marker_line)
            existing.add(marker_name)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the Midi Master repository root directory."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def build_root() -> Path:
    """Return the C++/CMake/JUCE build root directory (default D:\\MidiMaster_Build)."""
    return BUILD_ROOT


@pytest.fixture(scope="session")
def python_exe() -> Path:
    """Return the MidiMaster Python executable (D:\\MidiMaster_Env\\Scripts\\python.exe)."""
    return get_python_exe()


@pytest.fixture(scope="session")
def default_config_path() -> Path:
    """Return the path to configs/default.yaml."""
    return CONFIG_PATH


@pytest.fixture(scope="session")
def untitled_score_path() -> Path:
    """Return the verified ground-truth MuseScore MIDI fixture path."""
    if not UNTITLED_SCORE_PATH.is_file():
        pytest.fail(f"Required Untitled_score.mid fixture not found at {UNTITLED_SCORE_PATH}")
    return UNTITLED_SCORE_PATH


@pytest.fixture
def tmp_midi_dir(tmp_path: Path) -> Path:
    """Provide a clean temporary directory for generated or exported .mid files."""
    midi_dir = tmp_path / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    return midi_dir


@pytest.fixture(scope="session")
def sidecar_server(python_exe: Path) -> Iterator[SidecarServerHandle]:
    """Session-scoped FastAPI sidecar process (or MIDIMASTER_SIDECAR_URL override)."""
    handle = start_sidecar_server(python_exe=python_exe)
    try:
        yield handle
    finally:
        handle.stop()


@pytest.fixture
def fresh_sidecar_server(
    python_exe: Path,
) -> Iterator[Callable[..., SidecarServerHandle]]:
    """Function-scoped factory spawning isolated sidecar instances and stopping them on teardown."""
    handles: List[SidecarServerHandle] = []

    def _factory(**kwargs: object) -> SidecarServerHandle:
        kwargs.setdefault("python_exe", python_exe)
        kwargs.setdefault("allow_external_override", False)
        handle = start_sidecar_server(**kwargs)  # type: ignore[arg-type]
        handles.append(handle)
        return handle

    try:
        yield _factory
    finally:
        for handle in reversed(handles):
            handle.stop()


@pytest.fixture(scope="session")
def vst3_probe_env(build_root: Path) -> VST3ProbeEnv:
    """Session-scoped VST3/UI probe discovery object (non-failing during setup)."""
    return VST3ProbeEnv.discover(build_root=build_root)
