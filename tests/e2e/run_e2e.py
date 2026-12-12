#!/usr/bin/env python3
"""CLI runner for Midi Master opaque-box E2E test suite (Tiers 1-4)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

E2E_DIR = Path(__file__).resolve().parent
REPO_ROOT = E2E_DIR.parents[1]
PYTEST_INI = E2E_DIR / "pytest.ini"
DEFAULT_PYTHON = Path(r"D:\MidiMaster_Env\Scripts\python.exe")
LOCAL_PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"


def resolve_python_exe() -> Path:
    """Return the configured MidiMaster Python interpreter, falling back to sys.executable."""
    if LOCAL_PYTHON.exists():
        return LOCAL_PYTHON
    if DEFAULT_PYTHON.exists():
        return DEFAULT_PYTHON
    return Path(sys.executable)


def build_marker_expression(tier: str, area: Optional[str]) -> Optional[str]:
    """Build a pytest -m marker expression from --tier and --area CLI flags."""
    parts: List[str] = []
    if tier != "all":
        parts.append(f"tier{tier}")
    if area:
        parts.append(area)
    if not parts:
        return None
    return " and ".join(parts)


def build_pytest_command(argv: Optional[Sequence[str]] = None) -> List[str]:
    """Parse CLI arguments and construct the underlying pytest invocation."""
    parser = argparse.ArgumentParser(
        description="Run Midi Master opaque-box E2E tests (Tiers 1-4).",
    )
    parser.add_argument(
        "--tier",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="E2E test tier to execute (default: all).",
    )
    parser.add_argument(
        "--area",
        choices=["r1", "r2", "r3"],
        default=None,
        help="Optional requirement area filter (r1, r2, or r3).",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Collect tests without executing them.",
    )
    parser.add_argument(
        "--junitxml",
        type=str,
        default=None,
        help="Write JUnit XML report to the specified path.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Increase pytest verbosity.",
    )

    args, extra_args = parser.parse_known_args(argv)

    python_exe = resolve_python_exe()
    cmd: List[str] = [
        str(python_exe),
        "-m",
        "pytest",
        str(E2E_DIR),
        "-c",
        str(PYTEST_INI),
    ]

    marker_expr = build_marker_expression(args.tier, args.area)
    has_user_marker = any(arg == "-m" or arg.startswith("-m=") for arg in extra_args)
    if marker_expr and not has_user_marker:
        cmd.extend(["-m", marker_expr])

    if args.collect_only:
        cmd.append("--collect-only")
    if args.junitxml:
        cmd.extend(["--junitxml", args.junitxml])
    if args.verbose:
        cmd.append("-v")

    cmd.extend(extra_args)
    return cmd


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute pytest in REPO_ROOT and preserve its exit code."""
    cmd = build_pytest_command(argv)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
