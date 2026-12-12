"""Inference device selection shared by the MidiMaster sidecar and CLI tools.

The sidecar exposes this catalog through ``/devices`` and ``/health`` so the
Standalone UI can enable only the backends that actually work in the current
PyTorch build. ``auto`` prefers CUDA and otherwise uses CPU; DirectML (AMD/Intel
GPUs on Windows) is selectable when the optional ``torch-directml`` package is
installed.
"""

from __future__ import annotations

import os
import platform
from typing import Any, Dict

import torch


SUPPORTED_DEVICES = ("auto", "cpu", "cuda", "dml")
_DEVICE_ALIASES = {
    "gpu": "cuda",
    "cuda:0": "cuda",
    "directml": "dml",
    "": "auto",
}


def default_device() -> str:
    """Return the startup device from ``MIDIMASTER_DEVICE`` (default: auto)."""
    return normalize_device(os.environ.get("MIDIMASTER_DEVICE", "auto"))


def normalize_device(value: str | None) -> str:
    device = (value or "auto").strip().lower()
    device = _DEVICE_ALIASES.get(device, device)
    if device not in SUPPORTED_DEVICES:
        raise ValueError("device must be auto, cpu, cuda, or dml")
    return device


def cuda_available() -> bool:
    return bool(torch.cuda.is_available())


_DIRECTML_UNSET = object()
_directml_module: Any = _DIRECTML_UNSET


def _torch_directml():
    """Import ``torch_directml`` once; return ``None`` when unavailable."""
    global _directml_module
    if _directml_module is _DIRECTML_UNSET:
        try:
            import torch_directml  # type: ignore
        except Exception:
            _directml_module = None
        else:
            _directml_module = torch_directml
    return _directml_module


def dml_available() -> bool:
    return _torch_directml() is not None


def cpu_name() -> str:
    return platform.processor() or platform.machine() or "CPU"


def gpu_name(index: int = 0) -> str:
    try:
        return torch.cuda.get_device_name(index)
    except Exception:
        return "CUDA GPU"


_dml_names: Dict[int, str] = {}


def dml_name(index: int = 0) -> str:
    """Human-readable DirectML adapter name (works for AMD/Intel iGPUs)."""
    cached = _dml_names.get(index)
    if cached is not None:
        return cached
    directml = _torch_directml()
    if directml is None:
        return "DirectML GPU"
    try:
        name = directml.device_name(index)
    except Exception:
        return "DirectML GPU"
    resolved = (name or "DirectML GPU").split("\x00", 1)[0].strip()
    _dml_names[index] = resolved
    return resolved


def resolve_torch_device(requested: str) -> torch.device:
    """Resolve a requested backend, failing clearly when it is unavailable."""
    device = normalize_device(requested)
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not cuda_available():
            raise ValueError(
                "CUDA was requested but this PyTorch build has no usable CUDA device"
            )
        return torch.device("cuda")
    if device == "dml":
        directml = _torch_directml()
        if directml is None:
            raise ValueError(
                "DirectML was requested but torch-directml is not installed"
            )
        return directml.device()
    # auto: CUDA when present, otherwise CPU. DirectML stays opt-in: for
    # token-by-token decoding on integrated GPUs it is usually slower than CPU
    # (measured ~8.8 tok/s vs ~16 tok/s on a Radeon 780M), so it must not
    # silently replace the faster backend.
    if cuda_available():
        return torch.device("cuda")
    return torch.device("cpu")


def backend_name(device: torch.device) -> str:
    if device.type == "cuda":
        return "cuda"
    if device.type == "privateuseone":
        return "dml"
    return "cpu"


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return gpu_name(device.index or 0)
    if device.type == "privateuseone":
        return dml_name(device.index or 0)
    return cpu_name()


def startup_device() -> str:
    """Normalise the startup device and fall back when the backend is missing."""
    try:
        requested = default_device()
    except ValueError as exc:
        print("[Sidecar] Invalid MIDIMASTER_DEVICE (%s); using auto" % exc, flush=True)
        return "auto"
    if requested == "cuda" and not cuda_available():
        print("[Sidecar] MIDIMASTER_DEVICE=cuda requested, but CUDA is unavailable; using CPU", flush=True)
        return "cpu"
    if requested == "dml" and not dml_available():
        print("[Sidecar] MIDIMASTER_DEVICE=dml requested, but torch-directml is unavailable; using CPU", flush=True)
        return "cpu"
    return requested


def device_catalog(requested: str = "auto", active: torch.device | None = None) -> Dict[str, Any]:
    cuda = cuda_available()
    dml = dml_available()
    devices = [
        {
            "id": "auto",
            "label": "Auto",
            "available": True,
            "detail": "CUDA if available, otherwise CPU",
        },
        {"id": "cpu", "label": "CPU", "available": True, "detail": cpu_name()},
        {
            "id": "cuda",
            "label": "GPU (CUDA)",
            "available": cuda,
            "detail": gpu_name() if cuda else "CUDA not available in this PyTorch build",
        },
        {
            "id": "dml",
            "label": "GPU (DirectML)",
            "available": dml,
            "detail": dml_name() if dml else "torch-directml is not installed",
        },
    ]
    return {
        "devices": devices,
        "requested": normalize_device(requested),
        "active": backend_name(active) if active is not None else "cpu",
        "active_type": active.type if active is not None else "cpu",
        "active_name": describe_device(active) if active is not None else cpu_name(),
    }
