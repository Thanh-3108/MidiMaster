"""Unit tests for sidecar device selection (no model weights required)."""

from __future__ import annotations

import pytest
import torch

from sidecar import device as dev


def test_normalize_device_aliases_and_validation() -> None:
    assert dev.normalize_device(None) == "auto"
    assert dev.normalize_device(" GPU ") == "cuda"
    assert dev.normalize_device("directml") == "dml"
    assert dev.normalize_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        dev.normalize_device("npu")


def test_auto_prefers_cuda_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dev, "cuda_available", lambda: True)
    assert dev.resolve_torch_device("auto").type == "cuda"
    assert dev.resolve_torch_device("cuda").type == "cuda"


def test_explicit_cuda_fails_clearly_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dev, "cuda_available", lambda: False)
    monkeypatch.setattr(dev, "_torch_directml", lambda: None)
    assert dev.resolve_torch_device("auto").type == "cpu"
    assert dev.resolve_torch_device("cpu").type == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        dev.resolve_torch_device("cuda")


def test_auto_stays_on_cpu_even_when_directml_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeDirectML:
        @staticmethod
        def device() -> torch.device:
            return torch.device("privateuseone:0")

        @staticmethod
        def device_name(index: int = 0) -> str:
            return "AMD Radeon 780M Graphics"

    monkeypatch.setattr(dev, "cuda_available", lambda: False)
    monkeypatch.setattr(dev, "_torch_directml", lambda: _FakeDirectML)
    # DirectML is slower than CPU for token-by-token decoding, so auto must not
    # silently pick it; it is only used when requested explicitly.
    assert dev.resolve_torch_device("auto").type == "cpu"
    assert dev.resolve_torch_device("dml").type == "privateuseone"


def test_directml_reports_adapter_name(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeDirectML:
        @staticmethod
        def device_name(index: int = 0) -> str:
            # torch-directml returns a NUL-terminated native string.
            return "AMD Radeon 780M Graphics\x00"

    monkeypatch.setattr(dev, "_torch_directml", lambda: _FakeDirectML)
    monkeypatch.setattr(dev, "_dml_names", {})
    assert dev.dml_name() == "AMD Radeon 780M Graphics"
    assert dev.describe_device(torch.device("privateuseone:0")) == "AMD Radeon 780M Graphics"
    catalog = dev.device_catalog("dml", torch.device("privateuseone:0"))
    entries = {item["id"]: item for item in catalog["devices"]}
    assert entries["dml"]["available"] is True
    assert entries["dml"]["detail"] == "AMD Radeon 780M Graphics"
    assert catalog["active"] == "dml"
    assert catalog["active_name"] == "AMD Radeon 780M Graphics"


def test_explicit_dml_fails_clearly_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dev, "_torch_directml", lambda: None)
    with pytest.raises(ValueError, match="DirectML"):
        dev.resolve_torch_device("dml")


def test_device_catalog_marks_unavailable_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dev, "cuda_available", lambda: False)
    monkeypatch.setattr(dev, "dml_available", lambda: False)
    catalog = dev.device_catalog("auto", torch.device("cpu"))
    entries = {item["id"]: item for item in catalog["devices"]}
    assert entries["auto"]["available"] is True
    assert entries["cpu"]["available"] is True
    assert entries["cuda"]["available"] is False
    assert entries["dml"]["available"] is False
    assert catalog["requested"] == "auto"
    assert catalog["active"] == "cpu"
