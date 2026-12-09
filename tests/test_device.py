"""Device selection: XPU is never chosen silently, and a missing device fails clearly."""

import pytest
import torch

from fold.device import autocast, pick_device


def test_default_is_never_xpu():
    assert pick_device({}) in ("cpu", "cuda")


@pytest.mark.skipif(hasattr(torch, "xpu") and torch.xpu.is_available(), reason="an Intel GPU is present")
def test_missing_xpu_fails_clearly():
    with pytest.raises(RuntimeError, match="xpu"):
        pick_device({"device": "xpu"})


def test_no_autocast_on_cpu():
    with autocast("cpu", {"amp": "bf16"}):
        assert torch.ones(2, 2).matmul(torch.ones(2, 2)).dtype == torch.float32
