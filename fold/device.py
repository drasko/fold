"""Device handling shared by the trainers: CPU, CUDA, or Intel GPU (XPU).

XPU is used only when a config asks for it (`device: xpu`). On a laptop the
integrated GPU takes its memory from system RAM, which may not be covered by a
job's memory cap, so it is never picked automatically.
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch


def pick_device(cfg: dict[str, Any]) -> str:
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    kind = device.split(":")[0]
    if kind == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise RuntimeError("device 'xpu' requested, but PyTorch sees no Intel GPU "
                           "(install the xpu build and intel-compute-runtime)")
    if kind == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested, but no CUDA GPU is available")
    if cfg.get("threads"):
        # Also bounds the host-side threads when training on a GPU.
        torch.set_num_threads(cfg["threads"])
    return device


def _module(device: str):
    kind = device.split(":")[0]
    return {"cuda": torch.cuda, "xpu": getattr(torch, "xpu", None)}.get(kind)


def autocast(device: str, cfg: dict[str, Any]) -> contextlib.AbstractContextManager:
    """bf16 autocast on CUDA by default; on XPU only with `amp: bf16`; never on CPU."""
    kind = device.split(":")[0]
    amp = cfg.get("amp", "bf16" if kind == "cuda" else None)
    if kind in ("cuda", "xpu") and amp == "bf16":
        return torch.autocast(kind, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def rng_state(device: str) -> torch.Tensor | None:
    mod = _module(device)
    return mod.get_rng_state() if mod is not None else None


def set_rng_state(device: str, state: torch.Tensor | None) -> None:
    mod = _module(device)
    if mod is not None and state is not None:
        mod.set_rng_state(state)


def gpu_count(device: str) -> int:
    mod = _module(device)
    return mod.device_count() if mod is not None else 0


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB (Linux reports it in KB)."""
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
