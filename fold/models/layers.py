"""Transformer building blocks shared by every Fold model.

All attention masks are boolean with True meaning "may attend".
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def ffn_hidden(d: int) -> int:
    """SwiGLU hidden width: about 8d/3, rounded to a multiple of 32, so the FFN holds about 8d² weights."""
    return 32 * round(8 * d / 3 / 32)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class Rotary(nn.Module):
    """Rotary position embedding (RoPE) with precomputed tables."""

    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        inv = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
        freqs = torch.outer(torch.arange(max_len).float(), inv)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, Dh], pos: [T] shared by the batch, or [B, T] per example
        if pos.dim() == 1:
            cos, sin = self.cos[pos][None, None], self.sin[pos][None, None]
        else:
            cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    """Multi-head attention. Self-attention when `kv` is None, cross-attention otherwise."""

    def __init__(self, d: int, head_dim: int, rotary: Rotary | None = None):
        super().__init__()
        assert d % head_dim == 0, f"width {d} is not a multiple of head_dim {head_dim}"
        self.n_heads, self.head_dim = d // head_dim, head_dim
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.rotary = rotary

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        kv: torch.Tensor | None = None,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        src = x if kv is None else kv
        S = src.shape[1]
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(src).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(src).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rotary is not None:
            q, k = self.rotary(q, pos), self.rotary(k, pos)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = ffn_hidden(d)
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    """Pre-norm Transformer block, optionally with cross-attention to a memory sequence."""

    def __init__(self, d: int, head_dim: int, rotary: Rotary | None, cross: bool = False):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attention(d, head_dim, rotary)
        self.nc = RMSNorm(d) if cross else None
        self.cross = Attention(d, head_dim) if cross else None
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        pos: torch.Tensor,
        mem: torch.Tensor | None = None,
        mem_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.n1(x), mask, pos=pos)
        if self.cross is not None:
            x = x + self.cross(self.nc(x), mem_mask, kv=mem)
        return x + self.ffn(self.n2(x))


def causal_mask(T: int, device, window: int | None = None) -> torch.Tensor:
    """[T, T] mask: position i may attend to j with i - window < j <= i."""
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    m = j <= i
    if window is not None:
        m &= j > i - window
    return m
