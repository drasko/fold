"""Conventional token-level Transformer: the baseline every Fold model is compared with."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Block, RMSNorm, Rotary, causal_mask


@dataclass
class TokenConfig:
    vocab: int = 16384
    d: int = 512
    layers: int = 16
    head_dim: int = 64
    max_len: int = 2048


class TokenLM(nn.Module):
    """Decoder-only Transformer with tied embeddings.

    `forward(tokens)` returns log-probabilities where position i predicts tokens[:, i]
    from tokens[:, :i]. A learned start vector stands in for the token before position 0.
    The same convention is used by every Fold model, so losses and tests are shared.
    """

    def __init__(self, cfg: TokenConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.bos = nn.Parameter(torch.zeros(cfg.d))
        rot = Rotary(cfg.head_dim, cfg.max_len)
        self.blocks = nn.ModuleList(Block(cfg.d, cfg.head_dim, rot) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.d)
        init_weights(self)

    def hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        x = self.emb(tokens)
        x = torch.cat([self.bos.expand(B, 1, -1).to(x.dtype), x[:, :-1]], dim=1)
        pos = torch.arange(T, device=tokens.device)
        mask = causal_mask(T, tokens.device)
        for blk in self.blocks:
            x = blk(x, mask, pos)
        return self.norm(x)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.hidden(tokens) @ self.emb.weight.T
        return {"logp": F.log_softmax(logits.float(), dim=-1)}


def init_weights(model: nn.Module, std: float = 0.02) -> None:
    """Small normal initialisation; output projections scaled down with depth."""
    n_layers = sum(1 for m in model.modules() if m.__class__.__name__ == "Block")
    for name, p in model.named_parameters():
        if p.dim() < 2:
            continue
        s = std / (2 * max(n_layers, 1)) ** 0.5 if name.endswith(("o.weight", "down.weight")) else std
        nn.init.normal_(p, mean=0.0, std=s)


def design_params(cfg: TokenConfig) -> float:
    """Parameter estimate used in the implementation plan: 12·d²·L + V·d."""
    return 12 * cfg.d**2 * cfg.layers + cfg.vocab * cfg.d
