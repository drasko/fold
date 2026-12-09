"""Block-compressed language model (plan section 5.3).

Pipeline for a sequence of T tokens split into n = T / k blocks:

1. Encoder: each block is encoded on its own (attention stays inside the block).
2. Merge: the k token states of a block are joined and projected to one core vector u_b.
3. Core: causal over blocks. Its input at position b is u_{b-1} (a learned start vector at b = 0),
   so the core state h_b has seen exactly the blocks before b.
4. Decoder: writes block b one token at a time. It attends to its own last `window` tokens,
   cross-attends to core states h_0..h_b, and can copy tokens from completed blocks (lookup layer).
5. JEPA: z_b = LayerNorm(u_b) without learned parameters is the target representation of block b.
   h_b, which has not seen block b, predicts it. The predictor is optional and trained separately.

`forward(tokens)` returns log-probabilities where position i predicts tokens[:, i] from tokens[:, :i],
plus the core states `h` and targets `z` for JEPA losses.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import Block, RMSNorm, Rotary, causal_mask
from .token import init_weights


@dataclass
class CompressedConfig:
    vocab: int = 16384
    k: int = 4  # tokens per block
    d_tok: int = 320  # encoder and decoder width
    enc_layers: int = 2
    dec_layers: int = 4
    d_core: int = 512
    core_layers: int = 12
    head_dim: int = 64
    window: int = 128  # decoder self-attention window, in tokens
    lookup: bool = True  # exact path: copy tokens from completed blocks
    lookup_dim: int = 64
    max_len: int = 2048


class Lookup(nn.Module):
    """Copy mechanism over completed blocks.

    Candidate position p (copy token x_p) is keyed by the encoder state of token p-1 plus the
    core state available before that token's block, so "the token after something like what I
    just read" can be copied exactly. A learned null option keeps every row well defined.
    """

    def __init__(self, d_tok: int, dim: int):
        super().__init__()
        self.q = nn.Linear(d_tok, dim, bias=False)
        self.k_enc = nn.Linear(d_tok, dim, bias=False)
        self.k_core = nn.Linear(d_tok, dim, bias=False)
        self.gate = nn.Linear(d_tok, 1)
        self.null = nn.Parameter(torch.zeros(1))
        self.scale = dim**-0.5

    def forward(
        self,
        dec: torch.Tensor,  # [B, T, d_tok] decoder output at each position
        enc: torch.Tensor,  # [B, T, d_tok] encoder state of each token
        mem: torch.Tensor,  # [B, n, d_tok] core states projected to decoder width
        tokens: torch.Tensor,  # [B, T]
        p_vocab: torch.Tensor,  # [B, T, V] decoder distribution
        k: int,
    ) -> torch.Tensor:
        B, T, _ = dec.shape
        dev = dec.device
        prev = torch.arange(T, device=dev) - 1  # key of candidate p comes from token p-1
        prev_c = prev.clamp_min(0)
        keys = self.k_enc(enc[:, prev_c]) + self.k_core(mem[:, prev_c // k])
        scores = (self.q(dec) @ keys.transpose(1, 2)) * self.scale  # [B, T, T]
        i = torch.arange(T, device=dev)[:, None]
        p = torch.arange(T, device=dev)[None, :]
        allowed = (p >= 1) & (p < (i // k) * k)  # p in a completed block, and p-1 exists
        scores = scores.masked_fill(~allowed, float("-inf"))
        null = self.null.to(scores.dtype).expand(B, T, 1)
        att = torch.softmax(torch.cat([null, scores], dim=-1).float(), dim=-1)
        copy = torch.zeros_like(p_vocab).scatter_add_(-1, tokens[:, None, :].expand(B, T, T), att[..., 1:])
        g = torch.sigmoid(self.gate(dec).float())
        return (1 - g) * p_vocab + g * (copy + att[..., :1] * p_vocab)


class CompressedLM(nn.Module):
    def __init__(self, cfg: CompressedConfig):
        super().__init__()
        self.cfg = cfg
        dt, dc = cfg.d_tok, cfg.d_core
        self.emb = nn.Embedding(cfg.vocab, dt)
        self.bos = nn.Parameter(torch.zeros(dt))
        enc_rot = Rotary(cfg.head_dim, cfg.k)
        self.enc_blocks = nn.ModuleList(Block(dt, cfg.head_dim, enc_rot) for _ in range(cfg.enc_layers))
        self.enc_norm = RMSNorm(dt)
        self.merge = nn.Linear(cfg.k * dt, dc, bias=False)
        self.start = nn.Parameter(torch.zeros(dc))
        core_rot = Rotary(cfg.head_dim, cfg.max_len // cfg.k + 1)
        self.core_blocks = nn.ModuleList(Block(dc, cfg.head_dim, core_rot) for _ in range(cfg.core_layers))
        self.core_norm = RMSNorm(dc)
        self.to_dec = nn.Linear(dc, dt, bias=False)
        dec_rot = Rotary(cfg.head_dim, cfg.max_len)
        self.dec_blocks = nn.ModuleList(
            Block(dt, cfg.head_dim, dec_rot, cross=True) for _ in range(cfg.dec_layers)
        )
        self.dec_norm = RMSNorm(dt)
        self.lookup = Lookup(dt, cfg.lookup_dim) if cfg.lookup else None
        init_weights(self)

    def encode_blocks(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-token encoder states [B, T, d_tok] and block vectors u [B, n, d_core]."""
        B, T = tokens.shape
        k = self.cfg.k
        n = T // k
        e = self.emb(tokens).view(B * n, k, -1)
        pos = torch.arange(k, device=tokens.device)
        for blk in self.enc_blocks:
            e = blk(e, None, pos)  # no mask: full attention inside the block only
        e = self.enc_norm(e)
        u = self.merge(e.reshape(B, n, -1))
        return e.view(B, T, -1), u

    def core(self, u: torch.Tensor) -> torch.Tensor:
        """Core states h [B, n, d_core]; h_b has seen blocks 0..b-1."""
        B, n, _ = u.shape
        h = torch.cat([self.start.expand(B, 1, -1).to(u.dtype), u[:, :-1]], dim=1)
        pos = torch.arange(n, device=u.device)
        mask = causal_mask(n, u.device)
        for blk in self.core_blocks:
            h = blk(h, mask, pos)
        return self.core_norm(h)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        B, T = tokens.shape
        k = self.cfg.k
        assert T % k == 0, f"sequence length {T} must be a multiple of k={k}"
        enc, u = self.encode_blocks(tokens)
        h = self.core(u)
        mem = self.to_dec(h)

        dev = tokens.device
        x = self.emb(tokens)
        x = torch.cat([self.bos.expand(B, 1, -1).to(x.dtype), x[:, :-1]], dim=1)
        pos = torch.arange(T, device=dev)
        self_mask = causal_mask(T, dev, window=self.cfg.window)
        block_of = pos // k
        mem_mask = torch.arange(T // k, device=dev)[None, :] <= block_of[:, None]  # [T, n]
        for blk in self.dec_blocks:
            x = blk(x, self_mask, pos, mem=mem, mem_mask=mem_mask)
        x = self.dec_norm(x)

        logits = (x @ self.emb.weight.T).float()
        if self.lookup is None:
            logp = F.log_softmax(logits, dim=-1)
        else:
            probs = self.lookup(x, enc, mem, tokens, torch.softmax(logits, dim=-1), k)
            logp = probs.clamp_min(1e-12).log()
        z = F.layer_norm(u.float(), (u.shape[-1],))
        return {"logp": logp, "h": h, "z": z}


def design_params(cfg: CompressedConfig) -> float:
    """Parameter estimate used in the implementation plan (projections counted as at k = 8)."""
    dt, dc = cfg.d_tok, cfg.d_core
    return (
        12 * dt**2 * cfg.enc_layers
        + 16 * dt**2 * cfg.dec_layers
        + cfg.vocab * dt
        + 12 * dc**2 * cfg.core_layers
        + 10 * dt * dc
    )


FOLD_S = CompressedConfig(d_tok=320, enc_layers=2, dec_layers=4, d_core=512, core_layers=12)
FOLD_M = CompressedConfig(d_tok=384, enc_layers=4, dec_layers=4, d_core=768, core_layers=16)
