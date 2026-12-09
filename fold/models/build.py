"""Build models and the training objective from a configuration dictionary."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses.jepa import collapse_stats, energy_loss, horizon_pairs, mse_loss, regularise
from .compressed import CompressedConfig, CompressedLM
from .predictor import Predictor
from .token import TokenConfig, TokenLM


def build_model(cfg: dict[str, Any]) -> nn.Module:
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    if kind == "token":
        return TokenLM(TokenConfig(**cfg))
    if kind == "compressed":
        return CompressedLM(CompressedConfig(**cfg))
    raise ValueError(f"unknown model kind {kind!r}")


class Objective(nn.Module):
    """Token loss plus optional JEPA and SIGReg terms (PRD section 11).

    objective config:
        jepa: null | {form: mse | energy, weight, horizons: [1, 2], samples, noise_dim}
        sigreg | visreg: {weight, slices}
                                     (collapse regulariser on targets z; at most one; needs a
                                      compressed model)
        mtp: {weight, horizons: [2]} (control C+MTP: predict the tokens of block b + j - 1 from
                                      core state h_b with a linear head and the tied embeddings)

    Holds the JEPA predictor and MTP heads, so their parameters train with the model but are
    not counted as part of it.
    """

    def __init__(self, model: nn.Module, cfg: dict[str, Any] | None):
        super().__init__()
        cfg = cfg or {}
        self.jepa = cfg.get("jepa")
        regs = [k for k in ("sigreg", "visreg") if cfg.get(k)]
        if len(regs) > 1:
            raise ValueError("choose one collapse regulariser: sigreg or visreg")
        self.reg_kind = regs[0] if regs else None
        self.sig = cfg.get(self.reg_kind) if regs else None
        self.mtp = cfg.get("mtp")
        self.predictor = None
        if self.jepa or self.sig or self.mtp:
            assert isinstance(model, CompressedLM), "JEPA, SIGReg and MTP need a compressed model"
        if self.jepa:
            form = self.jepa["form"]
            assert form in ("mse", "energy"), form
            noise = self.jepa.get("noise_dim", 64) if form == "energy" else 0
            self.predictor = Predictor(
                model.cfg.d_core, max_horizon=max(self.jepa.get("horizons", [1])), noise_dim=noise
            )
        if self.mtp:
            c = model.cfg
            assert all(j >= 2 for j in self.mtp["horizons"]), "horizon 1 is the ordinary token loss"
            self.mtp_heads = nn.ModuleDict(
                {str(j): nn.Linear(c.d_core, c.k * c.d_tok, bias=False) for j in self.mtp["horizons"]}
            )

    def forward(self, model: nn.Module, tokens: torch.Tensor, step: int = 0) -> tuple[torch.Tensor, dict[str, float]]:
        out = model(tokens)
        token = F.nll_loss(out["logp"].flatten(0, 1), tokens.flatten())
        total = token
        logs = {"token": token.item()}
        if self.jepa:
            form = self.jepa["form"]
            n_samples = self.jepa.get("samples", 8) if form == "energy" else 1
            terms = []
            for j in self.jepa.get("horizons", [1]):
                hs, zt = horizon_pairs(out["h"].float(), out["z"], j)
                pred = self.predictor(hs, j, n_samples)
                terms.append(mse_loss(pred, zt) if form == "mse" else energy_loss(pred, zt))
            jl = torch.stack(terms).mean()
            total = total + self.jepa["weight"] * jl
            logs["jepa"] = jl.item()
        if self.mtp:
            B, n, _ = out["h"].shape
            k = model.cfg.k
            blocks = tokens.view(B, n, k)
            terms = []
            for j in self.mtp["horizons"]:
                s = j - 1
                if s >= n:
                    continue
                x = self.mtp_heads[str(j)](out["h"][:, : n - s]).view(B, n - s, k, -1)
                logits = (x @ model.emb.weight.T).float()
                terms.append(F.cross_entropy(logits.flatten(0, 2), blocks[:, s:].flatten()))
            ml = torch.stack(terms).mean()
            total = total + self.mtp["weight"] * ml
            logs["mtp"] = ml.item()
        if self.sig:
            g = torch.Generator(device=tokens.device).manual_seed(step)
            sl = regularise(self.reg_kind, out["z"], self.sig.get("slices", 256), g)
            total = total + self.sig["weight"] * sl
            logs[self.reg_kind] = sl.item()
        logs["loss"] = total.item()
        return total, logs

    @torch.no_grad()
    def monitor(self, model: nn.Module, tokens: torch.Tensor) -> dict[str, float]:
        out = model(tokens)
        return collapse_stats(out["z"]) if "z" in out else {}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
