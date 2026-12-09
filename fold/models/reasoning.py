"""Latent reasoning model (plan section 5.1), following the StepJEPA design (arXiv 2611.40377).

Parts:
- Step encoder: turns the text of one reasoning step into K latent vectors z (LayerNorm, no
  learned parameters, so their scale is fixed).
- Backbone: a causal Transformer over [problem characters][latent blocks][answer characters].
  Block t (1-based) receives the latents of step t-1 (a learned "begin" block for t = 1); its
  output predicts step t through the JEPA predictor, and a halting head says whether the
  reasoning is complete. The K slots of a block see each other; everything else is causal.
- Step decoder: turns latents back into step text, so predicted thoughts can be read.
- Answer: written by the backbone after the latent blocks, one character at a time.

Training (`losses`) combines, as in StepJEPA: the JEPA loss (switched off for the no-JEPA
control), decoding of true and predicted latents, the halting loss, the answer loss and SIGReg,
over `rollout` passes in which later passes feed the predictor its own previous predictions.
Inference (`solve`) rolls out entirely in latent space and only writes the answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.reasoning.encode import ANS, BOS, EOS, PAD, VOCAB, Batch, decode
from ..losses.jepa import energy_loss, mse_loss, regularise
from .layers import Attention, Block, RMSNorm, Rotary, causal_mask
from .predictor import Predictor
from .token import init_weights


@dataclass
class ReasoningConfig:
    vocab: int = VOCAB
    d: int = 384
    layers: int = 8
    head_dim: int = 64
    d_step: int = 256
    enc_layers: int = 2
    dec_layers: int = 2
    slots: int = 2  # latent vectors per step (K)
    noise_dim: int = 0  # > 0 makes the predictor stochastic (variant V2)
    max_len: int = 2048
    max_step_len: int = 64
    jitter: int = 32  # random offset added to latent and answer positions in training


@dataclass
class ReasoningObjective:
    jepa: str = "mse"  # "mse" (V1), "energy" (V2) or "none" (no-JEPA control)
    jepa_weight: float = 1.0
    samples: int = 8  # predictor samples for the energy loss
    dec_weight: float = 1.0
    regulariser: str = "sigreg"  # collapse regulariser: "sigreg" or "visreg"
    sigreg_weight: float = 0.1  # weight of the chosen regulariser (name kept for old configs)
    sigreg_slices: int = 256
    rollout: int = 2  # passes; pass 1 is teacher-forced, later passes feed back predictions

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> ReasoningObjective:
        return cls(**(d or {}))


def _no_param_norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],))


class StepEncoder(nn.Module):
    def __init__(self, cfg: ReasoningConfig):
        super().__init__()
        ds = cfg.d_step
        self.emb = nn.Embedding(cfg.vocab, ds)
        rot = Rotary(cfg.head_dim, cfg.max_step_len + 2)
        self.blocks = nn.ModuleList(Block(ds, cfg.head_dim, rot) for _ in range(cfg.enc_layers))
        self.norm = RMSNorm(ds)
        self.queries = nn.Parameter(torch.randn(cfg.slots, ds) * 0.02)
        self.pool = Attention(ds, cfg.head_dim)
        self.out = nn.Linear(ds, cfg.d, bias=False)

    def forward(self, steps: torch.Tensor) -> torch.Tensor:
        """steps: [N, Ls] -> z: [N, K, d]."""
        N, Ls = steps.shape
        mask = (steps != PAD)[:, None, None, :]
        x = self.emb(steps)
        pos = torch.arange(Ls, device=steps.device)
        for blk in self.blocks:
            x = blk(x, mask, pos)
        x = self.norm(x)
        pooled = self.pool(self.queries.expand(N, -1, -1).to(x.dtype), mask, kv=x)
        return _no_param_norm(self.out(pooled).float())


class StepDecoder(nn.Module):
    def __init__(self, cfg: ReasoningConfig):
        super().__init__()
        ds = cfg.d_step
        self.emb = nn.Embedding(cfg.vocab, ds)
        self.mem = nn.Linear(cfg.d, ds, bias=False)
        rot = Rotary(cfg.head_dim, cfg.max_step_len + 2)
        self.blocks = nn.ModuleList(Block(ds, cfg.head_dim, rot, cross=True) for _ in range(cfg.dec_layers))
        self.norm = RMSNorm(ds)

    def logits(self, latents: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        L = inp.shape[1]
        x = self.emb(inp)
        mem = self.mem(latents.to(x.dtype))
        pos = torch.arange(L, device=inp.device)
        mask = causal_mask(L, inp.device)
        for blk in self.blocks:
            x = blk(x, mask, pos, mem=mem)
        return self.norm(x) @ self.emb.weight.T

    def loss(self, latents: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        """Mean cross-entropy of reconstructing step text (plus EOS) from latents [N, K, d]."""
        N, Ls = steps.shape
        lengths = (steps != PAD).sum(1)
        inp = torch.cat([torch.full((N, 1), BOS, device=steps.device), steps], dim=1)
        tgt = torch.cat([steps, torch.full((N, 1), PAD, device=steps.device)], dim=1)
        tgt[torch.arange(N), lengths] = EOS
        return F.cross_entropy(self.logits(latents, inp).flatten(0, 1).float(), tgt.flatten(), ignore_index=PAD)

    @torch.no_grad()
    def greedy(self, latents: torch.Tensor, max_len: int = 48) -> list[str]:
        N = latents.shape[0]
        seq = torch.full((N, 1), BOS, device=latents.device)
        for _ in range(max_len):
            nxt = self.logits(latents, seq)[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
            if (seq == EOS).any(1).all():
                break
        out = []
        for row in seq[:, 1:].tolist():
            out.append(decode(row[: row.index(EOS)] if EOS in row else row))
        return out


class ReasoningModel(nn.Module):
    def __init__(self, cfg: ReasoningConfig):
        super().__init__()
        self.cfg = cfg
        d, K = cfg.d, cfg.slots
        self.encoder = StepEncoder(cfg)
        self.decoder = StepDecoder(cfg)
        self.emb = nn.Embedding(cfg.vocab, d)
        self.role = nn.Embedding(3, d)  # problem, latent, answer
        self.slot = nn.Embedding(K, d)
        self.begin = nn.Parameter(torch.randn(K, d))
        self.lat_in = nn.Linear(d, d, bias=False)
        rot = Rotary(cfg.head_dim, cfg.max_len + cfg.jitter + 1)
        self.blocks = nn.ModuleList(Block(d, cfg.head_dim, rot) for _ in range(cfg.layers))
        self.norm = RMSNorm(d)
        self.halt = nn.Linear(d, 1)
        self.predictor = Predictor(d, max_horizon=1, noise_dim=cfg.noise_dim)
        init_weights(self)
        nn.init.normal_(self.begin, std=1.0)  # same scale as normalised latents

    # ------------------------------------------------------------------ backbone
    def backbone(
        self,
        x: torch.Tensor,  # [B, Lx]
        lat: torch.Tensor,  # [B, Tb, K, d] input latents of each block
        n_blocks: torch.Tensor,  # [B] number of valid blocks
        ans: torch.Tensor | None,  # [B, La] answer-region input, starting with ANS
        jitter: torch.Tensor | None = None,  # [B] position offset for latent and answer regions
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, Lx = x.shape
        Tb, K = lat.shape[1], lat.shape[2]
        dev = x.device
        parts = [self.emb(x) + self.role.weight[0]]
        slots = self.lat_in(lat.to(parts[0].dtype)) + self.slot.weight + self.role.weight[1]
        parts.append(slots.reshape(B, Tb * K, -1))
        groups = [torch.arange(Lx, device=dev), Lx + torch.arange(Tb, device=dev).repeat_interleave(K)]
        blk_valid = (torch.arange(Tb, device=dev)[None, :] < n_blocks[:, None]).repeat_interleave(K, dim=1)
        valid = [x != PAD, blk_valid]
        La = 0
        if ans is not None:
            La = ans.shape[1]
            parts.append(self.emb(ans) + self.role.weight[2])
            groups.append(Lx + Tb + torch.arange(La, device=dev))
            valid.append(ans != PAD)
        h = torch.cat(parts, dim=1)
        group = torch.cat(groups)
        valid = torch.cat(valid, dim=1)
        mask = ((group[None, :] <= group[:, None])[None] & valid[:, None, :])[:, None]  # [B, 1, L, L]
        pos = (valid.long().cumsum(1) - 1).clamp_min(0)  # positions skip padding
        if jitter is not None:
            pos = pos + jitter[:, None] * (torch.arange(h.shape[1], device=dev) >= Lx)[None]
        for blk in self.blocks:
            h = blk(h, mask, pos)
        h = self.norm(h)
        slot_out = h[:, Lx : Lx + Tb * K].reshape(B, Tb, K, -1)
        ans_out = h[:, Lx + Tb * K :] if ans is not None else None
        return slot_out, ans_out

    def halting_logits(self, slot_out: torch.Tensor) -> torch.Tensor:
        return self.halt(slot_out.mean(2)).squeeze(-1).float()

    def answer_logits(self, ans_out: torch.Tensor) -> torch.Tensor:
        return (ans_out @ self.emb.weight.T).float()

    # ------------------------------------------------------------------ training
    def losses(self, b: Batch, obj: ReasoningObjective, step: int = 0) -> tuple[torch.Tensor, dict[str, float]]:
        cfg = self.cfg
        dev = b.x.device
        B, K, d = b.x.shape[0], cfg.slots, cfg.d
        T = int(b.n_steps.max())
        z = self.encoder(b.steps)  # [N, K, d]
        Z = torch.zeros(B, T, K, d, device=dev, dtype=z.dtype)
        Z = Z.index_put((b.step_owner, b.step_index), z)
        step_valid = torch.arange(T, device=dev)[None, :] < b.n_steps[:, None]
        n_blocks = b.n_steps + 1
        ans_in = torch.cat([torch.full((B, 1), ANS, device=dev), b.answer[:, :-1]], dim=1)
        jitter = torch.randint(0, cfg.jitter + 1, (B,), device=dev) if self.training and cfg.jitter else None
        n_samples = obj.samples if obj.jepa == "energy" else 1

        lat = torch.cat([self.begin.expand(B, 1, K, d).to(Z.dtype), Z], dim=1)
        terms: dict[str, list[torch.Tensor]] = {k: [] for k in ("jepa", "pdec", "done", "ans", "sig_hat")}
        for r in range(obj.rollout):
            slot_out, ans_out = self.backbone(b.x, lat, n_blocks, ans_in, jitter)
            pred = self.predictor(slot_out[:, :T].float(), 1, n_samples)  # [B, T, K, S, d]
            z_hat = pred[..., 0, :]
            target = Z.detach()[step_valid]
            if obj.jepa == "mse":
                terms["jepa"].append(mse_loss(pred[step_valid], target))
            elif obj.jepa == "energy":
                terms["jepa"].append(energy_loss(pred[step_valid], target))
            terms["pdec"].append(self.decoder.loss(z_hat[b.step_owner, b.step_index], b.steps))
            hl = self.halting_logits(slot_out)
            blk_valid = torch.arange(T + 1, device=dev)[None, :] < n_blocks[:, None]
            done_tgt = (torch.arange(T + 1, device=dev)[None, :] == b.n_steps[:, None]).float()
            terms["done"].append(F.binary_cross_entropy_with_logits(hl[blk_valid], done_tgt[blk_valid]))
            terms["ans"].append(
                F.cross_entropy(self.answer_logits(ans_out).flatten(0, 1), b.answer.flatten(), ignore_index=PAD)
            )
            if obj.sigreg_weight:
                g = torch.Generator(device=dev).manual_seed(1000 * step + r + 1)
                terms["sig_hat"].append(regularise(obj.regulariser, z_hat[step_valid], obj.sigreg_slices, g))
            lat = torch.cat([self.begin.expand(B, 1, K, d).to(z_hat.dtype), z_hat], dim=1)

        mean = {k: torch.stack(v).mean() for k, v in terms.items() if v}
        rec = self.decoder.loss(z, b.steps)
        total = obj.dec_weight * (rec + mean["pdec"]) + mean["done"] + mean["ans"]
        logs = {"rec": rec.item(), **{k: v.item() for k, v in mean.items()}}
        if "jepa" in mean:
            total = total + obj.jepa_weight * mean["jepa"]
        if obj.sigreg_weight:
            sig_z = regularise(obj.regulariser, z, obj.sigreg_slices, torch.Generator(device=dev).manual_seed(step))
            total = total + obj.sigreg_weight * (sig_z + mean["sig_hat"])
            logs["sig_z"] = sig_z.item()
        logs["loss"] = total.item()
        return total, logs

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def solve(self, x: torch.Tensor, max_steps: int = 24, max_answer: int = 8) -> dict[str, Any]:
        """Roll out latent steps until the halting head fires, then write the answer."""
        B, K, d = x.shape[0], self.cfg.slots, self.cfg.d
        dev = x.device
        lat = self.begin.expand(B, 1, K, d).float()
        n_blocks = torch.ones(B, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        latents = []
        for t in range(max_steps + 1):
            slot_out, _ = self.backbone(x, lat, n_blocks, None)
            p_done = torch.sigmoid(self.halting_logits(slot_out)[:, t])
            done |= p_done > 0.5
            if bool(done.all()) or t == max_steps:
                break
            z_hat = self.predictor(slot_out[:, t].float(), 1, 1)[..., 0, :]
            latents.append(z_hat)
            lat = torch.cat([lat, z_hat[:, None]], dim=1)
            n_blocks = torch.where(done, n_blocks, n_blocks + 1)
        ans = torch.full((B, 1), ANS, device=dev)
        for _ in range(max_answer):
            _, ans_out = self.backbone(x, lat, n_blocks, ans)
            nxt = self.answer_logits(ans_out)[:, -1].argmax(-1, keepdim=True)
            ans = torch.cat([ans, nxt], dim=1)
            if (ans == EOS).any(1).all():
                break
        answers = []
        for row in ans[:, 1:].tolist():
            answers.append(decode(row[: row.index(EOS)] if EOS in row else row))
        return {"answers": answers, "n_steps": (n_blocks - 1).tolist(), "latents": latents}

    def read_thoughts(self, latents: list[torch.Tensor], n_steps: list[int]) -> list[list[str]]:
        """Decode predicted latents to text, for inspecting what the model 'thought'."""
        if not latents:
            return [[] for _ in n_steps]
        texts = [self.decoder.greedy(z) for z in latents]  # per step, per problem
        return [[texts[t][i] for t in range(n)] for i, n in enumerate(n_steps)]
