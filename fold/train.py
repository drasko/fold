"""Trainer for every Fold text model.

    python -m fold.train configs/smoke_token.yaml [--resume] [--set optim.steps=100 ...]

Each run directory holds:
    config.yaml   the exact configuration used
    metrics.jsonl one line per log step
    ckpt.pt       latest checkpoint (model, objective, optimiser, data and RNG state)
    run.json      the run record required by plan section 4: config, git commit, seed,
                  data digest, device hours and final metrics
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .data.text import file_digest
from .models.build import Objective, build_model, count_params


class TokenStream:
    """Random fixed-length windows from a uint16 shard, driven by a seeded generator."""

    def __init__(self, path: str | Path, seq_len: int, seed: int):
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.gen = torch.Generator().manual_seed(seed)

    def batch(self, batch_size: int) -> torch.Tensor:
        starts = torch.randint(0, len(self.data) - self.seq_len, (batch_size,), generator=self.gen)
        return torch.from_numpy(np.stack([self.data[s : s + self.seq_len] for s in starts.tolist()]).astype(np.int64))

    def fixed_batches(self, batch_size: int, n_batches: int) -> list[torch.Tensor]:
        """Evenly spaced windows, identical for every model: used for evaluation."""
        n = batch_size * n_batches
        starts = np.linspace(0, len(self.data) - self.seq_len - 1, n).astype(np.int64)
        windows = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        return list(torch.from_numpy(windows).split(batch_size))


def lr_at(step: int, cfg: dict[str, Any]) -> float:
    """Linear warm-up, then cosine decay to `min_lr_frac` of the peak."""
    peak, warm, total = cfg["lr"], cfg.get("warmup", 0), cfg["steps"]
    if step < warm:
        return peak * (step + 1) / warm
    frac = (step - warm) / max(1, total - warm)
    floor = cfg.get("min_lr_frac", 0.1)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))


def make_optimizer(params: list[torch.nn.Parameter], cfg: dict[str, Any]) -> torch.optim.Optimizer:
    decay = [p for p in params if p.dim() >= 2]
    no_decay = [p for p in params if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": cfg.get("weight_decay", 0.1)}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg.get("betas", (0.9, 0.95))), eps=1e-8)


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-commit"


@torch.no_grad()
def evaluate(model: torch.nn.Module, batches: list[torch.Tensor], device: str) -> float:
    """Mean held-out token loss in nats."""
    model.eval()
    total, count = 0.0, 0
    for b in batches:
        b = b.to(device)
        logp = model(b)["logp"]
        total += -logp.gather(-1, b.unsqueeze(-1)).sum().item()
        count += b.numel()
    model.train()
    return total / count


def apply_overrides(cfg: dict[str, Any], sets: list[str]) -> dict[str, Any]:
    for s in sets:
        key, val = s.split("=", 1)
        node = cfg
        *path, last = key.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(val)
    return cfg


def train(cfg: dict[str, Any], resume: bool = False) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg.get("seed", 0)
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu" and cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    torch.manual_seed(seed)

    model = build_model(cfg["model"]).to(device)
    objective = Objective(model, cfg.get("objective")).to(device)
    params = list(model.parameters()) + list(objective.parameters())
    ocfg = cfg["optim"]
    opt = make_optimizer(params, ocfg)
    dcfg = cfg["data"]
    train_data = TokenStream(dcfg["train"], dcfg["seq_len"], seed)
    val_batches = TokenStream(dcfg["val"], dcfg["seq_len"], seed).fixed_batches(
        dcfg.get("eval_batch", ocfg["batch_size"]), dcfg.get("eval_batches", 8)
    )
    step, elapsed = 0, 0.0
    ckpt = out / "ckpt.pt"
    if resume and ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        objective.load_state_dict(state["objective"])
        opt.load_state_dict(state["opt"])
        train_data.gen.set_state(state["data_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        step, elapsed = state["step"], state["elapsed"]
    else:
        (out / "metrics.jsonl").unlink(missing_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else torch.autocast("cpu", enabled=False)
    log_every, eval_every = cfg.get("log_every", 10), cfg.get("eval_every", 100)
    ckpt_every = cfg.get("ckpt_every", 500)
    metrics_f = open(out / "metrics.jsonl", "a")
    tokens_per_step = ocfg["batch_size"] * dcfg["seq_len"]
    last: dict[str, Any] = {}
    clipped = seen = 0  # steps whose gradient hit the clipping limit, since the last log line
    t0 = time.time()

    def save() -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "objective": objective.state_dict(),
                "opt": opt.state_dict(),
                "data_rng": train_data.gen.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device.startswith("cuda") else None,
                "step": step,
                "elapsed": elapsed + time.time() - t0,
            },
            ckpt,
        )

    while step < ocfg["steps"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, ocfg)
        batch = train_data.batch(ocfg["batch_size"]).to(device)
        with amp:
            loss, logs = objective(model, batch, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, ocfg.get("grad_clip", 1.0)).item()
        clipped += gnorm > ocfg.get("grad_clip", 1.0)
        seen += 1
        opt.step()
        step += 1
        if step % log_every == 0 or step == ocfg["steps"]:
            wall = elapsed + time.time() - t0
            last = {"step": step, "lr": opt.param_groups[0]["lr"], "grad_norm": gnorm,
                    "clipped_frac": clipped / seen, **logs,
                    "tokens": step * tokens_per_step, "wall_s": round(wall, 1)}
            clipped = seen = 0
            if step % eval_every == 0 or step == ocfg["steps"]:
                last["val_loss"] = evaluate(model, val_batches, device)
                last.update(objective.monitor(model, val_batches[0].to(device)))
            metrics_f.write(json.dumps(last) + "\n")
            metrics_f.flush()
            print(json.dumps(last), flush=True)
        if step % ckpt_every == 0 or step == ocfg["steps"]:
            save()
    metrics_f.close()

    wall = elapsed + time.time() - t0
    n_dev = torch.cuda.device_count() if device.startswith("cuda") else 0
    record = {
        "config": cfg,
        "git_commit": git_commit(),
        "seed": seed,
        "data_digest": {"train": file_digest(Path(dcfg["train"])), "val": file_digest(Path(dcfg["val"]))},
        "params_model": count_params(model),
        "params_objective": count_params(objective),
        "device": device,
        "wall_hours": wall / 3600,
        "gpu_hours": wall / 3600 * n_dev,
        "tokens": step * tokens_per_step,
        "final": last,
    }
    (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. optim.steps=100")
    args = ap.parse_args()
    cfg = apply_overrides(yaml.safe_load(args.config.read_text()), args.set)
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
