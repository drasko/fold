"""Trainer for the reasoning track (plan phase R and cycles).

    python -m fold.train_reasoning configs/reasoning/smoke_v1.yaml [--resume] [--set key=value ...]

Two kinds of model:
- latent: the StepJEPA-style model in fold/models/reasoning.py, with objective jepa = mse (V1),
  energy (V2) or none (the no-JEPA control);
- written: the written-reasoning control, a character-level token model that writes every step.

Evaluation reports answer accuracy per test split and per depth. For latent models it also
reports how many latent steps were used, and decodes the predicted latents to check whether the
"thoughts" are correct steps (plan section 9.4).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import yaml

from .config import apply_overrides
from .data.reasoning import arithmetic, deduction
from .data.reasoning.common import LazyProblems, Problem, read_jsonl
from .data.reasoning.encode import (
    ANS,
    EOS,
    PAD,
    SEP,
    VOCAB,
    collate,
    decode,
    encode,
    written_text,
)
from .device import (
    autocast,
    gpu_count,
    peak_rss_mb,
    pick_device,
    rng_state,
    set_rng_state,
)
from .models.build import count_params
from .models.reasoning import ReasoningConfig, ReasoningModel, ReasoningObjective
from .models.token import TokenConfig, TokenLM
from .train import git_commit, lr_at, make_optimizer

TASKS = {"arithmetic": arithmetic, "deduction": deduction}
TEST_SPLITS = ("test_id", "test_ood1", "test_ood2")


def load_split(cfg: dict[str, Any], split: str) -> list[Problem]:
    d = cfg["data"]
    return read_jsonl(Path(d["dir"]) / f"{d['task']}_{d['order']}_{split}.jsonl")


# ---------------------------------------------------------------- written control
def written_batch(problems: list[Problem]) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids and a mask of positions whose prediction is trained (the model's own output)."""
    seqs = [written_text(p) for p in problems]
    L = max(len(s) for s, _ in seqs)
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    train_mask = torch.zeros(len(seqs), L, dtype=torch.bool)
    for i, (s, start) in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        train_mask[i, start : len(s)] = True
    return ids, train_mask


def written_loss(model: TokenLM, problems: list[Problem], device: str) -> tuple[torch.Tensor, dict[str, float]]:
    ids, m = written_batch(problems)
    ids, m = ids.to(device), m.to(device)
    logp = model(ids)["logp"]
    nll = -logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    loss = nll[m].mean()
    return loss, {"loss": loss.item()}


@torch.no_grad()
def written_solve(model: TokenLM, problems: list[Problem], device: str, max_new: int) -> dict[str, Any]:
    """Greedy generation; recomputes the full sequence each token (inspection-grade speed)."""
    prompts = [encode(p.problem) + [SEP] for p in problems]
    seqs = [list(p) for p in prompts]
    finished = [False] * len(seqs)
    for _ in range(max_new):
        # Position n predicts token n from tokens before it, so leave one padded slot at the end.
        L = max(len(s) for s in seqs) + 1
        ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
        logp = model(ids.to(device))["logp"]
        for i, s in enumerate(seqs):
            if finished[i]:
                continue
            nxt = int(logp[i, len(s)].argmax())
            s.append(nxt)
            finished[i] = nxt == EOS
        if all(finished):
            break
    answers, n_steps = [], []
    for s, p in zip(seqs, prompts):
        out = s[len(p) :]
        if ANS in out:
            a = out[out.index(ANS) + 1 :]
            answers.append(decode(a[: a.index(EOS)] if EOS in a else a))
        else:
            answers.append("")
        n_steps.append(out.count(SEP))
    return {"answers": answers, "n_steps": n_steps}


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, kind: str, problems: list[Problem], ecfg: dict[str, Any], task: str, device: str) -> dict[str, Any]:
    model.eval()
    checker = TASKS[task]
    by_depth: dict[int, list[bool]] = defaultdict(list)
    step_err, thought_ok, thought_n = [], 0, 0
    bs = ecfg.get("batch_size", 64)
    for i in range(0, len(problems), bs):
        chunk = problems[i : i + bs]
        if kind == "latent":
            x = collate(chunk).x.to(device)
            out = model.solve(x, max_steps=ecfg.get("max_steps", 24))
            if thought_n < ecfg.get("n_thoughts", 64):
                for p, th in zip(chunk, model.read_thoughts(out["latents"], out["n_steps"])):
                    thought_ok += bool(checker.check_steps(p, th))
                    thought_n += 1
        else:
            out = written_solve(model, chunk, device, ecfg.get("max_new", 400))
        for p, a, n in zip(chunk, out["answers"], out["n_steps"]):
            by_depth[p.depth].append(checker.check_answer(p, a))
            step_err.append(n - p.depth)
    model.train()
    flat = [ok for v in by_depth.values() for ok in v]
    res = {
        "acc": sum(flat) / len(flat),
        "acc_by_depth": {d: round(sum(v) / len(v), 4) for d, v in sorted(by_depth.items())},
        "mean_step_error": sum(step_err) / len(step_err),
    }
    if thought_n:
        res["thoughts_correct"] = thought_ok / thought_n
    return res


# ---------------------------------------------------------------- training
def build(cfg: dict[str, Any]) -> tuple[torch.nn.Module, str]:
    m = dict(cfg["model"])
    kind = m.pop("kind")
    if kind == "latent":
        return ReasoningModel(ReasoningConfig(**m)), kind
    if kind == "written":
        return TokenLM(TokenConfig(vocab=VOCAB, **m)), kind
    raise ValueError(kind)


def train(cfg: dict[str, Any], resume: bool = False) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg.get("seed", 0)
    device = pick_device(cfg)
    torch.manual_seed(seed)
    model, kind = build(cfg)
    model.to(device)
    obj = ReasoningObjective.from_dict(cfg.get("objective")) if kind == "latent" else None
    if obj is not None and (obj.jepa == "energy") != (model.cfg.noise_dim > 0):
        raise ValueError("the energy loss (V2) needs model.noise_dim > 0, and the other objectives need 0")
    ocfg, ecfg, task = cfg["optim"], cfg.get("eval", {}), cfg["data"]["task"]
    opt = make_optimizer(list(model.parameters()), ocfg)
    d = cfg["data"]
    train_set = LazyProblems(Path(d["dir"]) / f"{d['task']}_{d['order']}_train.jsonl")
    # Intermediate evaluations use `n` problems per test split, for the learning curve; the last one uses
    # `final_n`, for the reported accuracy and its interval (plan 10.4).
    n_eval, n_final = ecfg.get("n", 500), ecfg.get("final_n", ecfg.get("n", 500))
    tests = {s: load_split(cfg, s)[: max(n_eval, n_final)] for s in TEST_SPLITS}
    gen = torch.Generator().manual_seed(seed)
    step, elapsed = 0, 0.0
    ckpt = out / "ckpt.pt"
    if resume and ckpt.exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        gen.set_state(st["data_rng"])
        torch.set_rng_state(st["torch_rng"])
        set_rng_state(device, st.get("device_rng"))
        step, elapsed = st["step"], st["elapsed"]
    else:
        (out / "metrics.jsonl").unlink(missing_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    amp = autocast(device, cfg)
    accum = ocfg.get("accum", 1)  # micro-batches of batch_size per optimiser step
    metrics = open(out / "metrics.jsonl", "a")
    t0 = time.time()
    last: dict[str, Any] = {}
    clipped = seen = 0  # steps whose gradient hit the clipping limit, since the last log line
    eval_s = 0.0  # time spent evaluating in this process

    def save() -> None:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "data_rng": gen.get_state(),
                    "torch_rng": torch.get_rng_state(), "device_rng": rng_state(device), "step": step, "elapsed": elapsed + time.time() - t0}, ckpt)

    while step < ocfg["steps"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, ocfg)
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            idx = torch.randint(0, len(train_set), (ocfg["batch_size"],), generator=gen).tolist()
            problems = [train_set[i] for i in idx]
            with amp:
                if kind == "latent":
                    loss, logs = model.losses(collate(problems).to(device), obj, step)
                else:
                    loss, logs = written_loss(model, problems, device)
            (loss / accum).backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), ocfg.get("grad_clip", 1.0)).item()
        clipped += gnorm > ocfg.get("grad_clip", 1.0)
        seen += 1
        opt.step()
        step += 1
        if step % cfg.get("log_every", 50) == 0 or step == ocfg["steps"]:
            last = {"step": step, "lr": opt.param_groups[0]["lr"], "grad_norm": gnorm,
                    "clipped_frac": clipped / seen, **logs, "wall_s": round(elapsed + time.time() - t0, 1)}
            clipped = seen = 0
            if step % ecfg.get("every", 1000) == 0 or step == ocfg["steps"]:
                te = time.time()
                n = n_final if step == ocfg["steps"] else n_eval
                for s, probs in tests.items():
                    last[s] = evaluate(model, kind, probs[:n], ecfg, task, device)
                    last[s]["n"] = len(probs[:n])
                last["eval_s"] = round(time.time() - te, 1)
                eval_s += last["eval_s"]
            last["peak_rss_mb"] = peak_rss_mb()
            metrics.write(json.dumps(last) + "\n")
            metrics.flush()
            print(json.dumps(last), flush=True)
        if step % cfg.get("ckpt_every", 1000) == 0 or step == ocfg["steps"]:
            save()
    metrics.close()
    wall = elapsed + time.time() - t0
    n_dev = gpu_count(device)
    record = {"config": cfg, "git_commit": git_commit(), "seed": seed, "params_model": count_params(model),
              "device": device, "wall_hours": wall / 3600, "gpu_hours": wall / 3600 * n_dev,
              "problems_seen": step * ocfg["batch_size"] * accum, "eval_hours_this_process": eval_s / 3600,
              "peak_rss_mb": peak_rss_mb(), "final": last}
    (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    train(apply_overrides(yaml.safe_load(args.config.read_text()), args.set), resume=args.resume)


if __name__ == "__main__":
    main()
