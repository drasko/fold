"""Frozen-model JEPA test, part 2: train a small JEPA predictor on saved states (CPU, 1.5 GB).

    .venv/bin/python scripts/frozen_jepa.py data/frozen/ts33m runs/frozen/final-v1 --layer final --form mse

From the state after token t, predict the state after token t + j, for j = 1, 2, 4, 8. The states come
from a frozen language model, so they cannot collapse and need no regulariser. States are standardised
per dimension, and scores are the share of variation explained (R2): 0 is no better than always
predicting the average state, and 1 is perfect.

Pass rule, fixed before the first run: on unseen stories, R2 beats every simple guess at every horizon,
with a 95% interval over stories above zero. The simple guesses are
  average   the mean state
  copy      the state now
  scaled    the state now, with the best scale for each dimension
  word      the average future state after the current word, ignoring everything before it
Also reported, but not simple guesses: "linear" (the best linear map, fitted exactly) and "rollout"
(the mean of 8 continuations sampled from the language model itself, which needs running it j times).
The rollouts also give the estimated ceiling: their error, corrected for averaging only 8 samples.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fold.device import peak_rss_mb  # noqa: E402
from fold.losses.jepa import energy_loss, mse_loss  # noqa: E402
from fold.models.predictor import Predictor  # noqa: E402

HORIZONS, D, FIRST = (1, 2, 4, 8), 768, 4  # FIRST: earliest position used in a story


class Split:
    def __init__(self, folder: Path, name: str, layer: str):
        self.offs = np.load(folder / f"{name}_offsets.npy")
        self.tokens = np.load(folder / f"{name}_tokens.npy").astype(np.int64)
        self.h = np.memmap(folder / f"{name}_{layer}.f16", dtype=np.float16, mode="r").reshape(-1, D)
        self.n = len(self.offs) - 1

    def story(self, s: int) -> tuple[torch.Tensor, np.ndarray]:
        a, b = self.offs[s], self.offs[s + 1]
        return torch.from_numpy(np.asarray(self.h[a:b], dtype=np.float32)), self.tokens[a:b]


def sample(split: Split, stories, per_story: int, rng) -> tuple:
    """Positions t, spread over stories: x [N, D], targets [N, 4, D], token at t, tokens at t+j+1, story."""
    xs, ys, now, nxt, sid = [], [], [], [], []
    for s in stories:
        h, tok = split.story(s)
        hi = len(tok) - max(HORIZONS) - 1
        t = np.sort(rng.choice(np.arange(FIRST, hi), size=min(per_story, hi - FIRST), replace=False))
        xs.append(h[t])
        ys.append(torch.stack([h[t + j] for j in HORIZONS], 1))
        now.append(tok[t])
        nxt.append(np.stack([tok[t + j + 1] for j in HORIZONS], 1))
        sid.append(np.full(len(t), s))
    return torch.cat(xs), torch.cat(ys), np.concatenate(now), np.concatenate(nxt), np.concatenate(sid)


def fit_simple(train: Split, mean, std, rng):
    """Word table, per-dimension scale and exact linear map, from streamed sums over training stories."""
    vocab = int(train.tokens.max()) + 1
    words, idx = np.unique(train.tokens, return_inverse=True)
    W = len(words)
    remap = np.full(50257, -1)
    remap[words] = np.arange(W)
    cnt = np.zeros(W)
    table = np.zeros((4, W, D), dtype=np.float32)
    xx, xy = torch.zeros(D, D, dtype=torch.float64), torch.zeros(4, D, D, dtype=torch.float64)
    n = 0
    for s in range(train.n):
        h, tok = train.story(s)
        h = (h - mean) / std
        hi = len(tok) - max(HORIZONS)
        t = np.arange(FIRST, hi)
        x, w = h[t], remap[tok[t]]
        np.add.at(cnt, w, 1)
        xx += (x.T @ x).double()
        for k, j in enumerate(HORIZONS):
            y = h[t + j]
            xy[k] += (x.T @ y).double()
            np.add.at(table[k], w, y.numpy())
        n += len(t)
    scale = torch.stack([torch.diagonal(xy[k]) / torch.diagonal(xx) for k in range(4)]).float()
    lin = torch.linalg.solve(xx + 1e-3 * n * torch.eye(D, dtype=torch.float64), xy).float()
    table /= (cnt + 5)[None, :, None]  # shrink rare words towards the average
    del vocab, idx
    return {"scale": scale, "lin": lin, "table": torch.from_numpy(table), "remap": remap}


def simple_preds(simple, x, now):
    r = simple["remap"][now]
    table = simple["table"][:, torch.from_numpy(np.where(r < 0, 0, r))].clone()
    table[:, torch.from_numpy(r < 0)] = 0
    return {"average": torch.zeros(len(x), 4, D), "copy": x[:, None].expand(-1, 4, -1),
            "scaled": x[:, None] * simple["scale"][None], "word": table.transpose(0, 1),
            "linear": torch.einsum("nd,kde->nke", x, simple["lin"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--layer", choices=["final", "mid"], default="final")
    ap.add_argument("--form", choices=["mse", "energy"], default="mse")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "metrics.jsonl", "w")

    def emit(**m):
        log.write(json.dumps(m) + "\n")
        log.flush()
        print(json.dumps(m), flush=True)

    t0 = time.time()
    train, val, test = (Split(args.data, n, args.layer) for n in ("train", "val", "test"))
    n, s1, s2 = 0, torch.zeros(D, dtype=torch.float64), torch.zeros(D, dtype=torch.float64)
    for s in range(train.n):
        h = train.story(s)[0][FIRST:].double()
        n, s1, s2 = n + len(h), s1 + h.sum(0), s2 + (h * h).sum(0)
    mean = (s1 / n).float()
    std = ((s2 / n) - (s1 / n) ** 2).sqrt().float()
    rng = np.random.default_rng(args.seed)
    simple = fit_simple(train, mean, std, rng)
    emit(event="simple guesses fitted", seconds=round(time.time() - t0), peak_rss_mb=peak_rss_mb())

    std_ = lambda h: (h - mean) / std  # noqa: E731
    noise = 64 if args.form == "energy" else 0
    model = Predictor(D, max_horizon=max(HORIZONS), noise_dim=noise)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    def predict(x, n_samples):
        return torch.stack([model(x, j, n_samples) for j in HORIZONS], 1)  # [N, 4, S, D]

    @torch.no_grad()
    def mean_pred(x):
        out = [predict(c, 16 if noise else 1).mean(2) for c in x.split(256)]
        return torch.cat(out)

    vx, vy, *_ = sample(val, range(val.n), 10, np.random.default_rng(7))
    vx, vy = std_(vx), std_(vy)
    best, best_state = 1e9, None
    per = 32
    for step in range(args.steps):
        frac = step / args.steps
        lr = args.lr * min(1, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        stories = rng.choice(train.n, size=args.batch // per, replace=False)
        x, y, *_ = sample(train, stories, per, rng)
        pred, y = predict(std_(x), args.samples if noise else 1), std_(y)
        loss = energy_loss(pred, y) if noise else mse_loss(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 250 == 0 or step + 1 == args.steps:
            err = ((mean_pred(vx) - vy) ** 2).mean((0, 2))
            v = err.mean().item()
            emit(step=step + 1, loss=round(loss.item(), 4), val_r2=[round(1 - e / b, 4) for e, b in
                 zip(err.tolist(), (vy**2).mean((0, 2)).tolist())], wall_s=round(time.time() - t0), peak_rss_mb=peak_rss_mb())
            if v < best:
                best, best_state = v, {k: p.clone() for k, p in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save({"model": best_state, "mean": mean, "std": std, "args": vars(args) | {"data": str(args.data), "out": str(args.out)}},
               args.out / "predictor.pt")

    # ---- test, per story so that intervals are over stories
    names = ["average", "copy", "scaled", "word", "linear", "jepa"]
    sse = {k: np.zeros((test.n, 4)) for k in names}
    hits = {k: np.zeros(4) for k in names}
    nll = {k: np.zeros(4) for k in [*names, "true state"]}
    es = {"jepa": np.zeros(4)}
    wte = torch.from_numpy(np.load(args.data / "wte.npy").astype(np.float32)) if args.layer == "final" else None
    n_ret = n_nll = n_tot = 0
    trng = np.random.default_rng(11)
    for a in range(0, test.n, 50):
        x, y, now, nxt, sid = sample(test, range(a, min(a + 50, test.n)), 20, trng)
        x, y = std_(x), std_(y)
        preds = {**simple_preds(simple, x, now), "jepa": mean_pred(x)}
        n_tot += len(x)
        for k, p in preds.items():
            np.add.at(sse[k], sid, ((p - y) ** 2).mean(-1).numpy())
        with torch.no_grad():
            for c, yc in zip(x.split(256), y.split(256)):
                pr = predict(c, 8 if noise else 1)
                f = (pr - yc[:, :, None]).norm(dim=-1).mean(-1)
                sp = 0
                if noise:
                    sp = torch.cdist(pr.flatten(0, 1), pr.flatten(0, 1)).sum((-1, -2)).view(len(c), 4) / (8 * 7)
                es["jepa"] += ((2 * f - sp) / D**0.5).sum(0).numpy()
        # Retrieval: pick the true future state out of 50, each from a different story.
        one = np.array([np.flatnonzero(sid == s)[trng.integers((sid == s).sum())] for s in np.unique(sid)])
        for k, p in preds.items():
            for j in range(4):
                hits[k][j] += (torch.cdist(p[one, j], y[one, j]).argmin(1) == torch.arange(len(one))).sum().item()
        n_ret += len(one)
        # What the predicted state says about the next word, read by the language model's own output layer.
        if wte is not None:
            sub = trng.choice(len(x), 40, replace=False)
            for k, p in {**preds, "true state": y}.items():
                for j in range(4):
                    lp = ((p[sub, j] * std + mean) @ wte.T).log_softmax(-1)
                    nll[k][j] -= lp.gather(-1, torch.from_numpy(nxt[sub, j])[:, None]).sum().item()
            n_nll += len(sub)
    base = sse["average"]
    r2 = {k: (1 - v.sum(0) / base.sum(0)).round(4).tolist() for k, v in sse.items()}
    boot = np.random.default_rng(3).integers(0, test.n, (2000, test.n))
    ci = {}
    for k in ("average", "copy", "scaled", "word", "linear"):
        diff = np.stack([(sse[k][b].sum(0) - sse["jepa"][b].sum(0)) / base[b].sum(0) for b in boot])
        ci[k] = np.percentile(diff, [2.5, 97.5], axis=0).T.round(4).tolist()
    passed = all(lo > 0 for k in ("average", "copy", "scaled", "word") for lo, _ in ci[k])

    # ---- ceiling, at the rollout positions
    ro = np.load(args.data / "rollouts.npz")
    pos, roll = ro["pos"], std_(torch.from_numpy(ro[args.layer].astype(np.float32)))  # [C, S, 4, D]
    hs, ys, nows = [], [], []
    for s, t in enumerate(pos):
        h, tok = test.story(s)
        hs.append(h[t])
        ys.append(torch.stack([h[t + j] for j in HORIZONS]))
        nows.append(tok[t])
    x, y = std_(torch.stack(hs)), std_(torch.stack(ys))
    preds = {**simple_preds(simple, x, np.array(nows)), "jepa": mean_pred(x), "rollout": roll.mean(1)}
    b = (y**2).mean((0, 2))
    r2_at = {k: (1 - ((p - y) ** 2).mean((0, 2)) / b).numpy().round(4).tolist() for k, p in preds.items()}
    S = roll.shape[1]
    err = ((roll.mean(1) - y) ** 2).mean((0, 2)) / (1 + 1 / S)
    r2_at["ceiling"] = (1 - err / b).numpy().round(4).tolist()

    res = {"layer": args.layer, "form": args.form, "horizons": HORIZONS, "test_positions": n_tot, "r2": r2, "jepa_minus": ci,
           "passed": passed, "retrieval_of_50": {k: (v / n_ret).round(3).tolist() for k, v in hits.items()},
           "next_word_nll": {k: (v / n_nll).round(3).tolist() for k, v in nll.items()} if n_nll else None,
           "energy_score": {k: (v / n_tot).round(4).tolist() for k, v in es.items()}, "r2_at_rollouts": r2_at,
           "params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - t0), "peak_rss_mb": peak_rss_mb()}
    (args.out / "result.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
