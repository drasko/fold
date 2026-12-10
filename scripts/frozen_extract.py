"""Frozen-model JEPA test, part 1: run TinyStories-33M over stories and save its internal states.

    .venv-xpu/bin/python -I scripts/frozen_extract.py data/models/tinystories-33m \
        data/tinystories/TinyStories-valid.txt data/frozen/ts33m

The model is only run forwards. On the Intel GPU in 16-bit this fits in the 1.5 GB limit; an NVIDIA GPU
or the CPU is used when that is what PyTorch finds (neither is tested). The
stories are TinyStories' validation file, which the model was not trained on. Saved per split:
tokens, story offsets, and the states after block 2 of 4 ("mid") and after the last layer ("final").

It also saves "rollouts" for some test positions: the states reached by several continuations that
the model itself samples. Their spread shows how much of the future cannot be known, and so the best
score any predictor could reach.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

SPLITS = {"train": 4500, "val": 300, "test": 1000}
T, B, HORIZONS = 256, 16, (1, 2, 4, 8)  # T is the local-attention window, so local = global attention
CONTEXTS, SAMPLES = 256, 8
DEV = "cuda" if torch.cuda.is_available() else "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
DTYPE = torch.float32 if DEV == "cpu" else torch.float16


class Neo:
    """GPT-Neo, forward only."""

    def __init__(self, folder: Path):
        c = json.loads((folder / "config.json").read_text())
        self.L, self.H, self.W = c["num_layers"], c["num_heads"], c["hidden_size"]
        sd = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
        sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
        keep = lambda k, v: "masked" not in k and not k.startswith("lm_head") and not (k.endswith("attention.bias"))  # noqa: E731
        self.sd = {k: v.to(DTYPE).to(DEV) for k, v in sd.items() if keep(k, v)}

    @torch.inference_mode()
    def states(self, ids):
        s, W, H = self.sd, self.W, self.H
        n, t = ids.shape
        x = s["wte.weight"][ids] + s["wpe.weight"][:t]
        ln = lambda x, p: F.layer_norm(x, (W,), s[p + ".weight"], s[p + ".bias"])  # noqa: E731
        for i in range(self.L):
            p = f"h.{i}."
            a = ln(x, p + "ln_1")
            q, k, v = (F.linear(a, s[f"{p}attn.attention.{j}_proj.weight"]).view(n, t, H, W // H).transpose(1, 2) for j in "qkv")
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)  # GPT-Neo does not scale
            o = p + "attn.attention.out_proj"
            x = x + F.linear(y.transpose(1, 2).reshape(n, t, W), s[o + ".weight"], s[o + ".bias"])
            m = F.gelu(F.linear(ln(x, p + "ln_2"), s[p + "mlp.c_fc.weight"], s[p + "mlp.c_fc.bias"]), approximate="tanh")
            x = x + F.linear(m, s[p + "mlp.c_proj.weight"], s[p + "mlp.c_proj.bias"])
            if i == self.L // 2 - 1:
                mid = x
        return mid, ln(x, "ln_f")


def load_stories(path: Path, tok: Tokenizer) -> list[list[int]]:
    seen, out = set(), []
    for raw in path.read_text(errors="ignore").split("<|endoftext|>")[1:]:  # the file starts mid-story
        s = raw.strip()
        h = hashlib.sha1(s.encode()).digest()
        if not s or h in seen:
            continue
        seen.add(h)
        out.append(s)
    order = np.random.default_rng(0).permutation(len(out))
    res = []
    for i in order:
        ids = tok.encode(out[i]).ids[:T]
        if len(ids) >= 64:
            res.append(ids)
        if len(res) == sum(SPLITS.values()):
            return res
    raise SystemExit(f"only {len(res)} stories")


def pad(batch):
    ids = torch.zeros(len(batch), T, dtype=torch.long)
    for i, s in enumerate(batch):
        ids[i, : len(s)] = torch.tensor(s)
    return ids.to(DEV)


def main():
    folder, text, out = map(Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    stories = load_stories(text, Tokenizer.from_file(str(folder / "tokenizer.json")))
    model = Neo(folder)
    t0 = time.time()
    if "--rollouts-only" not in sys.argv:
        save_states(model, stories, out, t0)
    rollouts(model, stories, out)
    print("rollouts done", f"{time.time() - t0:.0f} s", flush=True)


def save_states(model, stories, out, t0):
    wte = model.sd["wte.weight"].cpu()
    np.save(out / "wte.npy", wte.numpy().astype(np.float16))
    start, info = 0, {"horizons": HORIZONS, "samples": SAMPLES}
    for split, n in SPLITS.items():
        part = stories[start : start + n]
        start += n
        offs = np.cumsum([0] + [len(s) for s in part])
        np.save(out / f"{split}_offsets.npy", offs)
        np.save(out / f"{split}_tokens.npy", np.concatenate([np.array(s, dtype=np.int32) for s in part]))
        files = {k: open(out / f"{split}_{k}.f16", "wb") for k in ("mid", "final")}
        for i in range(0, n, B):
            chunk = part[i : i + B]
            for k, h in zip(("mid", "final"), model.states(pad(chunk + [[0]] * (B - len(chunk))))):
                h = h.half().cpu().numpy()
                assert np.isfinite(h).all(), f"{k}: overflow in 16-bit"
                for r, s in enumerate(chunk):
                    files[k].write(h[r, : len(s)].tobytes())
            if i % (20 * B) == 0:
                for f in files.values():  # keep the page cache out of the job's memory limit
                    f.flush()
                    os.fsync(f.fileno())
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        for f in files.values():
            f.close()
        info[split] = {"stories": n, "tokens": int(offs[-1])}
        print(split, info[split], f"{time.time() - t0:.0f} s", flush=True)
    (out / "info.json").write_text(json.dumps(info, indent=2))


def rollouts(model, stories, out):
    """From one position per test story, let the model continue SAMPLES times.

    Indexing and sampling run on the CPU: every extra kind of GPU operation costs RAM.
    """
    wte = model.sd["wte.weight"].cpu().float()
    rng, test = np.random.default_rng(1), stories[SPLITS["train"] + SPLITS["val"] :]
    torch.manual_seed(0)
    pos, outs = [], {"mid": [], "final": []}
    for c in range(CONTEXTS):
        s = test[c]
        t = int(rng.integers(8, len(s) - max(HORIZONS)))
        pos.append(t)
    per = B // SAMPLES
    for c in range(0, CONTEXTS, per):
        group = range(c, c + per)
        ids = pad([test[g][: pos[g] + 1] for g in group for _ in range(SAMPLES)]).cpu()
        at = torch.tensor([pos[g] for g in group for _ in range(SAMPLES)])
        rows = torch.arange(B)
        got = {"mid": [], "final": []}
        for j in range(max(HORIZONS) + 1):
            mid, fin = (h.cpu()[rows, at + j] for h in model.states(ids.to(DEV)))
            if j in HORIZONS:
                got["mid"].append(mid)
                got["final"].append(fin)
            if j < max(HORIZONS):
                ids[rows, at + j + 1] = torch.multinomial((fin.float() @ wte.T).softmax(-1), 1)[:, 0]
        for k in got:
            outs[k].append(torch.stack(got[k], 1).view(per, SAMPLES, len(HORIZONS), -1).numpy())
    np.savez(out / "rollouts.npz", pos=np.array(pos), **{k: np.concatenate(v).astype(np.float16) for k, v in outs.items()})


if __name__ == "__main__":
    main()
