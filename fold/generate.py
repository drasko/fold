"""Sample text from a trained run, for inspection only.

    python -m fold.generate runs/smoke/compressed --prompt "Once upon a time" --tokens 80

This recomputes the whole sequence for every new token, so it is slow. Cached generation for
speed measurements belongs in the CPU harness (plan task 0.5), not here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

from .models.build import build_model


@torch.no_grad()
def sample(model: torch.nn.Module, prompt: list[int], n: int, temperature: float = 0.8, seed: int = 0) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    k = getattr(getattr(model, "cfg", None), "k", 1)
    ids = list(prompt)
    for _ in range(n):
        L = len(ids)
        # Position L predicts the next token. Pad to a whole number of blocks; padding after
        # position L cannot affect it (the causality tests check this).
        T = -(-(L + 1) // k) * k
        x = torch.tensor([ids + [0] * (T - L)])
        logp = model(x)["logp"][0, L]
        probs = torch.softmax(logp / temperature, dim=-1)
        ids.append(int(torch.multinomial(probs, 1, generator=g)))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load((args.run / "config.yaml").read_text())
    model = build_model(cfg["model"]).eval()
    model.load_state_dict(torch.load(args.run / "ckpt.pt", map_location="cpu", weights_only=False)["model"])
    tok = Tokenizer.from_file(str(Path(cfg["data"]["train"]).parent / "tokenizer.json"))
    ids = sample(model, tok.encode(args.prompt).ids, args.tokens, args.temperature, args.seed)
    print(tok.decode(ids))


if __name__ == "__main__":
    main()
