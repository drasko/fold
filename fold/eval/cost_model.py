"""Bandwidth cost model from PRD section 7.

Gate G0 compares measured CPU speed with these predictions, so the formulas live in code,
and tests/test_cost_model.py checks them against the tables in the PRD.

    python -m fold.eval.cost_model          # print the PRD tables
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models.compressed import FOLD_M, CompressedConfig


@dataclass(frozen=True)
class Split:
    """Parameters (millions) by how often they are read."""

    per_token: float  # decoder and output layer
    per_block: float  # encoder, core and projections
    prompt_per_token: float  # read for every prompt token (encoder)
    prompt_per_block: float  # read once per prompt block (core and projections)

    @property
    def total(self) -> float:
        return self.per_token + self.per_block


def split_of(cfg: CompressedConfig) -> Split:
    """Design-estimate split, as in the plan's model table (projections counted as at k = 8)."""
    dt, dc = cfg.d_tok, cfg.d_core
    enc = 12 * dt**2 * cfg.enc_layers / 1e6
    dec = 16 * dt**2 * cfg.dec_layers / 1e6
    head = cfg.vocab * dt / 1e6
    core = 12 * dc**2 * cfg.core_layers / 1e6
    proj = 10 * dt * dc / 1e6
    return Split(per_token=dec + head, per_block=enc + core + proj, prompt_per_token=enc, prompt_per_block=core + proj)


def writing_speedup(s: Split, k: int, q: float) -> float:
    """Writing speed vs a plain token model of equal quality (size total / q)."""
    return (s.total / q) / (s.per_token + s.per_block / k)


def speculative_speedup(target: float, draft: float, drafted: int, gained: float) -> float:
    """Speculative decoding vs plain decoding of the same target: `gained` tokens per target pass,
    paying for `drafted` draft passes per target pass."""
    return gained / (1 + drafted * draft / target)


def prompt_speedup(s: Split, k: int, q: float, head_frac: float = 0.11) -> float:
    """Prompt reading: computation per prompt token vs an equal-quality token model without its
    output layer (`head_frac` of its parameters, not needed while reading)."""
    baseline = s.total / q * (1 - head_frac)
    return baseline / (s.prompt_per_token + s.prompt_per_block / k)


def generic_speedup(d: float, k: int, q: float) -> float:
    """PRD formula S = 1 / (q (d + (1 - d) / k))."""
    return 1 / (q * (d + (1 - d) / k))


def prd_table(cfg: CompressedConfig = FOLD_M, draft: float = 8.9) -> list[dict[str, float]]:
    s = split_of(cfg)
    rows = []
    for k in (4, 8):
        for q in (1.3, 1.5, 1.8):
            w = writing_speedup(s, k, q)
            spec = speculative_speedup(s.total / q, draft, drafted=4, gained=2.5)
            rows.append({"k": k, "q": q, "vs_plain": w, "vs_speculative": w / spec, "prompt": prompt_speedup(s, k, q)})
    return rows


def main() -> None:
    s = split_of(FOLD_M)
    print(f"Fold-M estimate: {s.total:.1f}M, decoder share {s.per_token / s.total:.2f}")
    print("k    q    writing/plain  writing/spec  prompt")
    for r in prd_table():
        print(f"{r['k']:<4} {r['q']:<4} {r['vs_plain']:>12.1f}x {r['vs_speculative']:>12.1f}x {r['prompt']:>6.1f}x")


if __name__ == "__main__":
    main()

