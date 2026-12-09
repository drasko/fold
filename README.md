# Fold

*Intelligence beyond tokens.*

Fold is a research program to make the Joint-Embedding Predictive Architecture (JEPA) work for language: models that predict the meaning of what comes next, reason in latent space, and run well on ordinary laptops.

Nothing here is a finished model. This repository holds Stage 1 research code.

- [Product requirements](docs/internals/PRD.md): goals, hypotheses, JEPA variants and decision gates
- [Implementation plan](docs/internals/IMPLEMENTATION-PLAN.md): how Stage 1 is carried out

## Setup

```bash
uv sync --extra cpu      # laptop
uv sync --extra cuda     # GPU machine
uv run pytest -q
```

## Smoke test on TinyStories

```bash
uv run python -m fold.data.text tinystories --out data/tinystories --vocab 4096
uv run python -m fold.train configs/smoke/token.yaml
uv run python -m fold.train configs/smoke/compressed.yaml
uv run python -m fold.train configs/smoke/compressed_v2.yaml
uv run python -m fold.generate runs/smoke/compressed_v2 --prompt "Once upon a time"
```

## Status (9 December 2026)

Built and tested (`uv run pytest -q`):

- Token model, compressed model with the exact lookup path, and the JEPA predictor
- Losses: V1 (squared error), V2 (energy score), the collapse regularisers SIGReg and VISReg, and the multi-token prediction control
- Text trainer with exact resume and run records; TinyStories smoke data
- Reasoning data: arithmetic graphs (fixed and free step order) and logical deduction, with checkers
- StepJEPA-style latent reasoning model, the written-reasoning control, and their trainer with
  accuracy by depth and decoded-thought checking
- Cost model reproducing the PRD's efficiency tables

Not built yet: the ggml CPU speed harness (needs a quiet machine for gate G0), cached generation,
FineWeb-Edu shards, the CALM-style and mixture-of-experts baselines, and variant V3.

## Layout

| Path | Contents |
|---|---|
| `fold/models/` | Token model, compressed model, JEPA predictor, latent reasoning model |
| `fold/losses/` | SIGReg, VISReg, V1 squared-error and V2 energy losses |
| `fold/eval/` | Cost model |
| `fold/train_reasoning.py` | Trainer and evaluation for the reasoning track |
| `fold/data/` | Tokenizer and shards; `reasoning/` holds the synthetic reasoning tasks |
| `fold/train.py` | Trainer with checkpoints, resume and run records |
| `configs/` | One file per experiment |
| `results/` | Run records and cycle notes (`results/cycles/TEMPLATE.md`) |
| `tests/` | Causality, size, loss and resume tests |

## Licence

Apache-2.0 is proposed and not yet confirmed. SIGReg and VISReg are written from their papers' equations: LeJEPA's official code is licensed for non-commercial use only, and VISReg's paper states no licence.
