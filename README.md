# Fold

*Intelligence beyond tokens.*

Fold is a research program to make the Joint-Embedding Predictive Architecture (JEPA) work for language: models that predict the meaning of what comes next, reason in latent space, and run well on ordinary laptops.

Nothing here is a finished model. This repository holds Stage 1 research code. Stage 1 runs on one laptop with no paid compute: models of 2M–10M parameters, reasoning first, then TinyStories. Every job is capped at 1.5 GB of RAM and 4 threads, one job at a time.

- [Product requirements](docs/internals/PRD.md): goals, hypotheses, JEPA variants and decision gates
- [Implementation plan](docs/internals/IMPLEMENTATION-PLAN.md): how Stage 1 is carried out
- [Latest work and how to continue it](results/2026-12-11-gpu-and-frozen-model.md): the GPU test and the frozen-model JEPA test

## Setup

```bash
uv sync --extra cpu      # laptop
uv sync --extra cuda     # NVIDIA GPU machine
uv sync --extra xpu      # Intel GPU; needs intel-compute-runtime and level-zero-loader. Set device: xpu
                         # in a config to use it; it is never picked automatically.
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

## Status (10 December 2026)

Built and tested (`uv run pytest -q`):

- Token model, compressed model with the exact lookup path, and the JEPA predictor
- Losses: V1 (squared error), V2 (energy score), the collapse regularisers SIGReg and VISReg, and the multi-token prediction control
- Text trainer with exact resume and run records; TinyStories smoke data
- Reasoning data: arithmetic graphs (fixed and free step order) and logical deduction, with checkers
- StepJEPA-style latent reasoning model, the written-reasoning control, and their trainer with
  accuracy by depth and decoded-thought checking
- Cost model reproducing the PRD's efficiency tables
- Run queue (`fold/queue.py`): one capped job at a time, waits for free memory, halves the batch
  on an out-of-memory kill, and resumes after being stopped
- Stage 1 configs at the plan's sizes (`configs/reasoning/`, `configs/text/`), with training speeds
  measured on the laptop (plan section 2)

Not built yet: the full TinyStories shard, the G0 speed test, cached generation,
and variant V3. The ggml harness, FineWeb-Edu shards, and the CALM-style and mixture-of-experts
baselines wait for Stage 2 compute.

## Running experiments

Long runs go through the queue, which enforces the laptop's limits (1.5 GB of RAM, 4 threads,
nice 10, one job at a time) and waits until 4 GB of memory is available before starting each job.
While a job runs, the laptop does not suspend on idle; closing the lid still suspends it, which
pauses the job. Run long queues on mains power.
List one job per line, `NAME MODULE CONFIG [key=value ...]`:

```bash
cat > runs/r0.txt <<'EOF'
arith-v1-s0    fold.train_reasoning configs/reasoning/latent.yaml data.task=arithmetic seed=0 out_dir=runs/r0/arith-v1-s0
arith-none-s0  fold.train_reasoning configs/reasoning/latent.yaml data.task=arithmetic seed=0 objective.jepa=none out_dir=runs/r0/arith-none-s0
EOF
uv run python -m fold.queue runs/r0.txt --dry-run   # show the commands
uv run python -m fold.queue runs/r0.txt             # run them; add --watch to wait for new lines
```

Lines can be added while the queue runs. Progress is kept in `runs/r0.txt.state.jsonl`: stop the
queue with Ctrl-C and start it again, and finished jobs are skipped while a stopped job resumes from
its checkpoint. If the memory limit kills a job, it resumes at half the batch size with twice the
gradient accumulation, at most twice. Only one queue runs on the machine at a time.

## Layout

| Path | Contents |
|---|---|
| `fold/models/` | Token model, compressed model, JEPA predictor, latent reasoning model |
| `fold/losses/` | SIGReg, VISReg, V1 squared-error and V2 energy losses |
| `fold/eval/` | Cost model |
| `fold/train_reasoning.py` | Trainer and evaluation for the reasoning track |
| `fold/data/` | Tokenizer and shards; `reasoning/` holds the synthetic reasoning tasks |
| `fold/train.py` | Trainer with checkpoints, resume and run records |
| `fold/queue.py` | Run queue with the laptop's resource limits |
| `configs/` | One file per experiment |
| `results/` | Run records and cycle notes (`results/cycles/TEMPLATE.md`) |
| `tests/` | Causality, size, loss and resume tests |

## Licence

Apache-2.0 is proposed and not yet confirmed. SIGReg and VISReg are written from their papers' equations: LeJEPA's official code is licensed for non-commercial use only, and VISReg's paper states no licence.
