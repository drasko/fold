# Reasoning runs

All runs start from `latent.yaml` or `written.yaml` and change only what is listed here, so a
variant and its control differ in exactly one setting.

## Data

```bash
uv run python -m fold.data.reasoning.cli --out data/reasoning-100k --seed 0 --n-train 100000 --n-test 2000
```

## Sizes

`latent.yaml` and `written.yaml` are R-5M, the main Stage 1 model (plan section 6.1). Other sizes are
overrides; each written control is the closest written model in size.

| Name | Latent model | Written control |
|---|---|---|
| R-2M (1.3M) | `model.d=128 model.layers=4 model.d_step=96` | `model.d=160 model.layers=4` (1.2M) |
| R-5M (3.6M) | none | none (3.7M) |
| R-10M (8.2M) | `model.d=256 model.layers=8 model.d_step=192 optim.batch_size=8 optim.accum=2` | `model.d=288 model.layers=8 optim.batch_size=8 optim.accum=2` (8.0M) |
| Stage 2 (19.7M, GPU) | `device=cuda model.d=384 model.layers=8 model.head_dim=64 model.d_step=256 model.enc_layers=2 model.dec_layers=2 optim.batch_size=128 optim.steps=20000 eval.every=2000` | `device=cuda model.d=448 model.layers=8 model.head_dim=64 optim.batch_size=128 optim.steps=20000 eval.every=2000` |

Run long jobs through the queue (see the main README), which applies the laptop's limits.

## Gate R0: reproduce StepJEPA (weeks 3–5)

For each task (`arithmetic` with order `fixed`, and `deduction`) and each seed 0, 1, 2:

| Run | Overrides |
|---|---|
| No JEPA | `objective.jepa=none` |
| StepJEPA loss (V1) | `objective.jepa=mse` |
| Written reasoning | use `written.yaml` |

```bash
for task in arithmetic deduction; do for seed in 0 1 2; do
  uv run python -m fold.train_reasoning configs/reasoning/latent.yaml --set data.task=$task seed=$seed \
    objective.jepa=none out_dir=runs/r0/$task-nojepa-s$seed
  uv run python -m fold.train_reasoning configs/reasoning/latent.yaml --set data.task=$task seed=$seed \
    objective.jepa=mse out_dir=runs/r0/$task-v1-s$seed
done; done
uv run python -m fold.train_reasoning configs/reasoning/written.yaml --set data.task=arithmetic out_dir=runs/r0/arithmetic-written
uv run python -m fold.train_reasoning configs/reasoning/written.yaml --set data.task=deduction out_dir=runs/r0/deduction-written
```

R0 passes if V1 beats no-JEPA by at least 10 points on `test_ood1` on at least one task (PRD section 14.1).

## Cycle 1: V1 and V2 on reasoning (weeks 6–8)

For each order (`fixed`, `free`) and each seed 0, 1, 2. The fixed-order no-JEPA and V1 runs are reused from R0.

| Run | Overrides |
|---|---|
| No JEPA | `objective.jepa=none` |
| V1 | `objective.jepa=mse` |
| V2 | `objective.jepa=energy model.noise_dim=64` |

Tune `objective.jepa_weight` in {0.3, 1.0, 3.0}, and the collapse regulariser as `objective.regulariser=sigreg` with `objective.sigreg_weight` in {0.3, 1.0, 3.0}, or `objective.regulariser=visreg` with weight in {0.1, 0.3}. The weight setting applies to whichever regulariser is chosen. VISReg's gradients dominated at weight 1.0 in the text smoke test (`results/2026-12-09-smoke.md`). Give the no-JEPA control the same number of tuning runs, spent on the regulariser and `optim.lr`.

## Laptop smoke test

`smoke_v1.yaml` is a tiny model for checking the code on a CPU, not for results. Cap its resources, because the laptop is shared:

```bash
uv run python -m fold.data.reasoning.cli --out data/reasoning --seed 0 --n-train 20000 --n-test 500
systemd-run --user --scope -p MemoryMax=1500M -p CPUQuota=200% nice -n 10 \
  uv run python -m fold.train_reasoning configs/reasoning/smoke_v1.yaml --set threads=2
```
