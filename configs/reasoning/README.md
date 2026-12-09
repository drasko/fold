# Reasoning runs

All runs start from `latent.yaml` or `written.yaml` and change only what is listed here, so a
variant and its control differ in exactly one setting.

## Data

```bash
uv run python -m fold.data.reasoning.cli --out data/reasoning-100k --seed 0 --n-train 100000 --n-test 2000
```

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
