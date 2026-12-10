# Text runs

`token.yaml` is T-6 and `fold.yaml` is Fold-8M (plan section 6.2). Both train for 100M tokens on
TinyStories. Until plan task 0.4 builds the full training shard, `data/tinystories/train.bin` holds
only the 4.6M tokens of the validation file, which is enough for timing and smoke tests but not for
results.

## Token quality curve

| Name | Overrides on `token.yaml` |
|---|---|
| T-1 (1.3M) | `model.d=128 model.layers=4` |
| T-2.5 (2.5M) | `model.d=160 model.layers=6` |
| T-4.5 (4.6M) | `model.d=224 model.layers=6` |
| T-6 (5.7M) | none |
| T-10 (10.0M) | `model.d=320 model.layers=7 optim.batch_size=8 optim.accum=2` (batch 16 exceeds 1.5 GB) |

## Fold-8M variants

`fold.yaml` alone is the no-JEPA control. A variant adds its objective, for example V2 with SIGReg:

```
"objective.jepa={form: energy, weight: 0.1, horizons: [1, 2], samples: 8, noise_dim: 64}" "objective.sigreg={weight: 0.1, slices: 256}"
```

Quote each override that contains spaces, in the queue file as on the command line.
