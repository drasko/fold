# Cycle N: <variant> (<dates>)

**Variant:** what it changes, in one or two sentences, and which averaging problem it addresses.
**Tracks this cycle:** reasoning (<variant>), text (<variant from the previous cycle>).

## Runs

| Run | Track | Seeds | Record |
|---|---|---|---|
| | | | `runs/.../run.json` |

Tuning budget: variant <n> runs, each control <n> runs.

## Results against the gate (PRD section 14.2)

| Track | Measure | Variant | Control | Difference (95% CI) | Pass? |
|---|---|---|---|---|---|
| Reasoning | Accuracy at first depth beyond training | | No JEPA | | |
| Reasoning, free order | Same | | No JEPA | | (reported, not gated) |
| Text | Equivalent size vs C and C+MTP | | | | |
| Text | Loss gap vs 2 × seed SD | | | | |
| Text | At equal training FLOPs | | | | |

## What we learned

Especially from failures: what the collapse statistics, decoded thoughts and loss by depth show.

## Decision

Pass or fail, and the next variant with the reason for choosing it.
