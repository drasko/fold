# GPU test and frozen-model JEPA test, 11 December 2026

**Where things stand:** the GPU test (plan task 0.3) is done. The frozen-model JEPA test is built but **has no result yet**: it was stopped early in its first training run to keep the laptop cool.

## GPU test

Integrated Intel Arc graphics against 4 CPU threads, on a laptop shared with other programs, so the CPU times vary.

| Core layers only | CPU | GPU | Speedup |
|---|---:|---:|---:|
| R-5M, 128 tokens | 232–290 ms | 51–54 ms | 4–6× |
| R-5M, 256 tokens | 398–636 ms | 106–111 ms | 4–6× |
| Fold-8M core | 109–127 ms | 20–24 ms | 5–6× |
| T-6-size | 836–1,083 ms | 120–126 ms | 7–9× |

These are medians from two rounds of forward and backward passes, without losses or the optimiser.

**Full training does not fit.** R-5M and Fold-8M were killed at 1.5 GB and at 3 GB, because Intel's GPU software keeps compiled code in ordinary RAM and adds more for each kind of operation. Smaller batches, malloc settings and SYCL caches did not help.

**Running a frozen model does fit.** TinyStories-33M, one run each:

| | Speed | Fits in 1.5 GB |
|---|---:|---|
| CPU | 2,255 tokens/s | Yes |
| GPU, 16-bit | 33,000–41,500 tokens/s | Yes |
| GPU, 32-bit | 33,800 tokens/s | No, up to 2.5 GB |

All three had the same loss on held-out stories (1.05 nats).

## Frozen-model JEPA test

**Question:** can a small JEPA predictor learn what an existing language model's internal state will be 1, 2, 4 and 8 tokens ahead? If so, we can test JEPA on text without training our own language model first.

**Model:** [TinyStories-33M](https://huggingface.co/roneneldan/TinyStories-33M) (MIT licence, about 68M parameters including its vocabulary table). It stays frozen.

**Pass rule, fixed in advance:** on 1,000 unseen stories, JEPA must beat every simple guess at every horizon. The simple guesses are the average state, the state now (as is, or rescaled per dimension), and what usually follows the current word. An exact linear map and an estimate of the best possible score are reported too.

### Running it

Neither the model nor the saved states (3.3 GB) are in git. Copy `data/frozen` from the first machine, or recreate it:

```bash
uv sync --extra cpu        # or cuda, or xpu
D=data/models/tinystories-33m; mkdir -p $D
for f in pytorch_model.bin config.json; do curl -fL -o $D/$f https://huggingface.co/roneneldan/TinyStories-33M/resolve/main/$f; done
curl -fL -o $D/tokenizer.json https://huggingface.co/EleutherAI/gpt-neo-125M/resolve/main/tokenizer.json
sha256sum $D/pytorch_model.bin   # starts 41316d3bad3cf776
mkdir -p data/tinystories
curl -fL -o data/tinystories/TinyStories-valid.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt
.venv/bin/python -I scripts/frozen_extract.py $D data/tinystories/TinyStories-valid.txt data/frozen/ts33m
```

On the Intel GPU the last step took about 7 minutes, in two parts. It is untested on an NVIDIA GPU, and would be slow on a CPU.

Then train. Training uses 4 CPU threads, whatever the machine:

```bash
P=".venv/bin/python scripts/frozen_jepa.py data/frozen/ts33m"
$P runs/frozen/final-v1 --layer final --form mse --steps 2000                   # main test
$P runs/frozen/mid-v1   --layer mid   --form mse --steps 2000                   # middle layer
$P runs/frozen/final-v2 --layer final --form energy --steps 1500 --batch 256    # V2, several guesses
```

The main test should take roughly 40 minutes plus scoring, at 1.1 seconds per step on the laptop. The result goes to `result.json` in each run folder. The scoring has been checked end to end with a one-step run.

## Next

1. Run the three commands above.
2. **If the main test passes,** tune the model lightly with and without JEPA, to see whether JEPA makes it better. If it fails, stop before spending time on tuning. The plan's text track has not been changed yet.
3. **Fix the run queue before any overnight run.** An out-of-memory kill now ends with exit code -15 instead of 137, because the queue's `systemd-inhibit` runs inside the capped scope. The queue treats that as a failure and does not retry with a smaller batch. Running `systemd-inhibit` outside `systemd-run` should fix it.
4. Task 0.4: the full TinyStories training file.
