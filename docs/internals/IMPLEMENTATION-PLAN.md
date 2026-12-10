# Fold: Implementation Plan

**Version:** 2.1 | **Date:** 2026-12-10 | **Covers:** Stage 1, 16 weeks on one laptop, provisionally 4 January to 23 April 2027

This plan describes how to carry out Stage 1 of the program defined in the [PRD](PRD.md). The PRD holds the goals, hypotheses (H1–H3), JEPA variants (V1–V7) and gate thresholds. If the two documents disagree, the PRD wins.

## 1. Approach

1. **JEPA comes first.** Baselines, data and measurement exist to give JEPA variants a fair, trustworthy test.
2. **Reasoning first, then text.** Reasoning is where the published evidence for JEPA is strongest, and where small models can still give a clear answer. Each variant is tried there first, then on text in the following cycle.
3. **Reproduce before extending.** The program builds on StepJEPA, so its main result is reproduced before any variant depends on it.
4. **Change one thing at a time.** Every model shares one codebase, and variants differ only by configuration.
5. **Fit the laptop.** Every run must finish overnight on 4 CPU threads within 1.5 GB of RAM. When a run does not fit, the model, batch or run length is cut, never the limit raised.
6. **Seek compute from the start.** Results from Stage 1 are the case for compute in Stage 2, so applications go out as soon as there is a result to show.

## 2. Hardware and limits

| Item | Value |
|---|---|
| Laptop | Intel Core Ultra 9 185H: 6 performance, 8 efficient and 2 low-power cores, 24 MB L3 cache, AVX2 and AVX-VNNI |
| Memory | 30 GB, shared with other programs. Usually 5–9 GB is free. |
| GPU | Integrated Intel Arc. Used only to run frozen models in 16-bit, because training on it does not fit in memory (task 0.3, section 9). |
| Limits per job | 1.5 GB of RAM, 4 threads, `nice` 10 |
| Concurrency | One training or benchmark job at a time |
| Before starting a job | At least 4 GB must be available |

Jobs run under systemd so the limits are enforced, not just intended:

```bash
systemd-run --user --scope -p MemoryMax=1500M -p MemorySwapMax=0 -p CPUQuota=400% \
  nice -n 10 uv run python -m fold.train CONFIG --set threads=4
```

A job that exceeds the limit is killed rather than slowing everything else down. The run then resumes from its last checkpoint at a smaller batch, with gradient accumulation to keep the effective batch the same.

### Measured training speed

Measured on 10 December 2026 through the run queue (task 0.2): 4 threads, the 1.5 GB limit, real data, and evaluation included. Text models use a 4,096-token vocabulary and sequences of 256 tokens. Other programs kept the system load between 7 and 12, so these are speeds on a busy laptop; the best interval in each run was 5–25% faster than the median. Raw runs are in `runs/speed` and `runs/speed2`, and the table comes from `scripts/speed_table.py`.

| Model | Parameters | Batch | Speed | Peak memory | Full run, with evaluation | Evaluation share |
|---|---:|---:|---:|---:|---:|---:|
| R-2M | 1.3M | 16 | 0.30 s per step | 1,000 MB | 2.1 h | 3% |
| R-5M | 3.6M | 16 | 0.92 s per step | 1,380 MB | 7.0 h | 9% |
| R-5M, V2 | 3.6M | 16 | 0.76 s per step | 1,410 MB | 5.6 h | 5% |
| R-10M | 8.2M | 8 × 2 | 1.03 s per step | 1,390 MB | 7.7 h | 8% |
| Written control for R-5M | 3.7M | 16 | 0.63 s per step | 1,260 MB | 8.0 h | 46% |
| T-2.5 | 2.5M | 16 | 9,500 tokens/s | 1,110 MB | 3.0 h | 2% |
| T-6 | 5.7M | 16 | 4,500 tokens/s | 1,480 MB | 6.4 h | 3% |
| T-10 | 10.0M | 8 × 2 | 2,200 tokens/s | 1,240 MB | 12.9 h | 3% |
| Fold-8M, no JEPA | 7.7M | 8 × 2 | 6,800 tokens/s | 1,170 MB | 4.2 h | 3% |
| Fold-8M, V2 | 7.7M | 8 × 2 | 4,700 tokens/s | 1,360 MB | 6.1 h | 2% |

A reasoning run is 400,000 problems; a text run is 100M tokens. Reasoning runs evaluate 100 problems per test split every 2,500 steps and all 2,000 at the end; text runs evaluate every 2,000 steps.

What the measurements changed:

- **Reasoning data is read lazily.** Parsed into Python objects, the 100,000-problem training set took about 600 MB and forced R-5M down to batch 4. It is now kept as raw bytes (about 110 MB) and parsed per batch.
- **Reasoning evaluation uses batches of 32.** At 64, evaluation raised R-5M's peak from 1,380 MB to 1,530 MB, above the limit. R-10M at 32 showed no rise.
- **Reasoning is about twice as slow as first estimated** (R-5M 7.0 h per run, not 3.6 h). Even the best interval was 1.6 times the earlier figure, so not all of it is load. Text is close to the earlier figures, and Fold-8M without JEPA is faster than estimated.
- **The written control spends almost half its time evaluating**, because it generates each step as text without a cache. Cached generation would cut its runs to about 4.5 h.
- **T-10 needs batch 8 with accumulation 2**, and T-6 at batch 16 is close to the limit; the queue halves the batch automatically if a run is killed.

## 3. Schedule

One person, with Claude Code doing much of the implementation. Because only one job runs at a time, the schedule is set by machine hours, not by people. The laptop has about 8 hours a day to spare on average, mostly overnight, or about 170 hours per three-week cycle.

| Weeks | Main work | Machine hours | Gate |
|---|---|---:|---|
| 1–2 | Test the integrated GPU, prepare full TinyStories, speed test, start token baselines | 18 | G0 |
| 3–4 | Finish token baselines, tune and start the StepJEPA reproduction | 77 | G1 |
| 5–6 | Finish the reproduction and the written-reasoning control. Compression sweep. Prepare compute applications. | 79 | R0 |
| 7–9 | **Cycle 1:** V2 on reasoning, and V1 and V2 on free-order problems. Submit compute applications. | 87 | G2, C1 |
| 10–12 | **Cycle 2:** V1 and V2 on text, V3 on reasoning | 135 | – |
| 13–15 | **Cycle 3:** V3 on text, V4 on reasoning | 71 | – |
| 16 | Program review, choose cycle 4, release results | – | – |

```mermaid
gantt
 title Fold Stage 1 on one laptop (provisional)
 dateFormat YYYY-MM-DD
 axisFormat %d %b
 section Setup
 Speeds, GPU test, data, G0 :a, 2027-01-04, 14d
 Token baselines :b, 2027-01-11, 21d
 section Reasoning
 StepJEPA reproduction :r0, 2027-01-18, 28d
 Cycle 1, V1-V2 :c1, after r0, 21d
 Cycle 2, V3 :c2, after c1, 21d
 Cycle 3, V4 :c3, after c2, 21d
 section Text
 Compression sweep :g2, 2027-02-01, 21d
 Cycle 2, V1-V2 :t2, after c1, 21d
 Cycle 3, V3 :t3, after t2, 21d
 section Compute
 Applications :ap, 2027-02-01, 42d
 Review :w, after c3, 7d
```

If machine hours run short, cut in this order: the second seed of k = 8 text runs, then the 10M reasoning check, then cycle 3's text runs. The reasoning track is cut last. If free GPU time becomes available (section 11), move extra seeds there first.

## 4. How a cycle runs

The PRD defines a cycle as three weeks. In practice they overlap: while a variant runs on text, the next one runs on reasoning.

| Cycle week | Work |
|---|---|
| 1 | Implement the new variant and its tests. Start reasoning runs. Start text runs of the previous variant if it is due. |
| 2 | Tune within the agreed budget. Run all seeds. |
| 3 | Analyse, apply the variant gate, write the cycle note, and choose the next variant. |

**Cycle note:** a one-page record in `results/cycles/`, committed to git. It lists:

- the variant and what it changes
- the runs, with links to their records
- results against the gate
- what was learned, especially from failures
- the next variant, and why

**Equal tuning.** A variant and its controls get the same number of tuning runs. If a variant needs more tuning to work, its controls get the same extra budget.

**Run queue.** Runs are queued in a plain text file and started one after another by a script that checks free memory before each one. Every run checkpoints at least every 30 minutes, so a run killed by the memory limit or a reboot loses little.

## 5. Repository

```text
fold/
├── fold/
│   ├── data/        # text pipeline, synthetic reasoning tasks
│   ├── models/      # token.py, compressed.py, reasoning.py, predictor.py
│   ├── losses/      # JEPA losses, SIGReg, VISReg
│   ├── eval/        # cost model; later loss, exact copying, matched quality
│   ├── train.py, train_reasoning.py, generate.py
├── configs/         # one file per experiment
├── scripts/         # capped run scripts
├── results/         # run records and cycle notes, committed to git
├── tests/
└── docs/internals/
```

**Tools:** Python 3.13, PyTorch (CPU build, or the Intel GPU build if it wins in week 1), uv and pytest. There is no CI; tests run locally with `uv run pytest -q`. llama.cpp/ggml and the CALM code are Stage 2 tools.

Every run records its configuration, git commit, seed, data version, CPU-hours and final metrics. A run without this record does not count as evidence.

## 6. Models

### 6.1 Reasoning models

These follow the StepJEPA design, already implemented in `fold/models/reasoning.py`:

1. **Step encoder:** turns each written step into 2 latent vectors.
2. **Backbone:** a causal Transformer over the problem and the step latents, which predicts the next step's latents and decides when to stop.
3. **Step decoder:** turns latents back into step text.
4. **Answer reader:** produces the final answer from the problem and the latents.

Training adds the step-decoding, stopping, answer and regulariser losses to the variant's JEPA loss, and runs 2 rollout passes in which the backbone feeds on its own predictions. At inference, steps are rolled out entirely in latent space, and only the answer is written.

| Name | Width | Layers | Step width | Parameters | Use |
|---|---:|---:|---:|---:|---|
| R-2M | 128 | 4 | 96 | 1.3M | Tuning and quick checks |
| **R-5M** | 192 | 6 | 128 | 3.6M | **Main reasoning model** |
| R-10M | 256 | 8 | 192 | 8.2M | Rechecking a failed reproduction (R0) |

StepJEPA's smallest model had 19M parameters, so a reproduction at 3.6M is a test under harder conditions. A clear success at 3.6M is strong evidence. A failure is rechecked once at R-10M before it counts.

Every reasoning comparison has three arms: **written reasoning** (the same size, generating each step as text), **no JEPA** (the JEPA loss switched off) and the **variant**.

**Run length:** 400,000 training problems per run, which is 4 passes over a fixed set of 100,000, at batch 16. StepJEPA trained longer. If R-5M is still improving at the end, the run length is raised for all arms at once.

### 6.2 Text models

All text models use RoPE, RMSNorm, SwiGLU and tied embeddings, sequences of 256 tokens, and a shared 4,096-entry vocabulary trained on TinyStories.

**Token models (quality curve)**

| Name | Width | Layers | Parameters |
|---|---:|---:|---:|
| T-1 | 128 | 4 | 1.3M |
| T-2.5 | 160 | 6 | 2.5M |
| T-4.5 | 224 | 6 | 4.5M |
| T-6 | 256 | 6 | 5.8M |
| T-10 | 320 | 7 | 9.9M |

**Compressed model: Fold-8M**

| Part | Shape | Read |
|---|---|---|
| Encoder | width 192, 1 layer | Once per block |
| Core | width 320, 4 layers | Once per block |
| Decoder | width 192, 2 layers, window of 64 tokens | Once per token |
| Lookup layer | 32-dimensional keys | Once per token |
| **Total** | **7.7M at k = 4** | |

The curve brackets Fold-8M's likely equivalent size, 4–6M if the quality tax is 1.3–1.8. If it falls outside, train another token model rather than extrapolate.

**Run length:** 100M tokens per run. TinyStories has several hundred million tokens, so no run repeats data.

### 6.3 How the compressed model works

1. **Split** the tokens into blocks of k. In training, start at a random offset so the model does not depend on alignment.
2. **Encode** each block on its own. Attention stays inside the block. Join the k token states and project them to the core width.
3. **Run the core** causally over blocks. A learned start vector stands in for the state before the first block.
4. **Decode** block t+1 one token at a time. The decoder attends to:
   - its own recent tokens, within the window
   - core states up to block t
   - the lookup layer described below
5. **Leftover prompt tokens** that do not fill a block go straight to the decoder.
6. **Predict (training only):** a JEPA predictor reads the core state after block t and predicts the encoder's representation of later blocks.

**Lookup layer (exact path).** The decoder can copy a token from any completed block. The key for position *i* combines the encoder state of token *i−1* with the core state available before that token's block. The output mixes the copy distribution with the normal vocabulary distribution.

**Causality test.** Change token *j* at random and check that no prediction for tokens up to and including *j* changes. Run it for every model, block size and offset.

## 7. JEPA variants

### 7.1 Shared parts

- **Target:** the encoder's representation of a later block or step, after a LayerNorm with no learned parameters, with gradients stopped.
- **Predictor:** a small network that reads the core or reasoning state. It is not counted in the model's size.
- **SIGReg:** project a batch of latents onto random unit directions, and compare each projection's characteristic function with that of a standard normal:

$$\mathcal L_{SIGReg} = \operatorname*{mean}_{a}\int \left|\frac{1}{B}\sum_b e^{\,i t\,a^\top z_b} - e^{-t^2/2}\right|^2 e^{-t^2/2}\,dt$$

  256 new directions per step and 17 integration points from −5 to 5. LeJEPA's official code is non-commercial, so this is written from the equations.

- **VISReg** ([arXiv 2606.02572](https://arxiv.org/abs/2606.02572)): a scale term keeps each dimension's standard deviation near 1, a shape term compares sorted random projections with standard normal quantiles, and a centring term keeps the mean near zero. Its gradient stays large as representations collapse, where SIGReg's fades: on latents with a spread of 0.01, our test measures it about 1,300 times larger. Also written from the equations.

  Each run uses one regulariser, selected in the configuration. Cycle 1 tunes both, with the same budget each, and the winner becomes the default.

  **Smoke-test evidence (`results/2026-12-09-smoke.md`):** SIGReg at weight 1.0 removed the collapse seen at 0.1. VISReg at 1.0 dominated the gradient: every step hit the clipping limit. Until cycle 1 decides, SIGReg at 1.0 is the default, VISReg is tuned at 0.1 and 0.3, and the clipped share of steps is logged for every run.

- **Collapse monitoring:** log the variance per dimension, the effective rank, and the JEPA loss relative to always predicting the mean. Flag a run if the effective rank falls below 10% of the latent width.

### 7.2 Text controls

| Name | Loss | Purpose |
|---|---|---|
| **C** | Token loss | Main control |
| **C+MTP** | C, plus predicting the tokens of later blocks from the core | Shows whether any added objective helps equally |
| **C+Reg** | C, plus the collapse regulariser only | Separates regularization from prediction |

C, C+MTP and C+Reg are trained once at each block size and seed, then reused by later cycles.

### 7.3 V1: deterministic

Mean squared error between one prediction and the target.

- **Horizons:** 1 and 2 blocks or steps ahead.
- **Tuning:** loss weight λ_J in {0.1, 0.3, 1.0}, and regulariser weight λ_R in {0.3, 1.0, 3.0} for SIGReg or {0.1, 0.3} for VISReg. Tuning runs use R-2M on reasoning and a quarter-length run on text.

### 7.4 V2: probabilistic

The predictor receives the state and random noise, and produces N = 8 samples. The loss is the energy score, divided by the square root of the latent width:

$$\mathcal L_{V2} = \frac{2}{N}\sum_n \lVert \hat z_n - z\rVert - \frac{1}{N(N-1)}\sum_{n\neq m}\lVert \hat z_n - \hat z_m\rVert$$

The first term pulls samples towards the target. The second keeps them apart, so they can spread over the valid continuations.

- **Tuning:** as V1, plus N in {4, 8}.
- **Check:** report how far apart the samples are. If they are almost identical, V2 has reduced to V1.

### 7.5 V3: discrete targets

1. Learn a codebook from the targets using online k-means with exponential moving averages (decay 0.99). Use 1,024 codes at this scale.
2. Re-seed any code that has been unused for 1,000 steps from a random target in the batch.
3. The predictor outputs a probability distribution over the codes.
4. The loss is cross-entropy against soft targets, where code *c* has weight proportional to $\exp(-\lVert z - c\rVert^2/\tau)$.

- **Tuning:** τ in {0.1, 1.0}, plus the weights as in V1.
- **Check:** report codebook usage. If fewer than half the codes are used, halve the codebook.

### 7.6 V4: longer horizons (reasoning)

Predict 1, 2 and 4 steps ahead, with a learned embedding for each horizon, using the best loss form from V1–V3.

### 7.7 V5–V7

| Variant | First version to try |
|---|---|
| V5: replacement | Replace 15–30% of input blocks with blocks from other documents, and predict the originals |
| V6: two levels | A second core runs once per 4 blocks and predicts the pooled representation of the next group |
| V7: goal-conditioned | Reasoning: give the predictor the target answer's representation during training, then learn to work without it |

These are refined at the week 16 review, based on cycles 1–3.

## 8. Data

### 8.1 Text

| Set | Content | Size |
|---|---|---|
| Training | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) training file (CDLA-Sharing-1.0), 2% replaced by synthetic copying and lookup examples | Several hundred million tokens |
| Quality test | Held-out TinyStories documents, split by hash | 2M tokens |
| Exact-copying tests | Generated (section 10.3) | 1,000 examples per cell |

The current pipeline uses only the 20 MB validation file, which is enough for smoke tests but not for 100M-token runs. Week 1 extends it:

1. Download the training file once and record its checksum and licence.
2. Train the tokenizer on a 100 MB sample, to keep its memory use low.
3. Tokenize in a stream and write one `uint16` shard, about 1 GB on disk. Training reads it through a memory map, so it does not count against the job's memory.
4. Split test documents by hash before any training.

### 8.2 Reasoning

All reasoning data is generated by our own code with fixed seeds, with a checker for every answer. It exists already in `fold/data/reasoning/`.

| Task | Training depths | Test depths |
|---|---|---|
| Arithmetic graphs: compute a value through dependent operations | 2–6 steps | 2–6, 7–9 and 10–14 steps |
| Logical deduction (ProntoQA style) | 1–3 hops | 1–3, 4–5 and 6–8 hops |

The arithmetic task comes in two versions:

- **Fixed order:** each problem has exactly one correct sequence of steps.
- **Free order:** any valid ordering is allowed, so several next steps are correct.

The free-order version tests the averaging problem directly. Variants that handle several valid continuations should lose less accuracy on it than V1 does. Test problems use names never seen in training, and a test checks that no test problem appears in training.

## 9. Work packages

### Weeks 1–2: setup and speed

| ID | Task | Done when |
|---|---|---|
| 0.1 | Run queue with a memory check, and capped run scripts at 1.5 GB | Two queued runs complete one after the other |
| 0.2 | Remeasure training speed with real data and evaluation included | Section 2's table is updated |
| 0.3 | Test the integrated GPU (below) | Decision recorded |
| 0.4 | Extend the text pipeline to the full TinyStories training file | The shard and its checksum reproduce |
| 0.5 | Speed test G0 with untrained models | Gate G0 decided |
| 0.6 | Tune token learning rates on T-2.5 at quarter length, then train T-1 and T-2.5 | The chosen rate is not at the edge of the sweep |

**Integrated GPU test.** Install the Intel compute runtime (`yay -S intel-compute-runtime level-zero-loader`) and PyTorch's `xpu` build, then time R-5M and Fold-8M for 20 steps on the GPU against 4 CPU threads. The GPU's memory comes out of system RAM and may not be covered by the job's memory limit, so the test watches total available memory and stops if it falls below 4 GB. Use the GPU only if it is at least 1.5 times faster within the same memory budget.

**Decision (11 December 2026): train on the CPU; run frozen models on the GPU.** Training R-5M or Fold-8M on the GPU does not fit: both were killed at 1.5 GB and at 3 GB, whatever the batch. The cause is not the models. Intel's runtime keeps its compiled GPU code in ordinary RAM and adds more for each kind of operation. The speed is there, though: timed alone, the models' core layers ran 4–9 times faster than on 4 CPU threads. Running an existing model forwards in 16-bit needs fewer operations, fits in 1.5 GB, and was about 15 times faster than the CPU (TinyStories-33M). Details are in `results/2026-12-11-gpu-and-frozen-model.md`.

**Speed test G0.** Speed does not depend on what the weights have learned, so untrained models are enough. Time token and compressed models with shapes up to 300M parameters and 16-bit weights, at k = 2, 4 and 8, in PyTorch on 4 threads, for the PRD's two workloads. Compare with the efficiency model, and simulate speculative decoding at 2, 2.5, 3 and 3.5 tokens gained per pass. Produce a table of the highest quality tax at which Fold still beats speculative decoding. The ggml harness and 1B shapes wait for Stage 2.

### Weeks 3–6: baselines and reproduction

| ID | Task | Runs |
|---|---|---:|
| 1.1 | Train T-4.5, T-6 and T-10, and second and third seeds of T-6 | 5 |
| 1.2 | Build the matched-quality tool (section 10.1) | – |
| R.1 | Check whether StepJEPA's code has been released, and compare it with ours | – |
| R.2 | Tune learning rate and regulariser weight on R-2M | 4 short |
| R.3 | Reproduce on arithmetic (fixed order): no JEPA against V1, R-5M, 3 seeds each | 6 |
| R.4 | Reproduce on deduction: no JEPA against V1, R-5M, 2 seeds each | 4 |
| R.5 | Train the written-reasoning control on both tasks | 2 |
| R.6 | Only if R.3 and R.4 both fail: one pair at R-10M on the closer task | 2 |
| 2.1 | Train control C on Fold-8M at k = 2, 4 and 8 | 3 |
| 2.2 | At the best k: a second seed, a larger decoder, and no lookup layer, at half length | 3 |
| A.1 | Prepare compute applications (section 11) | – |

**Gates G1 and R0.** At the G1 review, change thresholds only if the measured noise requires it, then lock them in git.

**Gate G2** uses tasks 2.1 and 2.2. If it fails, try in this order: a larger decoder, several vectors per block, and k = 6. Text cycles then use the best design found.

### Weeks 7–9: cycle 1 (reasoning)

| ID | Task | Runs |
|---|---|---:|
| C1.1 | Tune V2, V1 and no JEPA with VISReg and SIGReg, on R-2M, equal budgets | 8 short |
| C1.2 | Run V2 on fixed-order arithmetic, 3 seeds | 3 |
| C1.3 | Run no JEPA, V1 and V2 on free-order arithmetic, 3 seeds each | 9 |
| C1.4 | Submit at least two compute applications with the R0 results | – |
| C1.5 | Write cycle note 1 | – |

R0 already provides no JEPA and V1 on fixed-order arithmetic.

### Weeks 10–12: cycle 2 (text V1 and V2, reasoning V3)

| ID | Task | Runs |
|---|---|---:|
| C2.1 | Tune text V1, V2 and C+MTP at quarter length, equal budgets | 6 short |
| C2.2 | Train C+MTP, V1 and V2 on Fold-8M at k = 4 and k = 8, 2 seeds each | 12 |
| C2.3 | Train C+Reg at the better k | 1 |
| C2.4 | Implement V3, and run it on both arithmetic versions, 3 seeds each | 6 |
| C2.5 | Write cycle note 2 | – |

Control C comes from weeks 3–6, with a second seed at k = 8 added if needed. The added losses cost extra training compute, so text results are reported both at equal tokens and at equal training FLOPs.

### Weeks 13–15: cycle 3 (text V3, reasoning V4)

| ID | Task | Runs |
|---|---|---:|
| C3.1 | Train V3 on Fold-8M at k = 4 and k = 8, 2 seeds each | 4 |
| C3.2 | Implement V4 and run it on both arithmetic versions, 3 seeds each | 6 |
| C3.3 | Write cycle note 3 | – |

### Week 16: program review

1. Collect cycle notes 1–3 and the state of the compute applications.
2. Apply the PRD's decision tables (section 14.3).
3. Choose and design cycle 4. The candidates are V5 on reasoning and V3 or V4 on text.
4. Release code, configurations, results and checkpoints.
5. Write the first paper. A StepJEPA reproduction at a sixth of its smallest size, plus a clear V1/V2/V3 comparison on free-order problems, is publishable whichever variant wins.

## 10. Measurement

### 10.1 Matched quality

1. Measure held-out loss for every token model trained on the same number of tokens.
2. Fit loss as a smooth function of log size.
3. Find the size at which the curve equals the compressed model's loss. This is its **equivalent size**.
4. The quality tax is the compressed model's size divided by its equivalent size.
5. Resample seeds and documents to get a 95% confidence interval.

Do not extrapolate beyond the trained sizes. Train another token model instead.

### 10.2 CPU timing

1. Run nothing else heavy during timing. Since the laptop is shared, record the system load before and after each measurement, and repeat any measurement taken under load.
2. Pin threads to performance cores, and tune the thread count for each model.
3. Use mains power and a fixed performance profile.
4. Alternate between models, with at least 20 repeats each after a warm-up.
5. Report medians with 95% bootstrap confidence intervals.

Energy measurement needs root access to the RAPL counters and waits for Stage 2.

### 10.3 Exact-copying tests

| Test | Example | Distances (tokens) |
|---|---|---|
| Names | Recall a character's unusual name from earlier in the story | 32, 64, 128, 240 |
| Numbers | Recall a value for a named key | Same |
| Quotations | Repeat a marked 10–30 token passage | Same |

Use 1,000 examples per cell, with strings not seen in training. Include strings that cross block boundaries.

### 10.4 Reasoning results

For each model, report accuracy with 95% intervals at:

- each depth range
- both arithmetic versions
- the latent steps used, against the true number of steps

Decode a sample of predicted latents to text, and check how often the decoded steps are correct. This shows whether a variant reasons correctly or only reaches right answers by other means.

## 11. Compute budget and seeking compute

### 11.1 Stage 1 budget

Hours are machine hours under the limits in section 2, from the speeds measured on 10 December. Each row of the first budget was rescaled by the measured change for its model: latent reasoning × 1.94, written reasoning × 2.3, R-10M × 1.3, T-6 × 1.14, Fold-8M without JEPA × 0.58 and with JEPA × 0.76. Tuning runs are a quarter of full length, or use R-2M.

| Weeks | Work | Machine hours |
|---|---|---:|
| 1–2 | G0 speed test (5), token tuning (3), T-1, T-2.5 and T-4.5 (10) | 18 |
| 3–4 | T-6 with 3 seeds and T-10 (32), reasoning tuning (2), R0 on arithmetic (43) | 77 |
| 5–6 | R0 on deduction (29), written reasoning (16), R-10M check if needed (15), compression sweep (19) | 79 |
| 7–9 | Cycle 1: tuning (4), 12 reasoning runs (83) | 87 |
| 10–12 | Cycle 2: tuning (9), 13 text runs (79), V3 on reasoning (47) | 135 |
| 13–15 | Cycle 3: 4 text runs (24), V4 on reasoning (47) | 71 |
| **Subtotal** | | **467** |
| Contingency, 25% | Load from other programs, reruns | 117 |
| **Total** | | **about 585** |

That is about 5.2 hours a day on average, up from 4.2 in the first budget, and cycle 2 needs about 6.5. Reasoning is now two thirds of the total, so the most useful savings are there: cached generation for the written control (about 7 hours), and free GPU time (section 11.2) for the reasoning cycles first.

### 11.2 Applying for compute

| Week | Action |
|---|---|
| 2 | List open calls with deadlines and eligibility: EuroHPC AI Factories (Playground mode, and the AI for Science mode for academic partners), national supercomputing centres, and cloud and hardware companies' research credit programs. Check the current terms of each. |
| 4 | Open a Kaggle account and test one run of R-5M and Fold-8M on its free GPUs, to see whether extra seeds can move there. Kaggle offers about 30 GPU-hours a week in sessions of up to 12 hours. Check current terms. |
| 5–6 | Write a two-page application: the problem, the method, the R0 result, the request, and what will be published. |
| 7–9 | Submit at least two applications (gate C1). Look for a university partner if an academic call fits better. |
| Monthly after | Reapply where rejected, with the newest results. |

Stage 2 needs about 1,100 H100-hours (section 13). A first request for 300–500 GPU-hours is easier to win, and covers the reruns at 19M–54M that matter most.

## 12. Tests

| Test | Guards against |
|---|---|
| Future tokens never change earlier predictions | Leakage that makes results look too good |
| Generating step by step matches a full forward pass | Cache and block-boundary bugs |
| Parameter counts match the configuration | Unfair size comparisons |
| SIGReg and VISReg are near zero for normal samples and large for collapsed ones | A collapse guard that does nothing |
| VISReg's gradient stays large where SIGReg's fades | Losing the reason to use VISReg |
| The energy loss is lower for the true distribution than for its mean | A V2 loss that still averages |
| On a toy two-mode target, V2 and V3 recover both modes and V1 does not | Variants that do not do what they claim |
| The codebook loss falls on a known clustered dataset, and dead codes are re-seeded | A broken V3 |
| Reasoning test problems never appear in training | Inflated reasoning accuracy |
| Resuming from a checkpoint matches an uninterrupted run | Lost work when a run is killed |
| Two runs with the same seed agree within tolerance | Results that cannot be reproduced |

## 13. Stage 2, once compute is available

Stage 2 runs the parts of the original plan that need GPUs. Its order depends on how much compute is won:

| Priority | Work | About |
|---|---|---:|
| 1 | Rerun the best reasoning variant and its controls at 19M, as in StepJEPA | 40 GPU-hours |
| 2 | Token baselines from 12M to 59M on 10B FineWeb-Edu tokens, and Fold-S (53.6M) with C, C+MTP and the best text variant | 300 GPU-hours |
| 3 | Fold-M (139M), token models up to 154M, a mixture-of-experts model and speculative decoding drafts on 50B tokens; the ggml CPU harness; gate G4 | 750 GPU-hours |

The model shapes, data pipeline and measurement protocol for Stage 2 are in version 1.1 of this plan, in the git history.

## 14. First two weeks

| Days | Work |
|---|---|
| 1 | Run queue and capped scripts. Remeasure training speeds with real data. |
| 2 | Integrated GPU test, after the driver install. |
| 3–4 | Full TinyStories download, tokenizer and shard. |
| 5–6 | Speed test G0 with untrained models. |
| 7–8 | Token learning-rate tuning on T-2.5, run overnight. List open compute calls. |
| 9–10 | Train T-1 and T-2.5 overnight. G0 review. |

## 15. Needed before starting

| Decision | Recommendation | Needed by |
|---|---|---|
| Can the laptop run jobs overnight? | Yes, on mains power, with sleep disabled while the queue runs | Week 1 |
| Should we contact the StepJEPA authors? | Yes, early, to ask about code and training length | Week 3 |
| Who could be an academic partner for compute calls? | Anyone with a university affiliation who is willing to co-apply | Week 5 |
| When does the repository become public? | After R0, so the applications can link to it | Week 6 |
