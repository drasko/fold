# Fold: Implementation Plan

**Version:** 1.1 | **Date:** 2026-12-09 | **Covers:** Stage 1, 16 weeks, provisionally 4 January to 23 April 2027

This plan describes how to carry out Stage 1 of the program defined in the [PRD](PRD.md). The PRD holds the goals, hypotheses (H1–H3), JEPA variants (V1–V7) and gate thresholds. If the two documents disagree, the PRD wins.

## 1. Approach

1. **JEPA comes first.** The researcher's time goes to JEPA variants. Baselines, data and CPU measurement exist to give those variants a fair, trustworthy test.
2. **Reasoning first, then text.** Reasoning runs use 19M-parameter models and finish in hours. Each variant is tried there first, then on text in the following cycle.
3. **Reproduce before extending.** The program builds on StepJEPA, so its main result is reproduced before any variant depends on it.
4. **Change one thing at a time.** Every model shares one codebase, and variants differ only by configuration.
5. **Measure speed early.** Speed does not depend on what the weights have learned, so untrained models show by week 2 whether the efficiency goal is realistic.

## 2. Schedule

| Weeks | Researcher (JEPA) | Engineer | Gate |
|---|---|---|---|
| 1–2 | Repository, trainer, model code | Data, tokenizer, CPU harness, speed test | G0 |
| 3–5 | Reasoning setup and StepJEPA reproduction | Token baselines and speculative decoding | G1, R0 |
| 6–8 | **Cycle 1:** V1 and V2 on reasoning | Compression sweep for the text model | G2 |
| 9–11 | **Cycle 2:** V1 and V2 on text, V3 on reasoning | CALM-style model, start the 139M baselines | – |
| 12–14 | **Cycle 3:** V3 on text, V4 on reasoning | Confirmation runs at 139M | – |
| 15 | Write up cycles 1–3 | CPU measurement at 139M | G4 |
| 16 | Program review, choose cycle 4 | Release code and results | – |

```mermaid
gantt
 title Fold Stage 1 (provisional)
 dateFormat YYYY-MM-DD
 axisFormat %d %b
 section JEPA
 Foundation :a, 2027-01-04, 14d
 Reasoning setup and reproduction :r0, after a, 21d
 Cycle 1, reasoning V1-V2 :c1, after r0, 21d
 Cycle 2, text V1-V2, reasoning V3 :c2, after c1, 21d
 Cycle 3, text V3, reasoning V4 :c3, after c2, 21d
 Write-up and review :w, after c3, 14d
 section Engineering
 Data and speed test :e0, 2027-01-04, 14d
 Baselines :e1, after e0, 21d
 Compression sweep :e2, after e1, 21d
 CALM-style and 139M baselines :e3, after e2, 21d
 Confirmation at 139M :e4, after e3, 28d
```

With only one person, plan for about 24 weeks. Keep the reasoning track first, and move the confirmation at 139M to the end.

## 3. How a cycle runs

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

## 4. Repository

```text
fold/
├── fold/
│   ├── data/        # download, tokenize, shard, synthetic tasks
│   ├── models/      # token.py, compressed.py, reasoning.py, calm.py, moe.py
│   ├── losses/      # token, multi_token, jepa_mse, jepa_energy, jepa_codes, sigreg
│   ├── train.py
│   └── eval/        # loss, benchmarks, exact copying, reasoning, matched quality
├── bench/           # C++ harness on ggml, measurement scripts
├── configs/         # one file per experiment
├── results/         # run records and cycle notes, committed to git
├── tests/
└── docs/internals/
```

**Tools:** Python 3.12 or later, PyTorch, uv, pytest, [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and [llama.cpp](https://github.com/ggml-org/llama.cpp)/ggml. Of the code we plan to reuse, the harness, llama.cpp and the [CALM code](https://github.com/shaochenze/calm) are all MIT licensed.

Every run records its configuration, git commit, seed, data version, GPU-hours and final metrics. A run without this record does not count as evidence.

## 5. Models

### 5.1 Reasoning model

This follows the StepJEPA design. One causal Transformer of about 19M parameters plays four roles, separated by attention masks and role embeddings:

1. **Step encoder:** turns each written step into 2 latent vectors.
2. **Predictor:** predicts the next step's latents from the problem and earlier latents.
3. **Step decoder:** turns latents back into step text.
4. **Answer reader:** produces the final answer from the problem and the latents.

A stopping head decides when the reasoning is complete.

**Training** adds the following losses to the variant's JEPA loss, as StepJEPA does:

- step decoding from true and predicted latents
- the stopping loss
- the answer loss
- SIGReg

It also runs 2–3 rollout passes in which the predictor feeds on its own outputs.

**At inference**, steps are rolled out entirely in latent space, and only the answer is written.

| Model | Description |
|---|---|
| Written reasoning | Same size, generates each step as text |
| No JEPA | Identical, with the JEPA loss switched off |
| Variant | Identical, with the variant's JEPA loss |

### 5.2 Text models

All text models use RoPE, RMSNorm, SwiGLU and tied embeddings, with a context of 2,048 tokens and a shared 16,384-entry vocabulary. The vocabulary is small on purpose: the output layer is read for every token, and at this scale a large one would dominate the decoder.

**Token models**

| Name | Width | Layers | Parameters | Use |
|---|---:|---:|---:|---|
| T-12 | 256 | 10 | 12M | Quality curve |
| T-28 | 384 | 12 | 28M | Quality curve |
| T-42 | 448 | 14 | 41M | Quality curve |
| T-59 | 512 | 16 | 59M | Quality curve |
| T-99 | 640 | 18 | 99M | Quality curve |
| T-154 | 768 | 20 | 154M | Quality curve |
| Draft-3 | 128 | 4 | 3M | Speculative decoding |
| Draft-9 | 256 | 6 | 9M | Speculative decoding |

**Compressed models**

| Component | Fold-S | Fold-M | Read |
|---|---|---|---|
| Encoder | width 320, 2 layers, 2.5M | width 384, 4 layers, 7.1M | Once per block |
| Core | width 512, 12 layers, 37.7M | width 768, 16 layers, 113.2M | Once per block |
| Projections (at k = 8) | 1.6M | 2.9M | Once per block |
| Decoder | width 320, 4 layers, 6.6M | width 384, 4 layers, 9.4M | Once per token |
| Output layer | 5.2M | 6.3M | Once per token |
| **Total** | **53.6M** | **139.0M** | |
| **Decoder share** | **22%** | **11%** | |

These are design estimates that leave out norms, the lookup layer and the JEPA predictor. A unit test compares them with the real models and fails if any total is off by more than 3%.

### 5.3 How the compressed model works

1. **Split** the tokens into blocks of k. In training, start at a random offset so the model does not depend on alignment.
2. **Encode** each block on its own. Attention stays inside the block. Join the k token states and project them to the core width.
3. **Run the core** causally over blocks. A learned start vector stands in for the state before the first block.
4. **Decode** block t+1 one token at a time. The decoder attends to:
   - its own last 128 tokens
   - core states up to block t
   - the lookup layer described below
5. **Leftover prompt tokens** that do not fill a block go straight to the decoder.
6. **Predict (training only):** a JEPA predictor reads the core state after block t and predicts the encoder's representation of later blocks.

When reading a prompt, the encoder and core process everything, but the decoder only needs the last 128 tokens. This is where the prompt-reading speedup comes from.

**Lookup layer (exact path).** The decoder can copy a token from any completed block. The key for position *i* combines the encoder state of token *i−1* with the core state available before that token's block. The output mixes the copy distribution with the normal vocabulary distribution. Keys are 64-dimensional to limit memory.

**Causality test.** Change token *j* at random and check that no prediction for tokens up to and including *j* changes. Run it for every model, block size and offset on each commit.

### 5.4 Other comparison models

| Model | Design |
|---|---|
| CALM-style | An autoencoder compresses 4 tokens into a 128-dimensional vector, and a Transformer predicts the next vector with the energy loss. Adapt the authors' MIT-licensed code and match Fold-S on parameters. |
| Mixture of experts | Same total parameters as Fold-M, reading about as many weights per token as the chosen Fold-M configuration. |

## 6. JEPA variants

### 6.1 Shared parts

- **Target:** the encoder's representation of a later block or step, after a LayerNorm with no learned parameters, with gradients stopped.
- **Predictor:** a small network that reads the core or reasoning state. It is about 3% of the model and is not counted in the model's size.
- **SIGReg:** project a batch of latents onto random unit directions, and compare each projection's characteristic function with that of a standard normal:

$$\mathcal L_{SIGReg} = \operatorname*{mean}_{a}\int \left|\frac{1}{B}\sum_b e^{\,i t\,a^\top z_b} - e^{-t^2/2}\right|^2 e^{-t^2/2}\,dt$$

  Start with 256 new directions per step and 17 integration points from −5 to 5. LeJEPA's official code is non-commercial, so write this from the equations and do not copy the code.

- **VISReg** ([arXiv 2606.02572](https://arxiv.org/abs/2606.02572)): the alternative regulariser, with three terms. A scale term keeps each dimension's standard deviation near 1. A shape term sorts random projections of the standardised latents and compares them with standard normal quantiles. A centring term keeps the mean near zero. All three weights default to 1. Its main advantage is that its gradient stays large as representations collapse, where SIGReg's fades. On latents with a spread of 0.01, our test measures a gradient about 1,300 times larger. The paper states no licence for its code, so this too is written from the equations.

  Each run uses one regulariser, selected in the configuration (`sigreg` or `visreg` for text, `objective.regulariser` for reasoning). Cycle 1 tunes both, with the same budget each. The winner becomes the default for later cycles, and that choice is recorded in the cycle note.

  **Smoke-test evidence (9 December, `results/2026-12-09-smoke.md`):** SIGReg at weight 1.0 removed the collapse seen at 0.1. VISReg at 1.0 dominated the gradient: every step hit the clipping limit, and training slowed. Until cycle 1 decides, SIGReg at 1.0 is the default. VISReg is tuned at 0.1 and 0.3, and the clipped share of steps is logged for every run.

- **Collapse monitoring:** log the variance per dimension, the effective rank, and the JEPA loss relative to always predicting the mean. Flag a run if the effective rank falls below 10% of the latent width.

### 6.2 Text controls

| Name | Loss | Purpose |
|---|---|---|
| **C** | Token loss | Main control |
| **C+MTP** | C, plus predicting the tokens of later blocks from the core | Shows whether any added objective helps equally |
| **C+Reg** | C, plus the collapse regulariser only | Separates regularization from prediction |
| **J-only** | Encoder and core trained with JEPA and the regulariser only, decoder trained afterwards | Checks the "pure JEPA" idea from v1.0 (cycle 2 only) |

C, C+MTP and C+Reg are trained once at each block size and seed, then reused by later cycles at that scale.

### 6.3 V1: deterministic

Mean squared error between one prediction and the target.

- **Horizons:** 1 and 2 blocks or steps ahead.
- **Tuning:** loss weight λ_J in {0.03, 0.1, 0.3, 1.0}, and regulariser weight λ_R in {0.3, 1.0, 3.0} for SIGReg or {0.1, 0.3} for VISReg. In the 9 December smoke test, a weight of 0.1 did not stop the effective rank of the targets falling to 8% of their width (`results/2026-12-09-smoke.md`).

### 6.4 V2: probabilistic

The predictor receives the state and random noise, and produces N = 8 samples. The loss is the energy score:

$$\mathcal L_{V2} = \frac{2}{N}\sum_n \lVert \hat z_n - z\rVert - \frac{1}{N(N-1)}\sum_{n\neq m}\lVert \hat z_n - \hat z_m\rVert$$

The first term pulls samples towards the target. The second keeps them from collapsing to one point, so they can spread over the valid continuations.

- **Tuning:** as V1, plus N in {4, 8}.
- **Check:** report how far apart the samples are. If they are almost identical, V2 has reduced to V1.

### 6.5 V3: discrete targets

1. Learn a codebook of 4,096 vectors from the targets using online k-means with exponential moving averages (decay 0.99).
2. Re-seed any code that has been unused for 1,000 steps from a random target in the batch.
3. The predictor outputs a probability distribution over the codes.
4. The loss is cross-entropy against soft targets, where code *c* has weight proportional to $\exp(-\lVert z - c\rVert^2/\tau)$.

- **Tuning:** τ in {0.1, 1.0}, plus the weights as in V1.
- **Check:** report codebook usage. If fewer than half the codes are used, or the representation is too coarse, try two codebooks of 4,096, where the second encodes what the first leaves out.

### 6.6 V4: longer horizons (reasoning in Stage 1)

Predict 1, 2 and 4 steps ahead, with a learned embedding for each horizon, using the best loss form from V1–V3. On text, V4 will also predict the representation of the whole next sentence, pooled over its blocks.

### 6.7 V5–V7: outline for Stage 2

| Variant | First version to try |
|---|---|
| V5: replacement | Replace 15–30% of input blocks with blocks from other documents, and predict the originals |
| V6: two levels | A second core runs once per 4 blocks and predicts the pooled representation of the next group |
| V7: goal-conditioned | Reasoning: give the predictor the target answer's representation during training, then learn to work without it. Text: condition on a summary of the following paragraph. |

These designs are refined at the review in week 16, based on what cycles 1–3 showed.

## 7. Data

### 7.1 Text

| Set | Content | Size |
|---|---|---|
| Training | 98% [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (ODC-By) and 2% synthetic copying, lookup and arithmetic | 50B tokens |
| Short training | First 10B tokens of the same order | 10B tokens |
| Quality test | Held-out FineWeb-Edu documents | 20M tokens |
| Transfer test | Wikipedia | 10M tokens |
| Smoke test | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | Small |

Steps:

1. Pin dataset revisions and record their licences.
2. Remove exact duplicates, and any training document that shares a 13-token sequence with a benchmark test item.
3. Train the tokenizer on a 10 GB sample.
4. Write fixed, shuffled shards. Every model reads them in the same order.
5. Split test documents by hash before any training.

At two bytes per token, 50B tokens take about 100 GB. Build the shards on cloud storage near the GPUs.

### 7.2 Reasoning

All reasoning data is generated by our own code with fixed seeds, with a checker for every answer.

| Task | Training depths | Test depths |
|---|---|---|
| Arithmetic graphs: compute a value through dependent operations | 2–6 steps | 2–6, 7–9 and 10–14 steps |
| Logical deduction (ProntoQA style) | 1–3 hops | 1–3, 4–5 and 6–8 hops |

The arithmetic task comes in two versions:

- **Fixed order:** each problem has exactly one correct sequence of steps.
- **Free order:** any valid ordering is allowed, so several next steps are correct.

The free-order version tests the averaging problem directly. Variants that handle several valid continuations should lose less accuracy on it than V1 does.

Test problems use variable names and numbers never seen in training. Check that no test problem appears in the training set.

## 8. Work packages

### Weeks 1–2: foundation

| ID | Task | Owner | Done when |
|---|---|---|---|
| 0.1 | Set up git, packaging and tests | Researcher | `uv run pytest -q` passes locally (no CI, to save GitHub credits) |
| 0.2 | Build the text data pipeline and tokenizer | Engineer | 10B tokens are sharded and a checksum reproduces |
| 0.3 | Write the trainer: AdamW, mixed precision, checkpoints, resume | Researcher | Resuming gives the same loss curve as an uninterrupted run |
| 0.4 | Implement token and compressed models | Researcher | Size and causality tests pass, and both learn TinyStories |
| 0.5 | Build the CPU harness on ggml | Engineer | PyTorch and harness outputs agree within a set tolerance at full precision |
| 0.6 | Time untrained models at study, 1B and 3B sizes | Engineer | Results cover k = 2, 4, 8 and three baseline sizes |

**Shape for the 1B speed test:** core width 2,048 with 16 layers, encoder and decoder width 1,024 with 4 layers each, and a 32,768-entry vocabulary. That gives 977M parameters and a 10% decoder share. Compare it with token models 1.3, 1.5 and 1.8 times smaller.

Speculative decoding has no natural acceptance rate with untrained weights. Simulate 2, 2.5, 3 and 3.5 tokens gained per pass.

**Gate G0.** Also produce a table of the highest quality tax at which Fold still beats speculative decoding. That number becomes the efficiency target for the text cycles.

### Weeks 3–5: reasoning setup and baselines

| ID | Task | Owner | Done when |
|---|---|---|---|
| R.1 | Write the reasoning generators and checkers | Researcher | No test problem appears in training |
| R.2 | Implement the reasoning model, rollout and stopping rule | Researcher | All roles train together on a small problem set |
| R.3 | Check whether StepJEPA's code has been released, and compare it with ours if so | Researcher | Differences are listed |
| R.4 | Reproduce: no JEPA against StepJEPA's loss, on both tasks, 3 seeds | Researcher | Gate R0 decided |
| R.5 | Train the written-reasoning control | Researcher | Accuracy and latency by depth are recorded |
| 1.1 | Tune learning rates on T-28, then check them on T-59 | Engineer | The chosen rate is not at the edge of the sweep |
| 1.2 | Train T-12, T-28, T-42 and T-59 on 10B tokens, 3 seeds each | Engineer | Quality curve has confidence intervals |
| 1.3 | Train T-154 on 10B tokens | Engineer | Compared with GPT-2 small on HellaSwag |
| 1.4 | Train both draft models, and tune speculative decoding | Engineer | The best setting per workload is recorded |
| 1.5 | Build the matched-quality tool (section 9.1) | Engineer | It recovers the size of a held-out token model within 10% |

**Gates G1 and R0.** At the G1 review, change thresholds only if the measured noise requires it, then lock them in git.

### Weeks 6–8: cycle 1 and compression

| ID | Task | Runs |
|---|---|---:|
| C1.1 | Implement V1 and V2, with the tests in section 11 | – |
| C1.2 | Tune V1, V2 and the no-JEPA control, with equal budgets | 6 |
| C1.3 | Run no JEPA, V1 and V2 on both arithmetic versions, 3 seeds each | 18 |
| C1.4 | Write cycle note 1 | – |
| 2.1 | Tune learning rates for Fold-S, separately for token-level and core layers | 8 |
| 2.2 | Train control C on Fold-S at k = 2, 4, 8, 3 seeds each | 9 |
| 2.3 | Try decoders of 2 and 8 layers at k = 4 and k = 8 | 4 |
| 2.4 | Remove the lookup layer, the local window, or both, at the best k | 3 |
| 2.5 | Plot loss by position inside the block, and time each configuration on the CPU | – |

Task 2.5 shows where compression hurts. If loss is concentrated at the start of blocks, the core's signal is too weak. If it grows towards the end, the decoder is too small.

**Gate G2.** If it fails, the engineer has two weeks to redesign, trying in this order: a larger decoder, several vectors per block, and k = 6. Cycle 2 then uses the best design found, so the JEPA work is not held up.

### Weeks 9–11: cycle 2

| ID | Task | Runs |
|---|---|---:|
| C2.1 | Tune text JEPA and C+MTP, with equal budgets | 6 |
| C2.2 | Train C+MTP, C+Reg, V1 and V2 on Fold-S at k = 4 and k = 8, 3 seeds each | 24 |
| C2.3 | Test horizons and sample counts for the better text variant | 4 |
| C2.4 | Train J-only at k = 4 | 2 |
| C2.5 | Train the CALM-style autoencoder and model | 4 |
| C2.6 | Implement V3, and run it on both arithmetic versions, with tuning | 10 |
| C2.7 | Write cycle note 2 | – |

Control C at k = 4 and k = 8 is reused from weeks 6–8.

The added losses cost extra training compute. Report text results both at equal tokens and at equal training FLOPs, so that JEPA does not win simply by using more compute.

### Weeks 12–14: cycle 3

| ID | Task | Runs |
|---|---|---:|
| C3.1 | Train V3 on Fold-S at k = 4 and k = 8, with tuning and 3 seeds | 10 |
| C3.2 | Implement V4 and run it on reasoning, with tuning | 10 |
| C3.3 | Write cycle note 3 | – |

### Weeks 9–15: confirmation at 139M

All models train on 50B tokens. Training starts in week 9, so it can finish before the week 15 measurements.

| ID | Task |
|---|---|
| 4.1 | Train T-59, T-99, T-154 and both draft models, from week 9 |
| 4.2 | In week 12, train Fold-M at the two best block sizes. Use control C and the best text variant from cycle 2, or C+MTP if no variant has passed. |
| 4.3 | Train the mixture-of-experts model |
| 4.4 | Train a second seed of the best Fold-M and of its control |
| 4.5 | Quantize everything to 8-bit and 4-bit, and measure the quality loss |
| 4.6 | Run the benchmarks and exact-copying tests |
| 4.7 | Run the full CPU protocol (section 9.2), and compare latent and written reasoning on the CPU |
| 4.8 | Repeat on an ARM laptop, if one is available |

The equivalent token model will rarely be a size we trained. Time an untrained model of exactly that size, and use the acceptance rate interpolated from its trained neighbours.

**Gate G4** in week 15.

### Week 16: program review

1. Collect cycle notes 1–3 and the G4 result.
2. Apply the PRD's decision table.
3. Choose and design cycle 4. The candidates are V3 or V4 on text, and V5 on reasoning.
4. Release code, configurations, results and checkpoints where licences allow.
5. Have someone outside the project reproduce one reasoning result and one speed result.
6. Write the first paper. A strong StepJEPA reproduction, plus a clear V1/V2/V3 comparison on free-order problems, is publishable whichever variant wins.

## 9. Measurement

### 9.1 Matched quality

1. Measure held-out loss for every token model trained on the same number of tokens.
2. Fit loss as a smooth function of log size.
3. Find the size at which the curve equals the compressed model's loss. This is its **equivalent size**.
4. The quality tax is the compressed model's size divided by its equivalent size.
5. Resample seeds and documents to get a 95% confidence interval.

Do not extrapolate beyond the trained sizes. Train another token model instead.

The CALM-style and J-only models need separate handling:

- **CALM-style:** it has no exact likelihood. Compare it on BrierLM, the sample-based score from its paper, computed for every model in that comparison.
- **J-only:** its decoder still gives an exact token loss, so it uses the standard method.

Quantization can affect models differently, so matched quality is recomputed for the quantized models used in speed tests.

### 9.2 CPU protocol

**Reference laptop:** Intel Core Ultra 9 185H, 32 GB RAM, 24 MB L3 cache, with AVX2 and AVX-VNNI. It has no NVIDIA GPU, so training runs on rented machines.

1. Use the same ggml version, kernels and compiler flags for every model.
2. Run token models in llama.cpp as well, and report whichever is faster, so our harness cannot handicap the baseline.
3. Pin threads to performance cores. Tune the thread count for each model.
4. Use mains power, a fixed performance profile and no other heavy programs.
5. Alternate between models, with at least 20 repeats each after a warm-up.
6. Report medians with 95% bootstrap confidence intervals.
7. Test greedy decoding and sampling at temperature 0.8, because speculative decoding depends on both text and temperature.
8. Add a 10-minute sustained run to capture thermal throttling.

**Record for each run:** prompt speed, time to first token, writing speed, time per request, peak memory, context memory and energy per request. For reasoning, record time and energy per correct answer.

**Energy** comes from the processor's RAPL counters. They are readable only by root on the reference laptop, so grant the benchmark user read access first. Subtract idle power, and report the raw values too.

**Cache warning.** At 8 bits, Fold-M's decoder and output layer take about 16 MB and fit in the 24 MB L3 cache. At larger scales they will not. Small-model results may therefore flatter Fold, so every speed claim is reported next to the untrained 1B and 3B timings.

### 9.3 Exact-copying tests

| Test | Example | Distances (tokens) |
|---|---|---|
| Identifiers | Recall AX-48291, with AX-48219 also present | 64, 256, 1,024, 1,900 |
| Numbers and dates | Recall the value for a named key | Same |
| Quotations | Repeat a marked 10–30 token passage | Same |
| Arithmetic | Add numbers of 1–4 digits | Local |

Use 1,000 examples per cell, with strings not seen in training. Include identifiers that cross block boundaries.

### 9.4 Reasoning results

For each model, report accuracy with 95% intervals at:

- each depth range
- both arithmetic versions
- the latent steps used, against the true number of steps

Decode a sample of predicted latents to text, and check how often the decoded steps are correct. This shows whether a variant reasons correctly or only reaches right answers by other means.

## 10. Compute budget

Estimates assume 6 × parameters × tokens FLOPs for a dense model and 3×10¹⁴ useful FLOPs per second on an H100. Compressed and reasoning runs are rounded up for overhead.

| Work | Main runs | H100-hours |
|---|---|---:|
| Text baselines | 12 curve runs, T-154, drafts, tuning | 62 |
| Reasoning setup and reproduction | About 12 runs | 36 |
| Compression sweep | 24 runs | 72 |
| Cycle 1 | 24 reasoning runs | 72 |
| Cycle 2 | 40 text runs and 10 reasoning runs | 190 |
| Cycle 3 | 10 text runs and 10 reasoning runs | 70 |
| Confirmation at 139M | Three token models (87), MoE (40), drafts (5), Fold-M (80), second seeds (40) | 252 |
| **Subtotal** | | **754** |
| Contingency, 50% | | 377 |
| **Total** | | **about 1,100** |

At an assumed $2.50 per H100-hour, that is about $2,800. Storage, staff and test laptops are extra. Check current prices before booking.

**Spending control:** release compute one block of weeks at a time, after the previous gate. Measure real throughput in week 2 and update this table.

## 11. Tests

| Test | Guards against |
|---|---|
| Future tokens never change earlier predictions | Leakage that makes results look too good |
| Generating step by step matches a full forward pass | Cache and block-boundary bugs |
| Speculative decoding matches plain greedy output | A broken competitor |
| PyTorch and the CPU harness agree | Measuring the wrong model |
| Parameter counts match the configuration | Unfair size comparisons |
| SIGReg and VISReg are near zero for normal samples and large for collapsed ones | A collapse guard that does nothing |
| VISReg's gradient stays large where SIGReg's fades | Losing the reason to use VISReg |
| The energy loss is lower for the true distribution than for its mean | A V2 loss that still averages |
| On a toy two-mode target, V2 and V3 recover both modes and V1 does not | Variants that do not do what they claim |
| The codebook loss falls on a known clustered dataset, and dead codes are re-seeded | A broken V3 |
| Reasoning test problems never appear in training | Inflated reasoning accuracy |
| Two runs with the same seed agree within tolerance | Results that cannot be reproduced |

## 12. First two weeks

| Days | Researcher | Engineer |
|---|---|---|
| 1–2 | Create the repository and tests. Read StepJEPA's method section in detail. | Pin datasets. Build llama.cpp and time an existing small model, to learn how noisy the laptop is. |
| 3–4 | Trainer and token model | Tokenizer and shards |
| 5–6 | Compressed model and causality test | ggml harness for token models |
| 7–8 | Reasoning generators, a first draft | Compressed model in the harness |
| 9 | First rented-GPU run, to measure throughput | Untrained models at study, 1B and 3B sizes, and simulated speculative decoding |
| 10 | Update the budget, and review G0 together | Speed report and G0 review |

## 13. Needed before starting

| Decision | Recommendation | Needed by |
|---|---|---|
| Who fills the two roles? | One full-time researcher on JEPA, one half-time engineer. A second researcher would double the variants tested. | Before 4 January |
| Who approves about $2,800 of GPU time? | Release it in blocks of weeks | Week 2 |
| Which GPU provider? | Any that offers single H100s by the hour and nearby storage | Week 2 |
| Should we contact the StepJEPA authors? | Yes, early, to ask about code and details | Week 3 |
| Is an ARM laptop available? | Useful, but not required | Week 12 |
| When does the repository become public? | After R0 and G1, when the reproduction and baselines hold | Week 5 |
