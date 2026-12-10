# Fold: Product Requirements Document

*Intelligence beyond tokens.*

**Version:** 2.3 | **Date:** 2026-12-10 | **Status:** Research definition. Training code and smoke tests exist; no full-size experiment has run.
**Companion document:** [Implementation plan](IMPLEMENTATION-PLAN.md)

## 1. Summary

Fold is an open-source research program to make the Joint-Embedding Predictive Architecture (JEPA) work for language. A JEPA model learns by predicting the *representation* of what comes next, not the exact words.

The program has three goals, in priority order:

1. **Latent reasoning.** Models that work through problems step by step in representation space, without writing out each step.
2. **Better language models.** Representations that capture meaning, so a model compresses text with less loss of quality.
3. **Efficiency on laptops.** Useful models that run well on an ordinary laptop CPU, as a consequence of the first two.

JEPA has worked well for images and video. In language it is unproven, and simple versions have failed. Fold therefore develops JEPA through a sequence of **variants**. Each variant gets a fixed amount of time and is compared with the same model trained without JEPA. A variant that fails is replaced by the next one; one failure does not end the program.

**Stage 1** runs for 16 weeks on one laptop, with no paid compute. It uses models of 2M–10M parameters, which the laptop can train in hours. It builds the shared tools, reproduces the best published JEPA result in language at small scale, and tests the first variants, on reasoning first and then on simple text. Stage 1 also applies for free research compute, because the efficiency question (H3) and any useful model need much more compute than one laptop has.

## 2. Why JEPA

- **It predicts meaning, not wording.** Token prediction spends much of its capacity on surface choices, such as which synonym comes next. A model that predicts representations can focus on content.
- **Latent steps can be rolled out, checked and searched** without generating text. This is the basis for planning, and for reasoning that is cheaper than writing out every step.
- **It works across modalities.** I-JEPA and V-JEPA learn strong image and video representations, and V-JEPA 2 is used for planning. One predictive objective could later connect text, vision and action.
- **Its efficiency case is different from compression's.** If latent steps replace written-out reasoning, the savings are in steps not taken. Better tokenization or caching cannot provide that.

**The difficulty.** In images, JEPA succeeds by ignoring details nobody can predict, such as the exact texture of grass. In text, the words *are* the content, and text often has many valid continuations. A model trained to hit one target vector drifts towards the average of the valid continuations, which may match none of them. Most of Fold's variants are different answers to this problem.

## 3. Problem

On the efficiency side:

- A conventional language model reads all its weights from memory for every token it writes. On a laptop, memory bandwidth therefore limits speed.
- Reading a long prompt is slow on a CPU, because every token passes through the whole model.
- The context cache (the attention keys and values kept for earlier tokens) grows with every token.
- Quantization makes each pass cheaper, but does not reduce the number of passes.
- Reasoning written out as text multiplies all of these costs.

Speculative decoding already speeds up writing: a small draft model proposes tokens, and the large model checks several in one pass with no loss of quality. It does not help with prompt reading, the context cache or reasoning length. Fold's efficiency claims must be measured against it.

## 4. What is already known

| Work | Result | What it means for Fold |
|---|---|---|
| [StepJEPA](https://arxiv.org/abs/2611.40377) | In 19M–164M models, removing only the JEPA loss cut accuracy on deeper arithmetic problems from 60.2% to 27.0%, and on a logic task from 99.25% to chance. Its authors note that its squared-error loss can average over valid alternative steps. | The strongest evidence for JEPA in language, and a clear starting point. |
| [The JEPA Paradox in Language](https://arxiv.org/abs/2607.23531) | Deterministic JEPA on masked text collapsed and scored at about chance on IMDB and SNLI. The authors suggest distributional prediction, or corrupting text by replacement rather than masking. | Deterministic JEPA alone is not enough for text. The suggested fixes are Fold variants. |
| [LLM-JEPA](https://arxiv.org/abs/2509.14252) | Uses JEPA as an added loss alongside token prediction. | JEPA can work with token loss, rather than replace it. |
| [DLCM](https://arxiv.org/abs/2512.24617) | Compresses about 4 tokens per concept with next-token loss. Reports up to 34% fewer FLOPs, and +2.69 points average accuracy with 2.3B parameters against a 1.3B baseline. | Compression works without JEPA, but the model gets bigger. |
| [CALM](https://arxiv.org/abs/2510.27688) | Predicts one continuous vector per 4 tokens with an energy-score loss. A 371M model comes close to a 281M Transformer with 34% fewer inference FLOPs. 8 tokens per vector did worse. | Probabilistic latent prediction can generate text. Compression beyond 4 is hard. |
| [H-Net](https://arxiv.org/abs/2507.07955), [BLT](https://arxiv.org/abs/2412.09871), [MEGABYTE](https://arxiv.org/abs/2305.07185) | Hierarchical models over bytes, trained end to end. | The hierarchical structure is established. It is not Fold's novelty. |
| [Speculative decoding](https://arxiv.org/abs/2211.17192), [EAGLE-3](https://arxiv.org/abs/2503.01840) | EAGLE-3 reports up to 6.5× faster decoding on GPUs. | The main efficiency competitor. We found no reliable CPU-only laptop figures, so we measure our own. |

DLCM and CALM, the two closest compression papers, report FLOPs. Neither reports laptop CPU speed, compares with speculative decoding, or uses JEPA. No paper we found combines JEPA with compressed text generation.

## 5. Hypotheses

| ID | Hypothesis | Judged | If a variant fails |
|---|---|---|---|
| H1 | **JEPA improves latent reasoning.** A model that predicts reasoning steps in representation space solves deeper problems than the same model without JEPA. | Per variant | Try the next variant |
| H2 | **JEPA improves language models.** A compressed model trained with JEPA and token loss beats the same model trained with token loss only, especially at 8 tokens per block. | Per variant | Try the next variant |
| H3 | **Fold is efficient.** A compressed model completes requests on a laptop CPU faster than an equal-quality token model with speculative decoding. | Once, when compute allows models of about 100M parameters | Withdraw the efficiency claim. JEPA research continues. |

H1 and H2 are the core of the program. H3 is measured, but its result does not decide whether JEPA research continues. On the laptop, H1 is tested at full strength, H2 only on simple text, and H3 not at all, beyond the speed check in gate G0.

## 6. The JEPA research program

### 6.1 How a variant is tested

On the laptop, a reasoning run with the R-5M model takes about 4 hours, and a text run with Fold-8M about 8 hours. Text also needs more runs per decision. Each variant is therefore tried on the reasoning tasks in one three-week **cycle**, and on text in the next. While one variant runs on text, the next one runs on reasoning.

Every variant is compared with:

- the same model with no JEPA loss, and
- for text, the same model with a multi-token prediction loss. This shows whether JEPA beats an ordinary added objective of similar cost.

Controls get the same tuning budget as the variant.

A variant **passes** if it meets the reasoning or the text condition in section 14.2. A variant that passes becomes the default, and later variants are built on top of it. Each cycle ends with a written note of results and the choice of the next variant. Every cycle's results are published, whatever the outcome.

### 6.2 Variants

| Order | Variant | How it addresses the averaging problem |
|---:|---|---|
| V1 | **Deterministic:** squared error to the next block's representation | It does not. This is the standard form and the reference point. |
| V2 | **Probabilistic:** the predictor draws several samples, scored with an energy loss | Samples spread over the valid continuations instead of averaging them |
| V3 | **Discrete targets:** predict a probability distribution over a learned codebook of representations | A distribution over codes can keep several continuations, as masked language models do |
| V4 | **Longer horizons and sentence targets:** predict several blocks ahead, and representations of whole sentences | Longer-range content is less ambiguous than the next few words |
| V5 | **Corruption by replacement:** train on blocks swapped for other blocks, not just masked ones | Suggested by the JEPA Paradox results |
| V6 | **Two levels:** a second, slower level predicts representations of groups of blocks | Abstract states are more predictable than local wording |
| V7 | **Goal-conditioned:** predict the step that leads towards a given goal | A goal narrows the set of valid next steps |

Stage 1 tests V1–V4 on reasoning and V1–V3 on text. The order after V3 can change. Each choice and its reason are recorded at the end-of-cycle review.

### 6.3 When to review the program

If four variants in a row fail on both tracks, the program is reviewed before any more cycles start. The review looks at why each one failed, and continues only with variants that address those causes. Without this rule the program could continue for years without reaching a conclusion.

## 7. Efficiency model

### 7.1 Definitions

- **k:** tokens per block.
- **Core:** the large network, run once per block.
- **Decoder share (d):** the fraction of all weights read for every token, including the output layer over the vocabulary.
- **Quality tax (q):** the compressed model's parameter count divided by that of an equal-quality token model. The published results suggest roughly 1.3–1.8, though neither paper measures it directly.

When memory bandwidth is the limit, the writing speed relative to a plain token model of equal quality is:

$$S = \frac{1}{q\,\left(d + (1-d)/k\right)}$$

### 7.2 What the model predicts

These are upper bounds on speed, not forecasts. The writing columns compare weights read per token, and the prompt column compares computation per token. They use the 139M study model (d = 0.11), and assume speculative decoding with an 8.9M draft, 4 drafted tokens and 2.5 tokens gained per pass.

| k | q | Writing, vs plain | Writing, vs speculative | Prompt reading, vs either |
|---:|---:|---:|---:|---:|
| 4 | 1.3 | 2.3× | 1.2× | 2.6× |
| 4 | 1.5 | 2.0× | 1.1× | 2.3× |
| 4 | 1.8 | 1.7× | 1.0× | 1.9× |
| 8 | 1.3 | 3.4× | 1.8× | 4.4× |
| 8 | 1.5 | 3.0× | 1.6× | 3.8× |
| 8 | 1.8 | 2.5× | 1.4× | 3.2× |

Three conclusions follow:

1. **At k = 4, compression barely beats speculative decoding at writing.** A clear win needs k near 8 at a low quality tax. Lowering that tax is exactly what H2 asks of JEPA, which is how the efficiency goal depends on the JEPA research.
2. **Prompt reading is the clearest advantage**, because compression reduces the work per prompt token and speculative decoding does not.
3. **The decoder must stay small.** With d = 0.25, as in the v1.0 allocation for a 1B model, speed can never exceed 4×.

### 7.3 Memory

A compressed model needs **more** weight memory than an equal-quality token model, by the factor q. It can save context memory, because the core caches one entry per block and the decoder only keeps a short window.

For a 1B-class baseline with 4-bit weights and about 32 KB of cache per token, total memory would break even at roughly 7,000 tokens (q = 1.3) to 12,000 tokens (q = 1.5), with k = 4. Below that Fold uses more RAM, and above it less.

## 8. Targets

### JEPA

| Track | Target | Stretch |
|---|---|---|
| Reasoning | 10 points more accurate than the no-JEPA control on problems deeper than training | Also beats it when several next steps are valid |
| Text | Equivalent size at least 5% larger than both controls | Quality tax of 1.3 or less at k = 8 |

### Efficiency

All at matched quality, on a laptop CPU.

| Metric | Study target | Stretch |
|---|---|---|
| Time per request, vs best baseline | 1.2× faster | 1.5× faster |
| Writing speed, vs speculative decoding | No slower | 1.5× faster |
| Prompt reading speed | 1.8× faster | 3× faster |
| Energy per request | No higher | 1.5× lower |
| Weight memory | No more than 1.6× the baseline | No more than 1.3× |
| Latent reasoning, vs written reasoning | 2× faster, losing at most 2 points | 3× faster |

The v1.0 targets of 5–10× faster inference and 2–4× less RAM are withdrawn. No published result we found supports them, and the memory target conflicts with how compression works.

## 9. Scope

### In Stage 1 (one laptop)

- Text only, in English.
- Reasoning models of 2M–10M parameters, on synthetic problems with checkable answers.
- Compressed text models of up to 10M parameters on TinyStories, about 100M training tokens per run, with fixed blocks of 2, 4 or 8 tokens.
- JEPA variants V1–V4 on reasoning and V1–V3 on text.
- An exact-information path for names, numbers and identifiers.
- A CPU speed check (G0) with untrained models of larger shapes. Trained models are too small for speed results to mean much.
- Applications for free research compute.

### Stage 2, once compute is available

Compressed text models of 54M and 139M parameters on general web text, the efficiency gate G4, and reasoning models of 19M parameters or more.

### Later stages, as results allow

Variants V4–V7 on text, larger models, natural-language reasoning, learned block boundaries, an adaptive scheduler, persistent memory, a Rust runtime, an HTTP server and instruction tuning.

### Out of scope

AGI claims, robotics, neuromorphic hardware, frontier-scale training and continual learning.

## 10. Architecture

### 10.1 Text model

```mermaid
flowchart TD
 I[Input tokens] --> E[Block encoder<br/>once per block]
 E --> C[Core<br/>once per block]
 C --> D[Decoder<br/>once per token]
 I --> X[Exact path<br/>recent tokens and token lookup]
 X --> D
 D --> O[Output tokens]
 C --> P[JEPA predictor]
 E -. target .-> P
```

| ID | Requirement |
|---|---|
| A1 | The encoder sees only the tokens inside one block, so targets for future blocks cannot simply copy earlier context. |
| A2 | The core is causal over blocks and receives only completed blocks. |
| A3 | The decoder writes one token at a time, so it can sample among valid wordings. |
| A4 | The decoder and output layer together hold no more than 15% of the parameters in the 139M model. |
| A5 | When generating text, the JEPA predictor can be skipped, so it adds no inference cost. It is used at inference for latent rollouts. |
| A6 | An automated test proves that no output depends on future tokens. |
| A7 | Every compared model shares the same tokenizer, data order and evaluation code. |

The core provides context and the decoder chooses the words, so generation still works while a JEPA variant is weak. This lets every variant be tested on real text from the start.

### 10.2 Reasoning model

This follows StepJEPA. An encoder turns each written reasoning step into a few latent vectors. A causal network predicts the next step's latents from the problem and earlier steps, and decides when to stop. A step decoder can turn any latent back into text for inspection. At inference, the steps are rolled out entirely in latent space, and only the answer is written.

## 11. JEPA objective

For a predictor output $\hat z$ and a stop-gradient target $z$, the encoder's normalized representation of a later block or step:

$$\mathcal L = \mathcal L_{token} + \lambda_J\,\mathcal L_{JEPA}(\hat z, \operatorname{sg}(z)) + \lambda_R\,\mathcal L_{reg}(z)$$

$\mathcal L_{reg}$ prevents collapse. Stage 1 compares two regularisers:

- **SIGReg**, from [LeJEPA](https://arxiv.org/abs/2511.08544), pushes the distribution of representations towards an isotropic Gaussian.
- **VISReg**, from [arXiv 2606.02572](https://arxiv.org/abs/2606.02572) (June 2026), controls each dimension's spread and the distribution's shape separately. Its authors show that SIGReg's gradient fades as representations collapse, and our tests confirm it. VISReg's does not. In vision the two reach about the same accuracy, and VISReg has not been tested on text.

Each variant defines its own $\mathcal L_{JEPA}$, targets and horizon. The implementation plan gives the details.

## 12. Exact information

Compressed representations can confuse AX-48291 with AX-48219. The decoder therefore has direct access to recent tokens and can look up earlier ones. Stage 1 tests random identifiers, numbers, dates, quotations and arithmetic, at several distances from the point of use.

**Requirement:** accuracy on exact copying is within 2 percentage points of the equal-quality token model.

## 13. Evaluation

### Matched quality

Quality is the loss on held-out text. We train token models at several sizes, fit a curve of loss against size, and find the size at which a token model would equal each compressed model. This is its **equivalent size**. Text comparisons and all speed comparisons use it.

### Baselines

| Baseline | Purpose |
|---|---|
| Token Transformer at several sizes | Defines equal quality |
| Token Transformer with speculative decoding | Main efficiency competitor |
| Compressed model with token loss only | Control for every JEPA variant |
| Compressed model with multi-token prediction | Control for any added objective |
| CALM-style model | Nearest probabilistic latent method |
| Small mixture-of-experts model | Also spends memory to reduce weights read |
| Written-out reasoning | Control for latent reasoning |

### Benchmarks

Stage 1 text models are judged on held-out TinyStories loss and the exact-information tests, because models of 10M parameters trained on children's stories score at chance on standard benchmarks. From Stage 2, HellaSwag, ARC-Easy, PIQA, LAMBADA and BLiMP suit models of 54M–139M. Reasoning uses synthetic arithmetic-graph and logical-deduction problems at depths seen in training and beyond. MMLU, GSM8K, HumanEval, MBPP and IFEval are deferred to models of 1B or more, because models this small would score close to chance or zero.

### Workloads

| Workload | Prompt tokens | Output tokens |
|---|---:|---:|
| Chat | 256 | 256 |
| Document | 1,792 | 256 |

"Time per request" is the geometric mean of the speedups on these two workloads. Reading and writing speeds are always reported separately as well.

## 14. Gates and decisions

### 14.1 Shared gates

Thresholds are provisional. They may be changed once, at week 4, after run-to-run variation has been measured and before any JEPA variant or compressed model is trained on the main data. After that they are fixed.

| Gate | Week | Pass condition | If it fails |
|---|---:|---|---|
| **G0: Speed is possible** | 2 | On the laptop CPU, untrained models with shapes up to 300M parameters and 16-bit weights, run within the 1.5 GB memory cap, reach at least 70% of the speed the efficiency model predicts. | Fix the implementation, or shrink the decoder. |
| **G1: Baselines are sound** | 4 | Token models of 1M–6M parameters on TinyStories: loss falls smoothly with size, and variation between seeds is known. | Fix training before comparing anything. |
| **R0: StepJEPA reproduces** | 6 | With the R-5M model (3.6M parameters), JEPA beats the no-JEPA control by at least 10 points on deeper problems, on at least one task. StepJEPA's smallest model had 19M parameters, so a failure is first rechecked with one 10M run. | Spend up to two weeks finding the cause, including asking the authors. Then continue on our own tasks and report the discrepancy. |
| **G2: Compression works** | 8 | On TinyStories, for k = 4 or k = 8, the token-loss control has a quality tax of 1.6 or less. | Redesign once, over two weeks. Text cycles then use the best design found. |
| **C1: Compute applied for** | 8 | At least two applications for free research compute have been submitted, with the R0 result attached. | Keep applying each month. Stage 1 continues on the laptop either way. |
| **G4: Fold is efficient** | Stage 2 | At 139M: time per request at least 1.2× better than the best baseline, with a 95% confidence interval above 1.0. Writing is no slower than speculative decoding, energy is no higher, and exact copying meets section 12. | Withdraw the efficiency claim. JEPA research continues. |

### 14.2 Variant gates

Each cycle ends with a decision for its variant.

| Track | Pass condition |
|---|---|
| Reasoning | At least 10 points more accurate than the no-JEPA control at the first depth beyond training, averaged over 3 seeds, with a 95% confidence interval above zero |
| Text | Equivalent size at least 5% larger than both the token-loss and multi-token controls, with a loss gap more than twice the seed-to-seed standard deviation, and no worse than the controls at equal training FLOPs |

A text variant that passes on TinyStories has passed in Stage 1 only. It is retested at 54M on general text as soon as compute allows, because small models on simple text may not predict larger ones.

### 14.3 After Stage 1

What happens next depends mostly on whether compute has been found.

| | A variant has passed | No variant has passed yet |
|---|---|---|
| **Compute found** | Stage 2: rerun the passing variant at 54M and 139M on general text, then measure G4 | Stage 2 baselines at 54M, while variant cycles continue on the laptop |
| **No compute** | Publish the result, and use it to apply again. Continue with V5–V7 on the laptop. | Continue variant cycles on the laptop, under the review rule in section 6.3 |

After Stage 2:

| | A variant has passed | No variant has passed yet |
|---|---|---|
| **G4 passes** | Build Fold-1B with the passing variant | Build Fold-1B as a compressed model, and continue variant cycles on it |
| **G4 fails** | Scale JEPA research to larger models, with reasoning first. Drop the efficiency claim. | Continue variant cycles, under the review rule in section 6.3 |

## 15. Risks

| Risk | Severity | Response |
|---|---|---|
| No JEPA variant works on text | Critical | A sequence of variants that each address a known failure, plus the separate reasoning track |
| The program runs on without reaching a conclusion | High | Three-week cycles, fixed gates and the review rule |
| Bias towards JEPA in our own comparisons | High | Controls get equal tuning, gates are locked before results, and failures are published |
| No compute is found | Critical for H3 and any useful model, low for H1 | Stage 1 needs none. Apply for free compute from week 4, with results attached, and repeat each month. |
| Results on 10M models and TinyStories do not carry over to larger models | High | Treat text passes as provisional, and retest them first when compute arrives |
| Experiments starve other work on the shared laptop | Medium | One job at a time, each capped at 1.5 GB of RAM and 4 threads |
| The StepJEPA result does not reproduce | High | Gate R0 in week 6, before any cycle depends on it |
| Speculative decoding is simply faster | High | Measure it early. It affects the efficiency claim only. |
| Quality tax too high at k = 8 | High | Sweep k early, and test whether JEPA lowers the tax |
| Small-model speed results do not carry over to larger models | High | Also time untrained models with 1B- and 3B-class shapes |
| Representation collapse | High | Monitor variance and effective rank, compare SIGReg with VISReg, and keep token loss |
| Loss of exact details | High | Exact path and dedicated tests |
| Another group publishes first | Medium | Publish each cycle's results quickly |
| Incompatible licences | Medium | Audit before reuse. LeJEPA's official code is non-commercial (CC BY-NC 4.0), so write our own from the paper's equations. |

## 16. Resources

### 16.1 Stage 1: one laptop

| Resource | Stage 1 |
|---|---|
| People | One person, with Claude Code doing much of the implementation |
| Duration | 16 weeks, provisionally 4 January to 23 April 2027 |
| Hardware | One laptop: Intel Core Ultra 9 185H, 16 cores, 30 GB RAM shared with other work, integrated Intel Arc GPU |
| Limits per job | 1.5 GB of RAM, 4 CPU threads, one job at a time |
| Training compute | About 585 machine hours under those limits, including 25% contingency: about 5 hours a day on average, mostly overnight |
| Money | None |

Measured training speed on this laptop, at 4 threads, under the 1.5 GB limit, with real data and evaluation included (implementation plan, section 2):

| Model | Parameters | Batch | Peak memory | Time per 100k reasoning problems or 100M tokens |
|---|---:|---:|---:|---:|
| Reasoning R-2M | 1.3M | 16 | 1,000 MB | 0.5 h |
| Reasoning R-5M | 3.6M | 16 | 1,380 MB | 1.8 h |
| Reasoning R-10M | 8.2M | 8 × 2 | 1,390 MB | 1.9 h |
| Token T-6 | 5.7M | 16 | 1,480 MB | 6.4 h |
| Compressed Fold-8M, no JEPA | 7.7M | 8 × 2 | 1,170 MB | 4.2 h |
| Compressed Fold-8M, V2 | 7.7M | 8 × 2 | 1,360 MB | 6.1 h |

Other programs kept the system load between 7 and 12 during these measurements, so speeds vary by up to 25%. The integrated GPU is tested in week 1. It shares system RAM, so it is used only if it is clearly faster within the same memory limit.

### 16.2 Getting more compute

Stage 2 needs about 1,100 H100-hours, or about $2,800 at $2.50 per hour. A 1B model needs thousands more. The project has no budget, so seeking compute is part of the plan:

| Source | What it offers | Use |
|---|---|---|
| Kaggle notebooks | About 30 free GPU-hours a week on older GPUs, in sessions of up to 12 hours. Check current terms. | Reruns at 19M–54M, and extra seeds, from week 4 |
| Google Colab free tier | Short GPU sessions with no guaranteed availability | Quick checks only |
| EuroHPC AI Factories | Free access to EU supercomputers by application. The Playground mode is for entry-level users; academic and public-sector users apply through the AI for Science mode. Eligibility and open calls change. Check them before applying. | Stage 2 |
| National supercomputing centres and research grants | Compute allocations, often with a university partner | Stage 2 and Fold-1B |
| Compute credits from cloud and hardware companies | Credits for open research, by application | Stage 2 |

Applications are stronger with results, so the first ones go out after R0, with the reasoning results attached.

### 16.3 Larger models

Larger models cost far more. With standard dense training, a 1B model on 1T tokens needs roughly 4,000–6,000 H100-hours. A 3B model on 10T tokens needs roughly 125,000–170,000. Fold-3B needs dedicated funding and is not planned without it.

## 17. Long-term vision

As variants succeed, Fold grows in this order. Each step must show its own benefit:

1. **Fold-1B**, with the best variant and a production CPU runtime in Rust.
2. **Natural-language latent reasoning**, from synthetic problems to math and planning in ordinary text.
3. **Learned block boundaries**, so that code and numbers get finer blocks than prose.
4. **A full hierarchy** of slower, more abstract levels.
5. **Adaptive computation**, spending more latent steps on harder problems and fewer on battery power.
6. **Other modalities**: vision, audio and structured data in a shared predictive space.

**A coding model is reachable sooner.** Training a coding model from scratch is beyond any compute Fold can expect. Instead, if a variant works, it can be added to an existing open-weight code model. The model's own layers become the core, and a JEPA predictor and a small block decoder are trained on top, at a small fraction of the original training cost. This route needs Stage 2 compute and a passing text variant. It is the most likely way for Fold to become a local programming assistant. Matching the best local coding models is not a Stage 1 or Stage 2 goal.

The intended user experience stays simple:

```bash
fold pull fold-1b
fold run fold-1b
fold serve --model fold-1b
```

Possible uses are offline assistants, private enterprise AI, local coding tools and embedded devices. Possible income comes from support, optimized runtimes and hardware integrations.

## 18. Open source

The proposed software licence is Apache-2.0, subject to dependency checks. We release code, configurations, benchmark tools, results and checkpoints where data licences allow. Every cycle's results are published, including failed variants. Model weights may carry a separate licence.

## 19. Decisions

| Topic | Decision | Status |
|---|---|---|
| Name | Fold | Decided |
| Core of the program | Making JEPA work for language | Decided |
| How JEPA is developed | Three-week variant cycles against matched controls | Decided |
| Starting modality | Text | Decided |
| Stage 1 compute | One laptop, no paid compute; free compute sought from week 4 | Decided |
| Order of tracks | Reasoning first, then simple text | Decided |
| First reference result | Reproduce StepJEPA | Proposed |
| Blocks | Fixed size in Stage 1 | Proposed |
| Research stack | Python and PyTorch | Proposed |
| CPU benchmarks | The ggml library used by llama.cpp, for every model | Proposed |
| Production runtime | Rust, after G4 | Proposed |
| Licence | Apache-2.0 | Proposed |

## 20. References

arXiv titles and identifiers were checked on 2026-12-09. The OpenReview entry was not.

- [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf)
- JEPA: [I-JEPA](https://arxiv.org/abs/2301.08243), [V-JEPA](https://arxiv.org/abs/2404.08471), [V-JEPA 2](https://arxiv.org/abs/2506.09985), [LeJEPA](https://arxiv.org/abs/2511.08544), [VISReg](https://arxiv.org/abs/2606.02572), [VL-JEPA](https://arxiv.org/abs/2512.10942)
- JEPA in language: [LLM-JEPA](https://arxiv.org/abs/2509.14252), [The JEPA Paradox in Language](https://arxiv.org/abs/2607.23531), [StepJEPA](https://arxiv.org/abs/2611.40377)
- Compressed language models: [SONAR](https://arxiv.org/abs/2308.11466), [Large Concept Models](https://arxiv.org/abs/2412.08821), [Dynamic Large Concept Models](https://arxiv.org/abs/2512.24617), [CALM](https://arxiv.org/abs/2510.27688), [H-Net](https://arxiv.org/abs/2507.07955), [BLT](https://arxiv.org/abs/2412.09871), [MEGABYTE](https://arxiv.org/abs/2305.07185)
- Competing methods: [Speculative decoding](https://arxiv.org/abs/2211.17192), [EAGLE-3](https://arxiv.org/abs/2503.01840)

## 21. Changes

### v2.2 to v2.3

| Change | Reason |
|---|---|
| Training speeds remeasured with real data and evaluation; budget raised from about 470 to about 585 machine hours | Reasoning runs take about twice as long as first estimated (R-5M: 7.0 h per run) |

### v2.1 to v2.2

| Change | Reason |
|---|---|
| Stage 1 runs on one laptop with no paid compute | The project has no budget |
| Stage 1 models shrunk to 2M–10M parameters, with text on TinyStories | They train in hours on the laptop |
| 54M and 139M text models and gate G4 moved to Stage 2 | They need about 1,100 H100-hours |
| Gate C1 and section 16.2 added: applying for free compute | Stage 2 depends on it |
| G1 no longer compares with GPT-2 small on HellaSwag | Models of 10M on TinyStories score at chance there |
| R0 moved to week 6, and run with R-5M (3.6M parameters) | Laptop speed. StepJEPA's smallest model had 19M. |
| Limits of 1.5 GB RAM and 4 threads per job, one job at a time | The laptop is shared with other work |
| Coding-model route added to the long-term vision | Retrofitting an open code model costs far less than training one |

### v2.0 to v2.1

| Change | Reason |
|---|---|
| JEPA made the purpose of the program, with efficiency secondary | Project decision |
| A failed JEPA test now ends one variant, not JEPA | JEPA is developed through a sequence of variants |
| Variant list V1–V7 and three-week cycles added | Gives each idea a fair test and keeps the program moving |
| Latent reasoning made the first goal, starting in week 3 | It has the strongest JEPA evidence and is cheap to test |
| StepJEPA reproduction gate R0 added | Later cycles depend on that result being real |
| Efficiency failure no longer stops the project | It now withdraws only the efficiency claim |
| VISReg added as a second collapse regulariser | A smoke test showed collapse under SIGReg, and VISReg targets that failure |

### v1.0 to v2.0

| Change | Reason |
|---|---|
| 5–10× speed and 2–4× RAM targets withdrawn | Not supported by the evidence or by the efficiency model |
| Speculative decoding and mixture-of-experts baselines added | They are the real alternatives for laptop users |
| Compressed model with token loss made the main control | v1.0 mentioned it in one sentence but left it out of the experiment table |
| Prompt reading and context memory made explicit goals | Speculative decoding does not improve either |
| SONAR experiments removed | Sentence-level blocks are too coarse for this question, and CALM is a closer comparison |
| Numeric gates, staffing and budget added | v1.0 had none |
| Scheduler, evaluator, memory, hierarchy and Rust runtime deferred | They matter only once the core idea works |
| Sample configuration and proposed APIs removed | The 350M configuration came to only about 90–140M parameters, and the APIs were premature |
