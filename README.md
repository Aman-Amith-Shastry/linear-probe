# Linear sentiment probes on Llama-3.2-3B-Instruct

Per-layer logistic-regression probes for SST-2 sentiment, trained on the last-token
residual stream of `meta-llama/Llama-3.2-3B-Instruct` (L = 28 blocks, d = 3072).
Activations are extracted with TransformerLens.

## Methodology

**Activations.** Each sentence is tokenized as raw text with a BOS token and no chat
template, then run through the model once. At the final real token, the residual stream
is read at every layer:

| index l | TransformerLens hook | meaning |
|---|---|---|
| 0 | `blocks.0.hook_resid_pre` | token embedding |
| 1..L | `blocks.{l-1}.hook_resid_post` (= `blocks.{l}.hook_resid_pre`) | output of block l−1 |

The model is a TransformerLens `TransformerBridge` (TransformerLens 4.5). It wraps the
Hugging Face model and runs HF's own forward pass. `enable_compatibility_mode()` is not
called, so RMSNorm gains are not folded and weights are not centered. The final RMSNorm
is not applied, so the probe reads the raw residual stream. Batches are right-padded.
Under causal attention the last real token does not attend to the padding after it.
Activations are stored in fp16.

**Probe.** p(y = 1 | h) = σ(wᵀz + b), with z = (h − μ)/σ. Here μ and σ are the
per-coordinate mean and standard deviation of the training draw (`StandardScaler`),
and the same transform is applied to the test set. The L2 penalty is fixed at C = 0.01
for every layer, so all layers are compared at the same capacity.

**Train / test.**
* *Training draws*: 5 mutually disjoint, label-balanced samples of 1000 SST-2 train
  phrases with at least 3 words, sampled with seed 0. No phrase appears in two draws.
* *Test set*: the full SST-2 validation split, 872 sentences (428 negative, 444 positive).
  It is the same for every layer and every draw.

Train rows are phrase fragments (median about 11 words). Test rows are full sentences
(median 19 words). Test accuracy therefore includes a transfer from phrases to sentences.

**Statistics.** All of these are computed per layer.
* `acc_mean`: test accuracy averaged over the 5 draws.
* 95% CI: a two-level percentile bootstrap with 2000 replicates. The sweep records
  `correct[l, d, i]`, which says whether the probe trained on draw d at layer l
  classifies test sentence i correctly. Each replicate b resamples two things, each with
  replacement and independently of the other:
  * 5 of the 5 training draws, for example {0, 0, 2, 3, 3}. A repeated index counts that
    draw's already-fitted probe twice. The draws stay disjoint and no probe is refit.
  * 872 of the 872 test sentences.

  boot_acc[b, l] is the mean of `correct[l, d, i]` over the resampled draws and
  sentences. The CI is the 2.5th to 97.5th percentile of boot_acc[:, l].

  Each replicate is drawn once and applied to all 29 layers. Draw d means the same 1000
  phrases at every layer, and every layer's activations for a sentence come from that
  sentence's single forward pass. Differences between layers are therefore paired:
  test-sentence difficulty is shared across layers and cancels in acc[l] − acc[L].
* `diff_final`: acc[l] − acc[L], the pre-specified comparison against the final layer,
  with its paired CI and a two-sided bootstrap p-value.
* *Null*: the same probe trained on a draw with its labels permuted (balance preserved),
  3 permutations per draw, scored against the true test labels. This is a plain
  label-permutation null, not the Hewitt & Liang (2019) control task.
* *Majority baseline*: always predict the majority test class (0.509).
* The peak layer is chosen on the test set, so its gain over the final layer is
  optimistically biased. To show how stable the peak is, the README reports how often
  each layer is the argmax across bootstrap resamples.

## Task

SST-2 (`stanfordnlp/sst2`) is binary sentence-level sentiment from the Stanford
Sentiment Treebank. Labels are 0 = negative and 1 = positive. SST splits are made by
source sentence, so no validation sentence appears verbatim in train.

## Results

### Probe accuracy by depth

![probe accuracy](results/sst2_probe_acc_Llama-3B.png)

*Left: test accuracy on the 872 validation sentences against depth l/L. The solid line
is the mean over 5 training draws, the shading is the 95% bootstrap CI, and the thin
lines are individual draws. The dashed line is the label-permutation null mean and the
dotted line is the majority-class baseline. Right: acc[l] − acc[L] with its paired 95%
bootstrap CI.*

| layer | depth | acc | 95% CI | diff vs final | 95% CI | p | null |
|---|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.501 | [0.474, 0.525] | −0.406 | [−0.435, −0.377] | <0.001 | 0.499 |
| 1 | 0.04 | 0.665 | [0.634, 0.696] | −0.241 | [−0.275, −0.206] | <0.001 | 0.499 |
| 4 | 0.14 | 0.813 | [0.789, 0.835] | −0.094 | [−0.118, −0.068] | <0.001 | 0.492 |
| 8 | 0.29 | 0.901 | [0.881, 0.918] | −0.006 | [−0.021, +0.011] | 0.53 | 0.523 |
| 12 | 0.43 | 0.921 | [0.903, 0.937] | +0.014 | [+0.000, +0.029] | 0.049 | 0.478 |
| 14 | 0.50 | 0.919 | [0.902, 0.935] | +0.013 | [+0.000, +0.026] | 0.037 | 0.502 |
| **16** | **0.57** | **0.922** | **[0.904, 0.938]** | **+0.015** | **[+0.004, +0.027]** | **0.015** | 0.490 |
| 17 | 0.61 | 0.919 | [0.902, 0.936] | +0.013 | [+0.001, +0.025] | 0.045 | 0.493 |
| 20 | 0.71 | 0.913 | [0.895, 0.928] | +0.007 | [−0.004, +0.018] | 0.21 | 0.489 |
| 24 | 0.86 | 0.906 | [0.887, 0.922] | −0.001 | [−0.009, +0.008] | 0.87 | 0.505 |
| 28 | 1.00 | 0.906 | [0.889, 0.922] | — | — | — | 0.518 |

Every layer is in [results/sst2_probe_linear_Llama-3B.json](results/sst2_probe_linear_Llama-3B.json).

* The embedding layer is at chance (0.501). Accuracy rises steeply through the first
  quarter of depth and passes 0.90 by layer 8 (0.29 of depth).
* The final layer reaches 0.906 [0.889, 0.922], about 40 points above the null. Every
  layer's null mean is between 0.478 and 0.523, and the largest single null run is 0.615.
* Middle layers beat the final layer by about 1.5 points. Layers 12, 14, 16 and 17 have
  paired CIs that exclude zero, and the peak (layer 16) is +0.015 [+0.004, +0.027],
  p = 0.015. The argmax is not tied to one layer: across bootstrap resamples it is layer
  12 in 35% of resamples, 16 in 32%, 14 in 13%, 17 in 11% and 13 in 4%. The supported
  claim is a mid-depth plateau above the final layer, not a specific best layer.
* Spread across training draws is small. The standard deviation over draws is at most
  0.021 at any layer and at most 0.008 from layer 8 onward. Most of the CI width comes
  from the 872-sentence test set.

### Cost

On an Apple M2 (MPS, fp16, batch 16), one forward pass gives all 29 layers. Extraction
takes about 64 s per 1000 train phrases (mean 14 tokens) and about 72 s per 1000
validation sentences (mean 24 tokens). A full sweep takes about 7 minutes. Cached
activations take about 178 MB per 1000 examples.

## Project structure

```
data/
  data_sst2.py            # SST-2 loading: disjoint balanced train draws, validation set
experiments/
  extract.py              # cache last-token residuals, all layers, one pass per batch
  probe_sweep.py          # per-layer probes, null, paired bootstrap -> results/*.json, *.npz
  plot_probe.py           # figure from results/*.json (computes nothing)
  sweep.sh                # full reproduction
local_model.py            # the single model loader (TransformerBridge) + last_token_residuals()
results/                  # metrics (.json), raw draws (.npz), figures, logs
activations/              # cached activations (.npz), gitignored: > GitHub's 100 MB limit
archive/                  # superseded scripts and results, kept for provenance
```

## Usage

The project is managed with [uv](https://docs.astral.sh/uv/) and needs Python ≥ 3.11. The model is gated on
Hugging Face, so request access and run `hf auth login` first. The repository uses
git's SHA-256 object format, so cloning it needs a git version that supports SHA-256.

```bash
uv sync

# full reproduction (~7 min on an M2)
bash experiments/sweep.sh

# or step by step
uv run python experiments/extract.py --split val --batch-size 16
uv run python experiments/extract.py --split train --n-draws 5 --n 1000 --batch-size 16
uv run python experiments/probe_sweep.py --n-null 3 --n-boot 2000
uv run python experiments/plot_probe.py

# another model: outputs are tagged by model, e.g. Llama-3B
uv run python experiments/extract.py --split val --model meta-llama/Llama-3.2-3B
```

## Background

* **Linear probing.** Alain & Bengio (2016) train linear classifiers on intermediate
  layers to measure how linearly decodable a property is at each depth. This repo
  measures decodability of a binary label at the last token of a decoder-only LLM. It
  does not test whether the model uses the direction found.
* **Control tasks.** Hewitt & Liang (2019) argue that probe accuracy should be judged
  against the probe's ability to fit arbitrary labels. Here the label-permutation null
  plays that role at fixed capacity (C = 0.01, d = 3072, n = 1000). A selectivity
  analysis against word-type control tasks is an open question for this setting.
* **Linear sentiment representations.** Tigges et al. (2023) find a linear sentiment
  direction in the residual stream of GPT-2 and Pythia models, and show it has a causal
  effect through ablation. This repo differs in two ways. It uses an instruction-tuned
  Llama-3.2 model. It also measures decodability only, separately at each layer, with
  a separate probe per training draw, so it does not test whether one shared direction
  exists across layers or whether that direction is causal.
* **TransformerLens.** TransformerLens (Nanda & Bloom, 2022) provides named hook points
  over the residual stream. Version 4 replaced `HookedTransformer` with `TransformerBridge`,
  which wraps the Hugging Face model and runs HF's own forward pass.
