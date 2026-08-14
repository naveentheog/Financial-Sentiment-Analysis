# Agreement-Weighted Fine-Tuning for Financial Sentiment

Financial PhraseBank records **how many annotators agreed** on each label — 100%, 75%,
66%, or 50%. Almost every project on this benchmark discards that and trains on the
clean subset.

This project uses it as a per-example training signal. The result: **calibration error
drops by 64% with accuracy unchanged**, and along the way, a widely-cited model
comparison on this dataset fails to replicate.

---

## Headline results

**1. Agreement-weighted targets cut calibration error by two-thirds.**

Trained on the noisy `50agree` split, evaluated on the clean `allagree` test set,
FinBERT, 5 seeds:

| Loss | Macro-F1 | ECE (calibrated) |
|---|---|---|
| Cross-entropy | 0.9648 ± 0.0080 | 0.0686 ± 0.0079 |
| Uniform label smoothing (tuned ε=0.15) | 0.9626 ± 0.0099 | 0.0757 ± 0.0190 |
| **Agreement-weighted** | 0.9618 ± 0.0086 | **0.0250 ± 0.0078** |

Welch t-tests on ECE: **p = 0.00002** vs cross-entropy, **p = 0.0022** vs tuned uniform
smoothing. Macro-F1 differences are null (p = 0.62, p = 0.91) — exactly as predicted
before running, since softening targets does not change the argmax.

Critically, **uniform smoothing does not beat plain cross-entropy** (p = 0.475). The
gain comes specifically from the per-example agreement signal, not from smoothing
in general.

**2. The published FinBERT advantage does not replicate.**

A widely-cloned repo on this dataset reports FinBERT at 0.91 and DistilBERT at 0.81 —
a 10-point gap, single run. Across 5 seeds with best-epoch checkpointing:

| Model | Macro-F1 (allagree) |
|---|---|
| BERT-base | 0.9585 ± 0.0042 |
| DistilBERT | 0.9527 ± 0.0102 |
| FinBERT | 0.9483 ± 0.0135 |

All pairwise comparisons null (p = 0.17–0.58). FinBERT ranks **last**, and domain-specific
pretraining provides no measurable advantage once every model gets a fair stopping point.

**3. Model performance tracks human disagreement almost linearly.**

| Evaluation tier | BERT | DistilBERT | FinBERT |
|---|---|---|---|
| 100% agreement | 0.9585 | 0.9527 | 0.9483 |
| 75% agreement | 0.9157 | 0.9044 | 0.9070 |
| 66% agreement | 0.8442 | 0.8324 | 0.8408 |
| 50% agreement | 0.8079 | 0.7983 | 0.8046 |

A 15–16% relative drop, nearly identical across all three architectures — the
degradation is a property of the data, not of any model.

---

## The method

Standard cross-entropy uses a one-hot target, asserting the label is certain. At 50%
agreement, half the annotators disagreed. So set the target from the measured
agreement instead:

$$\tilde{y}_i = a \cdot y_i + \frac{1-a}{K-1}(1 - y_i)$$

| Agreement | Mass on labelled class | Mass on each other class |
|---|---|---|
| 1.00 | 1.000 | 0.000 |
| 0.75 | 0.750 | 0.125 |
| 0.50 | 0.500 | 0.250 |

At `a = 1.0` this reduces **exactly** to one-hot, so clean examples are untouched. The
method intervenes only where humans actually disagreed.

This is label smoothing with a **measured** per-example ε rather than a tuned global
constant. Standard label smoothing must use one constant because datasets do not record
per-example annotator confidence — PhraseBank does.

---

## An unexpected finding

Temperature scaling helped two arms and **hurt** the third:

| Loss | ECE before | ECE after |
|---|---|---|
| Cross-entropy | 0.0162 | 0.0686 ← worse |
| Uniform smoothing | 0.1539 | 0.0757 |
| Agreement-weighted | 0.0813 | 0.0250 |

Temperature is fitted on the noisy validation set but evaluated on the clean test set.
The cross-entropy model is confidently wrong on ambiguous validation sentences, so the
fit selects a large T to soften it — which overshoots on clean test data where the model
was already well calibrated.

The agreement-weighted model was trained to be uncertain on ambiguous examples, so its
validation and test calibration behave alike and T transfers correctly. Training-time
per-example softening and post-hoc global scaling appear complementary rather than
redundant. This is a proposed mechanism, not a proven one.

---

## Experimental design

**The nesting trap.** PhraseBank's four configs are nested subsets — every sentence in
`allagree` also appears in `50agree`. Training on one and evaluating on another puts the
training set inside the test set. This project splits **once** at the superset level,
tags each sentence with its agreement tier, and filters by tier within splits, so every
train/eval combination is leak-free by construction. Verified by an explicit assertion
that no sentence appears in two splits.

**Baselines that matter.** TF-IDF + logistic regression reaches **0.8296** macro-F1.
A fine-tuned transformer buys roughly 13 points over bag-of-words — real, but far less
than the gap usually implied. Notably the TF-IDF model trained on noisy data beat the
clean-trained version (0.8296 vs 0.8155) while calibrating worse (ECE 0.241 vs 0.167) —
the same accuracy-versus-calibration tension the main experiment addresses.

**Five seeds throughout.** On ~2,000 training sentences, single-run differences of
several F1 points are noise. This is the reason finding 2 exists.

**A tuned rival.** Uniform-smoothing ε was grid-searched on validation before comparison,
so the contribution is measured against a fair baseline rather than a strawman.

**Reproduction before extension.** The pipeline first reproduces the published FinBERT
result as a correctness gate before any novel experiment runs.

---

## Inversion probe

20 hand-written sentences where financial sentiment inverts ordinary sentiment — *"the
company will cut 500 jobs"* (positive for the stock), *"profit fell less than expected"*
(bullish despite the decline).

| Loss | Probe accuracy |
|---|---|
| Cross-entropy | 0.520 ± 0.027 |
| Uniform smoothing | 0.450 ± 0.035 |
| Agreement-weighted | 0.570 ± 0.045 |

The agreement arm leads but the difference is not significant (p = 0.073) — reported as
a trend. The more striking observation: models scoring **0.96** on the benchmark score
around **0.55** on these sentences. The benchmark does not test the cases that make
financial sentiment hard.

---

## Structure

```
src/                    shared library (data, losses, models, training, calibration)
stage1_data/            nesting verification, splitting, TF-IDF baseline
stage2_finetune/        three model arms, temperature scaling, agreement curve
stage3_agreement_loss/  the three-way loss comparison
results/results.csv     one flat row per experiment
plots/                  four figures, all generated from that CSV
```

Each stage folder has its own README covering design decisions and interview-level
questions on the underlying theory.

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is gated. Accept the licence on the Hub, then either:

```bash
# Hub loader (requires datasets<4.0 — PhraseBank is a script-based dataset
# and datasets 4.0 removed script support)
hf auth login
python stage1_data/run_stage1.py

# or read the raw files directly, bypassing the datasets library entirely
python stage1_data/run_stage1.py --local data/FinancialPhraseBank-v1.0
```

Then:

```bash
python stage2_finetune/run_stage2.py --models distilbert finbert bert --seeds 5
python stage3_agreement_loss/run_stage3.py --seeds 5
python -m src.plots
```

Roughly 4 hours total on a single T4. Every stage also accepts `--mock`, which runs the
full pipeline on synthetic data with a randomly-initialised model — no GPU, no network.

**Note on the raw-file loader:** the source files are latin-1 encoded, not UTF-8, and
some sentences contain `@` characters, so labels are split on the last delimiter rather
than the first.

---

## Setup

Full fine-tuning (not LoRA — all models are ≤110M parameters and fit a single T4).
AdamW, lr 5e-5, linear warmup then decay, batch 16, max length 128, 4 epochs with
best-validation-macro-F1 checkpointing. Macro-F1 as the headline metric because the
dataset is ~60% neutral and accuracy would hide failures on the minority classes.

---

## Limitations

- Single dataset. Whether the effect transfers to other corpora with annotator metadata
  is untested.
- Four discrete agreement tiers is coarse. Finer-grained confidence might work better,
  or might not.
- The temperature-transfer explanation for finding 3 is a hypothesis. The direct test —
  fitting temperature on the clean validation subset — has not been run.
- Probe results are directional only (p = 0.073), and 20 hand-written sentences is a
  small, self-authored set.

---

## References

Malo et al. (2014). *Good debt or bad debt: Detecting semantic orientations in economic
texts.* — Financial PhraseBank.

Araci (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.*

Guo et al. (2017). *On Calibration of Modern Neural Networks.* — temperature scaling.

Szegedy et al. (2016). *Rethinking the Inception Architecture for Computer Vision.* —
label smoothing.
