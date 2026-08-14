# Stage 2 — Fine-Tuning and Calibration

## What this stage does

Fine-tunes three transformer arms on the split from Stage 1, fits temperature scaling
on validation, and evaluates each model at every agreement tier.

```bash
# correctness gate: reproduce the published FinBERT number first
python stage2_finetune/run_stage2.py --models finbert --train-tier 1.0 --seeds 1

# full comparison
python stage2_finetune/run_stage2.py --models distilbert finbert bert --seeds 5

# offline pipeline test
python stage2_finetune/run_stage2.py --mock --seeds 1 --epochs 1
```

## The three arms

| Arm | Checkpoint | Pretraining | Purpose |
|---|---|---|---|
| A | `distilbert-base-uncased` | general English | 66M params, the efficient option |
| B | `ProsusAI/finbert` | financial text | the domain-pretraining hypothesis |
| C | `bert-base-uncased` | general English | size control for B (110M, same as FinBERT) |

Arm C exists so the A-vs-B comparison cannot be explained away by parameter count.
Without it, "FinBERT beat DistilBERT" is confounded — FinBERT is also larger. With C,
you can separate the effect of *size* from the effect of *domain*.

## What fine-tuning actually means here

```
"Profit fell less than expected"
        ↓ tokenizer
[CLS] profit fell less than expected [SEP]
        ↓ pretrained backbone — ALL weights update
   [CLS] pooled vector (768-d)
        ↓ classification head — NEW, randomly initialised
   logits → softmax → negative / neutral / positive
```

Two things train together: a backbone that already knows language, and a head that
knows nothing. The learning rate (5e-5) is small — roughly a thousandth of what you
would use training from scratch — because large updates destroy the pretrained
representations. That failure mode is catastrophic forgetting.

**Full fine-tuning, not LoRA.** Every arm is under 110M parameters and fits a free T4.
LoRA exists to make 7B+ models trainable when optimiser states will not fit in memory;
here it would add overhead and slightly worse results for no benefit.

## Design decisions worth defending

**Reproduce before you extend.** The first command above trains FinBERT on `allagree`
with the published recipe. It should land near 0.91 macro-F1. If it does not, something
in the pipeline is wrong and every later number is suspect. This is the correctness
gate for the whole project.

**Best-epoch checkpointing on validation macro-F1, not last epoch.** On ~2,000
training sentences a model starts overfitting within three or four epochs. Published
repos on this dataset report last-epoch numbers, which is part of why their results are
seed-fragile. Selecting the best validation epoch is both better practice and a
concrete difference from the baseline being reproduced.

**Five seeds, mean ± std.** On a dataset this small, single-run differences of two or
three F1 points can be pure noise. Reporting error bars is what makes a comparison a
result rather than an anecdote.

**Truncation checked before training, not after.** `token_length_report()` reports the
fraction of sentences exceeding `max_length=128`. If that fraction were meaningful, the
model would be silently reading truncated text. These are single sentences, so it
should be near zero — but "should be" is not "is".

**`ignore_mismatched_sizes=True` on FinBERT.** FinBERT ships with its own trained
3-class head whose label ordering may not match ours. Discarding it and training a
fresh head guarantees the label indices mean what we think they mean. Without this you
can silently learn a permuted mapping and never notice.

## Calibration

Temperature scaling divides logits by a single scalar T before the softmax, with T
fitted on validation by minimising NLL.

Two properties make it worth doing:

1. **Argmax is preserved.** Dividing all logits by the same positive constant cannot
   change which is largest, so accuracy and F1 are mathematically unchanged. Only
   confidence moves. The code asserts this empirically rather than trusting the proof.
2. **The fit is convex in one dimension.** One scalar, minimised on validation. No
   retraining, no architecture change.

T > 1 softens overconfident predictions. Fine-tuned transformers on small datasets
nearly always want T > 1.

**T is fitted on validation, never on test.** Fitting on test would make the reported
ECE meaningless while looking perfectly fine.

## The agreement curve

Each trained model is evaluated separately on test subsets at 100%, 75%, 66%, and 50%
agreement. Expect macro-F1 to decline monotonically as agreement drops — the model
struggles on exactly the sentences humans found ambiguous. Quantifying that decline is
the analysis deliverable of this stage.

---

## Interview questions

**Q: Walk me through what happens to a sentence during fine-tuning.**

The tokenizer converts it to subword IDs with `[CLS]` prepended. Those pass through the
pretrained transformer, and I take the pooled `[CLS]` representation — a 768-dimensional
vector. A randomly initialised linear layer maps that to three logits, softmax turns
them into a distribution, and cross-entropy compares that to the label. Gradients flow
back through the whole network, so both the new head and the pretrained backbone update.

**Q: Why 5e-5 and not 1e-3?**

The backbone already encodes useful language structure from pretraining. A large
learning rate would overwrite it before the model learns the task — catastrophic
forgetting. 5e-5 nudges the representations rather than rewriting them. The head, being
randomly initialised, would tolerate a larger rate, and using separate learning rates
for head and backbone is a reasonable refinement I did not need here.

**Q: Why not use LoRA?**

LoRA solves a memory problem that does not exist at this scale. It freezes the backbone
and trains low-rank adapters so 7B+ models fit in consumer memory. My largest arm is
110M parameters and fully fine-tunes on a free T4. Adding LoRA would introduce a rank
hyperparameter and typically cost a small amount of accuracy, for no benefit.

**Q: You include both DistilBERT and BERT. Why?**

To separate two confounded variables. FinBERT is both domain-pretrained and larger than
DistilBERT, so FinBERT beating DistilBERT has two possible explanations. BERT-base is
the same size as FinBERT with general pretraining, so the BERT-vs-FinBERT gap isolates
the domain effect and the DistilBERT-vs-BERT gap isolates the size effect.

**Q: Does temperature scaling hurt your accuracy?**

No, and that is provable rather than empirical. Dividing every logit by the same
positive scalar cannot change which logit is largest, so the argmax — and therefore
accuracy, F1, and the confusion matrix — is unchanged. Only the confidence
distribution shifts. I also assert it in code, because a proof does not catch an
implementation bug.

**Q: Why do you care about calibration at all if accuracy is unchanged?**

Because a classification score is often an input to a decision, not the decision
itself. If this fed a trading signal, confidence would size the position. A model that
says 95% and is right 70% of the time systematically oversizes. Accuracy cannot detect
that; ECE can.

**Q: Your model does worse on low-agreement sentences. Isn't that just the labels being wrong?**

Partly, and that ambiguity is the interesting part. Low agreement means the sentence is
genuinely hard — a model that confidently classifies a sentence humans split evenly on
is arguably wrong to be confident. So I report both: macro-F1 degrades, and I treat the
label noise itself as a modelling target in Stage 3 rather than an obstacle.

**Q: How do you know your 0.91 reproduction isn't a fluke?**

It is checked against a published number on the same dataset with the same recipe
before any of my own experiments run, and it is the reason the pipeline is trusted
afterwards. Beyond that, everything downstream is reported over five seeds with
standard deviations, so a single lucky run cannot carry a conclusion.
