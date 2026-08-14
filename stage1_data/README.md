# Stage 1 — Data Foundation and Baseline

## What this stage does

Loads Financial PhraseBank, proves the four agreement configs are nested, tags every
sentence with its agreement level, performs **one** stratified split, and trains a
TF-IDF baseline as the floor.

```bash
python stage1_data/run_stage1.py            # real data (requires HF login)
python stage1_data/run_stage1.py --mock     # synthetic, offline pipeline test
```

Produces `results/splits.parquet` — the single source of truth for every later
experiment — and the first row of `results/results.csv`.

## The problem this stage exists to solve

Financial PhraseBank ships as four files, distinguished by how many annotators agreed
on the label:

| Config | Size | Meaning |
|---|---|---|
| `sentences_allagree` | ~2,264 | 100% of annotators agreed |
| `sentences_75agree` | ~3,453 | ≥75% agreed |
| `sentences_66agree` | ~4,217 | ≥66% agreed |
| `sentences_50agree` | ~4,846 | ≥50% agreed |

**These are nested, not disjoint.** Every sentence in `allagree` also appears in the
other three. The obvious approach — load `allagree` for training, load `50agree` for
evaluation — puts your entire training set inside your test set. Every number after
that is contaminated, and the contamination is invisible because both loads succeeded.

The fix is architectural, not a patch:

```
load sentences_50agree  (the superset)
   ↓
tag each sentence with its highest agreement tier
   ↓
ONE stratified split: train / val / test
   ↓
filter by tier WITHIN each split
```

Because the split is assigned before any tier filtering, every train/eval tier
combination is automatically clean. `subset(df, 'train', 1.0)` and
`subset(df, 'test', 0.5)` cannot overlap.

## Design decisions worth defending

**Verification before anything else.** `verify_nesting()` runs first and aborts on
failure. The entire experimental design assumes nesting; if the assumption were wrong,
every downstream result would be meaningless. Checking an assumption you depend on is
cheap; discovering it was wrong after a week of experiments is not.

**Joint stratification on (label × agreement).** Stratifying on label alone could
place most low-agreement sentences in train and most high-agreement ones in test,
which would confound every tier comparison. The strata key is the pair.

**Explicit leakage assertion.** `assert_no_leakage()` verifies no sentence appears in
two splits. It should never fire — that is the point. It is a tripwire, not a fix.

**TF-IDF trained at two tiers.** Training on `allagree` (clean, small) and `50agree`
(noisy, large) gives an early read on whether more-but-noisier data helps, before you
spend GPU time answering that question with transformers.

**Evaluation always on the clean tier.** Even the baseline is judged on
`allagree` test data. If you evaluate against noisy labels you are measuring agreement
with annotator noise, not correctness.

## Why TF-IDF at all

It is the floor. If a fine-tuned transformer scores 0.85 and bag-of-words scores 0.80,
the transformer bought five points — which reframes the entire project. Reporting a
transformer number with no non-neural baseline is the most common weakness in student
NLP projects.

`class_weight='balanced'` is used because the dataset is roughly 60% neutral;
without it the baseline collapses to predicting neutral.

---

## Interview questions

**Q: Your four dataset files are nested subsets. Why does that matter, and what did you do about it?**

Loading a tighter config for training and a looser one for evaluation puts training
sentences in the test set, because the looser file contains the tighter one. I split
once at the superset level and tagged each sentence with its agreement tier, so
filtering by tier afterwards can never cross the split boundary. I also wrote an
assertion that no sentence appears in two splits, and a nesting verifier that aborts
the run if the subset relations do not hold.

**Q: Why stratify on the label and agreement jointly rather than just the label?**

Because agreement is a variable I analyse, not just a nuisance. Stratifying on label
alone could give the test set a very different agreement composition from train, which
would confound the agreement curve — I could not tell whether performance changes came
from the tier or from the split. Joint stratification keeps the (label, tier)
distribution constant across splits.

**Q: Why bother with a TF-IDF baseline when you know a transformer will win?**

Because "will win" is a prediction, not a measurement, and the size of the win is the
actual result. If the transformer only beats bag-of-words by a few points on this
dataset, that is worth knowing and worth reporting. A number with no baseline is
uninterpretable — an interviewer cannot tell whether 0.85 macro-F1 is good.

**Q: The dataset is 60% neutral. What does that do to your metrics?**

Accuracy and micro-F1 become misleading: a model predicting neutral for everything
scores about 0.60 while being useless. I report macro-F1, which averages per-class F1
with equal weight, so failure on the small negative class cannot hide behind success
on neutral. I also report per-class F1 separately, because macro-F1 still averages
away which class is failing.

**Q: You evaluate everything on the 100%-agreement test set. Why not test on all the data?**

Because low-agreement labels are partly noise. Evaluating on them measures how well
the model reproduces annotator disagreement, not how well it classifies. Holding the
evaluation set fixed at the cleanest tier means every comparison across training
conditions is judged against the same, most trustworthy standard. I do evaluate on
the other tiers separately in Stage 2, but as an explicit analysis, not as the
headline number.

**Q: What would you do differently if the nesting check had failed?**

I would have had to treat the configs as overlapping-but-not-nested sets, deduplicate
by sentence, and resolve any label conflicts before splitting — the checker also counts
label conflicts for that reason. If a sentence carried different labels in different
configs, I would drop it rather than pick one arbitrarily, and report how many were
dropped.
