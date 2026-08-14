# Stage 3 — Agreement-Weighted Loss

This is the contribution. Stages 1 and 2 build the apparatus; this stage uses it to
test an idea.

```bash
python stage3_agreement_loss/run_stage3.py --seeds 5
python stage3_agreement_loss/run_stage3.py --mock --seeds 1 --epochs 1
```

## The idea

Standard cross-entropy uses a one-hot target, `y = [0, 1, 0]`. That asserts the label
is certain. Financial PhraseBank tells us it often is not — a sentence at 50%
agreement had half the annotators disagreeing with the recorded label.

Label smoothing already softens targets, but with a **single constant ε** chosen by
grid search and applied identically to every example. It has to be, because datasets
do not normally record per-example annotator confidence.

**PhraseBank does.** So the smoothing can be set per example from the measured
agreement:

$$\tilde{y}_i = a \cdot y_i + \frac{1-a}{K-1}\,(1 - y_i)$$

where `a` is that sentence's agreement level and `K = 3`.

| agreement | target for the annotated class | mass on each other class |
|---|---|---|
| 1.00 | 1.000 | 0.000 |
| 0.75 | 0.750 | 0.125 |
| 0.66 | 0.660 | 0.170 |
| 0.50 | 0.500 | 0.250 |

At `a = 1.0` this reduces **exactly** to one-hot, so clean examples are untouched. The
method only intervenes where humans actually disagreed.

## Why it should work

Minimising cross-entropy against a soft target is equivalent to minimising the KL
divergence to that target distribution. So the model is being instructed to be
uncertain precisely where humans were uncertain, instead of being forced to produce
confident predictions on genuinely ambiguous sentences.

## The prediction, stated in advance

**The gain should appear in calibration (ECE), not accuracy.** Macro-F1 may be flat or
even marginally lower. Committing to that before running is what makes this an
experiment rather than a search for a favourable number.

## The three arms

| Arm | Loss | Role |
|---|---|---|
| 1 | one-hot cross-entropy | control |
| 2 | uniform label smoothing, tuned ε | **the fair rival** |
| 3 | agreement-weighted targets | the proposal |

**Arm 2 is mandatory.** Without a tuned uniform-smoothing baseline, any improvement
from Arm 3 is explained away as "you rediscovered label smoothing." Beating a *tuned*
constant is what demonstrates the agreement signal carries genuine per-example
information. ε is grid-searched over {0.05, 0.10, 0.15, 0.20} on validation macro-F1.

All three arms train on the **noisy** `sentences_50agree` split — the noise is the
point — and are evaluated on the **clean** `allagree` test split.

## Implementation

The entire change is in `src/losses.py`: build soft targets in the collate step, then
use `-Σ ỹ log p` instead of `nn.CrossEntropyLoss`.

The unit test asserts that the one-hot case matches `nn.CrossEntropyLoss` to within
1e-6, which proves the control arm is genuinely standard cross-entropy rather than an
approximation of it.

`log_softmax` is used rather than `log(softmax(·))` for numerical stability — it
subtracts the maximum logit internally, avoiding overflow in `exp`.

## Honest risk

This may not beat tuned uniform smoothing. Four discrete agreement tiers is coarse
resolution, and PhraseBank's disagreement may be structured (systematically ambiguous
sentences) rather than random label flips, in which case a symmetric smoothing model is
the wrong correction.

If it does not win, the finding is reported as: *measured annotator agreement did not
outperform a tuned uniform smoothing constant, suggesting four tiers are too coarse to
carry per-example information.* That is a real, publishable-shaped negative result, and
Stages 1, 2, and the analysis still stand on their own.

## Inversion probe

Twenty hand-written sentences where financial sentiment diverges from ordinary
sentiment — "the company will cut 500 jobs" is bad for employees and usually good for
the share price; "profit fell less than expected" is a decline that reads bullish.

This makes the domain-pretraining argument concrete instead of leaving it as a number
in a table, and it is the most memorable artefact in the project.

---

## Interview questions

**Q: Explain your loss function.**

Instead of a one-hot target I build a soft target where the annotated class receives
probability mass equal to the annotator agreement, and the remaining mass is spread
uniformly over the other classes. Then I minimise the cross-entropy between that
distribution and the model's predicted distribution. At 100% agreement it reduces
exactly to standard cross-entropy, so it only changes behaviour on examples where
humans actually disagreed.

**Q: Isn't this just label smoothing?**

It is label smoothing with a per-example ε instead of a global constant. That
distinction is the whole contribution: standard label smoothing has to use one ε
because datasets do not record per-example annotator confidence. PhraseBank does, so ε
can be measured rather than tuned. That is why my comparison includes a tuned uniform-ε
arm — beating that is the actual claim.

**Q: Why would this improve calibration but not accuracy?**

The soft target does not change which class has the most mass, so the argmax the model
is pushed toward is unchanged. What changes is how much probability the model is
rewarded for putting on that class. Training against softened targets on ambiguous
examples discourages the model from becoming maximally confident there, which is
exactly what calibration error measures. Accuracy depends only on the argmax, so it
should be roughly unaffected.

**Q: What if your method loses to uniform smoothing?**

Then I report it. The likely explanation is resolution: four discrete tiers is a very
coarse signal, and if annotator disagreement on this dataset is concentrated in
systematically ambiguous sentences rather than distributed as random label noise, a
symmetric smoothing model is the wrong correction. That would be a legitimate finding
about the limits of using agreement metadata this way, and it is stated as a possible
outcome in the README before the experiment runs.

**Q: Why train on the noisy split rather than the clean one?**

Because the method only does anything where agreement is below 1.0. Trained on
`allagree`, all three arms would receive identical one-hot targets and the comparison
would be vacuous. Training on `50agree` also gives roughly twice the data, so there is
a second question embedded: whether more-but-noisier data beats less-but-cleaner data.

**Q: Why evaluate on the clean test set instead of the noisy one?**

Evaluating against noisy labels measures agreement with annotator noise rather than
correctness. Holding the evaluation set at the 100%-agreement tier means every arm is
judged against the most trustworthy available standard, and differences between arms
reflect the training signal rather than the evaluation labels.

**Q: How do you know the improvement isn't noise?**

Five seeds per arm with mean and standard deviation reported. If the standard
deviations overlap substantially, I do not claim a difference. Given the dataset is
only a few thousand sentences, that check is not optional — it is the reason single-run
comparisons on this benchmark are unreliable in the first place.

**Q: You said minimising soft cross-entropy is equivalent to minimising KL divergence. Show that.**

The KL divergence from target `ỹ` to prediction `p` expands as `Σ ỹ log ỹ − Σ ỹ log p`.
The first term depends only on the target, which is fixed during optimisation, so it is
a constant with respect to the model parameters. Minimising KL is therefore equivalent
to minimising `−Σ ỹ log p`, which is exactly the soft cross-entropy I implement.
