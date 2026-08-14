"""The three loss variants. This file is the contribution of the project.

THE IDEA
--------
Standard cross-entropy uses a one-hot target: y = [0, 1, 0]. That asserts
the label is certain. PhraseBank tells us it often is not -- a sentence at
50% agreement had half the annotators disagreeing.

Label smoothing already softens targets, but with a single constant epsilon
chosen by grid search, applied identically to every example. It has to be,
because datasets do not usually record per-example annotator confidence.

PhraseBank does. So we can set the smoothing PER EXAMPLE from the measured
agreement:

    y_tilde[i] = a * y[i] + (1 - a) / (K - 1) * (1 - y[i])

where a is that sentence's agreement level and K is the number of classes.
At a = 1.0 this reduces exactly to one-hot, so clean examples are untouched.
At a = 0.5, half the probability mass moves off the annotated label.

WHY IT SHOULD HELP
------------------
Minimising cross-entropy against a soft target is equivalent to minimising
KL divergence to that target distribution. We are instructing the model to
be uncertain exactly where humans were uncertain, instead of forcing
confident predictions onto genuinely ambiguous sentences.

WHAT TO EXPECT
--------------
The gain should appear in CALIBRATION (ECE), not accuracy. Macro-F1 may be
flat. That is the hypothesis, and it is falsifiable -- see the stage 3 README.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

NUM_CLASSES = 3


def build_soft_targets(
    labels: torch.Tensor,
    agreement: torch.Tensor,
    mode: str,
    epsilon: float = 0.1,
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Construct target distributions under one of three regimes.

    mode="onehot"      -> standard cross-entropy target (the control)
    mode="uniform"     -> label smoothing with a fixed epsilon (the fair rival)
    mode="agreement"   -> per-example smoothing from annotator agreement (ours)
    """
    one_hot = F.one_hot(labels, num_classes).float()

    if mode == "onehot":
        return one_hot

    if mode == "uniform":
        # every example smoothed by the same constant
        return one_hot * (1.0 - epsilon) + (1.0 - one_hot) * epsilon / (num_classes - 1)

    if mode == "agreement":
        # a is per-example; unsqueeze to broadcast across the class axis
        a = agreement.float().unsqueeze(1)
        return one_hot * a + (1.0 - one_hot) * (1.0 - a) / (num_classes - 1)

    raise ValueError(f"unknown mode: {mode!r}")


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """-sum_i y_tilde_i * log p_i, averaged over the batch.

    log_softmax rather than log(softmax(.)) for numerical stability: it
    subtracts the max logit internally, avoiding overflow in exp().

    Note this reduces to nn.CrossEntropyLoss exactly when targets are one-hot,
    which is asserted in the unit test -- so the control arm is provably the
    standard objective, not an approximation of it.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    return -(targets * log_probs).sum(dim=-1).mean()


def effective_epsilon(agreement: torch.Tensor) -> torch.Tensor:
    """The implied per-example smoothing strength, for reporting.

    Useful in the writeup: lets you state the mean smoothing your method
    applied, so the comparison against the tuned uniform epsilon is honest.
    """
    return 1.0 - agreement.float()
