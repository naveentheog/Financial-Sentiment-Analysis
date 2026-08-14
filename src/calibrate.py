"""Temperature scaling (Guo et al., 2017).

THE MATH -- two properties worth being able to prove on a whiteboard.

1. ARGMAX IS PRESERVED.
   Dividing every logit by the same positive constant T cannot change which
   logit is largest. So accuracy and F1 are mathematically UNCHANGED. Only
   the confidence distribution moves. This is what makes temperature scaling
   free: it can improve calibration without any accuracy cost.

2. THE FIT IS A CONVEX 1-D PROBLEM.
   We minimise negative log-likelihood on the validation set over the single
   scalar T. One parameter, no architecture change, no retraining.

T > 1 softens overconfident predictions (raises entropy).
T < 1 sharpens underconfident ones.
Fine-tuned transformers on small datasets nearly always want T > 1.

CRITICAL: fit T on VALIDATION logits, never on test. Fitting on test silently
invalidates every ECE number you report.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar


def fit_temperature(
    val_logits: torch.Tensor, val_labels: torch.Tensor, bounds=(0.05, 10.0)
) -> float:
    """Find T minimising NLL on validation."""

    def nll(t: float) -> float:
        scaled = val_logits / t
        return F.cross_entropy(scaled, val_labels).item()

    res = minimize_scalar(nll, bounds=bounds, method="bounded")
    return float(res.x)


def apply_temperature(logits: torch.Tensor, temperature: float) -> np.ndarray:
    """Return calibrated probabilities."""
    return torch.softmax(logits / temperature, dim=-1).numpy()


def sanity_check_argmax_preserved(logits: torch.Tensor, temperature: float) -> bool:
    """Verify property 1 empirically. Cheap insurance, and a nice thing to
    have actually run when an interviewer asks whether calibration costs
    accuracy."""
    before = logits.argmax(dim=-1)
    after = (logits / temperature).argmax(dim=-1)
    return bool((before == after).all())
