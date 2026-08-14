"""Metrics. Macro-F1, per-class F1, and calibration error.

WHY MACRO-F1 AND NOT ACCURACY
-----------------------------
PhraseBank is ~60% neutral. A model that predicts "neutral" for everything
scores ~0.60 accuracy while being useless. Macro-F1 averages the per-class
F1 scores with equal weight, so failure on the small negative class cannot
hide behind success on neutral.

WHY ECE
-------
Accuracy asks "is the argmax right". ECE asks "when the model says 90%,
is it right 90% of the time". For anything that feeds a decision -- position
sizing, risk flags -- a confidently wrong model is worse than an uncertain one.
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

RESULTS_CSV = "results/results.csv"
LABELS = [0, 1, 2]
LABEL_NAMES = ["negative", "neutral", "positive"]


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    """ECE = sum over bins of (bin_size/n) * |accuracy(bin) - confidence(bin)|.

    Bins predictions by their top-class confidence, then measures the gap
    between how often the model is right in that bin and how confident it
    claimed to be. Zero means perfectly calibrated.
    """
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    n = len(labels)

    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        count = int(in_bin.sum())
        if count == 0:
            rows.append({"lo": lo, "hi": hi, "count": 0, "acc": np.nan, "conf": np.nan})
            continue
        acc_b = float(correct[in_bin].mean())
        conf_b = float(conf[in_bin].mean())
        ece += (count / n) * abs(acc_b - conf_b)
        rows.append({"lo": lo, "hi": hi, "count": count, "acc": acc_b, "conf": conf_b})

    return float(ece), pd.DataFrame(rows)


def evaluate_predictions(probs: np.ndarray, labels: np.ndarray) -> Dict:
    """All headline metrics from a probability matrix and gold labels."""
    pred = probs.argmax(axis=1)
    per_class = f1_score(labels, pred, labels=LABELS, average=None, zero_division=0)
    ece, _ = expected_calibration_error(probs, labels)

    return {
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "accuracy": float((pred == labels).mean()),
        "f1_negative": float(per_class[0]),
        "f1_neutral": float(per_class[1]),
        "f1_positive": float(per_class[2]),
        "ece": ece,
        "n_eval": int(len(labels)),
    }


def append_result(row: Dict, path: str = RESULTS_CSV) -> None:
    """One flat row per experiment. Every plot is built from this file.

    Flat beats nested here: pandas and matplotlib both want rows, and a
    single CSV means the analysis notebook never has to know which stage
    produced which number.

    Stages emit different column sets (stage 1 has no temperature, stage 3
    adds epsilon and probe_accuracy). Naively appending produces a ragged
    file that pandas refuses to parse, so we reconcile the union of columns
    and rewrite. The file is small -- a full rewrite costs nothing.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = pd.DataFrame([row])

    if os.path.exists(path):
        old = pd.read_csv(path)
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new

    combined.to_csv(path, index=False)
