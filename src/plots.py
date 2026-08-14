"""All figures, built from results/results.csv only.

    python -m src.plots
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = "results/results.csv"
OUT = "plots"
TIER_ORDER = ["allagree", "75agree", "66agree", "50agree"]
TIER_X = {"allagree": 1.00, "75agree": 0.75, "66agree": 0.66, "50agree": 0.50}


def agreement_curve(df):
    """F1 against annotator agreement -- the headline analysis figure."""
    sub = df[df["model"] != "tfidf_logreg"]
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for model, g in sub.groupby("model"):
        stats = (
            g.groupby("eval_tier")["macro_f1"].agg(["mean", "std"]).reindex(TIER_ORDER).dropna()
        )
        x = [TIER_X[t] for t in stats.index]
        ax.errorbar(x, stats["mean"], yerr=stats["std"].fillna(0), marker="o",
                    capsize=3, label=model, lw=2)
    ax.set_xlabel("annotator agreement of evaluation set")
    ax.set_ylabel("macro F1")
    ax.set_title("Performance degrades as human annotators disagree")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/agreement_curve.png", dpi=150)
    plt.close(fig)


def loss_comparison(df):
    """The contribution figure: three loss arms, macro-F1 and ECE side by side."""
    sub = df[df["loss_type"].isin(["onehot", "uniform", "agreement"])]
    sub = sub[sub["eval_tier"] == "allagree"]
    if sub.empty:
        return

    order = ["onehot", "uniform", "agreement"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))

    stats = sub.groupby("loss_type")["macro_f1"].agg(["mean", "std"]).reindex(order).dropna()
    a1.bar(range(len(stats)), stats["mean"], yerr=stats["std"].fillna(0),
           capsize=4, color=["#888", "#5a8", "#357"])
    a1.set_xticks(range(len(stats)))
    a1.set_xticklabels(stats.index, rotation=15)
    a1.set_title("Macro F1 (higher better)")
    a1.grid(alpha=0.3, axis="y")

    ece_stats = sub.groupby("loss_type")[["ece", "ece_post"]].mean().reindex(order).dropna()
    x = np.arange(len(ece_stats))
    a2.bar(x - 0.2, ece_stats["ece"], 0.4, label="before temperature scaling", color="#c66")
    a2.bar(x + 0.2, ece_stats["ece_post"], 0.4, label="after temperature scaling", color="#357")
    a2.set_xticks(x)
    a2.set_xticklabels(ece_stats.index, rotation=15)
    a2.set_title("Calibration error (lower better)")
    a2.grid(alpha=0.3, axis="y")
    a2.legend()

    fig.suptitle("Agreement-weighted targets vs tuned uniform smoothing")
    fig.tight_layout()
    fig.savefig(f"{OUT}/loss_comparison.png", dpi=150)
    plt.close(fig)


def calibration_effect(df):
    """ECE before and after temperature scaling."""
    sub = df[(df["eval_tier"] == "allagree") & df["ece_post"].notna()]
    if sub.empty:
        return
    stats = sub.groupby("model")[["ece", "ece_post"]].mean()
    x = np.arange(len(stats))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - 0.2, stats["ece"], 0.4, label="before")
    ax.bar(x + 0.2, stats["ece_post"], 0.4, label="after temperature scaling")
    ax.set_xticks(x)
    ax.set_xticklabels(stats.index)
    ax.set_ylabel("expected calibration error")
    ax.set_title("Temperature scaling reduces ECE at zero accuracy cost")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUT}/calibration.png", dpi=150)
    plt.close(fig)


def per_class(df):
    """Per-class F1 -- shows what macro-F1 averages away."""
    sub = df[(df["eval_tier"] == "allagree") & (df["model"] != "tfidf_logreg")]
    if sub.empty:
        return
    cols = ["f1_negative", "f1_neutral", "f1_positive"]
    stats = sub.groupby("model")[cols].mean()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    stats.plot(kind="bar", ax=ax, rot=0)
    ax.set_ylabel("F1")
    ax.set_title("Per-class F1: neutral is easy, negative is hard")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(f"{OUT}/per_class_f1.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(RESULTS)
    for fn in (agreement_curve, loss_comparison, calibration_effect, per_class):
        try:
            fn(df)
        except Exception as exc:  # a missing stage should not kill the rest
            print(f"  skipped {fn.__name__}: {exc}")
    print(f"figures written to {OUT}/")


if __name__ == "__main__":
    main()
