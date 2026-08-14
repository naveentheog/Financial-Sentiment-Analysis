"""Stage 3 -- the contribution: agreement-weighted soft targets.

Three loss arms, identical in every other respect, all trained on the NOISY
sentences_50agree split (the noise is the point) and all evaluated on the
CLEAN allagree test split.

    arm 1  onehot      standard cross-entropy            (control)
    arm 2  uniform     label smoothing, tuned epsilon    (the fair rival)
    arm 3  agreement   per-example smoothing from data   (ours)

Arm 2 is mandatory. Without it a reviewer says you rediscovered label
smoothing. Beating a TUNED uniform epsilon is what shows the agreement
signal carries per-example information.

    python stage3_agreement_loss/run_stage3.py --seeds 5
    python stage3_agreement_loss/run_stage3.py --mock --seeds 1 --epochs 1
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src import data as D
from src import models as M
from src.calibrate import apply_temperature, fit_temperature
from src.evaluate import append_result, evaluate_predictions
from src.probe import probe_frame
from src.train import PhraseDataset, TrainConfig, collect_logits, train_model

EPSILON_GRID = [0.05, 0.10, 0.15, 0.20]


def train_and_eval(cfg, df, probe_df=None):
    """Train on the noisy tier, evaluate on the clean test split."""
    train_df = D.subset(df, "train", cfg.train_tier)
    val_df = D.subset(df, "val", cfg.train_tier)
    test_df = D.subset(df, "test", 1.00)  # always clean labels for judgement

    model, tokenizer = M.build(cfg.model, mock=cfg.mock)
    model, info = train_model(cfg, train_df, val_df, tokenizer, model)
    device = info["device"]

    val_ds = PhraseDataset(val_df, tokenizer, cfg.max_length, cfg.mock)
    val_logits, val_labels = collect_logits(model, DataLoader(val_ds, batch_size=64), device)
    temperature = fit_temperature(val_logits, val_labels)

    test_ds = PhraseDataset(test_df, tokenizer, cfg.max_length, cfg.mock)
    logits, labels = collect_logits(model, DataLoader(test_ds, batch_size=64), device)

    pre = evaluate_predictions(torch.softmax(logits, -1).numpy(), labels.numpy())
    post = evaluate_predictions(apply_temperature(logits, temperature), labels.numpy())

    row = {
        "model": cfg.model,
        "loss_type": cfg.loss_type,
        "epsilon": cfg.epsilon if cfg.loss_type == "uniform" else np.nan,
        "train_tier": cfg.train_tier,
        "eval_tier": "allagree",
        "seed": cfg.seed,
        "temperature": temperature,
        "best_val_macro_f1": info["best_val_macro_f1"],
        **pre,
        "ece_post": post["ece"],
    }

    # optional inversion probe
    if probe_df is not None:
        p_ds = PhraseDataset(probe_df, tokenizer, cfg.max_length, cfg.mock)
        p_logits, p_labels = collect_logits(model, DataLoader(p_ds, batch_size=32), device)
        p_pred = p_logits.argmax(-1).numpy()
        row["probe_accuracy"] = float((p_pred == p_labels.numpy()).mean())

    return row, info


def tune_epsilon(df, base, seeds=1):
    """Grid-search uniform epsilon on VALIDATION macro-F1.

    Tuning the rival properly is what makes the comparison honest.
    """
    print("\n--- tuning uniform-smoothing epsilon on validation ---")
    best_eps, best_f1 = None, -1.0
    for eps in EPSILON_GRID:
        f1s = []
        for seed in range(seeds):
            cfg = TrainConfig(**{**base, "loss_type": "uniform", "epsilon": eps, "seed": seed})
            _, info = train_and_eval(cfg, df)
            f1s.append(info["best_val_macro_f1"])
        mean_f1 = float(np.mean(f1s))
        print(f"  epsilon={eps:.2f}  val_macro_f1={mean_f1:.4f}")
        if mean_f1 > best_f1:
            best_f1, best_eps = mean_f1, eps
    print(f"  selected epsilon = {best_eps}")
    return best_eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="finbert")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--tune-seeds", type=int, default=1)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    df = D.load_splits()
    probe_df = probe_frame()

    base = dict(
        model=args.model,
        train_tier=0.50,  # train on the NOISY superset -- the noise is the point
        epochs=args.epochs,
        mock=args.mock,
    )

    print("=" * 62)
    print("STAGE 3 -- AGREEMENT-WEIGHTED LOSS")
    print("=" * 62)

    best_eps = tune_epsilon(df, base, seeds=args.tune_seeds)

    print("\n--- three-arm comparison across seeds ---")
    summary = {}
    for loss_type in ["onehot", "uniform", "agreement"]:
        rows = []
        for seed in range(args.seeds):
            cfg = TrainConfig(
                **{**base, "loss_type": loss_type, "epsilon": best_eps, "seed": seed}
            )
            print(f"\n[{loss_type}] seed {seed}")
            row, _ = train_and_eval(cfg, df, probe_df)
            append_result(row)
            rows.append(row)
            print(
                f"  macro_F1 {row['macro_f1']:.4f}  ECE {row['ece']:.4f} "
                f"-> {row['ece_post']:.4f}  probe {row.get('probe_accuracy', float('nan')):.2f}"
            )
        summary[loss_type] = {
            "macro_f1": (np.mean([r["macro_f1"] for r in rows]),
                         np.std([r["macro_f1"] for r in rows])),
            "ece": (np.mean([r["ece"] for r in rows]),
                    np.std([r["ece"] for r in rows])),
        }

    print("\n" + "=" * 62)
    print("RESULT (mean +/- std over seeds, evaluated on clean allagree test)")
    print("=" * 62)
    print(f"{'loss':<12}{'macro_F1':>18}{'ECE':>18}")
    for k, v in summary.items():
        f1m, f1s = v["macro_f1"]
        em, es = v["ece"]
        print(f"{k:<12}{f1m:>10.4f} +/-{f1s:<5.4f}{em:>10.4f} +/-{es:<5.4f}")

    print(
        "\nHypothesis: 'agreement' improves ECE over both rivals while macro_F1\n"
        "stays roughly flat. If ECE does not beat tuned 'uniform', report that\n"
        "honestly -- four discrete tiers may be too coarse a signal."
    )


if __name__ == "__main__":
    main()
