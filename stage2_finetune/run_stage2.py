"""Stage 2 -- fine-tune the three model arms.

    # reproduce the published FinBERT number first (the correctness gate)
    python stage2_finetune/run_stage2.py --models finbert --train-tier 1.0 --seeds 1

    # the full comparison
    python stage2_finetune/run_stage2.py --models distilbert finbert bert --seeds 5

    # offline pipeline test, no downloads
    python stage2_finetune/run_stage2.py --mock --seeds 1 --epochs 1

Appends one row per (model, seed, eval_tier) to results/results.csv.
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
from src.calibrate import apply_temperature, fit_temperature, sanity_check_argmax_preserved
from src.evaluate import append_result, evaluate_predictions
from src.train import (
    PhraseDataset,
    TrainConfig,
    collect_logits,
    token_length_report,
    train_model,
)

TIERS = [(1.00, "allagree"), (0.75, "75agree"), (0.66, "66agree"), (0.50, "50agree")]


def run_one(cfg: TrainConfig, df):
    train_df = D.subset(df, "train", cfg.train_tier)
    val_df = D.subset(df, "val", cfg.train_tier)

    model, tokenizer = M.build(cfg.model, mock=cfg.mock)
    print(f"  params: {M.param_count(model):,}")

    if not cfg.mock:
        rep = token_length_report(train_df, tokenizer, cfg.max_length)
        print(
            f"  tokens: mean {rep['mean']:.1f}  p95 {rep['p95']:.0f}  "
            f"max {rep['max']}  truncated {rep['frac_truncated']:.2%}"
        )

    model, info = train_model(cfg, train_df, val_df, tokenizer, model)
    device = info["device"]

    # --- calibration: fit T on VALIDATION, never on test ---
    val_ds = PhraseDataset(val_df, tokenizer, cfg.max_length, cfg.mock)
    val_logits, val_labels = collect_logits(
        model, DataLoader(val_ds, batch_size=64), device
    )
    temperature = fit_temperature(val_logits, val_labels)
    assert sanity_check_argmax_preserved(val_logits, temperature)
    print(f"  fitted temperature: {temperature:.3f}  (argmax preserved: yes)")

    # --- evaluate on every agreement tier: this is the agreement curve ---
    for tier, tag in TIERS:
        test_df = D.subset(df, "test", tier)
        if len(test_df) < 20:
            continue
        ds = PhraseDataset(test_df, tokenizer, cfg.max_length, cfg.mock)
        logits, labels = collect_logits(model, DataLoader(ds, batch_size=64), device)

        pre = evaluate_predictions(torch.softmax(logits, -1).numpy(), labels.numpy())
        post = evaluate_predictions(apply_temperature(logits, temperature), labels.numpy())

        append_result(
            {
                "model": cfg.model,
                "loss_type": cfg.loss_type,
                "train_tier": cfg.train_tier,
                "eval_tier": tag,
                "seed": cfg.seed,
                "temperature": temperature,
                "best_val_macro_f1": info["best_val_macro_f1"],
                **pre,
                "ece_post": post["ece"],
            }
        )
        print(
            f"    eval@{tag:9s} macro_F1 {pre['macro_f1']:.4f}  "
            f"ECE {pre['ece']:.4f} -> {post['ece']:.4f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["distilbert", "finbert", "bert"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--train-tier", type=float, default=1.00)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    df = D.load_splits()
    print("=" * 62)
    print("STAGE 2 -- FINE-TUNING")
    print("=" * 62)

    for name in args.models:
        for seed in range(args.seeds):
            cfg = TrainConfig(
                model=name,
                loss_type="onehot",
                train_tier=args.train_tier,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                mock=args.mock,
            )
            print(f"\n[{name}] seed {seed}  train_tier={args.train_tier}")
            run_one(cfg, df)

    print("\nStage 2 complete -> results/results.csv")


if __name__ == "__main__":
    main()
