"""Stage 1 -- data foundation and the non-neural baseline.

    python stage1_data/run_stage1.py            # real data (needs HF login)
    python stage1_data/run_stage1.py --mock     # synthetic, for pipeline testing

Produces:
    results/splits.parquet   the single source of truth for every experiment
    results/results.csv      one row: the TF-IDF baseline
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src import data as D
from src.evaluate import evaluate_predictions, append_result


def tfidf_baseline(df, min_agreement, seed):
    """Bag-of-words floor. If a transformer barely beats this, say so."""
    tr = D.subset(df, "train", min_agreement)
    te = D.subset(df, "test", 1.00)  # always judge on clean labels

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_tr = vec.fit_transform(tr["sentence"])
    X_te = vec.transform(te["sentence"])

    clf = LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=seed, C=1.0
    )
    clf.fit(X_tr, tr["label"].values)

    probs = clf.predict_proba(X_te)
    return evaluate_predictions(probs, te["label"].values), len(tr), len(te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="synthetic data, no network")
    ap.add_argument(
        "--local",
        metavar="DIR",
        default=None,
        help="read raw Sentences_*.txt files from DIR instead of the Hub",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs("results", exist_ok=True)

    print("=" * 62)
    print("STAGE 1 -- DATA FOUNDATION")
    print("=" * 62)

    source = "MOCK" if args.mock else ("LOCAL" if args.local else "HUB")
    print(f"\n[1/5] loading configs ({source})")
    if args.mock:
        configs = D.make_mock_configs()
    elif args.local:
        configs = D.load_local_configs(args.local)
    else:
        configs = D.load_raw_configs()
    for name, _ in D.CONFIGS:
        print(f"  {name:22s} {len(configs[name]):>6,} sentences")

    print("\n[2/5] verifying nesting assumption")
    if not D.verify_nesting(configs):
        print("\n  ABORT: configs are not nested. The design assumes they are.")
        sys.exit(1)

    conflicts = D.check_label_consistency(configs)
    print(f"  label conflicts across configs: {conflicts}")

    print("\n[3/5] tagging agreement tiers")
    df = D.tag_tiers(configs)
    print(f"  superset size: {len(df):,}")
    print()
    print(D.describe(df).to_string())

    print("\n[4/5] building the single stratified split")
    df = D.build_splits(df, seed=args.seed)
    D.assert_no_leakage(df)
    print("  leakage check: PASSED (no sentence in two splits)")
    for s in ["train", "val", "test"]:
        n = (df["split"] == s).sum()
        n_clean = ((df["split"] == s) & (df["agreement"] == 1.0)).sum()
        print(f"  {s:5s} {n:>6,}   (of which 100%-agreement: {n_clean:,})")

    df.to_parquet(D.SPLIT_PATH, index=False)
    print(f"  wrote {D.SPLIT_PATH}")

    print("\n[5/5] TF-IDF + LogisticRegression baseline")
    for tier, tag in [(1.00, "allagree"), (0.50, "50agree")]:
        m, n_tr, n_te = tfidf_baseline(df, tier, args.seed)
        print(
            f"  train_tier={tag:9s} n_train={n_tr:>5,}  "
            f"macro_F1={m['macro_f1']:.4f}  ECE={m['ece']:.4f}"
        )
        append_result(
            {
                "model": "tfidf_logreg",
                "loss_type": "n/a",
                "train_tier": tag,
                "eval_tier": "allagree",
                "seed": args.seed,
                **m,
            }
        )

    print("\nStage 1 complete. results/splits.parquet is now the only data source.")


if __name__ == "__main__":
    main()
