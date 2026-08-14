"""Data foundation for the Financial PhraseBank agreement study.

THE LOAD-BEARING FACT
---------------------
The four PhraseBank configs are NESTED, not disjoint:

    allagree (100%) subset-of 75agree subset-of 66agree subset-of 50agree

If you load `allagree` for training and `50agree` for evaluation, your
training sentences are inside your test set. Every number you report is
then contaminated.

This module therefore does ONE split, at the 50agree superset level, tags
each sentence with the highest agreement tier it belongs to, and writes the
result to disk. Every downstream experiment reads that file and filters it.
Nothing else is allowed to call load_dataset().
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# highest tier first -- order matters for tagging
CONFIGS = [
    ("sentences_allagree", 1.00),
    ("sentences_75agree", 0.75),
    ("sentences_66agree", 0.66),
    ("sentences_50agree", 0.50),
]

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}
SPLIT_PATH = "results/splits.parquet"


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_raw_configs() -> Dict[str, pd.DataFrame]:
    """Load all four configs from the HuggingFace Hub.

    The dataset is gated: create a HF account, accept the licence on the
    dataset page, then run `hf auth login` before calling this.

    VERSION NOTE
    ------------
    PhraseBank is a script-based dataset. `datasets` 4.0 removed script
    support entirely, so this requires datasets<4.0 AND trust_remote_code:

        pip install "datasets<4.0"

    If that is not an option, use load_local_configs() instead.
    """
    from datasets import load_dataset

    out = {}
    for name, _ in CONFIGS:
        ds = load_dataset(
            "takala/financial_phrasebank",
            name,
            split="train",
            trust_remote_code=True,
        )
        out[name] = pd.DataFrame({"sentence": ds["sentence"], "label": ds["label"]})
    return out


LOCAL_FILES = {
    "sentences_allagree": "Sentences_AllAgree.txt",
    "sentences_75agree": "Sentences_75Agree.txt",
    "sentences_66agree": "Sentences_66Agree.txt",
    "sentences_50agree": "Sentences_50Agree.txt",
}

LABEL_FROM_TEXT = {"negative": 0, "neutral": 1, "positive": 2}


def load_local_configs(root: str = "data/FinancialPhraseBank-v1.0") -> Dict[str, pd.DataFrame]:
    """Fallback: read the four raw .txt files directly.

    Each line is `sentence@label`. Files are latin-1 encoded, not UTF-8 --
    reading them as UTF-8 raises a decode error on the euro sign and a few
    accented characters.

    Download the FinancialPhraseBank-v1.0 archive, unzip it, and point
    `root` at the folder containing the four Sentences_*.txt files.
    """
    out = {}
    for name, filename in LOCAL_FILES.items():
        path = os.path.join(root, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Unzip FinancialPhraseBank-v1.0 into {root}/"
            )

        sentences, labels = [], []
        with open(path, encoding="latin-1") as fh:
            for line in fh:
                line = line.strip()
                if not line or "@" not in line:
                    continue
                text, _, tag = line.rpartition("@")
                tag = tag.strip().lower()
                if tag not in LABEL_FROM_TEXT:
                    continue
                sentences.append(text.strip())
                labels.append(LABEL_FROM_TEXT[tag])

        out[name] = pd.DataFrame({"sentence": sentences, "label": labels})
    return out


def make_mock_configs(seed: int = 0) -> Dict[str, pd.DataFrame]:
    """Synthetic stand-in with the same nesting structure, for testing offline.

    Used to validate the pipeline without network access. Never use for results.
    """
    rng = np.random.default_rng(seed)
    n = 2000
    sentences = [f"mock financial sentence number {i}" for i in range(n)]
    labels = rng.choice([0, 1, 2], size=n, p=[0.13, 0.60, 0.27])

    # assign each sentence a true tier, then build nested configs from it
    tiers = rng.choice([1.00, 0.75, 0.66, 0.50], size=n, p=[0.47, 0.24, 0.16, 0.13])
    df = pd.DataFrame({"sentence": sentences, "label": labels, "tier": tiers})

    out = {}
    for name, level in CONFIGS:
        sub = df[df["tier"] >= level][["sentence", "label"]].reset_index(drop=True)
        out[name] = sub
    return out


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------
def verify_nesting(configs: Dict[str, pd.DataFrame]) -> bool:
    """Assert allagree subset-of 75agree subset-of 66agree subset-of 50agree.

    Returns True if the assumption holds. If it does not, the whole
    experimental design is invalid and must be reconsidered -- so this is
    checked before anything else runs.
    """
    sets = {name: set(configs[name]["sentence"]) for name, _ in CONFIGS}
    order = [name for name, _ in CONFIGS]  # tightest -> loosest

    ok = True
    for tighter, looser in zip(order, order[1:]):
        missing = sets[tighter] - sets[looser]
        status = "OK" if not missing else f"FAIL ({len(missing)} orphans)"
        print(f"  {tighter:22s} subset-of {looser:22s} : {status}")
        ok = ok and not missing
    return ok


def check_label_consistency(configs: Dict[str, pd.DataFrame]) -> int:
    """Count sentences whose label differs between configs.

    Should be zero: the tiers filter by annotator agreement, they do not
    relabel. A nonzero count means duplicate sentences with conflicting
    labels, which must be dropped.
    """
    seen: Dict[str, int] = {}
    conflicts = 0
    for name, _ in CONFIGS:
        for s, l in zip(configs[name]["sentence"], configs[name]["label"]):
            if s in seen and seen[s] != l:
                conflicts += 1
            seen[s] = l
    return conflicts


# --------------------------------------------------------------------------
# tier tagging + splitting
# --------------------------------------------------------------------------
def tag_tiers(configs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the superset frame with an `agreement` column per sentence.

    A sentence's agreement is the HIGHEST tier it appears in.
    """
    base = configs["sentences_50agree"].drop_duplicates("sentence").copy()
    agreement = pd.Series(0.50, index=base.index)

    # walk loosest -> tightest so tighter tiers overwrite
    for name, level in reversed(CONFIGS):
        members = set(configs[name]["sentence"])
        mask = base["sentence"].isin(members)
        agreement[mask] = level

    base["agreement"] = agreement.values
    return base.reset_index(drop=True)


def build_splits(
    df: pd.DataFrame, seed: int = 42, val_frac: float = 0.15, test_frac: float = 0.15
) -> pd.DataFrame:
    """One stratified split, stratifying jointly on (label, agreement).

    Joint stratification matters: stratifying on label alone could put most
    low-agreement sentences in train and most high-agreement ones in test,
    which would confound every tier comparison downstream.
    """
    strata = df["label"].astype(str) + "_" + df["agreement"].astype(str)

    train_idx, hold_idx = train_test_split(
        df.index, test_size=val_frac + test_frac, random_state=seed, stratify=strata
    )
    rel = test_frac / (val_frac + test_frac)
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=rel, random_state=seed, stratify=strata[hold_idx]
    )

    out = df.copy()
    out["split"] = "train"
    out.loc[val_idx, "split"] = "val"
    out.loc[test_idx, "split"] = "test"
    return out


def assert_no_leakage(df: pd.DataFrame) -> None:
    """No sentence may appear in more than one split."""
    counts = df.groupby("sentence")["split"].nunique()
    bad = counts[counts > 1]
    assert len(bad) == 0, f"{len(bad)} sentences appear in multiple splits"


# --------------------------------------------------------------------------
# consumption
# --------------------------------------------------------------------------
def load_splits(path: str = SPLIT_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found -- run stage1_data/run_stage1.py first"
        )
    return pd.read_parquet(path)


def subset(df: pd.DataFrame, split: str, min_agreement: float = 0.50) -> pd.DataFrame:
    """Filter to one split at or above an agreement tier.

    This is the ONLY way experiments should select data. Training on
    `subset(df,'train',1.00)` and evaluating on `subset(df,'test',1.00)`
    is safe because the split was assigned before any tier filtering.
    """
    return df[(df["split"] == split) & (df["agreement"] >= min_agreement)].reset_index(
        drop=True
    )


def describe(df: pd.DataFrame) -> pd.DataFrame:
    """Counts by agreement tier x label, for the stage-1 deliverable table."""
    t = df.pivot_table(
        index="agreement", columns="label", values="sentence", aggfunc="count", fill_value=0
    )
    t.columns = [LABEL_NAMES[c] for c in t.columns]
    t["total"] = t.sum(axis=1)
    return t.sort_index(ascending=False)
