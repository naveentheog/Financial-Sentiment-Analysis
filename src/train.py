"""Fine-tuning loop.

WHAT FINE-TUNING MEANS HERE
---------------------------
A pretrained backbone already knows language. We attach a freshly
initialised 3-class head and train EVERYTHING together at a small learning
rate (5e-5, roughly a thousandth of what you would use training from
scratch). Too high and the pretrained representations are destroyed --
catastrophic forgetting.

The dataset carries an `agreement` column that must travel with each example
all the way into the loss, which is why this file uses a custom Dataset and
collate function rather than the stock Trainer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.losses import build_soft_targets, soft_cross_entropy


@dataclass
class TrainConfig:
    model: str = "finbert"
    loss_type: str = "onehot"  # onehot | uniform | agreement
    epsilon: float = 0.1  # only used when loss_type == "uniform"
    train_tier: float = 0.50
    eval_tier: float = 1.00
    seed: int = 0
    epochs: int = 4
    lr: float = 5e-5
    batch_size: int = 16
    max_length: int = 128
    warmup_frac: float = 0.10
    mock: bool = False
    device: Optional[str] = None

    def tag(self) -> str:
        return f"{self.model}_{self.loss_type}_tr{self.train_tier}_s{self.seed}"


class PhraseDataset(Dataset):
    """Carries agreement alongside the tokenised text."""

    def __init__(self, df, tokenizer, max_length: int, mock: bool = False):
        self.labels = torch.tensor(df["label"].values, dtype=torch.long)
        self.agreement = torch.tensor(df["agreement"].values, dtype=torch.float)
        self.mock = mock

        if mock:
            n = len(df)
            g = torch.Generator().manual_seed(0)
            self.input_ids = torch.randint(0, 1000, (n, 16), generator=g)
            self.attention_mask = torch.ones_like(self.input_ids)
        else:
            enc = tokenizer(
                list(df["sentence"]),
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_tensors="pt",
            )
            self.input_ids = enc["input_ids"]
            self.attention_mask = enc["attention_mask"]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {
            "input_ids": self.input_ids[i],
            "attention_mask": self.attention_mask[i],
            "labels": self.labels[i],
            "agreement": self.agreement[i],
        }


def token_length_report(df, tokenizer, max_length: int) -> dict:
    """Check truncation before training, not after.

    If a meaningful fraction of sentences exceed max_length you are silently
    discarding text and every number is affected.
    """
    lens = [len(tokenizer.encode(s)) for s in df["sentence"]]
    lens = np.array(lens)
    return {
        "mean": float(lens.mean()),
        "p95": float(np.percentile(lens, 95)),
        "max": int(lens.max()),
        "frac_truncated": float((lens > max_length).mean()),
    }


@torch.no_grad()
def predict_proba(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, labels). Also used by the calibration step."""
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        all_logits.append(out.logits.cpu())
        all_labels.append(batch["labels"])
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    return torch.softmax(logits, dim=-1).numpy(), labels.numpy()


@torch.no_grad()
def collect_logits(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw logits -- temperature scaling must operate on these, not on probabilities."""
    model.eval()
    ls, ys = [], []
    for batch in loader:
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        )
        ls.append(out.logits.cpu())
        ys.append(batch["labels"])
    return torch.cat(ls), torch.cat(ys)


def train_model(cfg: TrainConfig, train_df, val_df, tokenizer, model):
    """Fine-tune, keeping the best-validation-macro-F1 checkpoint.

    Best-epoch selection matters: on ~2k training sentences the model starts
    overfitting within 3-4 epochs. Reporting the LAST epoch is part of why
    published numbers on this dataset are seed-fragile.
    """
    from sklearn.metrics import f1_score
    from torch.optim import AdamW

    device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model.to(device)

    train_ds = PhraseDataset(train_df, tokenizer, cfg.max_length, cfg.mock)
    val_ds = PhraseDataset(val_df, tokenizer, cfg.max_length, cfg.mock)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2)

    optim = AdamW(model.parameters(), lr=cfg.lr)
    total_steps = len(train_loader) * cfg.epochs
    warmup = int(cfg.warmup_frac * total_steps)

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    best_f1, best_state, history = -1.0, None, []

    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            targets = build_soft_targets(
                batch["labels"], batch["agreement"], cfg.loss_type, cfg.epsilon
            ).to(device)

            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            loss = soft_cross_entropy(out.logits, targets)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            running += loss.item()

        probs, labels = predict_proba(model, val_loader, device)
        val_f1 = f1_score(labels, probs.argmax(1), average="macro", zero_division=0)
        history.append(
            {"epoch": epoch, "train_loss": running / len(train_loader), "val_macro_f1": val_f1}
        )
        print(
            f"    epoch {epoch}  loss {running/len(train_loader):.4f}  "
            f"val_macro_f1 {val_f1:.4f}" + ("  <- best" if val_f1 > best_f1 else "")
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, {"best_val_macro_f1": best_f1, "history": history, "device": device}
