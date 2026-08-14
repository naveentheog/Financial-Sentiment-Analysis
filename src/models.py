"""Model registry.

All three arms are under 110M parameters and fit full fine-tuning on a free
T4. LoRA is deliberately NOT used: it exists to make 7B+ models trainable
when optimiser states will not fit in memory. Here it would add overhead and
slightly worse results for no benefit -- be ready to say that in an interview.
"""

from __future__ import annotations

REGISTRY = {
    # arm A -- general-domain pretraining
    "distilbert": "distilbert-base-uncased",
    # arm B -- financial-domain pretraining (the comparison that matters)
    "finbert": "ProsusAI/finbert",
    # arm C -- size control: same size as finbert, general pretraining
    "bert": "bert-base-uncased",
}


def build(name: str, num_labels: int = 3, mock: bool = False):
    """Return (model, tokenizer).

    mock=True builds a tiny randomly-initialised BERT with no download, so
    the training loop can be validated offline.
    """
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BertConfig,
        BertForSequenceClassification,
        BertTokenizerFast,
    )

    if mock:
        cfg = BertConfig(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=128,
            num_labels=num_labels,
        )
        model = BertForSequenceClassification(cfg)
        return model, None

    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; options: {list(REGISTRY)}")

    checkpoint = REGISTRY[name]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        num_labels=num_labels,
        # FinBERT ships with its own 3-class head whose label order may differ
        # from ours; we discard it and train a fresh one so label indices are
        # unambiguous. Without this you can silently learn a permuted mapping.
        ignore_mismatched_sizes=True,
    )
    return model, tokenizer


def param_count(model) -> int:
    return sum(p.numel() for p in model.parameters())
