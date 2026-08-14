"""The inversion probe.

Financial sentiment is not ordinary sentiment. "The company will cut 500
jobs" is bad news for employees and usually GOOD news for the share price.
"Profit fell less than expected" is literally a decline and reads bullish.

A model pretrained on movie reviews learns the ordinary reading. A model
pretrained on financial text should learn the investor reading. This probe
set makes that difference concrete instead of leaving it as a number in a
table -- it is the most memorable artefact in the project.

Labels are the INVESTOR-PERSPECTIVE gold label, which is what PhraseBank
annotates.
"""

from __future__ import annotations

import pandas as pd

NEGATIVE, NEUTRAL, POSITIVE = 0, 1, 2

# (sentence, investor_label, why_it_is_tricky)
PROBE = [
    ("The company will cut 500 jobs to reduce operating costs.", POSITIVE,
     "layoffs read negative in ordinary sentiment, positive for margins"),
    ("Quarterly profit fell less than analysts had expected.", POSITIVE,
     "a decline that beats expectations"),
    ("Revenue grew 12% but missed guidance.", NEGATIVE,
     "growth that still disappoints"),
    ("The firm announced a major expansion funded entirely by new debt.", NEUTRAL,
     "expansion sounds positive, leverage complicates it"),
    ("Losses narrowed to EUR 2 million from EUR 9 million.", POSITIVE,
     "still a loss, but improving"),
    ("The board suspended the dividend to preserve cash.", NEGATIVE,
     "prudent-sounding language, bearish signal"),
    ("Sales were flat year on year.", NEUTRAL,
     "genuinely neutral, models often force a polarity"),
    ("The company beat consensus despite a challenging environment.", POSITIVE,
     "negative clause dominates surface sentiment"),
    ("Operating margin declined 300 basis points.", NEGATIVE,
     "requires domain knowledge of basis points"),
    ("The acquisition is expected to be earnings accretive from 2027.", POSITIVE,
     "'accretive' is finance-specific vocabulary"),
    ("The company issued a profit warning for the second half.", NEGATIVE,
     "clear once you know the term"),
    ("Costs rose sharply as the firm scaled its distribution network.", NEUTRAL,
     "rising costs with a growth justification"),
    ("Free cash flow turned positive for the first time in three years.", POSITIVE,
     "'three years' of implied difficulty may mislead"),
    ("The regulator opened an inquiry into the company's accounting.", NEGATIVE,
     "neutral phrasing, serious implication"),
    ("Net sales decreased to EUR 22 million from EUR 30 million.", NEGATIVE,
     "straightforward control item"),
    ("The order backlog reached a record high.", POSITIVE,
     "straightforward control item"),
    ("The company completed the divestment of its loss-making unit.", POSITIVE,
     "'loss-making' surface-negative, divestment is positive"),
    ("Headcount reductions will incur a one-off charge of EUR 5 million.", NEUTRAL,
     "one-off charge against future savings"),
    ("Guidance was withdrawn citing macroeconomic uncertainty.", NEGATIVE,
     "hedged language, bearish"),
    ("The share buyback programme was extended by twelve months.", POSITIVE,
     "requires knowing buybacks support price"),
]


def probe_frame() -> pd.DataFrame:
    df = pd.DataFrame(PROBE, columns=["sentence", "label", "note"])
    df["agreement"] = 1.0  # treated as clean for evaluation purposes
    return df
