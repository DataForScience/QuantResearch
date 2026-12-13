"""Draft the golden extraction set: about 230 labelled passages from earnings releases.

    uv run python build_golden.py

The labels are a first draft from a strong model working to the rubric below,
written to data/golden_extraction.csv with `reviewed` set to False on every
row. A golden set is only golden after a person has read it: open the file,
correct the labels you disagree with, and set `reviewed` to True. Notebook 1
reports how many rows have been reviewed next to every score.

Sampling is seeded, and every model answer is stored in
data/llm_cache_golden.jsonl, so a rerun reproduces the same file for free.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

import workshop as ws
from llm_client import LLMClient, strip_fences

SEED = 42
PER_TICKER = 3                          # cap per ticker in each stratum, so no company dominates
LABELER = "claude-opus-5-5"
TARGET = r"(guidance|outlook|forecast|expectations?|targets?|range)"
# Four strata. Changes to guidance are what a quant trades on and they are rare, so passages with
# raise or cut language are oversampled. The regex only picks candidates: the label comes from the
# rubric, and candidates the labeler calls "maintained" or "none" stay in as hard negatives.
STRATA = {
    "raise_language": (60, re.compile(rf"\b(rais(es|ed|ing)|increas(es|ed|ing)|lift(s|ed|ing)|boost(s|ed|ing)|upward)\b"
                                      rf"[^.]{{0,80}}\b{TARGET}\b|\b{TARGET}\b[^.]{{0,60}}\b(raised|increased|higher than)\b", re.I)),
    "cut_language": (70, re.compile(rf"\b(lower(s|ed|ing)|reduc(es|ed|ing)|cut(s|ting)?|withdr[ae]w(s|n|ing)?|suspend(s|ed|ing)|"
                                    rf"revis(es|ed|ing) down|downward)\b[^.]{{0,80}}\b{TARGET}\b|"
                                    rf"\b{TARGET}\b[^.]{{0,60}}\b(lowered|reduced|withdrawn|suspended|below (its|our|the) (prior|previous))\b", re.I)),
    "guidance_language": (50, re.compile(r"\b(outlook|guidance|expects?|expected|forecast|anticipates?|reaffirm(s|ed|ing)?|"
                                         r"full[- ]year|fiscal 20\d\d)\b", re.I)),
    "other": (50, re.compile(r"")),
}
MIN_CHARS = 100                         # short enough to admit headlines such as "... and Raises Full Year Guidance"
BOILERPLATE_RE = re.compile(r"forward-looking|non-GAAP|webcast|conference call|safe harbor|investor relations|"
                            r"reconciliation|undue reliance|headquartered|is a (global|leading)|about the company", re.I)

RUBRIC = """You are labelling passages from earnings press releases for a research dataset.
Label only what the passage itself says. Company names are masked as "the Company".

sentiment: the tilt of the passage for an investor in the company.
  positive: growth, records, results ahead of plan, better margins, a higher outlook.
  negative: declines, shortfalls, losses, impairments, restructuring, a lower outlook.
  neutral: facts with no clear tilt, or good and bad news in balance.

guidance: what the passage does to the company's forward-looking targets.
  raised: a target for a future period is increased relative to the previous target.
  lowered: a target is cut, narrowed downward, or withdrawn.
  maintained: an outlook is reaffirmed, or given with no stated change.
  none: the passage has no forward-looking target. Past results alone are "none".

risks: every category the passage names as a headwind or uncertainty. Use an empty list when it names none.
  demand: weak or uncertain customer demand, volumes, traffic, bookings.
  margins: cost inflation, pricing pressure, mix, promotions, wage costs.
  supply_chain: shortages, logistics, inventory, production constraints.
  fx: currency translation or exchange-rate effects.
  regulatory_legal: regulation, tariffs, litigation, investigations, tax rulings.
  macro: the economy, interest rates, consumer confidence, geopolitical conditions.
  liquidity_credit: debt, refinancing, credit losses, cash constraints.

rationale: one sentence that names the words in the passage that decided the labels."""


class GoldLabel(BaseModel):
    sentiment: Literal["negative", "neutral", "positive"]
    guidance: Literal["lowered", "maintained", "raised", "none"]
    risks: list[Literal["demand", "margins", "supply_chain", "fx", "regulatory_legal", "macro", "liquidity_credit"]]
    rationale: str = Field(description="One sentence naming the words that decided the labels")


def sample_passages() -> pd.DataFrame:
    releases = ws.load_releases()
    rows = []
    for r in releases.itertuples():
        for p in ws.paragraphs(ws.mask(r.text, r.ticker, r.company), min_chars=MIN_CHARS):
            if not BOILERPLATE_RE.search(p):
                stratum = next(name for name, (_, pattern) in STRATA.items() if pattern.search(p))
                rows.append({"ticker": r.ticker, "accession": r.accession, "filing_date": r.filing_date,
                             "passage": p, "stratum": stratum})
    pool = pd.DataFrame(rows).drop_duplicates("passage")
    rng = np.random.default_rng(SEED)
    pool = pool.iloc[rng.permutation(len(pool))]
    # Cuts are the rarest language of all, so that stratum may take more passages per ticker.
    picks = [pool[pool["stratum"] == name].groupby("ticker").head(2 * PER_TICKER if name == "cut_language" else PER_TICKER).head(n)
             for name, (n, _) in STRATA.items()]
    sample = pd.concat(picks).sort_values(["filing_date", "ticker"]).reset_index(drop=True)
    sample.insert(0, "id", [f"g{i:03d}" for i in range(len(sample))])
    return sample


def main():
    sample = sample_passages()
    llm = LLMClient("anthropic", LABELER, system=RUBRIC, effort="high", cache=ws.DATA / "llm_cache_golden.jsonl")

    def label(passage):
        reply = llm.complete(f"PASSAGE:\n{passage}", schema=GoldLabel, max_tokens=4000)
        return GoldLabel.model_validate_json(strip_fences(reply))

    with ThreadPoolExecutor(max_workers=8) as pool:  # the calls are independent, so run them side by side
        labels = list(pool.map(label, sample["passage"]))
    sample["sentiment"] = [l.sentiment for l in labels]
    sample["guidance"] = [l.guidance for l in labels]
    sample["risks"] = ["|".join(sorted(set(l.risks))) for l in labels]
    sample["rationale"] = [l.rationale for l in labels]
    sample["labeler"], sample["reviewed"] = LABELER, False
    sample["filing_date"] = pd.to_datetime(sample["filing_date"]).dt.date
    sample.to_csv(ws.DATA / "golden_extraction.csv", index=False)
    print(f"{len(sample)} passages written to data/golden_extraction.csv")
    print(llm.usage.summary())
    print(sample["sentiment"].value_counts().to_string())
    print(pd.crosstab(sample["stratum"], sample["guidance"]).to_string())


if __name__ == "__main__":
    main()
