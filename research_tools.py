"""A point-in-time search index over SEC filings, shared by notebooks 2 and 3.

Notebook 2 builds the pieces one at a time and saves the result. This module
loads that result and wraps the same hybrid search in one class:

    from research_tools import FilingIndex
    index = FilingIndex.load()
    hits = index.search("export controls on chips", ticker="NVDA", as_of="2026-01-15")

`as_of` is the point-in-time guard. A chunk is visible only if EDGAR had
accepted its filing by that moment, so a historical question never reads a
document from its own future.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

DATA = Path("data")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE's instruction for short queries
RRF_K = 60       # Cormack et al. (2009): damps the top ranks so neither list dominates
CANDIDATES = 50  # depth of each retriever's list before fusion
TOKEN_RE = re.compile(r"[a-z]+|\d[\d,]*(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    """Lower-case words, and numbers kept whole, so 112,010 matches as one exact term."""
    return TOKEN_RE.findall(text.lower())


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: each list votes 1 / (k + rank) for every item it returns."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


def as_timestamp(as_of) -> pd.Timestamp:
    stamp = pd.Timestamp(as_of)
    return stamp.tz_localize("America/New_York") if stamp.tzinfo is None else stamp


class FilingIndex:
    """BM25 and dense retrieval over filing chunks, fused with RRF, filtered by ticker and time."""

    def __init__(self, chunks: pd.DataFrame, embeddings: np.ndarray, embedder=None):
        assert len(chunks) == len(embeddings)
        self.chunks = chunks.reset_index(drop=True)
        self.embeddings = embeddings
        self.bm25 = BM25Okapi([tokenize(text) for text in self.chunks["embed_text"]])
        self._embedder = embedder

    @classmethod
    def load(cls, data: Path = DATA) -> "FilingIndex":
        return cls(pd.read_parquet(data / "filing_chunks.parquet"), np.load(data / "filing_embeddings.npy"))

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(EMBED_MODEL)
        return self._embedder

    def visible(self, ticker: str | None = None, as_of=None) -> np.ndarray:
        """Boolean mask of the chunks a query is allowed to see."""
        mask = np.ones(len(self.chunks), dtype=bool)
        if ticker is not None:
            mask &= (self.chunks["ticker"] == ticker).to_numpy()
        if as_of is not None:
            mask &= (self.chunks["accepted"] <= as_timestamp(as_of)).to_numpy()
        return mask

    def _top(self, scores: np.ndarray, mask: np.ndarray, k: int) -> list[int]:
        scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores, kind="stable")[:k]
        return [int(i) for i in order if np.isfinite(scores[i])]

    def bm25_search(self, query: str, mask: np.ndarray, k: int = CANDIDATES) -> list[int]:
        return self._top(self.bm25.get_scores(tokenize(query)), mask, k)

    def dense_search(self, query: str, mask: np.ndarray, k: int = CANDIDATES) -> list[int]:
        vector = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
        return self._top(self.embeddings @ vector, mask, k)

    def search(self, query: str, k: int = 6, ticker: str | None = None, as_of=None) -> pd.DataFrame:
        """The top k chunks for a query, among those visible for the ticker at the as-of time."""
        mask = self.visible(ticker, as_of)
        fused = rrf([self.bm25_search(query, mask), self.dense_search(query, mask)])[:k]
        return self.chunks.iloc[fused]


def format_context(hits: pd.DataFrame) -> str:
    """Retrieved chunks as the model reads them: an ID and a source line, then the text."""
    return "\n\n".join(f"[{h.chunk_id}] ({h.ticker} {h.form} accepted {h.accepted:%Y-%m-%d}, {h.item})\n{h.text}"
                       for h in hits.itertuples())
