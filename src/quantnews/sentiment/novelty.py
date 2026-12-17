"""Headline novelty: separate fresh information from recycled ("stale") news.

Financial news repeats itself. The same earnings beat is re-reported by many
outlets over several days, and most of those headlines are already priced in
(Tetlock 2011, "All the News That's Fit to Reprint"). Averaging sentiment over
every headline gives a stale story the same weight as a fresh one.

For each headline h about ticker k published on date D:

    novelty(h) = 1 - max cos(e_h, e_g)  over headlines g about k with D - w <= date(g) < D

where e is an L2-normalised sentence embedding (all-MiniLM-L6-v2, trained for
semantic similarity). A headline with no earlier coverage in the window gets
novelty 1. Only strictly earlier dates are compared, so the score is causal; the
feature is then aligned to trading days with the same T+1 rule as the sentiment.
Headlines of the same date are not compared with each other: their intraday
order is unknown.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def embed_headlines(texts: list[str], model_name: str, batch_size: int = 512) -> np.ndarray:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = SentenceTransformer(model_name, device=device)
    e = m.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return e.astype(np.float32)


def novelty_scores(dates: np.ndarray, emb: np.ndarray, window_days: int) -> np.ndarray:
    """Novelty for one ticker. ``dates`` (datetime64[D]) must be sorted ascending and
    ``emb`` row-aligned with it. Each date block is compared with the contiguous block
    of rows dated in [D - window_days, D)."""
    n = len(dates)
    out = np.ones(n, dtype=np.float32)
    if n == 0:
        return out
    uniq, start = np.unique(dates, return_index=True)
    end = np.append(start[1:], n)
    win_lo = np.searchsorted(dates, uniq - np.timedelta64(window_days, "D"), side="left")
    for s, e, lo in zip(start, end, win_lo):
        if lo < s:  # there is earlier coverage inside the window
            sims = emb[s:e] @ emb[lo:s].T
            out[s:e] = 1.0 - np.clip(sims.max(axis=1), 0.0, 1.0)
    return out


def compute_novelty(heads: pd.DataFrame, model_name: str, window_days: int) -> pd.DataFrame:
    """``heads``: date, ticker, headline. Returns the same rows plus ``novelty``."""
    df = heads[["date", "ticker", "headline"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    uniq = df["headline"].drop_duplicates().reset_index(drop=True)
    log.info("embedding %d unique headlines with %s", len(uniq), model_name)
    emb = embed_headlines(uniq.tolist(), model_name)
    pos = pd.Series(np.arange(len(uniq)), index=uniq.values)
    df["_e"] = pos.reindex(df["headline"].values).to_numpy()
    df = df.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    nov = np.empty(len(df), dtype=np.float32)
    for _, idx in df.groupby("ticker", sort=False).indices.items():
        d = df["date"].to_numpy()[idx].astype("datetime64[D]")
        nov[idx] = novelty_scores(d, emb[df["_e"].to_numpy()[idx]], window_days)
    df["novelty"] = nov
    return df.drop(columns="_e")
