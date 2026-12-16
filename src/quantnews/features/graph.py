"""Company graph and news-spillover features.

Hypothesis: news about a company's peers (same sector, strongly co-moving
stocks) carries information about the company itself (e.g. a supplier's
warning hits its customers).

Graph per walk-forward fold (training data only, so no leakage):
* nodes: tickers
* edges: top-``k`` neighbours by return correlation over the last 2 years of
  the training window, weight = correlation (>0), plus same-sector edges.

Spillover feature = one hop of (non-learned) graph message passing:
    peer_x[i, t] = sum_j w_ij * x[j, t] / sum_j w_ij
i.e. a normalised-adjacency aggregation like a single GCN layer without weights.
The same graph is exported to Neo4j by ``graph/neo4j_load.py`` for exploration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = {
    "AAPL": "Information Technology", "AMD": "Information Technology", "CRM": "Information Technology",
    "INTC": "Information Technology", "MSFT": "Information Technology", "MU": "Information Technology",
    "NVDA": "Information Technology", "ORCL": "Information Technology", "QCOM": "Information Technology",
    "TSM": "Information Technology", "PYPL": "Financials", "V": "Financials", "C": "Financials", "WFC": "Financials",
    "ABBV": "Health Care", "AMGN": "Health Care", "BIIB": "Health Care", "GILD": "Health Care", "GSK": "Health Care",
    "MRK": "Health Care", "AMZN": "Consumer Discretionary", "BABA": "Consumer Discretionary",
    "CMG": "Consumer Discretionary", "EBAY": "Consumer Discretionary", "NKE": "Consumer Discretionary",
    "SBUX": "Consumer Discretionary", "TM": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "COST": "Consumer Staples", "KO": "Consumer Staples", "PEP": "Consumer Staples", "TGT": "Consumer Staples",
    "WMT": "Consumer Staples", "BIDU": "Communication Services", "CMCSA": "Communication Services",
    "DIS": "Communication Services", "GOOG": "Communication Services", "T": "Communication Services",
    "AAL": "Industrials", "CAT": "Industrials", "DAL": "Industrials", "GE": "Industrials",
    "COP": "Energy", "CVX": "Energy", "BHP": "Materials",
    "GLD": "ETF: Commodity", "USO": "ETF: Commodity", "QQQ": "ETF: Equity", "XLF": "ETF: Equity",
}


def build_graph(r1_wide: pd.DataFrame, fit_end: pd.Timestamp, k: int = 5, window: int = 504) -> pd.DataFrame:
    """Edge list (src, dst, weight, kind) from data up to ``fit_end``."""
    hist = r1_wide.loc[:fit_end].tail(window)
    corr = hist.corr(min_periods=120)
    edges = []
    for i in corr.index:
        c = corr.loc[i].drop(i).dropna()
        for j, w in c[c > 0].nlargest(k).items():
            edges.append((i, j, float(w), "correlation"))
    for i in corr.index:
        for j in corr.index:
            if i != j and SECTORS.get(i) and SECTORS.get(i) == SECTORS.get(j):
                w = corr.loc[i, j]
                edges.append((i, j, float(max(w, 0.05)) if np.isfinite(w) else 0.05, "sector"))
    e = pd.DataFrame(edges, columns=["src", "dst", "weight", "kind"])
    return e.groupby(["src", "dst"], as_index=False).agg(weight=("weight", "max"), kind=("kind", lambda s: "+".join(sorted(set(s)))))


def peer_features(panel: pd.DataFrame, edges: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Weighted mean of neighbours' values on the same date (causal: same-date features only)."""
    out = panel[["date", "ticker"]].copy()
    tickers = sorted(panel["ticker"].unique())
    A = edges.pivot_table(index="src", columns="dst", values="weight", fill_value=0).reindex(index=tickers, columns=tickers, fill_value=0)
    for c in cols:
        X = panel.pivot(index="date", columns="ticker", values=c).reindex(columns=tickers)
        M = X.notna().astype(float).to_numpy()
        V = np.nan_to_num(X.to_numpy())
        num = V @ A.to_numpy().T
        den = M @ A.to_numpy().T
        peer = pd.DataFrame(np.where(den > 0, num / np.maximum(den, 1e-12), 0.0), index=X.index, columns=tickers)
        out = out.merge(peer.stack().rename(f"peer_{c}").reset_index().rename(columns={"level_1": "ticker"}),
                        on=["date", "ticker"], how="left")
    return out
