"""Price data: download split/dividend-adjusted daily bars and load them as a panel.

Why not the FNSPID ``full_history`` files?  They are NOT split-adjusted
(``adj close == close``; GOOG drops ~95% at its 2022 20:1 split) and contain
bad prints (TSLA and GOOG both show a +92% "return" on 2020-07-06).  Tree
models and scalers fitted on those levels produce meaningless metrics, so we
re-source adjusted bars and validate them (see ``validate.py``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["date", "ticker", "open", "high", "low", "close", "volume"]


def download_prices(tickers: list[str], start: str, end: str, out_path: Path) -> pd.DataFrame:
    """Download adjusted OHLCV bars from Yahoo Finance and store a long-format parquet."""
    import yfinance as yf

    frames = []
    for t in tickers:
        df = yf.download(t, start=start, end=end, auto_adjust=True, progress=False, threads=False)
        if df.empty:
            log.warning("no price data for %s", t)
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower).reset_index().rename(columns={"Date": "date"})
        df["ticker"] = t
        frames.append(df[PRICE_COLUMNS])
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_path, index=False)
    return panel


def load_prices(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def trading_calendar(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """Exchange trading days = every date on which at least half the universe traded."""
    counts = prices.groupby("date")["ticker"].nunique()
    days = counts[counts >= 0.5 * prices["ticker"].nunique()].index
    return pd.DatetimeIndex(np.sort(days.values))


def to_wide(prices: pd.DataFrame, field: str) -> pd.DataFrame:
    return prices.pivot(index="date", columns="ticker", values=field).sort_index()
