"""News data: extract headlines from the FNSPID dump and align them to trading days.

Look-ahead handling
-------------------
99.8% of FNSPID timestamps are ``00:00:00 UTC``: the dataset carries a date,
not a publish time.  A headline dated D may have been released after the
4 pm ET close on D, so using it as a feature at the close of D leaks the future.

``align_to_trading_days(..., mode="safe")`` therefore maps a headline dated D
to the first trading day strictly after D.  The feature row for day t (built at
the close of t) then only contains news dated <= t-1, and it is used to
predict the return from close(t) to close(t+1).

``mode="same_day"`` maps D to the first trading day on or after D.  It is kept
only as an ablation that quantifies how much apparent "signal" is leakage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

FNSPID_REPO = "Zihan1004/FNSPID"
FNSPID_FILE = "Stock_news/nasdaq_exteral_data.csv"  # sic: the file name is misspelt upstream


def download_fnspid(dest: Path) -> Path:
    """Download the FNSPID news dump (about 23 GB) from Hugging Face to ``dest``."""
    from huggingface_hub import hf_hub_download

    if dest.name != Path(FNSPID_FILE).name:
        raise FileNotFoundError(f"{dest} not found; set QUANTNEWS_NEWS_CSV or paths.raw_news_csv to an existing CSV")
    root = dest.parents[len(Path(FNSPID_FILE).parts) - 1]
    root.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(FNSPID_REPO, FNSPID_FILE, repo_type="dataset", local_dir=root))


def extract_headlines(raw_csv: Path, out_path: Path, tickers: list[str]) -> pl.DataFrame:
    """Read only the needed columns of the multi-GB FNSPID CSV (quoted multi-line
    article bodies included) with Polars' lazy CSV reader and write a slim parquet."""
    lf = pl.scan_csv(raw_csv, infer_schema=False)
    df = (
        lf.select(["Date", "Article_title", "Stock_symbol"])
        .rename({"Date": "date_raw", "Article_title": "headline", "Stock_symbol": "ticker"})
        .filter(pl.col("ticker").is_in(tickers))
        .filter(pl.col("headline").is_not_null() & (pl.col("headline").str.len_chars() > 0))
        .with_columns(pl.col("date_raw").str.slice(0, 10).str.to_date("%Y-%m-%d").alias("date"))
        .drop("date_raw")
        .unique(subset=["date", "ticker", "headline"])
        .sort(["ticker", "date"])
        .collect()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    return df


def align_to_trading_days(news_dates: pd.Series, calendar: pd.DatetimeIndex, mode: str = "safe") -> pd.Series:
    """Map calendar dates to trading days.  Returns NaT when no later trading day exists."""
    if mode not in {"safe", "same_day"}:
        raise ValueError(f"unknown alignment mode {mode!r}")
    d = pd.to_datetime(news_dates).values.astype("datetime64[ns]")
    cal = calendar.values.astype("datetime64[ns]")
    side = "right" if mode == "safe" else "left"
    idx = np.searchsorted(cal, d, side=side)
    out = np.full(len(d), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    ok = idx < len(cal)
    out[ok] = cal[idx[ok]]
    return pd.Series(out, index=news_dates.index)


def daily_sentiment(scored: pd.DataFrame, calendar: pd.DatetimeIndex, mode: str, prefix: str) -> pd.DataFrame:
    """Aggregate per-headline probabilities to one row per (trading day, ticker).

    ``scored`` needs columns: date, ticker, p_pos, p_neg, p_neu.
    Output columns: {prefix}_net (mean p_pos - p_neg), {prefix}_pos, {prefix}_neg,
    {prefix}_n (headline count).
    """
    df = scored.copy()
    df["tday"] = align_to_trading_days(df["date"], calendar, mode)
    df = df.dropna(subset=["tday"])
    df["net"] = df["p_pos"] - df["p_neg"]
    agg = df.groupby(["tday", "ticker"]).agg(
        net=("net", "mean"), pos=("p_pos", "mean"), neg=("p_neg", "mean"), n=("net", "size")
    )
    agg.columns = [f"{prefix}_{c}" for c in agg.columns]
    return agg.reset_index().rename(columns={"tday": "date"})


def decay_fill(values: pd.Series, has_news: pd.Series, dates: pd.Series, lam: float) -> np.ndarray:
    """Exponential decay of the last observed sentiment toward neutral (0) on days
    without news: s_t = s_last * exp(-lam * calendar_days_since_last).  Causal."""
    out = np.zeros(len(values))
    last_v, last_d = 0.0, None
    v = values.to_numpy()
    h = has_news.to_numpy()
    d = pd.to_datetime(dates).to_numpy()
    for i in range(len(v)):
        if h[i]:
            last_v, last_d = v[i], d[i]
            out[i] = v[i]
        elif last_d is not None:
            days = (d[i] - last_d) / np.timedelta64(1, "D")
            out[i] = last_v * np.exp(-lam * days)
    return out
