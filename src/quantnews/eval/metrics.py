"""Forecast-evaluation metrics for a panel of return forecasts.

* ``r2_os``: out-of-sample R^2 against the zero-return forecast (Campbell & Thompson
  2008).  Unlike a price-level R^2, a positive value here is genuinely hard to get.
* ``hit_rate``: share of correct signs (directional accuracy).
* ``ic``: daily cross-sectional Spearman rank correlation between forecast and
  realised return (information coefficient), averaged over days, with a t-stat.
* ``diebold_mariano``: is model A's squared-error loss significantly lower than B's?
  Losses are first averaged across tickers per day (handles cross-sectional
  correlation), then a Newey-West (HAC) variance and the Harvey-Leybourne-Newbold
  small-sample correction are applied.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def r2_os(y: np.ndarray, pred: np.ndarray, bench: np.ndarray | None = None) -> float:
    bench = np.zeros_like(y) if bench is None else bench
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - bench) ** 2))


def hit_rate(y: np.ndarray, pred: np.ndarray) -> float:
    m = (y != 0) & (pred != 0)
    return float(np.mean(np.sign(y[m]) == np.sign(pred[m])))


def daily_ic(df: pd.DataFrame, pred_col: str = "pred", y_col: str = "y", min_names: int = 10) -> pd.Series:
    def one(g: pd.DataFrame) -> float:
        if len(g) < min_names or g[pred_col].nunique() < 2:
            return np.nan
        return stats.spearmanr(g[pred_col], g[y_col]).statistic

    return df.groupby("date").apply(one, include_groups=False).dropna()


def newey_west_var(x: np.ndarray, lags: int) -> float:
    x = x - x.mean()
    n = len(x)
    v = np.dot(x, x) / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        v += 2 * w * np.dot(x[k:], x[:-k]) / n
    return v


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int = 5) -> dict:
    """H0: equal predictive accuracy.  Negative statistic => A has lower loss than B.
    ``loss_a``/``loss_b`` are per-day average losses indexed by date."""
    d = (loss_a - loss_b).dropna().to_numpy()
    n = len(d)
    var = newey_west_var(d, lags)
    if var <= 0:
        return {"dm_stat": float("nan"), "p_value": 1.0, "mean_loss_diff": float(d.mean()), "n_days": int(n)}
    dm = d.mean() / np.sqrt(var / n)
    h = 1
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)  # Harvey, Leybourne & Newbold (1997)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"dm_stat": float(stat), "p_value": float(p), "mean_loss_diff": float(d.mean()), "n_days": int(n)}


def summarize(pred_df: pd.DataFrame) -> dict:
    y, p = pred_df["y"].to_numpy(), pred_df["pred"].to_numpy()
    ic = daily_ic(pred_df)
    return {
        "n": int(len(y)),
        "mse": float(np.mean((y - p) ** 2)),
        "mae": float(np.mean(np.abs(y - p))),
        "r2_os": r2_os(y, p),
        "hit_rate": hit_rate(y, p),
        "ic_mean": float(ic.mean()),
        "ic_t": float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))) if len(ic) > 2 else float("nan"),
        "ic_ir_annual": float(ic.mean() / ic.std(ddof=1) * np.sqrt(252)) if len(ic) > 2 else float("nan"),
    }


def daily_loss(pred_df: pd.DataFrame) -> pd.Series:
    return ((pred_df["y"] - pred_df["pred"]) ** 2).groupby(pred_df["date"]).mean()
