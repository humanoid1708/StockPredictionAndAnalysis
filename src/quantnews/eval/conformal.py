"""Conformal prediction intervals for return forecasts.

1. Conformalized Quantile Regression (CQR, Romano et al. 2019) for models that
   output quantiles (the TFT): conformity score
       E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))
   on the calibration (validation) block; the interval is
       [q_lo - Q, q_hi + Q],  Q = ceil((n+1)(1-alpha))/n empirical quantile of E.
2. Volatility-normalised split conformal for point models (XGBoost/Ridge):
       E_i = |y_i - f(x_i)| / sigma_i   (sigma = GARCH forecast), interval f +/- Q * sigma.
   Normalising by volatility makes intervals widen in turbulent markets.
3. Adaptive Conformal Inference (ACI, Gibbs & Candes 2021): finite-sample coverage
   assumes exchangeability, which time series violate.  ACI updates the miscoverage
   level online,  alpha_{t+1} = alpha_t + gamma * (alpha - err_t),  using only past
   errors, and guarantees long-run average coverage under arbitrary distribution shift.
4. Event-conditional (Mondrian) ACI, this project's extension: marginal coverage can
   hide failures on exactly the days that matter. Stock-days are split into groups
   known at the close of t (here "attention events": a volume spike or a burst of
   fresh news vs normal days). Each group gets its own calibration quantile (Mondrian
   conformal, Vovk et al. 2003) and its own ACI miscoverage state, so the long-run
   coverage guarantee holds within each group, not only on average.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if alpha <= 0:
        return float(np.max(scores) * 10)  # effectively infinite interval
    if alpha >= 1:
        return float(-np.inf)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def cqr_scores(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.maximum(lo - y, y - hi)


def normalized_scores(y: np.ndarray, pred: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return np.abs(y - pred) / np.maximum(sigma, 1e-6)


def static_intervals(test: pd.DataFrame, cal_scores: np.ndarray, alpha: float, kind: str) -> tuple[np.ndarray, np.ndarray]:
    q = conformal_quantile(cal_scores, alpha)
    return _interval(test, q, kind)


def _interval(df: pd.DataFrame, q: float, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == "cqr":
        return df["q_lo"].to_numpy() - q, df["q_hi"].to_numpy() + q
    s = df["sigma"].to_numpy()
    return df["pred"].to_numpy() - q * s, df["pred"].to_numpy() + q * s


def aci_intervals(test: pd.DataFrame, cal_scores: np.ndarray, alpha: float, gamma: float, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Process the test block day by day: all tickers of a day share alpha_t, which is
    updated after that day's outcomes are observed.  Returns (lo, hi, alpha_path)."""
    test = test.reset_index(drop=True)
    lo = np.empty(len(test))
    hi = np.empty(len(test))
    a_t = alpha
    path = []
    for _, idx in test.groupby("date", sort=True).indices.items():
        day = test.iloc[idx]
        q = conformal_quantile(cal_scores, a_t)
        l_, h_ = _interval(day, q, kind)
        lo[idx], hi[idx] = l_, h_
        err = float(np.mean((day["y"].to_numpy() < l_) | (day["y"].to_numpy() > h_)))
        path.append(a_t)
        a_t = a_t + gamma * (alpha - err)
    return lo, hi, np.array(path)


def mondrian_static_intervals(test: pd.DataFrame, cal_scores: np.ndarray, cal_groups: np.ndarray, alpha: float,
                              kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Split conformal with one quantile per group (``test["group"]``)."""
    lo = np.empty(len(test))
    hi = np.empty(len(test))
    g_test = test["group"].to_numpy()
    for g in np.unique(g_test):
        cal = cal_scores[cal_groups == g]
        q = conformal_quantile(cal if len(cal) else cal_scores, alpha)
        sel = g_test == g
        lo[sel], hi[sel] = _interval(test.loc[sel], q, kind)
    return lo, hi


def mondrian_aci_intervals(test: pd.DataFrame, cal_scores: np.ndarray, cal_groups: np.ndarray, alpha: float,
                           gamma: float, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """ACI run separately inside each group: group g keeps its own alpha_t^g, updated
    only by the errors of that group's stock-days. Days are processed in order."""
    test = test.reset_index(drop=True)
    lo = np.empty(len(test))
    hi = np.empty(len(test))
    groups = np.unique(test["group"].to_numpy())
    cal = {g: (cal_scores[cal_groups == g] if (cal_groups == g).sum() else cal_scores) for g in groups}
    a_t = {g: alpha for g in groups}
    g_all = test["group"].to_numpy()
    y_all = test["y"].to_numpy()
    for _, idx in test.groupby("date", sort=True).indices.items():
        for g in np.unique(g_all[idx]):
            j = idx[g_all[idx] == g]
            q = conformal_quantile(cal[g], a_t[g])
            l_, h_ = _interval(test.iloc[j], q, kind)
            lo[j], hi[j] = l_, h_
            err = float(np.mean((y_all[j] < l_) | (y_all[j] > h_)))
            a_t[g] = a_t[g] + gamma * (alpha - err)
    return lo, hi


def group_coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, groups: np.ndarray) -> dict:
    """Coverage and width overall and inside each group (group 1 = event days)."""
    out = coverage_report(y, lo, hi)
    inside = (y >= lo) & (y <= hi)
    for g, name in ((1, "event"), (0, "normal")):
        sel = groups == g
        out[f"{name}_coverage"] = float(inside[sel].mean()) if sel.any() else float("nan")
        out[f"{name}_width"] = float(np.mean(hi[sel] - lo[sel])) if sel.any() else float("nan")
    out["event_share"] = float(np.mean(groups == 1))
    return out


def coverage_report(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    inside = (y >= lo) & (y <= hi)
    return {"coverage": float(inside.mean()), "mean_width": float(np.mean(hi - lo)), "median_width": float(np.median(hi - lo))}
