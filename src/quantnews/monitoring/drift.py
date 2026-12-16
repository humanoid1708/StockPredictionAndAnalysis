"""Data-drift detection: Population Stability Index (PSI) and two-sample Kolmogorov-Smirnov.

PSI = sum_b (cur_b - ref_b) * ln(cur_b / ref_b) over quantile bins of the reference
(training) distribution.  Industry rule of thumb (credit-risk model monitoring):
< 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift -> investigate / retrain.

Kept dependency-free (NumPy/SciPy only) so the same code runs inside the slim
serving container, where it feeds Prometheus gauges.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

EPS = 1e-4


def reference_bins(x: np.ndarray, n_bins: int = 10) -> dict:
    x = x[np.isfinite(x)]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    counts = np.histogram(x, edges)[0]
    return {"edges": edges.tolist(), "ref_frac": (counts / counts.sum()).tolist()}


def psi(ref: dict, x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    edges = np.array(ref["edges"], dtype=float)
    cur = np.histogram(x, edges)[0] / len(x)
    r = np.array(ref["ref_frac"])
    cur, r = np.clip(cur, EPS, None), np.clip(r, EPS, None)
    return float(np.sum((cur - r) * np.log(cur / r)))


def drift_report(ref_df, cur_df, cols: list[str]) -> dict:
    out = {}
    for c in cols:
        a, b = ref_df[c].to_numpy(float), cur_df[c].to_numpy(float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        ks = stats.ks_2samp(a, b)
        p = psi(reference_bins(a), b)
        out[c] = {"psi": p, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                  "status": "stable" if p < 0.1 else ("moderate" if p < 0.25 else "significant")}
    return out
