import numpy as np
import pandas as pd

from quantnews.eval import conformal as cp
from quantnews.eval.metrics import diebold_mariano, hit_rate, r2_os


def test_r2_os_zero_forecast_is_zero_and_perfect_is_one():
    y = np.array([0.01, -0.02, 0.005])
    assert r2_os(y, np.zeros(3)) == 0
    assert r2_os(y, y) == 1


def test_hit_rate():
    assert hit_rate(np.array([1, -1, 1, -1.0]), np.array([1, 1, 1, -1.0])) == 0.75


def test_dm_detects_better_model_and_not_identical_models():
    rng = np.random.default_rng(0)
    idx = pd.RangeIndex(1000)
    base = pd.Series(rng.chisquare(1, 1000), idx)
    assert diebold_mariano(base, base + 0)["p_value"] > 0.99 or np.isnan(diebold_mariano(base, base)["dm_stat"])
    better = base * 0.7
    res = diebold_mariano(better, base)
    assert res["dm_stat"] < 0 and res["p_value"] < 0.01


def test_split_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    y_cal, y_test = rng.normal(size=5000), rng.normal(size=20000)
    pred_cal, pred_test = np.zeros(5000), np.zeros(20000)
    sig_cal, sig_test = np.ones(5000), np.ones(20000)
    scores = cp.normalized_scores(y_cal, pred_cal, sig_cal)
    test = pd.DataFrame({"pred": pred_test, "sigma": sig_test, "y": y_test})
    lo, hi = cp.static_intervals(test, scores, 0.2, "norm")
    cov = cp.coverage_report(y_test, lo, hi)["coverage"]
    assert abs(cov - 0.8) < 0.015


def test_aci_restores_coverage_under_shift():
    """Calibrate on sigma=1, test on sigma=2 (a volatility regime change). Static conformal
    under-covers badly; ACI adapts online toward the 80% target."""
    rng = np.random.default_rng(1)
    scores = np.abs(rng.normal(size=3000))
    days = np.repeat(np.arange(1500), 20)
    test = pd.DataFrame({"date": days, "pred": 0.0, "sigma": 1.0, "y": rng.normal(scale=2.0, size=len(days))})
    lo_s, hi_s = cp.static_intervals(test, scores, 0.2, "norm")
    lo_a, hi_a, path = cp.aci_intervals(test, scores, 0.2, 0.01, "norm")
    static_cov = cp.coverage_report(test["y"].to_numpy(), lo_s, hi_s)["coverage"]
    aci_cov = cp.coverage_report(test["y"].to_numpy(), lo_a, hi_a)["coverage"]
    assert static_cov < 0.6
    assert abs(aci_cov - 0.8) < 0.05


def test_cqr_scores_sign():
    s = cp.cqr_scores(np.array([0.0, 2.0, -2.0]), np.array([-1.0, -1, -1]), np.array([1.0, 1, 1]))
    assert np.allclose(s, [-1, 1, 1])
