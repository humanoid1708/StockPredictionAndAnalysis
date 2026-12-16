import numpy as np
import pytest

from quantnews.backtest.engine import HAVE_CPP, run_backtest, run_backtest_py


def _data(T=400, N=15, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(N), T)
    R = rng.normal(0.0003, 0.02, (T, N))
    R[5, 3] = np.nan
    return W, R


@pytest.mark.skipif(not HAVE_CPP, reason="C++ extension not built")
def test_cpp_matches_reference():
    W, R = _data()
    a, b = run_backtest(W, R, 5, 2), run_backtest_py(W, R, 5, 2)
    for k in ("gross", "net", "turnover", "equity"):
        assert np.allclose(a[k], b[k], atol=1e-12)
    for k in a["metrics_net"]:
        assert a["metrics_net"][k] == pytest.approx(b["metrics_net"][k], abs=1e-10)


def test_buy_and_hold_single_asset_has_no_turnover_after_entry():
    R = np.full((10, 1), 0.01)
    W = np.ones((10, 1))
    out = run_backtest(W, R, 10, 0)
    assert out["turnover"][0] == pytest.approx(1.0)  # initial purchase
    assert np.allclose(out["turnover"][1:], 0)  # drift keeps a 100% weight at 100%
    assert out["equity"][-1] == pytest.approx(1.01 ** 10 * (1 - 0.001) / 1.0, rel=1e-3)


def test_costs_reduce_returns_and_scale_with_turnover():
    W, R = _data()
    free = run_backtest(W, R, 0, 0)["metrics_net"]["ann_return"]
    paid = run_backtest(W, R, 20, 5)["metrics_net"]["ann_return"]
    assert paid < free


def test_drawdown_of_monotone_equity_is_zero():
    out = run_backtest(np.ones((50, 1)), np.full((50, 1), 0.001), 0, 0)
    assert out["metrics_net"]["max_drawdown"] == pytest.approx(0.0)
