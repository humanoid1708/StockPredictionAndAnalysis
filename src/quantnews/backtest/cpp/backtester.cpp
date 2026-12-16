// Vectorised daily portfolio backtester, exposed to Python with pybind11.
//
// Inputs (row-major, T days x N assets):
//   weights[t, i]  target weight decided at the close of day t
//   returns[t, i]  simple return earned from close t to close t+1 (NaN -> asset not tradable)
// Model:
//   * Before rebalancing on day t, yesterday's weights have drifted with yesterday's returns:
//       w_drift[i] = w[t-1, i] * (1 + r[t-1, i]) / (1 + R_p[t-1])
//   * turnover_t = sum_i |w[t, i] - w_drift[i]|
//   * cost_t     = turnover_t * (cost_bps + slippage_bps) / 1e4
//   * gross_t    = sum_i w[t, i] * r[t, i],   net_t = gross_t - cost_t
// Metrics: annualised return (geometric), volatility, Sharpe, Sortino, max drawdown,
// Calmar ratio, hit rate, average daily turnover.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

struct Metrics {
    double ann_return, ann_vol, sharpe, sortino, max_drawdown, calmar, hit_rate, avg_turnover, total_cost;
};

static Metrics compute_metrics(const std::vector<double>& r, const std::vector<double>& turnover,
                               const std::vector<double>& cost, double periods) {
    const std::size_t T = r.size();
    Metrics m{};
    if (T == 0) return m;
    double sum = 0, sq = 0, down_sq = 0, log_growth = 0, peak = 1, eq = 1, mdd = 0;
    std::size_t wins = 0, active = 0;
    for (std::size_t t = 0; t < T; ++t) {
        sum += r[t];
        sq += r[t] * r[t];
        if (r[t] < 0) down_sq += r[t] * r[t];
        log_growth += std::log1p(r[t]);
        eq *= (1 + r[t]);
        peak = std::max(peak, eq);
        mdd = std::min(mdd, eq / peak - 1);
        if (r[t] != 0) { ++active; if (r[t] > 0) ++wins; }
    }
    const double mean = sum / T;
    const double var = std::max(0.0, sq / T - mean * mean) * T / std::max<std::size_t>(1, T - 1);
    const double sd = std::sqrt(var);
    const double dd = std::sqrt(down_sq / T);
    m.ann_return = std::exp(log_growth * periods / T) - 1;
    m.ann_vol = sd * std::sqrt(periods);
    m.sharpe = sd > 0 ? mean / sd * std::sqrt(periods) : 0;
    m.sortino = dd > 0 ? mean / dd * std::sqrt(periods) : 0;
    m.max_drawdown = mdd;
    m.calmar = mdd < 0 ? m.ann_return / -mdd : 0;
    m.hit_rate = active ? double(wins) / active : 0;
    double to = 0, c = 0;
    for (std::size_t t = 0; t < T; ++t) { to += turnover[t]; c += cost[t]; }
    m.avg_turnover = to / T;
    m.total_cost = c;
    return m;
}

py::dict run_backtest(py::array_t<double, py::array::c_style | py::array::forcecast> weights,
                      py::array_t<double, py::array::c_style | py::array::forcecast> returns,
                      double cost_bps, double slippage_bps, double periods_per_year = 252.0) {
    if (weights.ndim() != 2 || returns.ndim() != 2) throw std::invalid_argument("weights and returns must be 2-D");
    if (weights.shape(0) != returns.shape(0) || weights.shape(1) != returns.shape(1))
        throw std::invalid_argument("weights and returns must have the same shape");
    const py::ssize_t T = weights.shape(0), N = weights.shape(1);
    auto W = weights.unchecked<2>();
    auto R = returns.unchecked<2>();
    const double c = (cost_bps + slippage_bps) / 1e4;

    std::vector<double> gross(T), net(T), turnover(T), cost(T), equity(T);
    std::vector<double> drift(N, 0.0);
    double eq = 1.0;
    for (py::ssize_t t = 0; t < T; ++t) {
        double to = 0, g = 0;
        for (py::ssize_t i = 0; i < N; ++i) {
            const double w = std::isfinite(W(t, i)) ? W(t, i) : 0.0;
            to += std::fabs(w - drift[i]);
            const double r = std::isfinite(R(t, i)) ? R(t, i) : 0.0;
            g += w * r;
        }
        turnover[t] = to;
        cost[t] = to * c;
        gross[t] = g;
        net[t] = g - cost[t];
        eq *= (1 + net[t]);
        equity[t] = eq;
        // drift today's weights with today's returns -> starting point for tomorrow
        const double denom = 1 + g;
        for (py::ssize_t i = 0; i < N; ++i) {
            const double w = std::isfinite(W(t, i)) ? W(t, i) : 0.0;
            const double r = std::isfinite(R(t, i)) ? R(t, i) : 0.0;
            drift[i] = denom != 0 ? w * (1 + r) / denom : 0.0;
        }
    }
    auto to_np = [](const std::vector<double>& v) { return py::array_t<double>(v.size(), v.data()); };
    auto pack = [](const Metrics& m) {
        py::dict d;
        d["ann_return"] = m.ann_return; d["ann_vol"] = m.ann_vol; d["sharpe"] = m.sharpe;
        d["sortino"] = m.sortino; d["max_drawdown"] = m.max_drawdown; d["calmar"] = m.calmar;
        d["hit_rate"] = m.hit_rate; d["avg_turnover"] = m.avg_turnover; d["total_cost"] = m.total_cost;
        return d;
    };
    py::dict out;
    out["gross"] = to_np(gross);
    out["net"] = to_np(net);
    out["turnover"] = to_np(turnover);
    out["cost"] = to_np(cost);
    out["equity"] = to_np(equity);
    std::vector<double> zero(T, 0.0);
    out["metrics_net"] = pack(compute_metrics(net, turnover, cost, periods_per_year));
    out["metrics_gross"] = pack(compute_metrics(gross, turnover, zero, periods_per_year));
    return out;
}

PYBIND11_MODULE(_backtester, m) {
    m.doc() = "C++ daily portfolio backtester (drift-aware turnover, transaction costs, risk metrics)";
    m.def("run_backtest", &run_backtest, py::arg("weights"), py::arg("returns"), py::arg("cost_bps") = 5.0,
          py::arg("slippage_bps") = 2.0, py::arg("periods_per_year") = 252.0);
}
