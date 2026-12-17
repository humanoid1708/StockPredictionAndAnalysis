"""Generate every figure used in the README and the interview-defense PDF (reports/figures/)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold"})
C = {"blue": "#2b6cb0", "orange": "#dd6b20", "green": "#2f855a", "red": "#c53030", "gray": "#718096", "purple": "#6b46c1"}

LABEL = {
    "zero": "Zero forecast", "hist_mean": "Historical mean",
    "ridge__price": "Ridge: price", "ridge__price+finbert": "Ridge: +FinBERT", "ridge__price+lora": "Ridge: +LoRA",
    "ridge__price+lora_sameday": "Ridge: +LoRA (leaky)", "ridge__price+lora+peers": "Ridge: +LoRA+peers",
    "xgb__price": "XGB: price", "xgb__price+finbert": "XGB: +FinBERT", "xgb__price+lora": "XGB: +LoRA",
    "xgb__price+lora_sameday": "XGB: +LoRA (leaky)", "xgb__price+lora+peers": "XGB: +LoRA+peers",
    "ridge__price+lora+novelty": "Ridge: +LoRA+novelty", "xgb__price+lora+novelty": "XGB: +LoRA+novelty",
    "tft__price+lora+novelty": "TFT: +LoRA+novelty",
    "tft__price": "TFT: price", "tft__price+finbert": "TFT: +FinBERT", "tft__price+lora": "TFT: +LoRA",
}


def load(name):
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=color, ec="none", alpha=0.15))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc="none", ec=color, lw=1.2))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=8.5, weight="bold", color=color)
        ax.text(x + w / 2, y + h - 0.48, sub, ha="center", va="top", fontsize=6.6, color="#2d3748", linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color="#4a5568", lw=1))

    box(0.1, 4.2, 2.2, 1.6, "Ingest", "FNSPID news 2.2 GB CSV\n(Polars lazy scan)\nYahoo adjusted OHLCV\nPandera contracts, DVC", C["gray"])
    box(2.7, 4.2, 2.2, 1.6, "Sentiment", "FinBERT zero-shot\nLoRA-FinBERT (PEFT)\nfull softmax probs\n387k headlines on GPU", C["purple"])
    box(5.3, 4.2, 2.2, 1.6, "Features", "returns, vol, volume\nGARCH(1,1) vol, HMM regime\nnews: safe T+1 alignment\npeer spillover (graph)", C["blue"])
    box(7.9, 4.2, 2.0, 1.6, "Graph", "sector + correlation\nedges per fold\nNeo4j + Cypher", C["green"])
    box(0.1, 2.1, 3.0, 1.6, "Walk-forward CV", "8 test years 2016-2023\nexpanding window, 5-day embargo\nOptuna on fold-0 val only\nMLflow tracking", C["orange"])
    box(3.5, 2.1, 3.0, 1.6, "Models", "zero / mean baselines, Ridge\nXGBoost (GPU)\nTemporal Fusion Transformer\nquantile outputs", C["blue"])
    box(6.9, 2.1, 3.0, 1.6, "Evaluation", "R2_OS, hit rate, IC\nDiebold-Mariano (HAC)\nCQR + adaptive conformal\nC++ backtester (pybind11)", C["red"])
    box(0.1, 0.1, 3.0, 1.6, "Orchestration", "Dagster assets + schedule\nGitHub Actions CI\npytest leakage tests", C["gray"])
    box(3.5, 0.1, 3.0, 1.6, "Serving", "ONNX export (parity check)\nONNX Runtime API\nDocker, Kubernetes, Helm, HPA", C["green"])
    box(6.9, 0.1, 3.0, 1.6, "Monitoring + UI", "Prometheus metrics, alerts\nGrafana dashboard, PSI drift\nStreamlit + WebSocket tape", C["purple"])
    for x1, x2 in ((2.3, 2.7), (4.9, 5.3), (7.5, 7.9)):
        arrow(x1, 5.0, x2, 5.0)
    arrow(6.4, 4.2, 5.0, 3.7)
    arrow(3.1, 2.9, 3.5, 2.9)
    arrow(6.5, 2.9, 6.9, 2.9)
    arrow(5.0, 2.1, 5.0, 1.7)
    arrow(8.4, 2.1, 8.4, 1.7)
    save(fig, "architecture.png")


def walkforward(summary):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for i, f in enumerate(summary["folds"]):
        y = len(summary["folds"]) - i
        for (a, b), c, lab in ((f["train"], C["blue"], "train"), (f["val"], C["orange"], "validation"), (f["test"], C["red"], "test")):
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            ax.barh(y, (b - a).days, left=a, color=c, height=0.6, label=lab if i == 0 else None)
    ax.set_yticks(range(1, len(summary["folds"]) + 1))
    ax.set_yticklabels([f"fold {f['test_year']}" for f in summary["folds"]][::-1])
    ax.legend(loc="lower left", ncol=3, frameon=False)
    ax.set_title("Expanding-window walk-forward CV (5-trading-day embargo between blocks)")
    save(fig, "walkforward.png")


def lora_fig(lora):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    zs, lo = lora["zero_shot_finbert"], lora["lora_finbert"]
    labels = ["positive", "negative", "neutral"]
    x = np.arange(3)
    axes[0].bar(x - 0.18, [zs["f1_per_class"][k] for k in labels], 0.36, label=f"FinBERT zero-shot ({zs['macro_f1']:.3f})", color=C["gray"])
    axes[0].bar(x + 0.18, [lo["f1_per_class"][k] for k in labels], 0.36, label=f"LoRA-FinBERT ({lo['macro_f1']:.3f})", color=C["purple"])
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("F1 by class (held-out test, macro-F1 in legend)")
    axes[0].legend(frameon=False, fontsize=7)
    for ax, m, t in ((axes[1], zs, "Zero-shot confusion"), (axes[2], lo, "LoRA confusion")):
        cm = np.array(m["confusion"])
        ax.imshow(cm, cmap="Purples")
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="black")
        ax.set_xticks(range(3), ["pos", "neg", "neu"])
        ax.set_yticks(range(3), ["pos", "neg", "neu"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(t)
    save(fig, "lora.png")


def metrics_bars(summary):
    m = pd.DataFrame(summary["metrics"]).T
    m = m.drop(index="zero")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    order = m.index
    cols = [C["gray"] if n == "hist_mean" else C["green"] if n.startswith("ridge") else C["blue"] if n.startswith("xgb") else C["purple"] for n in order]
    axes[0].barh([LABEL[n] for n in order], m["r2_os"] * 100, color=cols)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_title("Out-of-sample R2 vs zero forecast (%)")
    axes[0].invert_yaxis()
    err = 1.96 * m["ic_mean"] / m["ic_t"].replace(0, np.nan)
    axes[1].barh([LABEL[n] for n in order], m["ic_mean"], xerr=err.abs(), color=cols, error_kw={"lw": 0.8})
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_title("Mean daily rank IC (95% CI)")
    axes[1].invert_yaxis()
    axes[1].set_yticklabels([])
    save(fig, "metrics.png")


def ic_by_year(summary):
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for n, c in (("hist_mean", C["gray"]), ("ridge__price", C["green"]), ("xgb__price", C["blue"]), ("xgb__price+lora", C["orange"]),
                 ("tft__price", C["purple"]), ("tft__price+lora", C["red"])):
        d = summary["metrics_by_year"][n]
        yrs = sorted(int(y) for y in d)
        ax.plot(yrs, [d[str(y)]["ic_mean"] if str(y) in d else d[y]["ic_mean"] for y in yrs], marker="o", ms=3, label=LABEL[n], color=c)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Mean daily IC by test year")
    ax.legend(ncol=3, frameon=False, fontsize=7)
    save(fig, "ic_by_year.png")


def equity(bt):
    curves = pd.read_parquet(REP / "equity_curves.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, strat, title in ((axes[0], "long_short", "Long-short quintiles, net of 7 bp"),
                             (axes[1], "long_only_topk", "Long-only top-10, net of 7 bp")):
        for n, c in (("xgb__price", C["blue"]), ("xgb__price+lora", C["orange"]), ("xgb__price+finbert", C["green"]), ("tft__price+finbert", C["purple"])):
            for suffix, ls in (("", ":"), ("_smoothed", "-")):
                k = f"{n}|{strat}{suffix}"
                if k in curves and (suffix or n in ("xgb__price", "xgb__price+lora")):
                    lab = f"{LABEL[n]}{' smoothed' if suffix else ' raw'} (SR {bt['strategies'][k]['net']['sharpe']:.2f})"
                    ax.plot(curves.index, curves[k], label=lab, color=c, lw=1, ls=ls)
        if strat == "long_only_topk":
            k = "benchmark|equal_weight"
            ax.plot(curves.index, curves[k], label=f"Equal weight (SR {bt['strategies'][k]['net']['sharpe']:.2f})", color="black", lw=1.2, ls="--")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=6)
    save(fig, "equity.png")


def cost_sensitivity(bt):
    s = pd.DataFrame(bt["cost_sensitivity_long_short_sharpe"]).T
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for n in s.index:
        ax.plot([float(c) for c in s.columns], s.loc[n].values, marker="o", ms=3, label=LABEL.get(n, n))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("one-way cost per unit turnover (bp)")
    ax.set_ylabel("net Sharpe")
    ax.set_title("Long-short Sharpe vs transaction cost")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    save(fig, "cost_sensitivity.png")


def conformal_fig(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for n, c in (("tft__price+lora", C["purple"]), ("xgb__price+lora", C["blue"])):
        cf = summary["conformal"][n]
        yrs = [r["year"] for r in cf["static"]["by_year"]]
        axes[0].plot(yrs, [r["coverage"] for r in cf["static"]["by_year"]], marker="o", ms=3, ls="--", color=c, label=f"{LABEL[n]} static")
        axes[0].plot(yrs, [r["coverage"] for r in cf["aci"]["by_year"]], marker="o", ms=3, color=c, label=f"{LABEL[n]} ACI")
        if cf["raw"]["by_year"]:
            axes[0].plot(yrs, [r["coverage"] for r in cf["raw"]["by_year"]], marker="x", ms=3, ls=":", color=C["gray"], label="TFT raw quantiles")
    axes[0].axhline(0.8, color="black", lw=0.8)
    axes[0].set_title("Coverage of 80% intervals by test year")
    axes[0].legend(frameon=False, fontsize=6.5)
    f = REP / "predictions" / "tft__price+lora__intervals.parquet"
    if f.exists():
        d = pd.read_parquet(f)
        s = d[(d["ticker"] == "NVDA")].sort_values("date")
        s = s[s["date"].dt.year == 2020]
        axes[1].fill_between(s["date"], s["lo_aci"], s["hi_aci"], color=C["purple"], alpha=0.25, label="80% ACI interval")
        axes[1].plot(s["date"], s["pred"], color=C["purple"], lw=1, label="median forecast")
        axes[1].scatter(s["date"], s["y"], s=3, color="black", label="realised")
        axes[1].set_title("NVDA 2020: intervals widen in the COVID crash")
        axes[1].legend(frameon=False, fontsize=6.5)
    save(fig, "conformal.png")


def novelty_mondrian(summary):
    """The two project-specific methods: headline novelty and event-conditional conformal."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    nf = ROOT / "data" / "interim" / "headline_novelty.parquet"
    if nf.exists():
        nov = pd.read_parquet(nf, columns=["novelty"])["novelty"]
        axes[0].hist(nov, bins=50, color=C["orange"])
        axes[0].axvline(0.2, color="black", lw=0.8, ls="--")
        axes[0].set_title(f"Headline novelty ({(nov < 0.2).mean():.1%} stale, < 0.2)")
        axes[0].set_xlabel("1 - max cosine similarity to the previous 5 days")
    m = summary["metrics"]
    names = ["tft__price+lora", "tft__price+lora+novelty", "xgb__price+lora", "xgb__price+lora+novelty"]
    names = [n for n in names if n in m]
    axes[1].barh([LABEL[n] for n in names], [100 * m[n]["r2_os"] for n in names],
                 color=[C["orange"] if "novelty" in n else C["gray"] for n in names])
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].invert_yaxis()
    axes[1].set_title("Out-of-sample R2 (%): novelty weighting")
    rows = [n for n in ("xgb__price+lora", "tft__price+lora", "tft__price+finbert") if n in summary["conformal"]]
    x = np.arange(len(rows))
    cf = summary["conformal"]
    axes[2].bar(x - 0.2, [cf[n]["aci"]["event_coverage"] for n in rows], 0.4, color=C["gray"], label="standard ACI")
    axes[2].bar(x + 0.2, [cf[n]["mondrian_aci"]["event_coverage"] for n in rows], 0.4, color=C["green"],
                label="event-conditional ACI")
    axes[2].axhline(0.8, color="black", lw=0.8)
    axes[2].set_ylim(0.74, 0.83)
    axes[2].set_xticks(x, [LABEL[n] for n in rows], fontsize=7)
    axes[2].set_title("Coverage on event days (target 80%)")
    axes[2].legend(frameon=False, fontsize=7, loc="upper left", ncol=2)
    save(fig, "novelty_mondrian.png")


def tft_importance(summary):
    imp = summary.get("tft_importance", {}).get("price+lora")
    if not imp:
        return
    v = pd.DataFrame([f["variables"] for f in imp]).mean().sort_values()
    att = np.mean([f["attention_by_lag"] for f in imp], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].barh(v.index, v.values, color=[C["orange"] if c.startswith("lo_") else C["blue"] for c in v.index])
    axes[0].set_title("TFT variable-selection weights (orange = news)")
    lags = np.arange(len(att))[::-1]
    axes[1].bar(-lags, att, color=C["purple"])
    axes[1].set_xlabel("lag (days, 0 = today)")
    axes[1].set_title("Interpretable attention by lag")
    save(fig, "tft_importance.png")


def drift_fig():
    d = load("drift_report.json")
    if not d:
        return
    s = pd.Series({k: v["psi"] for k, v in d.items()}).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.barh(s.index, s.values, color=[C["red"] if v > 0.25 else C["orange"] if v > 0.1 else C["green"] for v in s.values])
    ax.axvline(0.1, color=C["orange"], ls="--", lw=0.8)
    ax.axvline(0.25, color=C["red"], ls="--", lw=0.8)
    ax.set_title("Feature drift: 2023 vs training (PSI)")
    save(fig, "drift.png")


V1_COMMIT = "5ded93e"  # last commit that still contains the v1 code and data


def git_csv(path: str, **kw) -> pd.DataFrame | None:
    """Read a CSV from the v1 commit in this repo's own history (the files were deleted from the tree)."""
    import io
    import subprocess

    try:
        raw = subprocess.run(["git", "show", f"{V1_COMMIT}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return pd.read_csv(io.BytesIO(raw), **kw)


def v1_audit():
    d = git_csv("XGBoost_Model/summary_results_BASELINE_XGB_CLOSE_50stocks.csv")
    if d is None:
        return
    d = d.sort_values("R2", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    cols = [C["green"] if i < 5 else (C["red"] if r < 0 else C["gray"]) for i, r in enumerate(d["R2"])]
    axes[0].bar(range(len(d)), d["R2"].clip(lower=-5), color=cols)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_title(f"v1: price-level R2 for all {len(d)} stocks (clipped at -5)")
    axes[0].set_xlabel("stocks sorted by R2 (green = the 5 shown in the v1 README)")
    raw = git_csv("Initial_Setup/full_history/GOOG.csv", parse_dates=["date"])  # FNSPID price file used by v1
    pr = pd.read_parquet(ROOT / "data" / "raw" / "prices.parquet")
    adj = pr[pr["ticker"] == "GOOG"].set_index("date")["close"]
    if raw is not None:
        raw = raw.set_index("date").sort_index()["close"]
        raw = raw[raw.index >= "2018-01-01"]
        axes[1].plot(raw.index, raw.values, color=C["red"], lw=1, label="FNSPID close (unadjusted before, adjusted after)")
    a = adj[adj.index >= "2018-01-01"]
    axes[1].plot(a.index, a.values, color=C["blue"], lw=1, label="Yahoo split-adjusted close")
    axes[1].set_yscale("log")
    axes[1].set_title("GOOG in FNSPID: two sources stitched on 2020-07-06")
    axes[1].legend(frameon=False, fontsize=7)
    save(fig, "v1_audit.png")


def main():
    architecture()
    summary, bt, lora = load("experiment_summary.json"), load("backtest_summary.json"), load("lora_metrics.json")
    if lora:
        lora_fig(lora)
    if summary:
        walkforward(summary)
        metrics_bars(summary)
        ic_by_year(summary)
        conformal_fig(summary)
        novelty_mondrian(summary)
        tft_importance(summary)
    if bt:
        equity(bt)
        cost_sensitivity(bt)
    drift_fig()
    v1_audit()
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
