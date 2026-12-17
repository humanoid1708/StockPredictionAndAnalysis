"""Research dashboard (Streamlit + Plotly).

    streamlit run dashboard/app.py

Pages: walk-forward results, backtests, forecasts with conformal bands,
TFT interpretability, drift, and a live tape fed by the WebSocket stream.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
st.set_page_config(page_title="quantnews research", layout="wide")


@st.cache_data
def load_json(name: str) -> dict:
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else {}


summary = load_json("experiment_summary.json")
bt = load_json("backtest_summary.json")
lora = load_json("lora_metrics.json")
drift = load_json("drift_report.json")

page = st.sidebar.radio("Page", ["Overview", "Model comparison", "Backtests", "Forecast bands", "Interpretability", "Drift", "Live tape"])

if page == "Overview":
    st.title("News-aware quant research platform")
    c = st.columns(4)
    if lora:
        c[0].metric("LoRA-FinBERT macro-F1", f"{lora['lora_finbert']['macro_f1']:.3f}",
                    f"{lora['lora_finbert']['macro_f1'] - lora['zero_shot_finbert']['macro_f1']:+.3f} vs zero-shot")
    if summary:
        best = max(summary["metrics"].items(), key=lambda kv: kv[1]["ic_mean"])
        c[1].metric("Best mean IC", f"{best[1]['ic_mean']:.4f}", best[0])
        c[2].metric("Test years", f"{summary['folds'][0]['test_year']}-{summary['folds'][-1]['test_year']}")
    if bt:
        b = bt["strategies"].get("benchmark|equal_weight", {})
        if b:
            c[3].metric("Equal-weight benchmark Sharpe", f"{b['net']['sharpe']:.2f}")
    st.markdown("Walk-forward evaluation over 8 untouched test years, LoRA-adapted FinBERT sentiment, "
                "a Temporal Fusion Transformer with conformal intervals and a C++ backtester.")

elif page != "Overview" and page != "Live tape" and not summary:
    st.info("No results yet: run `python -m quantnews.pipeline all` (see the README).")

elif page == "Model comparison" and summary:
    df = pd.DataFrame(summary["metrics"]).T[["r2_os", "hit_rate", "ic_mean", "ic_t", "mse"]]
    st.dataframe(df.style.format("{:.5f}"), width="stretch")
    st.subheader("Diebold-Mariano tests (negative = first model has lower loss)")
    st.dataframe(pd.DataFrame(summary["dm_tests"]).T, width="stretch")
    yr = pd.DataFrame({k: {y: v["ic_mean"] for y, v in d.items()} for k, d in summary["metrics_by_year"].items()})
    st.subheader("Information coefficient by test year")
    st.line_chart(yr[[c for c in yr.columns if c.startswith(("xgb", "tft"))]])

elif page == "Backtests" and bt and (REP / "equity_curves.parquet").exists():
    curves = pd.read_parquet(REP / "equity_curves.parquet")
    pick = st.multiselect("Strategies", list(curves.columns), default=[c for c in curves.columns if "long_short" in c][:4] + ["benchmark|equal_weight"])
    fig = go.Figure([go.Scatter(x=curves.index, y=curves[c], name=c) for c in pick])
    fig.update_layout(yaxis_type="log", height=500, yaxis_title="equity (net of costs)")
    st.plotly_chart(fig, width="stretch")
    rows = {k: {**v["net"], "sharpe_ci_lo": v["sharpe_ci95"][0], "sharpe_ci_hi": v["sharpe_ci95"][1]} for k, v in bt["strategies"].items()}
    st.dataframe(pd.DataFrame(rows).T, width="stretch")

elif page == "Forecast bands":
    files = sorted((REP / "predictions").glob("*__intervals.parquet"))
    if not files:
        st.info("Run `python -m quantnews.pipeline experiments` to generate interval forecasts.")
    else:
        f = st.selectbox("Model", files, format_func=lambda p: p.stem)
        d = pd.read_parquet(f)
        t = st.selectbox("Ticker", sorted(d["ticker"].unique()))
        s = d[d["ticker"] == t].sort_values("date").tail(250)
        fig = go.Figure([
            go.Scatter(x=s["date"], y=s["hi_aci"], line=dict(width=0), showlegend=False),
            go.Scatter(x=s["date"], y=s["lo_aci"], fill="tonexty", line=dict(width=0), name="80% ACI interval"),
            go.Scatter(x=s["date"], y=s["y"], mode="markers", marker=dict(size=4), name="realised"),
            go.Scatter(x=s["date"], y=s["pred"], name="median forecast")])
        fig.update_layout(height=500, yaxis_title="next-day log return")
        st.plotly_chart(fig, width="stretch")
        st.write(f"Coverage on this ticker: {((s['y'] >= s['lo_aci']) & (s['y'] <= s['hi_aci'])).mean():.1%}")
        if "lo_maci" in d:
            st.subheader("Event-conditional (Mondrian) ACI vs standard ACI")
            rows = {}
            for name, lo, hi in (("standard ACI", "lo_aci", "hi_aci"), ("event-conditional ACI", "lo_maci", "hi_maci")):
                inside = (d["y"] >= d[lo]) & (d["y"] <= d[hi])
                rows[name] = {"all days": inside.mean(), "event days": inside[d["group"] == 1].mean(),
                              "normal days": inside[d["group"] == 0].mean()}
            st.dataframe(pd.DataFrame(rows).T.style.format("{:.1%}"), width="stretch")

elif page == "Interpretability" and summary.get("tft_importance"):
    fs = st.selectbox("Feature set", list(summary["tft_importance"]))
    imp = pd.DataFrame([f["variables"] for f in summary["tft_importance"][fs]]).mean().sort_values()
    st.plotly_chart(go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h")).update_layout(height=550, title="VSN weights"), width="stretch")
    att = np.mean([f["attention_by_lag"] for f in summary["tft_importance"][fs]], axis=0)
    st.plotly_chart(go.Figure(go.Bar(x=-np.arange(len(att))[::-1], y=att)).update_layout(title="Attention by lag (0 = today)"), width="stretch")

elif page == "Drift" and drift:
    d = pd.DataFrame(drift).T.sort_values("psi", ascending=False)
    st.dataframe(d, width="stretch")

elif page == "Live tape":
    url = st.text_input("WebSocket", "ws://localhost:8765")
    if "ticks" not in st.session_state:
        st.session_state.ticks = defaultdict(lambda: deque(maxlen=400))

        def listen(store, u):
            import websockets

            async def run():
                async with websockets.connect(u) as ws:
                    async for m in ws:
                        msg = json.loads(m)
                        store[msg["ticker"]].append((msg["ts"], msg["price"]))
            try:
                asyncio.run(run())
            except Exception as e:  # noqa: BLE001
                store["_error"].append(("", str(e)))

        threading.Thread(target=listen, args=(st.session_state.ticks, url), daemon=True).start()

    @st.fragment(run_every=1)
    def tape():
        ticks = st.session_state.ticks
        names = [k for k in ticks if not k.startswith("_")]
        if not names:
            st.info("Waiting for ticks - start `python stream/market_stream.py`")
            return
        cols = st.columns(min(3, len(names)))
        for i, t in enumerate(sorted(names)):
            s = pd.DataFrame(list(ticks[t]), columns=["ts", "price"])
            cols[i % len(cols)].plotly_chart(go.Figure(go.Scatter(y=s["price"], mode="lines")).update_layout(
                title=f"{t}  {s['price'].iloc[-1]:.2f}", height=220, margin=dict(l=10, r=10, t=40, b=10)), width="stretch", key=f"c{t}")

    tape()
else:
    st.info("Run the pipeline first: `python -m quantnews.pipeline all`")
