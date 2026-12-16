"""Inference service: ONNX Runtime + Prometheus metrics.  No PyTorch at runtime.

Endpoints
  GET  /healthz              liveness / readiness
  GET  /tickers              tickers with a cached latest window
  GET  /forecast/{ticker}    next-day return quantiles + conformal 80% interval + top drivers
  POST /forecast             forecast from a client-supplied raw feature window
  GET  /metrics              Prometheus exposition (latency, request counts, predictions, drift PSI)
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from quantnews.monitoring.drift import psi

ART = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[3] / "artifacts" / "serving"))
META = json.loads((ART / "meta.json").read_text())
DRIFT_REF = json.loads((ART / "drift_reference.json").read_text())
SESSION = ort.InferenceSession(str(ART / "tft.onnx"), providers=["CPUExecutionProvider"])
_LW = np.load(ART / "latest_windows.npz")
LATEST = {t: (_LW["x"][i], int(_LW["tick"][i])) for i, t in enumerate(_LW["tickers"])}
TICK_ID = {t: i for i, t in enumerate(META["tickers"])}
MU, SD = np.array(META["mu"]), np.array(META["sd"])

REQS = Counter("forecast_requests_total", "Forecast requests", ["endpoint", "status"])
LAT = Histogram("forecast_latency_seconds", "End-to-end forecast latency", buckets=(.001, .0025, .005, .01, .025, .05, .1, .25))
PRED = Histogram("forecast_median_return", "Distribution of predicted next-day median returns",
                 buckets=(-.02, -.01, -.005, -.0025, 0, .0025, .005, .01, .02))
WIDTH = Histogram("forecast_interval_width", "Width of the conformal interval", buckets=(.01, .02, .03, .04, .06, .08, .12))
DRIFT = Gauge("feature_drift_psi", "PSI of recent request features vs training reference", ["feature"])
RECENT = deque(maxlen=int(os.environ.get("DRIFT_WINDOW", "500")))

app = FastAPI(title="quantnews forecast service", version="2.0.0")


class WindowRequest(BaseModel):
    ticker: str
    window: list[list[float]]  # [lookback][n_features] raw (unstandardised) features, oldest first


def _infer(x: np.ndarray, tick: int) -> dict:
    q, wv, wt = SESSION.run(None, {"x": x[None].astype(np.float32), "tick": np.array([tick], dtype=np.int64)})
    q = q[0] * META["y_scale"]
    qhat = META["cqr_qhat"]
    lo, hi = float(q[0] - qhat), float(q[2] + qhat)
    order = np.argsort(-wv[0])[:5]
    PRED.observe(float(q[1]))
    WIDTH.observe(hi - lo)
    return {
        "median_log_return": float(q[1]),
        "quantiles": dict(zip([f"q{int(100 * a)}" for a in META["quantiles"]], map(float, q))),
        "conformal_interval": {"level": 1 - META["alpha"], "lo": lo, "hi": hi},
        "top_drivers": {META["features"][i]: float(wv[0][i]) for i in order},
        "most_attended_lag_days": int(META["lookback"] - 1 - int(np.argmax(wt[0]))),
    }


def _update_drift(raw_last_step: np.ndarray) -> None:
    RECENT.append(raw_last_step)
    if len(RECENT) >= 50 and len(RECENT) % 10 == 0:
        arr = np.array(RECENT)
        for j, f in enumerate(META["features"]):
            DRIFT.labels(f).set(psi(DRIFT_REF[f], arr[:, j]))


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_as_of": META["as_of"], "feature_set": META["feature_set"]}


@app.get("/tickers")
def tickers():
    return sorted(LATEST)


@app.get("/forecast/{ticker}")
def forecast(ticker: str):
    t0 = time.perf_counter()
    if ticker.upper() not in LATEST:
        REQS.labels("cached", "404").inc()
        raise HTTPException(404, f"unknown ticker {ticker}")
    x, tick = LATEST[ticker.upper()]
    out = _infer(x, tick) | {"ticker": ticker.upper(), "as_of": META["as_of"]}
    _update_drift(x[-1] * SD + MU)
    LAT.observe(time.perf_counter() - t0)
    REQS.labels("cached", "200").inc()
    return out


@app.post("/forecast")
def forecast_window(req: WindowRequest):
    t0 = time.perf_counter()
    w = np.asarray(req.window, dtype=float)
    if req.ticker.upper() not in TICK_ID or w.shape != (META["lookback"], len(META["features"])):
        REQS.labels("window", "422").inc()
        raise HTTPException(422, f"expected ticker in universe and window of shape ({META['lookback']}, {len(META['features'])})")
    xs = np.clip((w - MU) / SD, -5, 5)
    out = _infer(xs, TICK_ID[req.ticker.upper()]) | {"ticker": req.ticker.upper()}
    _update_drift(w[-1])
    LAT.observe(time.perf_counter() - t0)
    REQS.labels("window", "200").inc()
    return out


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
