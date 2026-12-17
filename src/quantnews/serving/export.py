"""Train the production TFT on all history and export it to ONNX for serving.

Artifacts written to ``artifacts/serving/``:
* ``tft.onnx``               the model graph (inputs: x[B,L,V] float32, tick[B] int64)
* ``meta.json``              feature list, scaler statistics, ticker index, lookback,
                             CQR calibration constant, ONNX-vs-PyTorch parity check
* ``drift_reference.json``   PSI reference bins of every input feature (training data)
* ``latest_windows.npz``     the most recent standardised window per ticker (demo inference)

ONNX Runtime serves the model without PyTorch, so the container is ~10x smaller
and inference is framework-independent.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import torch

from quantnews.config import get_paths
from quantnews.eval import conformal as cp
from quantnews.eval.cv import Fold
from quantnews.features.build import FEATURE_SETS
from quantnews.models.experiment import DEVICE, add_fold_features, build_sequences
from quantnews.models.tft import TFTForecaster
from quantnews.monitoring.drift import drift_report, reference_bins

log = logging.getLogger(__name__)


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, tick):
        q, w_var, w_time = self.m(x, tick)
        return torch.sort(q, dim=-1).values, w_var, w_time


def export_production_model(panel: pd.DataFrame, cfg: dict, feature_set: str | None = None) -> dict:
    import onnxruntime as ort

    paths = get_paths(cfg)
    out_dir = paths.artifacts / "serving"
    out_dir.mkdir(parents=True, exist_ok=True)
    tuned = json.loads((paths.reports / "tuned_params.json").read_text())
    feature_set = feature_set or cfg.get("serving", {}).get("feature_set", "price+lora")
    cols = FEATURE_SETS[feature_set]
    tcfg = {**cfg["models"]["tft"], **{k: v for k, v in tuned["tft"].items() if k != "lookback"}}
    lookback = tuned["tft"].get("lookback", cfg["features"]["lookback"])

    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    dates = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    tickers = sorted(panel["ticker"].unique())
    emb = cfg["cv"]["embargo_days"]
    val_end, val_start = dates[-2], dates[-2 - cfg["cv"]["val_days"] + 1]
    train_end = dates[dates.get_loc(val_start) - emb - 1]
    fold = Fold(9999, (dates[0], train_end), (val_start, val_end), (dates[-1], dates[-1]))
    p, finfo = add_fold_features(panel, fold, cfg)
    masks = {k: v & p["y"].notna().to_numpy() for k, v in fold.masks(p["date"]).items()}

    X = p[cols].to_numpy(float)
    mu, sd = np.nanmean(X[masks["train"]], 0), np.nanstd(X[masks["train"]], 0)
    sd[sd == 0] = 1
    Xs = np.clip((X - mu) / sd, -5, 5)
    y_scale = float(np.nanstd(p.loc[masks["train"], "y"]))
    data, ti, di, has_y = build_sequences(p, Xs, tickers, dates, lookback, y_scale)
    day = {k: np.isin(np.arange(len(dates)), np.unique(di[m])) for k, m in masks.items()}
    idx = {k: data.indices(day[k], has_y) for k in ("train", "val")}
    f = TFTForecaster(len(cols), len(tickers), tcfg, DEVICE)
    state_path = out_dir / "tft_state.pt"
    if state_path.exists():  # reuse a finished training run (e.g. when only the export step failed)
        ckpt = torch.load(state_path, map_location=DEVICE, weights_only=True)  # tensors + plain values only
        f.model.load_state_dict(ckpt["state"])
        fit_info = ckpt["fit"]
    else:
        fit_info = f.fit(data, idx["train"], idx["val"])
        torch.save({"state": f.model.state_dict(), "fit": {k: v for k, v in fit_info.items() if k != "history"}}, state_path)

    # conformal calibration constant (CQR) on the last validation year
    q_val, _, _ = f.predict(data, idx["val"])
    y_val = data.y[idx["val"][:, 0], idx["val"][:, 1]].cpu().numpy()
    alpha = cfg["conformal"]["alpha"]
    qhat = cp.conformal_quantile(cp.cqr_scores(y_val, q_val[:, 0], q_val[:, 2]), alpha) * y_scale

    # latest window per ticker (ends on the last available date)
    last_idx = np.array([[n, len(dates) - 1] for n in range(len(tickers)) if data.window_ok[n, -1]])
    x_last, tk_last, _ = data.batch(last_idx)

    model = _OnnxWrapper(f.model.float().cpu()).eval()  # wrapper must be in eval mode too: export restores its mode
    x_cpu, tk_cpu = x_last.cpu(), tk_last.cpu().long()
    onnx_path = out_dir / "tft.onnx"
    torch.onnx.export(model, (x_cpu, tk_cpu), str(onnx_path), input_names=["x", "tick"],
                      output_names=["quantiles", "var_weights", "time_weights"],
                      dynamic_axes={"x": {0: "batch"}, "tick": {0: "batch"}, "quantiles": {0: "batch"},
                                    "var_weights": {0: "batch"}, "time_weights": {0: "batch"}}, opset_version=17)
    model.eval()
    with torch.no_grad():
        ref = model(x_cpu, tk_cpu)[0].numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"x": x_cpu.numpy(), "tick": tk_cpu.numpy()})[0]
    parity = float(np.abs(ref - got).max())

    np.savez_compressed(out_dir / "latest_windows.npz", x=x_cpu.numpy(), tick=tk_cpu.numpy(),
                        tickers=np.array(tickers)[last_idx[:, 0]], as_of=str(dates[-1].date()))
    ref_rows = p.loc[masks["train"]]
    drift_ref = {c: reference_bins(ref_rows[c].to_numpy(float)) for c in cols}
    (out_dir / "drift_reference.json").write_text(json.dumps(drift_ref))
    meta = {
        "feature_set": feature_set, "features": cols, "mu": mu.tolist(), "sd": sd.tolist(), "y_scale": y_scale,
        "tickers": tickers, "lookback": lookback, "quantiles": tcfg["quantiles"], "cqr_qhat": qhat, "alpha": alpha,
        "train_end": str(train_end.date()), "val": [str(val_start.date()), str(val_end.date())],
        "as_of": str(dates[-1].date()), "onnx_parity_max_abs_diff": parity, "fit": {k: v for k, v in fit_info.items() if k != "history"},
        "hmm": finfo["hmm"],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    # offline drift report: last test year vs training distribution
    last_year = p[p["date"].dt.year == dates[-1].year]
    rep = drift_report(ref_rows, last_year, cols)
    (paths.reports / "drift_report.json").write_text(json.dumps(rep, indent=2))
    log.info("exported ONNX model (parity %.2e)", parity)
    return {"onnx": str(onnx_path), "parity": parity, "cqr_qhat": qhat, "n_latest": int(len(last_idx))}
