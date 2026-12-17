"""Walk-forward experiment: every model x feature set, evaluated on 8 untouched test years.

Outputs (in ``reports/``):
* ``predictions/<spec>.parquet``  val + test predictions per fold
* ``experiment_summary.json``     metrics, Diebold-Mariano tests, conformal coverage,
                                  TFT variable importances, tuned hyper-parameters
Everything is also logged to MLflow (``mlruns/``).
"""

from __future__ import annotations

import json
import logging
import os
import time

import numpy as np
import pandas as pd
import torch

from quantnews.config import get_paths
from quantnews.eval import conformal as cp
from quantnews.eval.cv import Fold, walk_forward_folds
from quantnews.eval.metrics import daily_loss, diebold_mariano, summarize
from quantnews.features.build import FEATURE_SETS
from quantnews.features.garch import fit_garch, garch_filter
from quantnews.features.graph import build_graph, peer_features
from quantnews.features.regime import fit_hmm, forward_filter

log = logging.getLogger(__name__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SPECS = (
    [("zero", None), ("hist_mean", None)]
    + [("ridge", fs) for fs in FEATURE_SETS]
    + [("xgb", fs) for fs in FEATURE_SETS]
    + [("tft", fs) for fs in ("price", "price+finbert", "price+lora", "price+lora+novelty")]
)


def spec_name(model: str, fs: str | None) -> str:
    return model if fs is None else f"{model}__{fs}"


# ----------------------------------------------------------------------------------
# fold-specific features (fitted on data up to the end of the validation block only)
# ----------------------------------------------------------------------------------
def add_fold_features(panel: pd.DataFrame, fold: Fold, cfg: dict) -> tuple[pd.DataFrame, dict]:
    p = panel.copy()
    fit_end = fold.val[1]
    p["garch_vol"] = np.nan
    gparams = {}
    for t, idx in p.groupby("ticker").indices.items():
        sub = p.iloc[idx].sort_values("date")
        r = sub["r1"].to_numpy()
        params = fit_garch(r[(sub["date"] <= fit_end).to_numpy()])
        gparams[t] = params
        p.loc[sub.index, "garch_vol"] = garch_filter(r, params)
    mkt = p.groupby("date")["mkt_r1"].first().sort_index()
    hp = fit_hmm(mkt[mkt.index <= fit_end].to_numpy(), cfg["features"]["hmm_states"])
    probs = forward_filter(mkt.to_numpy(), hp)
    p = p.merge(pd.Series(probs[:, -1], index=mkt.index, name="regime_turb"), left_on="date", right_index=True, how="left")
    p["garch_vol"] = np.log(p["garch_vol"])  # log-vol is closer to Gaussian
    edges = build_graph(p.pivot(index="date", columns="ticker", values="r1"), fit_end)
    p = p.merge(peer_features(p, edges, ["lo_net", "lo_decay"]), on=["date", "ticker"], how="left")
    info = {"graph_edges": int(len(edges)),"hmm": {k: np.asarray(v).round(5).tolist() for k, v in hp.items()},
            "garch_median_persistence": float(np.median([g["alpha"] + g["beta"] for g in gparams.values()]))}
    return p, info


def event_flags(p: pd.DataFrame, cfg: dict) -> np.ndarray:
    """1 on "attention event" stock-days (known at the close of t): a volume spike or a
    burst of fresh, novelty-weighted news. Used as the Mondrian conformal group."""
    c = cfg["conformal"]
    vol = p["vol_z"].to_numpy() >= c["event_vol_z"]
    fresh = np.expm1(p["nv_fresh"].fillna(0).to_numpy()) >= c["event_fresh_news"]
    return (vol | fresh).astype(np.int8)


def standardize(p: pd.DataFrame, cols: list[str], train_mask: np.ndarray) -> np.ndarray:
    X = p[cols].to_numpy(dtype=np.float64)
    mu = np.nanmean(X[train_mask], axis=0)
    sd = np.nanstd(X[train_mask], axis=0)
    sd[sd == 0] = 1
    return np.clip((X - mu) / sd, -5, 5)


# ----------------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------------
def fit_ridge(X, y, masks):
    from sklearn.linear_model import Ridge

    tr, va = masks["train"], masks["val"]
    best = None
    for a in [1.0, 10.0, 100.0, 1000.0, 10000.0]:  # penalty chosen on validation MSE
        m = Ridge(alpha=a).fit(np.nan_to_num(X[tr]), y[tr])
        mse = np.mean((m.predict(np.nan_to_num(X[va])) - y[va]) ** 2)
        if best is None or mse < best[0]:
            best = (mse, a, m)
    return best[2], {"alpha": best[1]}


def fit_xgb(X, y, masks, params):
    from xgboost import XGBRegressor

    tr, va = masks["train"], masks["val"]
    p = dict(params)
    es = p.pop("early_stopping_rounds", 100)
    m = XGBRegressor(objective="reg:squarederror", tree_method="hist", device=DEVICE, random_state=42,
                     early_stopping_rounds=es, **p)
    m.fit(X[tr], y[tr] * 100, eval_set=[(X[va], y[va] * 100)], verbose=False)
    m.set_params(device="cpu")  # predict on host arrays without a device round-trip warning
    return m, {"best_iteration": int(m.best_iteration)}


def build_sequences(p: pd.DataFrame, Xs: np.ndarray, tickers: list[str], dates: pd.DatetimeIndex, lookback: int, y_scale: float):
    from quantnews.models.tft import PanelSequences

    ti = pd.Index(tickers).get_indexer(p["ticker"])
    di = dates.get_indexer(p["date"])
    N, T, V = len(tickers), len(dates), Xs.shape[1]
    X = np.zeros((N, T, V), np.float32)
    valid = np.zeros((N, T), bool)
    y = np.full((N, T), np.nan, np.float32)
    X[ti, di] = np.nan_to_num(Xs)
    valid[ti, di] = np.isfinite(Xs).all(1)
    y[ti, di] = p["y"].to_numpy() / y_scale
    return PanelSequences(X, y, valid, lookback, DEVICE), ti, di, np.isfinite(y)


def run_tft(p, Xs, masks, tickers, dates, tcfg, lookback):
    from quantnews.models.tft import TFTForecaster

    y_scale = float(np.nanstd(p.loc[masks["train"], "y"]))
    data, ti, di, has_y = build_sequences(p, Xs, tickers, dates, lookback, y_scale)
    day = {k: np.isin(np.arange(len(dates)), np.unique(di[m])) for k, m in masks.items()}
    idx = {k: data.indices(day[k], has_y) for k in masks}
    f = TFTForecaster(Xs.shape[1], len(tickers), tcfg, DEVICE)
    info = f.fit(data, idx["train"], idx["val"])
    out = {}
    for k in ("val", "test"):
        q, wv, wt = f.predict(data, idx[k])
        key = pd.MultiIndex.from_arrays([np.array(tickers)[idx[k][:, 0]], dates[idx[k][:, 1]]])
        out[k] = (pd.DataFrame(q * y_scale, index=key, columns=["q_lo", "pred", "q_hi"]), wv.mean(0), wt.mean(0))
    return out, info, f


# ----------------------------------------------------------------------------------
# hyper-parameter search (validation block of the FIRST fold only)
# ----------------------------------------------------------------------------------
def tune(panel_f0: pd.DataFrame, fold0: Fold, cfg: dict, tickers, dates) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cols = FEATURE_SETS["price"]  # tune on price-only features so tuning cannot favour sentiment
    m = fold0.masks(panel_f0["date"])
    m = {k: v & panel_f0["y"].notna().to_numpy() for k, v in m.items()}
    X = standardize(panel_f0, cols, m["train"])
    y = panel_f0["y"].to_numpy()
    n = cfg["models"]["optuna_trials"]

    def xgb_obj(trial):
        params = {
            "n_estimators": 2000, "early_stopping_rounds": 100,
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_child_weight": trial.suggest_float("min_child_weight", 5, 500, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
        }
        mdl, _ = fit_xgb(X, y, m, params)
        return float(np.mean((mdl.predict(X[m["val"]]) / 100 - y[m["val"]]) ** 2))

    sx = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    sx.optimize(xgb_obj, n_trials=n)

    base_t = cfg["models"]["tft"]

    def tft_obj(trial):
        tcfg = dict(base_t, max_epochs=12, patience=3,
                    hidden=trial.suggest_categorical("hidden", [16, 32, 64]),
                    dropout=trial.suggest_float("dropout", 0.05, 0.4),
                    lr=trial.suggest_float("lr", 2e-4, 3e-3, log=True))
        lb = trial.suggest_categorical("lookback", [10, 20, 30])
        _, info, _ = run_tft(panel_f0, X, m, tickers, dates, tcfg, lb)
        return info["best_val_pinball"]

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(tft_obj, n_trials=max(2, n // 2))
    return {
        "xgb": {**sx.best_params, "n_estimators": 2000, "early_stopping_rounds": 100},
        "xgb_best_val_mse": sx.best_value,
        "tft": st.best_params,
        "tft_best_val_pinball": st.best_value,
        "xgb_trials": [{"value": t.value, **t.params} for t in sx.trials],
        "tft_trials": [{"value": t.value, **t.params} for t in st.trials],
    }


# ----------------------------------------------------------------------------------
# main loop
# ----------------------------------------------------------------------------------
def run_all(panel: pd.DataFrame, cfg: dict) -> dict:
    import mlflow

    paths = get_paths(cfg)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(f"sqlite:///{(paths.mlruns / 'mlflow.db').as_posix()}")
    paths.mlruns.mkdir(exist_ok=True)
    mlflow.set_experiment("quantnews-walk-forward")

    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    dates = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    tickers = sorted(panel["ticker"].unique())
    cv = cfg["cv"]
    folds = walk_forward_folds(dates, cv["first_test_year"], cv["last_test_year"], cv["embargo_days"], cv["val_days"])
    pred_dir = paths.reports / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    tuned_path = paths.reports / "tuned_params.json"
    if tuned_path.exists():
        tuned = json.loads(tuned_path.read_text())
    else:
        log.info("tuning hyper-parameters on fold %d validation block", folds[0].test_year)
        p0, _ = add_fold_features(panel, folds[0], cfg)
        tuned = tune(p0, folds[0], cfg, tickers, dates)
        tuned_path.write_text(json.dumps(tuned, indent=2))
        with mlflow.start_run(run_name="optuna-tuning"):
            mlflow.log_params({f"xgb_{k}": v for k, v in tuned["xgb"].items()})
            mlflow.log_params({f"tft_{k}": v for k, v in tuned["tft"].items()})
            mlflow.log_metric("xgb_best_val_mse", tuned["xgb_best_val_mse"])
            mlflow.log_metric("tft_best_val_pinball", tuned["tft_best_val_pinball"])
    tcfg = {**cfg["models"]["tft"], **{k: v for k, v in tuned["tft"].items() if k != "lookback"}}
    lookback = tuned["tft"].get("lookback", cfg["features"]["lookback"])

    preds: dict[str, list[pd.DataFrame]] = {spec_name(*s): [] for s in SPECS}
    tft_importance: dict[str, list] = {}
    fold_info = []
    for fold in folds:
        t0 = time.time()
        p, info = add_fold_features(panel, fold, cfg)
        masks = {k: v & p["y"].notna().to_numpy() for k, v in fold.masks(p["date"]).items()}
        base = p[["date", "ticker", "y", "garch_vol"]].assign(sigma=np.exp(p["garch_vol"]), group=event_flags(p, cfg))
        info.update({"test_year": fold.test_year, "train_rows": int(masks["train"].sum()),
                     "val_rows": int(masks["val"].sum()), "test_rows": int(masks["test"].sum()),
                     "train": [str(fold.train[0].date()), str(fold.train[1].date())],
                     "val": [str(fold.val[0].date()), str(fold.val[1].date())],
                     "test": [str(fold.test[0].date()), str(fold.test[1].date())]})

        def emit(name, pred, split, extra=None):
            df = base.loc[masks[split]].copy()
            df["pred"] = pred
            df["split"] = split
            df["fold"] = fold.test_year
            if extra is not None:
                for c in extra:
                    df[c] = extra[c]
            preds[name].append(df)

        y = p["y"].to_numpy()
        for split in ("val", "test"):
            emit("zero", np.zeros(masks[split].sum()), split)
            mu = p.loc[masks["train"]].groupby("ticker")["y"].mean()
            emit("hist_mean", p.loc[masks[split], "ticker"].map(mu).fillna(0).to_numpy(), split)

        for model, fs in SPECS:
            if fs is None:
                continue
            name = spec_name(model, fs)
            cols = FEATURE_SETS[fs]
            X = standardize(p, cols, masks["train"])
            if model == "ridge":
                m, _ = fit_ridge(X, y, masks)
                for split in ("val", "test"):
                    emit(name, m.predict(np.nan_to_num(X[masks[split]])), split)
            elif model == "xgb":
                m, _ = fit_xgb(X, y, masks, tuned["xgb"])
                for split in ("val", "test"):
                    emit(name, m.predict(X[masks[split]]) / 100, split)
            elif model == "tft":
                out, tinfo, _ = run_tft(p, X, masks, tickers, dates, tcfg, lookback)
                for split in ("val", "test"):
                    q = out[split][0]
                    key = pd.MultiIndex.from_arrays([p.loc[masks[split], "ticker"], p.loc[masks[split], "date"]])
                    q = q.reindex(key)
                    emit(name, q["pred"].to_numpy(), split, {"q_lo": q["q_lo"].to_numpy(), "q_hi": q["q_hi"].to_numpy()})
                tft_importance.setdefault(fs, []).append(
                    {"fold": fold.test_year, "variables": dict(zip(cols, out["test"][1].round(5).tolist())),
                     "attention_by_lag": out["test"][2].round(5).tolist(), "epochs": tinfo["epochs"]})
        info["seconds"] = time.time() - t0
        fold_info.append(info)
        log.info("fold %d done in %.0fs", fold.test_year, info["seconds"])

    # --------------------------------------------------------------------- evaluate
    summary: dict = {"folds": fold_info, "tuned": {k: tuned[k] for k in ("xgb", "tft")}, "lookback": lookback,
                     "metrics": {}, "metrics_by_year": {}, "dm_tests": {}, "conformal": {}, "tft_importance": tft_importance}
    test_preds = {}
    for name, parts in preds.items():
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(pred_dir / f"{name}.parquet", index=False)
        t = df[df["split"] == "test"].dropna(subset=["pred"])
        test_preds[name] = t
        summary["metrics"][name] = summarize(t)
        summary["metrics_by_year"][name] = {int(y): summarize(g) for y, g in t.groupby("fold")}

    common = set.intersection(*[set(zip(t["date"], t["ticker"])) for t in test_preds.values()])
    def aligned(n):
        t = test_preds[n]
        return t[[k in common for k in zip(t["date"], t["ticker"])]]
    pairs = []
    for model in ("ridge", "xgb", "tft"):
        for fs in ("price+finbert", "price+lora", "price+lora_sameday"):
            a, b = spec_name(model, fs), spec_name(model, "price")
            if a in test_preds:
                pairs.append((a, b))
        for extra in ("price+lora+peers", "price+lora+novelty"):
            if spec_name(model, extra) in test_preds:
                pairs.append((spec_name(model, extra), spec_name(model, "price+lora")))
        pairs.append((spec_name(model, "price"), "zero"))
    for a, b in pairs:
        summary["dm_tests"][f"{a} vs {b}"] = diebold_mariano(daily_loss(aligned(a)), daily_loss(aligned(b)))

    alpha, gamma = cfg["conformal"]["alpha"], cfg["conformal"]["aci_gamma"]
    for name in [n for n in preds if n.startswith(("xgb", "tft"))]:
        df = pd.concat(preds[name], ignore_index=True)
        kind = "cqr" if name.startswith("tft") else "norm"
        res = {"raw": [], "static": [], "aci": [], "mondrian_static": [], "mondrian_aci": []}
        rows = []
        for yr, g in df.groupby("fold"):
            val, test = g[g["split"] == "val"].dropna(subset=["pred"]), g[g["split"] == "test"].dropna(subset=["pred"])
            scores = (cp.cqr_scores(val["y"].to_numpy(), val["q_lo"].to_numpy(), val["q_hi"].to_numpy()) if kind == "cqr"
                      else cp.normalized_scores(val["y"].to_numpy(), val["pred"].to_numpy(), val["sigma"].to_numpy()))
            cal_g = val["group"].to_numpy()
            ts = test.sort_values("date", kind="stable").reset_index(drop=True)
            y_t, g_t = ts["y"].to_numpy(), ts["group"].to_numpy()
            lo_s, hi_s = cp.static_intervals(ts, scores, alpha, kind)
            lo_a, hi_a, _ = cp.aci_intervals(ts, scores, alpha, gamma, kind)
            lo_ms, hi_ms = cp.mondrian_static_intervals(ts, scores, cal_g, alpha, kind)
            lo_ma, hi_ma = cp.mondrian_aci_intervals(ts, scores, cal_g, alpha, gamma, kind)
            yr_tag = {"year": int(yr)}
            if kind == "cqr":
                res["raw"].append(cp.group_coverage(y_t, ts["q_lo"].to_numpy(), ts["q_hi"].to_numpy(), g_t) | yr_tag)
            res["static"].append(cp.group_coverage(y_t, lo_s, hi_s, g_t) | yr_tag)
            res["aci"].append(cp.group_coverage(y_t, lo_a, hi_a, g_t) | yr_tag)
            res["mondrian_static"].append(cp.group_coverage(y_t, lo_ms, hi_ms, g_t) | yr_tag)
            res["mondrian_aci"].append(cp.group_coverage(y_t, lo_ma, hi_ma, g_t) | yr_tag)
            rows.append(ts.assign(lo_aci=lo_a, hi_aci=hi_a, lo_maci=lo_ma, hi_maci=hi_ma))
        allrows = pd.concat(rows)
        allrows.to_parquet(pred_dir / f"{name}__intervals.parquet", index=False)
        summary["conformal"][name] = {}
        for k, v in res.items():
            if not v:
                summary["conformal"][name][k] = {"by_year": [], "coverage": None, "mean_width": None}
                continue
            pooled = {}
            for key in ("coverage", "mean_width", "event_coverage", "normal_coverage", "event_width", "normal_width"):
                vals = np.array([r[key] for r in v], dtype=float)
                w = np.array([r["event_share"] if key.startswith("event") else 1 - r["event_share"] if key.startswith("normal") else 1.0 for r in v])
                pooled[key] = float(np.nansum(vals * w) / np.sum(w[np.isfinite(vals)])) if np.isfinite(vals).any() else None
            summary["conformal"][name][k] = {"by_year": v, **pooled}

    for name, m in summary["metrics"].items():
        with mlflow.start_run(run_name=name):
            mlflow.log_param("model", name.split("__")[0])
            mlflow.log_param("feature_set", name.split("__")[1] if "__" in name else "none")
            mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, float) and np.isfinite(v)})
            for yr, ym in summary["metrics_by_year"][name].items():
                mlflow.log_metric("r2_os_by_year", ym["r2_os"], step=yr)
                mlflow.log_metric("ic_by_year", ym["ic_mean"], step=yr)
            mlflow.log_artifact(str(pred_dir / f"{name}.parquet"))

    out = paths.reports / "experiment_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=float))
    log.info("wrote %s", out)
    return summary
