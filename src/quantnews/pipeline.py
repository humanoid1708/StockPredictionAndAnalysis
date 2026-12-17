"""Pipeline stages.  Each stage is a plain function so it can be run from the CLI
(``python -m quantnews.pipeline <stage>``) or wrapped as a Dagster asset."""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from quantnews.config import get_paths, load_config

log = logging.getLogger("quantnews")


def stage_prices(cfg=None) -> pd.DataFrame:
    from quantnews.data.prices import download_prices, load_prices
    from quantnews.data.validate import validate_prices

    cfg = cfg or load_config()
    paths = get_paths(cfg)
    out = paths.raw / "prices.parquet"
    if not out.exists():
        download_prices(cfg["universe"]["tickers"], cfg["dates"]["start"], cfg["dates"]["end"], out)
    prices = load_prices(out)
    prices["volume"] = prices["volume"].astype(float)
    validate_prices(prices)
    log.info("prices: %d rows, %d tickers", len(prices), prices["ticker"].nunique())
    return prices


def stage_headlines(cfg=None):
    from quantnews.data.news import download_fnspid, extract_headlines

    cfg = cfg or load_config()
    paths = get_paths(cfg)
    out = paths.interim / "headlines.parquet"
    if not out.exists():
        if not paths.raw_news_csv.exists():
            download_fnspid(paths.raw_news_csv)
        extract_headlines(paths.raw_news_csv, out, cfg["universe"]["tickers"])
    df = pd.read_parquet(out)
    log.info("headlines: %d rows, %d tickers", len(df), df["ticker"].nunique())
    return df


def stage_lora(cfg=None) -> dict:
    from quantnews.sentiment.lora import train_lora

    cfg = cfg or load_config()
    paths = get_paths(cfg)
    metrics_path = paths.reports / "lora_metrics.json"
    if not metrics_path.exists():
        metrics = train_lora(cfg, paths.artifacts / "finbert_lora")
        metrics_path.write_text(json.dumps(metrics, indent=2))
    return json.loads(metrics_path.read_text())


def stage_score(cfg=None) -> pd.DataFrame:
    from quantnews.sentiment.score import score_headlines

    cfg = cfg or load_config()
    paths = get_paths(cfg)
    out = paths.interim / "headlines_scored.parquet"
    if not out.exists():
        heads = stage_headlines(cfg)
        scored = score_headlines(heads, cfg, paths.artifacts / "finbert_lora")
        scored.to_parquet(out, index=False)
    return pd.read_parquet(out)


def stage_novelty(cfg=None) -> pd.DataFrame:
    from quantnews.sentiment.novelty import compute_novelty

    cfg = cfg or load_config()
    paths = get_paths(cfg)
    out = paths.interim / "headline_novelty.parquet"
    if not out.exists():
        nc = cfg["sentiment"]["novelty"]
        compute_novelty(stage_headlines(cfg), nc["model"], nc["window_days"]).to_parquet(out, index=False)
    df = pd.read_parquet(out)
    log.info("novelty: mean %.3f, share of stale headlines (novelty < 0.2) %.1f%%",
             df["novelty"].mean(), 100 * (df["novelty"] < 0.2).mean())
    return df


def stage_features(cfg=None) -> pd.DataFrame:
    from quantnews.features.build import build_feature_panel

    cfg = cfg or load_config()
    paths = get_paths(cfg)
    out = paths.processed / "features.parquet"
    if not out.exists():
        panel = build_feature_panel(stage_prices(cfg), stage_score(cfg), cfg, stage_novelty(cfg))
        panel.to_parquet(out, index=False)
    return pd.read_parquet(out)


def stage_experiments(cfg=None):
    from quantnews.models.experiment import run_all

    cfg = cfg or load_config()
    return run_all(stage_features(cfg), cfg)


def stage_backtest(cfg=None):
    from quantnews.backtest.report import run_backtests

    cfg = cfg or load_config()
    return run_backtests(cfg)


def stage_export(cfg=None):
    from quantnews.serving.export import export_production_model

    cfg = cfg or load_config()
    return export_production_model(stage_features(cfg), cfg)


STAGES = {
    "prices": stage_prices,
    "headlines": stage_headlines,
    "lora": stage_lora,
    "score": stage_score,
    "novelty": stage_novelty,
    "features": stage_features,
    "experiments": stage_experiments,
    "backtest": stage_backtest,
    "export": stage_export,
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Run a pipeline stage")
    ap.add_argument("stage", choices=[*STAGES, "all"])
    args = ap.parse_args()
    for name in STAGES if args.stage == "all" else [args.stage]:
        log.info("=== stage: %s ===", name)
        STAGES[name]()


if __name__ == "__main__":
    main()
