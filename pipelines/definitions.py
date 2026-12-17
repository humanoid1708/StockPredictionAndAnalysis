"""Dagster orchestration: every pipeline stage is a software-defined asset.

Run the UI:      dagster dev -f pipelines/definitions.py
Materialise all: dagster asset materialize -f pipelines/definitions.py --select "*"

Dagster tracks lineage (which asset was built from which upstream version),
caches results, retries failed steps and runs the nightly schedule below.
"""


import json

from dagster import (
    AssetExecutionContext,
    Definitions,
    MaterializeResult,
    MetadataValue,
    ScheduleDefinition,
    asset,
    define_asset_job,
)

from quantnews import pipeline as P


@asset(group_name="ingest", description="Split/dividend-adjusted daily bars, validated with Pandera.")
def prices(context: AssetExecutionContext) -> MaterializeResult:
    df = P.stage_prices()
    return MaterializeResult(metadata={"rows": len(df), "tickers": int(df["ticker"].nunique()),
                                       "first_date": str(df["date"].min().date()), "last_date": str(df["date"].max().date())})


@asset(group_name="ingest", description="Headlines extracted from the FNSPID dump with Polars (lazy CSV scan).")
def headlines(context: AssetExecutionContext) -> MaterializeResult:
    df = P.stage_headlines()
    return MaterializeResult(metadata={"rows": len(df), "tickers": int(df["ticker"].nunique())})


@asset(group_name="sentiment", description="LoRA adapter for FinBERT + held-out evaluation vs zero-shot FinBERT.")
def finbert_lora(context: AssetExecutionContext) -> MaterializeResult:
    m = P.stage_lora()
    return MaterializeResult(metadata={
        "zero_shot_macro_f1": m["zero_shot_finbert"]["macro_f1"],
        "lora_macro_f1": m["lora_finbert"]["macro_f1"],
        "trainable_pct": m["trainable_pct"],
    })


@asset(group_name="sentiment", deps=[headlines, finbert_lora],
       description="Full softmax probabilities from FinBERT and LoRA-FinBERT for every headline.")
def scored_headlines(context: AssetExecutionContext) -> MaterializeResult:
    df = P.stage_score()
    return MaterializeResult(metadata={"rows": len(df)})


@asset(group_name="sentiment", deps=[headlines],
       description="Headline novelty: 1 - max cosine similarity (MiniLM embeddings) to the ticker's previous 5 days of news.")
def headline_novelty(context: AssetExecutionContext) -> MaterializeResult:
    df = P.stage_novelty()
    return MaterializeResult(metadata={"rows": len(df), "mean_novelty": float(df["novelty"].mean()),
                                       "stale_share": float((df["novelty"] < 0.2).mean())})


@asset(group_name="features", deps=[prices, scored_headlines, headline_novelty],
       description="Causal feature panel (price, market, sentiment, novelty) with next-day log-return target.")
def feature_panel(context: AssetExecutionContext) -> MaterializeResult:
    df = P.stage_features()
    return MaterializeResult(metadata={"rows": len(df), "columns": MetadataValue.json(list(df.columns))})


@asset(group_name="modeling", deps=[feature_panel],
       description="Walk-forward evaluation of all models x feature sets, logged to MLflow.")
def walk_forward_results(context: AssetExecutionContext) -> MaterializeResult:
    s = P.stage_experiments()
    best = max(s["metrics"].items(), key=lambda kv: kv[1]["ic_mean"])
    return MaterializeResult(metadata={"best_ic_spec": best[0], "best_ic": best[1]["ic_mean"],
                                       "dm_tests": MetadataValue.json(s["dm_tests"])})


@asset(group_name="modeling", deps=[walk_forward_results], description="C++ backtests of the forecasts.")
def backtests(context: AssetExecutionContext) -> MaterializeResult:
    r = P.stage_backtest()
    return MaterializeResult(metadata={"strategies": MetadataValue.json(
        {k: round(v["net"]["sharpe"], 3) for k, v in r["strategies"].items()})})


@asset(group_name="serving", deps=[feature_panel], description="Production TFT exported to ONNX + drift reference.")
def onnx_model(context: AssetExecutionContext) -> MaterializeResult:
    info = P.stage_export()
    return MaterializeResult(metadata={"info": MetadataValue.json(json.loads(json.dumps(info, default=str)))})


all_assets = [prices, headlines, finbert_lora, scored_headlines, headline_novelty, feature_panel, walk_forward_results, backtests, onnx_model]
nightly_job = define_asset_job("nightly_refresh", selection=[prices, feature_panel, onnx_model])

defs = Definitions(
    assets=all_assets,
    jobs=[nightly_job],
    schedules=[ScheduleDefinition(job=nightly_job, cron_schedule="30 22 * * 1-5", execution_timezone="America/New_York")],
)
