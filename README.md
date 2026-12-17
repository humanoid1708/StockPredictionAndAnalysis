# News-Aware Quant Research Platform

Does financial news sentiment help forecast next-day stock returns once look-ahead bias, transaction costs and statistical significance are handled properly?

This is **version 2** of the project. Version 1 used FinBERT + XGBoost to predict closing *prices* and reported R² = 0.97. An audit found that this number was misleading (details below). Version 2 rebuilds the work as a leakage-safe research pipeline with production serving and monitoring:

* **Sentiment:** LoRA fine-tuning of FinBERT (PEFT), plus embedding-based **headline novelty** (new in this project).
* **Forecasting:** a Temporal Fusion Transformer (implemented from the paper) with conformal intervals, including **event-conditional adaptive conformal** calibration (new in this project).
* **Volatility and regimes:** GARCH volatility and Hidden Markov Model regimes.
* **Peer effects:** a company graph (Neo4j).
* **Evaluation:** walk-forward validation and Diebold-Mariano tests.
* **Backtesting:** a C++ backtester exposed to Python with pybind11.
* **Orchestration, tracking, reproducibility:** Dagster, MLflow and a DVC pipeline.
* **Serving:** ONNX Runtime, with Kubernetes and Prometheus/Grafana configurations.

![architecture](reports/figures/architecture.png)

## Headline results (8 out-of-sample test years, 2016-2023, 49 stocks, 98,490 stock-days)

| Question | Answer |
|---|---|
| Does LoRA improve FinBERT on unseen financial headlines? | **Yes.** Macro-F1 rises from **0.660 to 0.832** on a held-out test set. Only **0.27%** of the parameters are trained, in **47 s** on a laptop GPU. |
| Can any model beat a *zero* return forecast on MSE? | **No.** Out-of-sample R² is between -0.15% and -2.0% for every model. Daily returns are close to unpredictable. |
| Does sentiment add ranking information? | **A little.** Rank IC rises from 0.004-0.007 (price features only) to 0.010-0.013 (with sentiment), t ≈ 2-2.6. This does not survive a multiple-testing correction. |
| Does headline novelty help? | **For the TFT, yes; for trees, no.** Novelty weighting cut the TFT's out-of-sample loss from R² -2.00% to **-0.52%** (Diebold-Mariano p = 0.07). Its smoothed long-only book had the highest return of any strategy (25.0% a year). It did not improve XGBoost's ranking (IC 0.0103 → 0.0073). |
| Does it make money? | **Before costs, partly.** Long-short gross Sharpe rises from 0.20 to 0.78-0.84 with sentiment. **After 7 bp costs, no strategy beats equal-weight buy-and-hold on Sharpe** (0.92). The best is a long-only smoothed book at Sharpe 0.89, with 25.0% annual return vs 17.2% but a deeper drawdown. |
| What does look-ahead bias do? | Letting same-day news into the features **raises IC** (0.0103 → 0.0126) while **making MSE significantly worse** (DM = +2.53, p = 0.012). |
| Are the prediction intervals trustworthy? | **On average, yes**: raw TFT quantiles cover 77.8%, conformal (CQR) 79.5% and adaptive conformal (ACI) 79.8%, against an 80% target. **On event days** (volume spikes and news bursts, 12% of stock-days), standard ACI under-covers (77.9-78.7%). The event-conditional version restores **79.5-80.3%** with the same overall coverage. |
| Engineering | The C++ backtester matches the NumPy reference to 1e-15 and runs **34× faster**. ONNX output matches PyTorch to 3.6e-7. The API answers in **p50 2.2 ms / p99 4.4 ms** (keep-alive client; server-side mean 1.4 ms). Re-running the pipeline reproduces every metric exactly. |

![metrics](reports/figures/metrics.png)
![equity](reports/figures/equity.png)

## Novel contributions

**1. Headline novelty: stop counting recycled news.** The same story is re-reported for days, and stale copies are already priced in. Each headline is embedded with `all-MiniLM-L6-v2`, and its novelty is computed as follows:

`novelty(h) = 1 − max cos(e_h, e_g)` over the same ticker's headlines from the previous 5 days.

The score is causal: only strictly earlier dates are compared. Then:
* Sentiment is weighted by novelty (`nv_net`), and the number of fresh stories is counted (`nv_fresh`).
* 7.1% of headlines are near-repeats.

Code: [`sentiment/novelty.py`](src/quantnews/sentiment/novelty.py).

**2. Event-conditional (Mondrian) adaptive conformal intervals.** Average coverage hides failures on the days that matter.
* Stock-days are split into "attention events" and normal days. An event is a volume z-score ≥ 2 or at least 3 novelty-weighted headlines, both known at the close.
* Each group gets its own calibration quantile (Mondrian conformal) and its own ACI miscoverage state, so the long-run coverage guarantee holds *within* each group under distribution shift.

Code: [`eval/conformal.py`](src/quantnews/eval/conformal.py).

![novelty and event-conditional conformal](reports/figures/novelty_mondrian.png)

Both methods are unit-tested ([`tests/test_novelty.py`](tests/test_novelty.py)): causality of the novelty score, and group coverage on synthetic data.

## What was wrong with v1, and how v2 fixes it

| v1 problem | Evidence | v2 fix |
|---|---|---|
| Price-level R² of 0.97 | On the same v1 test windows, the naive "tomorrow = today" forecast scores a median R² of 0.985 and **beats the v1 model on 49 of 49 stocks** | Predict **next-day log returns**; report **R² against a zero forecast**, rank IC, hit rate |
| Cherry-picked results | The README showed the top 5 of 49 stocks. Across all 49, median R² was 0.085 and 24 were negative | Report every stock and every year |
| Corrupt prices | FNSPID files stitch unadjusted and adjusted prices together on 2020-07-06 (fake +92% jumps in GOOG and TSLA) | Re-sourced split-adjusted bars, enforced with **Pandera** checks |
| "3-feature" sentiment vector was really 1 feature | The v1 scorer stored only the top label's score; the other two classes were set to 0 | Full softmax probabilities |
| Look-ahead risk | 99.8% of news timestamps are midnight UTC, so the publish time is unknown | News dated D is used from the **next** trading day only; same-day use is kept as an ablation |
| Tree model on price levels | XGBoost cannot predict values outside its training range (NVDA test prices above $500 vs a $78 training maximum) | Stationary return features |

![v1 audit](reports/figures/v1_audit.png)

The v1 code and results were removed from the working tree. They remain in this repository's git history (commit `5ded93e`), which is where the audit figure reads them from.

## Data sources (all public, downloaded on demand)

No data is stored in git. Every input comes from an online source:

| Data | Source | How it is fetched |
|---|---|---|
| Daily OHLCV, split/dividend-adjusted | Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) | `prices` stage |
| News headlines (FNSPID, Dong et al., KDD 2024) | Hugging Face dataset [`Zihan1004/FNSPID`](https://huggingface.co/datasets/Zihan1004/FNSPID), file `Stock_news/nasdaq_exteral_data.csv` (23 GB) | `headlines` stage downloads it to `data/external/` if missing. To use an existing copy, set `QUANTNEWS_NEWS_CSV=/path/to/file.csv` |
| Base sentiment model | [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) | Hugging Face cache |
| LoRA training data | [`zeroshot/twitter-financial-news-sentiment`](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) | `lora` stage |
| Sentence embeddings for novelty | [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `novelty` stage |

Checks run against these sources:
* A fresh Yahoo download matched the cached prices (largest log-return difference 1.5e-6).
* A 15 MB slice of the online FNSPID file reproduced the cached headlines exactly.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps   # GPU torch: install from pytorch.org first
python scripts/build_backtester.py                     # compiles the C++ engine (zig on Windows, c++ elsewhere)
pytest -q                                              # 20 tests
dvc repro                                              # full pipeline from the online sources (see dvc.yaml)
```

`dvc repro` runs 10 stages: prices → headlines → lora → score / novelty → features → experiments → backtest / export → figures. `dvc.lock` records the content hash of every input and output, and unchanged stages are skipped. To run a single stage without DVC, use `python -m quantnews.pipeline <stage>`.

A full run needs about 25 GB of free disk (mostly the FNSPID download) and about 45 minutes on a laptop GPU (RTX 4050), including 35 minutes of walk-forward experiments.

Other entry points:

| | command |
|---|---|
| Orchestration UI | `dagster dev -f pipelines/definitions.py` |
| Experiment tracking | `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` |
| Forecast API | `uvicorn quantnews.serving.app:app --port 8080` (OpenAPI docs at `/docs`) |
| Monitoring stack | `docker compose -f deploy/monitoring/docker-compose.yml up --build` |
| Kubernetes | `kubectl apply -f deploy/k8s/` or `helm install qn deploy/helm/quantnews` |
| Dashboard + live tape | `python stream/market_stream.py` then `streamlit run dashboard/app.py` |
| Neo4j graph | `python graph/neo4j_load.py` (Neo4j 5 on bolt://localhost:7687) |
| Spark scoring | `spark-submit spark/score_headlines_spark.py --input ... --output ...` (workers use `PYSPARK_PYTHON` if set, otherwise the driver's interpreter) |

## Repository layout

```
configs/config.yaml            all parameters (universe, dates, CV, models, costs, conformal groups)
dvc.yaml, dvc.lock             reproducible pipeline definition + content hashes
src/quantnews/
  data/        prices.py (adjusted bars) · news.py (FNSPID download, Polars extraction, safe T+1 alignment) · validate.py (Pandera)
  sentiment/   lora.py (PEFT fine-tuning + held-out evaluation) · score.py (batch GPU scoring) · novelty.py (headline novelty)
  features/    build.py (causal features) · garch.py · regime.py (HMM forward filter) · graph.py (peer spillover)
  models/      tft.py (Temporal Fusion Transformer) · experiment.py (walk-forward, Optuna, MLflow, DM, conformal)
  eval/        cv.py (walk-forward + embargo) · metrics.py (R2_OS, IC, Diebold-Mariano) · conformal.py (CQR, ACI, Mondrian ACI)
  backtest/    cpp/backtester.cpp (pybind11) · engine.py (+ NumPy reference) · report.py (strategies, bootstrap)
  monitoring/  drift.py (PSI)
  serving/     export.py (ONNX + parity check) · app.py (ONNX Runtime API + Prometheus metrics)
  pipeline.py  stage runner (CLI)
pipelines/definitions.py       Dagster assets, lineage, nightly schedule
spark/score_headlines_spark.py distributed FinBERT scoring (Spark mapPartitions)
graph/                         Neo4j loader + Cypher analyses
stream/market_stream.py        WebSocket market feed (offline replay or Finnhub live)
dashboard/app.py               Streamlit research dashboard + live tape
deploy/                        Dockerfile, Kubernetes manifests, Helm chart, Prometheus + Grafana
tests/                         leakage, novelty, Mondrian coverage, conformal, DM test, C++/NumPy parity
reports/                       result summaries (JSON) and figures; predictions are regenerated, not stored
```

## Method notes

* **Validation:** expanding-window walk-forward CV. Each test year is preceded by one validation year, and 5 trading days are dropped (embargo) between training, validation and test. Hyper-parameters are tuned with Optuna on the first fold's validation block only, using price-only features so tuning cannot favour sentiment.
* **Statistics:** Diebold-Mariano tests use per-day averaged losses, Newey-West variance and the Harvey-Leybourne-Newbold correction. Sharpe confidence intervals use a stationary block bootstrap.
* **Leakage guards with unit tests:**
  * The HMM uses a hand-written *forward* filter. `hmmlearn.predict_proba` smooths with future data.
  * GARCH parameters are fitted on training data only, then run forward through the series.
  * The company graph is rebuilt in each fold from training-window correlations.
  * Headline novelty compares only strictly earlier dates.
* **Backtests:** weights are set at the close of day t and earn the return from t to t+1. Turnover accounts for weight drift, and costs are 5 bp plus 2 bp slippage per unit of turnover. The smoothing half-life of each signal is chosen on validation blocks.

## Limitations

* The news covers 49 large caps and is noisy: FNSPID tags Anglo American (LSE: AAL) mining news as American Airlines.
* Publish times are missing, so the conservative T+1 alignment may discard genuine same-day signal.
* Many specifications were tested (18). The best IC t-statistics (≈ 2.6) do not survive a Bonferroni correction. The novelty result rests on one feature set and one seed (p = 0.07).
* The event group used for conditional conformal mixes two kinds of day. Volume-spike days still under-cover (XGBoost 72.8% → 74.6%). Thresholds are conventional (2σ volume, 3 stories) and were not tuned. A finer partition, chosen on validation data, is the next step.
* The price data comes from Yahoo Finance. It is free and survivorship-biased: the universe was chosen in hindsight.
* The Kubernetes manifests and Helm chart are linted in CI but were not deployed to a live cluster. The Docker image and the Prometheus/Grafana compose stack were written but not built locally. The serving API was run and load-tested directly with uvicorn.
* The Spark scorer was run in local mode on a 200-headline sample, where its labels matched the GPU path 100%. The full corpus was scored on a single GPU.
* The Neo4j loader and Cypher queries need a running Neo4j instance. The graph features used by the models are computed in pandas.
