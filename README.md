# News-Aware Quant Research Platform

Does financial news sentiment help forecast next-day stock returns once look-ahead bias, transaction costs and statistical significance are handled properly?

This is **version 2** of the project. Version 1 used FinBERT + XGBoost to predict closing *prices* and reported R² = 0.97. An audit found that this number was misleading (details below). Version 2 rebuilds the work as a leakage-safe research pipeline with production serving and monitoring:

* **Sentiment:** LoRA fine-tuning of FinBERT (PEFT).
* **Forecasting:** a Temporal Fusion Transformer with conformal prediction intervals.
* **Volatility and regimes:** GARCH volatility and Hidden Markov Model regimes.
* **Peer effects:** a company graph (Neo4j).
* **Evaluation:** walk-forward validation and Diebold-Mariano tests.
* **Backtesting:** a C++ backtester exposed to Python with pybind11.
* **Orchestration and tracking:** Dagster and MLflow.
* **Serving:** ONNX Runtime, Kubernetes, and Prometheus/Grafana.

![architecture](reports/figures/architecture.png)

## Headline results (8 out-of-sample test years, 2016-2023, 49 stocks, 98,490 stock-days)

| Question | Answer |
|---|---|
| Does LoRA improve FinBERT on unseen financial headlines? | **Yes.** Macro-F1 rises from **0.660 to 0.832** on a held-out test set. Only **0.27%** of the parameters are trained, in **47 s** on a laptop GPU. |
| Can any model beat a *zero* return forecast on MSE? | **No.** Out-of-sample R² is between -0.15% and -2.0% for every model, and no Diebold-Mariano test is significant. Daily returns are close to unpredictable. |
| Does sentiment add ranking information? | **A little.** Rank IC rises from 0.004-0.007 (price features only) to 0.010-0.013 (with sentiment), t ≈ 2-2.6. This does not survive a multiple-testing correction. |
| Does it make money? | **Before costs, partly.** Long-short gross Sharpe rises from 0.20 to 0.78-0.84 with sentiment. **After 7 bp costs, no strategy beats equal-weight buy-and-hold** (Sharpe 0.92). The best result is a long-only smoothed book at Sharpe 0.86 with 21.8% annual return vs 17.2%, but with a deeper drawdown. |
| What does look-ahead bias do? | Letting same-day news into the features **raises IC** (0.0103 to 0.0126) while **making MSE significantly worse** (DM = +2.53, p = 0.012). It looks better on one metric and is worse on another. |
| Are the prediction intervals trustworthy? | **Yes.** Raw TFT quantiles cover 77.8-78.6%. Conformal intervals (CQR) cover 79.5-79.8%, and adaptive conformal (ACI) 79.8-80.3%, against an 80% target. |
| Engineering | The C++ backtester matches the NumPy reference to 1e-15 and runs **34× faster**. ONNX output matches PyTorch to 3.6e-7. The serving API answers in **p50 1.7 ms / p99 3.3 ms**. |

![metrics](reports/figures/metrics.png)
![equity](reports/figures/equity.png)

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

## Repository layout

```
configs/config.yaml            all parameters (universe, dates, CV, models, costs)
src/quantnews/
  data/        prices.py (adjusted bars) · news.py (Polars extraction, safe T+1 alignment, decay) · validate.py (Pandera)
  sentiment/   lora.py (PEFT fine-tuning + held-out evaluation) · score.py (batch GPU scoring)
  features/    build.py (causal features) · garch.py · regime.py (HMM forward filter) · graph.py (peer spillover)
  models/      tft.py (Temporal Fusion Transformer) · experiment.py (walk-forward, Optuna, MLflow, DM, conformal)
  eval/        cv.py (walk-forward + embargo) · metrics.py (R2_OS, IC, Diebold-Mariano) · conformal.py (CQR, ACI)
  backtest/    cpp/backtester.cpp (pybind11) · engine.py (+ NumPy reference) · report.py (strategies, bootstrap)
  monitoring/  drift.py (PSI, KS)
  serving/     export.py (ONNX + parity check) · app.py (ONNX Runtime API + Prometheus metrics)
  pipeline.py  stage runner (CLI)
pipelines/definitions.py       Dagster assets, lineage, nightly schedule
spark/score_headlines_spark.py distributed FinBERT scoring (Spark mapPartitions)
graph/                         Neo4j loader + Cypher analyses
stream/market_stream.py        WebSocket market feed (offline replay or Finnhub live)
dashboard/app.py               Streamlit research dashboard + live tape
deploy/                        Dockerfile, Kubernetes manifests, Helm chart, Prometheus + Grafana
tests/                         leakage, conformal, DM test, C++/NumPy parity
docs/Interview_Defense_Guide.pdf  full technical write-up + interview Q&A
```

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt && pip install -e . --no-deps
python scripts/build_backtester.py                     # compiles the C++ engine (zig on Windows, c++ elsewhere)
pytest -q                                              # 17 tests
python -m quantnews.pipeline all                       # prices -> headlines -> lora -> score -> features -> experiments -> backtest -> export
python scripts/make_figures.py && python scripts/make_defense_pdf.py
```

The FNSPID news dump (`nasdaq_external_data.csv`, from the [FNSPID repository](https://github.com/Zdong104/FNSPID_Financial_News_Dataset)) must be filtered to the 50-name universe first. Its path is set in `configs/config.yaml`. Processed datasets are versioned with **DVC** (`*.dvc` files).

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
| Spark scoring | `spark-submit spark/score_headlines_spark.py --input ... --output ...` |

## Method notes

* **Validation:** expanding-window walk-forward CV. Each test year is preceded by one validation year, and 5 trading days are dropped (embargo) between training, validation and test. Hyper-parameters are tuned with Optuna on the first fold's validation block only, using price-only features so tuning cannot favour sentiment.
* **Statistics:** Diebold-Mariano tests use per-day averaged losses, Newey-West variance and the Harvey-Leybourne-Newbold correction. Sharpe confidence intervals use a stationary block bootstrap.
* **Leakage guards with unit tests:**
  * The HMM uses a hand-written *forward* filter. `hmmlearn.predict_proba` smooths with future data.
  * GARCH parameters are fitted on training data only, then run forward through the series.
  * The company graph is rebuilt in each fold from training-window correlations.
* **Backtests:** weights are set at the close of day t and earn the return from t to t+1. Turnover accounts for weight drift, and costs are 5 bp plus 2 bp slippage per unit of turnover. The smoothing half-life of each signal is chosen on validation blocks.

## Limitations

* The news covers 49 large caps and is noisy: FNSPID tags Anglo American (LSE: AAL) mining news as American Airlines.
* Publish times are missing, so the conservative T+1 alignment may discard genuine same-day signal.
* Many specifications were tested. The best IC t-statistics (≈ 2.6) do not survive a Bonferroni correction across 15 specifications.
* The price data comes from Yahoo Finance. It is free and survivorship-biased: the universe was chosen in hindsight.
* The Kubernetes manifests and Helm chart are linted in CI but were not deployed to a live cluster during development. The Docker image and the Prometheus/Grafana compose stack were written but not built locally. The serving API itself was run and load-tested directly with uvicorn.
* The Spark scorer was smoke-tested on a 200-headline sample, where its labels matched the GPU path 100%. The full corpus was scored on a single GPU.
* The Neo4j loader and Cypher queries need a running Neo4j instance. The graph features used by the models are computed in pandas.
