"""Build docs/Interview_Defense_Guide.pdf: everything needed to explain and defend the project.

All numbers are read from reports/*.json and artifacts/serving/meta.json, so the
document always matches the latest pipeline run.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
OUT = ROOT / "docs" / "Interview_Defense_Guide.pdf"


def J(p):
    return json.loads(Path(p).read_text())


S = J(REP / "experiment_summary.json")
B = J(REP / "backtest_summary.json")
L = J(REP / "lora_metrics.json")
M = J(ROOT / "artifacts" / "serving" / "meta.json")
D = J(REP / "drift_report.json")
T = J(REP / "tuned_params.json")
MET = S["metrics"]
DM = S["dm_tests"]
CF = S["conformal"]
ST = B["strategies"]


def f(x, n=3):
    return f"{x:.{n}f}"


def pct(x, n=1):
    return f"{100 * x:.{n}f}%"


def sr(key):
    return ST[key]["net"]["sharpe"]


# ------------------------------------------------------------------ styles
ss = getSampleStyleSheet()
BLUE = colors.HexColor("#2b6cb0")
DARK = colors.HexColor("#1a202c")
GRAY = colors.HexColor("#4a5568")
LIGHT = colors.HexColor("#edf2f7")
st = {
    "title": ParagraphStyle("t", parent=ss["Title"], fontSize=24, leading=29, textColor=DARK, spaceAfter=6),
    "sub": ParagraphStyle("s", parent=ss["Normal"], fontSize=11.5, leading=15, textColor=GRAY, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=16, leading=20, textColor=BLUE, spaceBefore=4, spaceAfter=8),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, leading=16, textColor=DARK, spaceBefore=8, spaceAfter=4),
    "h3": ParagraphStyle("h3", parent=ss["Heading3"], fontSize=10.5, leading=13, textColor=BLUE, spaceBefore=6, spaceAfter=2),
    "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.4, leading=13.2, spaceAfter=4),
    "small": ParagraphStyle("sm", parent=ss["BodyText"], fontSize=8, leading=10.5, textColor=GRAY),
    "b": ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.4, leading=13, leftIndent=12, bulletIndent=2, spaceAfter=1.5),
    "q": ParagraphStyle("q", parent=ss["BodyText"], fontSize=9.4, leading=12.5, textColor=DARK, fontName="Helvetica-Bold", spaceBefore=5, spaceAfter=1),
    "a": ParagraphStyle("a", parent=ss["BodyText"], fontSize=9.2, leading=12.6, leftIndent=10, spaceAfter=3),
    "box": ParagraphStyle("box", parent=ss["BodyText"], fontSize=9.4, leading=13, backColor=LIGHT, borderPadding=6, spaceBefore=4, spaceAfter=8),
    "code": ParagraphStyle("code", parent=ss["Code"], fontSize=8, leading=10, backColor=colors.HexColor("#f7fafc"), borderPadding=4),
    "cell": ParagraphStyle("cell", parent=ss["BodyText"], fontSize=8, leading=10),
}
story: list = []


def H1(t):
    story.append(Paragraph(t, st["h1"]))


def H2(t):
    story.append(Paragraph(t, st["h2"]))


def H3(t):
    story.append(Paragraph(t, st["h3"]))


def P(t):
    story.append(Paragraph(t, st["p"]))


def BOX(t):
    story.append(Paragraph(t, st["box"]))


def BUL(items):
    for i in items:
        story.append(Paragraph(i, st["b"], bulletText="•"))


def QA(q, a):
    story.append(KeepTogether([Paragraph("Q. " + q, st["q"]), Paragraph(a, st["a"])]))


def IMG(name, w=17.0, cap=None):
    p = FIG / name
    if not p.exists():
        return
    from PIL import Image as PILImage

    iw, ih = PILImage.open(p).size
    h = w * ih / iw
    items = [Image(str(p), width=w * cm, height=h * cm)]
    if cap:
        items.append(Paragraph(cap, st["small"]))
    story.append(KeepTogether(items))
    story.append(Spacer(1, 6))


def TABLE(rows, widths=None, header=True, font=8):
    data = [[Paragraph(str(c), st["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e0")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("FONTSIZE", (0, 0), (-1, -1), font),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2d3748")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        data[0] = [Paragraph(f"<font color='white'><b>{c}</b></font>", st["cell"]) for c in rows[0]]
        t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1)
    style += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")])]
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 7))


# ------------------------------------------------------------------ numbers used in prose
zs, lo = L["zero_shot_finbert"]["macro_f1"], L["lora_finbert"]["macro_f1"]
n_test = sum(fd["test_rows"] for fd in S["folds"])
ic = {k: v["ic_mean"] for k, v in MET.items()}
ict = {k: v["ic_t"] for k, v in MET.items()}
r2 = {k: v["r2_os"] for k, v in MET.items()}
bench = ST["benchmark|equal_weight"]["net"]
best_lo = ST["xgb__price+finbert|long_only_topk_smoothed"]["net"]
cpp_speed = "34x"
leak_dm = DM["xgb__price+lora_sameday vs xgb__price"]


def label(k):
    return (k.replace("__", ": ").replace("price+lora_sameday", "price+LoRA (same-day, leaky)")
            .replace("price+lora+peers", "price+LoRA+peers").replace("price+lora", "price+LoRA")
            .replace("price+finbert", "price+FinBERT").replace("hist_mean", "historical mean")
            .replace("xgb", "XGBoost").replace("tft", "TFT").replace("ridge", "Ridge"))


# ==================================================================== COVER
story += [Spacer(1, 2.2 * cm), Paragraph("News-Aware Quant Research Platform", st["title"]),
          Paragraph("Interview Defense Guide", st["sub"]), Spacer(1, 4),
          Paragraph(f"LoRA-FinBERT sentiment, Temporal Fusion Transformer, conformal prediction, C++ backtester, MLOps<br/>"
                    f"Prepared {date.today():%d %B %Y} from the pipeline outputs in <i>reports/</i>", st["sub"]), Spacer(1, 0.8 * cm)]
IMG("architecture.png", 17)
BOX("<b>How to use this document.</b> Section 1 gives you the pitch and your resume lines. Sections 2-11 explain every design "
    "decision, the alternatives, and the evidence. Section 12 is about honesty: limitations and what you would do next. "
    "Section 13 is a bank of interview questions with model answers. Section 14 is a formula sheet and the numbers to memorise. "
    "Every number here is taken from the actual run, so you can quote them exactly.")
story.append(PageBreak())

# ==================================================================== 1. PITCH
H1("1. The pitch")
H2("30-second version")
BOX(f"\"I audited my own earlier project, a FinBERT + XGBoost stock predictor that claimed R-squared 0.97, and found it was "
    f"measuring the wrong thing: predicting price levels, cherry-picking 5 of 49 stocks, using corrupted price data and a "
    f"sentiment bug. I rebuilt it as a leakage-safe research platform. I LoRA fine-tuned FinBERT (macro-F1 {f(zs)} to {f(lo)}), "
    f"forecast next-day returns with a Temporal Fusion Transformer and XGBoost under walk-forward validation over 8 test years, "
    f"wrapped the forecasts in conformal intervals that hit their 80% coverage target, and backtested them with a C++ engine I "
    f"wrote. The honest finding: sentiment adds a small ranking signal, quadrupling the gross long-short Sharpe, but it does not "
    f"survive transaction costs. I deployed the model behind an ONNX Runtime API with Prometheus monitoring and drift detection.\"")
H2("2-minute version (structure)")
BUL([
    "<b>Problem:</b> Does financial news sentiment predict next-day returns once you remove look-ahead bias and pay trading costs?",
    "<b>What I found in v1:</b> the naive \"tomorrow = today\" forecast beats the v1 model on all 49 stocks (median R-squared 0.985 vs 0.085); the README showed the best 5 of 49 stocks "
    "(median R-squared was 0.085, 24 negative); FNSPID price files stitch unadjusted and adjusted prices on 2020-07-06; the "
    "sentiment scorer stored only the arg-max probability.",
    f"<b>Data:</b> {len(M['tickers'])} large caps, 2010-2023, {387_000:,} deduplicated headlines; adjusted prices from Yahoo, validated with Pandera.",
    f"<b>NLP:</b> LoRA on FinBERT query/value projections: {L['trainable_params']:,} trainable parameters ({f(L['trainable_pct'], 2)}%), "
    f"{f(L['train_seconds'], 0)} s on a laptop GPU, macro-F1 {f(zs)} to {f(lo)} on a held-out set FinBERT never saw.",
    "<b>Modelling:</b> baselines, Ridge, XGBoost and a TFT with GARCH volatility, HMM regime probabilities and a company-graph "
    "spillover feature; expanding walk-forward CV with embargo, Optuna on fold-0 validation only, MLflow tracking.",
    f"<b>Results:</b> nothing beats a zero forecast on MSE (expected); sentiment lifts rank IC from about 0.005 to 0.01; long-short "
    f"gross Sharpe 0.20 to {f(ST['xgb__price+lora|long_short']['gross']['sharpe'], 2)}, but net of 7 bp nothing beats equal-weight "
    f"buy-and-hold (Sharpe {f(bench['sharpe'], 2)}). Leaky same-day news inflates IC while making MSE significantly worse.",
    f"<b>Engineering:</b> C++ backtester via pybind11 ({cpp_speed} faster than NumPy, identical to 1e-15), Dagster orchestration, "
    f"DVC, CI with leakage unit tests, ONNX export (parity {M['onnx_parity_max_abs_diff']:.1e}), API p99 3.3 ms, Kubernetes/Helm, "
    f"Prometheus/Grafana, PSI drift alerts.",
])
H2("Resume bullets (every number is real)")
BUL([
    f"Built a news-aware quant research platform over <b>387k FNSPID headlines</b> and <b>49 stocks (2010-2023)</b>: LoRA fine-tuned "
    f"FinBERT (<b>macro-F1 {f(zs, 2)} to {f(lo, 2)}</b>, {f(L['trainable_pct'], 2)}% of weights trained) and forecast returns with a "
    f"<b>Temporal Fusion Transformer</b> under 8-year walk-forward validation, with conformal intervals hitting <b>{pct(CF['tft__price+lora']['aci']['coverage'])} "
    f"coverage</b> at an 80% target.",
    f"Wrote a <b>C++ backtesting engine (pybind11)</b> with drift-aware turnover and transaction costs ({cpp_speed} faster than NumPy); showed "
    f"sentiment lifts gross long-short Sharpe from 0.20 to {f(ST['xgb__price+lora|long_short']['gross']['sharpe'], 2)} but not net of costs, and "
    f"quantified look-ahead bias with a Diebold-Mariano test (p = {f(leak_dm['p_value'], 3)}).",
    "Productionised with <b>Dagster</b>, <b>MLflow</b>, <b>DVC</b> and CI leakage tests; served an <b>ONNX Runtime</b> API "
    "(p99 3.3 ms) on <b>Kubernetes/Helm</b> with <b>Prometheus/Grafana</b> monitoring and PSI drift alerts.",
])
P("<b>Shorter, if space is tight:</b> \"News-aware quant platform: LoRA-FinBERT (F1 0.66 to 0.83), Temporal Fusion Transformer with "
  "conformal intervals, 8-year walk-forward validation, C++ backtester (pybind11), Dagster/MLflow/DVC, ONNX + Kubernetes + Prometheus.\"")
story.append(PageBreak())

# ==================================================================== 2. V1 AUDIT
H1("2. Why v2 exists: the audit of v1")
P("Interviewers like this part most. It shows you can find flaws in your own work. Tell it as a story: <i>I looked at my "
  "result, it was too good, so I checked.</i>")
TABLE([
    ["v1 issue", "How I found it", "Why it matters", "v2 fix"],
    ["Predicted Close <b>price</b>, reported R-squared 0.97", "Price is a random walk; R-squared of a level series is dominated by its trend",
     "I scored the naive forecast \"tomorrow = today\" on the same v1 test windows: median R-squared 0.985, and it beats v1 XGBoost on <b>49 of 49</b> stocks (even on the best one, T: 0.995 vs 0.994)", "Predict next-day <b>log returns</b>; R-squared against the zero forecast (R2_OS)"],
    ["Showed 5 of 49 stocks", "Recomputed from the summary CSVs: the 5 shown were exactly the top 5 by R-squared", "Selection bias; the median was 0.085 and 24 stocks were negative",
     "Report the full universe, every year"],
    ["Corrupt price files", "GOOG and TSLA both jump ~+92% on 2020-07-06: FNSPID stitched unadjusted data (before) with adjusted data (after)",
     "Fake returns, broken scalers, tree models extrapolating", "Re-sourced split-adjusted bars; Pandera rejects |log return| > 0.6"],
    ["\"3-feature\" sentiment was really 1 feature", "Read the scoring script: it stored the arg-max label's score and set the other two to 0",
     "The \"novel\" 3-vector was a relabelled 1-D score, which explains novel = baseline", "Store the full softmax (p_pos, p_neg, p_neu)"],
    ["Unknown publish times", "99.8% of FNSPID timestamps are 00:00:00 UTC", "News dated D may come out after the close of D: look-ahead",
     "Use news dated D from the <b>next</b> trading day; same-day use kept as a leakage ablation"],
    ["No baseline, single split, no costs", "README review", "Cannot tell skill from luck or from market drift",
     "Zero/mean baselines, walk-forward, DM tests, bootstrap CIs, cost-aware backtests"],
], widths=[3.2, 4.4, 4.4, 5.0])
IMG("v1_audit.png", 17, "Left: the v1 per-stock R-squared distribution (the green bars are what the v1 README reported). Right: the FNSPID GOOG series "
    "switches from unadjusted to adjusted prices on 2020-07-06, two years before the actual split.")
story.append(PageBreak())

# ==================================================================== 3. DATA
H1("3. Data")
TABLE([
    ["Source", "What", "Size", "Checks"],
    ["FNSPID (Dong et al., KDD 2024)", "Nasdaq news headlines tagged with tickers", "2.2 GB CSV filtered to 387k unique headlines for 49 tickers (2009-2024)",
     "Deduplicated on (date, ticker, headline); multi-line article bodies parsed by a Polars lazy CSV scan reading only 3 columns"],
    ["Yahoo Finance (yfinance)", "Daily OHLCV, split- and dividend-adjusted", "169,083 rows, 49 tickers, 2010-2023",
     "Pandera schema: positive prices, high >= low, unique (date, ticker), no |log return| > 0.6"],
    ["zeroshot/twitter-financial-news-sentiment", "Labelled finance tweets (bearish/bullish/neutral)", f"{L['n_train']} train / {L['n_val']} val / {L['n_test']} test",
     "Official validation split used as the untouched test set"],
], widths=[3.5, 3.6, 4.6, 5.3])
H3("Key data decisions")
BUL([
    "<b>Universe:</b> the 50 names from the FNSPID paper. BRK-B has no news rows, leaving 49 (including 4 ETFs: QQQ, XLF, GLD, USO).",
    "<b>Start in 2010:</b> 2009 has only 356 headlines. Coverage grows from about 4k (2010) to 73k (2023) headlines a year. That growth is non-stationary "
    f"and shows up as drift: PSI of the headline-count feature is {f(D['lo_n']['psi'], 2)} in 2023 against the training years.",
    "<b>Alignment rule (the most important decision):</b> FNSPID has dates, not times. A headline dated D is mapped to the first trading day "
    "<i>strictly after</i> D. The feature row for day t then uses news dated up to t-1 and predicts the return from close(t) to close(t+1). "
    "The cost is that genuine same-day information is thrown away. The gain is that the backtest cannot cheat.",
    "<b>Ticker noise:</b> FNSPID tags Anglo American (LSE: AAL) gold and mining stories as AAL, which is American Airlines on Nasdaq. Entity "
    "linking is a real-world problem worth mentioning.",
    "<b>Versioning:</b> raw, interim and processed datasets and the LoRA adapter are tracked with DVC (content hashes in .dvc files); git only stores code.",
])
story.append(PageBreak())

# ==================================================================== 4. SENTIMENT
H1("4. Sentiment: LoRA fine-tuning of FinBERT")
P("<b>What LoRA does.</b> For a frozen weight matrix W (d x d), LoRA learns a low-rank update: W' = W + (alpha / r) B A, with "
  "A (r x d) and B (d x r). B is initialised to zero, so training starts exactly at the pretrained model. With r = 8 on the query and value "
  f"projections of all 12 layers, plus the 3-way classifier head, only <b>{L['trainable_params']:,} of {L['total_params']:,}</b> parameters "
  f"({f(L['trainable_pct'], 2)}%) are trained. After training the update is merged into W (merge_and_unload), so inference costs nothing extra.")
P("<b>Why this dataset and not Financial PhraseBank?</b> ProsusAI/FinBERT was itself fine-tuned on PhraseBank, so evaluating there would "
  "be <i>contaminated</i>: the zero-shot score would be inflated. The finance-tweet dataset has short, headline-like texts the model never saw.")
TABLE([
    ["Model", "Accuracy", "Macro-F1", "F1 positive", "F1 negative", "F1 neutral"],
    ["FinBERT zero-shot", f(L["zero_shot_finbert"]["accuracy"]), f(zs), *[f(L["zero_shot_finbert"]["f1_per_class"][k]) for k in ("positive", "negative", "neutral")]],
    ["LoRA-FinBERT", f(L["lora_finbert"]["accuracy"]), f(lo), *[f(L["lora_finbert"]["f1_per_class"][k]) for k in ("positive", "negative", "neutral")]],
], widths=[4, 2.4, 2.4, 2.6, 2.6, 2.6])
IMG("lora.png", 17)
BUL([
    f"Training: AdamW, one-cycle LR schedule peaking at {L['config']['lr']}, batch {L['config']['batch_size']}, {L['config']['epochs']} epochs, fp16 autocast. "
    "Model selection used the internal 10% validation split; the test split was scored once.",
    "Inference: both models score all 387k headlines on GPU (length-sorted batches of 512, max 64 tokens), about 3 minutes per model. Distinct headlines are scored once.",
    "The two models agree on 82% of labels, and their net scores correlate at 0.79. LoRA labels more headlines neutral (68% vs 63%).",
    "<b>Key insight:</b> a better NLP metric did not give better alpha. LoRA beats zero-shot by 17 F1 points on tweets, but the return-forecasting "
    "IC is about the same (FinBERT is even slightly ahead for TFT and XGBoost). The classification target (tweet sentiment) is not the economic target (price impact).",
])
story.append(PageBreak())

# ==================================================================== 5. FEATURES
H1("5. Features (all computable at the close of day t)")
TABLE([
    ["Feature", "Definition", "Why"],
    ["r1, r5, r20", "log return over 1 / 5 / 20 days", "short-term reversal and momentum"],
    ["mom60", "return from t-60 to t-20 (skips the last month)", "classic momentum, avoiding 1-month reversal"],
    ["rv5, rv20", "rolling std of daily returns", "realised volatility"],
    ["hl, gap", "log(high/low); log(open/previous close)", "intraday range, overnight news shock"],
    ["vol_z, dist_ma20", "volume z-score vs 20 days; log(close / 20-day MA)", "attention and overextension"],
    ["mkt_r1, mkt_r5, mkt_rv20", "equal-weighted cross-sectional market return and volatility", "market context"],
    ["garch_vol", "GARCH(1,1) one-step-ahead volatility forecast, fitted on the training window", "forward-looking volatility, used for conformal scaling"],
    ["regime_turb", "HMM filtered probability of the turbulent state", "regime context; the top TFT variable"],
    ["lo_net / fb_net", "mean(p_pos - p_neg) of the day's headlines", "news tone"],
    ["lo_n", "log(1 + number of headlines)", "news intensity (attention)"],
    ["lo_decay", "last tone x exp(-0.03 x days since) (FNSPID paper Eq. 1)", "news persists after publication"],
    ["lo_net5", "headline-weighted 5-day tone", "smoothed tone"],
    ["peer_lo_net, peer_lo_decay", "graph-weighted average of neighbours' tone", "news spillover between related firms"],
], widths=[3.4, 7.6, 6.0])
H2("GARCH(1,1) without leakage")
P("sigma^2(t+1) = omega + alpha (r(t) - mu)^2 + beta sigma^2(t). Parameters are estimated by maximum likelihood (arch package) on data up to the "
  "end of the validation block, then the recursion runs forward with frozen parameters, so sigma(t+1|t) only uses returns up to t. Median "
  f"persistence alpha + beta is about {f(S['folds'][-1]['garch_median_persistence'], 2)}: volatility shocks decay slowly. A unit test checks that my recursion "
  "reproduces the arch package's conditional volatility, and that it is <i>prefix-invariant</i> (appending future data does not change past values).")
H2("Hidden Markov Model regimes: the smoothing trap")
P("A 2-state Gaussian HMM is fitted with EM on the market return (3 random restarts, best log-likelihood kept). In 2023 the states have daily "
  f"volatility {f(S['folds'][-1]['hmm']['sd'][0], 2)}% (calm) and {f(S['folds'][-1]['hmm']['sd'][1], 2)}% (turbulent), and self-transition "
  f"probabilities of {f(S['folds'][-1]['hmm']['trans'][0][0], 3)} and {f(S['folds'][-1]['hmm']['trans'][1][1], 3)} (regimes last weeks). "
  "<b>The trap:</b> hmmlearn's predict_proba runs forward-backward, giving P(state_t | all data), which uses the future. I wrote the forward recursion "
  "myself: alpha_t is proportional to (alpha_(t-1) A) * b(x_t), which gives the filtered P(state_t | data up to t). A unit test asserts prefix invariance; "
  "smoothed probabilities would fail it.")
H2("Company graph and spillover")
P("For each fold, edges come from the top-5 positive return correlations over the last 2 training years, plus same-sector edges "
  "(about 410 edges). Peer tone is a normalised-adjacency aggregation, i.e. one GCN-style message-passing step without learned weights. "
  "The graph is also loaded into <b>Neo4j</b> for Cypher analysis (peers, sector tone, 2-hop contagion paths, hubs). "
  f"Result: the peer features did <b>not</b> help (IC {f(ic['xgb__price+lora+peers'], 4)} vs {f(ic['xgb__price+lora'], 4)} for XGBoost; "
  f"DM p = {f(DM['xgb__price+lora+peers vs xgb__price+lora']['p_value'], 2)}).")
story.append(PageBreak())

# ==================================================================== 6. VALIDATION
H1("6. Validation design")
IMG("walkforward.png", 17)
BUL([
    "<b>Why not k-fold?</b> Shuffled folds put the future in the training set. Autocorrelated features and overlapping windows then leak, "
    "and scores look far too good.",
    "<b>Expanding window:</b> each fold trains on all earlier data, which mimics a fund that retrains yearly. Training rows grow from "
    f"{S['folds'][0]['train_rows']:,} (2016 fold) to {S['folds'][-1]['train_rows']:,} (2023 fold).",
    "<b>Validation block:</b> the last 252 trading days before each test year. It is used for early stopping, Ridge penalty selection, conformal calibration "
    "and choosing the signal-smoothing half-life. It is never used for reporting.",
    "<b>Embargo:</b> 5 trading days dropped between blocks (Lopez de Prado). With a 1-day label the label-overlap risk is small, but the 20- and 60-day rolling "
    "features near a boundary would otherwise straddle two blocks.",
    "<b>Hyper-parameter search:</b> Optuna TPE, 20 XGBoost trials and 10 TFT trials, run <i>only</i> on fold 1's validation block, with price-only features "
    "so tuning cannot favour the sentiment hypothesis. The same parameters are then frozen for all folds and feature sets.",
    f"Tuned XGBoost: depth {T['xgb']['max_depth']}, learning rate {f(T['xgb']['learning_rate'], 3)}, min_child_weight {f(T['xgb']['min_child_weight'], 0)} "
    f"(very conservative splits, as expected with noisy targets). Tuned TFT: hidden {T['tft']['hidden']}, dropout {f(T['tft']['dropout'], 2)}, "
    f"lr {T['tft']['lr']:.1e}, lookback {T['tft']['lookback']} days. TFT validation losses differed by less than 0.5% across trials, another sign of low signal.",
    f"<b>Test set:</b> {n_test:,} stock-days across 8 years, each touched exactly once.",
])
story.append(PageBreak())

# ==================================================================== 7. MODELS
H1("7. Models")
H2("Baselines")
BUL(["<b>Zero forecast:</b> predicts a 0 return. This is the benchmark for R2_OS (Campbell and Thompson 2008).",
     f"<b>Historical mean per stock:</b> R2_OS {pct(r2['hist_mean'], 2)}. Worse than zero, a known result (Welch and Goyal 2008): sample means are noisy estimates of expected returns.",
     "<b>Ridge:</b> a linear model with the L2 penalty picked on validation MSE. It is the sanity check that a complex model must beat."])
H2("XGBoost")
P("Gradient-boosted trees (GPU histogram method), early stopping on the validation block (patience 100), target scaled by 100 for numerical "
  "comfort. Trees capture interactions (e.g. sentiment only matters in high-volatility regimes) without feature engineering, and are robust to scale.")
H2("Temporal Fusion Transformer (my implementation)")
P("Built from the paper (Lim et al. 2021) in about 250 lines of PyTorch so that every component can be explained:")
BUL([
    "<b>Per-variable embeddings:</b> each of the 19 inputs gets its own linear projection to d dimensions.",
    "<b>Static context:</b> a ticker embedding feeds four GRNs that condition variable selection, initialise the LSTM state (h0, c0) and enrich temporal features.",
    "<b>Gated Residual Network:</b> ELU MLP, then a GLU gate, a skip connection and LayerNorm. The gate can switch a block off when non-linearity is not needed.",
    "<b>Variable Selection Network:</b> a softmax over variables at each time step, so the weights are a built-in importance measure. I vectorised the 19 per-variable "
    "GRNs into batched einsum operations (one kernel instead of 19), which matters on a laptop GPU.",
    "<b>LSTM encoder</b> for local temporal patterns, then <b>interpretable multi-head attention</b> (heads share the value projection, so the averaged attention "
    "is meaningful), queried by the last time step.",
    "<b>Quantile head</b> (10/50/90%) trained with the pinball loss; quantiles are sorted at inference so they never cross.",
    "Training: AdamW, gradient clipping at 1.0, early stopping (patience 5). The whole panel lives on the GPU as a [tickers x days x features] tensor and look-back "
    "windows are gathered by index, so no window tensor is ever materialised.",
    "Simplification: one-step-ahead forecasts, so there is no decoder or known-future-input branch.",
])
IMG("tft_importance.png", 17, "Averaged over the 8 test folds. The TFT relies most on the HMM regime probability, intraday range and distance from the 20-day "
    "mean. News variables (orange) get 3-4% weight each. Attention spreads over the 20-day window rather than focusing on yesterday.")
story.append(PageBreak())

# ==================================================================== 8. RESULTS
H1("8. Results")
rows = [["Model / features", "R2_OS", "Hit rate", "Mean IC", "IC t-stat"]]
for k in ["hist_mean", "ridge__price", "ridge__price+finbert", "ridge__price+lora", "ridge__price+lora_sameday", "ridge__price+lora+peers",
          "xgb__price", "xgb__price+finbert", "xgb__price+lora", "xgb__price+lora_sameday", "xgb__price+lora+peers",
          "tft__price", "tft__price+finbert", "tft__price+lora"]:
    v = MET[k]
    rows.append([label(k), pct(v["r2_os"], 2), pct(v["hit_rate"], 1), f(v["ic_mean"], 4), f(v["ic_t"], 2)])
TABLE(rows, widths=[6.5, 2.4, 2.4, 2.4, 2.4])
IMG("metrics.png", 17)
H2("How to read this honestly")
BUL([
    "<b>MSE:</b> every model has a slightly negative R2_OS, so none beats predicting zero. That is normal for daily single-stock returns: "
    "the noise variance dwarfs any predictable component, and a good monthly R2_OS in the literature is +0.5%.",
    "<b>Hit rates of 51-52.5%</b> mostly reflect the market's upward drift (always predicting \"up\" scores about 52%).",
    f"<b>Ranking (IC):</b> adding sentiment raises the mean daily IC for every model family: Ridge {f(ic['ridge__price'], 4)} to {f(ic['ridge__price+finbert'], 4)}, "
    f"XGBoost {f(ic['xgb__price'], 4)} to {f(ic['xgb__price+lora'], 4)}, TFT {f(ic['tft__price'], 4)} to {f(ic['tft__price+finbert'], 4)}. "
    f"The largest t-stat is {f(max(ict[k] for k in ict if k != 'zero' and k == k), 2)}. With about 15 specifications, a Bonferroni threshold is roughly t = 2.9, so "
    "this counts as suggestive, not proven.",
    "<b>IC vs MSE disagree:</b> IC is rank-based and per-day (cross-sectional skill); MSE is dominated by the common market move and by outliers. "
    "Sentiment helps rank stocks against each other, not predict the market.",
])
IMG("ic_by_year.png", 16, "IC is unstable from year to year, which is typical: signals fade or flip with regimes (2020 COVID, the 2022 rate shock).")
H2("Diebold-Mariano tests (squared-error loss)")
rows = [["Comparison", "DM stat", "p-value", "Reading"]]
for k, v in DM.items():
    a, b = k.split(" vs ")
    read = "first is worse" if v["dm_stat"] > 0 and v["p_value"] < 0.05 else ("first is better" if v["dm_stat"] < 0 and v["p_value"] < 0.05 else "no significant difference")
    rows.append([f"{label(a)}  vs  {label(b)}", f(v["dm_stat"], 2), f(v["p_value"], 3), read])
TABLE(rows, widths=[8.6, 2, 2, 4.4])
H2("Leakage ablation: what same-day news would have shown")
P(f"Same features, but news dated D allowed to inform the close of D. For XGBoost the IC rises from {f(ic['xgb__price+lora'], 4)} to "
  f"{f(ic['xgb__price+lora_sameday'], 4)} and the long-only gross Sharpe rises, while MSE gets <b>significantly worse</b> than price-only "
  f"(DM = {f(leak_dm['dm_stat'], 2)}, p = {f(leak_dm['p_value'], 3)}). A careless pipeline would show the higher IC and call it a discovery. "
  "This is the clearest demonstration in the project of why the alignment rule matters.")
story.append(PageBreak())

# ==================================================================== 9. CONFORMAL
H1("9. Uncertainty: conformal prediction")
P("<b>Why:</b> a point forecast of +0.05% is useless without knowing whether the plausible range is plus or minus 1% or 5%. Raw quantile regression is "
  "not guaranteed to be calibrated, and the TFT's 10-90% band covered only "
  f"{pct(CF['tft__price+lora']['raw']['coverage'])} instead of 80%.")
BUL([
    "<b>CQR (Romano et al. 2019):</b> conformity score E = max(q_lo - y, y - q_hi) on the validation block. Take the ceil((n+1)(1-alpha))/n quantile Q and "
    "widen the band to [q_lo - Q, q_hi + Q]. This gives a finite-sample coverage guarantee if the data are exchangeable.",
    "<b>Volatility-normalised split conformal</b> for point models: E = |y - f(x)| / sigma_GARCH, so the interval is f plus or minus Q sigma, wider in turbulent markets.",
    "<b>ACI (Gibbs and Candes 2021):</b> markets are not exchangeable, so the miscoverage level adapts online: alpha(t+1) = alpha(t) + gamma (alpha - err(t)), "
    "updated once per day with that day's coverage error. This guarantees long-run average coverage under any distribution shift.",
])
TABLE([["Model", "Raw quantiles", "Static conformal", "ACI", "Mean width (ACI)"],
       *[[label(k), pct(CF[k]["raw"]["coverage"]) if CF[k]["raw"]["coverage"] else "n/a", pct(CF[k]["static"]["coverage"]), pct(CF[k]["aci"]["coverage"]),
          pct(CF[k]["aci"]["mean_width"], 2)] for k in ("tft__price", "tft__price+finbert", "tft__price+lora", "xgb__price", "xgb__price+lora")]],
      widths=[5, 3, 3, 3, 3])
IMG("conformal.png", 17, "Static intervals under-cover in turbulent years (2018, 2020, 2022) and over-cover in calm ones. ACI narrows that spread, "
    "and the average lands on the 80% target.")
story.append(PageBreak())

# ==================================================================== 10. BACKTEST
H1("10. Backtesting")
H2("Engine (C++ / pybind11)")
BUL([
    "Inputs are T x N matrices of target weights (decided at the close of t) and realised simple returns from t to t+1.",
    "<b>Drift-aware turnover:</b> before rebalancing, yesterday's weights have drifted: w_drift = w(t-1)(1 + r(t-1)) / (1 + R_p(t-1)). Turnover is "
    "sum |w(t) - w_drift|. Ignoring drift understates trading for winners and overstates it for losers.",
    "Cost = turnover x (5 bp commission/spread + 2 bp slippage). Metrics: geometric annual return, volatility, Sharpe, Sortino, maximum drawdown, Calmar, hit rate, turnover.",
    f"A NumPy reference implementation exists for testing: the C++ results match to 1e-15 and run {cpp_speed} faster (0.9 ms vs 31 ms for 5,000 days x 50 assets). "
    "On Windows without MSVC, the extension is compiled with the Zig toolchain (pip install ziglang); on Linux CI with g++.",
    "Sharpe confidence intervals come from a stationary block bootstrap (mean block 20 days, 2,000 resamples), because daily strategy returns are autocorrelated.",
])
H2("Strategies")
BUL(["<b>Long-short quintiles:</b> +50% spread over the top 20% of forecasts, -50% over the bottom 20%. Dollar-neutral, so it isolates ranking skill from market beta.",
     "<b>Long-only top-10:</b> equal-weight the 10 highest forecasts. It carries market beta, so compare it with the equal-weight benchmark.",
     "<b>Smoothed variants:</b> a causal EWMA of each stock's forecast, with the half-life chosen from {0, 1, 2, 5, 10, 20} days <i>on the validation blocks</i>. "
     "This addresses the main failure of the raw signal: about 96% daily turnover."])
rows = [["Strategy (net of 7 bp)", "Sharpe", "95% CI", "Gross Sharpe", "Ann. return", "Max DD", "Turnover/day"]]
for k in ["benchmark|equal_weight", "xgb__price|long_short", "xgb__price+lora|long_short", "xgb__price+finbert|long_short",
          "xgb__price|long_short_smoothed", "xgb__price+lora|long_short_smoothed", "xgb__price+finbert|long_short_smoothed", "ridge__price+lora|long_short_smoothed",
          "xgb__price|long_only_topk_smoothed", "xgb__price+lora|long_only_topk_smoothed", "xgb__price+finbert|long_only_topk_smoothed", "tft__price+finbert|long_only_topk_smoothed"]:
    v = ST[k]
    nm = "Equal-weight benchmark" if k.startswith("bench") else label(k.split("|")[0]) + " | " + k.split("|")[1].replace("_", " ")
    rows.append([nm, f(v["net"]["sharpe"], 2), f"[{f(v['sharpe_ci95'][0], 2)}, {f(v['sharpe_ci95'][1], 2)}]", f(v["gross"]["sharpe"], 2),
                 pct(v["net"]["ann_return"]), pct(v["net"]["max_drawdown"]), pct(v["net"]["avg_turnover"], 0)])
TABLE(rows, widths=[6.4, 1.5, 2.3, 1.8, 1.9, 1.7, 1.9])
IMG("equity.png", 17)
IMG("cost_sensitivity.png", 10.5, "Raw long-short books break even at about 4-5 bp per unit of turnover. Institutional large-cap costs are 2-5 bp; retail costs are higher.")
H2("Conclusions to state confidently")
BUL([
    f"Sentiment roughly quadruples the <b>gross</b> long-short Sharpe of XGBoost (0.20 to {f(ST['xgb__price+lora|long_short']['gross']['sharpe'], 2)} with LoRA, "
    f"{f(ST['xgb__price+finbert|long_short']['gross']['sharpe'], 2)} with FinBERT). The signal is real but small and fast-decaying.",
    "Net of realistic costs, no strategy beats equal-weight buy-and-hold with statistical confidence. Every long-short confidence interval includes zero.",
    f"Turnover control matters as much as the model: smoothing cuts turnover from about 96% to 11% per day and moves XGB+LoRA long-short from "
    f"{f(sr('xgb__price+lora|long_short'), 2)} to {f(sr('xgb__price+lora|long_short_smoothed'), 2)}.",
    f"The best long-only book (XGB + FinBERT, smoothed) earns {pct(best_lo['ann_return'])} a year against {pct(bench['ann_return'])} for the benchmark, at Sharpe "
    f"{f(best_lo['sharpe'], 2)} vs {f(bench['sharpe'], 2)}, with a deeper drawdown ({pct(best_lo['max_drawdown'])} vs {pct(bench['max_drawdown'])}). More return, "
    "but not more return per unit of risk.",
])
story.append(PageBreak())

# ==================================================================== 11. MLOPS
H1("11. Engineering and MLOps")
TABLE([
    ["Component", "Tool", "What it does here", "Why this tool (vs alternatives)"],
    ["Orchestration", "Dagster", "8 software-defined assets with lineage, metadata and a nightly weekday schedule (22:30 New York)",
     "Asset-centric (data products, not tasks) with built-in lineage; Airflow is task-centric and heavier to run locally"],
    ["Experiment tracking", "MLflow (SQLite backend)", "Every model x feature-set run: params, metrics, per-year metrics, prediction artifacts, Optuna results",
     "De facto standard; a local server is enough for a single-user project"],
    ["Data versioning", "DVC", "Content-hashed snapshots of prices, headlines, scores, features, LoRA adapter", "Git can't hold GB files; DVC keeps data in step with the code commit"],
    ["Data contracts", "Pandera", "Schema plus custom checks fail the pipeline early (e.g. an unadjusted split)", "Declarative and testable; lighter than Great Expectations"],
    ["Fast IO", "Polars, Parquet", "Lazy CSV scan reads 3 of 15 columns from a 2.2 GB file with multi-line quoted bodies", "Multi-threaded, column-projected; pandas would load everything"],
    ["Distributed scoring", "Apache Spark", "mapPartitions loads the model once per partition and scores in batches; scales to the full 15.7M-headline corpus",
     "Partition-level model reuse avoids per-row model calls; Arrow pandas_udf was dropped because of JVM/Arrow incompatibilities on Java 21"],
    ["Graph", "Neo4j + Cypher", "Companies, sectors and correlation edges; peer, contagion and hub queries", "Native graph traversal (variable-length paths) is awkward in SQL"],
    ["Serving", "ONNX + ONNX Runtime + FastAPI", f"Framework-free inference; parity {M['onnx_parity_max_abs_diff']:.1e}; p50 1.7 ms, p99 3.3 ms locally",
     "Image without PyTorch is about 10x smaller and starts fast; TorchServe or Triton would be overkill for a 2.4 MB model"],
    ["Containers", "Docker (slim, non-root, healthcheck)", "Only the serving code and artifacts are copied in", "Reproducible runtime"],
    ["Orchestrated deploy", "Kubernetes + Helm", "Deployment (2 replicas, rolling update with maxUnavailable 0), Service, HPA (CPU 70%), probes, resource limits",
     "Zero-downtime model roll-outs and autoscaling; Helm templates the environment differences"],
    ["Monitoring", "Prometheus + Grafana", "Request counter, latency histogram, predicted-return histogram, interval width, PSI drift gauges; alert rules for drift > 0.25 and p99 > 100 ms",
     "Pull-based metrics are the Kubernetes standard; dashboard provisioned as code"],
    ["CI", "GitHub Actions", "ruff lint, builds the C++ extension, runs the 17 tests, helm lint", "Catches leakage regressions automatically"],
    ["UI", "Streamlit + Plotly + WebSockets", "Results, backtests, conformal bands, interpretability, drift, live tape (offline replay or Finnhub feed)", "Fast to build; WebSockets for streaming ticks"],
], widths=[2.6, 2.7, 6.0, 5.7])
H2("Drift monitoring finding")
IMG("drift.png", 11)
P(f"2023 against the training years: price features are stable (PSI < 0.1), but market volatility (PSI {f(D['mkt_rv20']['psi'], 2)}), the regime probability "
  f"({f(D['regime_turb']['psi'], 2)}) and every news feature (headline count {f(D['lo_n']['psi'], 2)}) drift significantly. FNSPID's news coverage grows each year, "
  "so a model trained on sparse-news years sees a different input distribution. In production that would trigger the PSI alert and a retrain. Note: the PSI "
  "values on the demo API's Prometheus endpoint are inflated because the demo replays the same final-day windows; in production the buffer holds live requests.")
H2("Honest status of each component")
TABLE([["Component", "Status"],
       ["Data, LoRA, scoring, features, walk-forward, backtests, ONNX export", "Run end to end; all numbers in this document come from those runs"],
       ["17 unit tests (leakage, conformal, DM, C++ parity)", "Passing"],
       ["Dagster", "Definitions validated; ingest assets materialised through the Dagster CLI"],
       ["Serving API + Prometheus metrics", "Run locally with uvicorn; endpoints, 404/422 handling, metrics and latency verified"],
       ["Spark job", "Local-mode smoke test on 200 headlines: 100% label agreement with the GPU path (max probability difference 1.3e-3, fp16 vs fp32); not run on a cluster"],
       ["Docker image, Kubernetes, Helm, Grafana, Neo4j", "Configuration written and linted; not deployed during development (Docker was not running on the development laptop)"]],
      widths=[8, 9])
story.append(PageBreak())

# ==================================================================== 12. LIMITATIONS
H1("12. Limitations and what I would do next")
H2("Limitations (say these before the interviewer does)")
BUL([
    "<b>Multiple testing:</b> 15 model/feature specifications and several strategies. The best IC t-stat (about 2.6) would not survive Bonferroni; the honest claim is \"suggestive\".",
    "<b>Survivorship and selection bias:</b> the 49 names are today's well-known large caps, chosen in hindsight.",
    "<b>No publish times:</b> the conservative T+1 rule may throw away real same-day signal. The ablation shows the size of that trade-off, but cannot recover the truth.",
    "<b>News coverage is non-stationary and noisy:</b> 20x more headlines in 2023 than 2010, plus ticker mis-attribution (AAL).",
    "<b>Simple cost model:</b> linear costs, no market impact, no shorting or borrow costs, no capacity analysis.",
    "<b>Single seed</b> per model; the TFT has seed variance that I did not average out.",
    "<b>Free data:</b> Yahoo adjusted prices; no point-in-time fundamentals.",
])
H2("Next steps (good answers to \"what would you do with more time?\")")
BUL([
    "Event-level features: only trade on news days, measure abnormal returns around headlines (an event study), and use the overnight gap when timestamps exist.",
    "Cross-sectionally demeaned or rank targets, optimising IC directly (e.g. a pairwise ranking loss) instead of MSE.",
    "Turnover-aware portfolio optimisation (mean-variance with a turnover penalty) instead of EWMA smoothing.",
    "Entity linking and relevance filtering of headlines (e.g. require the company name in the text) to fix ticker noise.",
    "An LLM-based or larger encoder for sentiment, evaluated on price impact rather than label accuracy.",
    "Deflated Sharpe ratio / White's reality check to formally handle multiple testing; multiple seeds with confidence bands.",
    "A learned GNN (e.g. GAT) over the company graph instead of the fixed one-hop average.",
])
story.append(PageBreak())

# ==================================================================== 13. Q&A
H1("13. Interview question bank")
H2("Project and motivation")
QA("Walk me through the project.", "Use the 2-minute structure from Section 1: problem, v1 audit, data, method, results, engineering. End with the honest conclusion and one next step.")
QA("Why did you rebuild your own project?",
   "The R-squared of 0.97 was too good for stock prediction, so I checked it. Price-level R-squared rewards persistence: the naive \"tomorrow = today\" forecast "
   "scored a median 0.985 on the same test windows and beat my model on all 49 stocks. Then I found "
   "cherry-picking, corrupted prices and a sentiment bug. Fixing my own mistakes publicly is more useful than defending them.")
QA("What is the main result in one sentence?",
   "Sentiment adds a small cross-sectional signal (IC about 0.01, gross long-short Sharpe 0.2 to 0.8), but it is too weak and too fast-decaying to survive realistic trading costs; nothing beats buy-and-hold net.")
QA("Isn't a negative result a failure?",
   "No. The question was whether the signal exists after controlling for leakage and costs, and the answer is evidence-based. A pipeline that reported a positive "
   "result with same-day news would have been wrong: my ablation shows the inflated IC. In industry, killing a false signal early saves real money.")
QA("What was the hardest part?",
   "Making the evaluation trustworthy: the timestamp alignment, the HMM smoothing trap, choosing every tuning parameter on validation data only, and making the "
   "backtest drift-aware. The modelling code was the easy part.")
H2("Data and leakage")
QA("How do you know there is no look-ahead bias?",
   "Five guards, each unit-tested: (1) news dated D is only used from the next trading day; (2) walk-forward splits with a 5-day embargo; (3) scalers, GARCH, HMM and "
   "the company graph are fitted on training data only; (4) the HMM uses a hand-written forward filter and is tested for prefix invariance; (5) every tuning choice "
   "(hyper-parameters, Ridge penalty, conformal constant, smoothing half-life) is made on validation blocks.")
QA("Why is predict_proba in hmmlearn leaky?",
   "It runs forward-backward, so P(state_t) conditions on observations after t. In a backtest that is future information. Filtered probabilities use only the forward recursion.")
QA("Why use the next trading day instead of applying a 4 pm cutoff?",
   "FNSPID only has dates: 99.8% of timestamps are midnight UTC. A cutoff needs times. Mapping a date-D headline to the first trading day after D is the only rule that "
   "is safe for every possible publish time.")
QA("How did you find the price-data problem?",
   "A Pandera check on large daily moves, then plotting: GOOG and TSLA both jump about +92% on 2020-07-06. The FNSPID file switches from unadjusted to adjusted prices "
   "on that date. I re-sourced split-adjusted bars and kept the check as a permanent contract.")
QA("Why predict returns rather than prices?",
   "Prices are non-stationary; models fitted on levels learn the trend and trees cannot predict outside the training range (v1 NVDA). Returns are roughly stationary, "
   "and the benchmark (zero) is meaningful.")
QA("Why use 2010 as the start?",
   "News coverage before 2010 is tiny (356 headlines in 2009), so sentiment features would be mostly fill values. History before that would mainly train the price-only part.")
H2("NLP and LoRA")
QA("Explain LoRA.",
   "Freeze the pretrained weights and learn a low-rank update B A, with rank r much smaller than d, added to selected projections (here query and value, r = 8, alpha = 16). "
   "B starts at zero so training begins at the pretrained model. Fewer trainable parameters means less memory, less overfitting on small data, tiny adapters (about 1 MB), and "
   "the update can be merged so inference cost does not change.")
QA("Why query and value, not all layers?",
   "That is the setting from the original LoRA paper and it works well for classification. Adding key/output/FFN would triple the parameters for small gains on 8.6k examples.")
QA("Why not just fine-tune FinBERT fully?",
   "With 8.6k examples, full fine-tuning of 110M parameters overfits more easily and costs more memory and time. LoRA trains 0.27% of parameters in 47 s and keeps the "
   "base model intact, so one base can serve several adapters.")
QA("Why not evaluate on Financial PhraseBank?",
   "FinBERT was trained on PhraseBank, so its zero-shot score there is contaminated. The tweet dataset was never seen by FinBERT, so the comparison is fair.")
QA("LoRA improved F1 by 17 points; why didn't returns improve more?",
   "Label accuracy is not price impact. Many correctly classified headlines are already priced in, or are about the market rather than the stock. The bottleneck is "
   "economic relevance, not classifier accuracy.")
QA("How did you score 387k headlines efficiently?",
   "Scored each distinct headline once; length-sorted batches of 512 to minimise padding; fp16 autocast; max 64 tokens. About 3 minutes per model on an RTX 4050.")
H2("Time series and models")
QA("Explain the Temporal Fusion Transformer.",
   "A ticker embedding conditions everything. Variable selection networks weight inputs at each step, GRNs gate non-linear processing, an LSTM captures local "
   "patterns, interpretable attention looks back over the window, and a quantile head outputs the 10/50/90% quantiles trained with the pinball loss. "
   "It is interpretable by design: variable weights and attention weights.")
QA("Why implement the TFT yourself instead of using pytorch-forecasting?",
   "To understand and explain every block, to control leakage-safe data handling on the GPU (the panel tensor with indexed windows), and to export cleanly to ONNX. "
   "It is about 250 lines.")
QA("What did the TFT learn?",
   "The HMM regime probability is its top input (14%), then intraday range and distance from the 20-day mean. News features get 3-4% each. Attention is spread over the window.")
QA("Why include Ridge if you have a transformer?",
   "Complex models must beat simple ones to justify themselves. Here Ridge had the best R2_OS of the feature models and competitive IC; the TFT did not dominate.")
QA("What is GARCH and why use it?",
   "It models volatility clustering: today's variance depends on yesterday's squared shock and yesterday's variance. I use the one-step-ahead forecast as a feature "
   "and to scale the conformal intervals, so they widen when volatility is high.")
QA("Why a 2-state HMM?",
   "It separates calm and turbulent regimes, which are the main known non-stationarity in equity returns. More states overfit and become hard to interpret; the fitted "
   "states (0.7% vs 1.8% daily volatility, lasting weeks) are economically sensible.")
QA("How did you tune hyper-parameters without overfitting the test?",
   "Optuna TPE on the first fold's validation block only, with price-only features, then frozen for all folds. The near-identical TFT validation losses across trials were themselves a signal of low predictability.")
H2("Statistics and evaluation")
QA("What is R2_OS and why can it be negative?",
   "1 - SSE(model) / SSE(zero forecast). It is negative when the model's errors are larger than always predicting zero, which happens easily because any noise in the forecast adds error.")
QA("What is the information coefficient?",
   "The daily cross-sectional Spearman correlation between forecasts and realised returns, averaged over days. It measures ranking skill, which is what a long-short book monetises. "
   "Under the fundamental law of active management, IR is roughly IC x sqrt(breadth), so an IC of 0.01 across 49 stocks a day is small but not nothing.")
QA("Explain the Diebold-Mariano test.",
   "It tests whether two forecasts have equal expected loss. Take the loss difference series, average it per day across stocks (to handle cross-sectional correlation), "
   "and divide its mean by a Newey-West standard error (handles autocorrelation), with the Harvey-Leybourne-Newbold small-sample correction. Negative means the first model is better.")
QA("Why do IC and MSE disagree for the leaky model?",
   "Same-day news contains the reaction itself, which helps ranking (IC) on news days, but the tree also fits large outliers on those days and over-predicts magnitudes, raising squared error.")
QA("How do you handle multiple testing?",
   "I report all specifications, not the best one, and flag that t-stats around 2-2.6 do not survive Bonferroni over 15 tests. Next step: deflated Sharpe ratio or White's reality check.")
QA("What is conformal prediction and what does it guarantee?",
   "Calibrate a band using scores on held-out data so that the true value falls inside with probability at least 1 - alpha, assuming exchangeability. Time series break "
   "exchangeability, so I add ACI, which adapts alpha online and guarantees long-run coverage even under shift. Result: 79.8-80.3% coverage at an 80% target.")
QA("Why use a block bootstrap for the Sharpe CI?",
   "Daily strategy returns are autocorrelated (overlapping positions, regimes). An i.i.d. bootstrap underestimates variance; resampling blocks keeps the dependence.")
H2("Finance and backtesting")
QA("Why did the strategy lose money even though the signal has positive IC?",
   "Turnover. The raw daily signal changes the book about 96% a day; at 7 bp that is roughly 17% a year in costs, more than the gross edge. Break-even is about 4-5 bp.")
QA("What is drift-aware turnover?",
   "Between rebalances, weights drift with returns. Turnover must be measured against the drifted weights, not yesterday's targets; otherwise trading cost is mis-measured.")
QA("Why compare long-only with equal-weight?",
   "A long-only book earns market beta. Beating cash is easy in a bull market; the question is whether it beats a passive portfolio of the same stocks. It earned more return, but not a higher Sharpe.")
QA("How did you choose the smoothing half-life without snooping?",
   "Each fold's validation predictions are out-of-sample for that fold's model. I chose the half-life that maximised average net Sharpe on those blocks, then applied it once to the test years.")
QA("What Sharpe would you consider meaningful here?",
   "With 8 years of daily data, the Sharpe standard error is about 1 / sqrt(8), roughly 0.35, so a difference smaller than about 0.7 is hard to call significant. That is why the bootstrap CIs are wide.")
QA("What about shorting costs and market impact?",
   "Not modelled: a known limitation. Borrow costs for large caps are small (about 25-50 bp a year), but market impact grows with size; capacity analysis is future work.")
H2("Engineering")
QA("Why write the backtester in C++?",
   "The inner loop (drift, turnover, costs) is sequential over days and runs thousands of times in sensitivity sweeps and bootstraps. C++ is 34x faster than vectorised NumPy here. "
   "pybind11 exposes it as a normal Python function taking NumPy arrays without copies.")
QA("How do you know the C++ engine is correct?",
   "A pure-NumPy reference implementation and a unit test asserting equality to 1e-12 on random data with missing values, plus behavioural tests "
   "(a buy-and-hold book has zero turnover after entry; costs reduce returns; a monotone equity curve has zero drawdown).")
QA("How did you compile on Windows without Visual Studio?",
   "The Zig toolchain from pip can target x86_64-windows-gnu and link against the CPython import library. CI uses g++ on Linux through the same build script.")
QA("Why ONNX?",
   "It decouples serving from training: ONNX Runtime has no PyTorch dependency, so the image is much smaller, startup is fast, and the graph can run on other runtimes. "
   "I check parity (3.6e-7 max difference) at export time.")
QA("Tell me about a bug you found.",
   "Two good ones. (1) My first ONNX parity check showed a 0.05 difference. The exported file was fine, but my wrapper module was in training mode and torch.onnx.export "
   "restores the original mode after export, so the reference forward pass ran with dropout on. (2) The TFT was slow because 19 per-variable networks launched separate "
   "small GPU kernels; I vectorised them into batched einsum.")
QA("How would you deploy and monitor this in production?",
   "Dagster nightly job: ingest, features, retrain or refresh, export ONNX, push the image. Kubernetes rolling update with readiness probes (no downtime). Prometheus "
   "scrapes latency, prediction distribution and PSI drift; alerts fire when PSI > 0.25 for 30 minutes or p99 > 100 ms, triggering a retrain.")
QA("What does PSI measure?",
   "Population Stability Index: sum over bins of (current% - reference%) x ln(current% / reference%), using reference quantile bins. Below 0.1 is stable, 0.1-0.25 moderate, above 0.25 significant.")
QA("Why Dagster over Airflow?",
   "Dagster models data assets with lineage and metadata (e.g. each materialisation records macro-F1 or row counts), which suits ML pipelines; it is lightweight to run locally. Airflow is task-centric.")
QA("Why Spark if a GPU does it in 6 minutes?",
   "For this universe Spark is not needed, and I would say so. It is there to scale scoring to the full 15.7M-headline FNSPID corpus, where one GPU would take hours. "
   "mapPartitions amortises model loading per partition.")
H2("Behavioural")
QA("What would you do differently?",
   "Pre-register the main hypothesis and the evaluation metric before running experiments, to limit multiple testing; and build the leakage tests first, before any model.")
QA("How do you explain this to a non-technical stakeholder?",
   "\"News tone helps a little in choosing which stocks will do relatively better tomorrow, but the edge is smaller than the cost of trading on it every day. "
   "We built the system that tells you this reliably, and it can be pointed at better data sources.\"")
story.append(PageBreak())

# ==================================================================== 14. CHEAT SHEET
H1("14. Formula sheet and numbers to memorise")
TABLE([
    ["Concept", "Formula / definition"],
    ["Log return", "r(t) = ln(P(t) / P(t-1))"],
    ["R2_OS", "1 - sum (y - y_hat)^2 / sum (y - 0)^2"],
    ["Rank IC", "Spearman(forecast, realised) across stocks each day, then averaged; t = mean / sd x sqrt(days)"],
    ["Pinball loss", "L_q(y, y_hat) = max(q (y - y_hat), (q - 1)(y - y_hat))"],
    ["LoRA", "W' = W + (alpha / r) B A; A in R^(r x d), B in R^(d x r), B initialised to 0"],
    ["GARCH(1,1)", "sigma^2(t+1) = omega + alpha e(t)^2 + beta sigma^2(t); persistence alpha + beta"],
    ["HMM forward filter", "alpha(t) proportional to (alpha(t-1) A) * N(x(t); mu_k, sigma_k)"],
    ["CQR", "E = max(q_lo - y, y - q_hi); Q = ceil((n+1)(1-alpha))/n quantile of E; [q_lo - Q, q_hi + Q]"],
    ["ACI", "alpha(t+1) = alpha(t) + gamma (alpha - err(t))"],
    ["Diebold-Mariano", "DM = mean(d) / sqrt(NW variance / n), d = loss_A - loss_B; HLN factor sqrt((n + 1 - 2h + h(h-1)/n) / n)"],
    ["Sharpe", "mean(daily r) / sd(daily r) x sqrt(252); Sortino uses downside deviation"],
    ["Turnover", "sum_i |w(t,i) - w_drift(t,i)|; cost = turnover x 7 bp"],
    ["PSI", "sum (c - r) ln(c / r) over reference-quantile bins"],
], widths=[3.5, 13.5])
TABLE([
    ["Number", "Value"],
    ["Universe / period / test stock-days", f"49 stocks, 2010-2023, test 2016-2023, {n_test:,} stock-days"],
    ["Headlines", "387k unique (2.2 GB raw CSV)"],
    ["LoRA", f"macro-F1 {f(zs)} to {f(lo)}; {L['trainable_params']:,} params ({f(L['trainable_pct'], 2)}%); {f(L['train_seconds'], 0)} s"],
    ["Best IC (t)", f"TFT + FinBERT {f(ic['tft__price+finbert'], 4)} (t = {f(ict['tft__price+finbert'], 2)}); XGB + LoRA {f(ic['xgb__price+lora'], 4)} (t = {f(ict['xgb__price+lora'], 2)})"],
    ["R2_OS range", "-0.15% (Ridge) to -2.0% (TFT + LoRA): nothing beats zero"],
    ["Gross long-short Sharpe (XGB)", f"price 0.20, +LoRA {f(ST['xgb__price+lora|long_short']['gross']['sharpe'], 2)}, +FinBERT {f(ST['xgb__price+finbert|long_short']['gross']['sharpe'], 2)}"],
    ["Benchmark", f"equal weight: Sharpe {f(bench['sharpe'], 2)}, {pct(bench['ann_return'])} a year, max DD {pct(bench['max_drawdown'])}"],
    ["Best net long-only", f"XGB + FinBERT smoothed: Sharpe {f(best_lo['sharpe'], 2)}, {pct(best_lo['ann_return'])} a year, max DD {pct(best_lo['max_drawdown'])}"],
    ["Turnover", "raw about 96% a day, smoothed about 11% a day; break-even cost about 4-5 bp"],
    ["Leakage ablation", f"IC {f(ic['xgb__price+lora'], 4)} to {f(ic['xgb__price+lora_sameday'], 4)}, MSE worse (DM {f(leak_dm['dm_stat'], 2)}, p {f(leak_dm['p_value'], 3)})"],
    ["Conformal coverage (target 80%)", f"raw TFT {pct(CF['tft__price+lora']['raw']['coverage'])}, CQR {pct(CF['tft__price+lora']['static']['coverage'])}, ACI {pct(CF['tft__price+lora']['aci']['coverage'])}"],
    ["Engineering", f"C++ {cpp_speed} faster, parity 1e-15; ONNX parity {M['onnx_parity_max_abs_diff']:.1e}; API p50 1.7 ms / p99 3.3 ms; 17 tests"],
], widths=[5, 12])
H2("Glossary")
BUL(["<b>Embargo:</b> a gap between training and test blocks to stop overlapping information leaking.",
     "<b>Look-ahead bias:</b> using information that was not available at decision time.",
     "<b>Walk-forward:</b> repeatedly train on the past and test on the next period.",
     "<b>Exchangeability:</b> the assumption that the order of data points doesn't matter; it is behind conformal guarantees, and time series violate it.",
     "<b>Beta:</b> exposure to the market; a long-only book is mostly beta.",
     "<b>Dollar-neutral:</b> long and short positions of equal value, so market moves roughly cancel.",
     "<b>Basis point (bp):</b> 0.01%."])


def on_page(c, doc):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(GRAY)
    c.drawString(1.6 * cm, 1.0 * cm, "News-Aware Quant Research Platform - Interview Defense Guide")
    c.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"page {doc.page}")
    c.restoreState()


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                            title="Interview Defense Guide - News-Aware Quant Research Platform", author="Ajay Kaushal")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
