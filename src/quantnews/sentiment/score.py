"""Batch-score every headline with both the stock FinBERT and the LoRA-adapted FinBERT.

Unlike the original v1 pipeline (which kept only the arg-max label's score and
wrote zeros for the other two classes), we store the full softmax vector
(p_pos, p_neg, p_neu) so downstream features are real probabilities.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd
import torch

from quantnews.data.validate import SENTIMENT_SCHEMA
from quantnews.sentiment.lora import load_lora, predict_proba

log = logging.getLogger(__name__)


def score_headlines(heads: pd.DataFrame, cfg: dict, adapter_dir: Path) -> pd.DataFrame:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    sc = cfg["sentiment"]["scoring"]
    base = cfg["sentiment"]["base_model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    uniq = heads["headline"].drop_duplicates().tolist()  # score each distinct headline once
    log.info("scoring %d unique headlines on %s", len(uniq), device)
    # cache keyed on the adapter weights, so a retrained adapter never reuses stale scores
    weights = next(adapter_dir.glob("adapter_model.*"))
    key = hashlib.sha256(weights.read_bytes()).hexdigest()[:12]
    cache = adapter_dir.parent / f"headline_scores_cache_{key}.parquet"
    if cache.exists():
        out = pd.read_parquet(cache)
        return _finish(heads, out)

    out = pd.DataFrame({"headline": uniq})
    tok = AutoTokenizer.from_pretrained(base)
    m = AutoModelForSequenceClassification.from_pretrained(base).to(device)
    p = predict_proba(m, tok, uniq, device, sc["batch_size"], sc["max_len"])
    out[["fb_pos", "fb_neg", "fb_neu"]] = p.astype("float64")
    del m
    torch.cuda.empty_cache()

    m, tok = load_lora(adapter_dir, base, device)
    p = predict_proba(m, tok, uniq, device, sc["batch_size"], sc["max_len"])
    out[["lo_pos", "lo_neg", "lo_neu"]] = p.astype("float64")
    out.to_parquet(cache, index=False)
    return _finish(heads, out)


def _finish(heads: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    for pre in ("fb", "lo"):
        SENTIMENT_SCHEMA.validate(out.rename(columns={f"{pre}_pos": "p_pos", f"{pre}_neg": "p_neg", f"{pre}_neu": "p_neu"}))
    scored = heads.merge(out, on="headline", how="left")
    scored["date"] = pd.to_datetime(scored["date"])
    return scored
