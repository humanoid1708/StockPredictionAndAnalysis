"""Parameter-efficient fine-tuning (LoRA) of FinBERT for short financial headlines.

Why this dataset?  ProsusAI/finbert was itself trained on Financial PhraseBank,
so evaluating on PhraseBank would be contaminated.  We adapt it to
``zeroshot/twitter-financial-news-sentiment`` (short, headline-like finance
tweets, bearish/bullish/neutral) and evaluate on that dataset's held-out
validation split, which FinBERT never saw.

LoRA freezes the 110M BERT weights and learns a low-rank update
W' = W + (alpha/r) * B @ A on the attention query/value projections
(A: r x d, B: d x r, r = 8), plus the 3-way classifier head.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

# FinBERT's head: 0 positive, 1 negative, 2 neutral.  Twitter dataset: 0 bearish, 1 bullish, 2 neutral.
TWITTER_TO_FINBERT = {0: 1, 1: 0, 2: 2}
LABELS = ["positive", "negative", "neutral"]
_URL = re.compile(r"https?://\S+")


def clean_text(s: str) -> str:
    return _URL.sub("", str(s)).strip()


def load_twitter_dataset(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from huggingface_hub import hf_hub_download

    tr = pd.read_csv(hf_hub_download(name, "sent_train.csv", repo_type="dataset"))
    te = pd.read_csv(hf_hub_download(name, "sent_valid.csv", repo_type="dataset"))
    for d in (tr, te):
        d["text"] = d["text"].map(clean_text)
        d["y"] = d["label"].map(TWITTER_TO_FINBERT)
    return tr, te


def _seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict_proba(model, tok, texts: list[str], device: str, batch_size: int = 256, max_len: int = 64) -> np.ndarray:
    model.eval()
    out = []
    order = np.argsort([len(t) for t in texts])  # length bucketing -> less padding
    for i in range(0, len(texts), batch_size):
        idx = order[i : i + batch_size]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**enc).logits
        out.append((idx, torch.softmax(logits.float(), -1).cpu().numpy()))
    probs = np.zeros((len(texts), 3), dtype=np.float32)
    for idx, p in out:
        probs[idx] = p
    return probs


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "f1_per_class": dict(zip(LABELS, map(float, f1_score(y, pred, average=None, labels=[0, 1, 2])))),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    }


def train_lora(cfg: dict, out_dir: Path) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    lc = cfg["sentiment"]["lora"]
    base = cfg["sentiment"]["base_model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _seed(lc["seed"])

    train_full, test = load_twitter_dataset(lc["dataset"])
    train, val = train_test_split(train_full, test_size=0.1, stratify=train_full["y"], random_state=lc["seed"])
    tok = AutoTokenizer.from_pretrained(base)

    # --- zero-shot baseline: FinBERT as released ---------------------------------
    base_model = AutoModelForSequenceClassification.from_pretrained(base).to(device)
    zs = _metrics(test["y"].to_numpy(), predict_proba(base_model, tok, test["text"].tolist(), device))
    log.info("zero-shot FinBERT test macro-F1 %.4f", zs["macro_f1"])
    del base_model

    # --- LoRA ---------------------------------------------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(base)
    peft_cfg = LoraConfig(
        task_type="SEQ_CLS", r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"], modules_to_save=["classifier"],
    )
    model = get_peft_model(model, peft_cfg).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lc["lr"], weight_decay=0.01)
    steps_per_epoch = int(np.ceil(len(train) / lc["batch_size"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lc["lr"], total_steps=steps_per_epoch * lc["epochs"], pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    texts, ys = train["text"].tolist(), torch.tensor(train["y"].to_numpy())

    best_f1, best_state, history = -1.0, None, []
    t0 = time.time()
    for epoch in range(lc["epochs"]):
        model.train()
        perm = torch.randperm(len(texts))
        losses = []
        for i in range(0, len(texts), lc["batch_size"]):
            idx = perm[i : i + lc["batch_size"]].tolist()
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=lc["max_len"], return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), ys[idx].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        vm = _metrics(val["y"].to_numpy(), predict_proba(model, tok, val["text"].tolist(), device))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_macro_f1": vm["macro_f1"]})
        log.info("epoch %d loss %.4f val macro-F1 %.4f", epoch + 1, np.mean(losses), vm["macro_f1"])
        if vm["macro_f1"] > best_f1:  # model selection on the validation split only
            best_f1 = vm["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora" in k or "classifier" in k}
    model.load_state_dict(best_state, strict=False)
    train_seconds = time.time() - t0

    lo = _metrics(test["y"].to_numpy(), predict_proba(model, tok, test["text"].tolist(), device))
    log.info("LoRA FinBERT test macro-F1 %.4f", lo["macro_f1"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    result = {
        "dataset": lc["dataset"],
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "trainable_params": int(trainable), "total_params": int(total),
        "trainable_pct": 100.0 * trainable / total,
        "train_seconds": train_seconds,
        "history": history,
        "zero_shot_finbert": zs,
        "lora_finbert": lo,
        "config": lc,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def load_lora(adapter_dir: Path, base: str, device: str):
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model = AutoModelForSequenceClassification.from_pretrained(base)
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload().to(device)
    return model, AutoTokenizer.from_pretrained(adapter_dir)
