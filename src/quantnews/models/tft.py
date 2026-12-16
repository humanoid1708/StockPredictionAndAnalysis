"""A compact Temporal Fusion Transformer (Lim et al., 2021) for one-step-ahead
quantile forecasts on a panel of stocks.

Components (same names as the paper):
* Gated Residual Network (GRN): ELU MLP + GLU gate + skip + LayerNorm.  Lets the
  network switch off non-linear processing where it is not needed.
* Variable Selection Network (VSN): per-time-step softmax weights over the input
  variables, conditioned on a static context (the ticker embedding).  The averaged
  weights are a built-in feature-importance measure (replaces SHAP).
* Static covariate encoders: the ticker embedding initialises the LSTM state and
  conditions variable selection + temporal enrichment.
* LSTM encoder for local temporal patterns, followed by
* Interpretable multi-head attention: heads share the value projection, so the
  head-averaged attention weights show which past days the model looked at.
* Quantile head: outputs the 10/50/90% quantiles, trained with the pinball loss.

Simplification vs. the paper: we forecast a single step, so there is no decoder /
known-future-input branch.
"""

from __future__ import annotations

import copy
import logging
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


class GRN(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float, d_ctx: int | None = None):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx = nn.Linear(d_ctx, d_hidden, bias=False) if d_ctx else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Linear(d_hidden, 2 * d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, c=None):
        h = self.fc1(x)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.drop(self.fc2(F.elu(h)))
        return self.norm(self.skip(x) + F.glu(self.gate(h), dim=-1))


class MultiGRN(nn.Module):
    """V independent GRNs (one per input variable) evaluated in a single batched
    einsum instead of a Python loop of V small modules: same maths, ~V x fewer
    GPU kernel launches."""

    def __init__(self, n_vars: int, d: int, dropout: float):
        super().__init__()
        s = 1 / math.sqrt(d)
        self.d = d
        self.w1 = nn.Parameter(torch.empty(n_vars, d, d).uniform_(-s, s))
        self.b1 = nn.Parameter(torch.zeros(n_vars, d))
        self.w2 = nn.Parameter(torch.empty(n_vars, d, d).uniform_(-s, s))
        self.b2 = nn.Parameter(torch.zeros(n_vars, d))
        self.wg = nn.Parameter(torch.empty(n_vars, d, 2 * d).uniform_(-s, s))
        self.bg = nn.Parameter(torch.zeros(n_vars, 2 * d))
        self.gamma = nn.Parameter(torch.ones(n_vars, d))
        self.beta = nn.Parameter(torch.zeros(n_vars, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x [B,L,V,d]
        h = F.elu(torch.einsum("blvd,vde->blve", x, self.w1) + self.b1)
        h = self.drop(torch.einsum("blvd,vde->blve", h, self.w2) + self.b2)
        h = F.glu(torch.einsum("blvd,vde->blve", h, self.wg) + self.bg, dim=-1)
        y = x + h
        y = F.layer_norm(y, (self.d,))
        return y * self.gamma + self.beta


class VariableSelection(nn.Module):
    def __init__(self, n_vars: int, d: int, dropout: float):
        super().__init__()
        self.weights_grn = GRN(n_vars * d, d, n_vars, dropout, d_ctx=d)
        self.var_grns = MultiGRN(n_vars, d, dropout)

    def forward(self, emb, ctx):  # emb [B,L,V,d], ctx [B,L,d]
        w = torch.softmax(self.weights_grn(emb.flatten(-2), ctx), dim=-1)  # [B,L,V]
        h = self.var_grns(emb)
        return (w.unsqueeze(-1) * h).sum(-2), w


class InterpretableMHA(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q = nn.ModuleList([nn.Linear(d, self.dh) for _ in range(heads)])
        self.k = nn.ModuleList([nn.Linear(d, self.dh) for _ in range(heads)])
        self.v = nn.Linear(d, self.dh)  # shared across heads -> interpretable
        self.out = nn.Linear(self.dh, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k):  # q [B,1,d], k [B,L,d]
        v = self.v(k)
        outs, attns = [], []
        for i in range(self.h):
            a = torch.softmax(self.q[i](q) @ self.k[i](k).transpose(1, 2) / math.sqrt(self.dh), dim=-1)  # [B,1,L]
            attns.append(a)
            outs.append(self.drop(a) @ v)
        return self.out(torch.stack(outs).mean(0)), torch.stack(attns).mean(0).squeeze(1)


class TFTLite(nn.Module):
    def __init__(self, n_vars: int, n_tickers: int, d: int = 32, heads: int = 4, dropout: float = 0.1, n_q: int = 3):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_vars, d) * 0.1)  # per-variable linear embedding
        self.b = nn.Parameter(torch.zeros(n_vars, d))
        self.tick = nn.Embedding(n_tickers, d)
        self.c_vs, self.c_h, self.c_c, self.c_e = (GRN(d, d, d, dropout) for _ in range(4))
        self.vsn = VariableSelection(n_vars, d, dropout)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.post_lstm = nn.Linear(d, 2 * d)
        self.norm_lstm = nn.LayerNorm(d)
        self.enrich = GRN(d, d, d, dropout, d_ctx=d)
        self.attn = InterpretableMHA(d, heads, dropout)
        self.post_attn = nn.Linear(d, 2 * d)
        self.norm_attn = nn.LayerNorm(d)
        self.ff = GRN(d, d, d, dropout)
        self.norm_out = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_q)

    def forward(self, x, tick):  # x [B,L,V], tick [B]
        B, L, _ = x.shape
        s = self.tick(tick)
        c_vs, c_h, c_c, c_e = self.c_vs(s), self.c_h(s), self.c_c(s), self.c_e(s)
        emb = x.unsqueeze(-1) * self.W + self.b
        h, w_var = self.vsn(emb, c_vs.unsqueeze(1).expand(B, L, -1))
        lstm_out, _ = self.lstm(h, (c_h.unsqueeze(0).contiguous(), c_c.unsqueeze(0).contiguous()))
        z = self.norm_lstm(h + F.glu(self.post_lstm(lstm_out), dim=-1))
        e = self.enrich(z, c_e.unsqueeze(1).expand(B, L, -1))
        a, w_time = self.attn(e[:, -1:], e)
        u = self.norm_attn(e[:, -1:] + F.glu(self.post_attn(a), dim=-1))
        u = self.norm_out(self.ff(u) + z[:, -1:])
        return self.head(u.squeeze(1)), w_var.mean(1), w_time


def pinball_loss(pred: torch.Tensor, y: torch.Tensor, qs: torch.Tensor) -> torch.Tensor:
    diff = y.unsqueeze(-1) - pred
    return torch.maximum(qs * diff, (qs - 1) * diff).mean()


class PanelSequences:
    """Holds the whole standardised panel on the GPU as [tickers, days, vars] and
    gathers look-back windows by index, so no window tensor is ever materialised."""

    def __init__(self, X: np.ndarray, y: np.ndarray, valid: np.ndarray, lookback: int, device: str):
        self.L = lookback
        self.device = device
        self.X = torch.tensor(np.nan_to_num(X), dtype=torch.float32, device=device)
        self.y = torch.tensor(np.nan_to_num(y), dtype=torch.float32, device=device)
        # a window ending at t is usable if all L rows exist
        v = valid.astype(np.int32)
        cs = np.concatenate([np.zeros((v.shape[0], 1), np.int32), np.cumsum(v, axis=1)], axis=1)
        full = np.zeros_like(valid)
        full[:, lookback - 1:] = (cs[:, lookback:] - cs[:, :-lookback]) == lookback
        self.window_ok = full
        self.offsets = torch.arange(-lookback + 1, 1, device=device)

    def indices(self, day_mask: np.ndarray, need_y: np.ndarray | None = None) -> np.ndarray:
        ok = self.window_ok & day_mask[None, :]
        if need_y is not None:
            ok &= need_y
        n, t = np.nonzero(ok)
        return np.stack([n, t], 1)

    def batch(self, idx: np.ndarray):
        n = torch.as_tensor(idx[:, 0], device=self.device)
        t = torch.as_tensor(idx[:, 1], device=self.device)
        x = self.X[n[:, None], t[:, None] + self.offsets[None, :]]
        return x, n, self.y[n, t]


class TFTForecaster:
    def __init__(self, n_vars: int, n_tickers: int, cfg: dict, device: str):
        torch.manual_seed(cfg.get("seed", 42))
        np.random.seed(cfg.get("seed", 42))
        self.cfg = cfg
        self.device = device
        self.qs = torch.tensor(cfg["quantiles"], device=device)
        self.model = TFTLite(n_vars, n_tickers, cfg["hidden"], cfg["heads"], cfg["dropout"], len(cfg["quantiles"])).to(device)

    def _loss(self, data: PanelSequences, idx: np.ndarray, bs: int = 1024) -> float:
        self.model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(idx), bs):
                x, tk, y = data.batch(idx[i:i + bs])
                tot += pinball_loss(self.model(x, tk)[0], y, self.qs).item() * len(y)
                n += len(y)
        return tot / max(n, 1)

    def fit(self, data: PanelSequences, train_idx: np.ndarray, val_idx: np.ndarray) -> dict:
        c = self.cfg
        opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"], weight_decay=1e-4)
        best, best_state, bad, hist = np.inf, None, 0, []
        rng = np.random.default_rng(c.get("seed", 42))
        t0 = time.time()
        for ep in range(c["max_epochs"]):
            self.model.train()
            perm = rng.permutation(len(train_idx))
            losses = []
            for i in range(0, len(perm), c["batch_size"]):
                x, tk, y = data.batch(train_idx[perm[i:i + c["batch_size"]]])
                loss = pinball_loss(self.model(x, tk)[0], y, self.qs)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            vl = self._loss(data, val_idx)
            hist.append({"epoch": ep + 1, "train": float(np.mean(losses)), "val": vl})
            if vl < best - 1e-6:
                best, best_state, bad = vl, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= c["patience"]:
                    break
        self.model.load_state_dict(best_state)
        return {"best_val_pinball": best, "epochs": len(hist), "history": hist, "seconds": time.time() - t0}

    @torch.no_grad()
    def predict(self, data: PanelSequences, idx: np.ndarray, bs: int = 1024):
        self.model.eval()
        qs, wv, wt = [], [], []
        for i in range(0, len(idx), bs):
            x, tk, _ = data.batch(idx[i:i + bs])
            q, v, t = self.model(x, tk)
            qs.append(torch.sort(q, dim=-1).values.cpu().numpy())  # enforce non-crossing quantiles
            wv.append(v.cpu().numpy())
            wt.append(t.cpu().numpy())
        return np.concatenate(qs), np.concatenate(wv), np.concatenate(wt)
