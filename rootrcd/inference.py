"""Scoring a multivariate series (T, C) with a RootRCD model.

    model = load_checkpoint("checkpoints/rootrcd_large_L5000.pt", device)
    p_root, p_anom = predict(model, series)            # (T, C) each: root-cause / any-anomaly probability
    scores = anomaly_scores(model, series)             # (T,) time-level anomaly score (max over channels)

Preprocessing (identical in both functions):
  * series longer than the window are cut into non-overlapping windows; the last window is aligned to the end
    of the series (a full window, not zero padded); shorter series are used as they are
  * channels that are constant within a window are left out of it (score 0)
  * norm="window" (default, as in training): z-score every channel per window; "series": z-score every channel
    over the whole series once; "none": raw values
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .model import RootRCDModel, load_checkpoint  # noqa: F401

CONST_EPS = 1e-8
NORM_EPS = 1e-4
AGGREGATIONS = ("max", "tick", "mean", "top3mean")


def normalize_windows(x, attention_mask):
    """Per-window, per-channel z-score over the valid (non-padded) time steps. x (B, L, F), mask (B, L) bool."""
    m = attention_mask.unsqueeze(-1).float()
    n = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (x * m).sum(dim=1, keepdim=True) / n
    var = (((x - mean) * m) ** 2).sum(dim=1, keepdim=True) / (n - 1).clamp(min=1.0)
    return (x - mean) / (var.sqrt() + NORM_EPS) * m


def series_norm(raw):
    """z-score every channel over the whole series (same formula as normalize_windows)."""
    raw = np.asarray(raw, np.float32)
    mu = raw.mean(0, keepdims=True)
    sd = raw.std(0, ddof=1, keepdims=True) if len(raw) > 1 else np.zeros_like(mu)
    return ((raw - mu) / (sd + NORM_EPS)).astype(np.float32)


def _clean(raw):
    raw = np.nan_to_num(np.asarray(raw, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return raw[:, None] if raw.ndim == 1 else raw


def _device(model):
    return next(model.parameters()).device


@torch.no_grad()
def predict(model: RootRCDModel, raw, window: int = 5000, norm: str = "window"):
    """Per-cell probabilities (T, C): p_root = P(root cause), p_anom = P(root cause) + P(descendant)."""
    assert norm in ("window", "series", "none"), norm
    raw = _clean(raw)
    if norm == "series":
        raw = series_norm(raw)
    dev = _device(model)
    T, C = raw.shape
    p = np.zeros((T, C), np.float32)
    a = np.zeros_like(p)
    for start in range(0, T, window):
        count = min(window, T - start)
        first = min(start, max(0, T - window))
        seg = raw[first:first + window]
        keep = np.flatnonzero(seg.std(0) > CONST_EPS)
        if not len(keep):
            continue
        x = torch.from_numpy(np.ascontiguousarray(seg[:, keep])[None]).to(dev)
        if norm == "window":
            x = normalize_windows(x, torch.ones(x.shape[:2], dtype=torch.bool, device=dev))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model.anomaly_head(model(x))
        prob = torch.softmax(logits.float(), -1)[0].cpu().numpy()   # (L, k, 3)
        tail = slice(start - first, start - first + count)
        p[start:start + count, keep] = prob[tail, :, 1]
        a[start:start + count, keep] = prob[tail, :, 1] + prob[tail, :, 2]
    return np.nan_to_num(p), np.nan_to_num(a)


def channel_scores(logits):
    """(B, L, C, 3) logits -> (B, L, len(AGGREGATIONS)) time-level scores (P(anomaly) aggregated over channels)."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    p_anom = (1.0 - log_p[..., 0].exp()).double()
    out = {
        "max": p_anom.max(dim=-1).values,
        "tick": -torch.expm1(log_p[..., 0].double().sum(-1)),   # noisy-or; fp64, else it saturates at 1
        "mean": p_anom.mean(dim=-1),
        "top3mean": p_anom.topk(min(3, p_anom.shape[-1]), dim=-1).values.mean(dim=-1),
    }
    return torch.stack([out[k] for k in AGGREGATIONS], dim=-1)


@torch.no_grad()
def _scores_one_window(model, data, window, norm, max_tokens):
    T, C = data.shape
    dev = _device(model)
    ps = model.config.ts_config.patch_size
    scores = np.zeros((T, len(AGGREGATIONS)), dtype=np.float64)
    groups = {}   # windows with the same length and the same live channels share a forward pass
    for start in range(0, T, window):
        n_valid = min(window, T - start)
        first = T - window if (n_valid < window and T >= window) else start
        seg = data[first:first + window]
        keep = np.flatnonzero(seg.std(axis=0) > CONST_EPS)
        if len(keep) == 0:
            continue
        groups.setdefault((len(seg), len(keep), keep.tobytes()), []).append((seg[:, keep], start, start - first, n_valid))
    for (L, n_ch, _), items in groups.items():
        per_batch = max(1, max_tokens // (n_ch * math.ceil(L / ps)))
        for s in range(0, len(items), per_batch):
            batch = items[s:s + per_batch]
            x = torch.from_numpy(np.stack([b[0] for b in batch])).to(dev)
            att = torch.ones(x.shape[:2], dtype=torch.bool, device=dev)
            x = normalize_windows(x, att) if norm == "window" else x * att.unsqueeze(-1).to(x.dtype)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model.anomaly_head(model(x))
            out = channel_scores(logits).cpu().numpy()
            for row, (_, start, offset, n_valid) in zip(out, batch):
                scores[start:start + n_valid] = row[offset:offset + n_valid]
    return scores


def anomaly_scores(model: RootRCDModel, raw, windows=(5000,), norm: str = "window", max_tokens: int | None = None,
                   aggregation: str | None = "max"):
    """Time-level anomaly scores: (T,) for one aggregation, or (T, 4) for aggregation=None (AGGREGATIONS order).
    Several windows are averaged."""
    assert norm in ("window", "series", "none"), norm
    data = _clean(raw)
    if norm == "series":
        data = series_norm(data)
    if max_tokens is None:
        max_tokens = (1 << 17) if _device(model).type == "cuda" else (1 << 15)
    scores = np.mean([_scores_one_window(model, data, w, norm, max_tokens) for w in windows], axis=0)
    return scores if aggregation is None else scores[:, AGGREGATIONS.index(aggregation)]
