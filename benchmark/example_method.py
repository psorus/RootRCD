"""Template for plugging a baseline into eval_external.py. Copy this file, replace the body of `score`.

    python eval_external.py --method example_method:score --out results/example

Rules (same as for our model):
  * input: x (T, C) float32 raw values of ONE sample. Nothing else (no labels, no clean/observational series).
  * output: (T, C) array, one root-cause score per cell, higher = more likely root cause.
    Methods without a root-cause output: return their per-cell anomaly score (and say so in the table).
    Methods that only give a per-channel ranking: broadcast it over time, s = np.tile(channel_score, (T, 1)),
    then only CH@k is meaningful (report CellH@k / rootAP as n/a).
  * one fixed setting for all datasets (window length, normalisation, thresholds); no tuning on the labels.
"""
import numpy as np


def score(x):
    x = np.asarray(x, np.float64)
    # --- replace from here: example = z-score w.r.t. the whole sample (a trivial, label-free baseline)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    return np.abs(x - mu) / sd


def score_windowed(x, model_fn, window=1000):
    """Helper for models with a maximum input length: non-overlapping windows, the last one aligned to the end of the
    series (this is how our model handles series longer than its window). model_fn: (L, C) -> (L, C)."""
    T = len(x)
    if T <= window:
        return model_fn(x)
    out = np.zeros(x.shape, np.float64)
    for start in range(0, T, window):
        first = min(start, T - window)
        s = model_fn(x[first:first + window])
        out[start:min(start + window, T)] = s[start - first:start - first + min(window, T - start)]
    return out
