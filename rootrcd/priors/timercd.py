#!/usr/bin/env python3
"""
TimeRCD synthetic generator (github.com/thu-sail-lab/Datasets-RCD, vendored unmodified in
rootrcd/_vendor/datasets_rcd) with channel-level 3-class labels: 0 normal, 1 root cause, 2 descendant.

The univariate series (base pattern, seasonality, trend, noise, local anomaly, background spikes) come
from their generate_univariate_timeseries unchanged. generate_multivariate_timeseries is re-implemented
here with the same sampling and the same arithmetic, but it also returns which channel is the root cause,
the DAG, every lag and AR coefficient, and runs the AR(1) recursion with scipy.signal.lfilter (theirs
builds the (parents, T) array once per tick, O(T^2)).

Their multivariate sample:
  * random DAG on 2..50 nodes (edges i -> j only for i < j, longest path <= 3)
  * one root node with one local anomaly (or many outliers); endogenous (50%): the anomaly is in the
    root's series before it feeds its children, so it propagates; exogenous: it is added to the root
    afterwards, nothing propagates
  * child = alpha * AR(1)[sum_p b_p * lag(parent_p, l_p)] + (1 - alpha) * own base series, lag 0..7
  * their labels are time-level only: the root window, extended by the lag of the root's direct children

Labels here (per channel, per tick):
  root (1)       the root's anomaly window(s), exactly their labels before the lag extension
  descendant (2) endogenous only, for every channel downstream of the root: from the first to the last tick
                 (from the root's onset on) where |anomalous - clean| > EFFECT_TAU * std(clean channel).
                 Effects that ring on after the window are labelled; so is a descendant's shift after a
                 level shift ("sudden increase/decrease"), up to the end of the series.

Interface: sample_one(rng, seq_len,
max_channels) -> x (F,L) float32, y (F,L) int64, channel mask (F,), meta; generate(...) -> stacked tensors.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

import rootrcd  # noqa: F401,E402  (puts the vendored Datasets-RCD sources on sys.path)
import ts_multi_generator as tmg  # noqa: E402
import networkx as nx  # noqa: E402

ANOMALY_SAMPLE_RATIO = 0.5   # their default: half of the samples are clean
MIN_NODES = tmg.MIN_NUM_NODES        # 2
MAX_NODES = tmg.MAX_NUM_NODES        # 50
EFFECT_TAU = 0.3             # descendant counts as changed above this many clean-channel stds (same rule as the SCM priors)
ACTIVATE_FUN = False         # their default (activate_function=False)
USE_ATTRIBUTE_SET = True     # their recommended mode


def _runs(v):
    d = np.diff(np.r_[0, v.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def multivariate(seq_len: int, num_nodes: int):
    """
    Their generate_multivariate_timeseries (use_attribute_set, activate_fun as configured) + bookkeeping.
    Same random draws in the same order, same arithmetic: identical series and time labels.
    """
    num_edges = tmg.get_num_edges(num_nodes)
    while True:
        dag = tmg.generate_random_dag(num_nodes, num_edges)
        if nx.dag_longest_path_length(dag) <= tmg.MAX_DAG_PATH_LENGTH:
            break
    all_parents = [list(dag.predecessors(n)) for n in sorted(dag.nodes())]

    e0 = random.choice([True, False])
    r0 = random.randint(0, num_nodes - 1)
    roots, endo = [r0], {r0: e0}
    anom_ts = {}
    root_labels = {}
    timercd_labels = np.zeros(seq_len, dtype=int)
    X = np.zeros((seq_len, num_nodes))
    Xn = np.zeros((seq_len, num_nodes))
    edge_lag, ar_coef, root_kind = {}, {}, {}

    for i in range(num_nodes):
        if i in endo:
            while True:
                n_i, t_i, l_i, attr_i = tmg.generate_univariate_timeseries(
                    seq_len, tmg.DEFAULT_NUM_LOCAL_ANOMALIES, tmg.DEFAULT_NUM_SEASONAL_ANOMALIES,
                    is_multi=True, use_attribute_set=USE_ATTRIBUTE_SET)
                if len(attr_i["anomalies"]) > 0:
                    root_labels[i] = l_i.astype(int)
                    timercd_labels = timercd_labels | root_labels[i]
                    anom_ts[i] = t_i
                    Xn[:, i] = n_i
                    X[:, i] = t_i if endo[i] else n_i
                    root_kind[i] = sorted({k.split("_", 1)[1] for k in attr_i["anomalies"]})
                    break
        else:
            n_i, t_i, _, _ = tmg.generate_univariate_timeseries(
                seq_len, 0, 0, is_multi=True, use_attribute_set=USE_ATTRIBUTE_SET)
            Xn[:, i] = n_i
            X[:, i] = t_i

        if not all_parents[i]:
            if ACTIVATE_FUN and i not in endo:
                X[:, i], Xn[:, i] = tmg.activate(X[:, i], Xn[:, i])
            continue

        lag = np.random.randint(tmg.MIN_LAG, min(tmg.MAX_LAG_ABSOLUTE, int(seq_len * tmg.MAX_LAG_RATIO)),
                                size=len(all_parents[i]))
        P, Pn = [], []
        for k, parent in enumerate(all_parents[i]):
            if parent in endo and endo[parent]:
                timercd_labels = tmg.extend_labels(timercd_labels, lag[k])
            P.append(tmg.ts_lag(X[:, parent], lag[k]))
            Pn.append(tmg.ts_lag(Xn[:, parent], lag[k]))
            edge_lag[(parent, i)] = int(lag[k])
        a = random.uniform(tmg.COEFF_A_MIN, tmg.COEFF_A_MAX)
        b = np.random.uniform(tmg.COEFF_B_MIN, tmg.COEFF_B_MAX, size=len(P))
        c = random.uniform(tmg.COEFF_C_MIN, tmg.COEFF_C_MAX)
        ar_coef[i] = a
        # y[0] = 0, y[t] = a y[t-1] + b . P[:, t] + c   (t >= 1)
        y0, y0n = np.zeros(seq_len), np.zeros(seq_len)
        y0[1:] = lfilter([1.0], [1.0, -a], b @ np.asarray(P)[:, 1:] + c)
        y0n[1:] = lfilter([1.0], [1.0, -a], b @ np.asarray(Pn)[:, 1:] + c)
        mean = np.mean(y0)
        y0, y0n = y0 - mean, y0n - mean
        if np.any(np.abs(y0) >= tmg.SCALE_THRESHOLD):
            sc = np.max(np.abs(y0)) / tmg.SCALE_THRESHOLD
            y0, y0n = y0 / sc, y0n / sc
        alpha = random.uniform(tmg.ALPHA_MIN, tmg.ALPHA_MAX)
        y = alpha * y0 + (1 - alpha) * X[:, i]
        yn = alpha * y0n + (1 - alpha) * Xn[:, i]
        if i in endo and not endo[i]:
            anom_ts[i] = alpha * y0 + (1 - alpha) * anom_ts[i]
        if ACTIVATE_FUN and i not in endo:
            y, yn = tmg.activate(y, yn)
        X[:, i], Xn[:, i] = y, yn

    for r in roots:
        if not endo[r]:
            X[:, r] = anom_ts[r]
    return dict(X=X, Xn=Xn, dag=dag, roots=roots, endogenous=endo, root_labels=root_labels,
                timercd_labels=timercd_labels, edge_lag=edge_lag, ar_coef=ar_coef, root_kind=root_kind)


def path_delay(g, root):
    """{descendant: delay of the effect in ticks}: edge lags summed along the longest-delay path."""
    dag, delay = g["dag"], {root: 0}
    for n in nx.topological_sort(dag):
        par = [p for p in dag.predecessors(n) if p in delay]
        if n != root and par:
            delay[n] = max(delay[p] + g["edge_lag"][(p, n)] for p in par)
    del delay[root]
    return delay


def channel_labels(g, seq_len):
    """
    (T, N) labels 0/1/2 from the bookkeeping of multivariate():
      root (1)       the root's anomaly window(s) = their labels before the lag extension
      descendant (2) endogenous only, every channel downstream of the root: from the first to the last tick
                     (from the root's onset on) where |anomalous - clean| > EFFECT_TAU * std(clean channel)
    """
    N = g["X"].shape[1]
    lab = np.zeros((seq_len, N), dtype=np.int64)
    sev = np.abs(g["X"] - g["Xn"]) / np.maximum(g["Xn"].std(0), 1e-8)
    n_desc, n_visible, max_lag = 0, 0, 0
    for root in g["roots"]:
        if not g["endogenous"][root]:
            continue
        onset = int(np.flatnonzero(g["root_labels"][root])[0])
        delay = path_delay(g, root)
        n_desc += len(delay)
        for d, lag in delay.items():
            moved = np.flatnonzero(sev[onset:, d] > EFFECT_TAU)
            if moved.size:
                lab[onset + moved[0]:onset + moved[-1] + 1, d] = 2
                n_visible += 1
                max_lag = max(max_lag, lag)
    for root in g["roots"]:
        lab[g["root_labels"][root] == 1, root] = 1          # root cause wins over descendant
    return lab, dict(n_descendants=n_desc, n_visible=n_visible, max_lag=max_lag)


def sample_one(rng: np.random.Generator, seq_len: int, max_channels: int, anomalous: bool | None = None,
               min_channels: int = MIN_NODES, max_nodes: int = MAX_NODES):
    """One sample: x, y (F,L) padded to max_channels, channel mask (F,), metadata.
    anomalous=None: anomalous with ANOMALY_SAMPLE_RATIO (their anomaly_sample_ratio, default 0.5).
    Number of channels uniform in [min_channels, min(max_nodes, max_channels)] (their num_nodes)."""
    # their code draws from the global `random` / `np.random` state: seed both from rng
    random.seed(int(rng.integers(2**63)))
    np.random.seed(int(rng.integers(2**32)))
    n_ch = int(rng.integers(min_channels, min(max_nodes, max_channels) + 1))
    if anomalous is None:
        anomalous = bool(rng.random() < ANOMALY_SAMPLE_RATIO)
    with contextlib.redirect_stdout(io.StringIO()):     # extend_labels prints overlap warnings
        g = multivariate(seq_len, n_ch)
    if anomalous:
        x_all = g["X"]
        labels, info = channel_labels(g, seq_len)
        timercd = g["timercd_labels"]
    else:                                               # their clean samples: normal series, no labels
        x_all = g["Xn"]
        labels = np.zeros((seq_len, n_ch), dtype=np.int64)
        info = dict(n_descendants=0, n_visible=0, max_lag=0)
        timercd = np.zeros(seq_len, dtype=int)

    perm = rng.permutation(n_ch)
    inv = np.argsort(perm)
    x = np.zeros((max_channels, seq_len), dtype=np.float32)
    y = np.zeros((max_channels, seq_len), dtype=np.int64)
    cm = np.zeros(max_channels, dtype=bool)
    x[:n_ch] = x_all.T[perm]
    y[:n_ch] = labels.T[perm]
    cm[:n_ch] = True
    events = []
    if anomalous:
        for r in g["roots"]:
            for s_, e_ in _runs(g["root_labels"][r] == 1):
                events.append(dict(root=int(inv[r]), start=int(s_), length=int(e_ - s_),
                                   kind=",".join(g["root_kind"][r]), endogenous=bool(g["endogenous"][r]),
                                   lagged=True, max_lag=info["max_lag"], n_visible=info["n_visible"]))
    meta = dict(source="timercd", n_channels=n_ch, anomalous=anomalous, events=events,
                timercd_labels=timercd, **info)
    return x, y, cm, meta


def generate(rng: np.random.Generator, n: int, seq_len: int, max_channels: int):
    """n samples of one length: x, y (B,F,L), channel mask (B,F) as tensors, list of metadata."""
    import torch
    xs, ys, cms, metas = [], [], [], []
    while len(xs) < n:
        try:
            x, y, cm, meta = sample_one(rng, seq_len, max_channels)
        except (ValueError, RuntimeError, FloatingPointError, IndexError) as exc:
            print(f"generator retry: {type(exc).__name__}: {exc}", flush=True)
            continue
        if not np.isfinite(x).all():
            continue
        xs.append(x), ys.append(y), cms.append(cm), metas.append(meta)
    return (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)),
            torch.from_numpy(np.stack(cms)), metas)
