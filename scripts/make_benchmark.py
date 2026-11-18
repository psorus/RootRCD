#!/usr/bin/env python3
"""Synthetic test benchmarks (paper, Sec. 5): 1000 series x 1000 ticks per prior, one file per prior.

    python scripts/make_benchmark.py timercd data/benchmarks/synthetic_timercd.npz
    python scripts/make_benchmark.py legacy  data/benchmarks/synthetic_legacy.npz   (also butterfly, chaotic)

  * timercd: the TimeRCD generator + channel labels; 20% clean, one anomaly (possibly an outlier burst =
    several root windows on one channel); its lag is always on (0..7 ticks per edge), so "delayed" is True
    for every anomalous sample
  * legacy (Composite) / butterfly (Amplifying) / chaotic: 0 / 1 / 2 anomalies (20/70/10%); exactly half of
    the samples are "delayed" (PriorConfig(lag_prob=1) / lag_prob=0 per sample)
  * extra: endogenous (timercd: anomaly propagates; others True), n_root_windows (timercd: an outlier
    burst is one anomaly with several root windows), event_* = one entry per root window, up to K = 8

Same keys / shapes / dtypes as synbench1.npz (make_benchmark.py), plus extra information.

  x                 float32 (N, T, F)  zero padded to F features
  mask              bool    (N, F)
  labels            int8    (N, T, F)  0 normal, 1 root cause, 2 descendant
  root_cause        int64   (N, 1)     root-cause channel of the first anomaly, -1 if none
                                       (synbench has at most one anomaly; all roots: event_root)
  contains_anomaly  bool    (N, 1)
  anomaly_features  bool    (N, F)
extra (per sample):
  delayed             bool  (N,)   lag on for this sample (half of them)
  n_anomalies         int64 (N,)   anomalies (events) in the sample, 0..5
  n_regions           int64 (N,)   contiguous runs of anomalous ticks (any channel labelled)
  n_anomalous_ticks   int64 (N,)   ticks with any label != 0
  n_anomalous_cells   int64 (N,)   (tick, channel) cells with label != 0
  n_root_ticks        int64 (N,)   ticks with a root-cause label
  min_window / max_window          int64 (N,)  shortest / longest root-cause window (event length), 0 if none
  min_region / max_region          int64 (N,)  shortest / longest run of anomalous ticks, 0 if none
  n_lagged_anomalies  int64 (N,)
  max_lag             int64 (N,)   largest descendant delay in ticks (0 if none)
  n_channels          int64 (N,)
  prior               str   (N,)   "<dag>_<base>_<structural>"
per anomaly (N, 5), padded with -1 / "":
  event_root, event_start, event_length, event_max_lag, event_n_descendants  int64
  event_lagged  int8 (1/0/-1)     event_kind  str
"""
import argparse
import multiprocessing as mp
import os
import sys
import warnings

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("source", choices=["legacy", "butterfly", "chaotic", "timercd"])
parser.add_argument("out")
parser.add_argument("--n", type=int, default=1000)
parser.add_argument("--seq_len", type=int, default=1000)
parser.add_argument("--max_features", type=int, default=75)
parser.add_argument("--seed", type=int, default=20261113)
parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", max(1, (os.cpu_count() or 2) - 2))))
opt = parser.parse_args()
sys.argv = sys.argv[:1]

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rootrcd import priors  # noqa: E402

K = 8


def runs(v):
    d = np.diff(np.r_[0, v.astype(np.int8), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return e - s


def work(job):
    idx, seed, delayed = job
    warnings.filterwarnings("ignore")
    import contextlib
    import io
    import torch
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    priors.seed_worker(int(rng.integers(2**31)))
    cfg = priors.PriorConfig(lag_prob=1.0 if delayed else 0.0)   # SCM priors only; timercd has its own lag
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(priors.MAX_SAMPLE_ATTEMPTS):
            try:
                x, y, cm, meta = priors.sample_one(rng, opt.seq_len, opt.max_features, opt.source, cfg=cfg)
            except (ValueError, RuntimeError, FloatingPointError):
                continue
            if np.isfinite(x).all():
                break
        else:
            raise RuntimeError("no usable sample")
    return idx, x.T.astype(np.float32), y.T.astype(np.int8), cm, meta


if __name__ == "__main__":
    priors.ensure_chaotic_bank()
    priors.load_chaotic_bank()
    N = opt.n
    ss = np.random.SeedSequence([opt.seed, ["legacy", "butterfly", "chaotic", "timercd"].index(opt.source)])
    seeds = ss.generate_state(N, dtype=np.uint64).tolist()
    delayed = np.zeros(N, dtype=bool)
    delayed[np.random.default_rng(ss.spawn(1)[0]).permutation(N)[:N // 2]] = True
    jobs = [(i, seeds[i], bool(delayed[i])) for i in range(N)]

    T, F = opt.seq_len, opt.max_features
    x = np.zeros((N, T, F), np.float32)
    labels = np.zeros((N, T, F), np.int8)
    mask = np.zeros((N, F), bool)
    metas = [None] * N
    with mp.get_context("fork").Pool(opt.workers) as pool:
        for k, (i, xi, yi, cmi, meta) in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            x[i], labels[i], mask[i], metas[i] = xi, yi, cmi, meta
            if k % 50 == 0:
                print(f"{k}/{N}", flush=True)

    anomaly_features = (labels != 0).any(axis=1)
    contains_anomaly = anomaly_features.any(axis=1, keepdims=True)
    tick_any = (labels != 0).any(axis=2)
    extra = {k: np.zeros(N, np.int64) for k in
             ["n_anomalies", "n_regions", "n_anomalous_ticks", "n_anomalous_cells", "n_root_ticks",
              "min_window", "max_window", "min_region", "max_region", "n_lagged_anomalies", "max_lag",
              "n_channels", "n_root_windows"]}
    ev = {k: np.full((N, K), -1, np.int64) for k in
          ["event_root", "event_start", "event_length", "event_max_lag", "event_n_descendants"]}
    event_lagged = np.full((N, K), -1, np.int8)
    event_kind = np.full((N, K), "", dtype="<U40")
    prior = np.empty(N, dtype="<U80")
    root_cause = np.full((N, 1), -1, np.int64)
    endogenous = np.zeros(N, bool)
    for i, m in enumerate(metas):
        es = m["events"][:K]
        if opt.source == "timercd":
            delayed[i] = bool(es)                        # their lag is always on
            endogenous[i] = bool(es) and es[0]["endogenous"]
        else:
            endogenous[i] = bool(es)
        r = runs(tick_any[i])
        lens = [e["length"] for e in es]
        extra["n_anomalies"][i] = int(bool(es)) if opt.source == "timercd" else len(es)
        extra["n_root_windows"][i] = len(m["events"])
        extra["n_regions"][i] = len(r)
        extra["n_anomalous_ticks"][i] = tick_any[i].sum()
        extra["n_anomalous_cells"][i] = (labels[i] != 0).sum()
        extra["n_root_ticks"][i] = (labels[i] == 1).any(axis=1).sum()
        extra["min_window"][i] = min(lens, default=0)
        extra["max_window"][i] = max(lens, default=0)
        extra["min_region"][i] = r.min() if len(r) else 0
        extra["max_region"][i] = r.max() if len(r) else 0
        extra["n_lagged_anomalies"][i] = sum(e["lagged"] for e in es)
        extra["max_lag"][i] = max([e["max_lag"] for e in es], default=0)
        extra["n_channels"][i] = m["n_channels"]
        prior[i] = m.get("prior", "timercd")
        for j, e in enumerate(es):
            ev["event_root"][i, j] = e["root"]
            ev["event_start"][i, j] = e["start"]
            ev["event_length"][i, j] = e["length"]
            ev["event_max_lag"][i, j] = e["max_lag"]
            ev["event_n_descendants"][i, j] = e.get("n_visible", 0)
            event_lagged[i, j] = int(e["lagged"])
            event_kind[i, j] = e["kind"]
        if es:
            root_cause[i, 0] = es[0]["root"]
        assert bool(es) == bool(contains_anomaly[i, 0]), (i, len(es), contains_anomaly[i, 0])
    if opt.source != "timercd":
        assert (extra["n_lagged_anomalies"][~delayed] == 0).all()

    os.makedirs(os.path.dirname(os.path.abspath(opt.out)), exist_ok=True)
    np.savez_compressed(opt.out, x=x, mask=mask, labels=labels, root_cause=root_cause,
                        contains_anomaly=contains_anomaly, anomaly_features=anomaly_features,
                        delayed=delayed, endogenous=endogenous, prior=prior, event_lagged=event_lagged, event_kind=event_kind,
                        **extra, **ev)
    print(f"wrote {opt.out}: {int(contains_anomaly.sum())}/{N} anomalous, {delayed.sum()} delayed, "
          f"anomalies/sample {extra['n_anomalies'].mean():.2f}, regions/sample {extra['n_regions'].mean():.2f}, "
          f"channels {extra['n_channels'].mean():.1f}")
