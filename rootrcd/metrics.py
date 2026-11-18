"""Root-cause localization metrics (paper, Sec. 5).

    CH@k     = 1[ TopK_c(max_t p_tc) ∩ C != {} ]      channel hit: a root-cause channel among the k highest channels
    CellH@k  = 1[ TopK_(t,c)(p_tc) ∩ R != {} ]        cell hit: a root-cause cell among the k highest cells
Ties at the top-k boundary get the expected hit under uniform random tie breaking, so constant scores give
exactly the random baseline.
"""
from __future__ import annotations

import numpy as np

CELL_K = 100


def hyper_miss(n: int, m: int, k: int) -> float:
    """P(no positive in k draws without replacement from n items with m positives)."""
    if m == 0:
        return 1.0
    if k > n - m:
        return 0.0
    i = np.arange(k)
    return float(np.exp(np.sum(np.log((n - m - i) / (n - i)))))


def hit_curve(values, positive, kmax: int) -> np.ndarray:
    """Expected 1[TopK(values) ∩ positive != {}] for k = 1..min(kmax, n), ties broken uniformly at random."""
    v, pos = np.asarray(values).ravel(), np.asarray(positive).ravel()
    n = v.size
    kmax = min(kmax, n)
    order = np.argsort(-v, kind="stable")
    vs, ps = v[order], pos[order]
    starts = np.r_[0, np.flatnonzero(np.diff(vs) != 0) + 1]   # tie groups in sorted order
    ends = np.r_[starts[1:], n]
    out = np.empty(kmax)
    above_hit = False
    for s, e in zip(starts, ends):
        if s >= kmax:
            break
        g, m = e - s, int(ps[s:e].sum())
        for k in range(s + 1, min(e, kmax) + 1):
            out[k - 1] = 1.0 if above_hit else 1.0 - hyper_miss(g, m, k - s)
        above_hit = above_hit or m > 0
    return out


def random_curve(n: int, m: int, kmax: int) -> np.ndarray:
    """hit_curve of a uniformly random ranking of n items with m positives."""
    return np.array([1.0 - hyper_miss(n, m, k) for k in range(1, min(kmax, n) + 1)])


def most_deviating(raw) -> np.ndarray:
    """Model-free baseline cell score |z| (every channel z-scored over the whole series)."""
    x = np.asarray(raw, np.float64)
    return np.abs((x - x.mean(0)) / (x.std(0) + 1e-4))


def pad_curves(curves, length: int) -> np.ndarray:
    """Stack curves of different lengths; k beyond a sample's candidates keeps its last value (a hit)."""
    return np.stack([np.r_[c, np.full(length - len(c), c[-1] if len(c) else 0.0)] for c in curves])


def vus(score, label, sliding_window: int = 100) -> tuple[float, float]:
    """(VUS-PR, VUS-ROC) of a time-level score against binary tick labels: TSB-AD's generate_curve, as used by
    TimeRCD and by get_metrics (see scripts/eval_anomaly_detection.py)."""
    import rootrcd  # noqa: F401  (vendored tsb_ad_eval on sys.path)
    from tsb_ad_eval.basic_metrics import generate_curve
    r = generate_curve(np.asarray(label).astype(int), np.asarray(score, np.float64), sliding_window, "opt")
    return float(r[-1]), float(r[-2])
