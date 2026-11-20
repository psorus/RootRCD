"""Mean CH@k / CellH@k curves for every method and dataset.

Sources
  model     results/rca20/<config>/<ds>_curves.npz, scorer "train20" (= the model's root prob, for every config)
  baselines same files: rand_all (random channel/cell), rand_pred (random among cells the model flags),
            train20_anom (model's anomaly prob instead of root prob); data/baseline: zmax (max |z|, compute_baseline.py)
  competitors (TimeRCD, DADA, ...): drop data/competitors/<Method>/<ds>_curves.npz with arrays
            ch_<Method> (samples x channels) and cell_<Method> (samples x 100), same format as rca20 curves
            (k > n_channels padded with the last value). They are picked up automatically.
"""
import numpy as np
from style import *

SYN = ["pb2_timercd", "pb2_legacy", "pb2_butterfly", "pb2_chaotic"]
REAL = ["cats", "circa", "rcaeval"]
DS_NAME = {"pb2_timercd": PRIORS["timercd"], "pb2_legacy": "Composite", "pb2_butterfly": "Amplifying",
           "pb2_chaotic": "Chaotic", "syn": "Synthetic (mix)", "cats": "CATS", "circa": "CIRCA", "rcaeval": "RCAEval"}
SYN_W = {f"pb2_{p}": w for p, w in MIX.items()}

# method -> (label, colour, linestyle, marker); fixed, never re-assigned when methods are added/removed
METHODS = {
    "ours":      ("Ours", BLUE, "-", "o"),
    "TimeRCD":   ("TimeRCD", ORANGE, "-", "s"),
    "DADA":      ("DADA", AQUA, "-", "D"),
    "ours_anom": ("Ours (anomaly prob.)", VIOLET, "-", "^"),
    "zmax":      ("most deviating channel", INK2, "--", "v"),
    "rand_pred": ("random (flagged)", MUTED, "-.", None),
    "rand_all":  ("random", MUTED, ":", None),
}


def _file(method, ds, config="train20"):
    if method in ("ours", "ours_anom", "rand_all", "rand_pred"):
        return TFM / f"results/rca20/{config}/{ds}_curves.npz", \
            {"ours": "train20", "ours_anom": "train20_anom"}.get(method, method)
    if method == "zmax":
        return ROOT / f"data/baseline/{ds}_curves.npz", "zmax"
    return ROOT / f"data/competitors/{method}/{ds}_curves.npz", method


def curve(method, ds, kind="ch", config="train20"):
    """mean curve (k = 1..K) or None if unavailable; ds='syn' = mixture-weighted mean over the 4 priors"""
    if ds == "syn":
        cs = [curve(method, d, kind, config) for d in SYN]
        if any(c is None for c in cs):
            return None
        n = min(len(c) for c in cs)
        return sum(SYN_W[d] * c[:n] for d, c in zip(SYN, cs))
    f, key = _file(method, ds, config)
    if not f.exists():
        return None
    z = np.load(f)
    return z[f"{kind}_{key}"].mean(0)


def available(ds, methods=METHODS):
    return [m for m in methods if curve(m, ds) is not None]
