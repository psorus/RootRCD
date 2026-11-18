#!/usr/bin/env python3
"""Anomaly detection on the synthetic benchmarks (paper, Sec. 5): VUS-PR / VUS-ROC of the time-level score
(max over channels of P(anomaly)), per series, averaged over the series that contain an anomaly.

    python scripts/eval_synthetic.py CHECKPOINT OUT.json [timercd legacy butterfly chaotic | bench.npz ...] [-j 8]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootrcd.datasets import SYNTHETIC, samples  # noqa: E402
from rootrcd.metrics import vus  # noqa: E402


def _vus(args):
    return vus(*args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("benchmarks", nargs="*", default=list(SYNTHETIC))
    ap.add_argument("-j", "--jobs", type=int, default=4, help="processes for VUS (it is slow: seconds per series)")
    o = ap.parse_args()
    import torch
    from rootrcd.inference import anomaly_scores, load_checkpoint
    model = load_checkpoint(o.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    for b in o.benchmarks:
        from rootrcd import datasets
        items = [(anomaly_scores(model, raw), anom.any(1)) for _, raw, _, anom in
                 datasets.benchmark(datasets.BENCH_ROOT / f"synthetic_{b}.npz" if b in SYNTHETIC else b, root_only=False)]
        items = [(s, y) for s, y in items if y.any()]
        with Pool(o.jobs) as pool:
            v = np.array(pool.map(_vus, items, chunksize=4))
        res[Path(b).stem] = {"VUS-PR": float(v[:, 0].mean()), "VUS-ROC": float(v[:, 1].mean()), "n": len(v)}
        print(b, res[Path(b).stem], flush=True)
    Path(o.out).write_text(json.dumps(res, indent=1))
