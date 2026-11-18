#!/usr/bin/env python3
"""Anomaly detection on TSB-AD-M (paper, Table 1): the SMD, MSL, SMAP, PSM and SWaT series.

    python scripts/eval_anomaly_detection.py CHECKPOINT TSB_AD_M_DIR OUTDIR [--windows 5000] [--norm window]
        [--aggregation max] [--shard i --nshards n]

Each <TSB_AD_M_DIR>/<id>_<group>_..._<name>.csv (last column = label) gets OUTDIR/<id>_<group>_<name>.json with
all TSB-AD metrics (VUS-PR, AUC-PR, ...) and .npz with the scores. Series are split into windows of --windows
ticks (last window aligned to the end; several lengths are averaged); constant channels are left out of a window.
Shards are balanced by file size.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rootrcd  # noqa: E402,F401

GROUPS = ("SMAP", "SMD", "MSL", "PSM", "SWaT")


def to_json(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json(x) for x in obj]
    return obj


def my_files(data_dir, shard, nshards):
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv") and f.split("_")[1] in GROUPS)
    load, mine = [0] * nshards, []
    for f in sorted(files, key=lambda f: (-os.path.getsize(os.path.join(data_dir, f)), f)):
        i = load.index(min(load))
        load[i] += os.path.getsize(os.path.join(data_dir, f))
        if i == shard:
            mine.append(f)
    return sorted(mine)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("data_dir")
    ap.add_argument("outdir")
    ap.add_argument("--windows", default="5000", help="comma separated window lengths, scores are averaged")
    ap.add_argument("--norm", choices=["window", "series", "none"], default="window")
    ap.add_argument("--aggregation", choices=["max", "tick", "mean", "top3mean"], default="max")
    ap.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--nshards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    o = ap.parse_args()

    import pandas as pd
    import torch
    from tsb_ad_eval.metrics import get_metrics
    from rootrcd.inference import anomaly_scores, load_checkpoint

    os.makedirs(o.outdir, exist_ok=True)
    model = load_checkpoint(o.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    windows = tuple(int(w) for w in o.windows.split(","))
    for csv in my_files(o.data_dir, o.shard, o.nshards):
        p = csv.split("_")
        out = os.path.join(o.outdir, f"{p[0]}_{p[1]}_{p[3]}")
        if os.path.exists(out + ".json"):
            continue
        df = pd.read_csv(os.path.join(o.data_dir, csv))
        data, labels = df.iloc[:, :-1].values, df.iloc[:, -1].values
        t0 = time.time()
        scores = anomaly_scores(model, data, windows=windows, norm=o.norm, aggregation=o.aggregation)
        metrics = get_metrics(scores, labels)
        np.savez_compressed(out + ".npz", scores=scores, labels=labels)
        with open(out + ".json", "w") as f:
            json.dump(to_json(metrics), f, indent=2)
        print(f"{csv} {data.shape} VUS-PR {metrics['VUS-PR']:.4f} AUC-PR {metrics['AUC-PR']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
