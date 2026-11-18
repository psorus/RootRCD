"""Loaders for the evaluation data. Every loader yields (name, raw (T, C) float32, root (T, C) bool, anom (T, C) bool):
root = root-cause cells, anom = anomalous cells (root cause or affected).

Synthetic benchmarks (scripts/make_benchmark.py): dense labels 0 normal / 1 root cause / 2 descendant; only samples
with a root cause are used for root-cause localization.

Real-world root-cause data (paper, Sec. 5), read from RCA_ROOT (default data/rca, or env ROOTRCD_RCA_DATA):
  CATS     meta/reference/3.json (5000-tick blocks), meta/labels.json["cats_events"], inputs/cats-v2/data.csv;
           root cause = root channel over the event interval, anomalous = root + affected channels
  CIRCA    meta/reference/7.json (100 cases x 4000 ticks x 50 channels), inputs/rca_circa.zip;
           root cause = root channel from the injection (tick 3000) to the end, anomalous = all channels after it
  RCAEval  meta/labels.json["rcaeval"] (123 RE1-OB cases), inputs/re1ob/<case>.parquet;
           root cause = every metric channel of the root-cause service from the injection to the end
CIRCA and RCAEval have no affected-channel labels, so "anomalous" there is every channel after the injection.
"""
from __future__ import annotations

import ast
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np

import rootrcd

RCA_ROOT = Path(os.environ.get("ROOTRCD_RCA_DATA", rootrcd.REPO_ROOT / "data" / "rca"))
BENCH_ROOT = rootrcd.REPO_ROOT / "data" / "benchmarks"
REAL = ("cats", "circa", "rcaeval")
SYNTHETIC = ("timercd", "legacy", "butterfly", "chaotic")


def benchmark(path, root_only: bool = True):
    z = np.load(path, allow_pickle=False)
    X, Lb, M = z["x"], z["labels"], z["mask"]
    stem = Path(path).stem
    for i in range(len(X)):
        lab = Lb[i][:, M[i]]
        if (lab == 1).any() or not root_only:
            yield f"{stem}_{i:04d}", X[i][:, M[i]], lab == 1, lab > 0


def cats(root=RCA_ROOT):
    import pandas as pd
    meta = Path(root) / "meta"
    labels = json.loads((meta / "labels.json").read_text())
    cols = json.loads((meta / "cats_columns.json").read_text())
    todo = []
    for r in json.loads((meta / "reference/3.json").read_text())["records"]:
        if r["calibration"]:
            continue
        rc = np.zeros(r["shape"], bool)
        anom = np.zeros(r["shape"], bool)
        for e in labels["cats_events"]:
            s, t = max(r["start"], e["start"]), min(r["end"], e["end"])
            if s >= t:
                continue
            aff = e["affected"]
            if isinstance(aff, str):
                aff = ast.literal_eval(aff) if aff.strip().startswith("[") else [aff.strip()]
            reg = slice(s - r["start"], t - r["start"])
            for a in aff:
                if a in cols:
                    anom[reg, cols.index(a)] = True
            rc[reg, cols.index(e["root"])] = True
        if rc.any():
            todo.append((r, rc, anom | rc))
    raw = pd.read_csv(Path(root) / "inputs/cats-v2/data.csv", usecols=cols, dtype=np.float32)[cols].to_numpy()
    for r, rc, anom in todo:
        yield f"cats_{r['id']}", raw[r["start"]:r["end"]], rc, anom


def circa(root=RCA_ROOT):
    import pandas as pd
    recs = json.loads((Path(root) / "meta/reference/7.json").read_text())["records"]
    with zipfile.ZipFile(Path(root) / "inputs/rca_circa.zip") as z:
        for r in recs:
            ch, graph, case = r["id"].split("_")
            pre = f"rca_circa/{ch}/{graph}/cases/{case}/"
            raw = pd.read_csv(io.BytesIO(z.read(pre + "data.csv"))).to_numpy(dtype=np.float32)
            rc, onset = int(z.read(pre + "root_cause.txt")), int(z.read(pre + "injection_time.txt"))
            root_cells = np.zeros(raw.shape, bool)
            root_cells[onset:, rc] = True
            anom = np.zeros(raw.shape, bool)
            anom[onset:, :] = True
            yield f"circa_{r['id']}", raw, root_cells, anom


def rcaeval(root=RCA_ROOT):
    import pandas as pd
    for r in json.loads((Path(root) / "meta/labels.json").read_text())["rcaeval"]["records"]:
        if not r["eligible"]:
            continue
        fr = pd.read_parquet(Path(root) / "inputs/re1ob" / (r["case"] + ".parquet"))[r["columns"]]
        raw = fr.replace([np.inf, -np.inf], np.nan).ffill().fillna(0).to_numpy(dtype=np.float32)
        svc = np.array([c.rsplit("_", 1)[0] for c in r["columns"]])
        onset = r["normal_ticks"]
        root_cells = np.zeros(raw.shape, bool)
        root_cells[onset:, svc == r["root_cause_service"]] = True
        anom = np.zeros(raw.shape, bool)
        anom[onset:, :] = True
        yield f"rcaeval_{r['case']}", raw, root_cells, anom


def samples(dataset: str):
    """dataset: cats | circa | rcaeval | timercd | legacy | butterfly | chaotic | path to a benchmark .npz"""
    if dataset in REAL:
        return globals()[dataset]()
    if dataset in SYNTHETIC:
        return benchmark(BENCH_ROOT / f"synthetic_{dataset}.npz")
    return benchmark(dataset)
