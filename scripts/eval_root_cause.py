#!/usr/bin/env python3
"""Root-cause localization (paper, Sec. 5): CH@k and CellH@k of RootRCD and of the baselines.

    python scripts/eval_root_cause.py score   CHECKPOINT DATASET OUTDIR [--shard i --nshards n] [--window 5000] [--norm window]
    python scripts/eval_root_cause.py summary OUTDIR        -> OUTDIR/<dataset>_curves.npz, OUTDIR/summary.json

DATASET: cats | circa | rcaeval (real, see rootrcd/datasets.py) | timercd | legacy | butterfly | chaotic (synthetic
benchmarks) | a benchmark .npz. Scoring skips samples that are already done, so it can be restarted and sharded.

Scorers (cell score -> channel score = max over time):
  rootrcd       P(root cause)
  rootrcd_anom  P(root cause) + P(descendant): a detection-only ranking, for reference
  zmax          most deviating channel: |z| with every channel z-scored over the whole series (model free)
  rand_all      uniform random over all channels / cells (exact expectation)
  rand_anom     ORACLE: uniform random over the ground-truth anomalous channels / cells
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootrcd.datasets import samples  # noqa: E402
from rootrcd.metrics import CELL_K, hit_curve, most_deviating, pad_curves, random_curve  # noqa: E402

SCORERS = ("rootrcd", "rootrcd_anom", "zmax", "rand_all", "rand_anom")


def evaluate(p, a, raw, root, anom):
    n_ch = root.shape[1]
    chan_root = root.any(0)
    res = {}
    for name, s in (("rootrcd", p), ("rootrcd_anom", a), ("zmax", most_deviating(raw))):
        res[name] = (hit_curve(s.max(0), chan_root, n_ch), hit_curve(s, root, CELL_K))
    res["rand_all"] = (random_curve(n_ch, int(chan_root.sum()), n_ch),
                       random_curve(root.size, int(root.sum()), CELL_K))
    chan_anom = anom.any(0)
    cell_anom = anom & chan_anom[None, :]
    res["rand_anom"] = (random_curve(int(chan_anom.sum()), int((chan_root & chan_anom).sum()), n_ch),
                        random_curve(int(cell_anom.sum()), int((root & cell_anom).sum()), CELL_K))
    return res


def cmd_score(o):
    out = Path(o.outdir) / Path(o.dataset).stem
    out.mkdir(parents=True, exist_ok=True)
    model = None
    for i, (name, raw, root, anom) in enumerate(samples(o.dataset)):
        f = out / f"{name}.npz"
        if i % o.nshards != o.shard or f.exists():
            continue
        if model is None:
            import torch
            from rootrcd.inference import load_checkpoint, predict
            model = load_checkpoint(o.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
        p, a = predict(model, raw, window=o.window, norm=o.norm)
        res = evaluate(p, a, raw, root, anom)
        tmp = str(f) + ".tmp.npz"
        np.savez_compressed(tmp, p=p.astype(np.float16), a=a.astype(np.float16), root=root, anom=anom,
                            n_ch=root.shape[1], **{f"ch_{k}": v[0] for k, v in res.items()},
                            **{f"cell_{k}": v[1] for k, v in res.items()})
        os.replace(tmp, f)
        print(name, {k: (round(float(v[0][0]), 3), round(float(v[1][min(9, len(v[1]) - 1)]), 3)) for k, v in res.items()},
              flush=True)


def cmd_summary(o):
    outdir, summary = Path(o.outdir), {}
    for d in sorted(p for p in outdir.iterdir() if p.is_dir()):
        files = sorted(d.glob("*.npz"))
        if not files:
            continue
        zs = [dict(np.load(f)) for f in files]
        nmax = max(int(z["n_ch"]) for z in zs)
        curves = {"names": np.array([f.stem for f in files]), "n_ch": np.array([int(z["n_ch"]) for z in zs])}
        summary[d.name] = {"n_samples": len(zs)}
        for s in SCORERS:
            ch, cell = pad_curves([z[f"ch_{s}"] for z in zs], nmax), pad_curves([z[f"cell_{s}"] for z in zs], CELL_K)
            curves[f"ch_{s}"], curves[f"cell_{s}"] = ch, cell
            summary[d.name][s] = {**{f"CH@{k}": float(ch[:, k - 1].mean()) for k in (1, 3, 5, 10) if k <= nmax},
                                  **{f"CellH@{k}": float(cell[:, k - 1].mean()) for k in (1, 10, 50, 100)}}
        np.savez_compressed(outdir / f"{d.name}_curves.npz", **curves)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    for ds, d in summary.items():
        keys = list(d["rootrcd"])
        print(f"\n{ds} ({d['n_samples']} samples)\n{'':14s}" + "".join(f"{k:>10s}" for k in keys))
        for s in SCORERS:
            print(f"{s:14s}" + "".join(f"{d[s][k]:10.3f}" for k in keys))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("checkpoint")
    s.add_argument("dataset")
    s.add_argument("outdir")
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--nshards", type=int, default=1)
    s.add_argument("--window", type=int, default=5000)
    s.add_argument("--norm", choices=["window", "series", "none"], default="window")
    sub.add_parser("summary").add_argument("outdir")
    o = ap.parse_args()
    cmd_score(o) if o.cmd == "score" else cmd_summary(o)
