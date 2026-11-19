"""Standalone evaluator for the external root-cause benchmark (no torch needed; numpy + scikit-learn).

Plug in your method as a function  score(x: float32 (T, C)) -> float (T, C)  root-cause score per cell (higher = more
likely root cause; e.g. an anomaly score if the method has no root-cause output). It must not use labels.

    python eval_external.py --data data --method dev --out results/dev         # built-in baseline, sanity check
    python eval_external.py --data data --method my_module:my_score --out results/mine [--datasets swat_a1 dotime_wide]

Writes <out>/<dataset>.json (per-sample metrics) and <out>/summary.json, and prints a table. The metric code (hit_curve,
hyper_miss, random_curve) is copied verbatim from our rca_eval20.py, so the numbers are directly comparable with
reference/rootrcd_tables.txt and reference/rootrcd_metrics.csv.

Metrics per sample (mean over samples):
  CH@k     = 1[ any true root channel among the top-k channels ], channel score = max over time of the cell score
  CellH@k  = 1[ any root cell among the top-k cells (t, c) ]
  rootAP   = average precision of the cell scores, root cells vs all other cells
Ties count as the expected value under random tie breaking; k > number of channels counts as a hit.
"""
import argparse, importlib, json, os, sys
from pathlib import Path
import numpy as np

CELL_K = 100
DATASETS = ("causrca_probe", "causrca_hydraulics", "causrca_coolant",
            "aerca_linear_ad1", "aerca_linear_ad10", "aerca_nonlinear_ad1",
            "aerca_lorenz96_ad1", "aerca_lorenz96_ad10", "aerca_lotka_volterra_ad1", "aerca_lotka_volterra_ad10",
            "swat_a1", "dotime_wide")


def samples(data, dataset):
    """yield name, x (T, C) float32, root (T, C) bool"""
    parts = sorted(Path(data).glob(f"{dataset}.part*.npz"), key=lambda f: int(f.stem.rsplit("part", 1)[1]))
    if dataset.startswith("aerca_"):           # large AERCA files are split by samples into <dataset>.part<i>.npz
        for f in parts or [Path(data) / f"{dataset}.npz"]:
            z = np.load(f, allow_pickle=False)
            for x, root, i in zip(z["x"], z["root"], z["idx"]):
                yield f"{dataset}_{int(i):04d}", x, root
        return
    z = np.load(Path(data) / f"{dataset}.npz", allow_pickle=False)
    for n in z["names"]:
        n = str(n)
        yield (n if n.startswith(dataset) else f"{dataset}_{n}"), z[f"x__{n}"], z[f"root__{n}"]


# ---------------------------------------------------------------- metrics (verbatim from rca_eval20.py)
def hit_curve(values, positive, kmax):
    """expected 1[TopK(values) ∩ positive != {}] for k = 1..kmax, ties broken uniformly at random"""
    v, pos = values.ravel(), positive.ravel()
    n = v.size; kmax = min(kmax, n)
    order = np.argsort(-v, kind="stable")
    vs, ps = v[order], pos[order]
    # tie groups in sorted order
    starts = np.r_[0, np.flatnonzero(np.diff(vs) != 0) + 1]; ends = np.r_[starts[1:], n]
    out = np.empty(kmax)
    above_hit = False
    for s, e in zip(starts, ends):
        if s >= kmax:
            break
        g, m = e - s, int(ps[s:e].sum())
        for k in range(s + 1, min(e, kmax) + 1):
            if above_hit:
                out[k - 1] = 1.0; continue
            d = k - s                                   # draws from this tie group
            out[k - 1] = 1.0 - hyper_miss(g, m, d)
        above_hit = above_hit or m > 0
    return out


def hyper_miss(n, m, k):
    """P(no positive in k draws without replacement from n items with m positives)"""
    if m == 0:
        return 1.0
    if k > n - m:
        return 0.0
    i = np.arange(k)
    return float(np.exp(np.sum(np.log((n - m - i) / (n - i)))))


def random_curve(n, m, kmax):
    return np.array([1.0 - hyper_miss(n, m, k) for k in range(1, min(kmax, n) + 1)])

def dev(x):
    """largest-deviation baseline: robust z w.r.t. the median / MAD of the first 20% of the sample"""
    x = np.nan_to_num(np.asarray(x, np.float64))
    ref = x[:max(2, len(x) // 5)]
    med = np.median(ref, 0)
    mad = 1.4826 * np.median(np.abs(ref - med), 0)
    return np.abs(x - med) / (mad + 0.1 * x.std(0) + 1e-6)


def evaluate(s, root):
    from sklearn.metrics import average_precision_score
    s = np.nan_to_num(np.asarray(s, np.float64), nan=-np.inf)
    s = np.where(np.isfinite(s), s, np.nanmin(np.where(np.isfinite(s), s, np.inf)) - 1)
    C = root.shape[1]; chan = root.any(0)
    ch, cell = hit_curve(s.max(0), chan, C), hit_curve(s, root, CELL_K)
    rch, rcell = random_curve(C, int(chan.sum()), C), random_curve(root.size, int(root.sum()), CELL_K)
    r = {"C": C, "T": root.shape[0], "n_roots": int(chan.sum()), "rootAP": float(average_precision_score(root.ravel(), s.ravel())),
         "rootAP_random": float(root.mean())}
    for k in (1, 3, 5, 10):
        r[f"CH@{k}"] = float(ch[k - 1]) if k <= C else 1.0
        r[f"CH@{k}_random"] = float(rch[k - 1]) if k <= C else 1.0
    for k in (1, 10, 50, 100):
        r[f"CellH@{k}"] = float(cell[min(k, len(cell)) - 1]); r[f"CellH@{k}_random"] = float(rcell[min(k, len(rcell)) - 1])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--method", default="dev", help="'dev' or module:function (module importable from cwd)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    a = ap.parse_args()
    if a.method == "dev":
        fn = dev
    else:
        sys.path.insert(0, os.getcwd()); m, f = a.method.split(":"); fn = getattr(importlib.import_module(m), f)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ = {}
    for ds in a.datasets:
        if not any(Path(a.data).glob(f"{ds}.npz")) and not any(Path(a.data).glob(f"{ds}.part*.npz")):
            print(f"{ds}: no data, skipped"); continue
        rows = {}
        for name, x, root in samples(a.data, ds):
            s = np.asarray(fn(x), np.float64)
            assert s.shape == root.shape, (name, s.shape, root.shape)
            rows[name] = evaluate(s, root)
        (out / f"{ds}.json").write_text(json.dumps(rows, indent=1))
        keys = [k for k in next(iter(rows.values())) if k not in ("C", "T", "n_roots")]
        summ[ds] = {"n": len(rows), **{k: float(np.mean([r[k] for r in rows.values()])) for k in keys}}
        d = summ[ds]
        print(f"{ds:28s} n={d['n']:5d}  CH@1 {d['CH@1']:.3f} (rand {d['CH@1_random']:.3f})  CH@3 {d['CH@3']:.3f}  "
              f"CellH@10 {d['CellH@10']:.3f} (rand {d['CellH@10_random']:.3f})  rootAP {d['rootAP']:.3f} (rand {d['rootAP_random']:.4f})", flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
