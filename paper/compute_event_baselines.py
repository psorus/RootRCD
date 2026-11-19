"""Event-level root-channel hit@k (k = 1, 5, 10) of the trivial baselines on partbench2, with the student's protocol
(score.py, window-matrix-1a2e25c674b0): per event, channels ranked by their max score inside the annotated event
interval, hit = expected value under random tie breaking. most deviating = |z|, z per channel over the whole series
(rca_eval20.series_norm: ddof=1, +1e-4); random = exact expectation min(1, k / C).
Writes data/event_baselines.csv (split, model, events, ev_hit1, ev_hit5, ev_hit10 in percent)."""
import csv, sys
from pathlib import Path
import numpy as np

KS = (1, 5, 10)


def hit(scores, root, k):
    v = scores[root]; higher = int((scores > v).sum()); tied = int((scores == v).sum())
    return max(0.0, min(1.0, (k - higher) / tied))


def main(pb_dir, out):
    rows = []
    for s in ("timercd", "legacy", "butterfly", "chaotic"):
        z = np.load(Path(pb_dir) / f"partbench2_{s}.npz")
        x, masks, counts = z["x"], z["mask"], z["n_anomalies"]
        er, es, el = z["event_root"], z["event_start"], z["event_length"]
        hz = {k: [] for k in KS}; hr = {k: [] for k in KS}
        for i in range(len(x)):
            m = masks[i]; xi = x[i][:, m].astype(np.float64)
            zi = np.abs((xi - xi.mean(0)) / (xi.std(0, ddof=1) + 1e-4))
            C = int(m.sum())
            for e in range(counts[i]):
                ch = int(m[:int(er[i, e])].sum()); a, b = int(es[i, e]), int(es[i, e]) + int(el[i, e])
                vals = zi[a:b].max(0)
                for k in KS:
                    hz[k].append(hit(vals, ch, k)); hr[k].append(min(1.0, k / C))
        for name, h in (("zmax", hz), ("rand_all", hr)):
            rows.append(dict(split=s, model=name, events=len(h[1]), **{f"ev_hit{k}": 100 * float(np.mean(h[k])) for k in KS}))
        print(rows[-2], rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:3])
