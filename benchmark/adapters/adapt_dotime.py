"""DoTime dot-Wide-v1 v1.0.0 (Zenodo 10.5281/zenodo.23095147, record 23095148, shard-0000 md5 837411e6...) -> RCA samples.

Predeclared subset: the first N (=1000) episodes of shard-0000 (in file order).
x = x_int (interventional arm, (length, n_vars) row-major), released columns only (hidden u* are not in the data).
root = intervention targets over the intervention times. Mapping check per episode (else dropped, logged):
  * hard/scalar: x_int[times, target] equals the intervention value for every target (=> targets index the RELEASED columns),
  * soft or time-varying: every target differs between the arms inside the window, and the first tick where the arms
    differ involves a target (the effect starts at the target),
  * x_obs and x_int bit-identical before the first intervention time (shared-noise counterfactual pair),
  * no divergence flag, finite values, 2 <= n_vars <= 74.
anom = root (descendant effects are not labelled).

    python adapters/adapt_dotime.py <shard parquet> <out dir> [N]
"""
import json, sys
import numpy as np
import pyarrow.parquet as pq


def first_diff(a, b):
    d = np.flatnonzero((a != b).any(1))
    return d[0] if len(d) else 0


def main(path, out, N=1000):
    f = pq.ParquetFile(path)
    rows, keep, drop = [], {}, {}
    for b in f.iter_batches(batch_size=200):
        rows += b.to_pylist()
        if len(rows) >= N:
            break
    rows = rows[:N]
    X, R, XO, info = [], [], [], []
    for i, r in enumerate(rows):
        T, C = r["length"], r["n_vars"]
        xi = np.asarray(r["x_int"], np.float64).reshape(T, C); xo = np.asarray(r["x_obs"], np.float64).reshape(T, C)
        iv, md = json.loads(r["intervention_json"]), json.loads(r["metadata_json"])
        tg, tt = iv["targets"], np.asarray(iv["times"])
        why = None
        kind = f"{iv.get('intervention_type')}/{iv['values'].get('kind')}"
        if md.get("diverged"):
            why = "diverged"
        elif not (2 <= C <= 74):
            why = "channels out of range"
        elif not (np.isfinite(xi).all() and np.isfinite(xo).all()):
            why = "non-finite"
        elif len(md["latent"]["columns"]) != C:
            why = "column list length != n_vars"
        elif not all(0 <= t < C for t in tg) or tt.max() >= T:
            why = "target/time index out of range"
        elif not np.array_equal(xi[:tt.min()], xo[:tt.min()]):
            why = "arms differ before onset"
        elif kind == "hard/scalar" and not np.allclose(xi[np.ix_(tt, tg)], iv["values"]["data"], atol=1e-5):
            why = "hard: x_int at target/times != intervention value (mapping unresolved)"
        elif kind != "hard/scalar" and not all((xi[tt, t] != xo[tt, t]).any() for t in tg):
            why = "soft/time-varying: a target never differs between arms in the window (mapping unresolved)"
        elif kind != "hard/scalar" and not set(np.flatnonzero((xi[first_diff(xi, xo)] != xo[first_diff(xi, xo)]))) & set(tg):
            why = "soft/time-varying: first divergence does not involve a target (mapping unresolved)"
        if why:
            drop.setdefault(why, []).append(i); continue
        root = np.zeros((T, C), bool); root[np.ix_(tt, tg)] = True
        X.append(xi.astype(np.float32)); XO.append(xo.astype(np.float32)); R.append(root)
        info.append(dict(i=i, T=T, C=C, n_roots=len(tg), roots=[md["latent"]["columns"][t] for t in tg],
                         start=int(tt.min()), end=int(tt.max()), kind=kind, n_hidden=len(md["latent"]["hidden"])))
    names = np.array([f"dotwide_{d['i']:05d}" for d in info])
    np.savez_compressed(f"{out}/dotime_wide.npz", names=names,
                        **{f"x__{n}": x for n, x in zip(names, X)}, **{f"root__{n}": r for n, r in zip(names, R)},
                        **{f"xobs__{n}": x for n, x in zip(names, XO)})
    C = np.array([d["C"] for d in info]); nr = np.array([d["n_roots"] for d in info])
    L = np.array([d["end"] - d["start"] + 1 for d in info])
    summ = dict(n_read=len(rows), kept=len(info), dropped={k: len(v) for k, v in drop.items()},
                C_range=[int(C.min()), int(C.max())], C_median=float(np.median(C)), T=sorted({d["T"] for d in info}),
                roots_per_sample=dict(zip(*map(lambda a: a.tolist(), np.unique(nr, return_counts=True)))),
                kinds={k: sum(d["kind"] == k for d in info) for k in sorted({d["kind"] for d in info})},
                window_len_median=float(np.median(L)), window_len_range=[int(L.min()), int(L.max())])
    print(summ)
    json.dump(dict(summary=summ, dropped=drop, kept=info), open(f"{out}/dotime_audit.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
