"""causRCA (Mehling et al. 2025, Zenodo 10.5281/zenodo.15876410, git causalgraph/causRCA @ d932ab7) -> RCA samples.

Per subsystem (probe / hydraulics / coolant), one sample per HIL fault run (data/dig_twin/exp_<g>/exp_*/run_*):
  * the fault CSV is an event log (time_s, node, value, type). Only the subsystem's own nodes (<g>_nodes.csv) are used,
    Alarm nodes are left out (fault indicators, not process variables), and only nodes that occur in that run's log
    (others are never observed). Values: True/False -> 1/0, numbers as float.
  * resampled to a fixed 10 Hz grid by sample-and-hold (value at tick t = last event with time_s <= t/10).
    Every used node has an event at time 0 in all runs (checked; a run where it does not is dropped, no back-fill).
  * root = manipulatedVars of the experiment (exp_*_description.json), cells with cause_start_at <= t/10 <= cause_end_at
    (causes.json, same run clock as time_s). anom = root (no descendant labels exist).
  * dropped (logged in the audit): manipulated variable not observed in the run, fewer than 2 channels, cause interval
    not inside the recording.

    python adapters/adapt_causrca.py <causRCA repo dir> <out dir>
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

HZ = 10


def to_float(v):
    if isinstance(v, str):
        if v in ("True", "False"):
            return float(v == "True")
    return float(v)


def run(src, out):
    os.makedirs(out, exist_ok=True)
    audit = {}
    for g in ("probe", "hydraulics", "coolant"):
        base = f"{src}/data/dig_twin/exp_{g}"
        nodes = pd.read_csv(f"{base}/{g}_nodes.csv")
        variables = [l for l, t in zip(nodes.label, nodes.type) if t != "Alarm"]
        data, au = {}, {"n_runs": 0, "dropped": {}, "kept": [], "variables": variables,
                        "alarms_excluded": [l for l, t in zip(nodes.label, nodes.type) if t == "Alarm"]}
        for d in sorted(glob.glob(f"{base}/exp_*/")):
            exp = os.path.basename(d[:-1])
            desc = json.load(open(glob.glob(f"{d}*_description.json")[0]))
            mv = desc["manipulatedVars"]
            for r in sorted(glob.glob(f"{d}run_*/"), key=lambda s: int(s.rstrip("/").split("_")[-1])):
                au["n_runs"] += 1
                name = f"causrca_{g}_{exp}_{os.path.basename(r[:-1])}"
                c = json.load(open(f"{r}causes.json"))
                df = pd.read_csv(glob.glob(f"{r}faultDataset_*.csv")[0])
                dur = float(df.time_s.max())
                df = df[df.node.isin(variables)]
                cols = [v for v in variables if v in set(df.node)]

                def drop(why):
                    au["dropped"].setdefault(why, []).append(name)
                missing = [m for m in mv if m not in cols]
                if missing:
                    drop("manipulated variable not observed in run"); continue
                if len(cols) < 2:
                    drop("fewer than 2 observed channels"); continue
                s, e = c["cause_start_at"], c["cause_end_at"]
                if not (0 <= s < e <= dur):
                    drop("cause interval outside recording"); continue
                if df.groupby("node").time_s.min().max() > 0:
                    drop("channel without value at t=0"); continue
                T = int(np.floor(dur * HZ)) + 1
                tgrid = np.arange(T) / HZ
                x = np.zeros((T, len(cols)), np.float32)
                for j, col in enumerate(cols):
                    ev = df[df.node == col].sort_values("time_s", kind="stable")
                    vals = np.array([to_float(v) for v in ev.value])
                    idx = np.searchsorted(ev.time_s.to_numpy(), tgrid, side="right") - 1
                    x[:, j] = vals[idx]
                root = np.zeros(x.shape, bool)
                si, ei = int(np.ceil(s * HZ)), int(np.floor(e * HZ))
                for m in mv:
                    root[si:ei + 1, cols.index(m)] = True
                # does the manipulated channel change value inside the cause interval (vs. its value just before)?
                vis = [bool(np.any(x[si:ei + 1, cols.index(m)] != x[max(si - 1, 0), cols.index(m)])) for m in mv]
                data[name] = dict(x=x, root=root, anom=root.copy(), cols=np.array(cols), roots=np.array(mv))
                au["kept"].append(dict(name=name, T=T, C=len(cols), n_roots=len(mv), roots=mv, start_idx=si,
                                       end_idx=ei, root_changes_in_interval=vis, duration_s=dur))
        np.savez_compressed(f"{out}/causrca_{g}.npz", names=np.array(list(data)),
                            **{f"{k}__{n}": v for n, dd in data.items() for k, v in dd.items()})
        k = au["kept"]
        print(f"{g}: {len(k)}/{au['n_runs']} runs kept, C {min(r['C'] for r in k)}-{max(r['C'] for r in k)}, "
              f"T {min(r['T'] for r in k)}-{max(r['T'] for r in k)}, multi-root {np.mean([r['n_roots'] > 1 for r in k]):.2f}, "
              f"root visibly changes in interval {np.mean([all(r['root_changes_in_interval']) for r in k]):.2f}, "
              f"dropped { {w: len(v) for w, v in au['dropped'].items()} }")
        audit[g] = au
    json.dump(audit, open(f"{out}/causrca_audit.json", "w"), indent=1)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
