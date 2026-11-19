"""Derived affected (descendant) cells for the external datasets that ship a paired clean counterfactual
(AERCA: x_n, DoTime: observational arm x_obs; both share the noise with the anomalous arm and agree exactly before the
onset). Same rule as the paper's priors: severity s_tc = |x_tc - x0_tc| / std_c(x0); a NON-root channel is labelled
affected from its first to its last tick with s > 0.3. Root cells keep their native label (root channels are not
labelled affected). causRCA and SWaT have no counterfactual -> no affected labels.

    python rca_ext/derive_descendants.py      -> external/rca_ext/derived_affected.npz  (key <sample name> -> (T,C) bool)
"""
import sys
from pathlib import Path
import numpy as np

HOME = Path(__file__).resolve().parent.parent
EXT = HOME / "external/rca_ext"
TAU = 0.3


def affected(x, x0, root):
    s = np.abs(x.astype(np.float64) - x0) / (x0.std(0) + 1e-12)
    aff = np.zeros(x.shape, bool)
    for c in np.flatnonzero(~root.any(0)):
        t = np.flatnonzero(s[:, c] > TAU)
        if len(t):
            aff[t[0]:t[-1] + 1, c] = True
    return aff


def main():
    out, stats = {}, {}
    for f in sorted(EXT.glob("aerca_*.npz")):
        ds = f.stem
        z = np.load(f)
        for x, x0, root, i in zip(z["x"], z["x_n"], z["root"], z["idx"]):
            out[f"{ds}_{int(i):04d}"] = affected(x, x0, root)
        stats[ds] = np.mean([out[k].any(0).sum() for k in out if k.startswith(ds + "_")])
    z = np.load(EXT / "dotime_wide.npz")
    for n in z["names"]:
        out[f"dotime_wide_{n}"] = affected(z[f"x__{n}"], z[f"xobs__{n}"], z[f"root__{n}"])
    stats["dotime_wide"] = np.mean([out[k].any(0).sum() for k in out if k.startswith("dotime_wide_")])
    np.savez_compressed(EXT / "derived_affected.npz", **out)
    for k, v in stats.items():
        print(f"{k:28s} mean affected channels per sample {v:.2f}")


if __name__ == "__main__":
    main()
