"""Root-cause localisation on the external benchmark: grouped bars of CH@1 and CellH@10 for CATS, CIRCA, RCAEval
and the new source families (causRCA and AERCA = mean over their datasets, SWaT, DoTime). Old datasets via
rca_data.curve, new ones from data/external/curves.csv (copied from new_results_20261119/2_rca_external)."""
import csv, sys
from collections import defaultdict
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from style import *
from rca_data import curve, METHODS, REAL

COUNTS = "--counts" in sys.argv   # variant: number of datasets per source under each label, as in Table 1
ENUM = "--enum" in sys.argv       # variant: sources enumerated (1)-(7) under each label
EXT = defaultdict(dict)   # (ds, method, kind) -> {k: v}
NEWM = {"RootRCD": "ours", "RootRCD (anomaly prob.)": "ours_anom", "TimeRCD": "TimeRCD", "DADA": "DADA",
        "Most deviating": "zmax", "Random": "rand_all"}
for fn in ("curves.csv", "curves_paper.csv"):   # paper datasets (CATS, CIRCA, RCAEval) incl. TimeRCD / DADA
  with open(ROOT / "data/external" / fn) as f:
    for r in csv.DictReader(f):
        EXT[(r["dataset"], NEWM[r["method"]], "ch" if r["curve"] == "CH@k" else "cell")][int(r["k"])] = float(r["value"])

GROUPS = [("CATS", ["cats"]), ("CIRCA", ["circa"]), ("RCAEval", ["rcaeval"]),
          ("causRCA", ["causrca_probe", "causrca_hydraulics", "causrca_coolant"]),
          ("AERCA", ["aerca_linear_ad1", "aerca_linear_ad10", "aerca_nonlinear_ad1", "aerca_lorenz96_ad1",
                     "aerca_lorenz96_ad10", "aerca_lotka_volterra_ad1", "aerca_lotka_volterra_ad10"]),
          ("SWaT", ["swat_a1"]), ("DoTime", ["dotime_wide"])]
BARS = ["ours", "ours_anom", "TimeRCD", "DADA", "zmax"]
ARTIFACT = {("SWaT", "DADA"), ("RCAEval", "DADA")}   # raw-scale artefact (see new_results README): hatched + asterisk


def value(ds, m, kind, k):
    if ds in REAL and (ds, m, kind) not in EXT:
        c = curve(m, ds, kind)
        return None if c is None else float(c[k - 1])
    d = EXT.get((ds, m, kind))
    return None if not d else d[k]


def gvalue(dss, m, kind, k):
    vs = [value(d, m, kind, k) for d in dss]
    return None if any(v is None for v in vs) else float(np.mean(vs))


def main():
    mets = [("ch", 1, "channel hit@1"), ("cell", 10, "cell hit@10")]
    fig, axs = plt.subplots(2, 1, figsize=(COL_W, 6.6), gridspec_kw=dict(hspace=0.32))
    x = np.arange(len(GROUPS)); w = 0.8 / len(BARS)
    for a, (kind, k, title) in zip(axs, mets):
        for j, m in enumerate(BARS):
            lab, col, ls, mk = METHODS[m]
            for i, (g, dss) in enumerate(GROUPS):
                v = gvalue(dss, m, kind, k)
                if v is None: continue
                xx = i + (j - (len(BARS) - 1) / 2) * w
                art = (g, m) in ARTIFACT
                a.bar(xx, v, w * 0.92, color="white" if art else col, edgecolor=col, hatch="//" if art else None,
                      lw=1.5 if art else 0)
                if art: a.text(xx, v + 0.01, "*", ha="center", va="bottom", color=col, fontsize=24)
        for i, (g, dss) in enumerate(GROUPS):
            r = gvalue(dss, "rand_all", kind, k)
            a.plot([i - 0.42, i + 0.42], [r, r], color=INK, lw=2.6, ls=(0, (1.2, 0.8)), zorder=5)
        for i in range(len(GROUPS) - 1):
            a.axvline(i + 0.5, color=GRID, lw=1.2)
        a.set_ylim(0, 1.04); a.set_yticks([0, 0.5, 1]); a.grid(axis="y")
        a.set_xlim(-0.5, len(GROUPS) - 0.5); a.set_ylabel(title)
        a.set_xticks(x); a.set_xticklabels([f"{g}\n({len(d)})" if COUNTS else f"{g}\n({i + 1})" if ENUM else g for i, (g, d) in enumerate(GROUPS)] if a is axs[1] else [], fontsize=18.5)
        a.tick_params(axis="x", length=0)
    h = [Patch(color=METHODS[m][1], label=METHODS[m][0].replace("most deviating channel", "most deviating"))
         for m in BARS] + [Line2D([], [], color=INK, lw=2.6, ls=(0, (1.2, 0.8)), label="random")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.9), columnspacing=1.0,
               handletextpad=0.4, handlelength=1.4)
    fig.subplots_adjust(top=0.89)
    save(fig, "rca_external_bars" + ("_counts" if COUNTS else "") + ("_enum" if ENUM else ""))


if __name__ == "__main__":
    main()
