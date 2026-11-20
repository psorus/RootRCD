"""AUROC / AUPR heatmap of RootRCD on the synthetic priors and all 7 sources of the external benchmark (Fig. S3).
Priors, CATS, CIRCA, RCAEval: results/rca20/train20/summary.json; the 12 new datasets: data/auroc_external/<ds>.json
(= new_results_20261119/8_auroc_heatmap_external, same function rca_eval20.auc_table). Multi-dataset sources (causRCA,
AERCA) = mean over their datasets. causRCA / SWaT have no affected labels: root vs affected and anomalous vs normal
(cell, = root vs rest there) are shown as n/a. Output: auc_overview_heat_all (the old auc_overview_heat is untouched)."""
import json
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from style import *
from rca_data import SYN, DS_NAME
from fig_auc import COMP, S

SRC = [("CATS", ["cats"]), ("CIRCA", ["circa"]), ("RCAEval", ["rcaeval"]),
       ("causRCA", ["causrca_probe", "causrca_hydraulics", "causrca_coolant"]),
       ("AERCA", ["aerca_linear_ad1", "aerca_linear_ad10", "aerca_nonlinear_ad1", "aerca_lorenz96_ad1",
                  "aerca_lorenz96_ad10", "aerca_lotka_volterra_ad1", "aerca_lotka_volterra_ad10"]),
       ("SWaT", ["swat_a1"]), ("DoTime", ["dotime_wide"])]
NA = {("causRCA", "cell: root vs non-root anomalous"), ("causRCA", "cell: anomalous vs normal"),
      ("SWaT", "cell: root vs non-root anomalous"), ("SWaT", "cell: anomalous vs normal")}


def auc(ds):
    return S[ds]["auc"] if ds in S else json.load(open(ROOT / f"data/auroc_external/{ds}.json"))


def get(rowname, dss, comp, score, key):
    if (rowname, comp) in NA:
        return np.nan, np.nan
    A = [auc(d)[comp] for d in dss]
    return float(np.mean([a[score][key] for a in A])), float(np.mean([a["pos_rate"] for a in A]))


def main():
    rows = [(DS_NAME[d], [d]) for d in SYN] + SRC
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    cmap.set_bad("#eeeeee")
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 12.4), gridspec_kw=dict(wspace=0.05))
    for a, key in zip(axs, ("ROC", "PR")):
        V = [[get(n, d, comp, main, key) for comp, _, main in COMP] for n, d in rows]
        M = np.array([[v for v, _ in r] for r in V])
        norm = plt.Normalize(0.5 if key == "ROC" else 0, 1)
        a.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(COMP)):
                v, pr = V[i][j]
                if np.isnan(v):
                    a.text(j, i, "n/a", ha="center", va="center", fontsize=18, color=MUTED); continue
                rgba = cmap(norm(v)); lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                col = "white" if lum < 0.5 else INK
                if key == "PR":
                    a.text(j, i - 0.13, f"{v:.2f}", ha="center", va="center", fontsize=20, color=col)
                    a.text(j, i + 0.27, f"rand {pr:.2f}", ha="center", va="center", fontsize=14, color=col)
                else:
                    a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=20, color=col)
        a.axhline(len(SYN) - 0.5, color="white", lw=5)
        a.set_xticks(range(len(COMP))); a.set_xticklabels([t for _, t, _ in COMP], fontsize=17, linespacing=1.1)
        a.xaxis.tick_top()
        a.set_title("AUROC" if key == "ROC" else "AUPR", fontsize=24, pad=14)
        a.set_yticks(range(len(rows))); a.set_yticklabels([n for n, _ in rows] if a is axs[0] else [])
        a.tick_params(length=0)
        for s in a.spines.values(): s.set_visible(False)
    save(fig, "auc_overview_heat_all")


if __name__ == "__main__":
    main()
