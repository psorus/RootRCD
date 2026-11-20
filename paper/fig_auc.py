"""AUROC / AUPR overview for train20 (results/rca20/train20/summary.json, mean over samples).
Comparisons: tick anomalous vs normal; cell anomalous vs normal; cell root vs rest; cell root vs affected
(= root vs non-root anomalous; CIRCA / RCAEval have no affected labels: all channels after onset count as anomalous).
Filled = the score meant for the task (p_anom for detection, p_root for root cause), hollow = the other one."""
import json
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from style import *
from rca_data import SYN, REAL, DS_NAME

CONFIG = "train20"
COMP = [("tick: anomalous vs normal", "anomalous\nvs normal\n(tick)", "p_anom"),
        ("cell: anomalous vs normal", "anomalous\nvs normal\n(cell)", "p_anom"),
        ("cell: root vs rest", "root\nvs rest\n(cell)", "p_root"),
        ("cell: root vs non-root anomalous", "root vs\naffected\n(cell)", "p_root")]
DSS = SYN + REAL
S = json.load(open(TFM / f"results/rca20/{CONFIG}/summary.json"))


def get(ds, comp, score, key):
    return S[ds]["auc"][comp][score][key]


def fig_dots():
    fig, axs = plt.subplots(2, 4, figsize=(FULL_W, 11.5), gridspec_kw=dict(wspace=0.08, hspace=0.12))
    y = np.arange(len(DSS))[::-1]
    for c, (comp, title, main) in enumerate(COMP):
        other = "p_root" if main == "p_anom" else "p_anom"
        for r, key in enumerate(("ROC", "PR")):
            a = axs[r, c]
            rnd = [0.5] * len(DSS) if key == "ROC" else [S[d]["auc"][comp]["pos_rate"] for d in DSS]
            vm = [get(d, comp, main, key) for d in DSS]; vo = [get(d, comp, other, key) for d in DSS]
            for yy, a0, b0, cc in zip(y, rnd, vm, vo):
                a.plot([min(a0, b0, cc), max(a0, b0, cc)], [yy, yy], color=GRID, lw=3, zorder=1)
            a.scatter(rnd, y, s=300, marker="|", color=INK2, linewidths=3, zorder=2)
            a.scatter(vo, y, s=170, facecolor="white", edgecolor=BLUE, linewidth=2.5, zorder=3)
            a.scatter(vm, y, s=190, color=BLUE, zorder=4)
            a.axhline(len(REAL) - 0.5, color=MUTED, lw=1.2)
            a.set_xlim(-0.03, 1.03); a.set_xticks([0, 0.5, 1]); a.grid(axis="x")
            a.set_yticks(y); a.set_yticklabels([DS_NAME[d] for d in DSS] if c == 0 else [])
            a.tick_params(axis="y", length=0)
            if r == 0:
                a.set_title(title, fontsize=21); a.set_xticklabels([])
    axs[0, 0].set_ylabel("AUROC", fontsize=24, labelpad=12); axs[1, 0].set_ylabel("AUPR", fontsize=24, labelpad=12)
    h = [Line2D([], [], color=BLUE, marker="o", ls="none", ms=13, label="task score (anomaly / root prob.)"),
         Line2D([], [], color=BLUE, marker="o", ls="none", ms=13, markerfacecolor="white", markeredgewidth=2.5, label="other score"),
         Line2D([], [], color=INK2, marker="|", ls="none", ms=18, markeredgewidth=3, label="random")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.97))
    save(fig, "auc_overview_dots")


def fig_heat():
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 8.6), gridspec_kw=dict(wspace=0.05))
    for a, key in zip(axs, ("ROC", "PR")):
        M = np.array([[get(d, comp, main, key) for comp, _, main in COMP] for d in DSS])
        norm = plt.Normalize(0.5 if key == "ROC" else 0, 1)
        a.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        for i, d in enumerate(DSS):
            for j, (comp, _, main) in enumerate(COMP):
                v = M[i, j]; rgba = cmap(norm(v)); lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                col = "white" if lum < 0.5 else INK
                if key == "PR":
                    a.text(j, i - 0.13, f"{v:.2f}", ha="center", va="center", fontsize=20, color=col)
                    a.text(j, i + 0.27, f"rand {S[d]['auc'][comp]['pos_rate']:.2f}", ha="center", va="center", fontsize=14, color=col)
                else:
                    a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=20, color=col)
        a.axhline(len(SYN) - 0.5, color="white", lw=5)
        a.set_xticks(range(len(COMP))); a.set_xticklabels([t for _, t, _ in COMP], fontsize=17, linespacing=1.1)
        a.xaxis.tick_top()
        a.set_title("AUROC" if key == "ROC" else "AUPR", fontsize=24, pad=14)
        a.set_yticks(range(len(DSS))); a.set_yticklabels([DS_NAME[d] for d in DSS] if a is axs[0] else [])
        a.tick_params(length=0)
        for s in a.spines.values(): s.set_visible(False)
    save(fig, "auc_overview_heat")


if __name__ == "__main__":
    fig_dots()
    fig_heat()
