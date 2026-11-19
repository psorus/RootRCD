"""Ours vs TimeRCD vs DADA on partbench2 (student's table, data/student_partbench2.csv, verified Nov 17).
Cell hit@k and the AUROCs are the same metrics as ours (results/rca20: identical to <= 0.2 pp for train20);
"event root-channel hit@k" ranks channels by the max score inside the KNOWN event interval (oracle window),
so it is not the whole-series channel hit@k of rca_curves_*. DADA uses 100-tick forward windows."""
import csv
import numpy as np
from matplotlib.lines import Line2D
from style import *
from rca_data import METHODS, curve

ROWS = list(csv.DictReader(open(ROOT / "data/student_partbench2.csv")))
EVB = list(csv.DictReader(open(ROOT / "data/event_baselines.csv")))   # compute_event_baselines.py: zmax / random, same protocol
SPLITS = ["timercd", "legacy", "butterfly", "chaotic"]
MODELS = ["ours", "TimeRCD", "DADA"]


def val(split, model, key):
    r = next(r for r in ROWS if r["split"] == split and r["model"] == model)
    v = float(r[key])
    return v / 100 if "hit" in key else v


def mstyle(m):
    lab, col, ls, mk = METHODS[m]
    return lab, col, mk


# ---- A: dot plot, rows = splits, panels = metrics (full width)
def fig_dots(metrics, name, ncols=None):
    fig, axs = plt.subplots(1, len(metrics), figsize=(FULL_W, 5.4), gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(SPLITS))[::-1]
    for a, (key, title, lo) in zip(axs, metrics):
        for yy, s in zip(y, SPLITS):
            v = [val(s, m, key) for m in MODELS]
            a.plot([min(v), max(v)], [yy, yy], color=GRID, lw=3, zorder=1)
        for m in MODELS[::-1]:
            lab, col, mk = mstyle(m)
            a.scatter([val(s, m, key) for s in SPLITS], y, s=230, color=col, marker=mk, zorder=3,
                      edgecolor="white", linewidth=1.5)
        a.set_xlim(lo, 1.02); a.set_title(title, fontsize=21); a.grid(axis="x")
        a.xaxis.set_major_locator(plt.MaxNLocator(3))
        a.set_yticks(y); a.set_yticklabels([PRIORS[s] for s in SPLITS] if a is axs[0] else [])
        a.tick_params(axis="y", length=0); a.set_ylim(-0.5, len(SPLITS) - 0.5)
    h = [Line2D([], [], color=mstyle(m)[1], marker=mstyle(m)[2], ls="none", ms=15, label=mstyle(m)[0]) for m in MODELS]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98))
    save(fig, name)


fig_dots([("ev_hit1", "root channel hit@1\n(event)", 0.0), ("cell_hit10", "cell hit@10", 0.0),
          ("root_aff_auroc", "AUROC\nroot vs affected", 0.5), ("root_rest_auroc", "AUROC\nroot vs rest", 0.5)],
         "pb2_baselines_dots")
fig_dots([("ev_hit1", "root channel hit@1\n(event)", 0.0), ("cell_hit10", "cell hit@10", 0.0),
          ("root_aff_auroc", "AUROC\nroot vs affected", 0.5), ("tick_auroc", "AUROC\nanomaly (tick)", 0.5)],
         "pb2_baselines_dots_with_tick")


# ---- B: grouped bars, column width, two metrics stacked
def fig_bars(metrics, name):
    fig, axs = plt.subplots(len(metrics), 1, figsize=(COL_W, 3.6 * len(metrics) + 0.6), gridspec_kw=dict(hspace=0.35))
    x = np.arange(len(SPLITS)); w = 0.26
    for a, (key, title, lo) in zip(np.atleast_1d(axs), metrics):
        for k, m in enumerate(MODELS):
            lab, col, mk = mstyle(m)
            v = [val(s, m, key) for s in SPLITS]
            a.bar(x + (k - 1) * w, np.array(v) - lo, w, bottom=lo, color=col, edgecolor="white", linewidth=2)
        a.set_ylim(lo, 1); a.set_ylabel(title, fontsize=20); a.grid(axis="y"); a.set_axisbelow(True)
        a.yaxis.set_major_locator(plt.MaxNLocator(3))
        a.set_xticks(x); a.set_xticklabels([PRIORS[s] for s in SPLITS] if a is np.atleast_1d(axs)[-1] else [])
        a.tick_params(axis="x", length=0)
    h = [Line2D([], [], color=mstyle(m)[1], lw=12, label=mstyle(m)[0]) for m in MODELS]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.93))
    save(fig, name)


fig_bars([("ev_hit1", "root ch. hit@1", 0.0), ("root_aff_auroc", "AUROC root\nvs affected", 0.5)], "pb2_baselines_bars_col")
fig_bars([("ev_hit1", "root ch. hit@1", 0.0), ("cell_hit10", "cell hit@10", 0.0),
          ("root_aff_auroc", "AUROC root\nvs affected", 0.5)], "pb2_baselines_bars3_col")


# ---- C: event root-channel hit@k (k = 1, 5, 10) and cell hit@k (10, 50, 100) per split, 2 x 4
def fig_hitk():
    fig, axs = plt.subplots(2, 4, figsize=(FULL_W, 7.2), gridspec_kw=dict(wspace=0.1, hspace=0.5))
    for j, s in enumerate(SPLITS):
        for r, (keys, ks, xl) in enumerate(((["ev_hit1", "ev_hit5", "ev_hit10"], [1, 5, 10], "k (channels)"),
                                            (["cell_hit10", "cell_hit50", "cell_hit100"], [10, 50, 100], "k (cells)"))):
            a = axs[r, j]
            if r == 1:   # our full curve + trivial baselines for context
                for m in ("zmax", "rand_all"):
                    c = curve(m, f"pb2_{s}", "cell")
                    lab, col, ls, mk = METHODS[m]
                    a.plot(np.arange(1, 101), c, color=col, ls=ls, lw=2.4)
                a.set_xscale("log"); a.set_xticks([10, 50, 100]); a.set_xticklabels(["10", "50", "100"]); a.set_xlim(7, 140)
                a.minorticks_off()
            else:   # event-level trivial baselines (compute_event_baselines.py)
                for m in ("zmax", "rand_all"):
                    r = next(r for r in EVB if r["split"] == s and r["model"] == m)
                    lab, col, ls, mk = METHODS[m]
                    a.plot(ks, [float(r[k]) / 100 for k in keys], color=col, ls=ls, lw=2.4)
                a.set_xticks(ks); a.set_xlim(0, 11)
            for m in MODELS[::-1]:
                lab, col, mk = mstyle(m)
                a.plot(ks, [val(s, m, k) for k in keys], color=col, marker=mk, ms=13, lw=3)
            a.set_ylim(0, 1.02); a.set_yticks([0, 0.5, 1]); a.grid(axis="y"); a.set_xlabel(xl, labelpad=2)
            if j: a.set_yticklabels([])
        axs[0, j].set_title(PRIORS[s])
    axs[0, 0].set_ylabel("root channel\nhit@k (event)"); axs[1, 0].set_ylabel("cell hit@k")
    h = [Line2D([], [], color=mstyle(m)[1], marker=mstyle(m)[2], ms=13, lw=3, label=mstyle(m)[0]) for m in MODELS] + \
        [Line2D([], [], color=METHODS[m][1], ls=METHODS[m][2], lw=2.4, label=METHODS[m][0]) for m in ("zmax", "rand_all")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.97))
    save(fig, "pb2_baselines_hitk")


fig_hitk()
