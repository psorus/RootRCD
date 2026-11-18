"""Root-cause localisation: CH@k and CellH@k curves, ours vs baselines (+ competitors when present).
Writes several variants (rca_*.pdf); see rca_data.py for sources."""
import numpy as np
from matplotlib.lines import Line2D
from style import *
from rca_data import *

MAIN = ["ours", "TimeRCD", "DADA", "zmax", "rand_all"]
KCH = 10


def draw(ax, ds, kind, methods, kmax=None, logx=False, markers=True):
    for m in methods:
        c = curve(m, ds, kind)
        if c is None:
            continue
        lab, col, ls, mk = METHODS[m]
        k = np.arange(1, len(c) + 1)
        if kmax: k, c = k[:kmax], c[:kmax]
        me = None if not markers or mk is None else ([0, 2, 4, 9] if not logx else [0, 9, 49, 99])
        me = [i for i in me if i < len(k)] if me else None
        ax.plot(k, c, color=col, ls=ls, lw=3.2 if m == "ours" else 2.6, marker=mk if me else None,
                markevery=me, ms=10, zorder=3 if m == "ours" else 2)
    ax.set_ylim(-0.02, 1.02); ax.set_yticks([0, 0.5, 1])
    ax.grid(axis="y")
    if logx:
        ax.set_xscale("log"); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"]); ax.set_xlim(0.8, 125)
    else:
        ax.set_xticks([1, 5, 10]); ax.set_xlim(0.7, kmax + 0.3)


def handles(methods):
    out = []
    for m in methods:
        lab, col, ls, mk = METHODS[m]
        out.append(Line2D([], [], color=col, ls=ls, lw=3, marker=mk, ms=10, label=lab))
    return out


def present(methods, dss):
    return [m for m in methods if any(curve(m, d) is not None for d in dss)]


# ---- A: 2 x 4, rows CH@k / CellH@k, cols synthetic mix + 3 real (full width)
def fig_a(methods, name, dss=("syn", "cats", "circa", "rcaeval")):
    fig, axs = plt.subplots(2, len(dss), figsize=(FULL_W, 8.4), gridspec_kw=dict(hspace=0.45, wspace=0.12))
    for j, ds in enumerate(dss):
        draw(axs[0, j], ds, "ch", methods, kmax=KCH)
        draw(axs[1, j], ds, "cell", methods, logx=True)
        axs[0, j].set_title(DS_NAME[ds])
        if j:
            for a in axs[:, j]: a.set_yticklabels([])
    axs[0, 0].set_ylabel("channel hit@k"); axs[1, 0].set_ylabel("cell hit@k")
    for a in axs[0]: a.set_xlabel("k (channels)", labelpad=2)
    for a in axs[1]: a.set_xlabel("k (cells)", labelpad=2)
    fig.legend(handles=handles(present(methods, dss)), loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.97))
    save(fig, name)


# ---- B: per-prior synthetic, 2 x 4
fig_a(MAIN, "rca_curves_main")
fig_a(MAIN, "rca_curves_synthetic_priors", dss=tuple(SYN))
fig_a(["ours", "ours_anom", "zmax", "rand_all"], "rca_curves_main_anomprob")


# ---- C: column width, CH@k only, 2 x 2 (synthetic mix + real)
def fig_c(kind, name):
    dss = ("syn", "cats", "circa", "rcaeval")
    fig, axs = plt.subplots(2, 2, figsize=(COL_W, 8.4), gridspec_kw=dict(hspace=0.42, wspace=0.12))
    for a, ds in zip(axs.flat, dss):
        draw(a, ds, kind, MAIN, kmax=KCH if kind == "ch" else None, logx=kind == "cell")
        a.set_title(DS_NAME[ds])
    for a in axs[:, 1]: a.set_yticklabels([])
    for a in axs[1]: a.set_xlabel("k")
    for a in axs[:, 0]: a.set_ylabel(("channel" if kind == "ch" else "cell") + " hit@k")
    fig.legend(handles=handles(present(MAIN, dss)), loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.965))
    save(fig, name)


fig_c("ch", "rca_curves_col_channel")
fig_c("cell", "rca_curves_col_cell")


# ---- D: one panel per kind, all datasets: ours (solid) vs max|z| (dashed), colour = dataset
def fig_d():
    dss = ["syn", "cats", "circa", "rcaeval"]
    cols = {"syn": BLUE, "cats": ORANGE, "circa": AQUA, "rcaeval": VIOLET}
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 4.8), gridspec_kw=dict(wspace=0.12))
    for a, kind in zip(axs, ("ch", "cell")):
        for ds in dss:
            for m, ls in (("ours", "-"), ("zmax", "--")):
                c = curve(m, ds, kind)
                k = np.arange(1, len(c) + 1)
                if kind == "ch": k, c = k[:KCH], c[:KCH]
                a.plot(k, c, color=cols[ds], ls=ls, lw=3 if m == "ours" else 2.2)
        a.set_ylim(-0.02, 1.02); a.set_yticks([0, 0.5, 1]); a.grid(axis="y")
        if kind == "cell":
            a.set_xscale("log"); a.set_xticks([1, 10, 100]); a.set_xticklabels(["1", "10", "100"]); a.set_xlim(0.8, 125)
            a.set_yticklabels([]); a.set_title("cell hit@k")
        else:
            a.set_xticks([1, 5, 10]); a.set_xlim(0.7, KCH + 0.3); a.set_title("channel hit@k")
        a.set_xlabel("k")
    h = [Line2D([], [], color=cols[d], lw=4, label=DS_NAME[d].replace(" (mix)", "")) for d in dss] + \
        [Line2D([], [], color=INK2, lw=3, label="Ours"), Line2D([], [], color=INK2, lw=2.2, ls="--", label="max |z|")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.98), fontsize=18, columnspacing=1.0)
    save(fig, "rca_curves_col_overlay")


# fig_d()   # overlay variant, dropped


# ---- E: dot plot of CH@1 / CH@3 / CellH@10 per dataset (all 7) -- a compact summary
def fig_e():
    dss = SYN + REAL
    mets = [("ch", 1, "channel hit@1"), ("ch", 3, "channel hit@3"), ("cell", 10, "cell hit@10")]
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 5.6), gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(dss))[::-1]
    for a, (kind, k, title) in zip(axs, mets):
        for m in ["rand_all", "zmax", "DADA", "TimeRCD", "ours"]:
            v = [curve(m, d, kind) for d in dss]
            if all(c is None for c in v): continue
            lab, col, ls, mk = METHODS[m]
            xs = [np.nan if c is None else c[k - 1] for c in v]
            a.scatter(xs, y, s=190, color=col if m != "rand_all" else "white", edgecolor=col, linewidth=2.5,
                      marker=mk or "o", zorder=3)
        for yy, d in zip(y, dss):
            vals = [curve(m, d, kind)[k - 1] for m in ["rand_all", "zmax", "ours"]]
            a.plot([min(vals), max(vals)], [yy, yy], color=GRID, lw=3, zorder=1)
        a.axhline(len(REAL) - 0.5, color=MUTED, lw=1.2)
        a.set_xlim(-0.03, 1.03); a.set_xticks([0, 0.5, 1]); a.set_title(title); a.grid(axis="x")
        a.set_yticks(y); a.set_yticklabels([DS_NAME[d] for d in dss] if a is axs[0] else [])
        a.tick_params(axis="y", length=0)
    h = [Line2D([], [], color=METHODS[m][1], marker=METHODS[m][3] or "o", ls="none", ms=13,
                markerfacecolor=METHODS[m][1] if m != "rand_all" else "white", markeredgewidth=2.5, label=METHODS[m][0])
         for m in present(["ours", "TimeRCD", "DADA", "zmax", "rand_all"], dss)]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.97))
    axs[0].text(-0.62, y[1] + 0.5, "synthetic", rotation=90, va="center", ha="center", transform=axs[0].get_yaxis_transform(), color=INK2)
    axs[0].text(-0.62, 1, "real", rotation=90, va="center", ha="center", transform=axs[0].get_yaxis_transform(), color=INK2)
    save(fig, "rca_dots_summary")


fig_e()


# ---- F: real-world only, column width: rows CH@k / CellH@k, cols CATS / CIRCA / RCAEval
def fig_real_col():
    dss = ("cats", "circa", "rcaeval")
    methods = ["ours", "ours_anom", "zmax", "rand_all"]
    fig, axs = plt.subplots(2, 3, figsize=(COL_W, 6.3), gridspec_kw=dict(hspace=0.58, wspace=0.12))
    for j, ds in enumerate(dss):
        draw(axs[0, j], ds, "ch", methods, kmax=KCH)
        draw(axs[1, j], ds, "cell", methods, logx=True)
        axs[0, j].set_title(DS_NAME[ds])
        for a in axs[:, j]:
            a.tick_params(labelsize=19)
            if j: a.set_yticklabels([])
        axs[1, j].set_xticks([1, 100]); axs[1, j].set_xticklabels(["1", "100"])
    axs[0, 0].set_ylabel("channel hit@k"); axs[1, 0].set_ylabel("cell hit@k")
    for a in axs[1]: a.set_xlabel("k", labelpad=0)
    for a in axs[0]: a.set_xlabel("k", labelpad=0)
    fig.legend(handles=handles(methods), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.95), fontsize=19,
               columnspacing=1.0, handlelength=2.2)
    save(fig, "rca_curves_real_col")


fig_real_col()
