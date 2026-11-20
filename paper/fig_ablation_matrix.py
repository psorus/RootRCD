import sys
"""Ablation transfer matrices: train prior(s) (rows) x evaluation split (columns, partbench2 + mixture).
Two metrics side by side (tick AP, channel hit@1). Variants: absolute values, difference to the All model."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from style import *
from abl_data import *

AD, AD_LABEL = ad_metric(list(SINGLE) + list(LOO))
print("anomaly metric:", AD_LABEL)

SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#a8431a", ORANGE, "#f2cdb9", "#f2f1ee", "#b7d3f6", BLUE, "#104281"])
COLS = [PRIORS[p] for p in PB] + ["Mix"]


def matrix(models, metric):
    return np.array([syn_row(m, metric) for m in models])


def heat(ax, M, rows, cmap, norm, fmt, diag=True, show_rows=True, delta=False, ref=None):
    """delta: M = difference to row 0; row 0 is drawn grey with its absolute values ref"""
    ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    if delta:
        ax.imshow(np.ma.masked_where(np.broadcast_to(np.arange(M.shape[0])[:, None] != 0, M.shape), np.ones_like(M)), cmap=plt.matplotlib.colors.ListedColormap(["#e4e3df"]), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            rgba = cmap(norm(v)); lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            s = fmt.format(0.0 if abs(v) < 0.005 else v)
            if s == "+0.00": s = "0.00"
            if delta and i == 0:
                s, lum = f"{ref[j]:.2f}", 1
            ax.text(j, i, s, ha="center", va="center", fontsize=17 if delta else 19, color="white" if lum < 0.5 else INK)
    if diag:   # in-distribution cells: row k (k >= 1) trained on / without prior k-1 evaluated on it
        for k in range(1, min(M.shape[0], 5)):
            ax.add_patch(Rectangle((k - 1.5, k - 0.5), 1, 1, fill=False, ec=INK, lw=2.6))
    ax.axvline(3.5, color="white", lw=5); ax.axhline(0.5, color="white", lw=5)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(COLS, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows if show_rows else [])
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)


def fig_pair(models, name, ylabel, delta=False, width=COL_W, h=4.6):
    rows = list(models.values())
    fig, axs = plt.subplots(1, 2, figsize=(width, h), gridspec_kw=dict(wspace=0.06))
    for a, (met, title) in zip(axs, ((AD, f"anomaly detection\n({AD_LABEL})"), ("ch1", "root cause\n(channel hit@1)"))):
        M = matrix(list(models), met); ref = M[0].copy()
        if delta:
            M = M - M[0]
            norm = TwoSlopeNorm(0, -0.9, 0.9); cmap = DIV; fmt = "{:+.2f}"
        else:
            norm = plt.Normalize(0, 1); cmap = SEQ; fmt = "{:.2f}"
        heat(a, M, rows, cmap, norm, fmt, show_rows=a is axs[0], delta=delta, ref=ref)
        a.set_title(title, fontsize=21)
    axs[0].set_ylabel(ylabel)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axs, fraction=0.035, pad=0.02, aspect=18)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=17)
    if delta: cb.set_label("Δ to All (grey row: absolute)", fontsize=17)
    save(fig, name)


def fig_wide(name):
    """Fig. 3: single prior | leave one prior out side by side, each with VUS-PR and channel hit@1 (full width)."""
    fig = plt.figure(figsize=(FULL_W, 6.4))
    norm = plt.Normalize(0, 1)
    w, gap, x0, y0, h = 0.185, 0.008, 0.075, 0.2, 0.68
    starts = (x0, x0 + 2 * (w + gap) + 0.075)              # second group shifted: room for its row labels
    for g, (models, lab) in enumerate(((SINGLE, "single prior"), (LOO, "leave one prior out"))):
        for c, (met, title) in enumerate(((AD, AD_LABEL), ("ch1", "channel hit@1"))):
            a = fig.add_axes([starts[g] + c * (w + gap), y0, w, h])
            heat(a, matrix(list(models), met), list(models.values()), SEQ, norm, "{:.2f}", show_rows=c == 0)
            a.set_title(title, fontsize=21)
            if g == 0 and c == 0:
                a.set_ylabel("trained on")
        fig.text(starts[g] + w + gap / 2, y0 + h + 0.1, lab, ha="center", va="bottom", fontsize=23, fontweight="bold")
    cax = fig.add_axes([starts[1] + 2 * w + gap + 0.012, y0, 0.012, h])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), cax=cax)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=17)
    save(fig, name)


if "--wide" in sys.argv:
    fig_wide("abl_priors_wide"); sys.exit()

fig_pair(SINGLE, "abl_single_prior", "trained on")
fig_pair(LOO, "abl_leave_one_out", "trained without")
fig_pair(SINGLE, "abl_single_prior_delta", "trained on", delta=True)
fig_pair(LOO, "abl_leave_one_out_delta", "trained without", delta=True)

# combined: single-prior (top) and leave-one-out (bottom), 2 x 2, full width
def fig_combined(name, delta=False):
    fig, axs = plt.subplots(2, 2, figsize=(COL_W * 1.25, 10.8), gridspec_kw=dict(wspace=0.06, hspace=0.12))
    for r, (models, lab) in enumerate(((SINGLE, "only one prior"), (LOO, "leave one prior out"))):
        for c, (met, title) in enumerate(((AD, AD_LABEL), ("ch1", "channel hit@1"))):
            M = matrix(list(models), met); ref = M[0].copy()
            if delta:
                M = M - M[0]; norm = TwoSlopeNorm(0, -0.9, 0.9); cmap = DIV; fmt = "{:+.2f}"
            else:
                norm = plt.Normalize(0, 1); cmap = SEQ; fmt = "{:.2f}"
            heat(axs[r, c], M, list(models.values()), cmap, norm, fmt, show_rows=c == 0, delta=delta, ref=ref)
            if r == 0:
                axs[r, c].set_title(title); axs[r, c].set_xticklabels([])
        axs[r, 0].set_ylabel(lab)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axs, fraction=0.03, pad=0.02, aspect=30)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=17)
    if delta: cb.set_label("Δ to All (grey row: absolute)", fontsize=17)
    save(fig, name)


fig_combined("abl_priors_combined")
fig_combined("abl_priors_combined_delta", delta=True)
