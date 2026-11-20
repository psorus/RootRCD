"""Fig: one partbench2 example per training prior: root-cause channel + up to two descendants.

All channels of a panel are z-scored with the statistics of their own normal ticks and share one y scale,
so the size of a descendant's response relative to the root deviation is visible (amplifying prior).
Data: data/pb2_<p>_cand.npz (single-anomaly samples of partbench/partbench2_<p>.npz, scratch/cands.py).
    python fig_priors.py [timercd=902 ...]       python fig_priors.py --contact <prior> i1 i2 ...
"""
import sys
import numpy as np
from matplotlib.lines import Line2D
from style import *

PICK = {"timercd": 752, "legacy": 146, "butterfly": 447, "chaotic": 671}
NOTE = {"timercd": "short spike-type anomalies,\nfew affected channels",
        "legacy": "structured base series, effect\npropagates to many channels",
        "butterfly": "small root deviation,\namplified downstream",
        "chaotic": "chaotic base dynamics,\nchange of dynamics"}
NDESC = 2


def load(p, i):
    z = np.load(ROOT / f"data/pb2_{p}_cand.npz")
    j = int(np.flatnonzero(z["idx"] == i)[0]); m = z["mask"][j]
    x, lab = z["x"][j][:, m].astype(float), z["labels"][j][:, m]
    nrm = lab == 0
    zs = (x - np.array([x[nrm[:, c], c].mean() for c in range(x.shape[1])])) \
        / np.array([x[nrm[:, c], c].std() + 1e-6 for c in range(x.shape[1])])
    r = int(np.flatnonzero((lab == 1).any(0))[0])
    ds = sorted(np.flatnonzero((lab == 2).any(0)), key=lambda c: -np.abs(zs[lab[:, c] == 2, c]).max())
    return zs, lab, [r] + [int(c) for c in ds[:NDESC]]


def panel(axs, p, i, title, note=None, compress=False):
    zs, lab, chans = load(p, i)
    if compress:   # arcsinh: linear near 0, logarithmic for extreme deviations; still one shared scale
        zs = np.arcsinh(zs)
    lo, hi = min(zs[:, chans].min(), -3), max(zs[:, chans].max(), 3)
    pad = 0.08 * (hi - lo)
    for k, ax in enumerate(axs):
        if k >= len(chans):
            ax.axis("off"); continue
        c = chans[k]; y = zs[:, c]; m = lab[:, c] > 0
        col = C_ROOT if k == 0 else C_DESC
        ax.plot(y, color=INK2, lw=1.3)
        ax.plot(np.where(m | np.r_[m[1:], False] | np.r_[False, m[:-1]], y, np.nan), color=col, lw=2.6)
        on = np.flatnonzero(m)
        ax.axvspan(on.min(), on.max() + 1, color=col, alpha=0.12, lw=0)
        ax.set_ylim(lo - pad, hi + pad); ax.set_xlim(0, len(y))
        ax.set_yticks([]); ax.spines["left"].set_visible(False)
        if k < len(axs) - 1:
            ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
        else:
            ax.set_xticks([0, 500, 1000]); ax.set_xticklabels(["0", "500", "1000"])
            tl = ax.get_xticklabels(); tl[0].set_ha("left"); tl[-1].set_ha("right")
    if compress and note:   # short one-line note under the title
        axs[0].set_title(title, pad=30, fontsize=21)
        axs[0].text(0.5, 1.02, note, transform=axs[0].transAxes, ha="center", va="bottom", fontsize=17, color=INK2)
        return
    axs[0].set_title(title, pad=62 if note else 8)
    if note:
        axs[0].text(0.5, 1.03, note, transform=axs[0].transAxes, ha="center", va="bottom", fontsize=17, color=INK2)


def legend(fig, **kw):
    h = [Line2D([], [], color=INK2, lw=2, label="normal"),
         Line2D([], [], color=C_ROOT, lw=3, label="root cause"),
         Line2D([], [], color=C_DESC, lw=3, label="descendant")]
    fig.legend(handles=h, ncol=3, frameon=False, **kw)


if __name__ == "__main__" and "--contact" in sys.argv:
    p, ids = sys.argv[2], [int(a) for a in sys.argv[3:]]
    n = len(ids); fig, axs = plt.subplots(3, n, figsize=(6 * n, 7))
    for j, i in enumerate(ids):
        panel(axs[:, j], p, i, f"{p} {i}")
    fig.savefig(ROOT / f"scratch/contact3_{p}.png", dpi=40); sys.exit()

for a in sys.argv[1:]:
    if "=" in a:
        k, v = a.split("="); PICK[k] = int(v)

if "--compact" in sys.argv:
    # compact full-width variant: arcsinh-compressed shared scale, one-line titles, legend at the bottom
    NOTE.update(timercd="short spikes, few affected", legacy="effect reaches many channels",
                butterfly="small root, amplified downstream", chaotic="change of dynamics")
    fig, axs = plt.subplots(1 + NDESC, 4, figsize=(FULL_W, 4.0), gridspec_kw=dict(hspace=0.05, wspace=0.05))
    for j, (p, name) in enumerate(PRIORS.items()):
        panel(axs[:, j], p, PICK[p], name, NOTE[p], compress=True)
    legend(fig, loc="lower center", bbox_to_anchor=(0.5, -0.13))
    save(fig, "priors_examples_wide_compact"); sys.exit()

# full width: 1 x 4 columns, 3 channels each
fig, axs = plt.subplots(1 + NDESC, 4, figsize=(FULL_W, 6.4), gridspec_kw=dict(hspace=0.08, wspace=0.07))
for j, (p, name) in enumerate(PRIORS.items()):
    panel(axs[:, j], p, PICK[p], name, NOTE[p])
fig.supxlabel("time step", y=0.0, fontsize=22)
legend(fig, loc="lower center", bbox_to_anchor=(0.5, 1.04))
save(fig, "priors_examples_wide")

# column width: 2 x 2 blocks
fig = plt.figure(figsize=(COL_W, 11.0))
outer = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.08)
for j, (p, name) in enumerate(PRIORS.items()):
    g = outer[j // 2, j % 2].subgridspec(1 + NDESC, 1, hspace=0.06)
    panel([fig.add_subplot(g[k]) for k in range(1 + NDESC)], p, PICK[p], name, NOTE[p])
legend(fig, loc="lower center", bbox_to_anchor=(0.5, 0.99))
save(fig, "priors_examples_col")
