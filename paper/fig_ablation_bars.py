"""Non-prior ablations (abl21_*) vs the matched control abl_all_e50: bar plots.
Synthetic = partbench2 mixture-weighted (40/30/20/10); real world = TSB-AD-M VUS-PR avg5 (max aggregation)."""
import sys
import numpy as np
TALL = "--tall" in sys.argv   # only build the tall Fig. 5 variant
from style import *
from abl_data import *

AD, AD_LABEL = ad_metric(list(LOO) + list(OTHER))
print("anomaly metric:", AD_LABEL)

PANELS = [(AD, f"{AD_LABEL}\n(synthetic)"), ("ch1", "channel hit@1\n(synthetic)"),
          ("real_vus", "VUS-PR\n(TSB-AD)"), ("real_ch1", "channel hit@1\n(external)")]


def value(model, met):
    if met == "real_vus":
        return real(model)["avg5"]
    if met == "real_ch1":
        return real_ch1(model)
    return syn_row(model, met)[-1]


def fig_abs(models, name, height=6.6):
    names = list(models)
    fig, axs = plt.subplots(1, len(PANELS), figsize=(FULL_W, height), gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(names))[::-1]
    for a, (met, title) in zip(axs, PANELS):
        ctrl = value(CONTROL, met)
        v = np.array([value(m, met) for m in names])
        a.barh(y, v, height=0.62, color="#86b6ef", edgecolor="white", linewidth=2)
        a.axvline(ctrl, color=INK, ls="--", lw=2.2, zorder=3)
        for yy, vv in zip(y, v):
            inside = vv > 0.3 * max(v.max(), ctrl)
            a.text(vv * 0.97 if inside else vv + 0.02 * max(v.max(), ctrl), yy, f"{vv:.2f}",
                   va="center", ha="right" if inside else "left", fontsize=17, color="white" if inside else INK, zorder=4)
        hi = max(v.max(), ctrl) * 1.1
        a.set_xlim(0, hi); a.set_title(title, fontsize=21)
        a.set_yticks(y); a.set_yticklabels([models[m] for m in names] if a is axs[0] else [])
        a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
        a.grid(axis="x"); a.set_axisbelow(True)
        a.xaxis.set_major_locator(plt.MaxNLocator(3))
    fig.text(0.5, 1.0, "dashed: control (all priors, same budget)", ha="center", va="bottom", fontsize=19, color=INK2)
    save(fig, name)


def fig_delta(models, name, height=6.6):
    names = list(models)
    fig, axs = plt.subplots(1, len(PANELS), figsize=(FULL_W, height), gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(names))[::-1]
    for a, (met, title) in zip(axs, PANELS):
        better = SYN_METRICS.get(met, (0, 0, 0, True))[3]
        d = np.array([value(m, met) for m in names]) - value(CONTROL, met)
        good = d > 0 if better else d < 0
        a.barh(y, d, height=0.62, color=[BLUE if g else ORANGE for g in good], edgecolor="white", linewidth=2)
        a.axvline(0, color=INK, lw=1.8)
        lim = max(np.abs(d).max() * 1.9, 0.02)
        a.set_xlim(-lim, lim)
        for yy, dd in zip(y, d):
            a.text(dd + (0.03 if dd >= 0 else -0.03) * lim, yy, f"{dd:+.3f}", va="center",
                   ha="left" if dd >= 0 else "right", fontsize=16, color=INK2)
        a.set_title(title, fontsize=21)
        a.set_yticks(y); a.set_yticklabels([models[m] for m in names] if a is axs[0] else [])
        a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
        a.grid(axis="x"); a.set_axisbelow(True)
        a.xaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
    fig.text(0.5, 1.0, "difference to control (all priors, same budget); blue = better, orange = worse",
             ha="center", va="bottom", fontsize=19, color=INK2)
    save(fig, name)


if not TALL:
    fig_abs(OTHER, "abl_other_bars")
    fig_delta(OTHER, "abl_other_bars_delta")
ALL = {**{k: v for k, v in LOO.items() if k != CONTROL}, **OTHER}
# fig_delta(ALL, "abl_all_bars_delta", height=9.0)   # LOO models have no external-benchmark RCA runs

# column-width variant: delta, 2 x 2
def fig_delta_col(models, name):
    names = list(models)
    fig, axs = plt.subplots(2, 2, figsize=(COL_W, 9.0), gridspec_kw=dict(wspace=0.08, hspace=0.42))
    y = np.arange(len(names))[::-1]
    for a, (met, title) in zip(axs.flat, PANELS):
        better = SYN_METRICS.get(met, (0, 0, 0, True))[3]
        d = np.array([value(m, met) for m in names]) - value(CONTROL, met)
        good = d > 0 if better else d < 0
        a.barh(y, d, height=0.62, color=[BLUE if g else ORANGE for g in good], edgecolor="white", linewidth=2)
        a.axvline(0, color=INK, lw=1.8)
        lim = max(np.abs(d).max() * 1.15, 0.02); a.set_xlim(-lim, lim)
        a.set_title(title.replace("\n", " "), fontsize=19)
        a.set_yticks(y); a.set_yticklabels([models[m] for m in names] if a in axs[:, 0] else [], fontsize=17)
        a.tick_params(axis="y", length=0); a.tick_params(axis="x", labelsize=16); a.spines["left"].set_visible(False)
        a.grid(axis="x"); a.set_axisbelow(True)
        a.xaxis.set_major_locator(plt.MaxNLocator(3, symmetric=True))
    save(fig, name)


if not TALL:
  fig_delta_col({m: v.replace(" anomalies only", " only").replace("one anomaly / series", "one anomaly") for m, v in OTHER.items()},
              "abl_other_bars_delta_col")


# column-width variant: absolute values, 2 x 2, control = grey bar on top + dashed line
def fig_abs_col(models, name, height=9.6):
    names = [CONTROL] + list(models)
    labels = {CONTROL: "all priors (control)", **models}
    fig, axs = plt.subplots(2, 2, figsize=(COL_W, height), gridspec_kw=dict(wspace=0.1, hspace=0.36))
    y = np.arange(len(names))[::-1]
    for a, (met, title) in zip(axs.flat, PANELS):
        v = np.array([value(m, met) for m in names])
        a.barh(y, v, height=0.66, color=[MUTED] + [BLUE] * (len(names) - 1), edgecolor="white", linewidth=2)
        a.axvline(v[0], color=INK, ls="--", lw=2, zorder=3)
        hi = v.max() * 1.02
        for yy, vv in zip(y, v):
            a.text(vv - 0.02 * hi, yy, f"{vv:.2f}", va="center", ha="right", fontsize=15, color="white", zorder=4)
        a.set_xlim(0, hi)
        a.set_title(title.replace("\n", " "), fontsize=19)
        a.set_yticks(y); a.set_yticklabels([labels[m] for m in names] if a in axs[:, 0] else [], fontsize=17)
        a.tick_params(axis="y", length=0); a.tick_params(axis="x", labelsize=16); a.spines["left"].set_visible(False)
        a.grid(axis="x"); a.set_axisbelow(True)
        a.xaxis.set_major_locator(plt.MaxNLocator(3))
    save(fig, name)


COLM = {m: v.replace(" anomalies only", " only").replace("one anomaly / series", "one anomaly") for m, v in OTHER.items()}
if TALL:   # taller variant for the page layout (Fig. 5); original untouched
    fig_abs_col(COLM, "abl_other_bars_col_tall", height=11.8)
else:
    fig_abs_col(COLM, "abl_other_bars_col")
