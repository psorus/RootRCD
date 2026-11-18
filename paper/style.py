"""Shared matplotlib style for the paper figures (double-column LaTeX).

Single-column figures: width 10 in, font 22  -> ~7.5 pt when scaled to \\columnwidth (3.3 in).
Full-width figures (figure*): width 20 in, font 22 -> ~7.7 pt at \\textwidth (7 in).
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SRC = Path("/home/simon/p/anvil/tfmp/paper_plots")   # original location (sshfs); TFM / AIDAN are read from there
TFM = SRC.parent / "tfm"
AIDAN = SRC.parent / "aidan-rca-eval-20261113"
FIGS = ROOT / "figs"

COL_W, FULL_W = 10.0, 20.0

# categorical slots (fixed order, never cycled)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

# root-cause / descendant label colours in the series plots
C_ROOT, C_DESC = RED, BLUE

# paper names of the priors (code name -> paper name), in mixture order
PRIORS = {"timercd": "TimeRCD", "legacy": "Composite", "butterfly": "Amplifying", "chaotic": "Chaotic"}
MIX = {"timercd": 0.4, "legacy": 0.3, "butterfly": 0.2, "chaotic": 0.1}

plt.rcParams.update({
    "font.size": 22, "axes.titlesize": 22, "axes.labelsize": 22,
    "xtick.labelsize": 19, "ytick.labelsize": 19, "legend.fontsize": 19,
    "font.family": "DejaVu Sans",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 1.0,
    "lines.linewidth": 2.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.dpi": 100,
})


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(FIGS / f"{name}.png", dpi=110)
    plt.close(fig)
    print("wrote", FIGS / f"{name}.pdf")
