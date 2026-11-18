"""Trivial, model-free root-cause baseline for the CH@k / CellH@k curves ("max |z|").

Every channel is z-scored over the whole sample; cell score = |z|, channel score = max_t |z|.
Uses the samples() loader and hit_curve() of tfm/rca_eval20.py, so labels, sample sets, tie handling
and padding are identical to results/rca20/*/<dataset>_curves.npz.
    python compute_baseline.py [dataset ...]   -> data/baseline/<dataset>_curves.npz (ch_zmax, cell_zmax, names)
"""
import sys
import numpy as np
from style import TFM, AIDAN, ROOT

sys.path.insert(0, str(TFM))
import rca_eval20 as R
R.SRC, R.INP = AIDAN / "source/train19-core-0303e285218a", AIDAN / "inputs"

for ds in sys.argv[1:] or R.DATASETS:
    rows = {}
    for name, raw, root, anom in R.samples(ds):
        x = raw.astype(np.float64)
        z = np.abs((x - x.mean(0)) / (x.std(0) + 1e-4))
        rows[name] = (R.hit_curve(z.max(0), root.any(0), root.shape[1]), R.hit_curve(z, root, R.CELL_K))
    names = sorted(rows)
    nmax = max(len(rows[n][0]) for n in names)
    ch = np.stack([np.r_[rows[n][0], np.full(nmax - len(rows[n][0]), rows[n][0][-1])] for n in names])
    cell = np.stack([np.r_[rows[n][1], np.full(R.CELL_K - len(rows[n][1]), rows[n][1][-1])] for n in names])
    np.savez_compressed(ROOT / f"data/baseline/{ds}_curves.npz", names=np.array(names), ch_zmax=ch, cell_zmax=cell)
    print(ds, len(names), "CH@1 %.3f  CH@3 %.3f  CellH@10 %.3f" % (ch[:, 0].mean(), ch[:, 2].mean(), cell[:, 9].mean()), flush=True)
