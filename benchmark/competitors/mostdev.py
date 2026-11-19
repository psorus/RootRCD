"""'Most deviating channel' baseline exactly as described in the paper: z-normalize every channel over the whole
sequence, cell score |z_tc|, channel score max_t |z_tc|. Metrics via rca_eval20.hit_curve / random_curve (same as the
model). First reproduces the paper's existing numbers (CATS / CIRCA / RCAEval / partbench2), then the new datasets.

    python rca_ext/mostdev.py <out json> [datasets...]
"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rca_eval20 as R
ORIG_SAMPLES = R.samples          # loader for the paper's datasets, before rca_eval_ext patches it
import rca_eval_ext as E
OLD = ("cats", "circa", "rcaeval", "pb2_timercd", "pb2_legacy", "pb2_butterfly", "pb2_chaotic")


def mostdev(x):
    """rca_eval20.series_norm (ddof=1, +1e-4): reproduces the paper's numbers exactly, incl. RCAEval and CATS CH@5"""
    return np.abs(R.series_norm(np.nan_to_num(np.asarray(x, np.float32))))


def samples(ds):
    if ds in OLD:
        yield from ORIG_SAMPLES(ds)
    else:
        yield from E.samples(ds)


def main(out, datasets):
    res = {}
    for ds in datasets:
        ch, cell = [], []
        for name, x, root, anom in samples(ds):
            s = mostdev(x)
            c = R.hit_curve(s.max(0), root.any(0), root.shape[1])
            ch.append([c[min(k, len(c)) - 1] if k <= len(c) else 1.0 for k in (1, 3, 5, 10)])
            ce = R.hit_curve(s, root, 100)
            cell.append([ce[min(k, len(ce)) - 1] for k in (1, 10, 50, 100)])
        n = len(ch); ch, cell = np.mean(ch, 0), np.mean(cell, 0)
        res[ds] = dict(n=n, **{f"CH@{k}": float(v) for k, v in zip((1, 3, 5, 10), ch)},
                       **{f"CellH@{k}": float(v) for k, v in zip((1, 10, 50, 100), cell)})
        print(ds, {k: round(100 * v, 1) if k != "n" else v for k, v in res[ds].items()}, flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or list(OLD) + list(E.DATASETS))
