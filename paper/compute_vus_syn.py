"""Synthetic VUS-PR (and VUS-ROC) per model and partbench2 split, same definition as the real-world numbers:
TimeRCD generate_curve(labels, score, slidingWindow=100, version='opt') per series, mean over the series that
contain an anomaly (undefined on clean series). Scores: results/partbench/<model>/partbench2_<p>_scores.npz.
    python compute_vus_syn.py [-j 14]   -> data/vus_syn/<model>__<p>.json
"""
import json, sys
from multiprocessing import Pool
import numpy as np
from style import TFM, ROOT

sys.path.insert(0, str(TFM)); sys.path.insert(0, str(TFM / "TimeRCD"))
MODELS = ["abl_all_e50", "abl_timercd_e50", "abl_legacy_e50", "abl_butterfly_e50", "abl_chaotic_e50",
          "abl21_no_timercd", "abl21_no_legacy", "abl21_no_butterfly", "abl21_no_chaotic", "abl21_short", "abl21_long",
          "abl21_one_anom", "abl21_no_lag", "abl21_no_recon", "abl21_unweighted"]
PB = ["timercd", "legacy", "butterfly", "chaotic"]


def job(mp):
    m, p = mp
    out = ROOT / f"data/vus_syn/{m}__{p}.json"
    if out.exists():
        return
    from TimeRCD.evaluation.basic_metrics import generate_curve
    z = np.load(TFM / f"results/partbench/{m}/partbench2_{p}_scores.npz")
    S, L = z["tick_score"].astype(float), z["tick_label"]
    pr, roc = [], []
    for i in np.flatnonzero(L.any(1)):
        r = generate_curve(L[i].astype(int), S[i], 100, "opt")
        roc.append(r[-2]); pr.append(r[-1])
    out.write_text(json.dumps({"VUS-PR": float(np.mean(pr)), "VUS-ROC": float(np.mean(roc)), "n": len(pr)}))
    print(m, p, np.mean(pr), flush=True)


if __name__ == "__main__":
    with Pool(14) as pool:
        pool.map(job, [(m, p) for m in MODELS for p in PB], chunksize=1)
