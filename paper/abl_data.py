"""Ablation numbers: synthetic (results/partbench/<model>/<bench>.json) and real world (results/<model>_max/*.json)."""
import glob, json, os
import numpy as np
from style import *

PB = ["timercd", "legacy", "butterfly", "chaotic"]
SYN_METRICS = {   # key -> (json section, json key, label, higher is better)
    "tick_ap": ("all", "tick_ap", "tick AP", True),
    "tick_auc": ("all", "tick_auc", "tick AUROC", True),
    "ch1": ("hit_all", "hit@1_channel", "channel hit@1", True),
    "ch3": ("hit_all", "hit@3_channel", "channel hit@3", True),
    "false_alarm": ("all", "false_alarm", "false-alarm rate", False),
}
SINGLE = {"abl_all_e50": "All", "abl_timercd_e50": PRIORS["timercd"], "abl_legacy_e50": "Composite",
          "abl_butterfly_e50": "Amplifying", "abl_chaotic_e50": "Chaotic"}
LOO = {"abl_all_e50": "All", "abl21_no_timercd": "– " + PRIORS["timercd"], "abl21_no_legacy": "– Composite",
       "abl21_no_butterfly": "– Amplifying", "abl21_no_chaotic": "– Chaotic"}
OTHER = {"abl21_short": "short anomalies only", "abl21_long": "long anomalies only", "abl21_one_anom": "one anomaly / series",
         "abl21_no_lag": "no lag", "abl21_no_recon": "no recon. loss", "abl21_unweighted": "unweighted CE"}
CONTROL = "abl_all_e50"
GROUPS = ["SMD", "MSL", "SMAP", "PSM", "SWaT"]


def have_vus(models):
    return all((ROOT / f"data/vus_syn/{m}__{p}.json").exists() for m in models for p in PB)


def ad_metric(models):
    """synthetic anomaly-detection metric for a figure: VUS-PR when compute_vus_syn.py has all its models, else tick AP"""
    return ("vus", "VUS-PR") if have_vus(models) else ("tick_ap", "tick AP")


def syn(model, bench, metric):
    if metric == "vus":   # compute_vus_syn.py
        return json.load(open(ROOT / f"data/vus_syn/{model}__{bench}.json"))["VUS-PR"]
    sec, key = SYN_METRICS[metric][:2]
    return json.load(open(TFM / f"results/partbench/{model}/partbench2_{bench}.json"))[sec][key]


def syn_row(model, metric):
    """4 per-prior values + mixture-weighted mean (40/30/20/10)"""
    v = [syn(model, p, metric) for p in PB]
    return v + [sum(MIX[p] * x for p, x in zip(PB, v))]


REAL_RCA = ["CATS", "CIRCA", "RCAEval", "causRCA", "AERCA", "SWaT", "DoTime"]   # the 7 sources of the external benchmark
ABL_RCA_NAME = {"abl_all_e50": "All priors (control)", "abl21_short": "Short only", "abl21_long": "Long only",
                "abl21_one_anom": "One anomaly", "abl21_no_lag": "No lag", "abl21_no_recon": "No recon. loss",
                "abl21_unweighted": "Unweighted CE"}


def real_ch1(model):
    """root-cause channel hit@1 on the external benchmark (window 1000), mean over its 7 sources (multi-dataset sources
    = mean over their datasets); data/ablations_rca = new_results_20261119/5_ablations_rca"""
    import csv
    rows = [r for r in csv.DictReader(open(ROOT / "data/ablations_rca/summary_per_family.csv"))
            if r["model"] == ABL_RCA_NAME[model] and r["score"] == "p_root"]
    v = {r["family"]: float(r["CH@1"]) for r in rows}
    assert set(v) == set(REAL_RCA), (model, sorted(v))
    return float(np.mean([v[f] for f in REAL_RCA]))


def real(model, metric="VUS-PR"):
    """per TSB-AD-M group mean + avg5 (mean of the group means)"""
    vals = {g: [] for g in GROUPS}
    for f in glob.glob(str(TFM / f"results/{model}_max/*.json")):
        g = os.path.basename(f).split("_")[1]
        if g in vals:
            vals[g].append(json.load(open(f))[metric])
    m = {g: float(np.mean(v)) for g, v in vals.items()}
    m["avg5"] = float(np.mean([m[g] for g in GROUPS]))
    return m
