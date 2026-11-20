# RootRCD

Zero-shot anomaly detection **and root-cause localization** for multivariate time series: a TimeRCD-style
transformer (117.9M parameters) pretrained only on synthetic data from four priors, which labels every
(time step, channel) cell as normal, root cause or descendant.

Code for the paper *From Detection to Diagnosis: Towards Zero-Shot Root-Cause Localization of Time Series Anomalies*.

## Layout

```
rootrcd/                 the library
  model.py               network (TimeRCD encoder, time-aligned RoPE, flash attention, 3-class head), load_checkpoint
  inference.py           predict() -> per-cell P(root cause), P(anomaly); anomaly_scores() -> time-level score
  priors/                synthetic training data
    mixture.py           the prior mixture (30/20/10/40 %), anomaly counts / lengths / delays (PriorConfig)
    scm.py               the SCM priors: Composite (legacy), Amplifying (butterfly), Chaotic
    timercd.py           the TimeRCD generator with channel-level labels
    severity.py, chaotic_bank.py, hooks.py   root-severity check, precomputed chaotic trajectories, patches
  metrics.py             CH@k, CellH@k (exact tie handling), random baselines, most-deviating baseline, VUS
  datasets.py            loaders: synthetic benchmarks, CATS, CIRCA, RCAEval
  _vendor/               third-party code (see _vendor/README.md)
scripts/
  train.py               pretraining (+ every ablation of the paper via flags)
  make_chaotic_bank.py   precompute the chaotic trajectories (automatic on first use)
  make_benchmark.py      synthetic test benchmarks (1000 x 1000 ticks per prior)
  eval_root_cause.py     CH@k / CellH@k on synthetic and real data
  eval_synthetic.py      VUS-PR on the synthetic benchmarks
  eval_anomaly_detection.py   TSB-AD-M (SMD, MSL, SMAP, PSM, SWaT)
benchmark/               external root-cause benchmark: dataset adapters, evaluator, competitor runners (benchmark/README.md)
paper/                   figure scripts of the paper
```

Internal prior names (also in checkpoints and result files): `legacy` = Composite, `butterfly` = Amplifying,
`chaotic` = Chaotic, `timercd` = TimeRCD.

## Install

```
pip install -r requirements.txt
```
No installation of the package itself is needed; scripts add the repository root to `sys.path`.

## Use a checkpoint

```python
from rootrcd.inference import load_checkpoint, predict, anomaly_scores
model = load_checkpoint("checkpoints/rootrcd_large_L5000_best.pt", "cuda")
p_root, p_anom = predict(model, series)        # series (T, C) -> (T, C) each
root_channel = p_root.max(0).argmax()           # most likely root-cause channel
score = anomaly_scores(model, series)           # (T,) anomaly score (max over channels)
```
Series are cut into 5000-tick windows (the last aligned to the end), every channel is z-scored per window and
channels that are constant within a window get score 0. Up to 75 channels were seen in training; more work but
are untested.

## Reproduce

```
# 1. train (4 x H100, ~69 h)
torchrun --standalone --nproc_per_node=4 scripts/train.py --preset large --epochs 100
# ablations: --train-sources legacy | --train-sources legacy,chaotic,timercd | --p-short 1 | --p-short 0
#            --lag-prob 0 | --n-anomalies 0:0.2,1:0.8 | --recon-weight 0 | --unweighted-ce   (paper: --epochs 50)

# 2. synthetic benchmarks
for p in timercd legacy butterfly chaotic; do python scripts/make_benchmark.py $p data/benchmarks/synthetic_$p.npz; done

# 3. evaluation
CK=checkpoints/rootrcd_large_L5000_best.pt
for d in timercd legacy butterfly chaotic cats circa rcaeval; do python scripts/eval_root_cause.py score $CK $d results/rca; done
python scripts/eval_root_cause.py summary results/rca
python scripts/eval_synthetic.py $CK results/vus_synthetic.json
python scripts/eval_anomaly_detection.py $CK /path/to/TSB-AD-M results/tsb_ad
```

Real root-cause data (`data/rca/`, or `$ROOTRCD_RCA_DATA`), see `rootrcd/datasets.py` for the exact files:
`meta/labels.json`, `meta/cats_columns.json`, `meta/reference/{3,7}.json`, `inputs/cats-v2/data.csv`,
`inputs/rca_circa.zip`, `inputs/re1ob/<case>.parquet`.

## Tests of this release

The code was reorganised from the research code it was trained with. Checked:
* the priors produce bit-identical samples (inputs, labels, masks, metadata and RNG state) to the original
  for the default mixture and the ablation settings (no lag, short only, at most one anomaly);
* `anomaly_scores` gives bit-identical scores to the original evaluation code with the paper checkpoint;
* `train.py`, `make_benchmark.py` and the evaluation scripts run end to end (tiny model, CPU).

## License

The code is released under the MIT License (`LICENSE`). Vendored code in `rootrcd/_vendor/` and the
benchmark data in `benchmark/data/` keep the licenses of their original sources (see the READMEs there).
