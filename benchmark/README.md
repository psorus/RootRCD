# External root-cause benchmark

Twelve root-cause datasets from four source families, in one format, plus the evaluator used in the paper
(CATS, CIRCA and RCAEval, the other three datasets of the paper's benchmark, are loaded by `rootrcd/datasets.py`).
Every sample has a documented root cause: a channel and a time interval. All methods are evaluated zero-shot.

| dataset | source | samples | T | C | root-cause label |
|---|---|---|---|---|---|
| `causrca_{probe,hydraulics,coolant}` | causRCA, HIL CNC lathe faults (Zenodo 10.5281/zenodo.15876410, Apache-2.0) | 34 / 41 / 25 | 1.4k-3.6k | 9 / 3-7 / 4-5 | manipulated variable over the documented fault interval |
| `aerca_{linear_ad1,linear_ad10,nonlinear_ad1,lorenz96_ad1,lorenz96_ad10,lotka_volterra_ad1,lotka_volterra_ad10}` | official AERCA generators (Han et al., ICLR 2025), default settings | 200 each | 500-2000 | 4-40 | injected cells (ad = injection length 1 / 10) |
| `swat_a1` | SWaT A1 attacks (iTrust, request-gated: **not redistributed**) | 14 (19 attacks) | 5k-10k | 51 | attacked sensor/actuator over the official attack interval |
| `dotime_wide` | DoTime dot-Wide-v1 v1.0.0 (Zenodo 10.5281/zenodo.23095147), first 1000 episodes | 1000 | 200 | 7-40 | intervention target(s) over the intervention window |

## Data
`data/` contains the ready-to-use files for every dataset except SWaT (`sha256sum -c data/SHA256SUMS`).
Large AERCA files are split by samples into `<dataset>.part<i>.npz` (under 50 MB each); `eval_external.samples()`
reads the parts transparently. The data are derived from the original datasets, which belong to their authors:
* causRCA: Apache-2.0, https://github.com/causalgraph/causRCA, https://doi.org/10.5281/zenodo.15876410
* AERCA: generated with the authors' official code, https://github.com/hanxiao0607/AERCA
* DoTime dot-Wide-v1 v1.0.0 (first 1000 episodes): https://github.com/thummd/dotime, https://doi.org/10.5281/zenodo.23095147
  (CC-BY-4.0 per the DoTime documentation)

Please cite the original datasets when you use them.

SWaT is only available on request from iTrust (https://itrust.sutd.edu.sg/itrust-labs_datasets/) and is not
included; rebuild it with the adapter below. All files can also be rebuilt from the original sources:
```
python adapters/adapt_causrca.py <causRCA repo> data/
python adapters/gen_aerca.py <AERCA repo> data/ [N=200]
python adapters/adapt_swat.py <TSB-AD-M dir> <SWaT A1 attack list xlsx> data/
python adapters/adapt_dotime.py <dot-Wide-v1 shard parquet> data/ [N=1000]
```
Each script's docstring documents exactly how samples are built and dropped; `audit/*.json` lists what was kept or
dropped (and why) in the paper's version.

npz layout: AERCA `x` (N, T, C), `root` (N, T, C) bool, `x_n` (clean twin); the others `names` and per sample
`x__<name>`, `root__<name>` (DoTime also `xobs__<name>`, the observational twin; SWaT `label__<name>`).
Only `x` is ever an input; clean twins and attack labels are for label derivation / analysis only.

## Evaluate a method
```
python eval_external.py --method dev --out results/dev                    # most-deviating baseline, sanity check
python eval_external.py --method dev --out results/dev --datasets causrca_probe   # subset (e.g. without SWaT)
python eval_external.py --method my_module:score --out results/mine       # score(x: (T, C)) -> (T, C), higher = root
```
Metrics per sample, averaged per dataset: CH@k, CellH@k, root-cell AP, and their exact random expectation (ties =
expected value). `reference/rootrcd_*` holds our model's numbers. `example_method.py` has a windowing helper.

## Competitors (`competitors/`)
As used for the paper, minimal: `baseline_w5000.py` scores TimeRCD (window 5000) and DADA (window 100, fixed by the
checkpoint) through the frozen inference adapters in `competitors/adapters/` (TimeRCD and DADA model code; weights
not included: TimeRCD `pretrain_checkpoint_best_multi.pth`, DADA `pytorch_model.bin` from github.com/iambowen/DADA).
`mostdev.py`: most deviating channel; `derive_descendants.py`: affected cells from the paired clean series
(severity rule of the priors, threshold 0.3; AERCA and DoTime only). Paths inside are cluster-specific.

## Sources and licenses
The datasets and third-party code belong to their authors; see their licenses:
causRCA https://github.com/causalgraph/causRCA (data: https://doi.org/10.5281/zenodo.15876410) ·
AERCA https://github.com/hanxiao0607/AERCA ·
DoTime https://github.com/thummd/dotime (data: https://doi.org/10.5281/zenodo.23095147) ·
SWaT https://itrust.sutd.edu.sg/itrust-labs_datasets/ (request-gated, not redistributed) ·
TimeRCD https://github.com/thu-sail-lab/Time-RCD · DADA https://github.com/iambowen/DADA.

Caveats: causRCA has few, mostly binary channels (high chance level); AERCA linear/nonlinear are near ceiling for every
method; SWaT has only 14 samples; DADA's raw-scale scores make it rank large-magnitude channels first (SWaT, causRCA
hydraulics).
