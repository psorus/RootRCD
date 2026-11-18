# Vendored code

Third-party code RootRCD depends on, copied here unchanged so that the priors are reproducible bit by bit
(rootrcd/__init__.py puts these folders on sys.path). Changes RootRCD needs are applied at runtime by
rootrcd/priors/hooks.py, not by editing these files.

| folder          | what                                                             | origin                                   | license |
|-----------------|------------------------------------------------------------------|------------------------------------------|---------|
| `time_rcd/`     | TimeRCD encoder (`TimeSeriesEncoder`, `TimeRCDConfig`)           | TimeRCD release (TODO: URL, commit)      | TODO: none found in our copy |
| `tsb_ad_eval/`  | VUS-PR / TSB-AD metrics (`TimeRCD/evaluation`)                   | TimeRCD release, based on TSB-AD          | TODO (TSB-AD: Apache-2.0) |
| `datasets_rcd/` | TimeRCD's synthetic data generator (`src/`, `config/`)           | Datasets-RCD (TODO: URL, commit)          | TODO: none found in our copy |
| `causaldynamics/` | SCM / chaotic-system utilities used by `flex_gen`              | CausalDynamics (TODO: URL, commit)        | TODO |
| `flex_gen/`     | flexible SCM generator (DAGs, bases, structural equations, anomalies) | our group (student project), unreleased | ours |

Before publishing: fill in URLs and commits, add the upstream LICENSE files, and check that redistribution is
allowed (otherwise replace the folder by a pinned `pip install git+...` in requirements.txt).
