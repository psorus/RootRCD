# Vendored code

Third-party code RootRCD depends on, copied here unchanged so that the priors are reproducible bit by bit
(rootrcd/__init__.py puts these folders on sys.path). Changes RootRCD needs are applied at runtime by
rootrcd/priors/hooks.py, not by editing these files. Each folder is subject to the license of its upstream project.

| folder            | what                                                                  | upstream (license: see there) |
|-------------------|-----------------------------------------------------------------------|-------------------------------|
| `time_rcd/`       | TimeRCD encoder (`TimeSeriesEncoder`, `TimeRCDConfig`)                | https://github.com/thu-sail-lab/Time-RCD |
| `tsb_ad_eval/`    | VUS-PR / TSB-AD metrics, as shipped with TimeRCD                      | https://github.com/thu-sail-lab/Time-RCD, based on https://github.com/TheDatumOrg/TSB-AD |
| `datasets_rcd/`   | TimeRCD's synthetic data generator (`src/`, `config/`)                | https://github.com/thu-sail-lab/Time-RCD |
| `causaldynamics/` | SCM / chaotic-system utilities used by `flex_gen`                     | https://github.com/kausable/CausalDynamics |
| `flex_gen/`       | flexible SCM generator (DAGs, bases, structural equations, anomalies) | ours |
