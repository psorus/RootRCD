# Paper figures

Run from this folder (`python <script> [flags]`); output goes to `figs/` (PDF + PNG preview).
Sizes: single-column figures 10 in wide, full-width (figure*) 20 in wide, font 22 (`style.py`).
The TimeRCD-style prior is called "Base" in the paper and in all figures (`style.PRIORS`).

## Figures of the paper

| figure | command | output |
|---|---|---|
| Fig. 1 (one example per prior) | `python fig_priors.py --compact` | priors_examples_wide_compact |
| Fig. 2 (root-cause localization on the priors) | `python fig_baselines_pb2.py` | pb2_baselines_hitk |
| Fig. 3 (external benchmark) | `python fig_rca_external.py --enum` | rca_external_bars_enum |
| Fig. 4 (single prior / leave one prior out) | `python fig_ablation_matrix.py --wide` | abl_priors_wide |
| Fig. 5 (anomaly process and loss ablations) | `python fig_ablation_bars.py --tall` | abl_other_bars_col_tall |
| Appendix: RCA curves on the priors | `python fig_rca_curves.py` | rca_curves_synthetic_priors |
| Appendix: score separation (AUROC / AUPR) | `python fig_auc_external.py` | auc_overview_heat_all |

Fig. 1 uses an arcsinh-compressed shared scale; without `--compact` the script writes the earlier linear-scale
variants (priors_examples_{wide,col}). Fig. 3 with `--counts` labels each source with its number of datasets instead.

## All scripts

| script | figures | notes |
|---|---|---|
| fig_priors.py | priors_examples_* | synthetic examples per prior; picks in PICK, `--contact <prior> ids..` for alternatives |
| fig_rca_curves.py | rca_curves_*, rca_dots_summary | CH@k / CellH@k; data via rca_data.py |
| fig_rca_external.py | rca_external_bars* | external benchmark: CH@1 / CellH@10 per source (causRCA, AERCA = mean over datasets); data/external/*.csv |
| fig_ablation_matrix.py | abl_priors_wide, abl_single_prior*, abl_leave_one_out*, abl_priors_combined* | "All" = abl_all_e50 (matched control), Mix = 40/30/20/10 weighted mean |
| fig_ablation_bars.py | abl_other_bars* | abl21 ablations vs abl_all_e50 |
| fig_auc_external.py | auc_overview_heat_all | AUROC / AUPR, 4 comparisons, priors + 7 external sources |
| fig_auc.py | auc_overview_{dots,heat} | earlier version on 7 datasets |
| fig_baselines_pb2.py | pb2_baselines_* | ours vs TimeRCD vs DADA on the priors (data/student_partbench2.csv, data/event_baselines.csv) |
| compute_vus_syn.py | data/vus_syn/<model>__<prior>.json | synthetic VUS-PR (slow: ~2-3 CPU-h total) |
| compute_baseline.py | data/baseline/*_curves.npz | model-free max-\|z\| root-cause baseline |
| compute_event_baselines.py | data/event_baselines.csv | event-level most-deviating / random baselines |

Adding further methods to the RCA curves: put `data/competitors/<Method>/<dataset>_curves.npz`
with `ch_<Method>` (samples x channels) and `cell_<Method>` (samples x 100) arrays (same format as
`results/rca20/*/<dataset>_curves.npz`; datasets cats, circa, rcaeval, pb2_{timercd,legacy,butterfly,chaotic}),
then rerun fig_rca_curves.py. Colours are fixed per method (`rca_data.METHODS`).
