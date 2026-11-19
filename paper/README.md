# Paper figures

Run from this folder (`python <script>`); output goes to `figs/` (PDF + PNG preview).
Sizes: single-column figures 10 in wide, full-width (figure*) 20 in wide, font 22 (`style.py`).

| script | figures | notes |
|---|---|---|
| fig_priors.py | priors_examples_{wide,col} | partbench2 examples per prior; picks in PICK, `--contact <prior> ids..` for alternatives |
| fig_rca_curves.py | rca_curves_*, rca_dots_summary | CH@k / CellH@k; data via rca_data.py |
| fig_ablation_matrix.py | abl_single_prior*, abl_leave_one_out*, abl_priors_combined* | "All" = abl_all_e50 (matched control), Mix = 40/30/20/10 weighted mean |
| fig_ablation_bars.py | abl_other_bars*, abl_all_bars_delta | abl21 ablations vs abl_all_e50 |
| fig_auc.py | auc_overview_{dots,heat} | AUROC / AUPR, 4 comparisons x 7 datasets, train20 |
| fig_baselines_pb2.py | pb2_baselines_* | ours vs TimeRCD vs DADA on partbench2 (student's table, data/student_partbench2.csv) |
| compute_vus_syn.py | data/vus_syn/<model>__<prior>.json | synthetic VUS-PR (slow: ~2-3 CPU-h total); ablation plots use it once complete, tick AP until then |
| compute_baseline.py | data/baseline/*_curves.npz | model-free max-|z| root-cause baseline |

Adding TimeRCD / DADA to the RCA curves: put `data/competitors/<TimeRCD|DADA>/<dataset>_curves.npz`
with `ch_<Method>` (samples x channels) and `cell_<Method>` (samples x 100) arrays (same format as
`tfm/results/rca20/*/<dataset>_curves.npz`; datasets cats, circa, rcaeval, pb2_{timercd,legacy,butterfly,chaotic}),
then rerun fig_rca_curves.py. Colours are fixed (TimeRCD orange, DADA aqua).
| fig_rca_external.py | rca_external_bars | external benchmark: CH@1 / CellH@10 per source (causRCA, AERCA = mean over datasets); data/external/*.csv |
