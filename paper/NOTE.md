# Paper figures

The plotting scripts exactly as used for the AAAI-27 ASTAD workshop paper (see README.md in this folder for
what each figure shows). They still read the raw results from their original locations (`style.py`: `SRC`,
`TFM`, `AIDAN`) and the old result layout (`results/rca20/...`, `results/partbench/...`); to rerun them from
this repository, point those paths at the outputs of `scripts/eval_*.py` (same file formats, with the scorer
`train20` renamed to `rootrcd`, the benchmark `pb2_<p>` / `partbench2_<p>` renamed to `synthetic_<p>`).
