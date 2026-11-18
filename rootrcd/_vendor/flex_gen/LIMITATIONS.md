# Known limitations and failure modes

Things that don't work, things that look like bugs but are intentional, and things that empirically cap current performance. Read this before assuming a problem you're hitting is a bug to fix.

## Hard incompatibilities (raise errors)

These combinations of generator settings are *intentionally* unsupported. The generator raises `ValueError` rather than silently producing meaningless data.

### `FlowConfig.accumulate=True` + any pre-structural anomaly

Stateful flow accumulates `x[t+1] = x[t] + …`. A windowed pre-structural anomaly perturbation cascades through that recursion forever — the anomaly's influence never ends, contaminating all subsequent ticks. The generator raises rather than silently leaking. Use a causal (post-structural) anomaly kind instead, or set `accumulate=False`.

### Pre-structural pointwise / composite-aware anomalies + chaotic base

The pointwise (`amplitude`, `extremum`, `mean`, `platform`, `trend`, `variance`) and composite-aware (`frequency`, `pattern`, `pattern_shift`) kinds were designed against composite base internals; their injection logic doesn't translate to a 3-D ODE state. When `kind='random'` and base is chaotic, `spec.py:sample_spec` filters these out automatically. When the user explicitly pins an incompatible kind, it raises.

Workaround: use `generating_function_change` (pre-structural, base-level — works on both composite and chaotic) or any of the causal post-structural kinds (`child_as_cause`, `structural_intervention`, `noise_inflate`).

### `kind='child_as_cause'` on a single-node DAG (N=1)

There's no child to make into a cause. Filtered automatically when `kind='random'`; raises when pinned.

## Soft limitations (workarounds exist)

These will silently produce data, but the result may not be what you expect.

### Joblib non-determinism for chaotic base

`causaldynamics.solve_random_systems` uses parallel workers that consume `np.random` state non-deterministically across worker firing order. Two `generate(seed=N)` calls with the same chaotic recipe produce **different trajectories** even though every flex_gen-side decision (DAG, observed set, edge weights) is deterministic.

Workaround: use `generate_twin(...)` if you need a bit-identical pair of clean and anomaly datasets — it shares one trajectory between both.

### `base_meta['system'] == 'random'` after a chaotic NaN repair

`base/chaotic.py` retries divergent ODE trajectories and falls back to Lorenz only when the user asked for `system_name='random'`. The user-facing label stays `'random'` because that's what was requested; only the trajectory was repaired. If a *specific* system was pinned (e.g. `'Lorenz84'`) and persistently diverges, the generator raises rather than silently swapping.

### Per-node z-score absorbs short anomalies if `gen_context_factor=1`

flex_gen z-scores the whole generated series per node. If `seq_len == win_size` and the anomaly fills a large fraction of `seq_len`, normalisation flattens the anomaly. The trainer mitigates this by setting `gen_context_factor=4` — generate 4× the training window, then slice. See `NORMALIZATION.md` for the worked walkthrough.

### Trainer assumes `win_size = 128` and `max_vars ≤ 5`

`MultivariateAnomalyTransformer` has positional embeddings of fixed size (`var_emb`, `time_emb`) and won't accept inputs outside the configured range. Changing either requires retraining. The current `sev_soft` SOTA checkpoint is committed to `win_size=128, max_vars=5`.

### Trainer is CPU-only by default

Both trainers default to `cuda` when available but the campaign 1 + 2 results were all CPU. Wall-clock at `d_model=128`: ~30 min per 10k steps. At `d_model=256`: ~75 min per 10k steps. Scale your expectations accordingly. A GPU would roughly 5-10× this.

### Severity is computed only when `compute_severity=True`

Default is `False`, in which case `GeneratedDataset.anomaly_severity = None`. The `_finalize` non-severity code path is byte-identical to pre-2026-05-19 behaviour. Setting `compute_severity=True` roughly doubles `generate()` cost because the generator runs an internal clean twin to compute `|full_anom − full_clean| / max(std_t(full_clean_channel), 1e-3)`.

## Empirical ceilings (current understanding)

These aren't *bugs* — they're things that currently limit what we can achieve. Worth knowing so you don't waste time chasing them with the wrong lever.

### F1 plateau on amplitude localisation ~0.40–0.44

Across 9 multivariate amplitude runs (2026-05-20 → 2026-05-21) spanning four different levers — severity weighting, class weights, model width (`d_model=128` vs `256`), training duration (10k vs 20k), data density (`p_anom=0.7` vs `0.85`) — every result landed in the range [0.39, 0.44] combined F1. The current SOTA is `sev_soft` at **0.439**.

This is a wide net of orthogonal interventions producing tiny F1 deltas, which suggests the bottleneck is **not in any of these levers**. Candidates for the actual ceiling:

- Architecture shape (1+4 / 2+3 / 3+2 splits all gave similar results)
- Data signal-to-noise on the multivariate localisation task — descendant tokens may genuinely be hard to discriminate from normal ones in many windows
- The labelling rule itself — DAG-topological label propagation may mark tokens as descendants when the structural pass's `w_i ~ N(0,1)` weight happens to be small, so the observable signal is weak even though the label is positive

The **simple-task sanity check** (open research question #1) is designed to distinguish these — if the model can hit F1 > 0.7 on a trivial 3-node task with all observed and one anomaly kind, the ceiling is task-specific; if it can't, the architecture is the problem.

### 8-batch eval has ~±0.02 noise

The default `--eval_batches 8` is the campaign-1 setting. Running the same config with `--eval_batches 32` (campaign 2's `eval32` experiment) shifted combined F1 by ~+0.02 on a single run. Interpret all single-run F1 comparisons in [0.40, 0.45] as noise-dominated unless they were run with `--eval_batches ≥ 32`.

### Default `severity_tau_drop=0.10` is too aggressive for F1

Campaign 1's 5 runs with `τ_drop=0.10` all hit best F1 within steps 1 750–5 750 and never broke past 0.41. Campaign 2's `sev_soft` lowered `τ_drop=0.03` and reached 0.439 at step 8 250. The default in `Args` is still `0.10` (matches the univariate trainer); use `0.03` if optimising for F1, `0.10` if optimising for precision.

## Reproducibility caveats

Same-seed determinism guarantees what flex_gen does and doesn't promise.

| Run twice with the same `seed=N` | Outcome |
|---|---|
| Same `dag_family`, `base_family='composite'`, `structural_family` | **Bit-identical** post-z-score |
| Same axes but `base_family='chaotic'` | DAG / observed / edge weights are identical. Trajectory may differ due to joblib non-determinism (see above). |
| Pre-structural anomaly added vs. not added | DAG / observed / edge weights stay identical (the anomaly RNG stream is independent, see `CLAUDE.md` 6-stream architecture). Per-node z-score values differ slightly outside the anomaly window because in-window perturbation shifts the per-node mean/std. |
| Inside `generate_twin(...)` | Clean + anomaly datasets are **bit-identical** outside the anomaly window — works for both composite and chaotic. |

## Things that *look* like bugs but aren't

(Sound-bite-sized; the full reasoning is in `CLAUDE.md`.)

- **Tests don't pin numerical outputs.** They assert shapes, finiteness, and structural invariants. Refactors that shift the seed→data mapping (like the 6-stream RNG split) don't break them.
- **`UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False`** during training. PyTorch's nested-tensor fast path is incompatible with Pre-LN. Training proceeds normally without that one speedup.
- **Best-step at run boundary** (best.pt at the last eval). Means the model was still improving at training end — consider `--steps 20000` for that config. Not a sign of overfitting.
- **`drop_frac` in the training log** between ~0.05 and ~0.40 with severity on. This is the fraction of positive tokens relabeled to normal by `τ_drop`. Varies per batch with the sampled anomaly's severity distribution. Numbers outside this range warrant investigation.
- **Multivariate runs with `--w_desc 25` or higher**: don't. Campaign 1's `sev_wd6` ablation (`w_root=25, w_desc=15`) showed root precision collapses to ~0.17 because the model over-predicts class 1. The 8 / 10 (or 8 / 6 with severity) range is at or near the sweet spot.
