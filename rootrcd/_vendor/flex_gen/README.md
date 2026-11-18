# flex_gen

Synthetic multivariate causal-time-series **generator** + **anomaly injection system** + **transformer training scaffolding**. The current research focus is anomaly **localisation** — predicting per-tick / per-node labels that distinguish root-cause from descendant from normal across short windows.

This package is the working surface of the `data_synthetic_generation` repo. `casual_dynamics/` (vendored upstream data) and `rcsm/` (older sibling package the composite-base ideas were ported from) are present but not actively edited.

## Quickstart

```bash
# 1) Run the test suite (≈35s, 157 tests, validates DAG/base/structural/anomaly/severity invariants + RNG isolation)
/Users/aidanchen/projects/sqf_strategy/CMCStudentQuantitativeFund/ENTER/envs/synthetic_data/bin/python -m pytest flex_gen/tests/ -q

# 2) Generate a small anomaly dataset
python -c "
from flex_gen import FlexibleGenerator, GeneratorConfig
gen = FlexibleGenerator()
cfg = GeneratorConfig(
    dag_family='powerlaw', base_family='composite', structural_family='weighted_sum',
    num_nodes=5, seq_len=512, seed=0,
    anomaly_config={'kind': 'amplitude', 'target': 'random', 'count': 1, 'length_frac': 0.05},
)
ds = gen.generate(cfg)
print('series:', ds.full_series.shape, ' labels:', ds.anomaly_labels.shape)
"

# 3) Train the multivariate transformer on amplitude anomalies (10k steps, ~30 min on CPU)
python -m flex_gen.training.train_multivariate --kind amplitude --run_name my_first_run

# 4) Load and use the current SOTA checkpoint
python -c "
import torch
from flex_gen.models import MultivariateAnomalyTransformer
ckpt = torch.load('flex_gen/training/checkpoints/multivariate_amplitude_sev_soft/best.pt',
                  map_location='cpu', weights_only=False)
model = MultivariateAnomalyTransformer(**ckpt['model_kwargs']).eval()
model.load_state_dict(ckpt['state_dict'])
print('SOTA combined F1:',
      (ckpt['metrics']['root']['f1'] + ckpt['metrics']['desc']['f1']) / 2)
"
```

## Repository map

| Path | Purpose |
|---|---|
| `flex_gen/generator.py` | `FlexibleGenerator` — the orchestrator. Wires DAG → base → observed → anomaly → structural → z-score → label propagation. |
| `flex_gen/config.py` | All config dataclasses: `GeneratorConfig` + per-axis sub-configs. |
| `flex_gen/types.py` | `GeneratedDataset` — canonical output type with full provenance. |
| `flex_gen/dag/` | DAG topology: `layered`, `powerlaw`. |
| `flex_gen/base/` | Base series: `composite` (S+T+V), `chaotic` (3-D ODE via `causaldynamics`). |
| `flex_gen/structural/` | Structural equations: `weighted_sum`, `flow`. |
| `flex_gen/anomalies/` | 13 anomaly kinds in 4 stages (pointwise / composite-aware / GFC / causal post-structural). `spec.py` is the unified entry point. |
| `flex_gen/models/` | `MultivariateAnomalyTransformer` (3-class, factored 2+3 attention) — active. `UnivariateAnomalyTransformer` (binary) — historical, see note below. |
| `flex_gen/training/` | `train_multivariate.py` (active research surface), `train_univariate.py` (historical). Online generation — every batch is fresh, no on-disk dataset. |
| `flex_gen/training/checkpoints/` | Three reference checkpoints kept in-repo. See `CHECKPOINTS.md`. |
| `flex_gen/utils/` | DAG topo sort, normalization helpers (`rescale_to_rms`), plotting wrapper. |
| `flex_gen/moirai/` | Moirai foundation-model embedding utilities. **Scrapped direction** — see note below. |
| `flex_gen/examples/` | Minimal runnable scripts for generating datasets. |
| `flex_gen/notebooks/` | Maintained Jupyter notebooks. Older exploratory ones live in `notebooks/archive/`. |
| `flex_gen/tests/` | pytest suite. Fast (~35s), runs on every meaningful change to generator code. |

## Scrapped direction: Moirai embeddings

`flex_gen/moirai/` and `notebooks/moirai_embedding_pipeline.ipynb` are **kept in-repo for reference but are not the current research direction.**

**Original purpose.** Test whether off-the-shelf embeddings from [Moirai](https://github.com/SalesforceAIResearch/uni2ts) (Salesforce's pretrained time-series foundation model) could be used as a feature extractor for flex_gen data. The plan was: if frozen FM embeddings already carried meaningful structure — placing datasets generated with similar recipes near each other in embedding space — we could build downstream tasks (classification, anomaly detection, causal-structure recovery) on top of those embeddings with a small head and skip training a custom model from scratch. We tried four extraction strategies: `middle_last`, `middle_mean`, `penultimate_last`, `penultimate_mean`.

**Why it was scrapped.** The embeddings didn't cluster meaningfully — **datasets generated with similar recipes were not mapped close together in embedding space**. UMAP visualisations across (DAG topology × base series × structural equation) recipe variants didn't show coherent neighbourhoods we could use. Without that basic "similar input → similar embedding" property, the embeddings weren't a useful feature representation for any of the downstream tasks we cared about — there was nothing for a probe head to latch onto.

A plausible *explanation* for the negative result is that Moirai is a **univariate** forecasting model — it processes each time series independently and has no cross-series attention. Many of the recipe distinctions we wanted the embeddings to reflect (DAG topology, structural family) are fundamentally cross-series properties that a univariate encoder structurally cannot see; it's blind to anything that doesn't show up in a single channel's marginal distribution. This is consistent with what we observed, but the *decision* to scrap was driven by the empirical failure to cluster similar recipes, not by an a-priori architectural argument.

The project then pivoted to training a **custom multivariate transformer with explicit cross-node attention** (`MultivariateAnomalyTransformer`, the factored 2-temporal + 3-cross-node design) — the cross-node encoder stage is exactly the part Moirai lacks.

**What's preserved.** The extraction utilities (`moirai_utils.py`, `visualization.py`) and the embedding-pipeline notebook still run. They're a worked example of how to wire any frozen FM into the flex_gen pipeline — useful if a multivariate FM (Chronos-Bolt, TimeGPT, etc.) becomes worth re-evaluating, or if a future model needs a baseline to beat.

## Scrapped direction: univariate trainer

`flex_gen/models/univariate_transformer.py` and `flex_gen/training/train_univariate.py` are **kept in-repo for reference but are not the current research direction.**

**Original purpose.** Build a binary single-series anomaly detector (`(B, W) → (B, W, 2)`) as a simpler precursor to the multivariate localisation problem. The thinking: if we can't solve "is this *one* time series anomalous at this tick?", solving the harder cross-node "*which node* is the root cause vs a descendant?" version isn't going to work either. The univariate trainer was where severity-weighted CE was first developed (2026-05-19), then ported over to multivariate.

**Why it's historical.** The univariate problem doesn't engage the **cross-node / DAG-structure** part of the data that's the actual research target. A working univariate model tells us little about whether the architecture can recover root-cause-vs-descendant attribution, which is the project's open research question. Multivariate became the focus once it was clear the cross-node attention stage was what we needed to study.

**What's preserved.** The univariate model + trainer still run and were trained on a working checkpoint earlier in the project. They're useful as: (1) a simpler-problem sanity check (does the architecture learn *anything* on the binary task?) and (2) the lineage where severity-weighted CE was prototyped. If a future researcher needs to debug the multivariate trainer's loss machinery in isolation, the univariate trainer is the cleaner surface to do it on.

## The four conceptual layers

### 1. Generator

The generator factors into **three orthogonal axes**, each with two implementations:

| Axis | Choices | Source |
|---|---|---|
| **DAG topology** | `layered`, `powerlaw` | `flex_gen/dag/` |
| **Base series** | `composite` (S+T+V), `chaotic` (3-D dysts ODE) | `flex_gen/base/` |
| **Structural equation** | `weighted_sum`, `flow` | `flex_gen/structural/` |

Single equation enforced for every node:

```
x_i(t) = base_i(t) + f_i(Pa_i(t))   # f_i depends on the structural family
```

All 8 family combinations are valid. The pipeline order inside `generator.py`:

1. DAG sample → `(adjacency, topo_order, root_mask)`
2. Base series → `(T, N)` for composite, `(T, N, 3)` for chaotic
3. Observed-channel selection (before anomaly sampling so clean/anom share observed set)
4. Anomaly sampling + **pre-structural injection** into the base
5. Structural pass → `full_ts` mixes parents into children per topo order
6. **Post-structural causal anomaly injection** (causal kinds only)
7. Per-node z-score with NaN guard
8. Label propagation through DAG: root-cause = 1, descendants = 2

Deep dive: `GUIDE.md`. Settings reference: `DATASET_GENERATION_SETTINGS.md`. Normalization pipeline: `NORMALIZATION.md`.

### 2. Anomaly system

`flex_gen/anomalies/` registers **13 anomaly kinds** in 4 stages:

| Stage | Kinds | Compatible bases |
|---|---|---|
| Pre-structural pointwise | `amplitude`, `extremum`, `mean`, `platform`, `trend`, `variance` | composite only |
| Pre-structural composite-aware | `frequency`, `pattern`, `pattern_shift` | composite only |
| Pre-structural base-level | `generating_function_change` | composite + chaotic |
| Post-structural causal | `child_as_cause`, `structural_intervention`, `noise_inflate` | composite + chaotic |

`spec.py:sample_spec` is the unified entry point. When `kind='random'`, it filters to feasible kinds for the current DAG. When an infeasible kind is pinned explicitly, it raises rather than silently downgrading.

Two output tensors carry the labels:
- `GeneratedDataset.anomaly_labels` — `(T, N) int8`, values `{0 normal, 1 root-cause, 2 descendant}`. Root-cause `1` wins on overlap.
- `GeneratedDataset.anomaly_severity` — `(T, N) float32`, populated only when `GeneratorConfig.compute_severity=True`. Per-tick severity = `|full_anom − full_clean| / max(std_t(full_clean_channel), 1e-3)`, zeroed on normal tokens.

### 3. Transformer models

Two models in `flex_gen/models/`. **The multivariate model is the current research focus**; the univariate model is a historical stepping stone (see *Scrapped direction: univariate trainer* below).

- **`MultivariateAnomalyTransformer`** — 3-class `(B, N, W) → (B, N, W, 3)` for the root-cause / descendant / normal localisation problem. **Factored attention**: 2 temporal encoder layers (each node over its W timesteps) + 3 cross-node encoder layers (each timestep across N nodes). This avoids the `(N·W)²` joint attention of a flat design.
- **`UnivariateAnomalyTransformer`** — binary `(B, W) → (B, W, 2)` for the single-series anomaly-detection sub-problem. Pre-LN, learned positional embedding, `Linear(1, d_model)` input projection. *Historical — see scrapped-direction note below.*

Architecture rationale in `TRANSFORMER_EXPLAINED.md`. The original rcsm flat design walked through line-by-line in `rcsm/markdowns/TRANSFORMER_EXPLAINED.md`.

### 4. Training

Trainers live in `flex_gen/training/`. Both do **online generation** — every batch is freshly generated by `FlexibleGenerator`, no on-disk dataset. Checkpoints with full provenance (state_dict, model_kwargs, training args, eval metrics) land in `flex_gen/training/checkpoints/<dir>/best.pt` and `last.pt`.

- `train_multivariate.py` — **active.** 3-class, one model per anomaly kind (`--kind {amplitude,extremum,mean}`), severity-weighted CE on by default. This is where the research is.
- `train_univariate.py` — historical. Binary, all 3 pointwise anomaly kinds mixed, severity-weighted CE on by default. Still runs; not the current direction.

## Documentation index

### 🟢 Start here (read in this order, ≈45 min total)

These four docs together cover everything you need to be productive. Read top-to-bottom on your first day:

1. **`README.md`** (this file) — entry point, repository map, conventions, open research questions.
2. **`training/checkpoints/CHECKPOINTS.md`** — the three reference models, when to load which, full configs and metrics. Lets you load a working SOTA model in under five minutes.
3. **`GUIDE.md`** — generator architecture deep dive. The three orthogonal axes (DAG topology / base series / structural equation), the pipeline order, the `GeneratedDataset` contract. Required reading before changing anything in `flex_gen/generator.py` or the axis sub-packages.
4. **`TRANSFORMER_EXPLAINED.md`** — `MultivariateAnomalyTransformer` architecture. Explains the factored 2-temporal + 3-cross-node attention design, why it avoids the `O((N·W)²)` flat-attention scaling, and how the per-tick 3-class head works. Required reading before touching the models or trainer.

### 🟡 Read when needed

Reference material — keep open in another tab while working in the relevant area.

| Document | Open when |
|---|---|
| `LIMITATIONS.md` | "Is this a bug or is it supposed to do that?" — known incompatibilities, soft limitations, empirical ceilings, reproducibility caveats. Check here *before* assuming something is broken. |
| `NORMALIZATION.md` | Debugging where data scales come from, why an anomaly looks washed out after `_finalize`, or anything involving the per-node z-score / `gen_context_factor`. |
| `CHANGELOG.md` | "Why was this designed this way?" — the publication-grade record of every meaningful change. Recent milestones TOC at the top. |
| `DATASET_GENERATION_SETTINGS.md` | Looking up the default / valid range for any `GeneratorConfig` field or anomaly-kind parameter. |
| `notebooks/USAGE.md` | Want to use the maintained notebooks (`recipe_gallery`, `moirai_embedding_pipeline`, `test_*_transformer`) to explore generator outputs visually. |

### 🔴 Required before changing code

- **Root `/CLAUDE.md`** — Conda env path, test command, and the **MANDATORY changelog discipline**: every meaningful change to architecture, training, or data synthesis must add a `CHANGELOG.md` entry per the format in `CLAUDE.md:5-37`. Read this *before* making any meaningful change.

### Historical / archived

| Document | What |
|---|---|
| `rcsm/markdowns/TRANSFORMER_EXPLAINED.md` | Walkthrough of the original rcsm flat transformer. Useful as background before reading `flex_gen/TRANSFORMER_EXPLAINED.md`, but the flat design is superseded. |
| `notebooks/archive/README.md` | Old exploratory notebooks (`aidan_*`) — pre-anomaly-system, may diverge from current API. |

## Current SOTA

For amplitude-anomaly localisation on the corrected post-fix task:

- **Combined F1: 0.439** (root F1 0.400, desc F1 0.478, accuracy 0.921)
- Checkpoint: `flex_gen/training/checkpoints/multivariate_amplitude_sev_soft/best.pt`
- Config: 2+3 factored attention, `d_model=128`, severity-weighted CE with tuned policy (`τ_drop=0.03`, `s_ref=2.0`, `w_min=0.3`), class weights `[1, 8, 6]`.

Two other reference checkpoints sample different precision/recall trade-offs — see `training/checkpoints/CHECKPOINTS.md` for the full comparison.

## Open research questions

Ordered by what should be answered first. All assume CPU training (~30 min per 10k steps at `d_model=128`) unless noted.

### Do first — sanity checks

1. **Can the model learn the task at all on a trivially simple problem?** The current plateau (combined F1 ~0.42 on amplitude) might mean the task is intrinsically hard, but it might equally mean the model can't do **root-cause vs. descendant discrimination or per-tick localisation** in this architecture at all. Verify on a deliberately small problem and only then chase F1 on the full task.

   Suggested configurations to try (one variable at a time):
   - **Smallest reasonable**: composite base + layered DAG with `num_nodes=3`, all observed, single anomaly kind (e.g. `--kind amplitude`). Target: combined F1 > 0.7. If this fails, the architecture has a deeper problem and no amount of severity tuning or scaling will help.
   - **Single-batch overfit**: train repeatedly on one fixed batch (one DAG, one anomaly). The model *must* be able to memorise this. If it can't, there's a bug in the loss or the data path.
   - **Vary one axis at a time**: try `num_nodes ∈ {3, 5, 10}` with all observed, then partial observability, then deeper DAGs. Where does F1 first start to drop?
   - **Severity off**: rerun the simple-task setup with `--severity_tau_drop 1.0` (effectively turns severity off) to factor out that lever — confirms the model can learn without severity needing to bail it out.

   This is the prerequisite for everything below — there's no point running scaling curves or transfer experiments until we know the architecture can solve the trivial version of the problem.

2. **Eval noise floor.** Current eval is 8 batches; one experiment (2026-05-21 `eval32`) suggested ~±0.02 noise. Re-running `sev_soft` with `--eval_batches 32` would tighten every future comparison. Cheap to do once.

### Do next — promising directions, conditional on (1)

3. **Scaling curve.** Train at `d_model ∈ {128, 256, 512}` × 10k steps with `sev_soft` config; plot combined F1. A steep slope is the strongest evidence for a foundation-model direction; a shallow one tells us the bottleneck isn't capacity.
4. **Severity τ-drop sweep.** `τ_drop ∈ {0.01, 0.02, 0.05, 0.10}` at fixed `w_min=0.3`, `s_ref=2.0`. Find the F1-optimal cutoff. Current best `τ=0.03` is the only point sampled in this region.
5. **Cross-kind generalisation.** Train one model on `amplitude` + `extremum` jointly (currently we train one per kind). Zero-shot eval on `mean`. F1 > 0.3 zero-shot would be meaningful FM signal.
6. **Real-data transfer.** Fine-tune the synthetic-pretrained `sev_soft` model on a labelled public benchmark (Yahoo S5 / NAB / KDD CUP 2021). Compare to from-scratch on the same compute budget. If pretraining buys ≥2× sample efficiency, you have a transfer story.
7. **`sev_soft × longer training`.** Best step on `sev_soft` was 8 250/10 000 — model may not be converged. Run with `--steps 20000`.

All open TODOs from the full history are at the bottom of `CHANGELOG.md` under **Pending TODOs**.

## Running training

The multivariate trainer is the main entrypoint:

```bash
python -m flex_gen.training.train_multivariate --kind amplitude --run_name my_run
```

Common flags (full list: `--help`):

| Flag | Default | What |
|---|---|---|
| `--kind` | `extremum` | Anomaly kind: `amplitude` / `extremum` / `mean`. One model per kind. |
| `--run_name` | (none) | Checkpoint dir suffix: `multivariate_<kind>_<run_name>/`. |
| `--steps` | `10000` | Total optimiser steps. |
| `--batch_size` | `8` | Windows per gradient step. |
| `--d_model` | `128` | Transformer width. `256` is ≈1.5× slower per step. |
| `--num_layers` | `5` | Total encoder layers (split between temporal and cross-node). |
| `--num_temporal_layers` | `2` | Temporal layers; `num_layers − this` are cross-node. |
| `--w_root` / `--w_desc` | `8.0` / `10.0` | Class weights for root-cause / descendant in CE. |
| `--severity_tau_drop` | `0.10` | Severity floor; tokens below this are relabeled to normal. **Use `0.03` for SOTA tuning.** |
| `--severity_s_ref` | `1.0` | Severity normaliser; **use `2.0` for amplitude** (matches empirical mean). |
| `--severity_w_min` | `0.1` | Floor weight on kept anomaly tokens; **use `0.3` for SOTA tuning.** |
| `--p_anom` | `0.7` | Probability that any given training window contains an anomaly. |
| `--eval_batches` | `8` | Eval-set size; 8 is noisy (±0.02), `32` gives tighter comparisons at ~10% wall-clock cost. |
| `--resume` | (off) | Continue from `<ckpt_dir>/last.pt`. |

The univariate trainer (binary localisation, all kinds mixed) is `python -m flex_gen.training.train_univariate`.

## Environment setup

The Python environment is the conda env `synthetic_data` at:

```
/Users/aidanchen/projects/sqf_strategy/CMCStudentQuantitativeFund/ENTER/envs/synthetic_data/
```

It contains `causaldynamics`, `dysts`, `torch`, `numpy`, `matplotlib`, `pytest`. Always invoke that python binary directly — the project's working-directory `python` may be a different interpreter.

```bash
PY=/Users/aidanchen/projects/sqf_strategy/CMCStudentQuantitativeFund/ENTER/envs/synthetic_data/bin/python

# Test suite
$PY -m pytest flex_gen/tests/ -q

# Single test file
$PY -m pytest flex_gen/tests/test_severity.py -v

# Example dataset generation
$PY flex_gen/examples/random_dataset.py
$PY flex_gen/examples/configured_dataset.py
```

## Conventions

- **Label convention**: `0 = normal`, `1 = root-cause`, `2 = DAG-descendant`. Root-cause wins on overlap.
- **Tensor shapes**: trainer batches are `(B, N, W)` for input and labels, `(B, N, W, 3)` for logits. Generator outputs are `(T, N)` for series/labels/severity.
- **Severity tensor**: `(T, N) float32`, zero on normal tokens. Populated only when `GeneratorConfig.compute_severity=True`. The non-severity path through `_finalize` is the legacy default and remains bit-identical when `compute_severity=False`.
- **RNG**: `generator.py` uses `SeedSequence(seed).spawn(6)` to derive six independent streams (`dag`, `base`, `observed`, `anom`, `struct`, `causal`). Changing whether an anomaly is sampled does not shift the structural-pass RNG state — so `generate(seed=N)` and `generate(seed=N, anomaly_config={...})` produce the same DAG + observed set + edge weights. Use `generate_twin()` for bit-identical clean/anomaly pairs (including chaotic recipes).
- **Stateful flow + pre-structural anomalies are incompatible** (a windowed perturbation cascades through `x[t+1] = x[t] + …`). The generator raises `ValueError` rather than silently leaking. Causal kinds still work because they're post-structural.

## Things that look like bugs but aren't

- **Tests that don't pin numerical outputs**: existing tests assert shapes, finiteness, and structural invariants. Refactors that shift the seed→data mapping don't break them.
- **`base_meta['system'] == 'random'` after a chaotic NaN repair**: `base/chaotic.py` retries divergent ODE trajectories and falls back to Lorenz only when `system_name='random'`. The label stays `'random'` because that's what the user asked for; only the trajectory was repaired.
- **Joblib non-determinism for chaotic base**: `causaldynamics.solve_random_systems` uses parallel workers that consume `np.random` state non-deterministically. Two `seed=N` runs of the same chaotic recipe produce different trajectories. `generate_twin()` works around it by sharing one trajectory between clean and anom.
- **`UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False`** during training: PyTorch's nested-tensor fast path is incompatible with Pre-LayerNorm. Training proceeds normally without that specific speedup.
