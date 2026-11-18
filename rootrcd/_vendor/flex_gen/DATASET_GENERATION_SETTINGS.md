# Dataset Generation — Master Settings Reference

Single source of truth for every knob `FlexibleGenerator.generate(...)` understands, including the anomaly system. Each entry lists its default, what happens when left unspecified (auto-randomisation rule), and any structural constraints.

All sampling uses one `np.random.Generator` seeded from `GeneratorConfig.seed`. Resolved values are echoed back in `ds.config` for traceability. The output `GeneratedDataset` carries `full_series`, `observed_series`, `adjacency_matrix`, `root_node_mask`, `topo_order`, `observed_indices`, `config`, `base_meta`, `edge_meta`, `anomaly_labels`, `anomaly_specs`.

**Pipeline (in order):** DAG → base series → observed-channel selection → pre-structural anomalies (mutate `base_ts`) → structural equations → post-structural causal anomalies (mutate `full_ts`) → per-node z-score → label propagation.

---

## 1. Top-level (`GeneratorConfig`)

| Field | Default if unspecified | Notes |
|---|---|---|
| `dag_family` | `'random'` → `{'layered','powerlaw'}` uniform | |
| `base_family` | `'random'` → `{'composite','chaotic'}` uniform | |
| `structural_family` | `'random'` → `{'weighted_sum','flow'}` uniform | |
| `num_nodes` | `int U[5, 20]` | For layered DAGs without explicit `node_layer`, this drives the layer-shape inference. |
| `seq_len` | `1000` — fixed, not randomised | |
| `num_observed` | `None` | If both `num_observed` and `observed_fraction` are `None`, the latter is auto-sampled. |
| `observed_fraction` | `U[0.1, 1.0]` (when both `num_observed` and `observed_fraction` are unset) | Drives `_select_observed`. |
| `seed` | `None` | Any int seeds every downstream sampler including `causaldynamics` globals. |
| `dag_config` / `base_config` / `structural_config` | `None` → see per-family sections | Plain dicts, filtered into the matching dataclass. |
| `root_only_base` | `False` — fixed | When `True`, only roots get a generated base; non-roots receive structural-pass output only. |
| `anomaly_config` | `None` → no anomaly | See §6. |

---

## 2. DAG (`dag_config`)

### `LayeredDAGConfig` (when `dag_family='layered'`)

| Field | Default / auto-random |
|---|---|
| `node_layer` | If `num_nodes` is set: derived deterministically — 3 layers summing to `num_nodes`, middle two equal to `num_nodes // 3`. Else: `n_layers = int U[1, 5]`, each layer size `int U[1, 5]`. |
| `p_adj` | `U[0.3, 0.8]` — edge prob between adjacent layers |
| `p_skip` | `U[0.0, 0.3]` — edge prob between non-adjacent layers |

### `PowerLawDAGConfig` (when `dag_family='powerlaw'`)

| Field | Default / auto-random |
|---|---|
| `num_nodes` | Inherited from top-level. |
| `redirect_prob` | `U[0.1, 0.8]` — higher = more hub nodes (Krapivsky GNR). |
| `confounders` | `False` — fixed. The `generate_with_confounders` path is a rotated-overlay topology trick, not a real latent-confounder mechanism — latent-confounder semantics instead come from `observed_fraction < 1.0`. |

---

## 3. Base series (`base_config`)

Output shape: composite → `(T, N)`; chaotic → `(T, N, 3)` (full ODE state per node).

### `CompositeBaseConfig`

Composite generates each node as `S(t) + T(t) + V(t)` (seasonality + trend + volatility), each component sampled independently per node.

| Field | Default / auto-random |
|---|---|
| `seasonality` | `'random'` → per-node draw from `{'sine','square','triangle','none'}` |
| `trend` | `'random'` → per-node draw from `{'linear','quadratic','none'}` |
| `volatility` | `'random'` → per-node draw from `{'gaussian','increasing','garch'}` |
| `rms_low` | `0.15` — lower bound for per-component RMS rescaling |
| `rms_high` | `0.80` — upper bound |

Per-node-per-run sampling inside each component (not exposed):

| Component | Sampled params |
|---|---|
| Seasonality | `amp ~ LogU[0.3, 1.5]`, `freq ~ U[0.005, 0.05]`, `phase ~ U[0, 2π]` |
| Linear trend | `drift ~ U[-1.5, 1.5]`, intercept `U[-0.5, 0.5]` |
| Quadratic trend | per-coef `U[-1.0, 1.0]` / `U[-1.0, 1.0]` / `U[-0.5, 0.5]` (length-scaled) |
| Gaussian / increasing volatility | `base_sigma ~ U[0.05, 0.25]` |
| GARCH volatility | fixed `α=0.2, β=0.7, ω=0.1`; initial `σ ~ U[0.1, 0.3]` |
| RMS rescaling | `rms_S ~ U[rms_low, rms_high]`, `rms_T ~ U[rms_low, rms_high]`, `rms_V ~ U[0.15, 0.40]` |

`base_meta['nodes'][i]` records the chosen `(seasonality, trend, volatility)` triple per node.

### `ChaoticBaseConfig`

Chaotic emits the full 3-D ODE trajectory per node (no scalar readout — structural pass propagates each coord independently).

| Field | Default / auto-random |
|---|---|
| `system_name` | `'random'` — per-run pick from the `dysts` chaotic-system registry. Pin a string (e.g. `'Lorenz'`) to fix the attractor. |
| `burnin_steps` | `200` — fixed (perf-sensitive). |
| `noise` | `0.0` — fixed. Pin to enable observation noise during integration. |

`base_meta` records `system` and `active_indices`.

---

## 4. Structural equations (`structural_config`)

Mixing happens in topological order on top of the (anomaly-injected) base series.

### `WeightedSumConfig`

`x_i = base_i + activation(Σⱼ Wⱼ · x_j + bⱼ)` over parents `j`. Scalar `W[child]` per child, broadcast across all parents and (for chaotic) all 3 coords as a diagonal — no cross-coord mixing.

| Field | Default / auto-random |
|---|---|
| `activation_names` | `None` → all of `{identity, sin, sigmoid, tanh, relu}`. Per-node uniform pick. |
| `p_zero` | `U[0.0, 0.3]` — sparsity (probability of zeroing a weight). |
| `standardize` | `False` — fixed (changes the output scale contract). |

`edge_meta` returns `W_norms`, `W_scalar`, `b_scalar`, `activation_names` (the last three exist so causal anomalies can recompute child values in-window).

### `FlowConfig`

`x_i = base_i + Σ_p R[p,i] · x_p` over parents `p`, with `R = A / out_degree(A)` row-normalised.

| Field | Default / auto-random |
|---|---|
| `accumulate` | `False` — fixed. `True` switches to time-stepping mass balance. |
| `split_noise` | `U[0.0, 0.2]` — per-edge jitter on routing fractions before normalising. |
| `clamp_nonneg` | `True` — fixed. |

`edge_meta` returns the routing matrix `R`.

---

## 5. Post-generation (non-configurable)

1. **Per-node z-score.** After structural propagation and post-structural anomalies, every node is renormalised to mean=0 / std=1. Near-constant series (`std < 1e-6`) are left unchanged.
2. **Observed channel selection.** `observed_indices` is sampled *before* anomaly injection so clean and anomaly twins of the same seed share an observed set. Sampled without replacement, sorted.
3. **Anomaly labels.** `anomaly_labels` is a `(T, N) int8` array: `0` = normal, `1` = root-cause node within window, `2` = any DAG descendant of a root-cause node within window. Root-cause `1` wins on overlap.

---

## 6. Anomalies (`anomaly_config`)

The anomaly system has two execution stages with different mechanics:

- **Pre-structural** — mutates `base_ts` before the structural pass. Effects propagate through the DAG naturally and labels descendants `2`.
- **Post-structural causal** — mutates `full_ts` after the structural pass. Used for interventions on edge weights or noise that need access to the structural state.

Anomalies are injected only into observed nodes by default (`_resolve_target` filters by `observed_mask`); explicit `target=<int>` bypasses the mask.

### Top-level `anomaly_config` keys

| Key | Default | Notes |
|---|---|---|
| `kind` | `'random'` | One of the 13 kinds below, or `'random'` / `'none'`. Random pool is filtered to feasible kinds for the current DAG + base family. |
| `target` | `'random'` | `'random'` (any observed node), `'root'` (any observed root), or an `int` index (bypasses mask). |
| `count` | `1` | Number of independent injections. |
| `length_frac` | `U[0.1, 0.3]` | Window length as fraction of `seq_len`. `extremum` is forced to length 1. |
| Kind-specific params | see below | Sampled if absent. |

Window start is `int U[0, seq_len - length]`.

### Random-kind feasibility

When `kind='random'`, the pool is filtered:

- **Chaotic base**: pool restricted to `CAUSAL_KINDS + BASE_LEVEL_BOTH_FAMILIES` (i.e. `child_as_cause`, `structural_intervention`, `noise_inflate`, `generating_function_change`). Pre-structural composite-only kinds are not eligible.
- **No observed non-root node** (e.g. N=1 or all-roots-hidden): `child_as_cause` and `structural_intervention` are dropped from the pool.
- **No observed node with a base** (`root_only_base=True` with no observed root): `generating_function_change` is dropped.

If the user explicitly pins an infeasible kind, `sample_spec` raises `ValueError` with a clear message — the random-only fallback never substitutes silently.

### The 13 kinds

| Kind | Stage | Bases | Mechanism | Default params |
|---|---|---|---|---|
| `amplitude` | pre, pointwise | composite | `base_ts[w, n] *= factor` | `factor ~ U[0.1,0.5] ∪ U[2.0,10.0]` |
| `extremum` | pre, pointwise | composite | single-tick spike | `spike ~ ±U[2.0, 20.0]`, length forced 1 |
| `mean` | pre, pointwise | composite | additive shift over window | `shift ~ ±U[0.5, 1.0]` |
| `platform` | pre, pointwise | composite | overwrite window with constant | `value ~ U[-1, 1]` |
| `trend` | pre, pointwise | composite | linear ramp + persistent post-window offset | `slope ~ ±U[0.5, 2.0]` |
| `variance` | pre, pointwise | composite | add Gaussian noise scaled by `sigma = level·0.45 + 0.05` | `level ~ U[0, 1]` |
| `frequency` | pre, composite-aware | composite | re-synthesise seasonality with `freq · scale` | `freq_scale ~ U[0.3,0.6] ∪ U[1.7,3.0]` |
| `pattern` | pre, composite-aware | composite | re-synthesise seasonality as a different kind | `new_kind ∈ {sine,square,triangle}` |
| `pattern_shift` | pre, composite-aware | composite | re-synthesise seasonality with phase shift | `phase_shift ~ U[π/2, 3π/2]` |
| `generating_function_change` | pre, base-level | composite + chaotic | regenerate the segment under a different generator (composite: re-roll `(S,T,V)` triple; chaotic: integrate alternate ODE from current state). Left edge held continuous; right edge jumps. | composite: `(new_seasonality, new_trend, new_volatility)` sampled to differ from current. chaotic: `new_system` picked from 3-D system pool, distinct from current. |
| `child_as_cause` | post, causal | composite + chaotic | scale **all** parent→child edge weights of the target during the window | `weight_factor ~ Choice{0.0, 0.2, 5.0}` |
| `structural_intervention` | post, causal | composite + chaotic | zero **one** parent→child edge during the window (no renormalisation of remaining parents) | `parent` defaults to a random observed parent |
| `noise_inflate` | post, causal | composite + chaotic | additive Gaussian noise on target's window, σ scaled to `(noise_factor − 1) · resid_std` of that node | `noise_factor ~ U[3.0, 8.0]` |

Composite-aware (`frequency`, `pattern`, `pattern_shift`) read the original seasonality from `base_meta['nodes'][node]['seasonality']` and rebuild a window anchored to the local DC component to minimise edge discontinuities.

### Causal kind requirements

| Kind | Required structure |
|---|---|
| `child_as_cause` | An observed non-root target. Re-resolves automatically if a root was sampled. |
| `structural_intervention` | An observed non-root target with at least one parent. `parent` is sampled from observed parents (falls back to any parent). Pinning a non-parent raises. |
| `noise_inflate` | None — works on any observed node. |
| `generating_function_change` | Observed node that has its own base (under `root_only_base=True`, this means a root). |

### `anomaly_specs` output

Each spec is serialised as `{'kind', 'node', 'start', 'length', 'params'}`. The actual kind applied is the one stored — when the random-pool sampler downgrades, the resulting spec reflects the downgraded kind, never the originally-requested one.

---

## 7. Summary: random vs fixed

### Auto-randomised when unspecified

- Family choice (each axis independently): `dag_family`, `base_family`, `structural_family`
- `num_nodes` (`U[5, 20]`)
- `observed_fraction` (`U[0.1, 1.0]`)
- `LayeredDAGConfig.p_adj`, `p_skip`, `node_layer` (when `num_nodes` is unset)
- `PowerLawDAGConfig.redirect_prob`
- `CompositeBaseConfig.seasonality / trend / volatility` (per node)
- `ChaoticBaseConfig.system_name`
- `WeightedSumConfig.p_zero`, `activation_names` (per node)
- `FlowConfig.split_noise`
- `anomaly_config.kind` (when `'random'`), `target`, `length_frac`, all kind-specific params

### Fixed by default (pin to change)

- `seq_len = 1000`
- `root_only_base = False`
- `PowerLawDAGConfig.confounders = False`
- `ChaoticBaseConfig.burnin_steps = 200`, `noise = 0.0`
- `CompositeBaseConfig.rms_low = 0.15`, `rms_high = 0.80`
- `WeightedSumConfig.standardize = False`
- `FlowConfig.accumulate = False`, `clamp_nonneg = True`

---

## 8. Notebook usage

`flex_gen/notebooks/recipe_gallery.ipynb` pins the three family axes per recipe and lets the rest randomise per seed. The "anomaly twin" of each clean dataset uses the same seed + recipe + observed set so only the anomaly differs. For chaotic recipes the random pool auto-restricts to `CAUSAL_KINDS + BASE_LEVEL_BOTH_FAMILIES`.

Code-level entry points:

- `flex_gen/config.py` — every dataclass listed here
- `flex_gen/generator.py:FlexibleGenerator.generate` — orchestration
- `flex_gen/anomalies/spec.py` — `sample_spec`, `_feasible_kinds`, `ALL_KINDS` / `POINTWISE_KINDS` / `COMPOSITE_AWARE_KINDS` / `CAUSAL_KINDS` / `BASE_LEVEL_BOTH_FAMILIES`
- `flex_gen/anomalies/registry.py` — `ANOMALY_REGISTRY`, `CAUSAL_ANOMALY_REGISTRY`
- `flex_gen/anomalies/{pointwise,composite_aware,causal,generating_function}.py` — injectors
- `flex_gen/anomalies/labels.py` — `build_labels` (root-cause vs descendant propagation)
