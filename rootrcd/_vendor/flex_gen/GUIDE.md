# flex_gen: A Thorough Technical Guide

> *How to understand, run, and explain the flexible synthetic time-series generator.*

---

## Table of Contents

1. [The Problem flex_gen Solves](#1-the-problem-flex_gen-solves)
2. [The Master Equation](#2-the-master-equation)
3. [The Three-Axis Architecture](#3-the-three-axis-architecture)
4. [Axis A — DAG Topology](#4-axis-a--dag-topology)
   - [A1: Layered DAG](#a1-layered-dag)
   - [A2: Power-Law DAG](#a2-power-law-dag)
5. [Axis B — Base Series](#5-axis-b--base-series)
   - [B1: Composite Base](#b1-composite-base)
   - [B2: Chaotic Base](#b2-chaotic-base)
6. [Axis C — Structural Equations](#6-axis-c--structural-equations)
   - [C1: Weighted-Sum](#c1-weighted-sum)
   - [C2: Flow / Conservation](#c2-flow--conservation)
7. [The Generator Orchestration Layer](#7-the-generator-orchestration-layer)
8. [The GeneratedDataset Object](#8-the-generateddataset-object)
9. [Config System](#9-config-system)
10. [How to Run](#10-how-to-run)
11. [End-to-End Worked Example](#11-end-to-end-worked-example)
12. [Design Decisions and Why They Matter](#12-design-decisions-and-why-they-matter)
13. [The Reuse Map: What Comes from Causaldynamics](#13-the-reuse-map-what-comes-from-causaldynamics)
14. [File-by-File Reference](#14-file-by-file-reference)

---

## 1. The Problem flex_gen Solves

When you build a model that learns causal structure from time series — say, a graph neural network that tries to recover which sensors causally influence which — you need **ground-truth data**. You need to know exactly how the data was generated: which nodes are causes, which are effects, and what mathematical rule connects them.

Real-world data never gives you this. Real temperature sensors or stock prices don't come with a labelled causal graph.

**flex_gen solves this by generating synthetic multivariate time series where you control every aspect of causality:**

- You specify (or randomise) the **causal graph** — which nodes cause which.
- You specify (or randomise) the **intrinsic character** of each node — is it a sine wave? a chaotic attractor? a slowly drifting trend?
- You specify (or randomise) the **mixing rule** — how does a parent's value propagate to its child?

The output is a dataset where you know the ground truth perfectly, making it ideal for training, benchmarking, and ablation studies.

---

## 2. The Master Equation

Every node in flex_gen obeys exactly one equation:

```
x_i(t) = base_i(t) + f_i( {x_j(t) : j ∈ Parents(i)} )
```

In words:
- **`base_i(t)`** is the node's own independent signal — what it "would look like" if no other nodes influenced it.
- **`f_i(Parents)`** is the causal contribution arriving from upstream nodes.
- **Root nodes** (nodes with no parents) simplify to `x_i(t) = base_i(t)`.

**`root_only_base` mode:** Setting `root_only_base=True` restricts the base series to root nodes only. Non-root nodes receive `base_i(t) = 0` — they are pure flow accumulators that start from zero before parent contributions are added:

```
x_i(t) = base_i(t)              [root nodes — exogenous supply]
x_i(t) = f_i(Parents)           [non-root nodes — pure accumulator]
```

This matches the `aidan_cd_conservation_flow.ipynb` design, where only root nodes inject external supply into the system.

The three axes of flex_gen correspond directly to the three degrees of freedom in this equation:

| Axis | Controls | Implementation choices |
|------|----------|------------------------|
| A — DAG | Which nodes are in `Parents(i)` | Layered, Power-law |
| B — Base | What `base_i(t)` looks like | Composite signal, Chaotic attractor |
| C — Structural | What function `f_i` computes | Weighted sum, Flow/conservation |

These three axes are **completely orthogonal**: you can freely combine any DAG with any base series and any structural equation. This is the core design philosophy.

---

## 3. The Three-Axis Architecture

```
FlexibleGenerator.generate()
         │
         ├─── [A] DAGGenerator.generate()
         │         Produces: adjacency matrix A (N×N), topo_order, root_mask
         │
         ├─── [B] BaseSeriesGenerator.generate_all()
         │         Input:  N (from A), seq_len
         │         Produces: base_ts (T×N) — one independent series per node
         │
         ├─── [C] StructuralEquationGenerator.apply()
         │         Input:  base_ts, A, topo_order
         │         Produces: full_ts (T×N) — causally mixed series
         │
         └─── _select_observed()
                   Input:  full_ts, num_observed / observed_fraction
                   Produces: observed_series (T×C), where C ≤ N
```

Each axis is an **abstract class** with two concrete implementations:

```
DAGGenerator          BaseSeriesGenerator       StructuralEquationGenerator
├── LayeredDAGGen     ├── CompositeBaseGen       ├── WeightedSumGenerator
└── PowerLawDAGGen    └── ChaoticBaseGenerator   └── FlowGenerator
     (A1)   (A2)          (B1)         (B2)           (C1)      (C2)
```

The generator produces all six combinations and any of them can be set to `'random'` to let flex_gen pick at runtime.

---

## 4. Axis A — DAG Topology

### What the DAG encodes

The DAG (Directed Acyclic Graph) is stored as an **adjacency matrix** `A` of shape `(N, N)` where:

```
A[i, j] = 1   means   node i causes node j   (edge i → j)
A[i, j] = 0   means   no direct edge from i to j
```

The DAG is acyclic by construction — there are no feedback loops. This is the standard assumption for structural causal models.

Along with `A`, every DAG generator also returns:
- **`topo_order`** — a list of node indices sorted so that every parent always comes before its children. This is essential for propagating causal effects correctly.
- **`root_mask`** — a boolean array where `True` marks nodes with no incoming edges (no parents). Root nodes are purely driven by their base series.

---

### A1: Layered DAG

**File:** `dag/layered.py` | **Config:** `LayeredDAGConfig`

**The concept:** Think of a feedforward neural network. Neurons in layer 0 feed layer 1, layer 1 feeds layer 2, and so on. The layered DAG replicates this topology: nodes are grouped into layers, and edges only travel forward (from lower-index layers to higher-index layers).

**How it's built (step by step):**

1. You specify `node_layer = (4, 6, 4)`, meaning: 4 nodes in layer 0, 6 in layer 1, 4 in layer 2. Total N = 14.

2. Global node indices are assigned sequentially:
   - Layer 0: nodes 0, 1, 2, 3
   - Layer 1: nodes 4, 5, 6, 7, 8, 9
   - Layer 2: nodes 10, 11, 12, 13

3. For every pair of nodes `(u, v)` where `u` is in an earlier layer than `v`, an edge `u → v` is drawn with probability:
   - `p_adj = 0.5` if `v` is in the immediately next layer
   - `p_skip = 0.1` if `v` is in a layer two or more steps ahead

4. **Repair pass:** If any non-root-layer node ended up with zero parents (due to random misses), forcibly add one edge from a node in the immediately preceding layer. This guarantees the causal graph is connected enough to be interesting.

5. Topological order is computed with Kahn's algorithm (`utils/dag_utils.py`).

**Why this topology?** It gives you control over network "depth" and "width". A wide layer 1 with many nodes models a scenario where many intermediate processes mediate between causes and effects. Skip connections (p_skip) add realism — in real systems, some nodes influence downstream nodes not just one hop away.

**Key config:**
```python
LayeredDAGConfig(
    node_layer = (4, 6, 4),   # nodes per layer; sum = total N
    p_adj      = 0.5,         # edge prob between adjacent layers
    p_skip     = 0.1,         # edge prob between non-adjacent layers
)
```

**Special behaviour with `num_nodes`:** If you pass `num_nodes=8` to the generator without specifying `node_layer`, flex_gen auto-derives a 3-layer partition that sums to 8: it sets `node_layer = (4, 2, 2)`. The formula is: middle and last layers each get `N // 3` nodes, and the first layer absorbs the remainder.

---

### A2: Power-Law DAG

**File:** `dag/powerlaw.py` | **Config:** `PowerLawDAGConfig`

**The concept:** Real-world networks (the internet, citation graphs, social networks) tend to have a few nodes with many connections ("hubs") and many nodes with few connections. This follows a power-law degree distribution. The GNR (Growing Network with Redirection) model from Krapivsky et al. (2001) generates graphs with this property.

**How it works:** The model builds the graph incrementally. Each new node `i` picks a target `j` to connect to. With probability `redirect_prob`, it instead redirects to `j`'s ancestor in the existing tree. This redirection mechanism creates hubs: popular nodes attract even more edges because they're the ancestors of many other nodes.

**Under the hood, flex_gen delegates entirely to `causaldynamics.scm.sample_scale_free_DAG`.**

The acyclicity of the returned graph is guaranteed by the GNR construction — edges always point from newer nodes to older ones in the growth sequence. The topological order is computed by Kahn's algorithm (since the matrix isn't guaranteed to be upper-triangular).

**Key config:**
```python
PowerLawDAGConfig(
    num_nodes     = 10,
    redirect_prob = 0.5,   # higher → more hub-like (scale-free)
    confounders   = False, # True adds hidden common causes
)
```

**Redirect probability intuition:**
- `redirect_prob = 0.0` — purely random attachment (Erdős–Rényi-like trees)
- `redirect_prob = 0.5` — moderate hub formation
- `redirect_prob → 1.0` — extreme hub: one or two nodes become ancestors of almost everything

---

## 5. Axis B — Base Series

The base series is what each node "looks like on its own" before any causal influence from parents is applied. Every node gets its own independently generated `base_ts[:, i]` of length `T`.

---

### B1: Composite Base

**File:** `base/composite.py` | **Config:** `CompositeBaseConfig`

**The concept:** Real-world time series rarely look like pure noise. They have seasonal patterns (daily/weekly cycles), long-term trends (growth, decay), and volatility clusters (calm periods followed by turbulent ones). The composite base models all three independently and mixes them.

**The formula:**
```
base_i(t) = rescale(S(t)) + rescale(T(t)) + rescale(V(t))
```

Each component is first rescaled to a target RMS (root mean square energy) level drawn randomly from `[rms_low, rms_high]`, then they're summed.

**Component 1 — Seasonality S(t):**

| Option | What it looks like | How it's made |
|--------|--------------------|---------------|
| `sine` | Smooth oscillation | `A * sin(2π * freq * t + φ)` |
| `square` | Abrupt on/off switching | `scipy.signal.square(...)` |
| `triangle` | Linear ramps up and down | `scipy.signal.sawtooth(..., width=0.5)` |
| `none` | No oscillation | All zeros |

Amplitude `A` is log-uniformly drawn from `[0.3, 1.5]`. Frequency `freq` is drawn from `[0.005, 0.05]` — this corresponds to periods between 20 and 200 timesteps. Phase `φ` is random, so different nodes don't oscillate in sync.

**Component 2 — Trend T(t):**

| Option | What it looks like | How it's made |
|--------|--------------------|---------------|
| `linear` | Straight drift up or down | `a*t + b` where drift is bounded |
| `quadratic` | Curved drift | `a*t² + b*t + c` |
| `none` | Stationary | All zeros |

**Component 3 — Volatility V(t):**

This is noise with a time-varying standard deviation.

| Option | What it looks like | How it's made |
|--------|--------------------|---------------|
| `gaussian` | Constant-amplitude noise | `σ * η(t)` where `σ` is fixed |
| `increasing` | Noise grows over time | `σ * (1 + 2t/T) * η(t)` |
| `garch` | Volatility clusters (calm then turbulent) | GARCH(1,1) process |

The GARCH model deserves explanation. It's commonly used in finance to model "volatility clustering" — the empirical observation that large price moves tend to cluster in time. The formula updates the variance recursively:

```
σ(t) = sqrt( ω + α·σ²(t-1) + β·σ(t-1) )
```

with `ω=0.1, α=0.2, β=0.7`. Periods with high σ will generate large noise, which feeds back to keep σ high on the next step. This creates bursts of turbulence.

**RMS rescaling — the key normalisation step:**

Before summing, each component is rescaled to have a specific energy level:
```python
def rescale_to_rms(x, target):
    return x * (target / rms(x))
```

where `rms(x) = sqrt(mean(x²))`. This ensures that a node with a weak trend and strong seasonality doesn't become dominated by the seasonality just because it happened to have large amplitude. You're controlling the relative contribution of each component by setting the target RMS levels.

The sum is returned directly. Post-generation z-scoring in `generator.py` normalises all base/structural combinations uniformly to mean=0, std=1.

---

### B2: Chaotic Base

**File:** `base/chaotic.py` | **Config:** `ChaoticBaseConfig`

**The concept:** Chaos theory gives us deterministic systems that produce wildly complex, non-repeating, sensitive-to-initial-conditions trajectories. These are great for modelling base signals that are internally complex but not seasonal — think turbulence, electroencephalography, financial microstructure.

**Under the hood, this reuses causaldynamics, which wraps the `dysts` library** — a collection of 115+ three-dimensional chaotic dynamical systems (Lorenz, Rössler, Duffing, Halvorsen, Thomas, and many more).

**How it works step by step:**

1. Each chaotic system lives in 3D phase space: at every timestep, it produces a vector `(x, y, z)`.

2. flex_gen generates `T_total = seq_len + burnin_steps` timesteps per node. The first `burnin_steps` are discarded ("burn-in") so that the trajectory has had time to reach its attractor. Otherwise the data would contain the transient from the arbitrary initial condition.

3. Each node's 3D trajectory is collapsed to a scalar via one of four **readout** modes. Pick whichever matches the structure you want downstream:

   **Coordinate selection** — project by picking one axis.
   - `dimension=0|1|2` — every node uses the same axis (x, y, or z).
   - `dimension=None` (default) — each node independently picks a random axis. Prevents trivial correlation between nodes that happen to share a system family.

   **Linear projection** — project by a weighted combination `a*x + b*y + c*z`.
   - `projection=(a, b, c)` — every node uses the same projection vector.
   - `projection='random'` — each node gets an independently-sampled unit-norm projection vector (Gaussian, L2-normalised). Useful when you want to mix information from all three phase-space coordinates without a fixed axis bias.

   `projection` takes precedence over `dimension` when both are set. Coord selection is a special case of linear projection (one-hot vector), so under the hood all four modes run through the same einsum.

4. The resulting `base_ts` has shape `(seq_len, N)`. Only the scalar is used downstream; the full 3D trajectories remain in `meta['raw_trajectories']` for debugging only.

**Fixed vs. random system:**
- `system_name='Lorenz'` — all N nodes are independent instances of the Lorenz system with randomised initial conditions
- `system_name='random'` — each of the N nodes is an independently chosen random chaotic system

**Performance note:** Integrating ODEs is slow. With large `N` or `seq_len`, this can take minutes. For tests and quick experiments, use `num_nodes ≤ 4`, `seq_len ≤ 200`, `burnin_steps=50`.

---

## 6. Axis C — Structural Equations

The structural equation generator takes `base_ts` (independent signals) and the DAG `A`, and produces `full_ts` by injecting causal dependencies. This is where parents actually "cause" their children.

The rule: **process nodes in topological order**. This guarantees that when you compute node `j`'s value, all of `j`'s parents have already been finalised.

---

### C1: Weighted-Sum

**File:** `structural/weighted_sum.py` | **Config:** `WeightedSumConfig`

**The equation:**
```
x_i(t) = base_i(t)                                           [root nodes]
x_i(t) = base_i(t) + activation( Σ_j  W[j] * x_j(t) + b[j] )   [non-roots]
```

where the sum runs over all parents `j` of node `i`.

**What's happening:** Each parent `j` has a learned (randomly initialised) scalar weight `W[j]` and bias `b[j]`. The parent's time series is multiplied by this weight, offset by the bias, and all parents' contributions are summed. An activation function is applied to the sum before adding it to the base series.

**Under the hood — wrapping causaldynamics:**

flex_gen uses `node_dim=1` throughout, so each weight `W[j]` is a scalar (shape `(1,1)`), each bias is a scalar, and `x` has shape `(T, N, 1)` — one dimension per node. The causaldynamics helper `propagate_mlp_at_node` (named for its origin in that library, not for any multi-layer structure) looks at the transposed adjacency matrix `A_T` to find the parents of `node`, selects their weights and values, and returns the weighted sum as a `(T, 1)` tensor.

The critical design choice: **causaldynamics' own higher-level routine zeroes non-root nodes before propagating.** It was designed for a setup where roots provide the signal and non-roots are entirely determined by parents. Our DSCM equation adds `base_i(t)` for all nodes — including non-roots. So we bypass that routine and write our own loop, using only the per-node helper:

```python
x = base_ts.copy()          # all nodes start with their base series
for node in topo_order:
    res = propagate_mlp_at_node(x, node, A_T, W, b, activation)
    if res is not None:      # res is None for root nodes (no parents)
        x[:, node] += res   # ADD parent contribution to existing base
```

This tiny difference is the key. Root nodes: `x[:, node]` stays as `base_ts[:, node]` (res is None). Non-root nodes: `x[:, node] = base_ts[:, node] + parent_contribution`.

**Activation functions:**

By default, flex_gen samples uniformly from all available activations: `identity, sin, sigmoid, tanh, relu`. Each node gets its own activation function drawn independently. You can restrict this:
```python
structural_config = {'activation_names': ['tanh', 'relu']}
```
Using `identity` means pure linear mixing. Using `tanh` means contributions are squashed before being added — the child can't be pushed to extreme values by a very large parent.

---

### C2: Flow / Conservation

**File:** `structural/flow.py` | **Config:** `FlowConfig`

**The concept:** Some real systems don't mix signals additively — they route them. Think of a supply chain: a warehouse routes its stock to distribution hubs, which route to delivery endpoints. The quantity flowing from node `i` to node `j` is a fraction of node `i`'s current inventory. This is a conservation law.

**Step 1: Build the routing matrix R**

```
R[i, j] = A[i, j] / out_degree(i)
```

If node `i` has edges to nodes `j1, j2, j3` (out-degree 3), then `R[i, j1] = R[i, j2] = R[i, j3] = 1/3`. Each child receives an equal fraction of the parent's output. Row sums of `R` are ≤ 1 (sinks with out-degree 0 have all-zero rows).

**Optional noise:** If `split_noise > 0`, a small random perturbation is added to each `R[i,j]` before normalising, so the routing is unequal between children. This models real-world imperfect routing.

**Mode 1: Equilibrium (accumulate=False, default)**

Process nodes in topological order. For each non-root node `j`:
```
x_j(t) = base_j(t) + Σ_i  R[i, j] * x_i(t)
```

This is called "equilibrium" because it computes the steady-state instantaneously at each timestep. The system sees each timestep independently — there's no memory from `t-1` to `t`. This mode is fast and deterministic given the base series.

**Mode 2: Accumulation (accumulate=True)**

Models a system with **inventory** — nodes accumulate stock over time. At each timestep:
```
x(t) = x(t-1) + inflow(t-1) - outflow(t-1) + base_ts(t)
```

where:
- `flow[i,j](t) = R[i,j] * x_i(t)` — flow from i to j at time t
- `inflow_j(t) = Σ_i flow[i,j](t)` — total incoming flow to j
- `outflow_i(t) = Σ_j flow[i,j](t)` — total outgoing flow from i
- `base_ts(t)` is the external supply/injection at this timestep

If `clamp_nonneg=True`, inventories are clamped to ≥ 0 at each step (no negative stock).

**Why two modes?** Equilibrium is fast and good when you want causal mixing without memory. Accumulation is more realistic for physical systems (water flow, supply chains, signal propagation in networks with delays).

---

## 7. The Generator Orchestration Layer

**File:** `generator.py`

`FlexibleGenerator` is the public interface. Its `generate()` method ties all three axes together in a fixed pipeline. Here's the exact execution sequence with the rationale for each step:

### Step 1: Resolve Config

```python
cfg = self._resolve_config(config, kwargs)
```

You can pass a `GeneratorConfig` object, keyword arguments, or both. kwargs always override the config. This gives you maximum flexibility:

```python
gen.generate(seed=42)                        # pure kwargs
gen.generate(config=cfg)                     # pure config object
gen.generate(config=cfg, seq_len=100)        # override one field
```

### Step 2: Initialise the RNG

```python
rng = np.random.default_rng(cfg.seed)
```

flex_gen maintains its own `rng` instance (`np.random.Generator`) for all internal randomness. This is separate from the global numpy seed, which means flex_gen's sampling doesn't interfere with your own code's random state.

### Step 3: Resolve 'random' family names

```python
dag_family = rng.choice(['layered', 'powerlaw'])   # if dag_family == 'random'
```

When any family is set to `'random'`, the actual choice is made here, **before** setting the global seed. This ensures that the family selection is itself reproducible (part of the same deterministic RNG chain from `cfg.seed`), but doesn't consume global random state.

### Step 4: Set global seeds

```python
set_rng_seed(cfg.seed)   # from causaldynamics.utils
```

This seeds numpy, torch, and Python's `random` module globally. It's called after the family selection so that causaldynamics internals (which use global numpy/torch state) are reproducible.

### Step 5: Generate DAG → base series (root nodes only if `root_only_base`) → structural equations → normalisation → observed selection

Each step feeds into the next. The actual `N` (number of nodes) comes from `A.shape[0]` after DAG generation — for layered DAGs, this may differ from `cfg.num_nodes`.

**`root_only_base` selective generation:** When `root_only_base=True`, the `root_mask` is passed directly into `generate_all()` as a parameter:

```python
mask = root_mask.astype(bool) if cfg.root_only_base else None
base_ts, base_meta = base_gen.generate_all(N, cfg.seq_len, rng, root_mask=mask)
```

Inside `generate_all()`, both `CompositeBaseGenerator` and `ChaoticBaseGenerator` use `np.where(root_mask)` to derive `active_indices` and only iterate over (or solve ODEs for) root nodes. Non-root columns are never written to — they remain zero from the `np.zeros(...)` initialisation. The structural equations then receive a `base_ts` where non-root columns are exactly zero.

**Post-generation normalisation:** After the structural equations produce `full_ts`, every node is z-scored independently:

```python
means = full_ts.mean(axis=0)
stds  = full_ts.std(axis=0)
stds  = np.where(stds < 1e-6, 1.0, stds)   # leave near-constant nodes unchanged
full_ts = (full_ts - means) / stds
```

This is applied unconditionally across all base/structural combinations. Without it, composite base produces `full_ts` on a scale of roughly `[-2, 2]` while chaotic base (raw ODE values) can be `[-20, 20]` or larger, and flow with `accumulate=True` grows without bound. Z-scoring brings every combination to mean=0, std=1 before any model sees the data. Shape, temporal patterns, and causal relationships are fully preserved — z-score is a per-node linear rescaling.

### Step 6: Build and return GeneratedDataset

Everything is wrapped into a `GeneratedDataset` dataclass with a fully serialisable `config` dict (JSON-safe: all Python primitives, no numpy arrays in config).

---

## 8. The GeneratedDataset Object

```python
@dataclass
class GeneratedDataset:
    full_series:      np.ndarray   # shape (T, N)
    observed_series:  np.ndarray   # shape (T, C),  C ≤ N
    adjacency_matrix: np.ndarray   # shape (N, N),  A[i,j]=1 → i→j
    root_node_mask:   np.ndarray   # shape (N,),    bool
    topo_order:       List[int]    # length N
    observed_indices: np.ndarray   # shape (C,),    int
    config:           dict         # JSON-serialisable
    base_meta:        dict         # per-node base metadata
    edge_meta:        dict         # structural equation metadata
    anomaly_labels:   None         # hook for future use
```

**Shape convention:** Rows are time, columns are nodes. `full_series[t, i]` is the value of node `i` at time `t`. This matches the convention used in pandas (`df.iloc[t, i]`) and most time-series libraries.

**full_series vs. observed_series:** `full_series` contains all `N` latent nodes. `observed_series` is a column-subset: `observed_series = full_series[:, observed_indices]`. In real experimental designs, you rarely observe all variables — this lets you simulate partially observable systems.

**adjacency_matrix:** `A[i, j] = 1` means there is a directed causal edge from node `i` to node `j`. To find all parents of node `j`: `np.where(A[:, j])[0]`. To find all children of node `i`: `np.where(A[i, :])[0]`.

**root_node_mask:** Nodes where `A[:, j].sum() == 0`. Root nodes are purely exogenous — nothing causes them in the model. Their time series is exactly their `base_ts`.

**topo_order:** The ordering guarantees that if you iterate `for node in topo_order`, any parent of `node` has already been processed. This is used internally by the structural equation generators and is available to you for custom downstream processing.

**config:** A plain Python dict that is `json.dumps`-safe. It captures everything needed to reproduce the dataset:
```python
import json
json.dumps(ds.config)   # always works
```

**base_meta:** For composite, records per-node `{'seasonality': ..., 'trend': ..., 'volatility': ...}`. For chaotic, records `{'system': ..., 'readout_mode': ..., 'dim_per_node': [...], 'projection_per_node': (N, 3), 'raw_trajectories': (T, N, 3)}`. `dim_per_node[i] = -1` for nodes that used a linear projection; `projection_per_node[i]` is the (unit-norm for random, otherwise as given) 3-vector applied to node `i`'s trajectory.

---

## 9. Config System

**File:** `config.py`

All configs are **frozen dataclasses** — immutable once created. This guarantees that a config object fully and unambiguously describes a generation run.

```python
from flex_gen.config import GeneratorConfig, LayeredDAGConfig

# Top-level config
cfg = GeneratorConfig(
    dag_family        = 'layered',
    base_family       = 'composite',
    structural_family = 'weighted_sum',
    num_nodes         = 12,
    seq_len           = 500,
    seed              = 42,
    dag_config        = {'node_layer': (4, 4, 4), 'p_adj': 0.6},
    base_config       = {'seasonality': 'sine', 'trend': 'linear', 'volatility': 'garch'},
    structural_config = {'activation_names': ['tanh', 'relu']},
)
```

Sub-configs (`dag_config`, `base_config`, `structural_config`) are passed as plain **dicts**, not as dataclass instances. The generator unpacks them into the appropriate sub-config dataclass internally, filtering out any unknown keys. This means you only need to specify the fields you care about — everything else uses its default.

**The 'random' sentinel:** Setting any family to `'random'` defers the choice to runtime. This is the default for all three families. It's useful for data augmentation (generate a diverse pool with `seed=0, 1, 2, ...`) or for stress-testing downstream models across different generating processes.

### Random-by-default knobs

Drive the whole generator with just a `seed` — everything listed below is sampled per run (and the sampled value is recorded in `ds.config` for reproducibility). Pin any field to a concrete value to skip its auto-sample.

| Knob | Auto-sampled range | Source |
|---|---|---|
| `num_nodes` | `int U[5, 20]` | `generator.py` |
| `observed_fraction` (if `num_observed` also unset) | `U[0.1, 1.0]` | `generator.py` |
| `LayeredDAGConfig.node_layer` (if `num_nodes` unset) | `1..5 layers × 1..5 nodes/layer` | `generator.py` |
| `LayeredDAGConfig.p_adj` | `U[0.3, 0.8]` | `generator.py` |
| `LayeredDAGConfig.p_skip` | `U[0.0, 0.3]` | `generator.py` |
| `PowerLawDAGConfig.redirect_prob` | `U[0.1, 0.8]` | `generator.py` |
| `CompositeBaseConfig.seasonality / trend / volatility` | per-node uniform choice | `base/composite.py` |
| `ChaoticBaseConfig.noise` | `U[0.0, 0.05]` | `generator.py` |
| `WeightedSumConfig.p_zero` | `U[0.0, 0.3]` | `generator.py` |
| `FlowConfig.split_noise` | `U[0.0, 0.2]` | `generator.py` |

### Deliberately fixed (flipping changes *what* the dataset is, not its distribution)

| Knob | Why fixed |
|---|---|
| `FlowConfig.accumulate`, `FlowConfig.clamp_nonneg` | Semantics of the structural equation (single-pass vs time-step, physical inventory). |
| `WeightedSumConfig.standardize` | Changes the output scale contract; interacts with the post-generation z-score. |
| `GeneratorConfig.root_only_base` | Changes what "base series" means (only-roots vs all-nodes). |
| `GeneratorConfig.seq_len` | Downstream consumers (Moirai context length, plotting) expect a known `T`. |
| `ChaoticBaseConfig.burnin_steps` | Perf-sensitive; randomising it makes wall-time per run unpredictable. |
| `CompositeBaseConfig.rms_low / rms_high` | These already define the range inside which per-node RMS is sampled. |
| `PowerLawDAGConfig.confounders` | See note below — default `False` and no longer auto-sampled. |

### Latent confounders

`flex_gen` produces **latent confounders through partial observation**, not through the `PowerLawDAGConfig.confounders` flag. When `observed_fraction < 1.0`, any hidden node with ≥2 observed children is, from the observer's point of view, an unobserved common cause — the classical hidden-confounder pattern.

The underlying `causaldynamics` `confounders=True` path (`scm.py:81-112`) is a topology trick that overlays two GNR DAGs with one rotated 90° and clips to a DAG. It produces denser graphs but **no hidden nodes** — every node in its output is observed. Because that flag doesn't give you real latent-confounder semantics, it is no longer auto-randomised and defaults to `False`. You can still pin `dag_config={'confounders': True}` to opt back in explicitly if you want the rotated-overlay topology.

---

## 10. How to Run

### Environment

flex_gen runs inside the `synthetic_data` conda environment. All dependencies (`causaldynamics`, `dysts`, `torch`, `numpy`, `scipy`) are already installed there.

```bash
# Activate the environment (if not using conda run)
conda activate synthetic_data

# Or prefix every command with:
conda run -n synthetic_data python <script>
```

### From the project root

The project root is `/Users/aidanchen/projects/data_synthetic_generation/`. flex_gen is a local package — it needs to be on the Python path:

```bash
cd /Users/aidanchen/projects/data_synthetic_generation
conda run -n synthetic_data python -c "from flex_gen import FlexibleGenerator; ..."
```

Or in a script, add to sys.path:
```python
import sys
sys.path.insert(0, '/Users/aidanchen/projects/data_synthetic_generation')
from flex_gen import FlexibleGenerator
```

### Minimal usage

```python
from flex_gen import FlexibleGenerator

gen = FlexibleGenerator()
ds = gen.generate(seed=42)

print(ds.full_series.shape)    # e.g. (1000, 10)
print(ds.config['dag_family']) # e.g. 'layered'
```

### Run the test suite

```bash
cd /Users/aidanchen/projects/data_synthetic_generation
conda run -n synthetic_data python -m pytest flex_gen/tests/ -v
# 62 tests, ~23 seconds
```

The tests are split into four files:
- `test_dag.py` — Kahn's sort, layered DAG, power-law DAG (12 tests)
- `test_base.py` — composite variants, chaotic variants, reproducibility (17 tests)
- `test_structural.py` — weighted-sum, flow, both modes (12 tests)
- `test_generator.py` — end-to-end, all combinations, config override, root_only_base (24 tests)

### Run the examples

```bash
# Explicit families, fast:
conda run -n synthetic_data python -c "
import sys; sys.path.insert(0, '.')
exec(open('flex_gen/examples/configured_dataset.py').read())
"

# Outputs:
# Example 1 — layered + composite + weighted_sum: (500, 14)
# Example 2 — powerlaw + chaotic + flow:          (1000, 10)
# Example 3 — reproducibility check:              PASSED
# Example 4 — 50% observed:  full=(200, 20), observed=(200, 10)
```

---

## 11. End-to-End Worked Example

Let's trace exactly what happens when you call:

```python
ds = gen.generate(
    dag_family        = 'layered',
    base_family       = 'composite',
    structural_family = 'weighted_sum',
    dag_config        = {'node_layer': (3, 4), 'p_adj': 1.0, 'p_skip': 0.0},
    num_nodes         = 7,   # ignored; layered uses sum(node_layer) = 7
    seq_len           = 5,   # tiny, for illustration
    seed              = 0,
)
```

**Step 1 — DAG generation:**

`node_layer = (3, 4)` → Layer 0: nodes {0, 1, 2}; Layer 1: nodes {3, 4, 5, 6}.

With `p_adj=1.0`, every node in layer 0 gets an edge to every node in layer 1:
```
A = [[0, 0, 0, 1, 1, 1, 1],
     [0, 0, 0, 1, 1, 1, 1],
     [0, 0, 0, 1, 1, 1, 1],
     [0, 0, 0, 0, 0, 0, 0],
     [0, 0, 0, 0, 0, 0, 0],
     [0, 0, 0, 0, 0, 0, 0],
     [0, 0, 0, 0, 0, 0, 0]]
```
`root_mask = [True, True, True, False, False, False, False]`
`topo_order = [0, 1, 2, 3, 4, 5, 6]`

**Step 2 — Base series generation:**

7 independent sine+linear+gaussian series of length 5 are generated. Conceptually:
```
base_ts:
  t=0:  [0.3,  -0.1, 0.8,  0.4,  -0.6, 0.2,  0.9]
  t=1:  [0.5,   0.1, 0.6,  0.3,  -0.4, 0.0,  0.7]
  ...
```

**Step 3 — Structural equations (weighted sum):**

Random weights `W[i]` and biases `b[i]` are drawn (one scalar per node).

Processing in topo order `[0, 1, 2, 3, 4, 5, 6]`:
- Nodes 0, 1, 2 are roots → no parent contribution → `full_ts[:, 0] = base_ts[:, 0]`, etc.
- Node 3 has parents {0, 1, 2}:
  ```
  parent_contribution_3(t) = activation(W[0]*x_0(t) + b[0]
                                       + W[1]*x_1(t) + b[1]
                                       + W[2]*x_2(t) + b[2])
  full_ts[:, 3] = base_ts[:, 3] + parent_contribution_3
  ```
- Nodes 4, 5, 6: same logic, using the already-computed `full_ts[:, 0:3]` as parent values.

**Step 4 — Observed selection:**

No `num_observed` or `observed_fraction` specified → `observed_indices = [0, 1, 2, 3, 4, 5, 6]`, i.e., all nodes observed.

**Step 5 — Return:**

```python
ds.full_series.shape      # (5, 7)
ds.adjacency_matrix       # the A matrix above
ds.root_node_mask         # [T, T, T, F, F, F, F]
ds.topo_order             # [0, 1, 2, 3, 4, 5, 6]
ds.config['dag_family']   # 'layered'
```

---

## 12. Design Decisions and Why They Matter

### 1. The DSCM equation adds base to all nodes, not just roots — but this is configurable

The default equation `x_i = base_i + f_i(Parents)` means non-root nodes have both an intrinsic character **and** a causal influence. In many standard SCM formulations, non-root nodes have no intrinsic signal — they're purely functions of their parents plus noise. flex_gen's default makes the data more realistic: every sensor has its own seasonality or trend, and causality shows up as an additional modulation.

**Implication:** Causal discovery is harder. You can't identify roots just by looking for "clean" signals — every node has its own base signature.

Setting `root_only_base=True` switches to the conservation-flow model: only root nodes carry exogenous supply, and non-root nodes are pure accumulators. This matches `aidan_cd_conservation_flow.ipynb` exactly and is the right choice whenever the system being modelled obeys a strict conservation law (supply chains, fluid networks).

### 2. Three axes are fully orthogonal

Any combination of DAG family × base family × structural family is valid. This is enforced by the clean interface between generators: every DAGGenerator returns `(A, topo_order, root_mask)`, every BaseSeriesGenerator takes `(N, T, rng)` and returns `base_ts`, every StructuralEquationGenerator takes `(base_ts, A, topo_order, rng)` and returns `full_ts`. No generator knows about the others.

**Implication:** You can add a new DAG type (e.g., Erdős–Rényi) without touching any base or structural code. The system is extensible by subclassing the abstract bases in `dag/base.py`, `base/base.py`, or `structural/base.py`.

### 3. Reproducibility is enforced at two levels

- `np.random.default_rng(seed)` — flex_gen's internal RNG. All sampling within DAG generation, composite base, and observed selection uses this object. It's a modern numpy Generator that doesn't affect global state.
- `causaldynamics.utils.set_rng_seed(seed)` — global seeds for numpy, torch, and Python's `random` module. This is necessary because causaldynamics' internals (weight initialisation, system selection) use global random state.

The family resolution (`'random'` → actual choice) happens using the flex_gen RNG **before** setting global seeds, so the same seed always produces the same family choices and the same dataset.

### 4. Every node is a scalar time series (node_dim=1 throughout)

causaldynamics is designed for `node_dim=3` (3D chaotic trajectories, one trajectory per node). flex_gen forces `node_dim=1` everywhere: each node is a single scalar at each timestep, which is the natural representation for tabular/sensor data. Concretely:
- `base_ts` shape: `(T, N)` — one scalar per node per timestep
- Weights: `initialize_weights(N, node_dim=1)` → shape `(N, 1, 1)` — each parent contributes one scalar multiplied by one scalar weight
- Activations: applied to a scalar, return a scalar
- `full_ts` shape: `(T, N)` — still one scalar per node

This also means the chaotic base, despite coming from a 3D ODE, is projected down to one dimension (x, y, or z) per node before being used — see `base/chaotic.py`.

### 5. The layered DAG auto-derives node_layer from num_nodes

If you specify `num_nodes=8` and `dag_family='layered'` but don't specify `node_layer`, flex_gen computes a 3-layer partition summing to 8: `(4, 2, 2)`. This lets you use the same API for both DAG families without having to think about layered-specific parameters.

---

## 13. The Reuse Map: What Comes from causaldynamics

flex_gen is built as a **wrapper** around causaldynamics (a library for causal dynamical systems). Understanding what is reused vs. written from scratch helps you understand where to look when debugging.

| What | flex_gen function | causaldynamics function |
|------|------------------|------------------------|
| Power-law DAG | `dag/powerlaw.py` | `causaldynamics.scm.sample_scale_free_DAG` |
| Root node detection | `dag/powerlaw.py` | `causaldynamics.scm.get_root_nodes_mask` |
| Chaotic ODE solving | `base/chaotic.py` | `causaldynamics.systems.solve_system` / `solve_random_systems` |
| Weight initialisation | `structural/weighted_sum.py` | `causaldynamics.initialization.initialize_weights/biases` |
| Activation functions | `structural/weighted_sum.py` | `causaldynamics.initialization.initialize_activations`, `ACTIVATION_FUNCTION_MAP` |
| Causal propagation | `structural/weighted_sum.py` | `causaldynamics.mlp.propagate_mlp_at_node` |
| Global seeding | `generator.py` | `causaldynamics.utils.set_rng_seed` |
| Visualisation | `utils/plotting.py` | `causaldynamics.plot.plot_trajectories`, `plot_scm` |

**Written from scratch in flex_gen:**

| What | File |
|------|------|
| Layered DAG generation | `dag/layered.py` |
| Kahn's topological sort | `utils/dag_utils.py` |
| Composite base (S+T+V) | `base/composite.py` |
| RMS normalisation | `utils/normalization.py` |
| Flow/conservation equations | `structural/flow.py` |
| FlexibleGenerator orchestration | `generator.py` |
| GeneratedDataset container | `types.py` |
| Config dataclasses | `config.py` |

---

## 14. File-by-File Reference

```
flex_gen/
│
├── __init__.py               Public API imports: FlexibleGenerator, GeneratedDataset, GeneratorConfig
├── config.py                 Frozen dataclasses: GeneratorConfig + 6 sub-configs
├── generator.py              FlexibleGenerator class + helper factory functions
├── types.py                  GeneratedDataset dataclass
│
├── dag/
│   ├── base.py               Abstract DAGGenerator (defines the interface)
│   ├── layered.py            A1: Layered feedforward DAG
│   └── powerlaw.py           A2: GNR scale-free DAG (wraps causaldynamics)
│
├── base/
│   ├── base.py               Abstract BaseSeriesGenerator
│   ├── composite.py          B1: Seasonality + trend + volatility
│   └── chaotic.py            B2: 3D chaotic attractors via dysts (wraps causaldynamics)
│
├── structural/
│   ├── base.py               Abstract StructuralEquationGenerator
│   ├── weighted_sum.py       C1: Weighted sum with activation (wraps causaldynamics primitives)
│   └── flow.py               C2: Conservation / inflow-outflow routing
│
├── utils/
│   ├── dag_utils.py          kahn_topo_sort(A) → List[int]
│   ├── normalization.py      rescale_to_rms, minmax_to_minus1_1
│   └── plotting.py           plot_dataset(ds) — wraps causaldynamics.plot
│
├── tests/
│   ├── test_dag.py           Unit tests: Kahn, layered, powerlaw
│   ├── test_base.py          Unit tests: composite (all variants), chaotic
│   ├── test_structural.py    Unit tests: weighted sum, flow (both modes)
│   └── test_generator.py     Integration tests: all combinations, reproducibility, config
│
├── examples/
│   ├── random_dataset.py     Simplest usage: gen.generate(seed=42)
│   └── configured_dataset.py 4 explicit configurations + assertions
│
├── README.md                 API reference and quick-start
└── GUIDE.md                  This file
```

---

*flex_gen — built on causaldynamics, extending rcsm, for synthetic causal time-series research.*
