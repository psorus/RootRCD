# Normalization in flex_gen

A single time-series tensor travels through several normalization steps before the model produces logits. This document walks each step in execution order, with file:line references, defaults, and the reason each step exists.

For a related architectural overview see [`GUIDE.md`](GUIDE.md) and [`TRANSFORMER_EXPLAINED.md`](TRANSFORMER_EXPLAINED.md). For the broader pipeline see [`CLAUDE.md`](../CLAUDE.md).

## TL;DR

A single value `x_i(t)` undergoes up to **5 normalization-like operations** between generation and the classifier head:

| # | Where | What it does | Default |
|---|---|---|---|
| 1 | `base/composite.py:84-86` | Each composite component (seasonality / trend / volatility) is rescaled to a target RMS before mixing | always on (composite base only) |
| 2 | `structural/weighted_sum.py:99-103` | Per-node residual standardization inside the structural pass | **off** (`standardize=False`) |
| 3 | `generator.py:484-501` (`_finalize`) | **Per-node z-score** over the full generated series — the main normalization step | always on |
| 4 | `models/*.py` (Pre-encoder) | `nn.LayerNorm(d_model)` on the token-embedding sum before the encoder | always on |
| 5 | `models/*.py` (`norm_first=True`) | Pre-LN inside every transformer encoder layer (LayerNorm → sublayer → residual) | always on |

Steps 4 and 5 are model-side and act per token over the `d_model` axis. Steps 1–3 act on the time axis and define what the model sees.

The **step that drives most observed behaviour** is **step 3** (per-node z-score in `_finalize`). The 4× context-length trick in the trainer exists specifically to keep step 3 from absorbing the anomaly signal.

## Step 1 — Composite base: per-component RMS rescaling

**File:** [`flex_gen/base/composite.py:80-87`](base/composite.py)
**Status:** Always on when composite base is selected.

The composite base is `S(t) + T(t) + V(t)` — a sum of a seasonality component, a trend component, and a volatility (heteroscedastic noise) component. Each is independently generated with its own randomized parameters. Without rescaling, the trend term frequently dominates (linear drift over `seq_len` ticks) or the volatility term dominates (large jumps), so the relative contribution of each component varies wildly across seeds.

```python
S  = rescale_to_rms(_seasonality(t, seasonality, rng), rms_S)
T_ = rescale_to_rms(_trend(t, length, trend, rng),     rms_T)
V  = rescale_to_rms(_volatility(t, length, volatility, rng), rms_V)
```

`rescale_to_rms(x, target)` scales `x` so that `sqrt(mean(x²)) == target`. `rms_S`, `rms_T`, `rms_V` are themselves sampled per-series (giving the composite mix variety), but each component is constrained to its sampled RMS.

The result: every composite series begins life on a roughly comparable scale across seasonality / trend / volatility mixes. The chaotic base has its own scale-control built into the ODE solver, so it does **not** need this step — see the comment at [`composite.py:88-89`](base/composite.py).

**Why it matters:** Without this, downstream z-score (step 3) would also flatten differences, but at the cost of the model needing to recover the per-component balance from data — wasted capacity.

## Step 2 — Structural pass: optional residual standardization

**File:** [`flex_gen/structural/weighted_sum.py:99-103`](structural/weighted_sum.py)
**Status:** **Off by default.** Controlled by `WeightedSumConfig.standardize`. Default `False` per [`config.py:59`](config.py).

After the DAG topological pass computes `res = activation(w_i · sum_of_parents + b_i)` for each non-root node, this step optionally z-scores `res` along the time axis before adding it to the base series:

```python
if cfg.standardize:
    res_mean = res.mean(dim=0)
    res_var  = res.var(dim=0)
    res = (res - res_mean) / torch.sqrt(res_var + 1e-8)
x[:, node] += res
```

When on, every non-root node's parent contribution has unit variance regardless of how many parents it has or what their magnitudes are. When off (the default), the parent contribution keeps its natural scale — which is what flex_gen does in practice.

**Why it's off by default:** The downstream per-node z-score (step 3) already normalises the full `x_i(t)` so the model never sees raw scale drift. Standardizing the residual on top of that double-flattens the signal and was found to make the anomaly less learnable.

## Step 3 — Per-node z-score in `_finalize` (the load-bearing one)

**File:** [`flex_gen/generator.py:484-501`](generator.py)
**Status:** Always on. After every structural + anomaly pass, before the dataset is handed to the caller.

This is the one that matters. After the full structural pass produces `full_ts` of shape `(T, N)`:

```python
if shared_zscore_stats is not None:
    means, stds = shared_zscore_stats
else:
    means = full_ts.mean(axis=0, keepdims=True)
    stds  = full_ts.std(axis=0, keepdims=True)
    stds  = np.where((stds < 1e-6) | ~np.isfinite(stds), 1.0, stds)
full_ts = (full_ts - means) / stds
```

**What it does:** For each node (each column of `full_ts`), subtract the temporal mean and divide by the temporal standard deviation — computed over **all `T` ticks of that series**, including any anomalous region.

**Why per-node (not per-series):** Different nodes in a DAG live on very different scales (a root with a high-RMS base feeds children through `w_i ~ N(0,1)` scalar weights, so the children's amplitude is the root's × `w_i`). Normalizing per-node gives the model a roughly unit-variance input across all nodes regardless of DAG depth or branching.

**Why this is the load-bearing step:** It's exactly where the anomaly signal can get accidentally absorbed.

### The anomaly-absorption problem

If you generate exactly `seq_len = win_size` ticks and the anomaly occupies, say, 20% of them at `+3.0` above baseline:

- The per-node **mean** gets pulled up by `0.20 × 3.0 = +0.6` because the anomaly *is* part of what we average.
- The per-node **std** is inflated by the same anomaly being part of what we compute std over.
- After z-score, the anomaly is divided by an std that contains itself — its visible magnitude is much smaller than its physical magnitude.

For amplitude anomalies (which multiply the signal by a scale factor) the problem is even worse: the scale factor inflates std → the anomaly is divided by something that grew because of it → it shrinks below detectability.

### The fix: generate long, train short

The multivariate trainer (and the univariate trainer, with a different `win_size`) compensates by setting `gen_context_factor = 4` in [`train_multivariate.py:57`](training/train_multivariate.py):

- Ask flex_gen to generate `seq_len = win_size × 4 = 512` ticks containing the anomaly.
- The anomaly itself is 13–32 ticks (10–25 % of `win_size = 128`, so ~2.5–6 % of `seq_len`).
- Step 3's z-score now averages over **mostly clean data** (≥ 94 % clean) — mean and std barely move.
- The anomaly survives near-intact after normalization.

Then the trainer slices a 128-tick window from the z-scored 512-tick series, containing the anomaly + clean context on both sides ([`train_multivariate.py:_sample_window`](training/train_multivariate.py)).

**Why train on 128 instead of the full 512?** Transformer attention is `O(L²)` — `L=128` is 16× cheaper than `L=512` per step. 128 ticks is plenty of context for the model to localise a 13–32 tick anomaly.

### The shared-stats severity path

When `compute_severity=True` (set by `generator.py:240-265`), flex_gen runs an internal twin pair:
1. Generate a clean dataset with the same seeds. Compute its `(means, stds)`.
2. Generate the anomaly dataset using **those same** `(means, stds)` via `shared_zscore_stats=clean_stats`.

This makes the anomaly and clean series bit-identical outside the anomaly window after z-score (without it, the in-window perturbation drifts the per-node mean/std in the anom run, producing small non-zero differences everywhere — leakage that contaminates severity scores). The multivariate trainer never sets `compute_severity=True`, so this path is inactive there.

## Step 4 — Pre-encoder `LayerNorm` in the model

**Files:** [`flex_gen/models/multivariate_transformer.py:100`](models/multivariate_transformer.py), [`flex_gen/models/univariate_transformer.py:127`](models/univariate_transformer.py)
**Status:** Always on.

After the model adds learned variable and time embeddings to the projected input:

```python
h = self.input_proj(x.unsqueeze(-1))          # (B, N, W, d_model)
h = h + self.var_emb(var_ids)[None, :, None, :]
h = h + self.time_emb(time_ids)[None, None, :, :]
h = self.dropout(self.norm(h))                 # LayerNorm + dropout
```

`nn.LayerNorm(d_model)` normalises each token's `d_model`-vector to zero mean / unit variance independently of other tokens. Two reasons:

1. **Embedding-sum stabilisation:** Adding three learned vectors (`input_proj(x)` + `var_emb` + `time_emb`) can push any individual coordinate's magnitude far from N(0, 1). LayerNorm pulls it back so the encoder sees a roughly unit-scale input. This is the standard pattern after content+position embedding sums (BERT, GPT-2, ViT, etc.).
2. **Decouples the embedding-sum scale from the encoder hyperparameters.** Without it, you'd have to tune attention scales or initial weights every time `d_model` or `dim_feedforward` changed.

This is **per-token, over the `d_model` axis** — fundamentally different from step 3 which is per-node, over the time axis.

## Step 5 — Pre-LN inside each transformer encoder layer

**Files:** [`flex_gen/models/multivariate_transformer.py:90`](models/multivariate_transformer.py), [`flex_gen/models/univariate_transformer.py:104`](models/univariate_transformer.py) — both pass `norm_first=True` to `nn.TransformerEncoderLayer`.
**Status:** Always on.

PyTorch's `TransformerEncoderLayer` supports two block orderings:

- **Post-LN (the 2017 original):** `x → sublayer → residual → LayerNorm`.
- **Pre-LN (modern default, our choice):** `x → LayerNorm → sublayer → residual`.

Pre-LN is more stable, especially as depth grows — gradients don't explode through the residual stack the way they can in Post-LN — and is what every modern code base uses (GPT-2 onwards, ViT, LLaMA). The Pre-LN normalization happens **inside every encoder layer**, twice per layer (once before self-attention, once before the feed-forward MLP).

Note: this is the source of the `UserWarning: enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True` you'll see in the training log. PyTorch's nested-tensor fast path is incompatible with Pre-LN; the warning just tells you that path was auto-disabled. Training proceeds normally without the speedup.

## Concrete example — what happens to a single tick

Take a node `i` whose underlying composite base has S+T+V components scaled to RMS ~1.0, who is a descendant of a root with an amplitude anomaly multiplying root values by ×3 for 20 ticks of a 512-tick series. Following the value at one anomalous tick `t*`:

1. **Composite base, step 1:** node `i`'s base at `t*` is e.g. `+0.42` (S+T+V mix on its own scale).
2. **Structural pass, step 2 (off by default):** parents include the root anomaly. With `w_i = 0.7` and identity activation: `res = 0.7 × (root_anom + …) ≈ 0.7 × 3.0 = +2.1`. So `full_ts[t*, i] = 0.42 + 2.1 = +2.52`. (Clean baseline at neighbouring ticks: `~+0.4 ± 0.5`.)
3. **Per-node z-score, step 3:** over all 512 ticks of node `i`, mean ≈ 0.4 (slightly elevated by the 20 anomalous ticks), std ≈ 0.6 (also slightly elevated). After z-score: `(2.52 − 0.4) / 0.6 ≈ +3.5`. Clean ticks are now `≈ (0.4 − 0.4) / 0.6 ≈ 0`. **The anomaly is clearly visible** (the whole point of using `gen_context_factor=4`).
4. **Trainer slice:** the 128-tick training window contains this `t*` somewhere in the middle, surrounded by clean ticks at `≈ 0 ± 1`.
5. **Model step 4:** the scalar `+3.5` is projected to a `d_model=128`-dimensional vector, summed with the variable + time embeddings, then `LayerNorm` rescales the *entire* `d_model` vector — leaving the cross-feature structure intact but on a controlled scale.
6. **Model step 5:** inside each transformer encoder layer, Pre-LN normalises the token vector again before attention and MLP sublayers. Gradients stay well-behaved through all 5 layers.

The classifier head emits one logit triple per `(node, tick)` token. The fact that step 3 left the anomaly cleanly visible is the reason the model can learn `tick t*` is class 2 (descendant).

## Historical context — what went wrong before

Run 1 (2026-05-06) trained with anomalies covering 40–100 % of the 128-tick training window. Two things broke at step 3:

- The mean was lifted by 0.2–1.0 across the window (anomaly fraction was huge).
- The std was massively inflated (the anomaly's magnitude *was* the std).
- After z-score, the anomaly was reduced to a small bump on baseline — and the rest of the window was z-scored against a wildly biased reference.

The result: the model could only learn "is this whole window weird?", because the per-tick differences after z-score were no longer meaningful. The May 7 commit `fe2adb0` (see [`CHANGELOG.md`](CHANGELOG.md)) fixed the anomaly length to 13–32 ticks of `win_size`, restoring the "anomaly is a tiny fraction of the z-scored window" assumption that step 3 relies on.

## What is **not** normalized

- The data tensor returned by `sample_batch` in either trainer. After step 3 inside flex_gen, the trainer does **no further per-batch normalization** before the model — the model's pre-encoder LayerNorm (step 4) handles any residual scale.
- The classification head's logits. Cross-entropy loss is invariant to a per-class additive constant, so no normalization is needed.
- The class weights in `nn.CrossEntropyLoss`. The vector `[w_normal, w_root, w_desc]` is used as-is; it scales the per-class loss contribution, not the inputs.
