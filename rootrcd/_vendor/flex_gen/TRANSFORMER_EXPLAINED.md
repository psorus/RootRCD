# flex_gen `MultivariateAnomalyTransformer` — Architecture Walkthrough

This document explains `flex_gen/models/multivariate_transformer.py`. It assumes you've read (or are familiar with) the rcsm flat transformer (`rcsm/markdowns/TRANSFORMER_EXPLAINED.md`) since this design builds directly on those concepts. The focus here is on what changed and why.

---

## 1. The Problem With the Flat Design

The rcsm transformer flattens all N×W tokens into one sequence and runs a single joint encoder over them. That encoder has to simultaneously answer two structurally different questions:

- *"Does this node's time series look anomalous?"* — a **temporal** problem: compare a token against other tokens in the same node's time window
- *"Which node is the root cause vs a downstream effect?"* — a **cross-node attribution** problem: compare a token against the same timestep on other nodes

Mixing these in the same attention layers makes both harder to learn. It also scales poorly: attention complexity is O((N×W)²). With N=5, W=128 that's 640² = **409,600 attention pairs per head**.

---

## 2. The Factored Solution

Two dedicated encoder stages, one per axis. Each stage only attends along one dimension.

```
Input: (B, N, W)
  ↓  input_proj  +  var_emb  +  time_emb
(B, N, W, d_model)

─── Stage 1: temporal encoder ──────────────────────────────────────
reshape  →  (B*N, W, d_model)      # each node is its own W-length sequence
encoder  →  (B*N, W, d_model)      # attends within one node's window only
reshape  →  (B, N, W, d_model)

─── Stage 2: cross-node encoder ─────────────────────────────────────
permute(0,2,1,3) + reshape  →  (B*W, N, d_model)   # each timestep is its own N-length sequence
encoder                     →  (B*W, N, d_model)   # attends across nodes at one tick only
reshape + permute           →  (B, N, W, d_model)

─── Classifier head ─────────────────────────────────────────────────
linear  →  (B, N, W, 3)
```

---

## 3. How the Reshape Trick Works

There are no new layer types — only standard `TransformerEncoder` blocks. The separation comes entirely from how tokens are grouped before each encoder.

**Stage 1 — temporal grouping**

```python
h = h.reshape(B * N, W, -1)
h = self.temporal_encoder(h)
h = h.reshape(B, N, W, -1)
```

Merging B and N into one axis makes PyTorch treat each (batch example, node) pair as an independent sequence of W timesteps. The encoder sees `B*N` separate sequences; tokens from different nodes are never in the same sequence and therefore **cannot attend to each other**. Complexity per head: `N × W² = 5 × 128² = 81,920` pairs.

**Stage 2 — cross-node grouping**

```python
h = h.permute(0, 2, 1, 3).reshape(B * W, N, -1)
h = self.cross_encoder(h)
h = h.reshape(B, W, N, -1).permute(0, 2, 1, 3)
```

`permute(0,2,1,3)` swaps the N and W axes: `(B,N,W,d) → (B,W,N,d)`. Merging B and W then makes each (batch example, timestep) pair an independent sequence of N nodes. Tokens from different timesteps are never in the same sequence — they **cannot attend across time**. Complexity per head: `W × N² = 128 × 5² = 3,200` pairs.

**Total: 85,120 pairs vs 409,600** — roughly 5× cheaper.

---

## 4. Why Temporal First, Cross-Node Second

Stage 1 builds rich per-node temporal representations. After it, each token can "say" something like: *"I'm node 2 at tick 47 and the surrounding values look like a mean shift."*

Stage 2 then compares those enriched representations across nodes at the same tick: *"Node 0's representation looks like an original perturbation; nodes 1 and 2 look correlated but derived — they're descendants."*

Reversing the order would force cross-node comparison on raw scalar projections before any temporal context is built, making attribution harder.

---

## 5. How d_model Passes Between Stages

Nothing special happens at the stage boundary — the tensor is passed directly. `d_model=128` never changes.

```
Stage 1 output:  (B, N, W, 128)   ← temporal context baked into each token's 128 dims
      ↓  permute + reshape  (no projection, no information loss)
Stage 2 input:   (B*W, N, 128)    ← same values, different grouping
```

Stage 1 wrote temporal context into those 128 dims. Stage 2 reads them and writes cross-node context on top. The classifier head then reads the fully-enriched vectors.

---

## 6. Shape Trace (B=8, N=5, W=128, d_model=128)

| Step | Operation | Shape |
|------|-----------|-------|
| Input | `x` | `(8, 5, 128)` |
| Embedding | `input_proj + var_emb + time_emb` | `(8, 5, 128, 128)` |
| Stage 1 in | `reshape(B*N, W, d)` | `(40, 128, 128)` |
| Stage 1 out | `temporal_encoder` | `(40, 128, 128)` |
| Stage 1 back | `reshape(B, N, W, d)` | `(8, 5, 128, 128)` |
| Stage 2 in | `permute + reshape(B*W, N, d)` | `(1024, 5, 128)` |
| Stage 2 out | `cross_encoder` | `(1024, 5, 128)` |
| Stage 2 back | `reshape + permute` | `(8, 5, 128, 128)` |
| Output | `classifier` | `(8, 5, 128, 3)` |

---

## 7. Label Convention (3 Classes)

| Class | Label | Meaning |
|-------|-------|---------|
| Normal | 0 | No anomaly at this (node, timestep) |
| Root-cause | 1 | This node was directly perturbed |
| Descendant | 2 | This node looks anomalous because it inherited the perturbation through the DAG's structural equations |

The root-cause vs descendant distinction is the main value over a binary classifier — it tells you where the fault *originated* vs where it *propagated to*.

---

## 8. Training

One forward pass through both stages, one loss, one backward pass. Gradients flow:

```
loss.backward()  →  classifier  →  cross_encoder  →  temporal_encoder
```

Both stages are trained jointly. There is no per-stage training or freezing.

**Class weights** compensate for extreme imbalance (most tokens are class 0):

| Class | Weight | Reason |
|-------|--------|--------|
| Normal (0) | 1.0 | Majority class |
| Root-cause (1) | 10.0 | Rare: 1 node for a fraction of W ticks |
| Descendant (2) | 4.0 | More common than root-cause but still minority |

---

## 9. Key Differences from rcsm

| | rcsm flat | flex_gen factored |
|---|---|---|
| Attention | Joint over all N×W tokens | Stage 1: within-node; Stage 2: across-nodes |
| Complexity per head | O((N×W)²) | O(N·W² + W·N²) |
| N flexibility | Fixed at construction | Any N from 1 to max_vars per batch |
| Temporal vs cross-node | Mixed in same layers | Explicitly separated |
| Params (N=5, W=128) | 595K | 548K |
