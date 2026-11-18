"""Causal anomaly injectors operating on the structurally-propagated series.

Unlike pointwise/composite-aware kinds (which mutate base_ts before structural
propagation), these run AFTER struct_gen.apply(...) and patch full_ts in place.
They work for both composite (T, N) and chaotic (T, N, D) bases and for both
flow and weighted_sum structural families.
"""
from typing import Any, Dict, Optional

import numpy as np


def _window(spec):
    return slice(spec.start, spec.start + spec.length)


def _activation_for_node(node_idx, edge_meta):
    """Return activation callable used by weighted_sum for ``node_idx`` (or None).

    edge_meta stores activation NAMES (picklable). We resolve to the callable
    via ACTIVATION_FUNCTION_MAP at use time.
    """
    if edge_meta is None:
        return None
    names = edge_meta.get('activation_names')
    if not names:
        return None
    name = names[node_idx]
    if name is None:
        return None
    from causaldynamics.initialization import ACTIVATION_FUNCTION_MAP
    return ACTIVATION_FUNCTION_MAP.get(name)


def _propagate_weighted_sum_window(
    base_ts, full_ts, child, parents_to_use, W_scalar, b_scalar, activation, window
):
    """Recompute full_ts[window, child, ...] under the weighted-sum structural
    equation using only ``parents_to_use``. Mirrors the math implemented by
    ``causaldynamics.mlp.propagate_mlp_at_node`` in
    ``flex_gen/structural/weighted_sum.py``:

        x_child = base_child + activation(sum_p w_p * x_p + b_p)

    Per-coord scalar weights with no cross-coord mixing (3-D case).
    """
    import torch
    if len(parents_to_use) == 0:
        return  # nothing to add
    multi_dim = full_ts.ndim == 3

    # Sum_p (w_p * x_p + b_p) — scalar weights/biases per parent, broadcast over coords.
    sum_term = None
    for p in parents_to_use:
        contrib = float(W_scalar[p]) * full_ts[window, p] + float(b_scalar[p])
        sum_term = contrib if sum_term is None else sum_term + contrib

    if activation is not None:
        t = torch.tensor(sum_term, dtype=torch.float32)
        sum_term = activation(t).numpy()

    full_ts[window, child] = base_ts[window, child] + sum_term.astype(full_ts.dtype)


def inject_child_as_cause(full_ts, base_ts, spec, A, edge_meta, base_meta, rng):
    """During the window, scale all parent->child edge weights of ``spec.node``
    by ``params['weight_factor']`` and recompute the child series."""
    factor = float(spec.params['weight_factor'])
    child = int(spec.node)
    parents = np.where(A[:, child] > 0)[0]
    if len(parents) == 0:
        return full_ts  # root node — nothing to do

    w = _window(spec)

    if edge_meta is not None and 'R' in edge_meta:
        # Flow family: full_ts[t, child] = base_ts[t, child] + Σ_p R[p,child] * full_ts[t,p]
        R = edge_meta['R']
        scaled_R = factor * R[parents, child]                  # (P,)
        contrib = sum(scaled_R[i] * full_ts[w, parents[i]] for i in range(len(parents)))
        full_ts[w, child] = base_ts[w, child] + contrib
    elif edge_meta is not None and 'W_scalar' in edge_meta:
        # Weighted-sum family: scale W[child] for the window. Note that in this
        # family W is per-CHILD (shared across parents), so scaling W[child] is
        # equivalent to scaling all parent contributions uniformly — matches the
        # 'child_as_cause' semantics.
        W = edge_meta['W_scalar'].copy()
        b = edge_meta['b_scalar']
        W[child] = W[child] * factor
        activation = _activation_for_node(child, edge_meta)
        _propagate_weighted_sum_window(
            base_ts, full_ts, child, parents.tolist(), W, b, activation, w
        )
    return full_ts


def inject_structural_intervention(full_ts, base_ts, spec, A, edge_meta, base_meta, rng):
    """During the window, zero out the parent->child edge identified by
    ``params['parent']`` and ``spec.node``. Other parents' weights are NOT
    renormalised; total inflow drops by the removed edge's weight (cleanest
    causal-cut interpretation)."""
    child = int(spec.node)
    parent = int(spec.params['parent'])
    parents = np.where(A[:, child] > 0)[0]
    if parent not in parents.tolist():
        return full_ts  # nothing to do
    other_parents = [int(p) for p in parents if int(p) != parent]
    w = _window(spec)

    if edge_meta is not None and 'R' in edge_meta:
        R = edge_meta['R']
        if len(other_parents) == 0:
            full_ts[w, child] = base_ts[w, child]
        else:
            contrib = sum(R[p, child] * full_ts[w, p] for p in other_parents)
            full_ts[w, child] = base_ts[w, child] + contrib
    elif edge_meta is not None and 'W_scalar' in edge_meta:
        W = edge_meta['W_scalar']
        b = edge_meta['b_scalar']
        activation = _activation_for_node(child, edge_meta)
        _propagate_weighted_sum_window(
            base_ts, full_ts, child, other_parents, W, b, activation, w
        )
    return full_ts


def inject_noise_inflate(full_ts, base_ts, spec, A, edge_meta, base_meta, rng):
    """Add post-hoc Gaussian noise to ``full_ts`` on the target node's window.

    The noise std is scaled to the node's residual std × (factor − 1), so
    ``factor=5`` means "5× the local std" regardless of base family.
    """
    node = int(spec.node)
    factor = float(spec.params['noise_factor'])
    w = _window(spec)
    # Residual std computed on the whole sequence (pre-z-score). Use mean abs
    # std fallback for near-constant nodes to keep the perturbation visible.
    series = full_ts[:, node]
    resid_std = float(np.std(series))
    if not np.isfinite(resid_std) or resid_std < 1e-6:
        resid_std = 1.0

    delta = max(0.0, factor - 1.0) * resid_std
    if delta == 0.0:
        return full_ts
    noise = rng.standard_normal(full_ts[w, node].shape)
    full_ts[w, node] = full_ts[w, node] + (delta * noise).astype(full_ts.dtype)
    return full_ts
