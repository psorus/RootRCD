"""AnomalySpec dataclass and random-sampling helper."""
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

import numpy as np


POINTWISE_KINDS = ('amplitude', 'extremum', 'mean', 'platform', 'trend', 'variance')
COMPOSITE_AWARE_KINDS = ('frequency', 'pattern', 'pattern_shift')
# Causal kinds operate on full_ts post-structural propagation. Unlike the
# pointwise / composite-aware kinds (which mutate base_ts before structural
# mixing and only support composite base), causal kinds work for both
# composite and chaotic and patch the structurally-propagated series.
CAUSAL_KINDS = ('child_as_cause', 'structural_intervention', 'noise_inflate')
# Base-level kinds that operate on base_ts pre-structural for BOTH composite
# and chaotic bases (regenerate the segment under a different generator).
BASE_LEVEL_BOTH_FAMILIES = ('generating_function_change',)
ALL_KINDS = (POINTWISE_KINDS + COMPOSITE_AWARE_KINDS + CAUSAL_KINDS
             + BASE_LEVEL_BOTH_FAMILIES)


@dataclass
class AnomalySpec:
    """Spec for one anomaly injection.

    Fields
    ------
    kind    : one of ALL_KINDS
    node    : target node index (resolved from ``target`` at sample time)
    start   : window start (inclusive), in ticks
    length  : window length, in ticks
    params  : kind-specific params (amplitude, level, slope, spike, etc.)
    """
    kind: str
    node: int
    start: int
    length: int
    params: Dict[str, Any] = field(default_factory=dict)
    # Populated by the generator when severity computation is enabled.
    # Mean / max of |full_anom - full_clean| / max(std_t(full_clean_channel), eps) over the
    # spec's (start:start+length, node) window. ``None`` when severity wasn't
    # computed for this run.
    severity_mean: Optional[float] = None
    severity_max: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            'kind': self.kind,
            'node': int(self.node),
            'start': int(self.start),
            'length': int(self.length),
            'params': {k: (float(v) if isinstance(v, (np.floating,)) else v)
                       for k, v in self.params.items()},
            'severity_mean': (None if self.severity_mean is None
                              else float(self.severity_mean)),
            'severity_max': (None if self.severity_max is None
                             else float(self.severity_max)),
        }


def _resolve_target(
    target: Union[str, int, None],
    num_nodes: int,
    root_mask: np.ndarray,
    rng: np.random.Generator,
    observed_mask: Optional[np.ndarray] = None,
    adjacency: Optional[np.ndarray] = None,
) -> int:
    """Resolve a target spec to a concrete node index.

    ``'nonleaf'`` picks any (observed) node with at least one child, root or
    not, so the root cause is not always a DAG source and always has
    descendants. Falls back to ``'random'`` if no such node exists.

    When ``observed_mask`` is provided, ``'random'`` and ``'root'`` targets
    are restricted to observed nodes only. Explicit int targets bypass the
    restriction so callers can still pin hidden nodes if they want.
    """
    if isinstance(target, (int, np.integer)):
        idx = int(target)
        if not 0 <= idx < num_nodes:
            raise ValueError(f"target node {idx} out of range [0, {num_nodes})")
        return idx
    if target == 'root':
        roots = np.where(root_mask)[0]
        if observed_mask is not None:
            observed_roots = np.array([r for r in roots if observed_mask[r]], dtype=int)
            if len(observed_roots) == 0:
                raise ValueError(
                    "target='root' but no observed root nodes in DAG "
                    "(raise observed_fraction or pin target to a specific node)"
                )
            return int(rng.choice(observed_roots))
        if len(roots) == 0:
            raise ValueError("target='root' but no root nodes in DAG")
        return int(rng.choice(roots))
    if target == 'nonleaf':
        if adjacency is None:
            raise ValueError("target='nonleaf' requires the adjacency matrix")
        pool = _nonleaf_observed(adjacency, observed_mask)
        if len(pool) > 0:
            return int(rng.choice(pool))
    # 'random' or None → any node (or any observed node if mask given)
    if observed_mask is not None:
        observed_idx = np.where(observed_mask)[0]
        if len(observed_idx) == 0:
            raise ValueError("no observed nodes available for anomaly target")
        return int(rng.choice(observed_idx))
    return int(rng.integers(0, num_nodes))


def _sample_signed_range(rng, lo_abs, hi_abs):
    """Sample from [-hi_abs, -lo_abs] ∪ [lo_abs, hi_abs] uniformly."""
    mag = rng.uniform(lo_abs, hi_abs)
    sign = rng.choice([-1.0, 1.0])
    return float(sign * mag)


def _feasible_kinds(num_nodes, root_mask, observed_mask, candidate_kinds,
                    nodes_with_base=None):
    """Return the subset of ``candidate_kinds`` that can actually be applied
    to this DAG.

    Constraints:
    - ``child_as_cause`` / ``structural_intervention`` require at least one
      observed non-root node.
    - ``generating_function_change`` requires at least one observed node that
      has its own base series (i.e. when ``root_only_base=True`` it must be a
      root). ``nodes_with_base`` (bool array, length N) names the eligible
      nodes; ``None`` means all nodes have a base.
    """
    has_non_root = len(_non_root_observed(num_nodes, root_mask, observed_mask)) > 0
    if nodes_with_base is None:
        has_observed_with_base = True
    else:
        eligible = nodes_with_base.astype(bool)
        if observed_mask is not None:
            eligible = eligible & observed_mask.astype(bool)
        has_observed_with_base = bool(eligible.any())

    feasible = []
    for k in candidate_kinds:
        if k in ('child_as_cause', 'structural_intervention') and not has_non_root:
            continue
        if k == 'generating_function_change' and not has_observed_with_base:
            continue
        feasible.append(k)
    return feasible


def sample_spec(
    rng: np.random.Generator,
    seq_len: int,
    num_nodes: int,
    root_mask: np.ndarray,
    kind: str = 'random',
    target: Union[str, int, None] = 'random',
    length_frac: Optional[float] = None,
    user_params: Optional[Dict[str, Any]] = None,
    observed_mask: Optional[np.ndarray] = None,
    adjacency: Optional[np.ndarray] = None,
    candidate_kinds: Optional[tuple] = None,
    nodes_with_base: Optional[np.ndarray] = None,
    base_meta: Optional[Dict[str, Any]] = None,
    base_family: Optional[str] = None,
) -> AnomalySpec:
    """Sample a random AnomalySpec with realistic parameter ranges.

    Any field fixed by the user is preserved; only missing fields are sampled.
    When ``kind == 'random'``, the pick is restricted to ``candidate_kinds``
    (defaults to ``ALL_KINDS``) and further filtered to the kinds that are
    structurally feasible for this DAG (e.g. drops ``child_as_cause`` /
    ``structural_intervention`` when there are no observed non-root nodes).
    """
    user_pinned_kind = (kind != 'random')
    if kind == 'random':
        pool = candidate_kinds if candidate_kinds is not None else ALL_KINDS
        feasible = _feasible_kinds(num_nodes, root_mask.astype(bool),
                                   observed_mask, pool,
                                   nodes_with_base=nodes_with_base)
        if not feasible:
            raise ValueError(
                f"No feasible anomaly kinds for this DAG (pool={pool}). "
                "Grow the DAG or pin a specific kind."
            )
        kind = str(rng.choice(feasible))
    if kind not in ALL_KINDS:
        raise ValueError(f"Unknown anomaly kind: {kind!r}")

    node = _resolve_target(target, num_nodes, root_mask, rng, observed_mask, adjacency)

    if length_frac is None:
        length_frac = float(rng.uniform(0.1, 0.3))
    length = max(1, int(round(seq_len * length_frac)))
    length = min(length, seq_len)

    # Extremum is a single spike, length 1.
    if kind == 'extremum':
        length = 1

    start = int(rng.integers(0, seq_len - length + 1))

    params: Dict[str, Any] = dict(user_params or {})

    if kind == 'amplitude' and 'factor' not in params:
        # Bell factor in [0.1, 0.5] ∪ [2.0, 10.0]
        if rng.random() < 0.5:
            params['factor'] = float(rng.uniform(0.1, 0.5))
        else:
            params['factor'] = float(rng.uniform(2.0, 10.0))
    elif kind == 'extremum' and 'spike' not in params:
        params['spike'] = _sample_signed_range(rng, 2.0, 20.0)
    elif kind == 'mean' and 'shift' not in params:
        params['shift'] = _sample_signed_range(rng, 1.0, 2.0)
    elif kind == 'platform' and 'value' not in params:
        params['value'] = float(rng.uniform(-1.0, 1.0))
    elif kind == 'trend' and 'slope' not in params:
        params['slope'] = _sample_signed_range(rng, 0.5, 2.0)
    elif kind == 'variance' and 'level' not in params:
        lvl = float(rng.uniform(0.0, 1.0))
        params['level'] = lvl
        params['sigma'] = lvl * 0.45 + 0.05
    elif kind == 'frequency' and 'freq_scale' not in params:
        # Multiplicative scale on base frequency: [0.3, 0.6] ∪ [1.7, 3.0]
        if rng.random() < 0.5:
            params['freq_scale'] = float(rng.uniform(0.3, 0.6))
        else:
            params['freq_scale'] = float(rng.uniform(1.7, 3.0))
    elif kind == 'pattern' and 'new_kind' not in params:
        params['new_kind'] = str(rng.choice(('sine', 'square', 'triangle')))
    elif kind == 'pattern_shift' and 'phase_shift' not in params:
        params['phase_shift'] = float(rng.uniform(np.pi / 2, 3 * np.pi / 2))
    elif kind == 'child_as_cause':
        # Re-resolve target to a non-root node. Single-node / all-roots DAGs
        # always raise here: the random branch already filtered this kind out
        # via _feasible_kinds, so we only land here on an explicit user pin.
        if not isinstance(target, (int, np.integer)) and root_mask[node]:
            non_root_pool = _non_root_observed(num_nodes, root_mask, observed_mask)
            if target == 'nonleaf' and adjacency is not None:
                inner = np.intersect1d(non_root_pool, _nonleaf_observed(adjacency, observed_mask))
                if len(inner) > 0:
                    non_root_pool = inner
            if len(non_root_pool) == 0:
                raise ValueError(
                    "child_as_cause requires an observed non-root node, but "
                    "the DAG has none. Pick a different kind, pin a specific "
                    "target node, or grow the DAG."
                )
            node = int(rng.choice(non_root_pool))
        if 'weight_factor' not in params:
            params['weight_factor'] = float(rng.choice([0.0, 0.2, 5.0]))
    elif kind == 'structural_intervention':
        if adjacency is None:
            raise ValueError("structural_intervention requires the adjacency matrix")
        if not isinstance(target, (int, np.integer)) and root_mask[node]:
            non_root_pool = _non_root_observed(num_nodes, root_mask, observed_mask)
            if target == 'nonleaf' and adjacency is not None:
                inner = np.intersect1d(non_root_pool, _nonleaf_observed(adjacency, observed_mask))
                if len(inner) > 0:
                    non_root_pool = inner
            if len(non_root_pool) == 0:
                raise ValueError(
                    "structural_intervention requires an observed non-root "
                    "node, but the DAG has none. Pick a different kind, pin a "
                    "specific target node, or grow the DAG."
                )
            node = int(rng.choice(non_root_pool))
        parents = np.where(adjacency[:, node] > 0)[0]
        if len(parents) == 0:
            raise ValueError(
                f"structural_intervention target node {node} has no parents"
            )
        if 'parent' not in params:
            # Prefer observed parents if a mask is given; fall back to any parent.
            if observed_mask is not None:
                obs_parents = parents[observed_mask[parents]]
                pool = obs_parents if len(obs_parents) > 0 else parents
            else:
                pool = parents
            params['parent'] = int(rng.choice(pool))
        else:
            p = int(params['parent'])
            if p not in parents.tolist():
                raise ValueError(
                    f"structural_intervention parent={p} is not a parent of node {node}"
                )
            params['parent'] = p
    elif kind == 'noise_inflate' and 'noise_factor' not in params:
        params['noise_factor'] = float(rng.uniform(3.0, 8.0))
    elif kind == 'generating_function_change':
        # Re-resolve target to a node that has its own base series. Under
        # root_only_base=True only roots have one; otherwise all nodes do.
        if nodes_with_base is not None and not nodes_with_base[node]:
            eligible = nodes_with_base.astype(bool)
            if observed_mask is not None:
                eligible = eligible & observed_mask.astype(bool)
            pool = np.where(eligible)[0]
            if len(pool) == 0:
                raise ValueError(
                    "generating_function_change requires an observed node "
                    "with a base series. None available (all roots hidden "
                    "under root_only_base=True?)."
                )
            node = int(rng.choice(pool))
        # Sample kind-specific params (S/T/V triple for composite, system for chaotic).
        from flex_gen.anomalies.generating_function import (
            sample_gfc_params_composite,
            sample_gfc_params_chaotic,
        )
        if base_family == 'composite':
            sampled = sample_gfc_params_composite(base_meta, node, rng,
                                                  user_params or {})
        elif base_family == 'chaotic':
            sampled = sample_gfc_params_chaotic(base_meta, node, rng,
                                                user_params or {})
        else:
            raise ValueError(
                f"generating_function_change requires base_family in "
                f"('composite', 'chaotic'); got {base_family!r}"
            )
        for k, v in sampled.items():
            params.setdefault(k, v)

    return AnomalySpec(kind=kind, node=node, start=start, length=length, params=params)


def _non_root_observed(num_nodes, root_mask, observed_mask):
    """Indices of non-root observed nodes (or all non-root if no mask)."""
    non_root = np.where(~root_mask.astype(bool))[0]
    if observed_mask is not None:
        non_root = non_root[observed_mask[non_root]]
    return non_root


def _nonleaf_observed(adjacency, observed_mask):
    """Indices of (observed) nodes with at least one child."""
    nonleaf = np.where(np.asarray(adjacency).sum(axis=1) > 0)[0]
    if observed_mask is not None:
        nonleaf = nonleaf[observed_mask[nonleaf]]
    return nonleaf
