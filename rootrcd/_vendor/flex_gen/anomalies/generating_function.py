"""Generating-function-change anomaly: regenerates the base segment with a
different generative process.

Pre-structural; works for both composite (2-D) and chaotic (3-D) bases. The
left edge of the window is held continuous (left-edge value matches the
original) so the anomaly reads as a "regime change" rather than a hard jump.
The right edge is allowed to discontinuity — it is the visible "regime
ended" signature.
"""
from typing import Any, Dict

import numpy as np

from flex_gen.base.composite import (
    _SEASONALITY,
    _TREND,
    _VOLATILITY,
    _seasonality,
    _trend,
    _volatility,
)
from flex_gen.utils.normalization import rescale_to_rms


def inject_generating_function_change(base_ts, spec, rng, base_meta=None):
    """Dispatch on base_ts shape: 2-D = composite, 3-D = chaotic."""
    if base_ts.ndim == 2:
        return _gfc_composite(base_ts, spec, rng, base_meta)
    if base_ts.ndim == 3:
        return _gfc_chaotic(base_ts, spec, rng, base_meta)
    raise ValueError(f"unexpected base_ts.ndim={base_ts.ndim}")


def _gfc_composite(base_ts, spec, rng, base_meta):
    """Composite: regenerate (seasonality + trend + volatility) over the window
    using the kinds in ``spec.params`` and shift to align the left edge with
    ``base_ts[start, node]``.
    """
    node = int(spec.node)
    start = int(spec.start)
    L = int(spec.length)
    p = spec.params

    new_S_kind = p['new_seasonality']
    new_T_kind = p['new_trend']
    new_V_kind = p['new_volatility']

    t_local = np.arange(L, dtype=float)
    rms_low = 0.5
    rms_high = 1.5  # mirror CompositeBaseConfig defaults
    rms_S = rng.uniform(rms_low, rms_high)
    rms_T = rng.uniform(rms_low, rms_high)
    rms_V = rng.uniform(0.15, 0.40)

    S_new = rescale_to_rms(_seasonality(t_local, new_S_kind, rng), rms_S)
    T_new = rescale_to_rms(_trend(t_local, L, new_T_kind, rng), rms_T)
    V_new = rescale_to_rms(_volatility(t_local, L, new_V_kind, rng), rms_V)

    new_seg = (S_new + T_new + V_new).astype(base_ts.dtype)
    # Left-edge align: shift the new segment so its first value matches the
    # original series at t=start. Trend/seasonality jumps are absorbed by this
    # constant offset; right edge is allowed to jump.
    offset = float(base_ts[start, node]) - float(new_seg[0])
    base_ts[start:start + L, node] = new_seg + offset
    return base_ts


def _gfc_chaotic(base_ts, spec, rng, base_meta):
    """Chaotic: integrate the alternate ODE system from the current state at
    t=start as initial condition, replace the window. Right edge jumps.
    """
    import dysts.flows as flows
    from causaldynamics.systems import get_3d_chaotic_system_names

    node = int(spec.node)
    start = int(spec.start)
    L = int(spec.length)
    new_system = spec.params['new_system']

    # Re-instantiate the chosen alternate system, pin IC to current state.
    System = getattr(flows, new_system)
    model = System()
    ic = base_ts[start, node, :].astype(float)
    if not np.all(np.isfinite(ic)) or np.allclose(ic, 0.0):
        # Zero/empty IC happens when this node was inactive (e.g. non-root
        # under root_only_base=True). Should be filtered upstream by
        # _feasible_kinds, but guard anyway.
        return base_ts
    model.ic = np.asarray(ic, dtype=float)

    try:
        traj = model.make_trajectory(L)
    except Exception:
        # Some systems are picky about IC magnitudes / signs. Fall back to a
        # silent no-op rather than aborting the whole generate() call — the
        # spec is still recorded but the segment is unchanged.
        return base_ts

    if traj is None or traj.shape != (L, 3):
        return base_ts

    base_ts[start:start + L, node, :] = traj.astype(base_ts.dtype)
    return base_ts


def sample_gfc_params_composite(
    base_meta: Dict[str, Any], node: int, rng: np.random.Generator,
    user_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Sample the (S', T', V') triple for composite GFC, ensuring at least one
    component differs from the original."""
    cur = (base_meta or {}).get('nodes', [{}] * (node + 1))[node] or {}
    cur_S = cur.get('seasonality')
    cur_T = cur.get('trend')
    cur_V = cur.get('volatility')

    out: Dict[str, Any] = {}
    out['new_seasonality'] = user_params.get('new_seasonality',
                                             _pick_different(_SEASONALITY, cur_S, rng))
    out['new_trend']       = user_params.get('new_trend',
                                             _pick_different(_TREND, cur_T, rng))
    out['new_volatility']  = user_params.get('new_volatility',
                                             _pick_different(_VOLATILITY, cur_V, rng))

    if (out['new_seasonality'] == cur_S and out['new_trend'] == cur_T
            and out['new_volatility'] == cur_V):
        # All three matched: force seasonality to differ.
        out['new_seasonality'] = _pick_different(_SEASONALITY, cur_S, rng,
                                                 strict=True)
    return out


def sample_gfc_params_chaotic(
    base_meta: Dict[str, Any], node: int, rng: np.random.Generator,
    user_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Pick a different chaotic system from the 3-D pool."""
    from causaldynamics.systems import get_3d_chaotic_system_names

    cur_system = (base_meta or {}).get('system')
    if 'new_system' in user_params:
        return {'new_system': str(user_params['new_system'])}

    pool = list(get_3d_chaotic_system_names())
    candidates = [s for s in pool if s != cur_system]
    if not candidates:
        candidates = pool
    return {'new_system': str(rng.choice(candidates))}


def _pick_different(options, current, rng, strict=False):
    """Pick an option != current; if all match (or strict and current is sole
    option), still avoid current when possible."""
    pool = [o for o in options if o != current]
    if not pool:
        return current  # only one option exists; nothing else to pick
    return str(rng.choice(pool))
