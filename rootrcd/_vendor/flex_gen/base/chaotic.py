"""B2: Chaotic base series — wraps causaldynamics.systems.

Emits the full 3-D ODE trajectory per node (shape ``(T, N, 3)``).
Structural equations propagate each coordinate independently.
"""
from typing import Any, Dict, Optional, Tuple

import numpy as np

from causaldynamics.systems import (
    get_3d_chaotic_system_names,
    solve_random_systems,
    solve_system,
)

from flex_gen.base.base import BaseSeriesGenerator
from flex_gen.config import ChaoticBaseConfig


def _replace_nonfinite_columns(traj_np, seq_len, burnin, make_kwargs,
                               user_system_name, fallback_system='Lorenz',
                               max_retries=5):
    """Repair chaotic trajectories that contain NaN/Inf.

    The root cause is upstream: ``causaldynamics.solve_single_system`` scales
    each system's default initial condition by ``np.random.random()`` (a value
    in ``[0, 1)``). For some sensitive ``dysts`` systems this pushes the
    trajectory off the stable attractor and the integrator returns NaN/Inf.

    Strategy (least-invasive first):
      1. Retry with fresh random IC scalings (`solve_random_systems` rerolls
         per call). Only the broken columns are replaced.
      2. If the user pinned a specific ``system_name``, retries reuse that
         system to preserve their choice. If after ``max_retries`` it still
         diverges, raise — silently substituting a different system would lie
         about what they got.
      3. If the user used ``'random'`` and retries fail, fall back to the
         shipped-stable Lorenz system. This swap is documented; user opted
         into "any stable system" by asking for ``'random'``.
    """
    n_active = traj_np.shape[1]
    bad = ~np.isfinite(traj_np).reshape(traj_np.shape[0], n_active, -1).all(axis=(0, 2))
    if not bad.any():
        return traj_np

    T_total = seq_len + burnin
    bad_idx = np.where(bad)[0]
    n_bad = int(bad.sum())
    traj_np = traj_np.copy()

    used_random = (user_system_name == 'random')

    for attempt in range(max_retries):
        # Retry with the same setting (random vs pinned). Library re-rolls
        # IC scaling internally on every call, so the chance of hitting a
        # stable scaling on retry is high.
        if used_random:
            replacement = solve_random_systems(T_total, n_bad,
                                               make_trajectory_kwargs=make_kwargs)
        else:
            replacement = solve_system(T_total, n_bad, user_system_name,
                                       make_trajectory_kwargs=make_kwargs)
        rep_np = replacement.numpy()[burnin:]
        good_cols = np.isfinite(rep_np).reshape(rep_np.shape[0], n_bad, -1).all(axis=(0, 2))
        if good_cols.any():
            # Place every column that came back clean.
            for j_local, j_global in enumerate(bad_idx):
                if good_cols[j_local]:
                    traj_np[:, j_global, :] = rep_np[:, j_local, :]
            # Remove the recovered columns from the bad list.
            bad_idx = bad_idx[~good_cols]
            n_bad = len(bad_idx)
            if n_bad == 0:
                return traj_np

    # Still some non-finite columns after retries.
    if not used_random:
        raise RuntimeError(
            f"Chaotic system {user_system_name!r} produced non-finite values "
            f"on {n_bad} node(s) after {max_retries} retries. The system's "
            f"default IC is being scaled into an unstable regime — pin a "
            f"different system_name or report this upstream."
        )

    # Random pool: substitute Lorenz for the holdouts.
    replacement = solve_system(T_total, n_bad, fallback_system,
                               make_trajectory_kwargs=make_kwargs)
    rep_np = replacement.numpy()[burnin:]
    if not np.isfinite(rep_np).all():
        raise RuntimeError(
            f"Even fallback system {fallback_system!r} produced non-finite "
            f"values. Environment / numerics problem, not a recipe issue."
        )
    traj_np[:, bad_idx, :] = rep_np
    return traj_np


class ChaoticBaseGenerator(BaseSeriesGenerator):
    """Generates 3-D base trajectories from chaotic dynamical systems (dysts).

    Output ``base_ts`` has shape ``(seq_len, num_nodes, 3)``. Non-active
    nodes (e.g. non-roots when ``root_only_base=True``) are left as zero
    vectors.
    """

    def __init__(self, config: ChaoticBaseConfig = ChaoticBaseConfig()):
        self.config = config

    def generate_all(
        self,
        num_nodes: int,
        seq_len: int,
        rng: np.random.Generator,
        root_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        cfg = self.config

        if root_mask is not None:
            active_indices = np.where(root_mask)[0]
            n_active = len(active_indices)
        else:
            active_indices = np.arange(num_nodes)
            n_active = num_nodes

        T_total = seq_len + cfg.burnin_steps
        make_kwargs: Dict[str, Any] = {}
        if cfg.noise > 0:
            make_kwargs['noise'] = cfg.noise

        system_name = cfg.system_name
        if system_name == 'random':
            trajectories = solve_random_systems(T_total, n_active, make_trajectory_kwargs=make_kwargs)
            used_system = 'random'
        else:
            trajectories = solve_system(T_total, n_active, system_name, make_trajectory_kwargs=make_kwargs)
            used_system = system_name

        # trajectories: torch.Tensor of shape (T_total, n_active, 3)
        traj_np = trajectories.numpy()                    # (T_total, n_active, 3)
        traj_np = traj_np[cfg.burnin_steps:]              # (seq_len, n_active, 3)

        # Some dysts systems blow up to NaN/Inf with random IC scaling — detect
        # any divergent column and substitute a stable Lorenz trajectory so the
        # downstream structural pass (which propagates NaN through descendants)
        # doesn't silently produce blank plots and unusable data.
        traj_np = _replace_nonfinite_columns(traj_np, seq_len, cfg.burnin_steps,
                                             make_kwargs, system_name)

        base_ts = np.zeros((seq_len, num_nodes, 3), dtype=np.float32)
        base_ts[:, active_indices, :] = traj_np.astype(np.float32)

        meta = {
            'system': used_system,
            'active_indices': active_indices.tolist(),
        }
        return base_ts, meta


# --- removed 2026-04-21: scalar readout helper (kept for reference) ---
# def _resolve_readout(projection, dimension, n_active, rng):
#     """Return (projection_vecs (n_active, 3), dim_per_active (n_active,), mode_str)."""
#     if projection is not None:
#         if isinstance(projection, str):
#             if projection != 'random':
#                 raise ValueError(f"projection str must be 'random', got {projection!r}")
#             vecs = rng.standard_normal(size=(n_active, 3)).astype(np.float32)
#             vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
#             return vecs, np.full(n_active, -1, dtype=int), 'random_projection'
#         vec = np.asarray(projection, dtype=np.float32)
#         if vec.shape != (3,):
#             raise ValueError(f"projection must have shape (3,), got {vec.shape}")
#         vecs = np.broadcast_to(vec, (n_active, 3)).astype(np.float32).copy()
#         return vecs, np.full(n_active, -1, dtype=int), 'fixed_projection'
#     if dimension is not None:
#         if dimension not in (0, 1, 2):
#             raise ValueError(f"dimension must be 0, 1, 2, or None; got {dimension!r}")
#         dims = np.full(n_active, dimension, dtype=int)
#         mode = f'coord_{dimension}'
#     else:
#         dims = rng.integers(0, 3, size=n_active)
#         mode = 'random_coord'
#     vecs = np.zeros((n_active, 3), dtype=np.float32)
#     vecs[np.arange(n_active), dims] = 1.0
#     return vecs, dims, mode
