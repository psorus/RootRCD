"""C2: Flow / conservation structural equations — ported from aidan_cd_conservation_flow.ipynb."""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from flex_gen.config import FlowConfig
from flex_gen.structural.base import StructuralEquationGenerator


class FlowGenerator(StructuralEquationGenerator):
    """Implements conservation / inflow-outflow structural equations.

    The routing matrix R is computed from the adjacency matrix:
        R[i, j] = A[i, j] / out_degree(i)

    Two modes
    ---------
    accumulate=False (default)
        Single-pass equilibrium in topological order:
            x_i(t) = base_i(t) + sum_j R[j,i] * x_j(t)   for non-roots
            x_i(t) = base_i(t)                             for roots

    accumulate=True
        Time-stepping mass balance:
            x[t+1] = x[t] + inflow[t] - outflow[t] + base_ts[t]
        where inflow/outflow are computed from the routing matrix.
    """

    def __init__(self, config: FlowConfig = FlowConfig()):
        self.config = config

    def apply(
        self,
        base_ts: np.ndarray,
        A: np.ndarray,
        topo_order: List[int],
        rng: np.random.Generator,
        override: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """``override``: {node: series} replaces a node's value after it is
        computed, so its descendants are recomputed from the patched series."""
        cfg = self.config

        multi_dim = base_ts.ndim == 3
        if multi_dim:
            T, N, D = base_ts.shape
        else:
            T, N = base_ts.shape
            D = None

        # Build routing matrix
        R = A.copy().astype(np.float64)
        if cfg.split_noise > 0:
            noise = rng.uniform(-cfg.split_noise, cfg.split_noise, R.shape) * A
            R = np.maximum(0.0, R + noise)
        out_deg = R.sum(axis=1, keepdims=True)
        out_deg = np.where(out_deg == 0, 1.0, out_deg)
        R = R / out_deg  # R[i, j] = fraction of node-i's output that goes to j

        if cfg.accumulate:
            if override:
                raise NotImplementedError("override is not supported with accumulate=True")
            full_ts = self._accumulate(base_ts, R, cfg.clamp_nonneg, T, N, D)
        else:
            full_ts = self._equilibrium(base_ts, A, R, topo_order, T, N, D, override)

        return full_ts.astype(np.float32), {'R': R}

    @staticmethod
    def _equilibrium(
        base_ts: np.ndarray,
        A: np.ndarray,
        R: np.ndarray,
        topo_order: List[int],
        T: int,
        N: int,
        D: Optional[int] = None,
        override: Optional[Dict[int, np.ndarray]] = None,
    ) -> np.ndarray:
        # Works for both 2-D (T, N) and 3-D (T, N, D): indexing [:, p] returns
        # (T,) or (T, D) and the arithmetic broadcasts cleanly.
        full_ts = base_ts.copy().astype(np.float64)
        for node in topo_order:
            parents = np.where(A[:, node] > 0)[0]
            if len(parents) > 0:
                inflow = sum(R[p, node] * full_ts[:, p] for p in parents)
                full_ts[:, node] = base_ts[:, node] + inflow
            if override is not None and node in override:
                full_ts[:, node] = override[node]
        return full_ts

    @staticmethod
    def _accumulate(
        base_ts: np.ndarray,
        R: np.ndarray,
        clamp_nonneg: bool,
        T: int,
        N: int,
        D: Optional[int] = None,
    ) -> np.ndarray:
        if D is None:
            full_ts = np.zeros((T, N), dtype=np.float64)
            x = np.zeros(N, dtype=np.float64)
            for t in range(T):
                flow = R * x[:, np.newaxis]        # (N, N)
                inflow = flow.sum(axis=0)           # (N,)
                outflow = flow.sum(axis=1)          # (N,)
                x = x + inflow - outflow + base_ts[t]
                if clamp_nonneg:
                    x = np.maximum(x, 0.0)
                full_ts[t] = x
            return full_ts

        # 3-D path: apply R independently per coord.
        full_ts = np.zeros((T, N, D), dtype=np.float64)
        x = np.zeros((N, D), dtype=np.float64)
        for t in range(T):
            flow = R[:, :, None] * x[:, None, :]    # (N, N, D)
            inflow = flow.sum(axis=0)               # (N, D): sum over senders
            outflow = flow.sum(axis=1)              # (N, D): sum over receivers
            x = x + inflow - outflow + base_ts[t]
            if clamp_nonneg:
                x = np.maximum(x, 0.0)
            full_ts[t] = x
        return full_ts
