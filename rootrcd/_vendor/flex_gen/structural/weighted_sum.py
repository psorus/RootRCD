"""C1: Weighted-sum structural equations — wraps causaldynamics weight/activation primitives."""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from causaldynamics.initialization import (
    ACTIVATION_FUNCTION_MAP,
    initialize_activations,
    initialize_biases,
    initialize_weights,
)
from causaldynamics.mlp import propagate_mlp_at_node

from flex_gen.config import WeightedSumConfig
from flex_gen.structural.base import StructuralEquationGenerator


class WeightedSumGenerator(StructuralEquationGenerator):
    """Implements DSCM structural equations as a weighted sum of parent values.

    The equation for each node is:
        x_i(t) = base_i(t) + activation(sum_j W[j] * x_j(t) + b[j])

    where the sum runs over parents j of i.  Root nodes keep their base
    series unchanged.  W[j] and b[j] are scalar weight and bias per parent,
    randomly initialised via causaldynamics.initialization.

    Unlike ``causaldynamics.mlp.propagate_mlp``, this wrapper starts from
    the full base series (not zeros) so that non-root nodes add causal
    contributions *on top of* their own base signal.
    """

    def __init__(self, config: WeightedSumConfig = WeightedSumConfig()):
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
            D = 1

        # Resolve activation names
        if cfg.activation_names is not None:
            activation_names = list(cfg.activation_names)
        else:
            activation_names = list(ACTIVATION_FUNCTION_MAP.keys())

        # Scalar weight/bias per node, shared across coords by construction.
        W_scalar = initialize_weights(N, node_dim=1, p_zero=cfg.p_zero)  # (N, 1, 1)
        b_scalar = initialize_biases(N, node_dim=1)                      # (N, 1)

        if multi_dim:
            # Expand scalar w_i → diagonal W_i = w_i * I_D so matmul realises
            # per-coord scalar propagation with no cross-coord mixing.
            w_flat = W_scalar.view(N)                                     # (N,)
            W = torch.zeros((N, D, D), dtype=W_scalar.dtype)
            eye = torch.eye(D, dtype=W_scalar.dtype)
            W[:] = w_flat[:, None, None] * eye                            # (N, D, D)
            b = b_scalar.view(N, 1).expand(N, D).contiguous()             # (N, D)
        else:
            W = W_scalar
            b = b_scalar

        act_idx, act_list = initialize_activations(N, activation_names)
        # Per-node activation NAME (kept alongside act_list so we can persist
        # picklable strings in edge_meta for causal anomaly injectors).
        if act_idx is not None:
            per_node_act_names = [activation_names[int(act_idx[i].item())] for i in range(N)]
        else:
            per_node_act_names = [None] * N

        # Transposed adjacency for propagate_mlp_at_node:
        # A_T[node] = column node of A = parents of node
        A_tensor = torch.tensor(A, dtype=torch.float32)
        A_T = A_tensor.T

        # Start from full base series (not zeros)
        if multi_dim:
            x = torch.tensor(base_ts, dtype=torch.float32)                # (T, N, D)
        else:
            x = torch.tensor(base_ts[:, :, np.newaxis], dtype=torch.float32)  # (T, N, 1)

        with torch.no_grad():
            for node in topo_order:
                activation = act_list[act_idx[node].item()] if act_list is not None else None
                res = propagate_mlp_at_node(x, node, A_T, W, b, activation=activation)
                if res is not None:
                    if cfg.standardize:
                        res_mean = res.mean(dim=0)
                        res_var = res.var(dim=0)
                        res = (res - res_mean) / torch.sqrt(res_var + 1e-8)
                    x[:, node] += res  # (T, D)
                if override is not None and node in override:
                    ov = torch.as_tensor(np.asarray(override[node]), dtype=torch.float32)
                    x[:, node] = ov.reshape(x[:, node].shape)

        if multi_dim:
            full_ts = x.numpy().astype(np.float32)                        # (T, N, D)
        else:
            full_ts = x[:, :, 0].numpy().astype(np.float32)               # (T, N)
        # Expose the scalar weights/biases and per-node activation NAMES (not
        # the callables, which are lambdas and not pickleable). Causal anomaly
        # injectors re-resolve the name via ACTIVATION_FUNCTION_MAP at runtime.
        W_flat = W_scalar.view(N).numpy().astype(np.float32)
        b_flat = b_scalar.view(N).numpy().astype(np.float32)
        meta = {
            'W_norms': torch.norm(W_scalar, dim=[1, 2]).numpy().tolist(),
            'W_scalar': W_flat,
            'b_scalar': b_flat,
            'activation_names': per_node_act_names,
        }
        return full_ts, meta
