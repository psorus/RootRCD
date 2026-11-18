from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

import numpy as np


@dataclass
class GeneratedDataset:
    """Container for a generated synthetic multivariate time series dataset.

    Shape convention
    ----------------
    full_series      : (T, N) for composite base, or (T, N, 3) for chaotic
                       base (3 ODE coords kept and propagated per-coord)
    observed_series  : (T, C) or (T, C, 3), matching full_series
    adjacency_matrix : (N, N)  — A[i, j] = 1 means i -> j
    root_node_mask   : (N,)    — True for root nodes (no parents)
    topo_order       : List[int] — nodes in topological order
    observed_indices : (C,)    — indices of observed nodes in full_series
    config           : dict    — JSON-serialisable generation config
    """
    full_series: np.ndarray
    observed_series: np.ndarray
    adjacency_matrix: np.ndarray
    root_node_mask: np.ndarray
    topo_order: List[int]
    observed_indices: np.ndarray
    config: Dict[str, Any]
    base_meta: Optional[Dict[str, Any]] = None
    edge_meta: Optional[Dict[str, Any]] = None
    anomaly_labels: Optional[np.ndarray] = None  # (T, N) int8: 0 normal, 1 root-cause, 2 descendant
    anomaly_specs: Optional[List[Dict[str, Any]]] = None  # serialised AnomalySpec list
    # (T, N) float32 — per-token severity =
    # |full_anom - full_clean| / max(std_t(full_clean_channel), eps).
    # Zero where anomaly_labels == 0. Populated only when GeneratorConfig.compute_severity=True
    # (computes via an internal clean twin; doubles _finalize cost for that call).
    anomaly_severity: Optional[np.ndarray] = None
