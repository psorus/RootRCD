from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple

import numpy as np


class BaseSeriesGenerator(ABC):
    """Abstract base class for base time-series generators.

    Each generator produces one independent time series per node before
    the structural equations are applied.
    """

    @abstractmethod
    def generate_all(
        self,
        num_nodes: int,
        seq_len: int,
        rng: np.random.Generator,
        root_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Generate base time series for all nodes.

        Parameters
        ----------
        num_nodes : int
        seq_len   : int
        rng       : np.random.Generator
        root_mask : np.ndarray of shape (num_nodes,) bool, optional
            If provided, only generate series for root nodes (where True).
            Non-root columns are set to zero without running the generator.

        Returns
        -------
        base_ts : np.ndarray of shape (seq_len, num_nodes) or
                  (seq_len, num_nodes, node_dim) for multi-dimensional
                  generators (e.g. chaotic, which emits (seq_len, N, 3)).
        meta    : dict  (generator-specific metadata)
        """
