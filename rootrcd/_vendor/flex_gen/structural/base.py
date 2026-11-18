from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

import numpy as np


class StructuralEquationGenerator(ABC):
    """Abstract base class for structural equation generators.

    Takes base series and a DAG, applies causal mixing, and returns the
    full latent time series for all nodes.
    """

    @abstractmethod
    def apply(
        self,
        base_ts: np.ndarray,
        A: np.ndarray,
        topo_order: List[int],
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Apply structural equations to produce the full time series.

        Parameters
        ----------
        base_ts    : np.ndarray of shape (T, N)  — base series for every node
        A          : np.ndarray of shape (N, N)  — adjacency matrix (A[i,j]=1 → i->j)
        topo_order : List[int]                   — topological order
        rng        : np.random.Generator

        Returns
        -------
        full_ts : np.ndarray of shape (T, N)
        meta    : dict
        """
