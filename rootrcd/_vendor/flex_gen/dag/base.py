from abc import ABC, abstractmethod
from typing import List, Tuple

import numpy as np


class DAGGenerator(ABC):
    """Abstract base class for DAG generators.

    All implementations must return an acyclic adjacency matrix A
    where A[i, j] = 1 means there is a directed edge i -> j.
    """

    @abstractmethod
    def generate(self, rng: np.random.Generator) -> Tuple[np.ndarray, List[int], np.ndarray]:
        """Generate a DAG.

        Parameters
        ----------
        rng : np.random.Generator

        Returns
        -------
        A : np.ndarray of shape (N, N)
            Adjacency matrix; A[i, j] = 1 means i -> j.
        topo_order : List[int]
            Nodes in topological order.
        root_mask : np.ndarray of shape (N,) bool
            True for root nodes (nodes with no incoming edges).
        """
