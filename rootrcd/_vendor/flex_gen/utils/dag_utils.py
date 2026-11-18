from typing import List

import numpy as np


def kahn_topo_sort(A: np.ndarray) -> List[int]:
    """Kahn's algorithm for topological sort.

    Parameters
    ----------
    A : np.ndarray of shape (N, N)
        Adjacency matrix where A[i, j] = 1 means edge i -> j.

    Returns
    -------
    List[int]
        Nodes in topological order.

    Raises
    ------
    ValueError
        If the graph contains a cycle.
    """
    N = A.shape[0]
    in_degree = A.sum(axis=0).astype(int)
    queue = list(np.where(in_degree == 0)[0])
    topo_order: List[int] = []

    while queue:
        node = queue.pop(0)
        topo_order.append(node)
        for child in np.where(A[node] > 0)[0]:
            in_degree[child] -= 1
            if in_degree[child] == 0:
                queue.append(child)

    if len(topo_order) != N:
        raise ValueError("Graph has a cycle; topological sort failed.")

    return topo_order
