"""Build the (T, N) int8 anomaly label array.

Convention:
    0 = normal
    1 = root-cause node, during anomaly window
    2 = DAG-descendant of a root-cause node, during the same window
"""
from typing import Iterable

import numpy as np


def _descendants(adjacency: np.ndarray, node: int) -> set:
    """Return set of nodes reachable from ``node`` via directed edges.
    ``adjacency[i, j] == 1`` means i → j. The source node is NOT included.
    """
    N = adjacency.shape[0]
    seen = set()
    stack = [node]
    while stack:
        u = stack.pop()
        for v in np.where(adjacency[u] > 0)[0]:
            if v not in seen:
                seen.add(int(v))
                stack.append(int(v))
    return seen


def build_labels(
    seq_len: int,
    num_nodes: int,
    adjacency: np.ndarray,
    specs: Iterable,
) -> np.ndarray:
    """Construct a (T, N) int8 label array from a list of AnomalySpec."""
    labels = np.zeros((seq_len, num_nodes), dtype=np.int8)
    for spec in specs:
        w = slice(spec.start, spec.start + spec.length)
        descs = _descendants(adjacency, spec.node)
        # Apply descendants first so the root-cause `1` wins on overlap.
        for d in descs:
            # Don't overwrite a pre-existing `1` from another spec.
            mask = labels[w, d] == 0
            labels[w, d] = np.where(mask, 2, labels[w, d])
        labels[w, spec.node] = 1
    return labels
