"""A1: Layered (feedforward) DAG generator — ported from rcsm/data/scm.py."""
from typing import List, Tuple

import numpy as np

from flex_gen.config import LayeredDAGConfig
from flex_gen.dag.base import DAGGenerator
from flex_gen.utils.dag_utils import kahn_topo_sort


class LayeredDAGGenerator(DAGGenerator):
    """Generates a layered DAG where edges only go forward across layers.

    Adjacent-layer edges are added with probability ``p_adj``; skip-layer
    edges (between non-adjacent layers) with probability ``p_skip``.

    A repair pass ensures every non-root layer node has at least one parent.
    """

    def __init__(self, config: LayeredDAGConfig = LayeredDAGConfig()):
        self.config = config

    def generate(self, rng: np.random.Generator) -> Tuple[np.ndarray, List[int], np.ndarray]:
        cfg = self.config
        node_layer = list(cfg.node_layer)
        num_layers = len(node_layer)
        N = sum(node_layer)

        # Build layer index lists: layers[i] = list of global node indices in layer i
        layers: List[List[int]] = []
        counter = 0
        for count in node_layer:
            layers.append(list(range(counter, counter + count)))
            counter += count

        A = np.zeros((N, N), dtype=np.float32)

        # Draw edges between layers
        for i in range(num_layers - 1):
            for j in range(i + 1, num_layers):
                prob = cfg.p_adj if j == i + 1 else cfg.p_skip
                for u in layers[i]:
                    for v in layers[j]:
                        if rng.random() < prob:
                            A[u, v] = 1.0

        # Repair: ensure every node outside layer 0 has at least one parent
        for layer_idx in range(1, num_layers):
            for v in layers[layer_idx]:
                if A[:, v].sum() == 0:
                    u = rng.choice(layers[layer_idx - 1])
                    A[u, v] = 1.0

        topo_order = kahn_topo_sort(A)
        root_mask = (A.sum(axis=0) == 0)

        return A, topo_order, root_mask
