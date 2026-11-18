"""A2: Power-law / GNR DAG generator — wraps causaldynamics.scm."""
from typing import List, Tuple

import numpy as np

from causaldynamics.scm import get_root_nodes_mask, sample_scale_free_DAG

from flex_gen.config import PowerLawDAGConfig
from flex_gen.dag.base import DAGGenerator
from flex_gen.utils.dag_utils import kahn_topo_sort


class PowerLawDAGGenerator(DAGGenerator):
    """Generates a scale-free DAG using the Growing Network with Redirection model.

    Delegates to ``causaldynamics.scm.sample_scale_free_DAG``.
    """

    def __init__(self, config: PowerLawDAGConfig = PowerLawDAGConfig()):
        self.config = config

    def generate(self, rng: np.random.Generator) -> Tuple[np.ndarray, List[int], np.ndarray]:
        cfg = self.config
        A_tensor = sample_scale_free_DAG(
            cfg.num_nodes,
            redirect_prob=cfg.redirect_prob,
            confounders=cfg.confounders,
        )
        A = A_tensor.numpy().astype(np.float32)
        root_mask = get_root_nodes_mask(A_tensor).numpy()
        topo_order = kahn_topo_sort(A)

        return A, topo_order, root_mask
