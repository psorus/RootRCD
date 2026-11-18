"""flex_gen — Flexible Synthetic Multivariate Time-Series Generator.

Public API
----------
FlexibleGenerator : main generator class
GeneratedDataset  : output container
GeneratorConfig   : top-level config dataclass
"""

from flex_gen.config import (
    AmplifyConfig,
    ChaoticBaseConfig,
    CompositeBaseConfig,
    FlowConfig,
    GeneratorConfig,
    LayeredDAGConfig,
    PowerLawDAGConfig,
    WeightedSumConfig,
)
from flex_gen.generator import FlexibleGenerator
from flex_gen.types import GeneratedDataset

__all__ = [
    "FlexibleGenerator",
    "GeneratedDataset",
    "GeneratorConfig",
    "LayeredDAGConfig",
    "PowerLawDAGConfig",
    "CompositeBaseConfig",
    "ChaoticBaseConfig",
    "WeightedSumConfig",
    "FlowConfig",
    "AmplifyConfig",
]
