"""Registry mapping anomaly kind → injector function."""
from flex_gen.anomalies.causal import (
    inject_child_as_cause,
    inject_noise_inflate,
    inject_structural_intervention,
)
from flex_gen.anomalies.composite_aware import (
    inject_frequency,
    inject_pattern,
    inject_pattern_shift,
)
from flex_gen.anomalies.generating_function import (
    inject_generating_function_change,
)
from flex_gen.anomalies.pointwise import (
    inject_amplitude,
    inject_extremum,
    inject_mean,
    inject_platform,
    inject_trend,
    inject_variance,
)


# Pre-structural injectors: signature (base_ts, spec, rng, base_meta) -> base_ts.
ANOMALY_REGISTRY = {
    'amplitude':     inject_amplitude,
    'extremum':      inject_extremum,
    'mean':          inject_mean,
    'platform':      inject_platform,
    'trend':         inject_trend,
    'variance':      inject_variance,
    'frequency':     inject_frequency,
    'pattern':       inject_pattern,
    'pattern_shift': inject_pattern_shift,
    # Pre-structural; works for both composite (2-D) and chaotic (3-D) bases.
    'generating_function_change': inject_generating_function_change,
}


# Post-structural injectors: signature
#   (full_ts, base_ts, spec, A, edge_meta, base_meta, rng) -> full_ts
# Operate on the structurally-propagated series and work for both composite
# and chaotic base families.
CAUSAL_ANOMALY_REGISTRY = {
    'child_as_cause':           inject_child_as_cause,
    'structural_intervention':  inject_structural_intervention,
    'noise_inflate':            inject_noise_inflate,
}


KNOWN_KINDS = tuple(ANOMALY_REGISTRY.keys()) + tuple(CAUSAL_ANOMALY_REGISTRY.keys())
