"""GutenTAG-style known-type anomaly injection for flex_gen.

Ports of GutenTAG (MIT licensed, https://github.com/TimeEval/GutenTAG) anomaly
recipes, adapted to operate on flex_gen's composite base series prior to
structural propagation. Descendants of the injected node inherit the
perturbation through the DAG and are labelled `2`; the root-cause node is
labelled `1` on the anomaly window, everything else `0`.
"""
from flex_gen.anomalies.spec import (
    AnomalySpec,
    BASE_LEVEL_BOTH_FAMILIES,
    CAUSAL_KINDS,
    COMPOSITE_AWARE_KINDS,
    POINTWISE_KINDS,
    sample_spec,
)
from flex_gen.anomalies.registry import (
    ANOMALY_REGISTRY,
    CAUSAL_ANOMALY_REGISTRY,
    KNOWN_KINDS,
)
from flex_gen.anomalies.labels import build_labels


def inject_anomaly(base_ts, spec, rng, base_meta=None):
    """Dispatch to the registered pre-structural injector for ``spec.kind``.

    Modifies ``base_ts`` in place and returns it.
    """
    fn = ANOMALY_REGISTRY[spec.kind]
    return fn(base_ts, spec, rng, base_meta)


def inject_causal_anomaly(full_ts, base_ts, spec, A, edge_meta, base_meta, rng):
    """Dispatch to the registered post-structural causal injector for ``spec.kind``.

    Modifies ``full_ts`` in place and returns it.
    """
    fn = CAUSAL_ANOMALY_REGISTRY[spec.kind]
    return fn(full_ts, base_ts, spec, A, edge_meta, base_meta, rng)


__all__ = [
    'AnomalySpec',
    'sample_spec',
    'inject_anomaly',
    'inject_causal_anomaly',
    'build_labels',
    'ANOMALY_REGISTRY',
    'CAUSAL_ANOMALY_REGISTRY',
    'KNOWN_KINDS',
    'POINTWISE_KINDS',
    'COMPOSITE_AWARE_KINDS',
    'CAUSAL_KINDS',
    'BASE_LEVEL_BOTH_FAMILIES',
]
