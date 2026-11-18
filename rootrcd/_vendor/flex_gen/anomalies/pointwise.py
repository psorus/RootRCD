"""Post-base, pre-structural anomaly injectors.

Each function mutates ``base_ts[start:start+length, node]`` in place and
returns ``base_ts``. Ranges borrowed from RCSM's ``InstanceAnomaly``
(rcsm/data/anomaly.py) and GutenTAG (MIT licensed).
"""
import numpy as np


def _window(spec):
    return slice(spec.start, spec.start + spec.length)


def inject_amplitude(base_ts, spec, rng, base_meta=None):
    factor = spec.params['factor']
    w = _window(spec)
    base_ts[w, spec.node] *= factor
    return base_ts


def inject_extremum(base_ts, spec, rng, base_meta=None):
    # length 1 by construction
    base_ts[spec.start, spec.node] += spec.params['spike']
    return base_ts


def inject_mean(base_ts, spec, rng, base_meta=None):
    w = _window(spec)
    base_ts[w, spec.node] += spec.params['shift']
    return base_ts


def inject_platform(base_ts, spec, rng, base_meta=None):
    w = _window(spec)
    base_ts[w, spec.node] = spec.params['value']
    return base_ts


def inject_trend(base_ts, spec, rng, base_meta=None):
    """Linear ramp on window; persists as a constant offset afterwards."""
    w = _window(spec)
    slope = spec.params['slope']
    ramp = np.linspace(0.0, slope, spec.length, dtype=base_ts.dtype)
    base_ts[w, spec.node] += ramp
    end = spec.start + spec.length
    if end < base_ts.shape[0]:
        base_ts[end:, spec.node] += slope
    return base_ts


def inject_variance(base_ts, spec, rng, base_meta=None):
    w = _window(spec)
    noise = rng.standard_normal(spec.length).astype(base_ts.dtype) * spec.params['sigma']
    base_ts[w, spec.node] += noise
    return base_ts
