"""Composite-base-aware anomalies: frequency, pattern, pattern_shift.

These require regenerating a seasonality slice with altered parameters
rather than a pointwise perturbation of the existing values. The base
series is assumed to have been produced by ``CompositeBaseGenerator``;
``base_meta['nodes'][node]`` carries the original seasonality kind.

The injectors *replace* ``base_ts[window, node]`` with a new additive
composite of (anomalous-seasonality + existing-trend-estimate + noise).
Since the subsequent z-score normalisation equalises scales across nodes,
exact amplitude-matching with the original signal isn't required — the
anomaly is defined by the spectral/phase mismatch it introduces.
"""
import numpy as np
from scipy import signal as scipy_signal


def _seasonality_curve(t, kind, amp, freq, phase):
    if kind == 'sine':
        return amp * np.sin(2 * np.pi * freq * t + phase)
    if kind == 'square':
        return amp * scipy_signal.square(2 * np.pi * freq * t + phase)
    if kind == 'triangle':
        return amp * scipy_signal.sawtooth(2 * np.pi * freq * t + phase, width=0.5)
    if kind == 'none':
        return np.zeros_like(t, dtype=float)
    raise ValueError(f"Unknown seasonality kind: {kind!r}")


def _original_kind(base_meta, node):
    if base_meta is None:
        return 'sine'
    rec = base_meta.get('nodes', [None])[node]
    if rec is None:
        return 'sine'
    return rec.get('seasonality', 'sine')


def _inject_replacement(base_ts, spec, kind, freq, phase_shift, rng):
    """Replace window with an anomalous seasonality signal anchored to the
    local mean of base_ts[window, node]. Keeps the DC component so the
    structural layer doesn't see a discontinuity larger than the anomaly."""
    w = slice(spec.start, spec.start + spec.length)
    node = spec.node
    window_slice = base_ts[w, node]

    local_mean = float(window_slice.mean())
    # Match amplitude roughly to the local span so the anomaly is visible
    # but not wildly out of scale.
    local_span = float(max(window_slice.max() - window_slice.min(), 0.2))
    amp = local_span / 2.0

    t = np.arange(spec.length, dtype=float)
    curve = _seasonality_curve(t, kind, amp, freq, phase_shift)
    base_ts[w, node] = (local_mean + curve).astype(base_ts.dtype)
    return base_ts


def inject_frequency(base_ts, spec, rng, base_meta=None):
    """Replace window seasonality with same kind but scaled frequency."""
    kind = _original_kind(base_meta, spec.node)
    if kind == 'none':
        kind = 'sine'
    scale = spec.params['freq_scale']
    base_freq = rng.uniform(0.005, 0.05)
    phase = rng.uniform(0.0, 2 * np.pi)
    return _inject_replacement(base_ts, spec, kind, base_freq * scale, phase, rng)


def inject_pattern(base_ts, spec, rng, base_meta=None):
    """Replace window with a different seasonality kind."""
    new_kind = spec.params['new_kind']
    freq = rng.uniform(0.005, 0.05)
    phase = rng.uniform(0.0, 2 * np.pi)
    return _inject_replacement(base_ts, spec, new_kind, freq, phase, rng)


def inject_pattern_shift(base_ts, spec, rng, base_meta=None):
    """Same seasonality kind as original, but phase-shifted."""
    kind = _original_kind(base_meta, spec.node)
    if kind == 'none':
        kind = 'sine'
    freq = rng.uniform(0.005, 0.05)
    phase = spec.params['phase_shift']
    return _inject_replacement(base_ts, spec, kind, freq, phase, rng)
