"""Objective, counterfactual anomaly significance per channel.

The generator can produce the same series with and without the anomaly
(``FlexibleGenerator.generate_twin``: identical seeds, identical z-score
stats). The difference ``delta = x_anom - x_clean`` is then exactly the effect
of the anomaly on each channel, and we measure it against the channel's own
normal variation:

  global  = RMS_w(delta) / std_t(x_clean)
            "by how many of its normal standard deviations does the anomaly move
            this channel". Scale free, comparable across channels; it is the
            RMS version of the generator's ``anomaly_severity``.
  peak    = max_w |delta| / std_t(x_clean)
            Same, but for short / spiky effects (extremum) that RMS dilutes.
  local   = RMS_w(delta) / sigma_noise(x_clean)
            sigma_noise = robust std of first differences / sqrt(2), i.e. the
            tick-to-tick roughness. Measures detectability: a slow channel
            with a big seasonal swing but little noise makes a moderate
            deviation easy to see, which ``global`` underrates.

``w`` is the evaluation window. Use one window for all channels of a sample
(anomaly window, optionally extended by a tail for effects with memory) so
root and descendants are measured on the same span.

Root dominance for one sample:
  dominance = S_root / max_{d in descendants} S_d     (>1: root is most significant)
  root_top  = dominance > 1
A generator whose root_top rate is ~100% lets "argmax significance" solve RCA.
"""
from typing import Dict, Iterable, Optional

import numpy as np

_EPS = 1e-3


def noise_scale(x: np.ndarray) -> np.ndarray:
    """Robust tick-to-tick noise std per channel. x: (T, C) -> (C,)."""
    d = np.diff(x, axis=0)
    mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0)
    return np.maximum(1.4826 * mad / np.sqrt(2.0), _EPS)


def channel_significance(
    x_clean: np.ndarray,
    x_anom: np.ndarray,
    window: slice,
) -> Dict[str, np.ndarray]:
    """Per-channel significance. x_*: (T, C) on the same normalisation."""
    delta = np.asarray(x_anom, dtype=np.float64) - np.asarray(x_clean, dtype=np.float64)
    dw = delta[window]
    std = np.maximum(x_clean.std(axis=0), _EPS)
    rms = np.sqrt((dw ** 2).mean(axis=0))
    return {
        'global': rms / std,
        'peak': np.abs(dw).max(axis=0) / std,
        'local': rms / noise_scale(x_clean),
    }


def pointwise_severity(x_clean: np.ndarray, x_anom: np.ndarray) -> np.ndarray:
    """|delta_t| / std_t(x_clean), shape (T, C) (unmasked generator severity)."""
    std = np.maximum(x_clean.std(axis=0), _EPS)
    return np.abs(np.asarray(x_anom) - np.asarray(x_clean)) / std


def root_dominance(
    sig: np.ndarray,
    root: int,
    descendants: Iterable[int],
) -> Optional[Dict[str, float]]:
    """Dominance summary for one sample; None if there are no descendants."""
    descendants = np.asarray(list(descendants), dtype=int)
    if descendants.size == 0:
        return None
    best = float(sig[descendants].max())
    return {
        'dominance': float(sig[root] / max(best, 1e-12)),
        'root_top': float(sig[root] > best),
        # 0 = root most significant, k = k descendants are more significant
        'root_rank': float((sig[descendants] > sig[root]).sum()),
    }
