"""B1: Composite base series — ported from rcsm/data/node.py."""
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import signal

from flex_gen.base.base import BaseSeriesGenerator
from flex_gen.config import CompositeBaseConfig
from flex_gen.utils.normalization import rescale_to_rms

_SEASONALITY = ('sine', 'square', 'triangle', 'none')
_TREND = ('linear', 'quadratic', 'none')
_VOLATILITY = ('gaussian', 'increasing', 'garch')


def _seasonality(t: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    amp = np.exp(rng.uniform(np.log(0.3), np.log(1.5)))
    freq = rng.uniform(0.005, 0.05)
    phase = rng.uniform(0, 2 * np.pi)

    if kind == 'sine':
        return amp * np.sin(2 * np.pi * freq * t + phase)
    elif kind == 'square':
        return amp * signal.square(2 * np.pi * freq * t + phase)
    elif kind == 'triangle':
        return amp * signal.sawtooth(2 * np.pi * freq * t + phase, width=0.5)
    elif kind == 'none':
        return np.zeros_like(t, dtype=float)
    else:
        raise ValueError(f"Unknown seasonality: {kind!r}")


def _trend(t: np.ndarray, length: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == 'linear':
        drift = rng.uniform(-1.5, 1.5)
        a = drift / max(1, length - 1)
        b = rng.uniform(-0.5, 0.5)
        return a * t + b
    elif kind == 'quadratic':
        a = rng.uniform(-1.0, 1.0) / max(1, (length - 1) ** 2)
        b = rng.uniform(-1.0, 1.0) / max(1, length - 1)
        c = rng.uniform(-0.5, 0.5)
        return a * t ** 2 + b * t + c
    elif kind == 'none':
        return np.zeros_like(t, dtype=float)
    else:
        raise ValueError(f"Unknown trend: {kind!r}")


def _volatility(t: np.ndarray, length: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    base_sigma = rng.uniform(0.05, 0.25)
    eta = rng.standard_normal(t.shape[0])

    if kind == 'gaussian':
        sigma_t = np.ones_like(t, dtype=float) * base_sigma
    elif kind == 'increasing':
        sigma_t = base_sigma * (1 + 2 * t / length)
    elif kind == 'garch':
        alpha, beta, omega = 0.2, 0.7, 0.1
        sigma_t = np.zeros(len(t), dtype=float)
        sigma_t[0] = rng.uniform(0.1, 0.3)
        for i in range(1, len(t)):
            sigma_t[i] = np.sqrt(omega + alpha * sigma_t[i - 1] ** 2 + beta * sigma_t[i - 1])
    else:
        raise ValueError(f"Unknown volatility: {kind!r}")

    return sigma_t * eta


def _generate_one(
    length: int,
    seasonality: str,
    trend: str,
    volatility: str,
    rms_low: float,
    rms_high: float,
    rng: np.random.Generator,
) -> np.ndarray:
    t = np.arange(length, dtype=float)
    rms_S = rng.uniform(rms_low, rms_high)
    rms_T = rng.uniform(rms_low, rms_high)
    rms_V = rng.uniform(0.15, 0.40)

    S = rescale_to_rms(_seasonality(t, seasonality, rng), rms_S)
    T_ = rescale_to_rms(_trend(t, length, trend, rng), rms_T)
    V = rescale_to_rms(_volatility(t, length, volatility, rng), rms_V)

    # No pre-normalisation: pipeline is symmetric with chaotic base.
    # Post-generation z-score in generator.py normalises all combinations uniformly.
    return S + T_ + V


class CompositeBaseGenerator(BaseSeriesGenerator):
    """Generates base series as seasonality + trend + volatility.

    When a component is set to ``'random'``, one option is sampled uniformly
    per node.
    """

    def __init__(self, config: CompositeBaseConfig = CompositeBaseConfig()):
        self.config = config

    def generate_all(
        self,
        num_nodes: int,
        seq_len: int,
        rng: np.random.Generator,
        root_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        cfg = self.config
        base_ts = np.zeros((seq_len, num_nodes), dtype=np.float32)
        meta_records = [None] * num_nodes

        active_indices = np.where(root_mask)[0] if root_mask is not None else range(num_nodes)

        for i in active_indices:
            s = rng.choice(_SEASONALITY) if cfg.seasonality == 'random' else cfg.seasonality
            tr = rng.choice(_TREND) if cfg.trend == 'random' else cfg.trend
            v = rng.choice(_VOLATILITY) if cfg.volatility == 'random' else cfg.volatility

            base_ts[:, i] = _generate_one(
                seq_len, s, tr, v, cfg.rms_low, cfg.rms_high, rng
            )
            meta_records[i] = {'seasonality': s, 'trend': tr, 'volatility': v}

        return base_ts, {'nodes': meta_records}
