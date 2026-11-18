import numpy as np


def _rms(x: np.ndarray, eps: float = 1e-8) -> float:
    return np.sqrt(np.mean(x ** 2)) + eps


def rescale_to_rms(x: np.ndarray, target: float) -> np.ndarray:
    return x * (target / _rms(x))


def minmax_to_minus1_1(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mn, mx = np.min(x), np.max(x)
    if mx - mn < eps:
        return np.zeros_like(x)
    return 2.0 * (x - mn) / (mx - mn) - 1.0
