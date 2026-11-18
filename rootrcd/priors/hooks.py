"""All deviations from the vendored generator libraries (flex_gen, causaldynamics), applied once at import.

The vendored copies in rootrcd/_vendor are unmodified; everything RootRCD changes about them is here:

1. Chaotic bases (causaldynamics / dysts)
   * LSODA (rtol = atol = 1e-6) instead of Radau (rtol = atol = 1e-12): ~300x faster; over the 3-D dysts systems
     the attractor statistics are unchanged (std ratio 0.93..1.01 for 80% of them, median 1.00).
   * RabinovichFabrikant is excluded (does not finish under LSODA for some initial conditions).
   * Bases are windows of the pre-integrated trajectory bank (chaotic_bank.py) instead of fresh integrations.
   * generating_function_change on a chaotic base continues with a piece of the new system's banked trajectory.
2. Amplifying edges: the leaky integrator and the resonator are computed with scipy.signal.lfilter
   (same result as flex_gen's per-tick Python loops).
3. "trend" anomalies end with their window (flex_gen keeps the final offset as a permanent, unlabelled shift).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import lfilter

import causaldynamics.systems as cd_systems
import flex_gen.anomalies.generating_function as gfc
import flex_gen.base.chaotic as cd_chaotic
import flex_gen.structural.amplify as amplify
from flex_gen.anomalies.registry import ANOMALY_REGISTRY

from . import chaotic_bank

# ---- 1. chaotic bases ------------------------------------------------------------------------------
# A failed LSODA run returns an incomplete trajectory, which causaldynamics already retries with another system.
warnings.filterwarnings("ignore", message="lsoda: ", category=UserWarning)
cd_systems.solve_single_system = chaotic_bank.solve_single_system      # looked up at call time
cd_systems.get_3d_chaotic_system_names = chaotic_bank.usable_system_names
_original_solve_random_systems = cd_chaotic.solve_random_systems


def _solve_random_systems(num_timesteps, num_systems, make_trajectory_kwargs={}, **kwargs):
    return chaotic_bank.solve_random_systems(num_timesteps, num_systems, make_trajectory_kwargs,
                                             original=_original_solve_random_systems, **kwargs)


cd_chaotic.solve_random_systems = _solve_random_systems               # ChaoticBaseGenerator.generate_all


def _gfc_chaotic(base_ts, spec, rng, base_meta):
    """The window becomes a piece of the new system's banked trajectory, shifted to continue from the current
    value (as the composite version does)."""
    node, start, L = int(spec.node), int(spec.start), int(spec.length)
    traj, valid = chaotic_bank.load_bank()
    names = chaotic_bank.usable_system_names()
    s = names.index(spec.params["new_system"])
    if s >= len(traj) or not valid[s].any():
        s = int(rng.choice(np.flatnonzero(valid.any(1))))
    k = int(rng.choice(np.flatnonzero(valid[s])))
    t = int(rng.integers(0, traj.shape[2] - L + 1))
    segment = traj[s, k, t:t + L]
    base_ts[start:start + L, node, :] = segment + (base_ts[start, node, :] - segment[0])
    return base_ts


gfc._gfc_chaotic = _gfc_chaotic


# ---- 2. amplifying edges ---------------------------------------------------------------------------
def _leaky_integral(z, tau):
    """Same result as amplify._leaky_integral (h_0 = z_0), without the Python loop."""
    a = float(np.exp(-1.0 / tau))
    return lfilter([1.0 - a], [1.0, -a], z, zi=[a * z[0]])[0]


def _resonate(z, freq, tau):
    """Same result as amplify._resonate, without the Python loop."""
    r = float(np.exp(-1.0 / tau))
    w = 2.0 * np.pi * freq
    a1, a2 = 2.0 * r * float(np.cos(w)), -r * r
    peak = 1.0 / abs(1.0 - a1 * np.exp(-1j * w) - a2 * np.exp(-2j * w))
    return lfilter([1.0], [1.0, -a1, -a2], z) / peak


amplify._leaky_integral = _leaky_integral
amplify._resonate = _resonate


# ---- 3. trend anomalies ----------------------------------------------------------------------------
def _inject_trend(base_ts, spec, rng, base_meta=None):
    """pointwise.inject_trend without the constant offset after the window."""
    base_ts[spec.start:spec.start + spec.length, spec.node] += np.linspace(
        0.0, spec.params["slope"], spec.length, dtype=base_ts.dtype)
    return base_ts


ANOMALY_REGISTRY["trend"] = _inject_trend
