"""C3: Amplifying ("butterfly") structural equations.

Why this exists
---------------
With weighted_sum / flow, a perturbation delta on a parent reaches the child as
roughly f'(x) * w * delta, while the child's normal variability is roughly
E|f'(x)| * |w| * std(parent) PLUS the variance of its own base and of every
other parent. After the per-channel z-score the anomaly is therefore almost
never larger in the child than in the parent: a monotone activation scales the
normal signal and the perturbation alike, and every additional input only adds
to the denominator. Making f superlinear does not change that; it mostly makes
the normal series spiky.

A child becomes MORE anomalous than its cause only when its gain is
state-dependent: small in the parent's normal operating range and large
outside it (tipping point), when it accumulates deviations that normally
cancel (integrator), or when it is selectively sensitive to a frequency the
parent normally lacks (resonator). That is what this family implements:

    x_i(t) = base_i(t) + sum_{p in pa(i)} g_ip * phi_ip(z_p)(t)

with z_p the parent standardised by its CLEAN statistics and phi_ip one of
tipping / integrator / resonator / linear (see ``AmplifyConfig``).

Clean statistics: the generator passes the unperturbed base series as
``reference_base``; a clean pass computes every normalisation constant, then
the actual pass reuses them. Without that, an anomaly would shift its own
thresholds.
"""
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from flex_gen.config import AmplifyConfig
from flex_gen.structural.base import StructuralEquationGenerator

_EPS = 1e-6


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _leaky_integral(z, tau):
    """h_t = a h_{t-1} + (1-a) z_t, started at z_0."""
    a = float(np.exp(-1.0 / tau))
    h = np.empty_like(z)
    acc = z[0]
    for t in range(len(z)):
        acc = a * acc + (1.0 - a) * z[t]
        h[t] = acc
    return h


def _tip_input(e, z):
    return np.abs(z) if e['sign'] == 0.0 else e['sign'] * z


def _resonate(z, freq, tau):
    """y_t = 2 r cos(w) y_{t-1} - r^2 y_{t-2} + z_t (damped oscillator),
    scaled by its peak gain: a unit sinusoid at ``freq`` gives a unit output."""
    r = float(np.exp(-1.0 / tau))
    w = 2.0 * np.pi * freq
    a1, a2 = 2.0 * r * float(np.cos(w)), -r * r
    peak = 1.0 / abs(1.0 - a1 * np.exp(-1j * w) - a2 * np.exp(-2j * w))
    y = np.zeros_like(z)
    y1 = y2 = 0.0
    for t in range(len(z)):
        y0 = a1 * y1 + a2 * y2 + z[t]
        y[t] = y0
        y2, y1 = y1, y0
    return y / peak


class AmplifyGenerator(StructuralEquationGenerator):

    def __init__(self, config: AmplifyConfig = AmplifyConfig()):
        self.config = config

    def _sample_edges(self, A, topo_order, rng):
        cfg = self.config
        probs = np.asarray(cfg.edge_probs, dtype=float)
        probs = probs / probs.sum()
        edges = {}
        for child in topo_order:
            parents = np.where(A[:, child] > 0)[0]
            if len(parents):
                edges[('base_scale', int(child))] = _loguniform(rng, *cfg.base_scale)
            for p in parents:
                kind = str(rng.choice(cfg.edge_kinds, p=probs))
                e = {'kind': kind}
                if kind == 'tipping':
                    e['gain'] = _loguniform(rng, *cfg.tip_gain)
                    # 0 = two-sided: any large deviation from normal triggers
                    e['sign'] = float(rng.choice([-1.0, 0.0, 1.0]))
                    e['q'] = float(rng.uniform(*cfg.tip_quantile))
                elif kind == 'integrator':
                    e['gain'] = _loguniform(rng, *cfg.int_gain) * float(rng.choice([-1.0, 1.0]))
                    e['tau'] = _loguniform(rng, *cfg.int_tau)
                elif kind == 'resonator':
                    e['gain'] = _loguniform(rng, *cfg.res_gain) * float(rng.choice([-1.0, 1.0]))
                    e['freq'] = _loguniform(rng, *cfg.res_freq)
                    e['tau'] = _loguniform(rng, *cfg.res_tau)
                elif kind == 'linear':
                    e['gain'] = float(rng.uniform(*cfg.lin_gain)) * float(rng.choice([-1.0, 1.0]))
                else:
                    raise ValueError(f"unknown amplify edge kind {kind!r}")
                edges[(int(p), int(child))] = e
        return edges

    @staticmethod
    def _edge_raw(e, z):
        """Un-normalised edge response to the standardised parent z."""
        if e['kind'] == 'tipping':
            return np.maximum(_tip_input(e, z) - e['theta'], 0.0)
        if e['kind'] == 'integrator':
            return _leaky_integral(z, e['tau'])
        if e['kind'] == 'resonator':
            return _resonate(z, e['freq'], e['tau'])
        return z

    def _propagate(self, base_ts, A, topo_order, edges, stats, calibrate,
                   override=None, edge_mods=None):
        full = base_ts.astype(np.float64).copy()
        for node in topo_order:
            parents = np.where(A[:, node] > 0)[0]
            if len(parents):
                if calibrate:
                    stats['base_std'][node] = max(float(base_ts[:, node].std()), 1e-3)
                scale = stats['base_std'][node]
                total = np.zeros(full.shape[0])
                for p in parents:
                    p = int(p)
                    e = edges[(p, node)]
                    if calibrate and p not in stats['mu']:
                        stats['mu'][p] = float(full[:, p].mean())
                        stats['sd'][p] = max(float(full[:, p].std()), _EPS)
                    z = (full[:, p] - stats['mu'][p]) / stats['sd'][p]
                    if calibrate and e['kind'] == 'tipping':
                        e['theta'] = float(np.quantile(_tip_input(e, z), e['q']))
                    raw = self._edge_raw(e, z)
                    if calibrate:
                        # Centre only; never rescale by the response's own
                        # std: a quiet edge must stay quiet in normal operation,
                        # otherwise every normal parent dilutes the anomalous one.
                        e['r_mu'] = float(raw.mean()) if e['kind'] != 'tipping' else 0.0
                    resp = e['gain'] * (raw - e['r_mu'])
                    for m in edge_mods or ():
                        if m['child'] == node and m['parent'] in (None, p):
                            w = slice(m['start'], m['start'] + m['length'])
                            resp[w] = resp[w] * m['factor']
                    total += resp
                full[:, node] = edges[('base_scale', node)] * base_ts[:, node] + scale * total
            if override is not None and node in override:
                full[:, node] = override[node]
        return full

    def apply(
        self,
        base_ts: np.ndarray,
        A: np.ndarray,
        topo_order: List[int],
        rng: np.random.Generator,
        reference_base: Optional[np.ndarray] = None,
        override: Optional[Dict[int, np.ndarray]] = None,
        edge_mods: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """``override``: {node: series} replaces a node's value (descendants
        are recomputed from it). ``edge_mods``: list of {child, parent|None,
        factor, start, length} multiplying edge responses inside a window
        (child_as_cause / structural_intervention)."""
        if base_ts.ndim != 2:
            raise NotImplementedError("amplify structural family supports 2-D (composite) bases only")
        edges = self._sample_edges(A, topo_order, rng)
        stats = {'mu': {}, 'sd': {}, 'base_std': {}}
        ref = base_ts if reference_base is None else reference_base
        full_clean = self._propagate(ref, A, topo_order, edges, stats, calibrate=True)
        if reference_base is None and override is None and not edge_mods:
            full = full_clean
        else:
            full = self._propagate(base_ts, A, topo_order, edges, stats, calibrate=False,
                                   override=override, edge_mods=edge_mods)
        meta = {
            'amplify_edges': {f"{p}->{c}": dict(e) for (p, c), e in edges.items()
                              if p != 'base_scale'},
            'base_scale': {c: s for (p, c), s in edges.items() if p == 'base_scale'},
        }
        return full.astype(np.float32), meta
