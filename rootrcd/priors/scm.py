"""The three SCM priors (Composite, Amplifying, Chaotic), built on the flex_gen generator.

Each prior is a pool of scenarios (DAG family, base family, structural family, anomaly kind) plus four
generator settings. Internal source names (also used in checkpoints, benchmarks and result files):

    legacy     = Composite SCM   composite bases, weighted-sum / flow equations, 52 scenarios
    butterfly  = Amplifying SCM  composite bases, amplifying equations (tipping / integrator / resonator /
                                 linear edges, 1/4 each), 26 scenarios
    chaotic    = Chaotic SCM     chaotic bases, weighted-sum / flow equations, 16 scenarios
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

import rootrcd  # noqa: F401  (vendored packages on sys.path)
from flex_gen import FlexibleGenerator, GeneratorConfig

from . import hooks  # noqa: F401  (patches flex_gen / causaldynamics before the generator is used)

GENERATOR = FlexibleGenerator()

COMPOSITE_PRIORS = (                                 # (DAG, base, structural equations)
    ("layered", "composite", "flow"),
    ("layered", "composite", "weighted_sum"),
    ("powerlaw", "composite", "weighted_sum"),
    ("powerlaw", "composite", "flow"),
)
AMPLIFY_PRIORS = (
    ("layered", "composite", "amplify"),
    ("powerlaw", "composite", "amplify"),
)
CHAOTIC_PRIORS = tuple((dag, "chaotic", structural)
                       for dag in ("layered", "powerlaw") for structural in ("weighted_sum", "flow"))

COMPOSITE_ONLY_ANOMALIES = ("amplitude", "extremum", "mean", "platform", "trend", "variance",
                            "frequency", "pattern", "pattern_shift")
BOTH_BASE_ANOMALIES = ("generating_function_change", "child_as_cause", "structural_intervention", "noise_inflate")
ALL_ANOMALIES = COMPOSITE_ONLY_ANOMALIES + BOTH_BASE_ANOMALIES
CAUSAL_REQUIRING_NONROOT = {"child_as_cause", "structural_intervention"}

CHAOTIC_NOISE = 0.0          # no Langevin noise on chaotic bases (it needs a far slower stochastic integrator)
EFFECT_TAIL_FRAC = 1.0       # root dominance is measured on the window plus max(16, 1.0 * length) ticks,
EFFECT_TAIL_MIN = 16         # because integrator / resonator effects linger after the window


@dataclass(frozen=True)
class SCMSource:
    priors: list                 # [(dag, base, structural)], in sampling order
    kinds: dict                  # prior -> anomaly kinds, in sampling order
    root_target: str             # "root": DAG sources only; "nonleaf": any node with >= 1 child
    propagate_causal: bool = True
    amplify_config: str = ""     # JSON overrides for flex_gen.config.AmplifyConfig
    root_top_accept: float = 1.0  # keep an anomaly whose root is the most significant channel with this probability


def _source(priors, kinds_for, **settings) -> SCMSource:
    return SCMSource(priors=list(priors), kinds={p: list(kinds_for(p)) for p in priors}, **settings)


SOURCES = {
    "legacy": _source(COMPOSITE_PRIORS, lambda p: ALL_ANOMALIES, root_target="root"),
    "butterfly": _source(
        AMPLIFY_PRIORS, lambda p: ALL_ANOMALIES, root_target="nonleaf",
        amplify_config=json.dumps({"tip_quantile": [1.0, 1.0], "edge_probs": [0.25, 0.25, 0.25, 0.25]}),
        root_top_accept=0.2),
    "chaotic": _source(CHAOTIC_PRIORS, lambda p: BOTH_BASE_ANOMALIES, root_target="root"),
}
assert sum(map(len, SOURCES["legacy"].kinds.values())) == 52
assert sum(map(len, SOURCES["butterfly"].kinds.values())) == 26
assert sum(map(len, SOURCES["chaotic"].kinds.values())) == 16


def make_config(*, seed: int, seq_len: int, num_channels: int, prior: tuple[str, str, str],
                anomaly_kind: str | None, length_frac: float, root_target: str = "root",
                propagate_causal: bool = False, amplify_config: str = "") -> GeneratorConfig:
    dag, base, structural = prior
    dag_config: dict[str, Any] = {"p_adj": 0.45, "p_skip": 0.08} if dag == "layered" else {}
    base_config = {"burnin_steps": 50} if base == "chaotic" else {}
    if structural == "weighted_sum":
        structural_config = {"p_zero": 0.0}
    elif structural == "flow":
        structural_config = {"accumulate": False, "clamp_nonneg": True}
    else:
        structural_config = json.loads(amplify_config) if amplify_config else {}
    if anomaly_kind is None:
        anomaly_config = {"kind": "none"}
    else:
        if root_target == "root":
            target = "random" if anomaly_kind in CAUSAL_REQUIRING_NONROOT else "root"
        else:
            target = root_target
        anomaly_config = {"kind": anomaly_kind, "target": target, "count": 1, "length_frac": length_frac}
    cfg = GeneratorConfig(
        dag_family=dag, base_family=base, structural_family=structural,
        num_nodes=num_channels, num_observed=num_channels, seq_len=seq_len, seed=seed,
        dag_config=dag_config, base_config=base_config, structural_config=structural_config,
        anomaly_config=anomaly_config, compute_severity=False, propagate_causal=propagate_causal,
    )
    if base == "chaotic":
        cfg.base_config.setdefault("noise", CHAOTIC_NOISE)
    return cfg


def source_config(source: SCMSource, seed, seq_len, n_ch, prior, kind, length_frac) -> GeneratorConfig:
    return make_config(seed=seed, seq_len=seq_len, num_channels=n_ch, prior=prior, anomaly_kind=kind,
                       length_frac=length_frac, root_target=source.root_target,
                       propagate_causal=source.propagate_causal, amplify_config=source.amplify_config)


def scalar(series: np.ndarray) -> np.ndarray:
    """Chaotic nodes are (T, N, 3) states; the model sees their norm."""
    return np.linalg.norm(series, axis=-1) if series.ndim == 3 else series


def scalarize_full_series(full_series: np.ndarray) -> np.ndarray:
    """(T, C) float32; chaotic nodes: norm of the state, z-scored per channel."""
    values = np.asarray(full_series, dtype=np.float32)
    if values.ndim == 2:
        return values
    if values.ndim != 3:
        raise ValueError(f"expected full_series with 2 or 3 dimensions, got {values.shape}")
    s = np.linalg.norm(values, axis=-1)
    std = s.std(axis=0, keepdims=True)
    return ((s - s.mean(axis=0, keepdims=True)) / np.where(std < 1e-6, 1.0, std)).astype(np.float32)
