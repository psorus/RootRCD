"""FlexibleGenerator — orchestrates DAG, base series, and structural equations.

RNG architecture
----------------
A single ``cfg.seed`` deterministically spawns six independent child streams
via ``np.random.SeedSequence.spawn``:

* ``ss_dag``      — family choice, num_nodes default, DAG sampling
* ``ss_base``     — base config defaults, base series sampling
* ``ss_observed`` — observed_fraction default + observed-channel selection
* ``ss_anom``     — anomaly spec sampling + pre-structural anomaly injection
* ``ss_struct``   — structural config defaults + structural pass
* ``ss_causal``   — post-structural causal anomaly injection

Each step uses its own ``np.random.Generator`` derived from one of these
SeedSequences. Consequence: consuming RNG in one step does not affect any
other step — so ``generate(seed=N, anomaly_config=None)`` and
``generate(seed=N, anomaly_config={...})`` produce **bit-identical** outputs
outside the anomaly window for composite recipes (chaotic recipes still suffer
from joblib non-determinism inside ``causaldynamics.solve_random_systems``;
use ``generate_twin`` to bypass that for clean-vs-anom comparisons).

For the WeightedSum structural family, ``initialize_weights/biases/activations``
read from the global torch RNG (not numpy). We re-seed torch from a value
derived from ``ss_struct`` at the start of each finalize call so the structural
pass produces identical weights regardless of whether anomalies were sampled.
"""
import dataclasses
from typing import Any, Dict, Optional, Tuple

import numpy as np

from causaldynamics.utils import set_rng_seed

from flex_gen.anomalies import (
    BASE_LEVEL_BOTH_FAMILIES,
    CAUSAL_KINDS,
    build_labels,
    inject_anomaly,
    inject_causal_anomaly,
    sample_spec,
)
from flex_gen.base.chaotic import ChaoticBaseGenerator
from flex_gen.base.composite import CompositeBaseGenerator
from flex_gen.config import (
    AmplifyConfig,
    ChaoticBaseConfig,
    CompositeBaseConfig,
    FlowConfig,
    GeneratorConfig,
    LayeredDAGConfig,
    PowerLawDAGConfig,
    WeightedSumConfig,
)
from flex_gen.dag.layered import LayeredDAGGenerator
from flex_gen.dag.powerlaw import PowerLawDAGGenerator
from flex_gen.structural.amplify import AmplifyGenerator
from flex_gen.structural.flow import FlowGenerator
from flex_gen.structural.weighted_sum import WeightedSumGenerator
from flex_gen.types import GeneratedDataset

_DAG_FAMILIES = ('layered', 'powerlaw')
_BASE_FAMILIES = ('composite', 'chaotic')
_STRUCT_FAMILIES = ('weighted_sum', 'flow')  # 'random' never picks 'amplify'; request it explicitly

# Order matters: appending a new name is OK, reordering breaks reproducibility.
_SEED_SEQ_NAMES = ('dag', 'base', 'observed', 'anom', 'struct', 'causal')


def _spawn_named_seqs(seed):
    """Return a dict of named SeedSequences spawned from ``seed`` (or None)."""
    parent = np.random.SeedSequence(seed)
    children = parent.spawn(len(_SEED_SEQ_NAMES))
    return dict(zip(_SEED_SEQ_NAMES, children))


def _torch_seed_from(ss: np.random.SeedSequence) -> int:
    """Derive a torch-compatible 32-bit seed deterministically from ``ss``."""
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _default_node_layer(num_nodes: int):
    """Derive a 3-layer node_layer tuple that sums to num_nodes."""
    if num_nodes <= 3:
        return tuple([1] * num_nodes)
    n_mid = max(1, num_nodes // 3)
    n_first = num_nodes - 2 * n_mid
    return (n_first, n_mid, n_mid)


def _make_dag_gen(family, dag_cfg_dict, default_num_nodes, rng):
    """Returns (generator, resolved_cfg_dict)."""
    if family == 'layered':
        merged = dict(dag_cfg_dict)
        if 'node_layer' not in merged:
            if default_num_nodes is not None:
                merged['node_layer'] = _default_node_layer(default_num_nodes)
            else:
                n_layers = int(rng.integers(1, 6))
                merged['node_layer'] = tuple(
                    int(rng.integers(1, 6)) for _ in range(n_layers)
                )
        if 'p_adj' not in merged:
            merged['p_adj'] = float(rng.uniform(0.3, 0.8))
        if 'p_skip' not in merged:
            merged['p_skip'] = float(rng.uniform(0.0, 0.3))
        valid = {f.name for f in dataclasses.fields(LayeredDAGConfig)}
        kwargs = {k: v for k, v in merged.items() if k in valid}
        if 'node_layer' in kwargs and not isinstance(kwargs['node_layer'], tuple):
            kwargs['node_layer'] = tuple(kwargs['node_layer'])
        return LayeredDAGGenerator(LayeredDAGConfig(**kwargs)), kwargs
    elif family == 'powerlaw':
        valid = {f.name for f in dataclasses.fields(PowerLawDAGConfig)}
        merged = {'num_nodes': default_num_nodes}
        merged.update({k: v for k, v in dag_cfg_dict.items() if k in valid})
        if 'redirect_prob' not in dag_cfg_dict:
            merged['redirect_prob'] = float(rng.uniform(0.1, 0.8))
        merged['confounders'] = bool(dag_cfg_dict.get('confounders', False))
        return PowerLawDAGGenerator(PowerLawDAGConfig(**merged)), merged
    raise ValueError(f"Unknown dag_family: {family!r}")


def _make_base_gen(family, base_cfg_dict, rng):
    if family == 'composite':
        valid = {f.name for f in dataclasses.fields(CompositeBaseConfig)}
        kwargs = {k: v for k, v in base_cfg_dict.items() if k in valid}
        return CompositeBaseGenerator(CompositeBaseConfig(**kwargs)), kwargs
    elif family == 'chaotic':
        valid = {f.name for f in dataclasses.fields(ChaoticBaseConfig)}
        kwargs = {k: v for k, v in base_cfg_dict.items() if k in valid}
        if 'noise' not in base_cfg_dict:
            kwargs['noise'] = float(rng.uniform(0.0, 0.05))
        return ChaoticBaseGenerator(ChaoticBaseConfig(**kwargs)), kwargs
    raise ValueError(f"Unknown base_family: {family!r}")


def _make_struct_gen(family, struct_cfg_dict, rng):
    if family == 'weighted_sum':
        valid = {f.name for f in dataclasses.fields(WeightedSumConfig)}
        kwargs = {k: v for k, v in struct_cfg_dict.items() if k in valid}
        if 'activation_names' in kwargs and isinstance(kwargs['activation_names'], list):
            kwargs['activation_names'] = tuple(kwargs['activation_names'])
        if 'p_zero' not in struct_cfg_dict:
            # Was uniform(0.0, 0.3): zeroed W_scalar[root] in ~15% of seeds,
            # producing samples with no downstream propagation. Default to 0;
            # pass an explicit p_zero in structural_config to opt back in.
            kwargs['p_zero'] = 0.0
        return WeightedSumGenerator(WeightedSumConfig(**kwargs)), kwargs
    elif family == 'flow':
        valid = {f.name for f in dataclasses.fields(FlowConfig)}
        kwargs = {k: v for k, v in struct_cfg_dict.items() if k in valid}
        if 'split_noise' not in struct_cfg_dict:
            kwargs['split_noise'] = float(rng.uniform(0.0, 0.2))
        return FlowGenerator(FlowConfig(**kwargs)), kwargs
    elif family == 'amplify':
        valid = {f.name for f in dataclasses.fields(AmplifyConfig)}
        kwargs = {k: (tuple(v) if isinstance(v, list) else v)
                  for k, v in struct_cfg_dict.items() if k in valid}
        return AmplifyGenerator(AmplifyConfig(**kwargs)), kwargs
    raise ValueError(f"Unknown structural_family: {family!r}")


_SEVERITY_EPS = 1e-3


def _attach_severity(ds_anom, ds_clean):
    """Write ``ds_anom.anomaly_severity`` from the anom/clean ``full_series`` diff
    and populate ``severity_mean`` / ``severity_max`` on each spec dict.

    Severity at (t, n) = |anom - clean| / max(std_t(clean_channel), eps).
    Zeroed wherever ``anomaly_labels == 0`` so the tensor is a strict
    per-token weight signal (no leakage from float-rounding outside the
    window).

    Chaotic base produces a 3-D last axis; we collapse it via max over the coord
    axis so the result is always (T, N) — matches ``anomaly_labels`` shape.
    """
    full_anom = ds_anom.full_series
    full_clean = ds_clean.full_series
    diff = np.abs(full_anom - full_clean)
    clean_std = np.nanstd(full_clean, axis=0, keepdims=True)
    denom = np.maximum(clean_std, _SEVERITY_EPS)
    denom = np.where(np.isfinite(denom), denom, _SEVERITY_EPS)
    sev = (diff / denom).astype(np.float32)
    if sev.ndim == 3:
        sev = sev.max(axis=-1)

    labels = ds_anom.anomaly_labels
    if labels is not None:
        sev = np.where(labels != 0, sev, 0.0).astype(np.float32)

    ds_anom.anomaly_severity = sev

    if ds_anom.anomaly_specs is not None:
        for spec in ds_anom.anomaly_specs:
            start = int(spec['start'])
            length = int(spec['length'])
            node = int(spec['node'])
            window = sev[start:start + length, node]
            if window.size == 0:
                continue
            spec['severity_mean'] = float(window.mean())
            spec['severity_max'] = float(window.max())


def _amplify_edge_mods(anomaly_specs, A):
    """Translate edge-level causal specs into AmplifyGenerator edge_mods."""
    mods = []
    for spec in anomaly_specs:
        if spec.kind == 'child_as_cause':
            mods.append({'child': int(spec.node), 'parent': None,
                         'factor': float(spec.params['weight_factor']),
                         'start': int(spec.start), 'length': int(spec.length)})
        elif spec.kind == 'structural_intervention':
            mods.append({'child': int(spec.node), 'parent': int(spec.params['parent']),
                         'factor': 0.0,
                         'start': int(spec.start), 'length': int(spec.length)})
    return mods


def _select_observed(N, num_observed, observed_fraction, rng):
    if num_observed is not None:
        C = min(int(num_observed), N)
    elif observed_fraction is not None:
        C = max(1, int(N * observed_fraction))
    else:
        return np.arange(N)
    return np.sort(rng.choice(N, size=C, replace=False))


class FlexibleGenerator:
    """Flexible synthetic multivariate time-series generator.

    Combines three orthogonal axes:
      - DAG topology  (A1: layered | A2: power-law)
      - Base series   (B1: composite | B2: chaotic)
      - Structural Eq (C1: weighted-sum | C2: flow)

    Methods
    -------
    generate(...)        : produce one dataset (clean or anomaly-injected).
    generate_twin(...)   : produce a paired (clean, anomaly) tuple where the
                           upstream artifacts (DAG, base, observed set,
                           structural weights) are *physically shared* — only
                           the anomaly injection differs. Use this when you
                           need bit-identity outside the anomaly window for
                           clean-vs-anomaly comparisons (works for both
                           composite and chaotic bases).
    """

    # ------------------------------------------------------------------ public

    def generate(
        self,
        config: Optional[GeneratorConfig] = None,
        **kwargs,
    ) -> GeneratedDataset:
        """Generate one synthetic dataset (with or without anomalies).

        ``config.anomaly_config`` (or ``anomaly_config=...`` kwarg) selects the
        clean vs anomaly path.
        """
        cfg = self._resolve_config(config, kwargs)
        seqs = _spawn_named_seqs(cfg.seed)
        upstream = self._build_upstream(cfg, seqs)

        want_severity = (
            cfg.compute_severity
            and cfg.anomaly_config is not None
            and dict(cfg.anomaly_config).get('kind') != 'none'
        )
        if not want_severity:
            ds, _ = self._finalize(cfg, upstream, seqs, cfg.anomaly_config)
            return ds

        # Severity pathway — internal twin so we can diff anom vs clean.
        # Share z-score stats so the diff is zero outside the anomaly window
        # (otherwise the per-node mean/std drift from in-window perturbation
        # produces a tiny non-zero diff everywhere).
        ds_clean, clean_stats = self._finalize(
            cfg, upstream, seqs, anomaly_config=None,
        )
        ds_anom, _ = self._finalize(
            cfg, upstream, seqs, anomaly_config=cfg.anomaly_config,
            shared_zscore_stats=clean_stats,
        )
        _attach_severity(ds_anom, ds_clean)
        return ds_anom

    def generate_twin(
        self,
        config: Optional[GeneratorConfig] = None,
        **kwargs,
    ) -> Tuple[GeneratedDataset, GeneratedDataset]:
        """Produce ``(ds_clean, ds_anom)`` from a single seed, sharing every
        upstream artifact.

        Guarantees:
          * Both datasets have identical ``adjacency_matrix``, ``topo_order``,
            ``root_node_mask``, ``observed_indices``, ``base_meta``,
            ``edge_meta`` (same R / W / b / activations).
          * Their ``full_series`` is bit-identical OUTSIDE the anomaly window
            (works for both composite and chaotic bases).
          * Inside the window: ``ds_clean`` is unperturbed; ``ds_anom`` shows
            the injected anomaly (and propagated descendants).

        Requires a non-trivial ``anomaly_config`` (i.e. the anomaly side must
        actually inject something). Raises if it's missing or ``'none'``.
        """
        cfg = self._resolve_config(config, kwargs)
        if cfg.anomaly_config is None:
            raise ValueError(
                "generate_twin requires anomaly_config to be set "
                "(otherwise both halves of the pair would be identical)."
            )
        if dict(cfg.anomaly_config).get('kind') == 'none':
            raise ValueError(
                "generate_twin requires kind != 'none' "
                "(otherwise the anomaly half would be a no-op)."
            )
        seqs = _spawn_named_seqs(cfg.seed)
        upstream = self._build_upstream(cfg, seqs)
        # Compute clean first and reuse its per-node z-score stats for anom.
        # Without this the anomaly perturbs the node's mean/std, which then
        # shifts the post-normalisation values OUTSIDE the window too — so
        # bit-identity outside the window would fail despite the raw values
        # being identical. Sharing stats fixes that for the twin pair.
        ds_clean, clean_stats = self._finalize(
            cfg, upstream, seqs, anomaly_config=None,
        )
        ds_anom, _ = self._finalize(
            cfg, upstream, seqs, anomaly_config=cfg.anomaly_config,
            shared_zscore_stats=clean_stats,
        )
        return ds_clean, ds_anom

    # ---------------------------------------------------------------- internals

    def _build_upstream(
        self,
        cfg: GeneratorConfig,
        seqs: Dict[str, np.random.SeedSequence],
    ) -> Dict[str, Any]:
        """Compute everything that does NOT depend on anomaly_config:
        DAG, base series, observed-channel selection.
        """
        rng_dag      = np.random.default_rng(seqs['dag'])
        rng_base     = np.random.default_rng(seqs['base'])
        rng_observed = np.random.default_rng(seqs['observed'])

        # Family resolution (deterministic from rng_dag)
        dag_family = (
            cfg.dag_family if cfg.dag_family != 'random'
            else str(rng_dag.choice(_DAG_FAMILIES))
        )
        base_family = (
            cfg.base_family if cfg.base_family != 'random'
            else str(rng_dag.choice(_BASE_FAMILIES))
        )
        structural_family = (
            cfg.structural_family if cfg.structural_family != 'random'
            else str(rng_dag.choice(_STRUCT_FAMILIES))
        )

        # Seed numpy + torch globals deterministically before chaotic base
        # (causaldynamics reads these). Subsequent in-process steps that need
        # torch determinism (weighted_sum init) re-seed torch from ss_struct
        # in _finalize; that's safe because we don't call chaotic-base again.
        set_rng_seed(_torch_seed_from(seqs['base']))

        dag_cfg_dict = dict(cfg.dag_config) if cfg.dag_config else {}
        base_cfg_dict = dict(cfg.base_config) if cfg.base_config else {}

        # Resolved top-level shape config (uses rng_dag for "shape" decisions)
        resolved_num_nodes = cfg.num_nodes
        if resolved_num_nodes is None and 'node_layer' not in dag_cfg_dict:
            resolved_num_nodes = (
                int(rng_dag.integers(5, 21)) if dag_family != 'layered' else None
            )
        elif resolved_num_nodes is None:
            resolved_num_nodes = int(rng_dag.integers(5, 21))

        resolved_observed_fraction = cfg.observed_fraction
        if cfg.num_observed is None and resolved_observed_fraction is None:
            resolved_observed_fraction = float(rng_observed.uniform(0.1, 1.0))

        # DAG
        dag_gen, dag_cfg_dict = _make_dag_gen(
            dag_family, dag_cfg_dict, resolved_num_nodes, rng_dag,
        )
        A, topo_order, root_mask = dag_gen.generate(rng=rng_dag)
        N = A.shape[0]

        # Base series
        base_gen, base_cfg_dict = _make_base_gen(base_family, base_cfg_dict, rng_base)
        mask = root_mask.astype(bool) if cfg.root_only_base else None
        base_ts, base_meta = base_gen.generate_all(N, cfg.seq_len, rng_base, root_mask=mask)

        # Observed channels
        observed_indices = _select_observed(
            N, cfg.num_observed, resolved_observed_fraction, rng_observed,
        )
        observed_mask = np.zeros(N, dtype=bool)
        observed_mask[observed_indices] = True

        return {
            'dag_family': dag_family,
            'base_family': base_family,
            'structural_family': structural_family,
            'dag_cfg_dict': dag_cfg_dict,
            'base_cfg_dict': base_cfg_dict,
            'resolved_num_nodes': resolved_num_nodes,
            'resolved_observed_fraction': resolved_observed_fraction,
            'A': A,
            'topo_order': topo_order,
            'root_mask': root_mask,
            'N': N,
            'base_ts': base_ts,           # caller MUST not mutate; finalize copies
            'base_meta': base_meta,
            'observed_indices': observed_indices,
            'observed_mask': observed_mask,
        }

    def _finalize(
        self,
        cfg: GeneratorConfig,
        upstream: Dict[str, Any],
        seqs: Dict[str, np.random.SeedSequence],
        anomaly_config: Optional[dict],
        shared_zscore_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> Tuple[GeneratedDataset, Tuple[np.ndarray, np.ndarray]]:
        """Apply anomalies + structural pass + z-score to a (private) copy of
        the upstream artifacts, and package as a ``GeneratedDataset``.

        Returns ``(ds, (means, stds))`` where ``means/stds`` are the per-node
        z-score statistics computed from the post-structural ``full_ts``.
        Pass them back via ``shared_zscore_stats`` on a subsequent call to
        force the same affine normalisation on the new dataset (this is how
        ``generate_twin`` keeps clean and anom bit-identical outside the
        anomaly window: per-node mean/std differ in anom because the window
        perturbs the column statistics; sharing clean's stats neutralises
        that confound).

        ``base_ts`` is copied per call so anomaly injection cannot mutate
        the shared upstream.
        """
        rng_anom   = np.random.default_rng(seqs['anom'])
        rng_struct = np.random.default_rng(seqs['struct'])
        rng_causal = np.random.default_rng(seqs['causal'])

        # Re-seed torch globals from ss_struct so weighted_sum's
        # initialize_weights/biases/activations are deterministic across
        # finalize calls (twin produces identical W/b/act for clean and anom).
        set_rng_seed(_torch_seed_from(seqs['struct']))

        N = upstream['N']
        seq_len = cfg.seq_len
        base_family = upstream['base_family']
        structural_family = upstream['structural_family']
        A = upstream['A']
        topo_order = upstream['topo_order']
        root_mask = upstream['root_mask']
        observed_mask = upstream['observed_mask']
        observed_indices = upstream['observed_indices']
        base_meta = upstream['base_meta']

        # Private copy — anomaly injection must not pollute upstream['base_ts']
        base_ts = upstream['base_ts'].copy()

        # Sample anomaly specs and apply pre-structural ones to base_ts
        anomaly_specs = []
        if anomaly_config is not None:
            anomaly_specs = self._sample_and_apply_pre_structural_anomalies(
                base_ts, base_meta, base_family, anomaly_config,
                seq_len, N, root_mask, rng_anom,
                observed_mask=observed_mask, adjacency=A,
                root_only_base=cfg.root_only_base,
            )

        # Structural pass — uses dedicated rng_struct (not perturbed by rng_anom)
        struct_cfg_dict = dict(cfg.structural_config) if cfg.structural_config else {}
        struct_gen, struct_cfg_dict = _make_struct_gen(
            structural_family, struct_cfg_dict, rng_struct,
        )
        # Guard: stateful flow accumulate mode breaks the window-confinement
        # guarantee that pre-structural injection only affects [start, start+L).
        # x[t+1] depends on x[t], so a perturbation at t=k cascades forward
        # forever. Refuse rather than silently mislead.
        if (structural_family == 'flow'
                and getattr(struct_gen.config, 'accumulate', False)
                and any(s.kind not in CAUSAL_KINDS for s in anomaly_specs)):
            raise ValueError(
                "FlowConfig.accumulate=True is incompatible with pre-structural "
                "anomaly injection: x[t+1]=x[t]+... has temporal memory, so a "
                "windowed perturbation contaminates all subsequent timesteps. "
                "Use a causal kind (post-structural) or set accumulate=False."
            )

        apply_kwargs: Dict[str, Any] = {}
        if structural_family == 'amplify':
            # Normalisation constants come from the clean base; edge-level
            # causal kinds are realised inside the structural pass, which
            # propagates them to descendants by construction.
            apply_kwargs['reference_base'] = upstream['base_ts']
            apply_kwargs['edge_mods'] = _amplify_edge_mods(anomaly_specs, A)
        full_ts, edge_meta = struct_gen.apply(base_ts, A, topo_order, rng_struct, **apply_kwargs)

        # Post-structural causal anomalies (mutate full_ts in place; each
        # injector confines its writes to spec.start:spec.start+spec.length)
        override = {}
        for spec in anomaly_specs:
            if spec.kind in CAUSAL_KINDS:
                if structural_family == 'amplify' and spec.kind != 'noise_inflate':
                    continue  # already applied through edge_mods
                inject_causal_anomaly(
                    full_ts, base_ts, spec, A, edge_meta, base_meta, rng_causal,
                )
                override[int(spec.node)] = full_ts[:, int(spec.node)].copy()

        # Optionally push the patched nodes through the structural equations
        # again so their descendants see the anomaly. Fresh rng/torch seeds
        # reproduce the exact same weights / routing / edge parameters.
        if override and (cfg.propagate_causal or structural_family == 'amplify'):
            set_rng_seed(_torch_seed_from(seqs['struct']))
            rng_struct2 = np.random.default_rng(seqs['struct'])
            struct_gen2, _ = _make_struct_gen(
                structural_family, dict(cfg.structural_config or {}), rng_struct2,
            )
            full_ts, _ = struct_gen2.apply(
                base_ts, A, topo_order, rng_struct2, override=override, **apply_kwargs,
            )

        # Per-node z-score with NaN guard. If shared stats are provided
        # (twin pair re-using clean's stats), we apply them as-is rather
        # than re-deriving from this dataset's own (anomaly-perturbed) values.
        if shared_zscore_stats is not None:
            means, stds = shared_zscore_stats
        else:
            if not np.isfinite(full_ts).all():
                tmp = np.where(np.isfinite(full_ts), full_ts, np.nan)
                means = np.nanmean(tmp, axis=0, keepdims=True)
                stds = np.nanstd(tmp, axis=0, keepdims=True)
            else:
                means = full_ts.mean(axis=0, keepdims=True)
                stds = full_ts.std(axis=0, keepdims=True)
            stds = np.where((stds < 1e-6) | ~np.isfinite(stds), 1.0, stds)
            means = np.where(np.isfinite(means), means, 0.0)
        full_ts = np.where(np.isfinite(full_ts), full_ts, np.nan)
        full_ts = (full_ts - means) / stds
        full_ts = np.where(np.isfinite(full_ts), full_ts, 0.0).astype(np.float32)

        observed_series = full_ts[:, observed_indices]

        resolved_config: Dict[str, Any] = {
            'dag_family': str(upstream['dag_family']),
            'base_family': str(upstream['base_family']),
            'structural_family': str(upstream['structural_family']),
            'num_nodes': N,
            'seq_len': seq_len,
            'seed': cfg.seed,
            'num_observed': cfg.num_observed,
            'observed_fraction': upstream['resolved_observed_fraction'],
            'dag_config': upstream['dag_cfg_dict'],
            'base_config': upstream['base_cfg_dict'],
            'structural_config': struct_cfg_dict,
            'root_only_base': cfg.root_only_base,
            'anomaly_config': anomaly_config,
        }

        if anomaly_specs:
            anomaly_labels = build_labels(seq_len, N, A, anomaly_specs)
            specs_serialised = [s.to_dict() for s in anomaly_specs]
        else:
            anomaly_labels = None
            specs_serialised = None

        ds = GeneratedDataset(
            full_series=full_ts,
            observed_series=observed_series,
            adjacency_matrix=A,
            root_node_mask=root_mask,
            topo_order=topo_order,
            observed_indices=observed_indices,
            config=resolved_config,
            base_meta=base_meta,
            edge_meta=edge_meta,
            anomaly_labels=anomaly_labels,
            anomaly_specs=specs_serialised,
        )
        return ds, (means, stds)

    @staticmethod
    def _sample_and_apply_pre_structural_anomalies(
        base_ts, base_meta, base_family, anomaly_cfg, seq_len, num_nodes,
        root_mask, rng, observed_mask=None, adjacency=None,
        root_only_base=False,
    ):
        """Sample anomaly specs and inject the pre-structural (base-level) ones
        into ``base_ts`` in place. Causal-kind specs are returned unchanged for
        the caller to apply post-structural; the spec list contains both kinds.
        """
        cfg = dict(anomaly_cfg)
        kind_spec = cfg.get('kind', 'random')
        if kind_spec == 'none':
            return []

        count = int(cfg.get('count', 1))
        if count <= 0:
            return []

        target = cfg.get('target', 'random')
        length_frac = cfg.get('length_frac', None)
        user_params = {k: v for k, v in cfg.items()
                       if k not in ('kind', 'target', 'count', 'length_frac')}

        if base_family == 'chaotic':
            candidate_kinds = tuple(CAUSAL_KINDS) + tuple(BASE_LEVEL_BOTH_FAMILIES)
        else:
            candidate_kinds = None

        if root_only_base:
            nodes_with_base = root_mask.astype(bool)
        else:
            nodes_with_base = np.ones(num_nodes, dtype=bool)

        specs = []
        for _ in range(count):
            spec = sample_spec(
                rng=rng, seq_len=seq_len, num_nodes=num_nodes,
                root_mask=root_mask.astype(bool), kind=kind_spec,
                target=target, length_frac=length_frac,
                user_params=user_params or None,
                observed_mask=observed_mask,
                adjacency=adjacency,
                candidate_kinds=candidate_kinds,
                nodes_with_base=nodes_with_base,
                base_meta=base_meta,
                base_family=base_family,
            )
            if spec.kind in CAUSAL_KINDS:
                specs.append(spec)
                continue

            if base_family != 'composite' and spec.kind not in BASE_LEVEL_BOTH_FAMILIES:
                raise NotImplementedError(
                    f"Anomaly kind {spec.kind!r} requires composite base "
                    f"(got base_family={base_family!r}). Use a causal kind "
                    f"({CAUSAL_KINDS}) or {BASE_LEVEL_BOTH_FAMILIES} for "
                    f"chaotic base."
                )
            inject_anomaly(base_ts, spec, rng, base_meta=base_meta)
            specs.append(spec)
        return specs

    @staticmethod
    def _resolve_config(
        config: Optional[GeneratorConfig],
        kwargs: dict,
    ) -> GeneratorConfig:
        if config is None:
            valid = {f.name for f in dataclasses.fields(GeneratorConfig)}
            filtered = {k: v for k, v in kwargs.items() if k in valid}
            return GeneratorConfig(**filtered)
        if not kwargs:
            return config
        cfg_dict = dataclasses.asdict(config)
        valid = {f.name for f in dataclasses.fields(GeneratorConfig)}
        cfg_dict.update({k: v for k, v in kwargs.items() if k in valid})
        return GeneratorConfig(**cfg_dict)
