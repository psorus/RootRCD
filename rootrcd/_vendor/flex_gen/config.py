import dataclasses
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


@dataclass(frozen=True)
class LayeredDAGConfig:
    """Config for the layered (feedforward) DAG generator."""
    node_layer: Tuple[int, ...] = (4, 6, 4)
    p_adj: float = 0.5    # edge probability between adjacent layers
    p_skip: float = 0.1   # edge probability between non-adjacent layers


@dataclass(frozen=True)
class PowerLawDAGConfig:
    """Config for the GNR / power-law scale-free DAG generator."""
    num_nodes: int = 10
    redirect_prob: float = 0.5   # higher = more hub nodes
    confounders: bool = False


@dataclass(frozen=True)
class CompositeBaseConfig:
    """Config for the composite (seasonality + trend + volatility) base generator.

    ``seasonality`` / ``trend`` / ``volatility`` default to ``'random'``:
    each node independently draws one option from the respective set.
    Fix a value (e.g. ``'sine'``) to apply it uniformly across nodes.
    """
    seasonality: str = 'random'     # 'sine', 'square', 'triangle', 'none', 'random'
    trend: str = 'random'           # 'linear', 'quadratic', 'none', 'random'
    volatility: str = 'random'      # 'gaussian', 'increasing', 'garch', 'random'
    rms_low: float = 0.15
    rms_high: float = 0.80


@dataclass(frozen=True)
class ChaoticBaseConfig:
    """Config for the chaotic (dysts) base series generator.

    The chaotic base always emits the full 3-D ODE trajectory per node;
    structural equations propagate each coordinate independently. The old
    scalar-readout options (``dimension`` / ``projection``) are retained
    in commented form below in case they need to be reinstated.
    """
    system_name: str = 'random'     # any dysts system name, or 'random' to sample
    burnin_steps: int = 200
    noise: float = 0.0
    # --- removed 2026-04-21: scalar readout options (kept for reference) ---
    # dimension: Optional[int] = None   # 0, 1, 2, or None = random per node
    # projection: Optional[Any] = None  # (a, b, c) tuple, or 'random', or None


@dataclass(frozen=True)
class WeightedSumConfig:
    """Config for the weighted-sum structural equation."""
    activation_names: Optional[Tuple[str, ...]] = None  # None = all available
    p_zero: float = 0.0    # sparsity: probability of zeroing a weight
    standardize: bool = False


@dataclass(frozen=True)
class FlowConfig:
    """Config for the flow / conservation structural equation."""
    accumulate: bool = False     # True = time-stepping mass balance, False = single-pass
    split_noise: float = 0.0     # jitter added to routing fractions before normalising
    clamp_nonneg: bool = True    # clamp inventory >= 0 at each step


@dataclass(frozen=True)
class AmplifyConfig:
    """Config for the amplifying ("butterfly") structural equation.

    Each edge p -> i gets one mechanism from ``edge_kinds`` (drawn with
    ``edge_probs``):

    * ``tipping``    : g * relu(s * z_p - theta), s in {-1, +1}, or
                       g * relu(|z_p| - theta) (two-sided). theta is a high quantile of the
                       CLEAN parent, so the edge is (almost) silent in normal
                       operation and reacts strongly once the parent leaves its
                       normal range (missed rent -> eviction).
    * ``integrator`` : g * centred leaky integral of z_p (time constant tau,
                       DC gain 1). Fast normal fluctuations average out, sustained
                       small deviations accumulate (2 dollars every day).
    * ``resonator``  : g * output of a lightly damped 2nd-order filter driven
                       by z_p, tuned to frequency f_res (unit peak gain). Quiet as
                       long as the parent has little energy near f_res, rings
                       when an anomaly puts energy there (frequency / pattern
                       change, spikes, noise bursts).
    * ``linear``     : g * z_p, a weak ordinary coupling.

    Gains are in units of the child's own base std. All statistics (z-score of
    the parent, thresholds, integrator normalisation) come from the clean
    series, so an anomaly cannot rescale its own propagation.
    """
    edge_kinds: Tuple[str, ...] = ('tipping', 'integrator', 'resonator', 'linear')
    edge_probs: Tuple[float, ...] = (0.60, 0.15, 0.20, 0.05)
    tip_gain: Tuple[float, float] = (3.0, 30.0)         # log-uniform
    tip_quantile: Tuple[float, float] = (0.95, 0.995)
    int_gain: Tuple[float, float] = (1.0, 10.0)         # log-uniform
    int_tau: Tuple[float, float] = (10.0, 150.0)        # log-uniform, ticks
    res_gain: Tuple[float, float] = (1.0, 10.0)         # log-uniform
    res_freq: Tuple[float, float] = (0.01, 0.2)         # log-uniform, cycles/tick
    res_tau: Tuple[float, float] = (10.0, 100.0)        # log-uniform, decay ticks
    lin_gain: Tuple[float, float] = (0.1, 0.5)          # uniform, random sign
    # Multiplier of a non-source node's own base series (log-uniform). Small
    # values = the node is mostly driven by its parents: little normal
    # variance to hide a propagated effect, and an anomaly injected into its
    # own base is diluted by those inputs.
    base_scale: Tuple[float, float] = (0.1, 1.0)


@dataclass(frozen=True)
class GeneratorConfig:
    """Top-level configuration for FlexibleGenerator.

    Values left as ``None`` (or omitted) are randomised per run using the
    provided seed.  Randomised defaults:

    * ``num_nodes``           — uniform int in ``[5, 20]``
    * ``observed_fraction``   — uniform float in ``[0.1, 1.0]`` (only when
      both ``num_observed`` and ``observed_fraction`` are omitted)

    Set any field explicitly to pin it.
    """
    dag_family: str = 'random'          # 'layered', 'powerlaw', 'random'
    base_family: str = 'random'         # 'composite', 'chaotic', 'random'
    structural_family: str = 'random'   # 'weighted_sum', 'flow', 'amplify', 'random'
    num_nodes: Optional[int] = None     # None → random in [5, 20]
    seq_len: int = 1000
    num_observed: Optional[int] = None
    observed_fraction: Optional[float] = None  # None + num_observed None → random [0.1, 1.0]
    seed: Optional[int] = None
    dag_config: Optional[dict] = None
    base_config: Optional[dict] = None
    structural_config: Optional[dict] = None
    root_only_base: bool = False   # True → base series applied to root nodes only
    # When True AND a non-trivial anomaly_config is present, generate() runs an
    # internal clean twin (same seeds, no anomaly), shares z-score stats with the
    # anomaly run, and populates ds.anomaly_severity = |full_anom - full_clean| /
    # max(std_t(full_clean_channel), eps). Roughly doubles generate() cost when enabled.
    compute_severity: bool = False
    # When True, post-structural causal anomalies (child_as_cause,
    # structural_intervention, noise_inflate) are re-propagated to the
    # descendants of the patched node. Default False keeps the legacy behaviour
    # where those kinds never reach descendants (although they are labelled 2).
    propagate_causal: bool = False
    anomaly_config: Optional[dict] = None
    """Anomaly injection (composite base only, v1). Keys (all optional,
    sampled when missing):
      * ``kind``        — one of 'amplitude', 'extremum', 'mean', 'platform',
                          'trend', 'variance', 'frequency', 'pattern',
                          'pattern_shift', 'random', 'none'
      * ``target``      — 'random' (default), 'root', or int node index
      * ``count``       — int >= 0, default 1
      * ``length_frac`` — float in (0, 1], window length as fraction of seq_len
      * kind-specific params: ``factor``, ``spike``, ``shift``, ``value``,
                              ``slope``, ``level``/``sigma``, ``freq_scale``,
                              ``new_kind``, ``phase_shift``
    """

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'GeneratorConfig':
        return cls(**d)
