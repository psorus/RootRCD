"""The training mixture of the four priors and the anomaly sampling rules shared by the SCM priors.

    sample_one(rng, seq_len, max_channels, source=None, cfg=PriorConfig())
        -> x (F, L) float32, y (F, L) int64 (0 normal / 1 root cause / 2 descendant), channel mask (F,), metadata
    generate(rng, n, seq_len, max_channels, ...) -> stacked tensors + list of metadata

All sources:
  * 2..75 channels (uniform, capped by max_channels), 20% of the samples without anomaly
  * descendant labels: every channel downstream of the root cause whose series changes because of the anomaly,
    from the first to the last tick (from the onset on) where |anomalous - clean| > 0.3 clean-channel stds
TimeRCD source (40%): the official TimeRCD generator plus channel labels (timercd.py); one anomaly per anomalous
  sample, its own kinds, lengths, lags (always on) and endogenous / exogenous split.
SCM sources (60%, scm.py):
  * 0 / 1 / 2 anomalies with 20 / 70 / 10%, placed independently (they can overlap)
  * length: 50% 1..8 ticks (uniform), 50% log-uniform 9 .. 0.2 * seq_len
  * lag: 50% of the anomalies propagate instantaneously; otherwise every edge adds 0..7 ticks (TimeRCD's rule),
    accumulated along the path; the root is never delayed
  * an anomaly must move its root channel by >= 1 channel std at some tick of its window, else it is redrawn
    (up to 20 times; then the whole sample is redrawn)
  * Amplifying: an anomaly whose root is the most significant channel is kept with probability 0.2
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from flex_gen.anomalies.labels import _descendants
from flex_gen.generator import _spawn_named_seqs

from . import chaotic_bank, timercd
from .scm import (EFFECT_TAIL_FRAC, EFFECT_TAIL_MIN, GENERATOR, SOURCES, scalar, scalarize_full_series,
                  source_config)
from .severity import channel_significance, pointwise_severity, root_dominance

DATA_MIX = {"legacy": 0.30, "butterfly": 0.20, "chaotic": 0.10, "timercd": 0.40}
SOURCE_NAMES = list(DATA_MIX)
_SOURCE_P = np.array([DATA_MIX[n] for n in SOURCE_NAMES], dtype=float)
PAPER_NAMES = {"timercd": "TimeRCD", "legacy": "Composite", "butterfly": "Amplifying", "chaotic": "Chaotic"}
MIN_CHANNELS = 2
MAX_CHANNELS = 75
P_CLEAN = 0.2
EDGE_LAG = timercd.tmg.MAX_LAG_ABSOLUTE    # TimeRCD: randint(0, 8) -> 0..7 ticks per edge
SHORT_LEN = (1, 8)                         # ticks, inclusive
LONG_LEN_MIN = 9
ANOM_FRAC_MAX = 0.2                        # TimeRCD's longest kinds reach ~0.2 * seq_len
MIN_ROOT_SEVERITY = 1.0                    # channel stds, max over the window of |anomalous - clean| on the root
EFFECT_TAU = timercd.EFFECT_TAU            # 0.3
MAX_EVENT_ATTEMPTS = 20
MAX_SAMPLE_ATTEMPTS = 20


@dataclass(frozen=True)
class PriorConfig:
    """Settings of the SCM anomaly sampling; the defaults are the ones RootRCD is trained with.
    The ablations change single fields (p_short 1 / 0, lag_prob 0, n_anomalies_p {0: 0.2, 1: 0.8})."""
    n_anomalies_p: dict = field(default_factory=lambda: {0: P_CLEAN, 1: 0.7, 2: 0.1})
    p_short: float = 0.5
    lag_prob: float = 0.5

    def summary(self) -> dict:
        return dict(asdict(self), data_mix=DATA_MIX, channels=(MIN_CHANNELS, MAX_CHANNELS),
                    edge_lag=f"0..{EDGE_LAG - 1}", short_len=SHORT_LEN, long_len=f"{LONG_LEN_MIN}..{ANOM_FRAC_MAX}*L",
                    min_root_severity=MIN_ROOT_SEVERITY, effect_tau=EFFECT_TAU, timercd_anomaly_ratio=1 - P_CLEAN)


DEFAULT = PriorConfig()
seed_worker = chaotic_bank.seed            # one seed per data worker (the bank window generator is per process)
ensure_chaotic_bank = chaotic_bank.ensure_bank
load_chaotic_bank = chaotic_bank.load_bank


def draw_n_anomalies(rng: np.random.Generator, cfg: PriorConfig) -> int:
    return int(rng.choice(list(cfg.n_anomalies_p), p=list(cfg.n_anomalies_p.values())))


def _draw_lags(rng, lagged, root, desc, topo_order, A):
    """{descendant: delay}: per edge 0..EDGE_LAG-1, summed along the path (longest over the parents)."""
    lags = {root: 0}
    for node in (int(n) for n in topo_order):
        if node not in desc:
            continue
        parents = [int(p) for p in np.where(A[:, node] > 0)[0] if int(p) in lags]
        if not lagged:
            lags[node] = 0
        else:
            lags[node] = max(lags[p] + int(rng.integers(0, EDGE_LAG)) for p in parents) if parents else 0
    del lags[root]
    return lags


def _draw_length(rng, seq_len, cfg):
    """(steps, short?)"""
    if rng.random() < cfg.p_short:
        return int(rng.integers(SHORT_LEN[0], SHORT_LEN[1] + 1)), True
    hi = max(LONG_LEN_MIN + 1, ANOM_FRAC_MAX * seq_len)
    return int(round(math.exp(rng.uniform(math.log(LONG_LEN_MIN), math.log(hi))))), False


def _draw_event(gcfg, upstream, seqs, clean, stats, src, prior, seq_len, n_ch, rng, cfg):
    """One anomaly on the given DAG / base / structural weights; None if no draw was accepted."""
    xc = scalar(clean.full_series)
    kinds = src.kinds[prior]
    for attempt in range(MAX_EVENT_ATTEMPTS):
        steps, short = _draw_length(rng, seq_len, cfg)
        kind = kinds[int(rng.integers(len(kinds)))]
        acfg = source_config(src, 0, seq_len, n_ch, prior, kind, steps / seq_len).anomaly_config
        s = dict(seqs,
                 anom=np.random.SeedSequence(int(rng.integers(2**63))),
                 causal=np.random.SeedSequence(int(rng.integers(2**63))))
        try:
            anom, _ = GENERATOR._finalize(gcfg, upstream, s, acfg, shared_zscore_stats=stats)
            chaotic_bank.check_finite(anom.full_series)
        except (ValueError, RuntimeError, FloatingPointError):
            continue

        spec = anom.anomaly_specs[0]
        root, start, length = int(spec["node"]), int(spec["start"]), int(spec["length"])
        desc = _descendants(upstream["A"], root)
        xa = scalar(anom.full_series)
        sev = pointwise_severity(xc, xa)
        if sev[start:start + length, root].max() < MIN_ROOT_SEVERITY:
            continue
        if src.root_top_accept < 1.0 and desc:
            tail = max(EFFECT_TAIL_MIN, int(round(EFFECT_TAIL_FRAC * length)))
            sig = channel_significance(xc, xa, slice(start, min(seq_len, start + length + tail)))
            dom = root_dominance(sig["global"], root, sorted(desc))
            last = attempt == MAX_EVENT_ATTEMPTS - 1
            if dom["root_top"] == 1.0 and not last and rng.random() >= src.root_top_accept:
                continue

        spans = {}   # descendant labels: first .. last tick from the onset on with severity > EFFECT_TAU
        for d in desc:
            moved = np.flatnonzero(sev[start:, d] > EFFECT_TAU)
            if moved.size:
                spans[d] = (start + int(moved[0]), start + int(moved[-1]) + 1)
        lagged = bool(rng.random() < cfg.lag_prob)
        lags = _draw_lags(rng, lagged, root, desc, upstream["topo_order"], upstream["A"])
        return dict(delta=anom.full_series - clean.full_series, root=root, start=start, length=length,
                    kind=spec["kind"], lagged=lagged, lags=lags, spans=spans, short=short)
    return None


def _sample_scm(rng, seq_len, max_channels, source, n_events, cfg):
    src = SOURCES[source]
    prior = src.priors[int(rng.integers(len(src.priors)))]
    n_ch = int(rng.integers(MIN_CHANNELS, min(MAX_CHANNELS, max_channels) + 1))

    gcfg = source_config(src, int(rng.integers(0, 2**31 - 1)), seq_len, n_ch, prior, None, 0.1)
    seqs = _spawn_named_seqs(gcfg.seed)
    upstream = GENERATOR._build_upstream(gcfg, seqs)
    clean, stats = GENERATOR._finalize(gcfg, upstream, seqs, None)
    chaotic_bank.check_finite(clean.full_series)

    events = []
    for _ in range(n_events):
        e = _draw_event(gcfg, upstream, seqs, clean, stats, src, prior, seq_len, n_ch, rng, cfg)
        if e is None:      # no visible anomaly on this DAG / base: redraw the sample (keeps the 20/70/10 split)
            raise RuntimeError(f"{source}: anomaly {len(events) + 1}/{n_events} not accepted")
        events.append(e)

    total = clean.full_series.copy()
    labels = np.zeros((seq_len, n_ch), dtype=np.int64)
    for e in events:
        total += e["delta"]
        for d, lag in e["lags"].items():
            if lag > 0:
                total[:, d] -= e["delta"][:, d]
                total[lag:, d] += e["delta"][:seq_len - lag, d]
        for d, (first, end) in e["spans"].items():
            lag = e["lags"][d]
            labels[first + lag:end + lag, d] = 2                             # slicing clips at seq_len
    for e in events:
        labels[e["start"]:e["start"] + e["length"], e["root"]] = 1

    x_all = scalarize_full_series(total).T   # (N, T)
    perm = rng.permutation(n_ch)
    inv = np.argsort(perm)
    x = np.zeros((max_channels, seq_len), dtype=np.float32)
    y = np.zeros((max_channels, seq_len), dtype=np.int64)
    cm = np.zeros(max_channels, dtype=bool)
    x[:n_ch] = x_all[perm]
    y[:n_ch] = labels.T[perm]
    cm[:n_ch] = True
    meta = dict(
        source=source, prior="_".join(prior), n_channels=n_ch, n_requested=n_events,
        events=[dict(root=int(inv[e["root"]]), start=e["start"], length=e["length"], kind=e["kind"],
                     lagged=e["lagged"], short=e["short"],
                     max_lag=max([e["lags"][d] for d in e["spans"]], default=0), n_visible=len(e["spans"]))
                for e in events],
    )
    return x, y, cm, meta


def _sample_timercd(rng, seq_len, max_channels):
    anomalous = bool(rng.random() >= P_CLEAN)          # their anomaly_sample_ratio = 0.8
    x, y, cm, meta = timercd.sample_one(rng, seq_len, max_channels, anomalous=anomalous,
                                        min_channels=MIN_CHANNELS, max_nodes=MAX_CHANNELS)
    meta["n_requested"] = int(anomalous)
    for e in meta["events"]:
        e["short"] = e["length"] <= SHORT_LEN[1]
    del meta["timercd_labels"]
    return x, y, cm, meta


def sample_one(rng: np.random.Generator, seq_len: int, max_channels: int, source: str | None = None,
               mix: dict | None = None, cfg: PriorConfig = DEFAULT):
    """One sample: x, y (F, L) padded to max_channels, channel mask (F,), metadata.
    source=None: drawn from mix (default DATA_MIX), e.g. mix={"timercd": 1.0} for a single-prior model."""
    if source is None:
        if mix is None:
            source = SOURCE_NAMES[int(rng.choice(len(SOURCE_NAMES), p=_SOURCE_P))]
        else:
            names = list(mix)
            p = np.array([mix[n] for n in names], dtype=float)
            source = names[int(rng.choice(len(names), p=p / p.sum()))]
    if source == "timercd":
        return _sample_timercd(rng, seq_len, max_channels)
    return _sample_scm(rng, seq_len, max_channels, source, draw_n_anomalies(rng, cfg), cfg)


def generate(rng: np.random.Generator, n: int, seq_len: int, max_channels: int, source: str | None = None,
             mix: dict | None = None, cfg: PriorConfig = DEFAULT):
    """n samples of one length: x, y (B, F, L), channel mask (B, F) as tensors, list of metadata."""
    xs, ys, cms, metas = [], [], [], []
    while len(xs) < n:
        for attempt in range(MAX_SAMPLE_ATTEMPTS):
            try:
                x, y, cm, meta = sample_one(rng, seq_len, max_channels, source, mix, cfg)
            except (ValueError, RuntimeError, FloatingPointError, IndexError) as exc:
                print(f"generator retry: {type(exc).__name__}: {exc}", flush=True)
                continue
            if np.isfinite(x).all():
                break
        else:
            raise RuntimeError(f"no usable sample after {MAX_SAMPLE_ATTEMPTS} attempts")
        xs.append(x), ys.append(y), cms.append(cm), metas.append(meta)
    return (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)),
            torch.from_numpy(np.stack(cms)), metas)
