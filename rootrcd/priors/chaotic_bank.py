"""Bank of pre-integrated chaotic trajectories for the Chaotic prior.

Integrating one fresh dysts system per channel costs ~2 s per sample, so BANK_PER_SYSTEM long trajectories per
3-D chaotic system are integrated once (LSODA, rtol = atol = 1e-6) and every channel takes a random window of a
random one. The bases do not depend on the sample (random system, random initial-condition scaling, no noise),
and windows of a long trajectory are the same attractor at the same resolution.

The bank is a ~240 MB .npz; build it once with `python scripts/make_chaotic_bank.py` (or ensure_bank()).
Location: $ROOTRCD_CHAOTIC_BANK, default <repo>/data/chaotic_bank.npz.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch

import rootrcd
import causaldynamics.systems as cd_systems
from dysts import flows as dysts_flows

BANK_PATH = Path(os.environ.get("ROOTRCD_CHAOTIC_BANK", rootrcd.REPO_ROOT / "data" / "chaotic_bank.npz"))
BANK_LEN = 16384            # >= max sequence length + burn-in, with room for many windows
BANK_PER_SYSTEM = 12
MAX_ABS_VALUE = 1e12        # float32 norm / std of a series must not overflow
SOLVER_KWARGS = dict(method="LSODA", rtol=1e-6, atol=1e-6)
# RabinovichFabrikant does not finish under LSODA for some initial conditions (>15 s for one node,
# vs median 0.08 s for the other 103 systems): left out.
EXCLUDED_SYSTEMS = ("RabinovichFabrikant",)

_original_solve_single_system = cd_systems.solve_single_system
_original_system_names = cd_systems.get_3d_chaotic_system_names
_bank = None                       # (trajectories (S, K, BANK_LEN, 3) float32, valid (S, K) bool), per process
_rng = np.random.default_rng()     # reseed per data worker with seed()


def seed(value: int) -> None:
    """Seed the generator that picks bank windows (call once per data worker / per benchmark)."""
    global _rng
    _rng = np.random.default_rng(value)


def solve_single_system(model, num_timesteps, make_trajectory_kwargs):
    """causaldynamics' solve_single_system with LSODA instead of dysts' default Radau (~300x faster)."""
    return _original_solve_single_system(model, num_timesteps, {**SOLVER_KWARGS, **make_trajectory_kwargs})


def usable_system_names():
    return [s for s in _original_system_names() if s not in EXCLUDED_SYSTEMS]


def _entry(job):
    name, seed_value = job
    np.random.seed(seed_value)   # solve_single_system scales the initial condition with the global numpy RNG
    warnings.filterwarnings("ignore")
    sol = solve_single_system(getattr(dysts_flows, name)(), BANK_LEN, {})
    if sol is None or np.shape(sol) != (BANK_LEN, 3):
        return None
    sol = np.asarray(sol, dtype=np.float64)
    if not np.isfinite(sol).all() or np.abs(sol).max() > MAX_ABS_VALUE:
        return None
    return sol.astype(np.float32)


def ensure_bank(workers: int | None = None) -> None:
    """Build BANK_PATH if it does not exist (call from the main process before any chaotic sample)."""
    if BANK_PATH.exists():
        return
    names = usable_system_names()
    jobs = [(n, 1000 * s + k) for s, n in enumerate(names) for k in range(BANK_PER_SYSTEM)]
    workers = workers or max(1, len(os.sched_getaffinity(0)))
    print(f"Building chaotic trajectory bank {BANK_PATH} "
          f"({len(names)} systems x {BANK_PER_SYSTEM} x {BANK_LEN} steps, {workers} processes)...", flush=True)
    t0 = time.time()
    traj = np.zeros((len(names), BANK_PER_SYSTEM, BANK_LEN, 3), dtype=np.float32)
    valid = np.zeros((len(names), BANK_PER_SYSTEM), dtype=bool)
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, sol in enumerate(pool.imap(_entry, jobs, chunksize=1)):
            if sol is not None:
                traj[i // BANK_PER_SYSTEM, i % BANK_PER_SYSTEM] = sol
                valid[i // BANK_PER_SYSTEM, i % BANK_PER_SYSTEM] = True
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                print(f"\r  {i + 1}/{len(jobs)} trajectories ({time.time() - t0:.0f} s)", end="", flush=True)
    print(f"\n  {int(valid.sum())}/{valid.size} usable, {int(valid.any(1).sum())}/{len(names)} systems", flush=True)
    BANK_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = BANK_PATH.with_suffix(".tmp.npz")
    np.savez(tmp, traj=traj, valid=valid, names=np.array(names))
    tmp.replace(BANK_PATH)


def load_bank():
    """The bank arrays (loaded once per process; load before forking data workers so they share the memory)."""
    global _bank
    if _bank is None:
        if not BANK_PATH.exists():
            raise FileNotFoundError(f"{BANK_PATH} missing: run scripts/make_chaotic_bank.py first")
        with np.load(BANK_PATH) as f:
            _bank = (f["traj"], f["valid"])
    return _bank


def solve_random_systems(num_timesteps, num_systems, make_trajectory_kwargs={}, original=None, **kwargs):
    """Drop-in for causaldynamics' solve_random_systems: windows of banked trajectories."""
    if make_trajectory_kwargs or num_timesteps > BANK_LEN or kwargs.get("return_system_names"):
        return original(num_timesteps, num_systems, make_trajectory_kwargs, **kwargs)
    traj, valid = load_bank()
    systems = np.flatnonzero(valid.any(1))
    out = np.empty((num_timesteps, num_systems, 3), dtype=np.float32)
    for i in range(num_systems):
        s = _rng.choice(systems)
        k = _rng.choice(np.flatnonzero(valid[s]))
        t = _rng.integers(0, BANK_LEN - num_timesteps + 1)
        out[:, i] = traj[s, k, t:t + num_timesteps]
    return torch.from_numpy(out)


def check_finite(*series) -> None:
    """Chaotic samples occasionally blow up in the structural pass; ValueError makes the caller redraw."""
    for s in series:
        s = np.asarray(s)
        if not np.isfinite(s).all() or np.abs(s).max() > MAX_ABS_VALUE:
            raise ValueError("non-finite or exploding generated series")
