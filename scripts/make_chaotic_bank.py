#!/usr/bin/env python3
"""Precompute the bank of chaotic trajectories the Chaotic prior draws its base signals from (once, ~minutes).

    python scripts/make_chaotic_bank.py [--workers 8]     -> data/chaotic_bank.npz (or $ROOTRCD_CHAOTIC_BANK)

train.py and make_benchmark.py build it automatically if it is missing.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootrcd.priors import chaotic_bank  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    chaotic_bank.ensure_bank(ap.parse_args().workers)
    print(chaotic_bank.BANK_PATH)
