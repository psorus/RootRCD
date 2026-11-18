"""RootRCD: a time-series foundation model for zero-shot anomaly detection and root-cause localization.

    rootrcd.priors     synthetic training data (four priors: TimeRCD, Composite, Amplifying, Chaotic)
    rootrcd.model      the network (TimeRCD encoder with a 3-class head per channel and time step)
    rootrcd.inference  loading a checkpoint and scoring a (T, C) series
    rootrcd.metrics    root-cause metrics (CH@k, CellH@k)

Third-party code we depend on is vendored, unmodified, in rootrcd/_vendor (see _vendor/README.md); all
deviations from it are applied at runtime in rootrcd/priors/hooks.py.
"""
import os
import sys
from pathlib import Path

_VENDOR = Path(__file__).resolve().parent / "_vendor"
for _p in (_VENDOR, _VENDOR / "datasets_rcd" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("CHATTS_CONFIG_PATH", str(_VENDOR / "datasets_rcd" / "config" / "synthetic.json"))

REPO_ROOT = Path(__file__).resolve().parent.parent
