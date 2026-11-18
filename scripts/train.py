#!/usr/bin/env python3
"""
Pretraining RootRCD on the synthetic prior mixture (rootrcd.priors).

Every step draws a fresh batch: sequence length log-uniform in [100, --max-seq-len], channels 2..75 (fewer for
long sequences, --token-budget), 30/20/10/40 % Composite / Amplifying / Chaotic / TimeRCD prior. Loss =
reconstruction of 15 % masked patches (MSE) + class-weighted cross-entropy over normal / root cause / descendant
(weights min(50, sqrt(n_max / n_c)) from the validation labels). Validation: a fixed cached set from the default
prior mixture; the best checkpoint is the one with the lowest validation loss.

    # paper model (4 GPUs, 100 epochs x 1000 steps, batch 64)
    torchrun --standalone --nproc_per_node=4 scripts/train.py --preset large --epochs 100
    # smoke test (CPU)
    python scripts/train.py --preset tiny --epochs 1 --steps-per-epoch 2 --val-steps 2 --max-seq-len 256 \
        --global-batch 2 --workers 0 --no-wandb --ckpt-dir /tmp/rootrcd_smoke

Ablations (paper, Sec. 5):
    --train-sources legacy               only one prior (legacy = Composite, butterfly = Amplifying, chaotic, timercd)
    --train-sources legacy,chaotic,timercd   leave one out (mix weights renormalised)
    --p-short 1 | 0   only short (1-8 ticks) | only long anomalies;   --lag-prob 0   no delays
    --n-anomalies 0:0.2,1:0.8   at most one anomaly;   --recon-weight 0   no reconstruction loss
    --unweighted-ce   class weights 1
The prior flags change the training data only; validation always uses the default mixture.

Runs inside a SLURM job: saves a resume checkpoint every --save-every-min minutes and before the job's time
limit (exit status in <ckpt-dir>/rootrcd_<tag>.status: "running" = resubmit, "done" = finished).
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import random
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

# Reduces allocator fragmentation with variable sequence lengths (must be set before CUDA init).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

try:
    import wandb
except ImportError:  # W&B is optional
    wandb = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rootrcd.model import PRESETS, RootRCDModel, attention_selftest, make_config  # noqa: E402




def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="large")
    p.add_argument("--tag", default=None, help="checkpoint name tag (default: <preset>_L<max-seq-len>)")
    p.add_argument("--max-seq-len", type=int, default=5000)
    p.add_argument("--token-budget", type=int, default=0,
                   help="max channels*patches per sample; 0 = no cap (75 channels at max length)")
    p.add_argument("--global-batch", type=int, default=64, help="samples per optimizer step, all GPUs")
    p.add_argument("--lr", type=float, default=None, help="default: preset lr")
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    p.add_argument("--min-lr-ratio", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=120, help="length of the cosine schedule and of the run")
    p.add_argument("--slurm-margin-min", type=float, default=10.0,
                   help="stop this many minutes before the SLURM time limit")
    p.add_argument("--steps-per-epoch", type=int, default=1000)
    p.add_argument("--val-steps", type=int, default=128)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--early-stop-after", type=float, default=0.6,
                   help="early stopping only after this fraction of --epochs")
    p.add_argument("--time-aligned-rope", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grad-clip", type=float, default=1.0, help="0 disables")
    p.add_argument("--amp", choices=["bf16", "fp16", "off"], default="bf16")
    p.add_argument("--act-ckpt", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--attn", choices=["flash", "naive"], default="flash")
    p.add_argument("--workers", type=int, default=3, help="data workers per GPU")
    p.add_argument("--save-every-min", type=float, default=20.0)
    p.add_argument("--last-dir", default=None, help="directory of the resume checkpoint (default: --ckpt-dir)")
    p.add_argument("--ckpt-dir", default="checkpoints",
                   help="directory of the best checkpoints, status file and validation cache")
    p.add_argument("--train-sources", default="",
                   help="ablation: train only on these prior sources (comma separated, weighted as in "
                        "priors.DATA_MIX); validation always uses the full mix. Default: full mix")
    p.add_argument("--init-from", default=None, help="load model weights only (fresh optimizer)")
    p.add_argument("--resume", choices=["auto", "never"], default="auto")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--recon-weight", type=float, default=1.0, help="0 = no reconstruction loss (ablation)")
    p.add_argument("--unweighted-ce", action="store_true", help="class weights 1 (ablation)")
    p.add_argument("--p-short", type=float, default=None, help="P(anomaly is 1-8 ticks long), default 0.5")
    p.add_argument("--lag-prob", type=float, default=None, help="P(anomaly propagates with delays), default 0.5")
    p.add_argument("--n-anomalies", default=None, help='P(number of anomalies), e.g. "0:0.2,1:0.8"; '
                                                       'default "0:0.2,1:0.7,2:0.1"')
    return p.parse_args()


ARGS = parse_args()

# The vendored generators parse sys.argv at import time; hide our flags from them.
_argv, sys.argv = sys.argv, sys.argv[:1]
from rootrcd import priors  # noqa: E402
from rootrcd.priors import chaotic_bank  # noqa: E402
sys.argv = _argv


def _train_priors() -> priors.PriorConfig:
    """The prior settings for the training data (validation always uses priors.DEFAULT)."""
    kw = {}
    if ARGS.p_short is not None:
        kw["p_short"] = ARGS.p_short
    if ARGS.lag_prob is not None:
        kw["lag_prob"] = ARGS.lag_prob
    if ARGS.n_anomalies:
        kw["n_anomalies_p"] = {int(k): float(v) for k, v in (t.split(":") for t in ARGS.n_anomalies.split(","))}
    return priors.PriorConfig(**kw)


TRAIN_PRIORS = _train_priors()

JOB_START = time.time()


# ============================================================================
# Distributed
# ============================================================================

RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
DISTRIBUTED = WORLD > 1
IS_MAIN = RANK == 0
DEVICE = torch.device(f"cuda:{LOCAL_RANK}" if torch.cuda.is_available() else "cpu")


def host_rss_gb() -> float:
    """RSS of the whole torchrun process tree (all ranks + data workers), in GB."""
    try:
        import psutil
        root = psutil.Process(os.getppid())
        procs = [root] + root.children(recursive=True)
        return sum(p.memory_info().rss for p in procs) / 2**30
    except Exception:
        return float("nan")


def log(*a, **k):
    if IS_MAIN:
        k.setdefault("flush", True)
        try:
            print(*a, **k)
        except OSError:     # the log file is on the same quota as the checkpoints
            pass


def barrier():
    if DISTRIBUTED:
        dist.barrier()


def all_reduce(t, op=None):
    if DISTRIBUTED:
        dist.all_reduce(t, op=op or dist.ReduceOp.SUM)
    return t


STOP_SIGNUM = 0  # 0 = no signal received


def _on_signal(signum, _frame):
    global STOP_SIGNUM
    STOP_SIGNUM = signum
    print(f"[rank {RANK}] got signal {signum}: will save and exit after this step", flush=True)


def _parse_slurm_time(s: str):
    """'[D-]HH:MM:SS', 'MM:SS', ... -> seconds; None for UNLIMITED / unparsable."""
    s = s.strip()
    if not s or s.upper() in ("UNLIMITED", "NOT_SET", "INVALID"):
        return None
    try:
        days = 0
        if "-" in s:
            d, s = s.split("-", 1)
            days = int(d)
        parts = [int(v) for v in s.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        h, m, sec = parts[-3:]
        return days * 86400 + h * 3600 + m * 60 + sec
    except ValueError:
        return None


def slurm_seconds_left():
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%L"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    return _parse_slurm_time(out.splitlines()[0]) if out.strip() else None


# ============================================================================
# Configuration
# ============================================================================

PRESET = PRESETS[ARGS.preset]
config = make_config(PRESET["d_model"], PRESET["num_layers"], PRESET["num_heads"], d_proj=256, patch_size=16)

config.learning_rate = ARGS.lr if ARGS.lr is not None else PRESET["lr"]
config.weight_decay = 1e-5
config.num_epochs = ARGS.epochs
config.batch_size = ARGS.global_batch
config.enable_ts_train = True
config.seed = 72

if config.batch_size % WORLD:
    raise ValueError(f"--global-batch {config.batch_size} must be divisible by {WORLD} GPUs")
LOCAL_BATCH = config.batch_size // WORLD

# --- data -------------------------------------------------------------------
USE_RANDOM_SEQ_LEN = True
SEQ_LEN = 256                      # used when USE_RANDOM_SEQ_LEN is False
MIN_SEQ_LEN = 100
MAX_SEQ_LEN = ARGS.max_seq_len
MAX_CHANNELS = 75                  # what gen_ds pads to
MIN_CHANNELS = 2                   # priors MIN_CHANNELS (the channel cap never goes below this)
PATCH = config.ts_config.patch_size
# max channels*patches per sample; longer sequences get fewer channels instead of more compute.
TOKEN_BUDGET = ARGS.token_budget or MAX_CHANNELS * math.ceil(MAX_SEQ_LEN / PATCH)
CHUNK_TOKENS = 1 << 17             # data workers produce chunks of about this many tokens
NUM_WORKERS = ARGS.workers

GEN_TRAIN_SEED = config.seed + 200_000
GEN_VAL_SEED = config.seed + 50_000

# --- training ---------------------------------------------------------------
STEPS_PER_EPOCH = ARGS.steps_per_epoch
MASK_RATIO = 0.15
NUM_CLASSES = 3
# Class imbalance: ~98% of tokens are normal, root/descendant anomalies are
# ~0.6% / ~1.3%. Weights are estimated from the validation labels as
# (freq_max / freq_c) ** CLASS_WEIGHT_POWER (0.5 = sqrt-inverse).
CLASS_WEIGHT_POWER = 0.5
CLASS_WEIGHT_MAX = 50.0
EARLY_STOPPING_PATIENCE = ARGS.patience
GRAD_CLIP_NORM = ARGS.grad_clip or None
USE_AMP = DEVICE.type == "cuda" and ARGS.amp != "off"
AMP_DTYPE = torch.bfloat16 if ARGS.amp == "bf16" else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16
ATTN_IMPL = ARGS.attn
ACT_CKPT = ARGS.act_ckpt == "on"   # "auto" is decided by autotune_memory()
MICRO_TOKENS = TOKEN_BUDGET        # tokens per micro-batch; set by autotune_memory()
MEMORY_HEADROOM = 0.80             # use at most this fraction of the GPU in the probe
MIN_LR = config.learning_rate * ARGS.min_lr_ratio
STOP_AT = float("inf")             # wall-clock time at which this job saves and exits (set in main)

# --- multichannel options (both default to the paper / released code) ------
TIME_ALIGNED_ROPE = ARGS.time_aligned_rope
MASK_PER_CHANNEL = False

# --- validation -------------------------------------------------------------
VAL_STEPS = ARGS.val_steps         # number of cached validation batches (sharded over GPUs)
VAL_BATCH_SIZE = 8                 # max samples per validation batch
VAL_TOKENS = 1 << 16               # max tokens per validation batch (fixed: part of the cache)
VAL_MASK_SEED = 12345

# --- checkpoints ------------------------------------------------------------
CHECKPOINT_DIR = Path(ARGS.ckpt_dir)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_MIX = ({s_: priors.DATA_MIX[s_] for s_ in ARGS.train_sources.split(",")} if ARGS.train_sources else None)
TAG = ARGS.tag or f"{ARGS.preset}_L{MAX_SEQ_LEN}"
BEST_CHECKPOINT = CHECKPOINT_DIR / f"rootrcd_{TAG}_best.pt"
BEST_AD_CHECKPOINT = CHECKPOINT_DIR / f"rootrcd_{TAG}_bestad.pt"
BEST_RCA_CHECKPOINT = CHECKPOINT_DIR / f"rootrcd_{TAG}_bestrca.pt"
LAST_DIR = Path(ARGS.last_dir) if ARGS.last_dir else CHECKPOINT_DIR
LAST_DIR.mkdir(parents=True, exist_ok=True)
LAST_CHECKPOINT = LAST_DIR / f"rootrcd_{TAG}_last.pt"
STATUS_FILE = CHECKPOINT_DIR / f"rootrcd_{TAG}.status"
VALIDATION_CACHE_DIR = CHECKPOINT_DIR / f"validation_cache_L{MAX_SEQ_LEN}_T{TOKEN_BUDGET}_n{VAL_STEPS}"

NORM_EPS = 1e-4


def write_status(s: str) -> None:
    if IS_MAIN:
        tmp = STATUS_FILE.with_name(STATUS_FILE.name + ".tmp")
        tmp.write_text(s + "\n")
        os.replace(tmp, STATUS_FILE)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(config.seed)


def arch_signature() -> dict:
    t = config.ts_config
    return dict(d_model=t.d_model, d_proj=t.d_proj, patch_size=t.patch_size,
                num_layers=t.num_layers, num_heads=t.num_heads, num_classes=NUM_CLASSES,
                time_aligned_rope=TIME_ALIGNED_ROPE)


# ============================================================================
# Data
# ============================================================================

def choose_seq_len(rng: np.random.Generator) -> int:
    """Log-uniform sequence length in [MIN_SEQ_LEN, MAX_SEQ_LEN]."""
    if not USE_RANDOM_SEQ_LEN:
        return SEQ_LEN
    v = rng.uniform(math.log(MIN_SEQ_LEN), math.log(MAX_SEQ_LEN))
    return max(MIN_SEQ_LEN, min(MAX_SEQ_LEN, int(round(math.exp(v)))))


def channel_cap(seq_len: int) -> int:
    P = math.ceil(seq_len / PATCH)
    return max(MIN_CHANNELS, min(MAX_CHANNELS, TOKEN_BUDGET // P))


def samples_for(seq_len: int, tokens: int, cap: int) -> int:
    """How many samples of this length (at the channel cap) fit into `tokens`."""
    n_tok = channel_cap(seq_len) * math.ceil(seq_len / PATCH)
    return max(1, min(cap, tokens // n_tok))


def prepare_batch(x, y, channel_mask):
    """
    Generator layout (B,F,L) -> model layout (B,L,F), on the CPU.

    * trims padded channels (they are a prefix, so we cut at the largest real
      channel count in the batch),
    * standardises every real channel of every sample over time (this is also
      what the released inference code does per series),
    * zeroes padded channels.
    """
    x = torch.as_tensor(x).float()
    y = torch.as_tensor(y).long()
    cm = torch.as_tensor(channel_mask).bool()

    if x.ndim != 3:
        raise ValueError(f"x must be (B,F,L), got {tuple(x.shape)}")
    if x.shape[1] > MAX_CHANNELS:
        raise ValueError(f"Expected at most {MAX_CHANNELS} channels, got {x.shape[1]}")

    n_ch = int(cm.any(dim=0).nonzero().max()) + 1
    x, y, cm = x[:, :n_ch], y[:, :n_ch], cm[:, :n_ch]

    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    x = (x - mean) / (std + NORM_EPS)
    x = x * cm[:, :, None]

    return x.transpose(1, 2).contiguous(), y.transpose(1, 2).contiguous(), cm


class SyntheticStream(IterableDataset):
    """Endless stream of same-length chunks; every (rank, worker) has its own generator."""

    def __init__(self, base_seed: int) -> None:
        self.base_seed = base_seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        seed = self.base_seed + 104_729 * (info.id if info is not None else 0)
        torch.set_num_threads(1)
        gen_rng = np.random.default_rng(seed)
        seq_rng = np.random.default_rng(seed + 1)
        priors.seed_worker(seed + 2)
        while True:
            seq_len = choose_seq_len(seq_rng)
            n = samples_for(seq_len, CHUNK_TOKENS, LOCAL_BATCH)
            x, y, cm, _meta = priors.generate(gen_rng, n, seq_len, channel_cap(seq_len), mix=TRAIN_MIX, cfg=TRAIN_PRIORS)
            yield prepare_batch(x, y, cm) + (seq_len,)


class MicroFeeder:
    """Cuts worker chunks into micro-batches of at most MICRO_TOKENS tokens; keeps leftovers."""

    def __init__(self, loader: DataLoader) -> None:
        self.it = iter(loader)
        self.buf = deque()

    def take(self, max_samples: int):
        if not self.buf:
            self.buf.append(next(self.it))
        x, y, cm, seq_len = self.buf.popleft()
        n_tok = x.shape[2] * math.ceil(seq_len / PATCH)
        k = max(1, min(max_samples, x.shape[0], MICRO_TOKENS // n_tok))
        if k < x.shape[0]:
            self.buf.appendleft((x[k:], y[k:], cm[k:], seq_len))
        dev = lambda t: t[:k].to(DEVICE, non_blocking=True)  # noqa: E731
        return dev(x), dev(y), dev(cm), seq_len


def make_loader(base_seed: int) -> DataLoader:
    kw = dict(batch_size=None, num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda")
    if NUM_WORKERS > 0:
        kw.update(prefetch_factor=4, persistent_workers=True, multiprocessing_context="fork")
    return DataLoader(SyntheticStream(base_seed), **kw)


# ============================================================================
# Masking
# ============================================================================

def make_masks(x, patch_size, ratio, per_channel, generator=None):
    """
    Patch masking.

    Returns
        masked_x : (B, L, F)  masked timesteps zeroed
        ts_mask  : (B, L, F)  bool, True = masked timestep
        patch_m  : (B, F, P)  bool, True = masked patch token
    """
    B, L, F_ = x.shape
    P = math.ceil(L / patch_size)
    n = int(P * ratio)  # as in the released code: no forced minimum of 1

    if n == 0:
        patch_m = torch.zeros(B, F_, P, dtype=torch.bool, device=x.device)
    else:
        shape = (B, F_ if per_channel else 1, P)
        r = torch.rand(shape, device=x.device, generator=generator)
        idx = r.topk(n, dim=-1).indices
        patch_m = torch.zeros(shape, dtype=torch.bool, device=x.device)
        patch_m = patch_m.scatter_(-1, idx, True).expand(B, F_, P)

    ts_mask = patch_m.repeat_interleave(patch_size, dim=-1)[..., :L].transpose(1, 2)
    return x.masked_fill(ts_mask, 0.0), ts_mask, patch_m


# ============================================================================
# Fixed validation set
# ============================================================================

class FixedValidationSet:
    """Raw batches cached on disk; masks are re-created from fixed seeds. Sharded over ranks."""

    def __init__(self, num_batches: int, batch_size: int, cache_dir: Path) -> None:
        self.num_batches = num_batches
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.meta_path = cache_dir / "metadata.pt"
        self.paths = [cache_dir / f"batch_{i:05d}.pt" for i in range(num_batches)]

        if IS_MAIN:
            cache_dir.mkdir(parents=True, exist_ok=True)
            if self._valid():
                print(f"Using existing fixed validation cache: {cache_dir}")
            else:
                self._generate()
        barrier()

    def _signature(self) -> dict:
        return dict(
            num_batches=self.num_batches, batch_size=self.batch_size,
            min_seq_len=MIN_SEQ_LEN, max_seq_len=MAX_SEQ_LEN,
            use_random_seq_len=USE_RANDOM_SEQ_LEN, seq_len=SEQ_LEN,
            num_classes=NUM_CLASSES, gen_seed=GEN_VAL_SEED, mask_seed=VAL_MASK_SEED,
            max_channels=MAX_CHANNELS, token_budget=TOKEN_BUDGET, val_tokens=VAL_TOKENS,
            data=priors.DEFAULT.summary(),
        )

    def _valid(self) -> bool:
        if not self.meta_path.exists() or not all(p.exists() for p in self.paths):
            return False
        try:
            return torch.load(self.meta_path, map_location="cpu") == self._signature()
        except Exception:
            return False

    def _generate(self) -> None:
        print(f"\nGenerating fixed validation set ({self.num_batches} batches)...")
        for p in self.paths:
            p.unlink(missing_ok=True)

        seq_rng = np.random.default_rng(config.seed + 100_000)
        gen_rng = np.random.default_rng(GEN_VAL_SEED)
        priors.seed_worker(GEN_VAL_SEED + 2)

        for i in range(self.num_batches):
            seq_len = choose_seq_len(seq_rng)
            mb = samples_for(seq_len, VAL_TOKENS, self.batch_size)
            x, y, cm, meta = priors.generate(gen_rng, mb, seq_len, channel_cap(seq_len))
            torch.save(
                dict(
                    x=torch.as_tensor(x).float().cpu(),
                    y=torch.as_tensor(y).long().cpu(),
                    channel_mask=torch.as_tensor(cm).bool().cpu(),
                    seq_len=seq_len,
                    mask_seed=VAL_MASK_SEED + i,
                    meta=meta,
                ),
                self.paths[i],
            )
            if i == 0 or (i + 1) % 10 == 0 or i + 1 == self.num_batches:
                print(f"\r  generated {i + 1:03d}/{self.num_batches:03d} | seq_len={seq_len:5d}",
                      end="", flush=True)
        print()
        torch.save(self._signature(), self.meta_path)

    def __len__(self):
        return self.num_batches

    def class_counts(self) -> torch.Tensor:
        """Token counts per class over real channels of the cached validation labels."""
        counts = torch.zeros(NUM_CLASSES, dtype=torch.long)
        for path in self.paths:
            b = torch.load(path, map_location="cpu", weights_only=False)
            y, cm = b["y"].long(), b["channel_mask"].bool()
            valid = cm[:, :, None].expand_as(y) & (y >= 0) & (y < NUM_CLASSES)
            counts += torch.bincount(y[valid], minlength=NUM_CLASSES)
        return counts

    def iter_batches(self):
        """This rank's shard."""
        for path in self.paths[RANK::WORLD]:
            b = torch.load(path, map_location="cpu", weights_only=False)
            x, y, cm = (t.to(DEVICE) for t in prepare_batch(b["x"], b["y"], b["channel_mask"]))
            g = torch.Generator(device=DEVICE)
            g.manual_seed(int(b["mask_seed"]))
            yield (x, y, cm) + make_masks(
                x, config.ts_config.patch_size, MASK_RATIO, MASK_PER_CHANNEL, g
            ) + (b["meta"],)


# ============================================================================
# Gradient sync
# ============================================================================

class FlatGrads:
    """All gradients are views into one fp32 buffer -> one all-reduce per optimizer step."""

    def __init__(self, params) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.flat = torch.zeros(sum(p.numel() for p in self.params), device=DEVICE)
        self.views, off = [], 0
        for p in self.params:
            self.views.append(self.flat[off:off + p.numel()].view_as(p))
            off += p.numel()
        self.relink()

    def relink(self) -> None:
        # backward accumulates in place into existing .grad; re-point anything that was replaced
        for p, v in zip(self.params, self.views):
            if p.grad is None:
                p.grad = v
            elif p.grad.data_ptr() != v.data_ptr():
                v.copy_(p.grad)
                p.grad = v

    def zero(self) -> None:
        self.flat.zero_()
        self.relink()

    def sync(self) -> None:
        self.relink()
        if DISTRIBUTED:
            dist.all_reduce(self.flat)
            self.flat.div_(WORLD)


# ============================================================================
# LR schedule
# ============================================================================

def total_steps() -> int:
    return config.num_epochs * STEPS_PER_EPOCH


def fresh_schedule() -> dict:
    """Linear warmup from 0 to lr, cosine to MIN_LR at the last step."""
    return dict(step0=0, peak_lr=config.learning_rate, min_lr=MIN_LR, warmup=ARGS.warmup_steps,
                total=total_steps())


def lr_at(step: int, sched: dict) -> float:
    """Cosine from peak_lr at step0 to min_lr at `total`, under a linear warmup."""
    if ARGS.schedule == "constant":
        return config.learning_rate * min(1.0, (step + 1) / max(1, ARGS.warmup_steps))
    p = min(1.0, (step - sched["step0"]) / max(1, sched["total"] - sched["step0"]))
    lr = sched["min_lr"] + (sched["peak_lr"] - sched["min_lr"]) * 0.5 * (1 + math.cos(math.pi * p))
    return lr * min(1.0, (step - sched["step0"] + 1) / sched["warmup"]) if sched["warmup"] else lr


# ============================================================================
# Train / validate
# ============================================================================

def autocast():
    return torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=USE_AMP)


def train_step(model, optimizer, scaler, feeder, grads, lr):
    """
    One OPTIMIZER step over config.batch_size samples (LOCAL_BATCH per rank), gathered in
    token-budgeted micro-batches. Each micro-loss is weighted by its share of the local
    samples; averaging the gradients over ranks gives the mean over the global batch.
    """
    model.train()
    for g in optimizer.param_groups:
        g["lr"] = lr
    grads.zero()
    tot = torch.zeros(5, device=DEVICE)  # loss, recon, anom, len*n, tokens
    done = 0

    while done < LOCAL_BATCH:
        x, y, channel_mask, seq_len = feeder.take(LOCAL_BATCH - done)
        n = x.shape[0]
        w = n / LOCAL_BATCH
        masked_x, ts_mask, patch_m = make_masks(
            x, config.ts_config.patch_size, MASK_RATIO, MASK_PER_CHANNEL
        )
        with autocast():
            emb = model(masked_x, channel_mask, patch_m)
            recon = model.reconstruction_loss(emb, x, ts_mask, channel_mask)
            # masked timesteps are invisible to the model -> no anomaly target there
            anom = model.anomaly_loss(model.anomaly_head(emb), y, channel_mask, ts_mask)
            loss = ARGS.recon_weight * recon + anom

        scaler.scale(loss * w).backward()
        tot[:3] += torch.stack([loss.detach(), recon.detach(), anom.detach()]).float() * w
        tot[3] += seq_len * n
        tot[4] += n * x.shape[2] * math.ceil(seq_len / PATCH)
        done += n
        del emb, recon, anom, loss

    grads.sync()
    scaler.unscale_(optimizer)
    gnorm = torch.nn.utils.clip_grad_norm_(grads.params, GRAD_CLIP_NORM or float("inf"))
    if USE_SCALER:
        scaler.step(optimizer)  # skips the step itself on inf/nan
        scaler.update()
        skipped = False
    else:
        skipped = not bool(torch.isfinite(gnorm))  # identical on all ranks (grads are synced)
        if not skipped:
            optimizer.step()
    return tot, float(gnorm), skipped


def peak_gb() -> float:
    return torch.cuda.max_memory_allocated(DEVICE) / 2**30 if DEVICE.type == "cuda" else 0.0


def _probe_once(model, mb, seq_len, n_ch):
    x = torch.randn(mb, seq_len, n_ch, device=DEVICE)
    cm = torch.ones(mb, n_ch, dtype=torch.bool, device=DEVICE)
    y = torch.zeros(mb, seq_len, n_ch, dtype=torch.long, device=DEVICE)
    model.train()
    masked_x, ts_mask, patch_m = make_masks(x, PATCH, MASK_RATIO, MASK_PER_CHANNEL)
    with autocast():
        emb = model(masked_x, cm, patch_m)
        loss = (ARGS.recon_weight * model.reconstruction_loss(emb, x, ts_mask, cm)
                + model.anomaly_loss(model.anomaly_head(emb), y, cm, ts_mask))
    loss.backward()
    torch.cuda.synchronize(DEVICE)


def _probe(model, grads, mb, seq_len, n_ch) -> tuple[bool, float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    try:
        _probe_once(model, mb, seq_len, n_ch)
        ok = True
    except torch.cuda.OutOfMemoryError:
        ok = False
    peak = torch.cuda.max_memory_allocated(DEVICE)
    grads.zero()
    gc.collect()
    torch.cuda.empty_cache()
    return ok, peak


def autotune_memory(model, grads) -> None:
    """
    Largest tokens-per-micro-batch (and activation checkpointing only if needed) for which a
    forward+backward at the maximum sequence length stays under MEMORY_HEADROOM of the GPU.
    """
    global ACT_CKPT, MICRO_TOKENS
    if DEVICE.type != "cuda":
        return
    total = torch.cuda.get_device_properties(DEVICE).total_memory
    L = MAX_SEQ_LEN
    ch = channel_cap(L)
    n_tok = ch * math.ceil(L / PATCH)
    modes = {"auto": [False, True], "on": [True], "off": [False]}[ARGS.act_ckpt]
    found = None
    for ckpt in modes:
        ACT_CKPT = model.grad_checkpoint = ckpt
        mb = LOCAL_BATCH
        while mb >= 1:
            ok, peak = _probe(model, grads, mb, L, ch)
            ok = ok and peak < MEMORY_HEADROOM * total
            log(f"  probe act_ckpt={ckpt} L={L} ch={ch} micro={mb} (N={n_tok}): "
                f"{'ok' if ok else 'too big'} | peak {peak / 2**30:.1f} GB")
            if ok:
                found = (ckpt, mb * n_tok)
                break
            mb = mb * 3 // 4 if mb > 2 else mb - 1
        if found:
            break
    if found is None:
        raise RuntimeError("one max-length sample does not fit even with activation checkpointing; "
                           "lower --max-seq-len or --token-budget")
    # all ranks use the most conservative setting
    t = torch.tensor([float(found[0]), -float(found[1])], device=DEVICE)
    all_reduce(t, dist.ReduceOp.MAX if DISTRIBUTED else None)
    ACT_CKPT, MICRO_TOKENS = bool(t[0].item()), int(-t[1].item())
    model.grad_checkpoint = ACT_CKPT
    log(f"  -> act_ckpt={ACT_CKPT}, micro-batch budget {MICRO_TOKENS} tokens "
        f"({MICRO_TOKENS // n_tok} samples at L={L})")


# Threshold-free metrics come from histograms over logits, so they add up over ranks and batches.
HIST_BINS = 960                    # logit in [-16, 16)
HIST_KEYS = ["tick_max", "tick_mean", "tick_top3", "cell_any", "cell_root", "cell_desc"]
EVENT_GROUPS = ["all", *priors.SOURCE_NAMES, "lagged", "sync", "short", "medium", "long"]
EVENT_FIELDS = ["n", "top1", "top3", "baseline", "hard_n", "hard_top1", "det_n", "detected"]
SHORT_ANOMALY, LONG_ANOMALY = 9, 100   # ticks: short <= 8 (short anomalies), long >= 100


def _logit(p):
    return torch.log(p.clamp(min=1e-7)) - torch.log1p(-p.clamp(max=1 - 1e-7))


def _hist_add(hist, score, positive):
    """hist (2, bins) += scores, split by positive."""
    bins = ((score + 16.0) / 32.0 * HIST_BINS).long().clamp(0, HIST_BINS - 1)
    hist += torch.bincount(positive.long() * HIST_BINS + bins, minlength=2 * HIST_BINS).view(2, HIST_BINS)


def hist_metrics(hist) -> dict:
    """AP and best F1 from a (2, bins) histogram of negatives / positives, bins ascending in score."""
    neg, pos = hist[0].flip(0).double(), hist[1].flip(0).double()
    if pos.sum() == 0:
        return dict(ap=0.0, best_f1=0.0)
    tp, fp = pos.cumsum(0), neg.cumsum(0)
    precision = tp / (tp + fp).clamp(min=1)
    recall = tp / pos.sum()
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    return dict(ap=float((pos / pos.sum() * precision).sum()), best_f1=float(f1.max()))


def _sample_metrics(logits, x, y, cm, metas, hist, events, clean):
    """Add one validation batch to the histograms and the per-anomaly counts."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    p_anom = 1.0 - log_p[..., 0].exp()                      # (B,L,F)
    p_root = log_p[..., 1].exp()
    s_any = _logit(p_anom)
    s_root = _logit(p_root)
    s_desc = _logit(log_p[..., 2].exp())

    for b, meta in enumerate(metas):
        src = priors.SOURCE_NAMES.index(meta["source"])
        F_real = int(cm[b].sum())                           # real channels are a prefix
        yb, pb = y[b, :, :F_real], p_anom[b, :, :F_real]
        tick_true = (yb > 0).any(-1)
        k = min(3, F_real)
        tick_max = pb.max(-1).values
        add = lambda key, score, pos: _hist_add(hist[HIST_KEYS.index(key), src], score.flatten(), pos.flatten())  # noqa: E731
        add("tick_max", _logit(tick_max), tick_true)
        add("tick_mean", _logit(pb.mean(-1)), tick_true)
        add("tick_top3", _logit(pb.topk(k, dim=-1).values.mean(-1)), tick_true)
        add("cell_any", s_any[b, :, :F_real], yb > 0)
        add("cell_root", s_root[b, :, :F_real], yb == 1)
        add("cell_desc", s_desc[b, :, :F_real], yb == 2)

        if not meta["events"]:
            clean += torch.stack([(tick_max >= 0.5).sum(), torch.tensor(tick_max.numel(), device=clean.device)])

        for e in meta["events"]:
            win = slice(e["start"], e["start"] + e["length"])
            ln = e["length"]
            groups = ["all", meta["source"], "lagged" if e["lagged"] else "sync",
                      "short" if ln < SHORT_ANOMALY else "medium" if ln < LONG_ANOMALY else "long"]
            detected = int(tick_max[win].max() >= 0.5)
            row = torch.zeros(len(EVENT_FIELDS), dtype=torch.long, device=clean.device)
            row[6], row[7] = 1, detected
            # root cause top-k needs one root in the window (no overlap with another anomaly's root)
            if int(((yb[win] == 1).any(0)).sum()) == 1:
                true = e["root"]
                s_model = p_root[b, win, :F_real].mean(0)
                s_base = x[b, win, :F_real].float().abs().mean(0)
                base_hit = int(s_base.argmax()) == true
                top1 = int(s_model.argmax()) == true
                row[0] = 1
                row[1] = int(top1)
                row[2] = int(true in s_model.topk(k).indices.tolist())
                row[3] = int(base_hit)
                row[4] = int(not base_hit)
                row[5] = int(top1 and not base_hit)
            for g in groups:
                events[EVENT_GROUPS.index(g)] += row


@torch.no_grad()
def validate(model, val_set):
    """
    reconstruction   : masked forward (as in training)
    anomaly_masked   : masked forward, comparable to the train curve
    anomaly          : UNMASKED forward = inference condition
    total            : reconstruction + anomaly  (early-stopping criterion)
    all other metrics: unmasked forward
    """
    model.eval()
    acc = torch.zeros(3, device=DEVICE)  # reconstruction, anomaly_masked, anomaly
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=DEVICE)
    hist = torch.zeros(len(HIST_KEYS), len(priors.SOURCE_NAMES), 2, HIST_BINS, dtype=torch.long, device=DEVICE)
    events = torch.zeros(len(EVENT_GROUPS), len(EVENT_FIELDS), dtype=torch.long, device=DEVICE)
    clean = torch.zeros(2, dtype=torch.long, device=DEVICE)  # false alarm ticks, ticks (clean series)

    for x, y, cm, masked_x, ts_mask, patch_m, metas in val_set.iter_batches():
        with autocast():
            emb_m = model(masked_x, cm, patch_m)
            acc[0] += model.reconstruction_loss(emb_m, x, ts_mask, cm).float()
            acc[1] += model.anomaly_loss(model.anomaly_head(emb_m), y, cm, ts_mask).float()
            del emb_m
            logits = model.anomaly_head(model(x, cm, None))
            acc[2] += model.anomaly_loss(logits, y, cm, None).float()
            # confusion matrix on the unmasked (inference) forward
            valid = cm[:, None, :].expand_as(y) & (y >= 0) & (y < NUM_CLASSES)
            if valid.any():
                pred = logits[valid].argmax(-1)
                conf += torch.bincount(
                    y[valid] * NUM_CLASSES + pred, minlength=NUM_CLASSES ** 2
                ).view(NUM_CLASSES, NUM_CLASSES)
        _sample_metrics(logits, x, y, cm, metas, hist, events, clean)
        del logits

    for t in (acc, conf, hist, events, clean):
        all_reduce(t)
    n = float(len(val_set))
    out = dict(zip(["reconstruction", "anomaly_masked", "anomaly"], (acc / n).tolist()))
    # `anomaly` is the class-WEIGHTED clean CE, so predicting all-normal is no longer optimal
    out["total"] = ARGS.recon_weight * out["reconstruction"] + out["anomaly"]

    conf = conf.float().cpu()
    tp = conf.diag()
    recall = tp / conf.sum(1).clamp(min=1)
    precision = tp / conf.sum(0).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-8)
    out["confusion"] = conf.long().tolist()
    out["recall"] = recall.tolist()
    out["precision"] = precision.tolist()
    out["macro_f1"] = f1.mean().item()

    hist = hist.cpu()
    for i, key in enumerate(HIST_KEYS):
        for name, m in hist_metrics(hist[i].sum(0)).items():
            out[f"{key}_{name}"] = m
        for j, src in enumerate(priors.SOURCE_NAMES):
            out[f"{key}_ap_{src}"] = hist_metrics(hist[i, j])["ap"]
    out["false_alarm_rate"] = clean[0].item() / max(1, clean[1].item())
    events = events.cpu().tolist()
    for g, row in zip(EVENT_GROUPS, events):
        c = dict(zip(EVENT_FIELDS, row))
        out[f"rca_n_{g}"] = c["n"]
        out[f"rca_top1_{g}"] = c["top1"] / max(1, c["n"])
        out[f"rca_top3_{g}"] = c["top3"] / max(1, c["n"])
        out[f"rca_baseline_{g}"] = c["baseline"] / max(1, c["n"])
        out[f"rca_hard_top1_{g}"] = c["hard_top1"] / max(1, c["hard_n"])
        out[f"event_detected_{g}"] = c["detected"] / max(1, c["det_n"])
    return out


def _atomic_save(obj, path: Path, tries: int = 4) -> bool:
    """Returns False if every try failed; the previous file at `path` stays untouched."""
    tmp = path.with_name(path.name + ".tmp")
    for attempt in range(1, tries + 1):
        try:
            torch.save(obj, tmp)
            os.replace(tmp, path)
            return True
        except (OSError, RuntimeError) as e:
            log(f"  [saving {path} failed, try {attempt}/{tries}: {e}]")
            if attempt < tries:
                time.sleep(60)
    return False


def save_checkpoint(path, model, epoch, best_val):
    """Weights + config + architecture, no optimizer (what rootrcd.model.load_checkpoint reads)."""
    if not IS_MAIN:
        return
    _atomic_save(
        dict(
            epoch=epoch,
            model_state_dict=model.state_dict(),
            best_val_loss=best_val,
            config=asdict(config),
            num_classes=NUM_CLASSES,
            min_seq_len=MIN_SEQ_LEN,
            max_seq_len=MAX_SEQ_LEN,
            use_random_seq_len=USE_RANDOM_SEQ_LEN,
            mask_ratio=MASK_RATIO,
            time_aligned_rope=TIME_ALIGNED_ROPE,
            mask_per_channel=MASK_PER_CHANNEL,
            arch=arch_signature(),
            preset=ARGS.preset,
            token_budget=TOKEN_BUDGET,
        ),
        path,
    )


def save_weights(path, model, epoch, value) -> None:
    """Model only (about a third of the size), loadable by the same code as save_checkpoint."""
    if IS_MAIN:
        _atomic_save(dict(epoch=epoch, model_state_dict=model.state_dict(), value=value,
                          config=asdict(config), num_classes=NUM_CLASSES, arch=arch_signature(),
                          preset=ARGS.preset, time_aligned_rope=TIME_ALIGNED_ROPE, token_budget=TOKEN_BUDGET,
                          max_seq_len=MAX_SEQ_LEN), path)


def save_last(model, optimizer, scaler, state, required: bool = False) -> None:
    """Everything needed to continue: run the same command again."""
    if not IS_MAIN:
        return
    t0 = time.time()
    ok = _atomic_save(
        dict(
            model_state_dict=model.state_dict(),
            optimizer_state_dict=optimizer.state_dict(),
            scaler_state_dict=scaler.state_dict(),
            state=state,
            arch=arch_signature(),
            args=vars(ARGS),
            config=asdict(config),
        ),
        LAST_CHECKPOINT,
    )
    if ok:
        log(f"  [saved {LAST_CHECKPOINT} in {time.time() - t0:.0f}s]")
    elif required:
        raise RuntimeError(f"could not write {LAST_CHECKPOINT}")
    else:
        log(f"  [could not write {LAST_CHECKPOINT}, training goes on]")


# ============================================================================
# Main
# ============================================================================

METRIC_PREFIXES = ("tick_", "cell_", "rca_", "event_", "false_alarm")


def early_stop_from() -> int:
    return int(ARGS.early_stop_after * config.num_epochs)


def main():
    global STOP_AT
    signal.signal(signal.SIGUSR1, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    if DEVICE.type == "cuda":
        torch.cuda.set_device(DEVICE)
    # Before the process group exists: the first build takes minutes, longer than a barrier may wait.
    if IS_MAIN:
        priors.ensure_chaotic_bank()
    else:
        while not chaotic_bank.BANK_PATH.exists():
            time.sleep(10)
    if DISTRIBUTED:
        dist.init_process_group(backend="nccl" if DEVICE.type == "cuda" else "gloo")

    # ---- when does THIS job have to stop (only rank 0 decides) -------------
    stop_info = "none"
    if IS_MAIN:
        left = slurm_seconds_left()
        if left is not None:
            STOP_AT = time.time() + left - ARGS.slurm_margin_min * 60
            stop_info = f"SLURM time left {left / 3600:.2f}h - {ARGS.slurm_margin_min:.0f}min margin"

    t = config.ts_config
    log("\n" + "=" * 72 + "\nRootRCD pretraining\n" + "=" * 72)
    log(f"GPUs {WORLD} | preset {ARGS.preset}: d_model {t.d_model} d_proj {t.d_proj} patch {t.patch_size} "
        f"layers {t.num_layers} heads {t.num_heads} | attention {ATTN_IMPL}")
    log(f"lr {config.learning_rate} -> {MIN_LR:.2e} ({ARGS.schedule}, warmup {ARGS.warmup_steps}, {ARGS.epochs} epochs) "
        f"wd {config.weight_decay} | batch {config.batch_size} = {WORLD} x {LOCAL_BATCH} | "
        f"steps/epoch {STEPS_PER_EPOCH} | AMP {USE_AMP} ({ARGS.amp}) | clip {GRAD_CLIP_NORM}")
    log(f"seq len {MIN_SEQ_LEN}-{MAX_SEQ_LEN} (log-uniform={USE_RANDOM_SEQ_LEN}) | token budget "
        f"{TOKEN_BUDGET} (channel cap at max len {channel_cap(MAX_SEQ_LEN)}) | classes {NUM_CLASSES} | "
        f"mask {MASK_RATIO} per_channel={MASK_PER_CHANNEL} | time_aligned_rope={TIME_ALIGNED_ROPE}")
    log(f"training data: mix {TRAIN_MIX or 'default'} | priors {TRAIN_PRIORS.summary()}")
    log(f"validation data: default mix and priors | recon_weight={ARGS.recon_weight} "
        f"unweighted_ce={ARGS.unweighted_ce}")
    log(f"early stopping: patience {EARLY_STOPPING_PATIENCE}, from epoch {early_stop_from()}")
    if STOP_AT < float("inf"):
        log(f"this job stops in {(STOP_AT - time.time()) / 3600:.2f}h ({stop_info})")
    else:
        log("this job has no time limit (no SLURM limit found)")
    log(f"checkpoints: best {BEST_CHECKPOINT} | last {LAST_CHECKPOINT} | status {STATUS_FILE}")
    log("=" * 72 + "\n")

    if ATTN_IMPL == "flash":
        log(f"  attention self-test OK (max rel err {attention_selftest(DEVICE):.1e})")
    if DEVICE.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    seed_everything(config.seed)  # identical init on every rank (rank 0 is broadcast anyway)
    model = RootRCDModel(config, NUM_CLASSES, time_aligned_rope=TIME_ALIGNED_ROPE, attn_impl=ATTN_IMPL).to(DEVICE)
    model.grad_checkpoint = ACT_CKPT
    log(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    grads = FlatGrads(model.parameters())

    state = dict(epoch=0, step_in_epoch=0, global_step=0, trained_seconds=0.0,
                 best_val=float("inf"), best_ad=-1.0, best_rca=-1.0, bad_epochs=0, history=[], sums=None,
                 resume_count=0, wandb_id=None, done=False, skipped_steps=0,
                 stop_reason=None, sched=fresh_schedule())

    # ---- resume / init -----------------------------------------------------
    if ARGS.resume == "auto" and not LAST_CHECKPOINT.exists() and BEST_CHECKPOINT.exists():
        write_status("running")     # no resubmission
        raise RuntimeError(
            f"{LAST_CHECKPOINT} is gone but {BEST_CHECKPOINT} exists: starting over would overwrite it. "
            f"Continue from the weights with a new --tag and --init-from {BEST_CHECKPOINT}, "
            f"or start over on purpose with --resume never.")
    if ARGS.resume == "auto" and LAST_CHECKPOINT.exists():
        ckpt = torch.load(LAST_CHECKPOINT, map_location="cpu", weights_only=False)
        if ckpt["arch"] != arch_signature():
            raise RuntimeError(f"{LAST_CHECKPOINT} has arch {ckpt['arch']}, this run {arch_signature()}; "
                               f"use another --tag or --resume never")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        state.update(ckpt["state"])
        state["resume_count"] += 1
        del ckpt
        log(f"Resumed from {LAST_CHECKPOINT}: epoch {state['epoch'] + 1} step {state['step_in_epoch']} "
            f"(global step {state['global_step']}, trained {state['trained_seconds'] / 3600:.2f}h, "
            f"best val {state['best_val']:.6f})")

        # finished runs: continue only if all epochs were used and --epochs was raised
        if state["done"]:
            reason = state.get("stop_reason")
            if reason == "all epochs" and state["epoch"] < config.num_epochs:
                log(f"Run had used all its epochs; --epochs is now {config.num_epochs} -> continuing")
                state["done"] = False
                state["stop_reason"] = None
            else:
                log(f"This run already finished ({reason}). "
                    + ("Raise --epochs to train longer, or use a new --tag." if reason == "all epochs"
                       else "Use a new --tag (optionally --init-from the best checkpoint)."))
                write_status("done")
                barrier()
                if DISTRIBUTED:
                    dist.destroy_process_group()
                return

        # schedule length changed -> cosine from the current LR, without ever raising it
        old = state["sched"]
        if ARGS.schedule == "cosine" and old["total"] != total_steps():
            cur = lr_at(state["global_step"], old)
            state["sched"] = dict(step0=state["global_step"], peak_lr=cur, min_lr=min(cur, MIN_LR),
                                  warmup=0, total=total_steps())
            log(f"--epochs changed: lr {cur:.2e}, then cosine to {state['sched']['min_lr']:.2e} "
                f"at step {total_steps()}")
    elif ARGS.init_from:
        ckpt = torch.load(ARGS.init_from, map_location="cpu", weights_only=False)
        try:
            model.load_state_dict(ckpt["model_state_dict"])
        except RuntimeError as e:
            raise RuntimeError(f"{ARGS.init_from} does not match preset '{ARGS.preset}' "
                               f"(timercd_best.pt needs --preset base)") from e
        log(f"Initialised weights from {ARGS.init_from} (epoch {ckpt.get('epoch', '?')}, "
            f"val {ckpt.get('best_val_loss', float('nan')):.6f}); fresh optimizer + warmup")
        del ckpt

    write_status("running")

    if DISTRIBUTED:
        for v in model.state_dict().values():
            dist.broadcast(v, 0)

    # ---- validation set + class weights -----------------------------------
    val_set = FixedValidationSet(VAL_STEPS, VAL_BATCH_SIZE, VALIDATION_CACHE_DIR)

    counts = val_set.class_counts().float()
    freq = counts / counts.sum()
    w = (freq.max() / freq.clamp(min=1e-8)) ** CLASS_WEIGHT_POWER
    w = w.clamp(max=CLASS_WEIGHT_MAX)
    if not ARGS.unweighted_ce:
        model.class_weight.copy_(w.to(DEVICE))
    log(f"Class token counts (val): {counts.long().tolist()} | "
        f"freq {[round(f, 4) for f in freq.tolist()]} | CE weights {[round(v, 2) for v in w.tolist()]}")

    priors.load_chaotic_bank()   # shared with the forked data workers

    # ---- memory plan (before the data workers exist) -----------------------
    log("\nMemory auto-tune:")
    autotune_memory(model, grads)

    # Training data stream: independent per rank, per worker and per resume.
    seed_everything(config.seed + 1000 * RANK + 7 * state["resume_count"])  # masks / dropout
    data_seed = GEN_TRAIN_SEED + 7919 * RANK + 1_000_003 * state["resume_count"]
    feeder = MicroFeeder(make_loader(data_seed))

    # ---- sanity check ------------------------------------------------------
    x, y, cm, seq_len = feeder.take(LOCAL_BATCH)
    if y.min() < 0 or y.max() >= NUM_CLASSES:
        raise ValueError(f"labels must be in [0,{NUM_CLASSES - 1}], got {y.min()}..{y.max()}")
    masked_x, _ts_mask, patch_m = make_masks(x, PATCH, MASK_RATIO, MASK_PER_CHANNEL)
    with torch.no_grad(), autocast():
        emb = model(masked_x, cm, patch_m)
    if tuple(emb.shape) != (x.shape[0], x.shape[1], x.shape[2], t.d_proj):
        raise RuntimeError(f"unexpected embedding shape {tuple(emb.shape)} for x {tuple(x.shape)}")
    log(f"\nSanity check OK: seq_len {seq_len} | x {tuple(x.shape)} | emb {tuple(emb.shape)}\n")
    del x, y, cm, emb, masked_x, patch_m

    use_wandb = wandb is not None and IS_MAIN and not ARGS.no_wandb
    if use_wandb:
        run = wandb.init(
            project="time-rcd-like-pretraining", id=state["wandb_id"], resume="allow",
            name=f"rootrcd_{TAG}",
            config=dict(
                script="rootrcd", preset=ARGS.preset, gpus=WORLD, batch_size=config.batch_size,
                micro_tokens=MICRO_TOKENS, token_budget=TOKEN_BUDGET, act_ckpt=ACT_CKPT,
                attn=ATTN_IMPL, amp=ARGS.amp, patch_size=t.patch_size, d_model=t.d_model,
                d_proj=t.d_proj, num_layers=t.num_layers, num_heads=t.num_heads,
                learning_rate=config.learning_rate, schedule=ARGS.schedule,
                warmup_steps=ARGS.warmup_steps, epochs=ARGS.epochs, min_lr_ratio=ARGS.min_lr_ratio,
                patience=ARGS.patience, early_stop_after=ARGS.early_stop_after, data=priors.DEFAULT.summary(), train_mix=TRAIN_MIX, train_priors=TRAIN_PRIORS.summary(),
                weight_decay=config.weight_decay, grad_clip=GRAD_CLIP_NORM,
                steps_per_epoch=STEPS_PER_EPOCH, val_steps=VAL_STEPS, num_classes=NUM_CLASSES,
                min_seq_len=MIN_SEQ_LEN, max_seq_len=MAX_SEQ_LEN, mask_ratio=MASK_RATIO,
                seed=config.seed, init_from=ARGS.init_from,
                time_aligned_rope=TIME_ALIGNED_ROPE, mask_per_channel=MASK_PER_CHANNEL,
            ),
            allow_val_change=True,
        )
        state["wandb_id"] = run.id

    # ---- training loop -----------------------------------------------------
    last_sync = time.time()
    last_save = state["trained_seconds"]
    window = dict(t=time.time(), samples=0, tokens=0.0)
    stop_reason = None

    def end_epoch_validation(epoch, sums, steps_done):
        """Validation + best/early stopping bookkeeping. Returns True on early stop."""
        steps_done = max(1, steps_done)
        tr = {k: v / steps_done for k, v in sums.items() if k != "len"}
        avg_len = sums["len"] / steps_done
        val = validate(model, val_set)
        log(f"Epoch {epoch + 1:02d} | train={tr['loss']:.5f} (recon {tr['reconstruction']:.5f}, "
            f"cls {tr['anomaly']:.5f}) | val={val['total']:.5f} (recon {val['reconstruction']:.5f}, "
            f"cls_masked {val['anomaly_masked']:.5f}, cls_clean {val['anomaly']:.5f}) | "
            f"avg_len={avg_len:.1f} | trained {state['trained_seconds'] / 3600:.2f}h")
        log(f"  macroF1 {val['macro_f1']:.4f} | recall {[round(r, 3) for r in val['recall']]} | "
            f"precision {[round(r, 3) for r in val['precision']]}")
        log(f"  confusion (rows=true, cols=pred): {val['confusion']}")
        log(f"  AD tick AP max {val['tick_max_ap']:.4f} mean {val['tick_mean_ap']:.4f} top3 {val['tick_top3_ap']:.4f} | "
            f"best F1 max {val['tick_max_best_f1']:.4f} mean {val['tick_mean_best_f1']:.4f} top3 {val['tick_top3_best_f1']:.4f} | "
            f"cell AP {val['cell_any_ap']:.4f} (root {val['cell_root_ap']:.4f}, desc {val['cell_desc_ap']:.4f}) | "
            f"false alarms on clean ticks {val['false_alarm_rate']:.4f}")
        log("  AD tick AP (max) per source: " + ", ".join(
            f"{s} {val[f'tick_max_ap_{s}']:.4f}" for s in priors.SOURCE_NAMES))
        log("  " + "group".ljust(10) + "RCA top1 top3 base hard   n | detected")
        for g in EVENT_GROUPS:
            log(f"  {g:10s}    {val[f'rca_top1_{g}']:.3f} {val[f'rca_top3_{g}']:.3f} {val[f'rca_baseline_{g}']:.3f} "
                f"{val[f'rca_hard_top1_{g}']:.3f} {val[f'rca_n_{g}']:4d} | {val[f'event_detected_{g}']:.3f}")

        if use_wandb:
            wandb.log({
                "epoch": epoch + 1,
                "train/loss": tr["loss"], "train/reconstruction": tr["reconstruction"],
                "train/anomaly": tr["anomaly"], "train/avg_seq_len": avg_len,
                "val/total": val["total"], "val/reconstruction": val["reconstruction"],
                "val/anomaly_masked": val["anomaly_masked"], "val/anomaly_clean": val["anomaly"],
                "val/macro_f1": val["macro_f1"],
                **{f"val/recall_{c}": r for c, r in enumerate(val["recall"])},
                **{f"val/precision_{c}": r for c, r in enumerate(val["precision"])},
                **{f"val/{k}": v for k, v in val.items() if k.startswith(METRIC_PREFIXES)},
            }, step=state["global_step"])

        state["history"].append(dict(epoch=epoch + 1, train=tr, val=val, avg_len=avg_len,
                                     global_step=state["global_step"]))

        if val["tick_max_ap"] > state["best_ad"]:
            state["best_ad"] = val["tick_max_ap"]
            save_weights(BEST_AD_CHECKPOINT, model, epoch, state["best_ad"])
            log(f"  -> new best tick AP: {state['best_ad']:.4f}")
        if val["rca_top1_all"] > state["best_rca"]:
            state["best_rca"] = val["rca_top1_all"]
            save_weights(BEST_RCA_CHECKPOINT, model, epoch, state["best_rca"])
            log(f"  -> new best root cause top-1: {state['best_rca']:.4f}")
        if val["total"] < state["best_val"]:
            state["best_val"] = val["total"]
            state["bad_epochs"] = 0
            save_checkpoint(BEST_CHECKPOINT, model, epoch, state["best_val"])
            log(f"  -> new best validation loss: {state['best_val']:.6f}")
            return False
        state["bad_epochs"] += 1
        log(f"  -> no improvement ({state['bad_epochs']}/{EARLY_STOPPING_PATIENCE})")
        return state["bad_epochs"] >= EARLY_STOPPING_PATIENCE and epoch + 1 >= early_stop_from()

    for epoch in range(state["epoch"], config.num_epochs):
        state["epoch"] = epoch
        if epoch > state.get("loader_epoch", epoch) and NUM_WORKERS > 0:
            # fresh data workers each epoch: forked workers slowly copy the parent's memory
            # (copy-on-write), which grew host RAM past the SLURM limit after ~4h
            feeder.it._shutdown_workers()
            del feeder
            gc.collect()
            feeder = MicroFeeder(make_loader(data_seed + 7_777 * epoch))
        state["loader_epoch"] = epoch
        log(f"  host RAM (all ranks + workers): {host_rss_gb():.1f} GB")
        sums = state["sums"] or dict(loss=0.0, reconstruction=0.0, anomaly=0.0, len=0.0)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats(DEVICE)

        for step in range(state["step_in_epoch"], STEPS_PER_EPOCH):
            lr = lr_at(state["global_step"], state["sched"])
            tot, gnorm, skipped = train_step(model, optimizer, scaler, feeder, grads, lr)

            # one small all-reduce per step: metrics, rank-0 clock, stop requests
            now = time.time()
            job_over = now > STOP_AT
            extra = torch.tensor([now - last_sync if IS_MAIN else 0.0,
                                  float(bool(STOP_SIGNUM) or (IS_MAIN and job_over))], device=DEVICE)
            v = all_reduce(torch.cat([tot, extra])).tolist()
            last_sync = now
            loss, recon, anom = (v[i] / WORLD for i in range(3))
            sums["loss"] += loss
            sums["reconstruction"] += recon
            sums["anomaly"] += anom
            sums["len"] += v[3] / config.batch_size
            state["trained_seconds"] += v[5]
            state["global_step"] += 1
            state["step_in_epoch"] = step + 1
            state["skipped_steps"] += int(skipped)
            window["samples"] += config.batch_size
            window["tokens"] += v[4]

            if step == 0 or (step + 1) % 50 == 0:
                dt = max(1e-6, time.time() - window["t"])
                log(f"\repoch {epoch + 1:02d} | step {step + 1:04d}/{STEPS_PER_EPOCH} | "
                    f"loss {loss:.4f} recon {recon:.4f} cls {anom:.4f} | lr {lr:.2e} gnorm {gnorm:.2f} | "
                    f"{window['samples'] / dt:.1f} samp/s {window['tokens'] / dt / 1e3:.0f}k tok/s | "
                    f"peak {peak_gb():.1f}G | trained {state['trained_seconds'] / 3600:.2f}h", end="", flush=True)
                if use_wandb:
                    wandb.log({"train/step_loss": loss, "train/lr": lr, "train/grad_norm": gnorm,
                               "train/samples_per_s": window["samples"] / dt}, step=state["global_step"])
                window = dict(t=time.time(), samples=0, tokens=0.0)

            if v[6] > 0:
                stop_reason = "time limit / signal"
                break
            if state["trained_seconds"] - last_save > ARGS.save_every_min * 60:
                state["sums"] = sums
                save_last(model, optimizer, scaler, state)
                last_save = state["trained_seconds"]

        log("")
        state["sums"] = sums
        if stop_reason == "time limit / signal":
            break  # resume later continues this epoch

        early = end_epoch_validation(epoch, sums, state["step_in_epoch"])
        state["sums"] = None
        state["step_in_epoch"] = 0
        state["epoch"] = epoch + 1
        if early:
            stop_reason = "early stopping"
            state["done"] = True
            state["stop_reason"] = stop_reason
        elif state["epoch"] >= config.num_epochs:
            stop_reason = "all epochs"
            state["done"] = True
            state["stop_reason"] = stop_reason
        save_last(model, optimizer, scaler, state, required=state["done"])
        last_save = state["trained_seconds"]
        if state["done"]:
            break

    if stop_reason == "time limit / signal":
        save_last(model, optimizer, scaler, state, required=True)
        # SIGTERM = someone cancelled the job -> do not resubmit; time limit / SIGUSR1 -> resubmit
        write_status("stopped" if STOP_SIGNUM == signal.SIGTERM else "continue")
        log(f"\nStopped ({stop_reason}) at epoch {state['epoch'] + 1} step {state['step_in_epoch']}. "
            f"Run the same command again to continue.")
    else:
        write_status("done")
        log(f"\nTraining complete ({stop_reason or 'all epochs'}). "
            f"Best val {state['best_val']:.6f} -> {BEST_CHECKPOINT} | best tick AP {state['best_ad']:.4f} -> "
            f"{BEST_AD_CHECKPOINT} | best root cause top-1 {state['best_rca']:.4f} -> {BEST_RCA_CHECKPOINT}")
        if state["skipped_steps"]:
            log(f"  ({state['skipped_steps']} steps skipped because of non-finite gradients)")

    barrier()
    if use_wandb:
        wandb.finish()
    if DISTRIBUTED:
        dist.destroy_process_group()
    os._exit(0)  # do not wait for the endless data workers


if __name__ == "__main__":
    main()
