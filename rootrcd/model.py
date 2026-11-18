"""The RootRCD network: TimeRCD's encoder with time-aligned RoPE and a 3-class head per channel and time step.

Token layout as in TimeRCD: channel-major flattening, one token = one 16-step patch of one channel. The encoder
is re-implemented here (same weights, same state_dict) with
  * time-aligned RoPE: patches of different channels at the same time get the same rotary position,
  * a per-(channel, patch) key mask (padding channels, masked patches) and
  * the same-/different-channel attention bias folded into extra head dimensions, so scaled_dot_product_attention
    can use the flash kernel (exactly the same softmax as the original attention, see _aug_attention).
Outputs: anomaly_head -> logits (B, L, C, 3) for normal / root cause / descendant; reconstruction_head -> (B, L, C, 1).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import rootrcd  # noqa: F401  (vendored time_rcd on sys.path)
from time_rcd._core.time_rcd_config import TimeRCDConfig
from time_rcd._core.ts_encoder_bi_bias import TimeSeriesEncoder

NUM_CLASSES = 3
MAX_FEATURES = 75              # only needs to be > 1 (creates the same/different-channel bias); not a channel limit
MASK_PENALTY = 5000.0          # logit penalty for hidden keys: exp(-5000) == 0 in every dtype
PRESETS = {                    # d_model, layers, heads (head_dim 64), default peak learning rate
    "tiny": dict(d_model=128, num_layers=2, num_heads=2, lr=5e-4),        # smoke tests only
    "base": dict(d_model=512, num_layers=8, num_heads=8, lr=5e-4),        # = TimeRCD
    "large": dict(d_model=768, num_layers=12, num_heads=12, lr=1.5e-4),   # = RootRCD (117.9M parameters)
}


def make_config(d_model: int, num_layers: int, num_heads: int, d_proj: int = 256, patch_size: int = 16) -> TimeRCDConfig:
    config = TimeRCDConfig()
    t = config.ts_config
    t.d_model, t.d_proj, t.patch_size = d_model, d_proj, patch_size
    t.num_layers, t.num_heads = num_layers, num_heads
    t.num_features = MAX_FEATURES
    t.use_rope = True
    t.activation = "gelu"
    t.d_ff_dropout = 0.1
    return config


def _aug_attention(attn, x, freqs, onehot, hidden):
    """
    MultiheadAttentionWithRoPE.forward with the binary variate bias and the key mask
    folded into extra head dimensions, so SDPA can use the flash kernel:

        q' = [q, sqrt(d) * (w_same - w_diff) * onehot(c_i), -penalty, 0-pad]
        k' = [k, onehot(c_j),                               hidden_j, 0-pad]
        q'.k' / sqrt(d) = q.k / sqrt(d) + (w_same - w_diff) [c_i == c_j] - penalty * hidden_j

    The original adds w_diff + (w_same - w_diff) [c_i == c_j]; the constant w_diff is the
    same for every key of a query, so the softmax (and every gradient) is identical.
    """
    B, T, C = x.shape
    H, d = attn.num_heads, attn.head_dim
    V = attn.v_proj(x)
    dt = V.dtype  # the autocast dtype (RoPE output is fp32 because freqs are fp32)
    Q = attn.apply_rope(attn.q_proj(x), freqs).to(dt).view(B, T, H, d).transpose(1, 2)
    K = attn.apply_rope(attn.k_proj(x), freqs).to(dt).view(B, T, H, d).transpose(1, 2)
    V = V.view(B, T, H, d).transpose(1, 2)
    root = math.sqrt(d)

    q_ext, k_ext = [], []
    if onehot is not None:
        w = attn.binary_attention_bias.emd.weight            # (2, H): row 0 = different, 1 = same
        delta = ((w[1] - w[0]) * root).to(dt)
        oh = onehot.to(dt)                                   # (T, F)
        q_ext.append((delta[:, None, None] * oh).unsqueeze(0).expand(B, H, T, -1))
        k_ext.append(oh.expand(B, H, T, -1))
    if hidden is not None:
        penalty = min(MASK_PENALTY * root, 6.0e4)            # stays finite in fp16
        q_ext.append(torch.full((1, 1, 1, 1), -penalty, dtype=dt, device=x.device).expand(B, H, T, 1))
        k_ext.append(hidden.to(dt)[:, None, :, None].expand(B, H, T, 1))
    extra = sum(t.shape[-1] for t in q_ext)
    pad = (-(d + extra)) % 8                                 # flash wants head_dim % 8 == 0
    if pad:
        z = Q.new_zeros(1, 1, 1, 1).expand(B, H, T, pad)
        q_ext.append(z)
        k_ext.append(z)

    q = torch.cat([Q, *q_ext], dim=-1)
    k = torch.cat([K, *k_ext], dim=-1)
    v = F.pad(V, (0, extra + pad))
    y = F.scaled_dot_product_attention(q, k, v, scale=1.0 / root)[..., :d]
    return attn.out_proj(y.transpose(1, 2).reshape(B, T, C))


def _fast_layer(layer, src, freqs, onehot, hidden):
    """TransformerEncoderLayerWithRoPE.forward with _aug_attention."""
    src = _aug_attention(layer.self_attn, layer.input_norm(src), freqs, onehot, hidden) + src
    return src + layer.dropout2(layer.mlp(layer.output_norm(src)))


def encode(encoder: TimeSeriesEncoder, x: torch.Tensor, visible: torch.Tensor | None, time_aligned_rope: bool,
           grad_checkpoint: bool = False, attn_impl: str = "flash") -> torch.Tensor:
    """
    x (B, L, F); visible (B, F, P) bool, True = token may be attended to (None: all tokens visible).
    Returns (B, L, F, d_proj).
    """
    B, L, F_ = x.shape
    ps = encoder.patch_size
    P = math.ceil(L / ps)
    pad = P * ps - L
    if pad:
        x = F.pad(x, (0, 0, 0, pad), value=0.0)

    patches = x.view(B, P, ps, F_).permute(0, 3, 1, 2).reshape(B, F_ * P, ps)
    channel_id = torch.arange(F_, device=x.device).repeat_interleave(P)
    h = encoder.embedding_layer(patches)
    freqs = encoder.rope_embedder(P).repeat(F_, 1) if time_aligned_rope else encoder.rope_embedder(F_ * P)
    freqs = freqs.to(x.device)

    key_mask = None if visible is None else visible.reshape(B, F_ * P)
    layers = encoder.transformer_encoder.layers
    if attn_impl == "flash":
        onehot = F.one_hot(channel_id, F_) if F_ > 1 else None
        hidden = None if key_mask is None else ~key_mask
        for layer in layers:
            if grad_checkpoint:
                h = checkpoint(_fast_layer, layer, h, freqs, onehot, hidden, use_reentrant=False)
            else:
                h = _fast_layer(layer, h, freqs, onehot, hidden)
    else:  # original O(N^2) attention, for debugging / comparison
        src_id = channel_id.unsqueeze(0).expand(B, -1) if F_ > 1 else None
        for layer in layers:
            if grad_checkpoint:
                h = checkpoint(layer, h, freqs, src_id, key_mask, use_reentrant=False)
            else:
                h = layer(h, freqs, src_id, attn_mask=key_mask)

    out = encoder.projection_layer(h)                                   # (B, F*P, ps*d)
    out = out.view(B, F_, P, ps, encoder.d_proj).permute(0, 2, 3, 1, 4)  # (B, P, ps, F, d)
    return out.reshape(B, P * ps, F_, encoder.d_proj)[:, :L]


def attention_selftest(device) -> float:
    """Compare _fast_layer with the original layer (forward + gradients, fp32); returns the max relative error."""
    from time_rcd._core.ts_encoder_bi_bias import RotaryEmbedding, TransformerEncoderLayerWithRoPE

    g = torch.Generator().manual_seed(0)
    d, H, F_, P, B = 64, 4, 3, 7, 2
    T = F_ * P
    layer = TransformerEncoderLayerWithRoPE(d, H, d * 4, 0.0, "gelu", num_features=MAX_FEATURES)
    with torch.no_grad():
        layer.self_attn.binary_attention_bias.emd.weight.normal_(0.0, 1.0, generator=g)
    layer = layer.to(device).eval()
    h = torch.randn(B, T, d, generator=g).to(device)
    vis = torch.rand(B, T, generator=g).to(device) > 0.3
    vis[:, 0] = True
    freqs = RotaryEmbedding(d).to(device)(T)
    cid = torch.arange(F_, device=device).repeat_interleave(P)

    def run(fn):
        layer.zero_grad(set_to_none=True)
        hh = h.clone().requires_grad_(True)
        out = fn(hh)
        (out * torch.linspace(-1, 1, out.numel(), device=device).view_as(out)).sum().backward()
        return out.detach(), hh.grad, layer.self_attn.binary_attention_bias.emd.weight.grad.clone(), \
            layer.self_attn.q_proj.weight.grad.clone()

    ref = run(lambda hh: layer(hh, freqs, cid[None].expand(B, -1), attn_mask=vis))
    new = run(lambda hh: _fast_layer(layer, hh, freqs, F.one_hot(cid, F_), ~vis))
    err = max(((a - b).abs().max() / b.abs().max().clamp(min=1e-6)).item() for a, b in zip(new, ref))
    if err > 2e-3:
        raise RuntimeError(f"flash attention self-test FAILED, max rel error {err:.1e}")
    return err


class RootRCDModel(nn.Module):
    """Encoder -> (B, L, F, d_proj); reconstruction + anomaly heads (state_dict as TimeRCD's pretraining model)."""

    def __init__(self, config: TimeRCDConfig, num_classes: int = NUM_CLASSES, time_aligned_rope: bool = True,
                 attn_impl: str = "flash") -> None:
        super().__init__()
        self.config = config
        self.num_classes = num_classes
        self.time_aligned_rope = time_aligned_rope
        self.attn_impl = attn_impl
        self.grad_checkpoint = False          # activation checkpointing during training (set by train.py)
        t = config.ts_config
        self.ts_encoder = TimeSeriesEncoder(
            d_model=t.d_model, d_proj=t.d_proj, patch_size=t.patch_size, num_layers=t.num_layers,
            num_heads=t.num_heads, d_ff_dropout=t.d_ff_dropout, use_rope=t.use_rope,
            num_features=t.num_features, activation=t.activation,
        )
        self.reconstruction_head = nn.Sequential(
            nn.Linear(t.d_proj, t.d_proj * 4), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(t.d_proj * 4, t.d_proj * 4), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(t.d_proj * 4, 1),
        )
        self.anomaly_head = nn.Sequential(
            nn.Linear(t.d_proj, t.d_proj // 2), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(t.d_proj // 2, num_classes),
        )
        # non-persistent: does not change the state_dict layout
        self.register_buffer("class_weight", torch.ones(num_classes), persistent=False)

    def arch(self) -> dict:
        t = self.config.ts_config
        return dict(d_model=t.d_model, d_proj=t.d_proj, patch_size=t.patch_size, num_layers=t.num_layers,
                    num_heads=t.num_heads, num_classes=self.num_classes, time_aligned_rope=self.time_aligned_rope)

    def forward(self, x, channel_mask=None, patch_mask=None):
        """
        x:            (B, L, F)
        channel_mask: (B, F) bool, True = real channel (None: all channels are real)
        patch_mask:   (B, F, P) bool, True = patch is masked out (optional)
        """
        visible = None
        if channel_mask is not None or patch_mask is not None:
            B, L, F_ = x.shape
            P = math.ceil(L / self.config.ts_config.patch_size)
            visible = (channel_mask[:, :, None].expand(B, F_, P) if channel_mask is not None
                       else torch.ones(B, F_, P, dtype=torch.bool, device=x.device))
            if patch_mask is not None:
                visible = visible & ~patch_mask
        ckpt = self.grad_checkpoint and self.training and torch.is_grad_enabled()
        return encode(self.ts_encoder, x, visible, self.time_aligned_rope, ckpt, self.attn_impl)

    def reconstruction_loss(self, emb, target, ts_mask, channel_mask):
        """MSE on masked time steps of real channels. emb (B, L, F, D), others (B, L, F)."""
        valid = ts_mask & channel_mask[:, None, :]
        if not valid.any():
            return emb.sum() * 0.0
        pred = self.reconstruction_head(emb[valid]).squeeze(-1)
        return F.mse_loss(pred.float(), target[valid].float())

    def anomaly_loss(self, logits, labels, channel_mask, ts_mask=None):
        """Class-weighted CE on real-channel tokens; masked time steps are skipped if ts_mask is given."""
        valid = channel_mask[:, None, :].expand_as(labels)
        if ts_mask is not None:
            valid = valid & ~ts_mask
        valid = valid & (labels >= 0) & (labels < self.num_classes)
        if not valid.any():
            return logits.sum() * 0.0
        return F.cross_entropy(logits[valid].float(), labels[valid], weight=self.class_weight)


def load_checkpoint(path, device="cpu") -> RootRCDModel:
    """A RootRCD checkpoint (dict with "arch" and "model_state_dict") -> model in eval mode on device."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    arch = ckpt["arch"]
    model = RootRCDModel(make_config(arch["d_model"], arch["num_layers"], arch["num_heads"], arch["d_proj"],
                                     arch["patch_size"]),
                         num_classes=arch["num_classes"], time_aligned_rope=arch["time_aligned_rope"])
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval()
