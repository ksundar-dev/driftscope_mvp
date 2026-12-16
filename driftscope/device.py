"""Numerics policies: the float64 reference and an emulated INT8/FP16 accelerator.

The emulated device ("known-good build") stores weights as per-channel INT8, activations
as FP16, and accumulates matrix products in float32 in a configurable order. Harmless
variations (reduction order, chunk size, softmax block size) change only the rounding.

Five bugs can be injected, each into one chosen layer:
  norm      RMSNorm epsilon is 1e-2 instead of 1e-6
  softmax   attention denominator accumulated in FP16 (a small error that grows with sequence length)
  kv_cache  INT8 KV cache whose scale is computed from the first 16 tokens only
  rope      position index wraps modulo 192 (a cache-length bug)
  mask      the padding mask is ignored (only matters for left-padded batches)

An *ablation* switches one (op, layer) back to the correct implementation. This stands in
for "run that kernel in reference precision" on a real device.
"""
from dataclasses import dataclass, field

import numpy as np

from .model import Weights
from .numerics import (chunked_matmul, dequantize, f16, kv_int8_stale, perm_for,
                       quantize_int8_per_col, rmsnorm, softmax_fp16_acc, softmax_standard)

EPS_GOOD = 1e-6
EPS_BUG = 1e-2
ROPE_WRAP = 192
KV_SCALE_TOKENS = 16
OPS = ("norm", "softmax", "kv_cache", "rope", "mask")

OP_DESCRIPTIONS = {
    "norm": "RMSNorm epsilon / normalization numerics",
    "softmax": "attention softmax numerics (denominator accumulation)",
    "kv_cache": "KV-cache storage and quantization scale",
    "rope": "rotary position indices",
    "mask": "attention padding mask",
}


@dataclass(frozen=True)
class Variant:
    """A harmless variation: it changes rounding, never the math."""
    seed: int = 0
    chunk: int = 32
    softmax_block: int = 64


@dataclass(frozen=True)
class Bug:
    kind: str
    layer: int

    def __post_init__(self):
        if self.kind not in OPS:
            raise ValueError(f"unknown bug kind {self.kind!r}; expected one of {OPS}")


@dataclass(frozen=True)
class DeviceConfig:
    variant: Variant = field(default_factory=Variant)
    bugs: tuple = ()
    overrides: frozenset = frozenset()   # {(op, layer)} switched back to the correct implementation

    def bug_active(self, op, layer):
        if (op, layer) in self.overrides:
            return False
        return any(b.kind == op and b.layer == layer for b in self.bugs)

    def with_overrides(self, extra):
        return DeviceConfig(self.variant, self.bugs, frozenset(self.overrides) | frozenset(extra))

    def with_variant(self, variant):
        return DeviceConfig(variant, self.bugs, self.overrides)


class RefPolicy:
    """Float64 golden reference. Standard softmax, exact positions, correct mask."""
    neg_inf = -np.inf

    def __init__(self, w: Weights):
        self.w = w

    def embed(self, tokens):
        return self.w.emb[tokens]

    def store(self, x):
        return x

    def norm(self, x, which, layer):
        if which == "final":
            wt = self.w.final_norm
        else:
            wt = self.w.layers[layer]["attn_norm" if which == "attn" else "mlp_norm"]
        return rmsnorm(x, wt, EPS_GOOD)

    def linear(self, x, name, layer):
        wt = self.w.lm_head if name == "lm_head" else self.w.layers[layer][name]
        return x @ wt

    def rope_positions(self, pos, layer):
        return pos

    def kv(self, k, v, layer, batch):
        return k, v

    def ignore_key_mask(self, layer):
        return False

    def softmax(self, scores, layer):
        return softmax_standard(scores)


def device_weights(w: Weights):
    """INT8-quantized, dequantized-to-float32 copies of the weights (cached on w)."""
    cached = getattr(w, "_device_cache", None)
    if cached is not None:
        return cached

    def qd(mat):
        q, s = quantize_int8_per_col(mat)
        return dequantize(q, s)

    cache = {
        "emb": w.emb.astype(np.float32),
        "final_norm": w.final_norm.astype(np.float32),
        "lm_head": qd(w.lm_head),
        "layers": [],
    }
    for lay in w.layers:
        entry = {name: qd(lay[name]) for name in ("wq", "wk", "wv", "wo", "wg", "wu", "wd")}
        entry["attn_norm"] = lay["attn_norm"].astype(np.float32)
        entry["mlp_norm"] = lay["mlp_norm"].astype(np.float32)
        cache["layers"].append(entry)
    w._device_cache = cache
    return cache


class DevicePolicy:
    """Emulated INT8-weight / FP16-activation accelerator with optional bugs."""
    neg_inf = np.float32(-np.inf)

    def __init__(self, w: Weights, cfg: DeviceConfig):
        self.w = w
        self.cfg = cfg
        self.dw = device_weights(w)

    def embed(self, tokens):
        return f16(self.dw["emb"][tokens])

    def store(self, x):
        return f16(x)

    def norm(self, x, which, layer):
        if which == "final":
            return rmsnorm(x, self.dw["final_norm"], EPS_GOOD)
        eps = EPS_BUG if self.cfg.bug_active("norm", layer) else EPS_GOOD
        wt = self.dw["layers"][layer]["attn_norm" if which == "attn" else "mlp_norm"]
        return rmsnorm(x, wt, eps)

    def linear(self, x, name, layer):
        wt = self.dw["lm_head"] if name == "lm_head" else self.dw["layers"][layer][name]
        lay_key = -1 if layer is None else layer
        perm = perm_for(self.cfg.variant.seed, lay_key, name, wt.shape[0])
        return chunked_matmul(x.astype(np.float32, copy=False), wt, self.cfg.variant.chunk, perm)

    def rope_positions(self, pos, layer):
        if self.cfg.bug_active("rope", layer):
            return pos % ROPE_WRAP
        return pos

    def kv(self, k, v, layer, batch):
        if self.cfg.bug_active("kv_cache", layer):
            return (kv_int8_stale(k, batch.pad_left, KV_SCALE_TOKENS),
                    kv_int8_stale(v, batch.pad_left, KV_SCALE_TOKENS))
        return f16(k), f16(v)

    def ignore_key_mask(self, layer):
        return self.cfg.bug_active("mask", layer)

    def softmax(self, scores, layer):
        if self.cfg.bug_active("softmax", layer):
            return softmax_fp16_acc(scores)
        return softmax_standard(scores, self.cfg.variant.softmax_block)
