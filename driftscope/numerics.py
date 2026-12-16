"""Low-level numerics: rounding, chunked accumulation, softmax variants, quantizers.

Python floats are used for scalar constants so NumPy 2 keeps float32 arrays in float32.
"""
import zlib
from functools import lru_cache

import numpy as np


def f16(x):
    """Round to float16 and return float32 (models storing activations in FP16)."""
    return x.astype(np.float16).astype(np.float32)


@lru_cache(maxsize=None)
def perm_for(seed, layer, op, k):
    """Deterministic permutation of the reduction axis for (seed, layer, op).

    Derived from the arguments only (not from call order), so two runs that share a
    variant seed use identical reduction orders layer by layer.
    """
    key = [int(seed), int(layer) + 1, zlib.crc32(op.encode()) & 0xFFFFFFFF]
    return np.random.default_rng(key).permutation(k)


def chunked_matmul(x, w, chunk, perm=None):
    """x @ w with the reduction axis permuted and summed chunk by chunk.

    Mathematically identical to x @ w; in float32 the rounding differs with the order,
    which emulates harmless run-to-run variation (batch size, thread count, kernel choice).
    """
    if perm is not None:
        x = x[..., perm]
        w = w[perm]
    k = w.shape[0]
    out = None
    for k0 in range(0, k, chunk):
        part = x[..., k0:k0 + chunk] @ w[k0:k0 + chunk]
        out = part if out is None else out + part
    return out


def rmsnorm(x, w, eps):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_cos_sin(pos, head_dim, base):
    """cos/sin tables for integer positions pos of shape (B, T) -> (B, T, head_dim/2)."""
    half = head_dim // 2
    inv = base ** (-np.arange(half, dtype=np.float64) / half)
    ang = pos[..., None].astype(np.float64) * inv
    return np.cos(ang), np.sin(ang)


def apply_rope(x, cos, sin):
    """Rotate-half RoPE. x: (B, T, H, hd); cos/sin: (B, T, hd/2)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[:, :, None, :].astype(x.dtype)
    s = sin[:, :, None, :].astype(x.dtype)
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def blocked_sum(e, block):
    """Sum over the last axis in blocks (a different but valid summation order)."""
    n = e.shape[-1]
    total = None
    for i in range(0, n, block):
        part = e[..., i:i + block].sum(axis=-1)
        total = part if total is None else total + part
    return total


def softmax_standard(s, block=None):
    m = s.max(axis=-1, keepdims=True)
    e = np.exp(s - m)
    d = e.sum(axis=-1) if block is None else blocked_sum(e, block)
    return e / d[..., None]


def softmax_fp16_acc(s):
    """BUGGY softmax: the denominator is accumulated key by key in FP16.

    Small terms are rounded away once the running sum is large, so the (small) error
    grows with the number of keys, i.e. with sequence length.
    """
    m = s.max(axis=-1, keepdims=True)
    e = np.exp(s - m)
    acc = np.zeros(e.shape[:-1], dtype=np.float16)
    for j in range(e.shape[-1]):
        acc = (acc.astype(np.float32) + e[..., j]).astype(np.float16)
    d = acc.astype(np.float32)
    return e / d[..., None]


def quantize_int8_per_col(w):
    """Symmetric per-output-channel INT8 quantization of a (K, N) weight matrix."""
    scale = np.abs(w).max(axis=0) / 127.0
    scale = np.where(scale == 0.0, 1.0, scale)
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale


def dequantize(q, scale):
    return q.astype(np.float32) * scale.astype(np.float32)


def kv_int8_stale(k, pad_left, n_scale_tokens):
    """BUGGY KV-cache INT8 quantization with a stale scale.

    The per-head scale is computed from only the first `n_scale_tokens` valid tokens, so
    later, larger values are clipped. k: (B, T, H, hd) float32.
    """
    out = np.empty_like(k)
    for i in range(k.shape[0]):
        s = int(pad_left[i])
        seg = k[i, s:s + n_scale_tokens]
        m = np.abs(seg).max(axis=(0, 2))
        scale = np.maximum(m, 1e-8) / 127.0
        q = np.clip(np.rint(k[i] / scale[None, :, None]), -127, 127)
        out[i] = (q * scale[None, :, None]).astype(np.float32)
    return out
