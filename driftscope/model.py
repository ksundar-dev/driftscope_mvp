"""A small Llama-style decoder (RMSNorm, RoPE, SwiGLU) in NumPy with seeded random weights.

The forward pass is written once and driven by a *policy* object that decides the numerics
(float64 reference or an emulated INT8/FP16 accelerator, with optional injected bugs).
Writing it once guarantees the reference and the device run the same architecture.
"""
from dataclasses import dataclass

import numpy as np

from .numerics import apply_rope, rope_cos_sin, silu


@dataclass(frozen=True)
class ModelConfig:
    vocab: int = 512
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    rope_base: float = 10000.0
    seed: int = 0
    head_gain: float = 4.0
    n_outlier_channels: int = 4
    outlier_scale: float = 6.0


class Weights:
    """Float64 'golden' weights. Quantized copies are built by the device policy."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        d, ff, v = cfg.d_model, cfg.d_ff, cfg.vocab
        emb = rng.normal(0.0, 1.0, (v, d))
        # A few large-magnitude channels, as seen in real LLM activations.
        idx = rng.choice(d, cfg.n_outlier_channels, replace=False)
        emb[:, idx] *= cfg.outlier_scale
        self.emb = emb
        self.layers = []
        for _ in range(cfg.n_layers):
            self.layers.append({
                "attn_norm": 1.0 + 0.1 * rng.normal(size=d),
                "wq": rng.normal(0.0, d ** -0.5, (d, d)),
                "wk": rng.normal(0.0, d ** -0.5, (d, d)),
                "wv": rng.normal(0.0, d ** -0.5, (d, d)),
                "wo": rng.normal(0.0, d ** -0.5, (d, d)),
                "mlp_norm": 1.0 + 0.1 * rng.normal(size=d),
                "wg": rng.normal(0.0, d ** -0.5, (d, ff)),
                "wu": rng.normal(0.0, d ** -0.5, (d, ff)),
                "wd": rng.normal(0.0, ff ** -0.5, (ff, d)),
            })
        self.final_norm = 1.0 + 0.1 * rng.normal(size=d)
        self.lm_head = rng.normal(0.0, d ** -0.5, (d, v)) * cfg.head_gain


@dataclass
class Batch:
    """Left-padded batch. tokens: (B, T) int; pad_left: (B,) number of pad slots per row."""
    tokens: np.ndarray
    pad_left: np.ndarray

    @property
    def shape(self):
        return self.tokens.shape

    def lengths(self):
        return self.tokens.shape[1] - self.pad_left

    def positions(self):
        """Sequence-local positions: 0 at the first real token of each row."""
        t = self.tokens.shape[1]
        return np.maximum(np.arange(t)[None, :] - self.pad_left[:, None], 0)

    def key_valid(self):
        t = self.tokens.shape[1]
        return np.arange(t)[None, :] >= self.pad_left[:, None]


@dataclass
class Out:
    layers: list      # output of each transformer layer, each (B, T, d)
    final: np.ndarray  # after the final norm, (B, T, d)
    logits: np.ndarray  # (B, T, vocab)


def forward(policy, batch: Batch, mcfg: ModelConfig) -> Out:
    tokens = batch.tokens
    b, t = tokens.shape
    h, d = mcfg.n_heads, mcfg.d_model
    hd = d // h
    inv_sqrt_hd = 1.0 / float(np.sqrt(hd))

    x = policy.embed(tokens)
    pos = batch.positions()
    key_valid = batch.key_valid()
    causal = np.tril(np.ones((t, t), dtype=bool))
    eye = np.eye(t, dtype=bool)
    layers = []

    for l in range(mcfg.n_layers):
        n1 = policy.norm(x, "attn", l)
        q = policy.linear(n1, "wq", l).reshape(b, t, h, hd)
        k = policy.linear(n1, "wk", l).reshape(b, t, h, hd)
        v = policy.linear(n1, "wv", l).reshape(b, t, h, hd)
        cos, sin = rope_cos_sin(policy.rope_positions(pos, l), hd, mcfg.rope_base)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k, v = policy.kv(k, v, l, batch)

        qh, kh, vh = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
        scores = np.matmul(qh, kh.transpose(0, 1, 3, 2)) * inv_sqrt_hd

        # Pad queries may attend to themselves so no row is fully masked (no NaNs);
        # their outputs are ignored by every metric.
        if policy.ignore_key_mask(l):
            allow = causal[None, None] | eye[None, None]
        else:
            allow = (causal[None, None] & key_valid[:, None, None, :]) | eye[None, None]
        scores = np.where(allow, scores, policy.neg_inf)

        probs = policy.softmax(scores, l)
        att = np.matmul(probs, vh).transpose(0, 2, 1, 3).reshape(b, t, d)
        x = policy.store(x + policy.linear(att, "wo", l))

        n2 = policy.norm(x, "mlp", l)
        g = policy.linear(n2, "wg", l)
        u = policy.linear(n2, "wu", l)
        x = policy.store(x + policy.linear(silu(g) * u, "wd", l))
        layers.append(x)

    xf = policy.norm(x, "final", None)
    logits = policy.linear(xf, "lm_head", None)
    return Out(layers=layers, final=xf, logits=logits)
