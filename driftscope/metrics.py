"""Deviation metrics between a candidate run and a comparator run.

All metrics are computed over *valid* (non-pad) token positions only, in float64.
Arrays are indexed 0..n_layers-1 for layer outputs and n_layers for the final-norm output.
"""
import numpy as np


def metric_keys(n_layers):
    """Keys used by the noise-floor gate, in a fixed order."""
    return [f"rel_{i}" for i in range(n_layers)] + ["rel_final", "kl"]


def _log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


class Accumulator:
    """Accumulates metrics over one or more batches of the same setting."""

    def __init__(self, n_layers, t_max):
        self.n_arr = n_layers + 1
        self.n_layers = n_layers
        self.t_max = t_max
        self.n_tok = 0
        self.rel_sum = np.zeros(self.n_arr)
        self.cos_sum = np.zeros(self.n_arr)
        self.kl_sum = 0.0
        self.pos_sum = np.zeros((self.n_arr, t_max))
        self.pos_cnt = np.zeros(t_max)

    def add(self, cand, comp, batch):
        arrs_c = list(cand.layers) + [cand.final]
        arrs_r = list(comp.layers) + [comp.final]
        for i in range(batch.tokens.shape[0]):
            s = int(batch.pad_left[i])
            n = batch.tokens.shape[1] - s
            for a_idx, (ac, ar) in enumerate(zip(arrs_c, arrs_r)):
                a = ac[i, s:].astype(np.float64)
                r = ar[i, s:].astype(np.float64)
                rel = np.linalg.norm(a - r, axis=-1) / np.maximum(np.linalg.norm(r, axis=-1), 1e-30)
                cos = (a * r).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(r, axis=-1), 1e-30)
                self.rel_sum[a_idx] += rel.sum()
                self.cos_sum[a_idx] += cos.sum()
                self.pos_sum[a_idx, :n] += rel
            lp = _log_softmax(comp.logits[i, s:].astype(np.float64))
            lq = _log_softmax(cand.logits[i, s:].astype(np.float64))
            self.kl_sum += float((np.exp(lp) * (lp - lq)).sum())
            self.pos_cnt[:n] += 1
            self.n_tok += n

    def result(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            rel_pos = np.where(self.pos_cnt[None, :] > 0, self.pos_sum / self.pos_cnt[None, :], np.nan)
        return {
            "rel": self.rel_sum / self.n_tok,
            "cos": self.cos_sum / self.n_tok,
            "kl": self.kl_sum / self.n_tok,
            "rel_pos": rel_pos,
        }


def flat_metrics(res, n_layers):
    """Flatten an Accumulator result into {key: float} for the gate."""
    out = {f"rel_{i}": float(res["rel"][i]) for i in range(n_layers)}
    out["rel_final"] = float(res["rel"][n_layers])
    out["kl"] = float(res["kl"])
    return out
