"""Sweep engine: run builds over a grid of settings, calibrate noise floors, gate, localize.

Two comparators are supported:
  parity      candidate vs the float64 reference (the "GPU parity" question)
  regression  candidate vs the last-known-good device build (the "did this release change
              behavior" question)

For each comparator the noise floor of every metric, at every setting, is measured from
harmless variations of the *known-good* build (different reduction order, chunk size and
softmax block size). A candidate is flagged where a metric exceeds its floor.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np

from .device import DeviceConfig, DevicePolicy, RefPolicy, Variant
from .metrics import Accumulator, flat_metrics, metric_keys
from .model import Batch, ModelConfig, Weights, forward

COMPARATORS = ("parity", "regression")
DEFAULT_VARIANT = Variant(seed=0, chunk=32, softmax_block=64)
LENGTH_OFFSETS = (0, 5, 13, 29)   # four sequences per setting, of slightly different lengths
MIN_LEN = 8
TINY = 1e-12


@dataclass(frozen=True)
class Setting:
    T: int   # length of the longest sequence
    B: int   # batch size (B=1 runs each sequence alone; B=4 left-pads them into one batch)

    def label(self):
        return f"T={self.T}, B={self.B}"


DEFAULT_SETTINGS = tuple(Setting(t, b) for t in (32, 128, 256, 512) for b in (1, 4))


def make_sequences(mcfg: ModelConfig, t: int, data_seed: int = 0):
    rng = np.random.default_rng([int(data_seed), int(t)])
    lengths = [max(MIN_LEN, t - o) for o in LENGTH_OFFSETS]
    return [rng.integers(1, mcfg.vocab, size=n) for n in lengths]   # token 0 is reserved for padding


def make_batches(seqs, b: int):
    if b == 1:
        return [Batch(s[None, :].astype(np.int64), np.zeros(1, dtype=np.int64)) for s in seqs]
    if len(seqs) % b != 0:
        raise ValueError("number of sequences must be divisible by the batch size")
    out = []
    for g in range(0, len(seqs), b):
        group = seqs[g:g + b]
        t = max(len(s) for s in group)
        tok = np.zeros((len(group), t), dtype=np.int64)
        pad = np.zeros(len(group), dtype=np.int64)
        for i, s in enumerate(group):
            tok[i, t - len(s):] = s
            pad[i] = t - len(s)
        out.append(Batch(tok, pad))
    return out


CHUNKS = (16, 32, 64, 128)
BLOCKS = (16, 32, 64, 128)
VARIANT_GRID = tuple((c, b) for c in CHUNKS for b in BLOCKS)   # 16 harmless combinations


def make_variants(n, base_seed=1):
    """n harmless variations that cycle through every (chunk, softmax block) combination.

    The noise floor is only trustworthy if the calibration set spans the space of harmless
    variations, so combinations are enumerated systematically and each repeat gets a new
    reduction-order seed.
    """
    return [Variant(seed=base_seed + i, chunk=VARIANT_GRID[i % len(VARIANT_GRID)][0],
                    softmax_block=VARIANT_GRID[i % len(VARIANT_GRID)][1]) for i in range(n)]


class Engine:
    """Holds the model, the test inputs, and cached comparator outputs."""

    def __init__(self, mcfg: ModelConfig = None, settings=DEFAULT_SETTINGS, data_seed=0,
                 default_variant: Variant = DEFAULT_VARIANT):
        self.mcfg = mcfg or ModelConfig()
        self.W = Weights(self.mcfg)
        self.settings = tuple(settings)
        self.default_variant = default_variant
        self.batches = {s: make_batches(make_sequences(self.mcfg, s.T, data_seed), s.B)
                        for s in self.settings}
        self.t_max = max(s.T for s in self.settings)
        self._ref = {}
        self._good = {}

    @property
    def n_layers(self):
        return self.mcfg.n_layers

    def keys(self):
        return metric_keys(self.n_layers)

    def run(self, cfg: DeviceConfig, s: Setting):
        pol = DevicePolicy(self.W, cfg)
        return [forward(pol, b, self.mcfg) for b in self.batches[s]]

    def ref_outs(self, s):
        if s not in self._ref:
            pol = RefPolicy(self.W)
            self._ref[s] = [forward(pol, b, self.mcfg) for b in self.batches[s]]
        return self._ref[s]

    def good_outs(self, s):
        if s not in self._good:
            self._good[s] = self.run(DeviceConfig(self.default_variant), s)
        return self._good[s]

    def comparator_outs(self, comp, s):
        if comp == "parity":
            return self.ref_outs(s)
        if comp == "regression":
            return self.good_outs(s)
        raise ValueError(comp)

    def measure(self, outs, comp, s):
        acc = Accumulator(self.n_layers, self.t_max)
        for c, r, b in zip(outs, self.comparator_outs(comp, s), self.batches[s]):
            acc.add(c, r, b)
        return acc.result()

    def evaluate(self, cfg: DeviceConfig, settings=None, comparators=COMPARATORS):
        """Run one build over the sweep. Returns {comp: {setting: metric result}}."""
        settings = self.settings if settings is None else tuple(settings)
        out = {c: {} for c in comparators}
        for s in settings:
            outs = self.run(cfg, s)
            for c in comparators:
                out[c][s] = self.measure(outs, c, s)
        return out


# ----------------------------------------------------------------------------- floors

def robust_upper(vals, k, delta, mad_scale=1.4826):
    """Upper tolerance bound: median + max(k robust sigmas, delta x median)."""
    vals = np.asarray(vals, dtype=np.float64)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    upper = med + max(k * mad_scale * mad, delta * med)
    return med, mad, max(upper, TINY)


@dataclass
class Floors:
    k: float
    delta: float
    n_variants: int
    keys: dict = field(default_factory=dict)   # (comp, setting) -> {key: (median, mad, upper)}
    pos: dict = field(default_factory=dict)    # (comp, setting) -> {"med": arr, "upper": arr}


def build_floors(evals, n_layers, k=5.0, delta=0.10):
    """evals: list of Engine.evaluate() results for harmless variants of the known-good build."""
    floors = Floors(k=k, delta=delta, n_variants=len(evals))
    comps = list(evals[0].keys())
    for comp in comps:
        for s in evals[0][comp].keys():
            flats = [flat_metrics(e[comp][s], n_layers) for e in evals]
            floors.keys[(comp, s)] = {
                key: robust_upper([f[key] for f in flats], k, delta) for key in flats[0]
            }
            stack = np.stack([e[comp][s]["rel_pos"] for e in evals])   # (V, n_arr, T)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(stack, axis=0)
                mad = np.nanmedian(np.abs(stack - med[None]), axis=0)
            upper = med + np.maximum(k * 1.4826 * mad, delta * med)
            floors.pos[(comp, s)] = {"med": med, "upper": upper}
    return floors


def calibrate(engine: Engine, variants, k=5.0, delta=0.10, comparators=COMPARATORS):
    evals = [engine.evaluate(DeviceConfig(v), comparators=comparators) for v in variants]
    return build_floors(evals, engine.n_layers, k=k, delta=delta), evals


# ----------------------------------------------------------------------------- gate

def gate(floors: Floors, comp, per_setting, n_layers):
    """Compare each setting's metrics to its noise floor.

    Returns {setting: {"ratios": {key: value/upper}, "ratio_max", "worst_key", "flagged"}}.
    """
    out = {}
    for s, res in per_setting.items():
        flat = flat_metrics(res, n_layers)
        fl = floors.keys[(comp, s)]
        ratios = {key: flat[key] / fl[key][2] for key in flat}
        worst = max(ratios, key=ratios.get)
        out[s] = {"ratios": ratios, "values": flat, "ratio_max": ratios[worst],
                  "worst_key": worst, "flagged": bool(ratios[worst] > 1.0)}
    return out


def release_flagged(gate_out):
    return any(v["flagged"] for v in gate_out.values())


def localize(floors: Floors, comp, per_setting, gate_out, n_layers, run_len=4):
    """Where does the deviation first leave the noise floor?

    Picks the most-deviating flagged setting, the first layer whose output exceeds its floor,
    and the first run of `run_len` consecutive token positions that exceed the per-position floor.
    """
    flagged = [s for s, v in gate_out.items() if v["flagged"]]
    if not flagged:
        return None
    s_star = max(flagged, key=lambda s: gate_out[s]["ratio_max"])
    ratios = gate_out[s_star]["ratios"]
    first_layer = n_layers   # index n_layers means "only the final output / logits exceeded"
    for l in range(n_layers):
        if ratios[f"rel_{l}"] > 1.0:
            first_layer = l
            break
    cand = per_setting[s_star]["rel_pos"][first_layer]
    upper = floors.pos[(comp, s_star)]["upper"][first_layer]
    exceed = np.where(np.isnan(cand) | np.isnan(upper), False, cand > upper)
    onset = None
    for p in range(len(exceed) - run_len + 1):
        if exceed[p:p + run_len].all():
            onset = int(p)
            break
    return {"setting": s_star, "first_layer": int(first_layer), "onset_position": onset,
            "ratio_max": float(gate_out[s_star]["ratio_max"]),
            "worst_key": gate_out[s_star]["worst_key"]}


# ----------------------------------------------------------------------------- fixed baselines

def fixed_scores(evaluation, n_layers):
    """Scores for the two fixed-threshold baselines (larger = more suspicious).

    cos_deficit : max over settings and layers of (1 - cosine vs the reference).
                  Rule "flag if cosine < T" is the same as "cos_deficit > 1 - T".
    rel_vs_good : max over settings and layers of relative error vs the last-known-good build.
                  Rule "flag if relative error > T".
    """
    cos_def = max(float(1.0 - res["cos"].min()) for res in evaluation["parity"].values())
    rel_good = max(float(res["rel"].max()) for res in evaluation["regression"].values())
    return {"cos_deficit": cos_def, "rel_vs_good": rel_good}
