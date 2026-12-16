import numpy as np

from driftscope.device import Bug, DeviceConfig, DevicePolicy, RefPolicy, Variant
from driftscope.model import Batch, ModelConfig, Weights, forward
from driftscope.sweep import make_batches, make_sequences

MC = ModelConfig()
W = Weights(MC)


def _rel(a, b):
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)


def test_reference_is_deterministic():
    tok = np.random.default_rng(0).integers(1, MC.vocab, size=(1, 40))
    b = Batch(tok, np.zeros(1, dtype=int))
    o1, o2 = forward(RefPolicy(W), b, MC), forward(RefPolicy(W), b, MC)
    assert np.array_equal(o1.logits, o2.logits)


def test_reference_is_causal():
    rng = np.random.default_rng(1)
    tok = rng.integers(1, MC.vocab, size=(1, 50))
    tok2 = tok.copy()
    tok2[0, 30] = (tok2[0, 30] % (MC.vocab - 1)) + 1 if tok2[0, 30] != 1 else 2
    o1 = forward(RefPolicy(W), Batch(tok, np.zeros(1, dtype=int)), MC)
    o2 = forward(RefPolicy(W), Batch(tok2, np.zeros(1, dtype=int)), MC)
    for a, b in zip(o1.layers, o2.layers):
        assert np.array_equal(a[0, :30], b[0, :30])      # earlier positions unchanged
        assert not np.array_equal(a[0, 30:], b[0, 30:])  # later positions change


def test_left_padded_batch_matches_single_sequences_in_float64():
    """Validates the padding mask and sequence-local positions of the reference."""
    seqs = make_sequences(MC, 48)
    singles = make_batches(seqs, 1)
    padded = make_batches(seqs, 4)[0]
    out_b = forward(RefPolicy(W), padded, MC)
    for i, sb in enumerate(singles):
        out_s = forward(RefPolicy(W), sb, MC)
        s = int(padded.pad_left[i])
        for lb, ls in zip(out_b.layers + [out_b.final], out_s.layers + [out_s.final]):
            assert np.allclose(lb[i, s:], ls[0], atol=1e-9)
        assert np.allclose(out_b.logits[i, s:], out_s.logits[0], atol=1e-8)


def test_clean_device_is_close_to_reference_and_finite():
    b = make_batches(make_sequences(MC, 64), 4)[0]
    ref = forward(RefPolicy(W), b, MC)
    dev = forward(DevicePolicy(W, DeviceConfig(Variant(5, 32, 64))), b, MC)
    for a, r in zip(dev.layers + [dev.final], ref.layers + [ref.final]):
        assert np.isfinite(a).all()
        valid = [i for i in range(a.shape[0])]
        rel = np.mean([_rel(a[i, int(b.pad_left[i]):], r[i, int(b.pad_left[i]):]).mean() for i in valid])
        assert 1e-4 < rel < 0.03            # visibly quantized, but a faithful emulation


def test_all_bug_builds_stay_finite():
    for kind, layer in (("norm", 1), ("softmax", 2), ("kv_cache", 0), ("rope", 3), ("mask", 2)):
        b = make_batches(make_sequences(MC, 256), 4)[0]
        o = forward(DevicePolicy(W, DeviceConfig(Variant(1, 32, 64), (Bug(kind, layer),))), b, MC)
        assert np.isfinite(o.logits).all() and all(np.isfinite(x).all() for x in o.layers), kind
