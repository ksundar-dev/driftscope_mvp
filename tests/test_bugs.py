import numpy as np
import pytest

from driftscope.device import Bug, DeviceConfig, Variant
from driftscope.model import forward
from driftscope.sweep import Setting

V = Variant(seed=11, chunk=32, softmax_block=64)
BUGS = {"norm": 1, "softmax": 2, "kv_cache": 0, "rope": 3, "mask": 2}


def run(engine, cfg, setting):
    from driftscope.device import DevicePolicy
    b = engine.batches[setting][0]
    return forward(DevicePolicy(engine.W, cfg), b, engine.mcfg)


def test_unknown_bug_kind_rejected():
    with pytest.raises(ValueError):
        Bug("bogus", 0)


@pytest.mark.parametrize("kind", ["norm", "softmax", "kv_cache", "mask"])
def test_outputs_identical_before_the_bug_layer_and_different_from_it(small_engine, kind):
    layer = BUGS[kind]
    s = Setting(32, 4)   # batched, padded: every bug here has an effect
    clean = run(small_engine, DeviceConfig(V), s)
    bug = run(small_engine, DeviceConfig(V, (Bug(kind, layer),)), s)
    for l in range(layer):
        assert np.array_equal(clean.layers[l], bug.layers[l]), f"{kind}: layer {l} should be untouched"
    assert not np.array_equal(clean.layers[layer], bug.layers[layer])


def test_mask_bug_has_no_effect_without_padding(small_engine):
    s = Setting(32, 1)
    clean = run(small_engine, DeviceConfig(V), s)
    bug = run(small_engine, DeviceConfig(V, (Bug("mask", 2),)), s)
    assert np.array_equal(clean.logits, bug.logits)


def test_rope_bug_only_matters_beyond_the_wrap_point(small_engine):
    short, long_ = Setting(32, 1), Setting(256, 1)
    assert np.array_equal(run(small_engine, DeviceConfig(V), short).logits,
                          run(small_engine, DeviceConfig(V, (Bug("rope", 3),)), short).logits)
    a = run(small_engine, DeviceConfig(V), long_)
    b = run(small_engine, DeviceConfig(V, (Bug("rope", 3),)), long_)
    assert np.array_equal(a.layers[2], b.layers[2])
    assert not np.array_equal(a.layers[3], b.layers[3])


@pytest.mark.parametrize("kind", ["norm", "softmax", "kv_cache", "mask"])
def test_switching_the_buggy_op_back_restores_the_clean_build_exactly(small_engine, kind):
    layer = BUGS[kind]
    s = Setting(32, 4)
    clean = run(small_engine, DeviceConfig(V), s)
    fixed = run(small_engine, DeviceConfig(V, (Bug(kind, layer),)).with_overrides({(kind, layer)}), s)
    assert np.array_equal(clean.logits, fixed.logits)
    for a, b in zip(clean.layers, fixed.layers):
        assert np.array_equal(a, b)


def test_switching_back_a_different_op_does_not_restore(small_engine):
    s = Setting(32, 4)
    clean = run(small_engine, DeviceConfig(V), s)
    wrong = run(small_engine, DeviceConfig(V, (Bug("mask", 2),)).with_overrides({("norm", l) for l in range(4)}), s)
    assert not np.array_equal(clean.logits, wrong.logits)


def test_harmless_variants_change_rounding_only(small_engine):
    s = Setting(32, 1)
    a = run(small_engine, DeviceConfig(Variant(1, 16, 16)), s)
    b = run(small_engine, DeviceConfig(Variant(2, 128, 128)), s)
    assert not np.array_equal(a.logits, b.logits)
    rel = np.linalg.norm(a.final - b.final) / np.linalg.norm(a.final)
    assert rel < 1e-3
