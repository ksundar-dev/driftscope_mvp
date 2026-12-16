import numpy as np
import pytest

from driftscope.device import Bug, DeviceConfig
from driftscope.sweep import (Setting, TINY, gate, localize, make_variants, release_flagged, robust_upper)

BUGS = {"norm": 1, "softmax": 2, "kv_cache": 0, "rope": 3, "mask": 2}


def test_robust_upper_uses_margin_when_spread_is_tiny():
    med, mad, up = robust_upper([1.0] * 9, k=5.0, delta=0.10)
    assert med == 1.0 and mad == 0.0 and up == pytest.approx(1.10)


def test_robust_upper_uses_spread_when_it_dominates():
    vals = [1.0, 1.2, 0.8, 1.1, 0.9, 1.0, 1.3, 0.7, 1.0]
    med, mad, up = robust_upper(vals, k=5.0, delta=0.10)
    assert up == pytest.approx(med + 5.0 * 1.4826 * mad)
    assert up > max(vals)


def test_robust_upper_never_zero():
    assert robust_upper([0.0, 0.0, 0.0], 5.0, 0.1)[2] >= TINY


def test_clean_builds_are_not_flagged(small_engine, small_floors):
    for v in make_variants(6, 5000):
        ev = small_engine.evaluate(DeviceConfig(v))
        for comp in ("regression", "parity"):
            g = gate(small_floors, comp, ev[comp], small_engine.n_layers)
            assert not release_flagged(g), (v, comp, {s.label(): round(x["ratio_max"], 2) for s, x in g.items()})


def _flags(engine, floors, kind, comp="regression", vseed=6000):
    cfg = DeviceConfig(make_variants(1, vseed)[0], (Bug(kind, BUGS[kind]),))
    ev = engine.evaluate(cfg)
    g = gate(floors, comp, ev[comp], engine.n_layers)
    return ev, g


def test_each_bug_is_flagged_where_it_has_an_effect_and_only_there(small_engine, small_floors):
    expected = {   # setting -> should the gate flag it?  (regression comparator)
        "norm": {"T=32, B=1": True, "T=32, B=4": True, "T=128, B=1": True, "T=256, B=1": True},
        "kv_cache": {"T=32, B=1": True, "T=32, B=4": True, "T=128, B=1": True, "T=256, B=1": True},
        "mask": {"T=32, B=1": False, "T=32, B=4": True, "T=128, B=1": False, "T=256, B=1": False},
        "rope": {"T=32, B=1": False, "T=32, B=4": False, "T=128, B=1": False, "T=256, B=1": True},
        "softmax": {"T=32, B=1": False, "T=32, B=4": False, "T=128, B=1": True, "T=256, B=1": True},
    }
    for kind, exp in expected.items():
        _, g = _flags(small_engine, small_floors, kind)
        got = {s.label(): v["flagged"] for s, v in g.items()}
        assert got == exp, (kind, got)


def test_localization_finds_the_bug_layer(small_engine, small_floors):
    for kind, layer in BUGS.items():
        ev, g = _flags(small_engine, small_floors, kind)
        loc = localize(small_floors, "regression", ev["regression"], g, small_engine.n_layers)
        assert loc is not None and loc["first_layer"] == layer, (kind, loc)


def test_rope_onset_is_found_at_the_wrap_position(small_engine, small_floors):
    ev, g = _flags(small_engine, small_floors, "rope")
    loc = localize(small_floors, "regression", ev["regression"], g, small_engine.n_layers)
    assert loc["setting"] == Setting(256, 1)
    assert abs(loc["onset_position"] - 192) <= 8


def test_localize_returns_none_when_nothing_is_flagged(small_engine, small_floors):
    ev = small_engine.evaluate(DeviceConfig(make_variants(1, 5100)[0]))
    g = gate(small_floors, "regression", ev["regression"], small_engine.n_layers)
    assert localize(small_floors, "regression", ev["regression"], g, small_engine.n_layers) is None


def test_parity_gate_is_blind_to_bugs_smaller_than_the_legitimate_quantization_error(small_engine, small_floors):
    """A real limitation, kept as a test so nobody claims otherwise: vs the float64 reference the
    INT8 device already deviates ~1%, so a 0.05% bug (softmax) cannot be seen; a large bug (mask) can."""
    _, g_soft = _flags(small_engine, small_floors, "softmax", comp="parity")
    _, g_mask = _flags(small_engine, small_floors, "mask", comp="parity")
    assert not release_flagged(g_soft)
    assert release_flagged(g_mask)
