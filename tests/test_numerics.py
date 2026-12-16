import numpy as np
import pytest

from driftscope.numerics import (apply_rope, chunked_matmul, dequantize, f16, kv_int8_stale, perm_for,
                                 quantize_int8_per_col, rope_cos_sin, softmax_fp16_acc, softmax_standard)


def test_f16_rounds_and_returns_float32():
    x = np.array([1.0 + 2.0 ** -12, 3.14159265], dtype=np.float32)
    y = f16(x)
    assert y.dtype == np.float32
    assert y[0] == 1.0                       # below FP16 resolution near 1.0
    assert abs(y[1] - 3.14159265) < 2e-3


def test_perm_is_deterministic_valid_and_seed_dependent():
    a, b = perm_for(3, 1, "wq", 64), perm_for(3, 1, "wq", 64)
    assert np.array_equal(a, b)
    assert sorted(a.tolist()) == list(range(64))
    assert not np.array_equal(a, perm_for(4, 1, "wq", 64))
    assert not np.array_equal(a, perm_for(3, 2, "wq", 64))


def test_chunked_matmul_matches_float64_but_rounding_differs():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 5, 128)).astype(np.float32)
    w = rng.normal(size=(128, 64)).astype(np.float32)
    exact = x.astype(np.float64) @ w.astype(np.float64)
    r1 = chunked_matmul(x, w, 16, perm_for(1, 0, "t", 128))
    r2 = chunked_matmul(x, w, 128, perm_for(2, 0, "t", 128))
    assert r1.dtype == np.float32
    assert np.allclose(r1, exact, rtol=1e-4, atol=1e-4)
    assert np.allclose(r2, exact, rtol=1e-4, atol=1e-4)
    assert not np.array_equal(r1, r2)        # a different reduction order rounds differently


@pytest.mark.parametrize("block", [None, 16, 64])
def test_softmax_rows_sum_to_one_and_blocks_agree(block):
    rng = np.random.default_rng(1)
    s = rng.normal(size=(3, 4, 40, 40)).astype(np.float32)
    s[..., 30:] = -np.inf
    p = softmax_standard(s, block)
    assert np.allclose(p.sum(-1), 1.0, atol=1e-5)
    assert np.all(p[..., 30:] == 0)
    assert np.allclose(p, softmax_standard(s), atol=1e-6)


def test_buggy_softmax_error_grows_with_length():
    rng = np.random.default_rng(0)
    errs = []
    for t in (32, 128, 512):
        s = rng.normal(size=(16, t)).astype(np.float32)
        errs.append(np.abs(softmax_fp16_acc(s).sum(-1) - 1).mean())
    assert errs[0] < errs[1] < errs[2]
    assert errs[2] > 100 * np.abs(softmax_standard(s).sum(-1) - 1).mean()


def test_rope_depends_only_on_relative_position():
    hd = 16
    q = np.tile(np.random.default_rng(2).normal(size=(1, 1, 1, hd)), (1, 200, 1, 1))
    pos = np.arange(200)[None, :]
    cos, sin = rope_cos_sin(pos, hd, 10000.0)
    qr = apply_rope(q, cos, sin)[0, :, 0]    # same vector at every position, rotated
    assert abs(qr[5] @ qr[3] - qr[105] @ qr[103]) < 1e-9
    assert abs(qr[5] @ qr[3] - qr[5] @ qr[5]) > 1e-3   # and genuinely varies with distance


def test_rope_wrap_changes_only_late_positions():
    pos = np.arange(300)[None, :]
    c1, _ = rope_cos_sin(pos, 16, 10000.0)
    c2, _ = rope_cos_sin(pos % 192, 16, 10000.0)
    assert np.array_equal(c1[0, :192], c2[0, :192])
    assert not np.allclose(c1[0, 192:], c2[0, 192:])


def test_int8_quantization_error_bound_and_range():
    w = np.random.default_rng(3).normal(size=(64, 32))
    q, sc = quantize_int8_per_col(w)
    assert q.dtype == np.int8 and q.min() >= -127 and q.max() <= 127
    assert np.all(np.abs(dequantize(q, sc) - w) <= sc / 2 + 1e-6)
    q0, s0 = quantize_int8_per_col(np.zeros((4, 3)))   # all-zero columns must not divide by zero
    assert np.all(dequantize(q0, s0) == 0)


def test_stale_kv_scale_clips_later_larger_values():
    k = np.ones((1, 64, 2, 8), dtype=np.float32)
    k[0, 16:] = 10.0
    out = kv_int8_stale(k, np.array([0]), 16)
    assert np.abs(out[0, :16] - 1.0).max() < 1e-6
    assert np.allclose(out[0, 16:], 1.0, atol=1e-5)    # clipped to the stale maximum
