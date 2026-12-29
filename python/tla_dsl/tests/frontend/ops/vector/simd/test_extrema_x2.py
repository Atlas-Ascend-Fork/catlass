from __future__ import annotations

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _ub(dtype, count=64):
    return make_fake_tensor(
        dtype, (count,), (1,), addrspace=tla.AddressSpace.ub, origin_shape=(count,), layout_tag=tla.arch.RowMajor
    )


@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64])
@pytest.mark.parametrize("op", [tla.max, tla.min])
@pytest.mark.parametrize("scalar", [False, True])
def test_extremum_keeps_pair_and_zeroes_inactive_lanes(compiler_tlair, dtype, op, scalar):
    @tla.kernel
    def apply(src: tla.Tensor, other: tla.Tensor, dst: tla.Tensor, count: tla.Int32):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                params = tla.params.NormalLoadParams(length=tla.arch.VLx2)
                mask, _ = tla.update_mask(count, dtype=dtype, length=tla.arch.VLx2)
                x = src.load(params)
                if tla.const_expr(scalar):
                    y = dtype(5)
                else:
                    y = other.load(params)
                result = op(x, y, mask=mask)
                dst.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=tla.arch.VLx2))

    ir = compiler_tlair(apply, type_args=(_ub(dtype), _ub(dtype), _ub(dtype), tla.Int32(40)))
    assert ('"gt"' if op is tla.max else '"lt"') in ir
    assert ir.count('"tla.where"') == 2
    assert '"tla.store_x2"' in ir


@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64])
@pytest.mark.parametrize("op", [tla.max, tla.min])
def test_extremum_accepts_integer_scalar_cast(compiler_tlair, dtype, op):
    @tla.kernel
    def apply(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                params = tla.params.NormalLoadParams(length=tla.arch.VLx2)
                mask, _ = tla.update_mask(40, dtype=dtype, length=tla.arch.VLx2)
                value = src.load(params)
                cutoff = tla.cast(0.0, dtype)
                result = op(value, cutoff, mask=mask)
                dst.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=tla.arch.VLx2))

    ir = compiler_tlair(apply, type_args=(_ub(dtype), _ub(dtype)))
    assert ('"gt"' if op is tla.max else '"lt"') in ir
    assert '"tla.store_x2"' in ir


@pytest.mark.parametrize("op", [tla.abs, tla.neg, tla.relu])
def test_unary_returns_a_signed_pair(compiler_tlair, op):
    @tla.kernel
    def apply(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                val = src.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
                active, _ = tla.update_mask(40, dtype=tla.Int64, length=tla.arch.VLx2)
                result = op(val, mask=active)
                dst.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int64, length=tla.arch.VLx2))

    ir = compiler_tlair(apply, type_args=(_ub(tla.Int64), _ub(tla.Int64)))
    assert '!tla.vector_x2<i64>' in ir
    assert '"tla.store_x2"' in ir
