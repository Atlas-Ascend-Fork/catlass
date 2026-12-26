from __future__ import annotations

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _ub(dtype, count=64):
    return make_fake_tensor(
        dtype, (count,), (1,), addrspace=tla.AddressSpace.ub, origin_shape=(count,), layout_tag=tla.arch.RowMajor
    )


@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64])
@pytest.mark.parametrize("form", ["single", "pair", "scalar"])
@pytest.mark.parametrize("op", [tla.shift_left, tla.shift_right])
def test_shift_uses_full_i32_vector_or_i16_scalar(compiler_tlair, dtype, form, op):
    @tla.kernel
    def apply(src: tla.Tensor, shift: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                params = tla.params.NormalLoadParams(length=tla.arch.VLx2)
                value = src.load(params)
                if tla.const_expr(form == "pair"):
                    amount = shift.load(params)
                elif tla.const_expr(form == "single"):
                    amount = shift.load()
                else:
                    amount = tla.Int16(31)
                result = op(value, amount)
                dst.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=tla.arch.VLx2))

    shift = _ub(tla.Int64 if form == "pair" else tla.Int32)
    ir = compiler_tlair(apply, type_args=(_ub(dtype), shift, _ub(dtype)))
    name = op.__name__ + ("s" if form == "scalar" else "")
    shift_ir = next(line for line in ir.splitlines() if f'"tla.{name}"' in line)
    assert (", i16," if form == "scalar" else "!tla.vector<64xi32>") in shift_ir
    assert ('"tla.pack"' in ir) == (form == "pair")


@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64])
@pytest.mark.parametrize("op", [tla.bitwise_not, tla.bitwise_and, tla.bitwise_or, tla.bitwise_xor])
def test_bitwise_keeps_register_pair(compiler_tlair, dtype, op):
    unary = op is tla.bitwise_not

    @tla.kernel
    def apply(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                data = src.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
                active, _ = tla.update_mask(40, dtype=dtype, length=tla.arch.VLx2)
                if tla.const_expr(unary):
                    result = op(data, mask=active)
                else:
                    result = op(data, data, mask=active)
                dst.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=tla.arch.VLx2))

    ir = compiler_tlair(apply, type_args=(_ub(dtype), _ub(dtype)))
    line = next(line for line in ir.splitlines() if f'"tla.{op.__name__}"' in line)
    assert '!tla.mask<64>' in line
    assert line.endswith('!tla.vector_x2<i64>' if dtype is tla.Int64 else '!tla.vector_x2<ui64>')
