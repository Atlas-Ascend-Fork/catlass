from __future__ import annotations

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _ub(dtype, count=64):
    return make_fake_tensor(
        dtype, (count,), (1,), addrspace=tla.AddressSpace.ub, origin_shape=(count,), layout_tag=tla.arch.RowMajor
    )


@pytest.mark.parametrize("dtype,subtract", [(tla.Int64, False), (tla.UInt64, False), (tla.Int64, True)])
@pytest.mark.parametrize("masked", [False, True])
def test_compound_keeps_pair(compiler_tlair, dtype, subtract, masked):
    @tla.kernel
    def apply(lhs: tla.Tensor, rhs: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                params = tla.params.NormalLoadParams(length=tla.arch.VLx2)
                x = lhs.load(params)
                y = rhs.load(params)
                active = None
                if tla.const_expr(masked):
                    active, _ = tla.update_mask(40, dtype=dtype, length=tla.arch.VLx2)
                if tla.const_expr(subtract):
                    result = tla.arch.sub_abs(x, y, mask=active)
                else:
                    result = tla.arch.axpy(x, y, dtype(3), mask=active)
                dst.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=tla.arch.VLx2))

    ir = compiler_tlair(apply, type_args=(_ub(dtype), _ub(dtype), _ub(dtype)))
    assert ('"tla.where"' if subtract else '"tla.add_x2"') in ir
    assert '"tla.store_x2"' in ir
