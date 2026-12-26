from __future__ import annotations

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _ub(dtype, count=64):
    return make_fake_tensor(
        dtype, (count,), (1,), addrspace=tla.AddressSpace.ub, origin_shape=(count,), layout_tag=tla.arch.RowMajor
    )


@pytest.mark.parametrize("dtype,element", [(tla.Int64, "i64"), (tla.UInt64, "ui64")])
def test_min_reduces_register_pair(compiler_tlair, dtype, element):
    @tla.kernel
    def apply(src: tla.Tensor, dst: tla.Tensor, count: tla.Int32):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                wide = tla.arch.VLx2
                value = src.load(tla.params.NormalLoadParams(length=wide))
                active, _ = tla.update_mask(count, dtype=dtype, length=wide)
                reduced = value.reduce(tla.ReductionOp.MIN, mask=active)
                result = tla.full(reduced, dtype=dtype, length=wide)
                dst.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=wide))

    ir = compiler_tlair(apply, type_args=(_ub(dtype), _ub(dtype), tla.Int32(43)))
    line = next(line for line in ir.splitlines() if '"tla.reduce"' in line)
    assert 'kind = "min"' in line
    assert '!tla.mask<64>' in line
    assert line.endswith(f'!tla.vector_x2<{element}>')
