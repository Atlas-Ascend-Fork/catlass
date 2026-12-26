from __future__ import annotations

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _ub(dtype, count=64):
    return make_fake_tensor(
        dtype, (count,), (1,), addrspace=tla.AddressSpace.ub, origin_shape=(count,), layout_tag=tla.arch.RowMajor
    )


@pytest.mark.parametrize("src_dtype,dst_dtype", [(tla.Float32, tla.Int64), (tla.Int64, tla.Int32)])
@pytest.mark.parametrize("sat_mode", [tla.params.SatMode.SAT, tla.params.SatMode.NOSAT])
def test_cast_keeps_all_64_lanes(compiler_tlair, src_dtype, dst_dtype, sat_mode):
    wide = tla.arch.VLx2
    widen = src_dtype is tla.Float32
    rounding = tla.params.RoundMode.CAST_FLOOR if widen else tla.params.RoundMode.CAST_NONE

    @tla.kernel
    def apply(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                load = tla.params.NormalLoadParams(length=None if widen else wide)
                mask, _ = tla.update_mask(40, dtype=tla.Int64, length=wide)
                result = src.load(load).to(
                    dst_dtype,
                    tla.params.CastParams(sat_mode=sat_mode, round_mode=rounding),
                    length=wide if widen else None,
                    mask=mask,
                )
                if tla.const_expr(widen):
                    dst.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int64, length=wide))
                else:
                    dst.store(result)

    ir = compiler_tlair(apply, type_args=(_ub(src_dtype), _ub(dst_dtype)))
    cast = next(line for line in ir.splitlines() if '"tla.cast"' in line)
    saturation_code = 1 if sat_mode is tla.params.SatMode.SAT else 2
    rounding_code = 1 if widen else 4
    assert f"trait = array<i32: 0, {saturation_code}, {rounding_code}>" in cast
    assert '!tla.mask<64>' in cast
    assert '!tla.vector_x2<i64>' in cast
    assert ('!tla.vector<64xf32>' if widen else '!tla.vector<64xi32>') in cast
