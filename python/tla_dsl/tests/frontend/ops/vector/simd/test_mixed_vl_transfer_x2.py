from __future__ import annotations

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


def _ub(dtype, count=64):
    return make_fake_tensor(
        dtype, (count,), (1,), addrspace=tla.AddressSpace.ub, origin_shape=(count,), layout_tag=tla.arch.RowMajor
    )


@pytest.mark.parametrize("dtype,element", [(tla.Int64, "i64"), (tla.UInt64, "ui64")])
def test_gather_pair_indices_return_one_vl(compiler_tlair, dtype, element):
    @tla.kernel
    def gather(src: tla.Tensor, indices: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                pair = indices.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
                mask, _ = tla.update_mask(23, dtype=dtype)
                dst.store(tla.gather(src, pair, mask=mask))

    ir = compiler_tlair(gather, type_args=(_ub(dtype, 32), _ub(tla.UInt64), _ub(dtype, 32)))
    assert '"tla.pack"' in ir
    line = next(line for line in ir.splitlines() if '"tla.gather"' in line)
    assert f'!tla.vector<32x{element}>' in line
    assert '!tla.mask<32>' in line


@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64])
def test_packed_store_returns_updated_window(compiler_tlair, dtype):
    @tla.kernel
    def store(src: tla.Tensor, dst: tla.Tensor, stride: tla.Int32):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                pair = src.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
                active = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=tla.arch.VLx2)
                updated = dst.store(
                    pair,
                    tla.params.NormalStoreParams(
                        store_dist=tla.params.StoreDist.DIST_PACK_B64,
                        post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                        post_update_stride=stride,
                    ),
                    mask=active,
                )
                updated.store(pair, mask=active)

    ir = compiler_tlair(store, type_args=(_ub(dtype), _ub(dtype), tla.Int32(64)))
    update = next(line for line in ir.splitlines() if '"tla.store_update"' in line)
    assert "#tla.store_dist<pack_b64>" in update
    next_ptr = update.split(" = ", 1)[0].strip()
    window = next(line for line in ir.splitlines() if f'"tla.make_tensor"({next_ptr},' in line)
    next_tile = window.split(" = ", 1)[0].strip()
    assert f'"tla.store_x2"({next_tile},' in ir
