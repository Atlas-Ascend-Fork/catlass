# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Region staging requires nested, single-item with statements.
# ruff: noqa: SIM117
from __future__ import annotations

import pytest
from catlass import tla
from catlass.execution_lowering import TlaLoweringError
from catlass.params import (
    AddrMode,
    BlockLoadParams,
    BlockStoreParams,
    LoadDist,
    MaskLoadParams,
    MaskStoreParams,
    NormalLoadParams,
    NormalStoreParams,
    PostMode,
    StoreDist,
    UnalignLoadParams,
    UnalignMaskStoreParams,
    UnalignStoreParams,
)
from catlass.tla.runtime import make_fake_tensor


def _tile(dtype, vectors=1):
    return make_fake_tensor(
        dtype,
        (vectors * 2048 // max(8, dtype.width),),
        (1,),
        addrspace=tla.AddressSpace.ub,
        layout_tag=tla.arch.RowMajor,
    )


@pytest.mark.parametrize(
    "dtype",
    [
        tla.Bool,
        tla.Int8,
        tla.UInt8,
        tla.HiFloat8,
        tla.Float8E4M3FN,
        tla.Float8E5M2,
        tla.Float8E8M0,
        tla.Float4E2M1x2,
        tla.Float4E1M2x2,
        tla.Int4x2,
        tla.Int16,
        tla.UInt16,
        tla.Float16,
        tla.BFloat16,
        tla.Int32,
        tla.UInt32,
        tla.Float32,
        tla.Int64,
        tla.UInt64,
        tla.Float64,
    ],
)
def test_same_window_mixed_modes(compiler_tlair, dtype):
    @tla.kernel
    def copy(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                value = src.load(NormalLoadParams(addr_mode=AddrMode.AREG))
                dst.store(value)
                value = src.load(NormalLoadParams(addr_mode=AddrMode.NORMAL))
                dst.store(value, NormalStoreParams(addr_mode=AddrMode.AREG))

    ir = compiler_tlair(copy, type_args=(_tile(dtype), _tile(dtype)))
    assert ir.count("#tla.addr_mode<areg>") == 2
    assert ir.count("#tla.addr_mode<") == 2


@pytest.mark.parametrize("dtype", [tla.ComplexFloat16, tla.ComplexFloat32])
def test_complex_x2_addr_mode(compiler_tlair, dtype):
    @tla.kernel
    def copy(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                value = src.load(
                    NormalLoadParams(length=tla.arch.VLx2, addr_mode=AddrMode.AREG)
                )
                dst.store(value, NormalStoreParams(addr_mode=AddrMode.AREG))

    tile = _tile(dtype, vectors=2)
    ir = compiler_tlair(copy, type_args=(tile, tile))
    assert ir.count("#tla.addr_mode<areg>") == 2


@pytest.mark.parametrize(
    "params",
    [
        NormalLoadParams,
        NormalStoreParams,
        UnalignLoadParams,
        UnalignStoreParams,
        MaskLoadParams,
        MaskStoreParams,
    ],
)
def test_default_addr_mode(params):
    assert params().addr_mode == AddrMode.NORMAL == "normal"


@pytest.mark.parametrize(
    "params", [BlockLoadParams, BlockStoreParams, UnalignMaskStoreParams]
)
def test_excluded_transfers(params):
    with pytest.raises(TypeError, match="addr_mode"):
        params(addr_mode=AddrMode.AREG)


@pytest.mark.parametrize(
    "params,diagnostic",
    [
        (NormalLoadParams(addr_mode="AREG"), "unsupported addr_mode"),
        (NormalLoadParams(addr_mode="norm"), "expected 'normal' or 'areg'"),
        (NormalLoadParams(addr_mode=None), "unsupported addr_mode"),
        (
            NormalLoadParams(addr_mode=AddrMode.AREG, post_update_stride=True),
            "post_update_stride",
        ),
        (
            NormalLoadParams(addr_mode=AddrMode.AREG, post_update_stride=1),
            "post_update_stride",
        ),
        (
            NormalLoadParams(
                addr_mode=AddrMode.AREG, post_mode=PostMode.POST_MODE_UPDATE
            ),
            "POST_MODE_NORMAL",
        ),
        (
            MaskLoadParams(
                addr_mode=AddrMode.AREG, post_mode=PostMode.POST_MODE_UPDATE
            ),
            "POST_MODE_NORMAL",
        ),
        (
            UnalignLoadParams(
                addr_mode=AddrMode.AREG,
                load_dist=LoadDist.DIST_DINTLV_B32,
                post_mode=PostMode.POST_MODE_NORMAL,
            ),
            "non-default unaligned distribution requires POST_MODE_UPDATE",
        ),
    ],
)
def test_invalid_load(compiler_tlair, params, diagnostic):
    @tla.kernel
    def reject(src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                src.load(params)

    with pytest.raises((tla.TlaCoreAPIError, TlaLoweringError), match=diagnostic):
        compiler_tlair(reject, type_args=(_tile(tla.Float32),))


@pytest.mark.parametrize(
    "params",
    [
        (
            UnalignStoreParams(
                addr_mode=AddrMode.AREG, post_mode=PostMode.POST_MODE_UPDATE_NBYTES
            )
        ),
        (
            NormalStoreParams(
                addr_mode=AddrMode.AREG, post_mode=PostMode.POST_MODE_UPDATE
            )
        ),
        (MaskStoreParams(addr_mode=AddrMode.AREG, post_mode=PostMode.POST_MODE_UPDATE)),
    ],
)
def test_invalid_store(compiler_tlair, params):
    @tla.kernel
    def reject(src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                value = src.load()
                src.store(value, params)

    with pytest.raises(
        (tla.TlaCoreAPIError, TlaLoweringError), match="POST_MODE_NORMAL"
    ):
        compiler_tlair(reject, type_args=(_tile(tla.Float32),))


@pytest.mark.parametrize(
    "dtype,load,store",
    [
        (tla.UInt8, LoadDist.DIST_BRC_B8, StoreDist.DIST_FIRST_ELEMENT_B8),
        (tla.Int16, LoadDist.DIST_BRC_B16, StoreDist.DIST_FIRST_ELEMENT_B16),
        (tla.Float32, LoadDist.DIST_BRC_B32, StoreDist.DIST_FIRST_ELEMENT_B32),
        (tla.UInt8, LoadDist.DIST_US_B8, StoreDist.DIST_NORM_B8),
        (tla.Int16, LoadDist.DIST_US_B16, StoreDist.DIST_NORM_B16),
        (tla.UInt8, LoadDist.DIST_DS_B8, StoreDist.DIST_NORM),
        (tla.Int16, LoadDist.DIST_DS_B16, StoreDist.DIST_NORM),
        (tla.Int8, LoadDist.DIST_UNPACK_B8, StoreDist.DIST_PACK_B16),
        (tla.Int16, LoadDist.DIST_UNPACK_B16, StoreDist.DIST_PACK_B32),
        (tla.Int32, LoadDist.DIST_UNPACK_B32, StoreDist.DIST_NORM_B32),
        (tla.UInt8, LoadDist.DIST_UNPACK4_B8, StoreDist.DIST_PACK4_B32),
        (tla.Float16, LoadDist.DIST_E2B_B16, StoreDist.DIST_NORM),
        (tla.Float32, LoadDist.DIST_E2B_B32, StoreDist.DIST_NORM),
        (tla.Float32, LoadDist.DIST_BLK, StoreDist.DIST_NORM),
        (tla.Int64, LoadDist.DIST_NORM, StoreDist.DIST_PACK_B64),
        (tla.UInt8, LoadDist.DIST_DINTLV_B8, StoreDist.DIST_INTLV_B8),
        (tla.Float16, LoadDist.DIST_DINTLV_B16, StoreDist.DIST_INTLV_B16),
        (tla.Int64, LoadDist.DIST_DINTLV_B32, StoreDist.DIST_INTLV_B32),
    ],
)
def test_aligned_distributions(compiler_tlair, dtype, load, store):
    @tla.kernel
    def transfer(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                x = src.load(NormalLoadParams(load_dist=load, addr_mode=AddrMode.AREG))
                dst.store(
                    x, NormalStoreParams(store_dist=store, addr_mode=AddrMode.AREG)
                )

    ir = compiler_tlair(transfer, type_args=(_tile(dtype), _tile(dtype)))
    assert ir.count("#tla.addr_mode<areg>") == 2


@pytest.mark.parametrize("stride", [None, 0, 17, 256])
@pytest.mark.parametrize("mode", [AddrMode.NORMAL, AddrMode.AREG])
def test_int4x2_stream(compiler_tlair, stride, mode):
    @tla.kernel
    def transfer(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                data, x = src.load(
                    UnalignLoadParams(
                        post_mode=PostMode.POST_MODE_UPDATE,
                        post_update_stride=stride,
                        addr_mode=mode,
                    )
                )
                _y = dst.store(
                    data,
                    UnalignStoreParams(
                        post_mode=PostMode.POST_MODE_UPDATE,
                        post_update_stride=stride,
                        addr_mode=mode,
                    ),
                )

    tile = make_fake_tensor(
        tla.Int4x2,
        (256,),
        (1,),
        addrspace=tla.AddressSpace.ub,
        layout_tag=tla.arch.RowMajor,
    )
    ir = compiler_tlair(transfer, type_args=(tile, tile))
    assert ir.count("#tla.addr_mode<areg>") == (2 if mode == AddrMode.AREG else 0)
    assert f"{256 if stride is None else stride} : i32" in ir


@pytest.mark.parametrize("mode", [AddrMode.AREG, "areg"])
@pytest.mark.parametrize("stride", [None, 0])
def test_positional_and_keyword_params(compiler_tlair, mode, stride):
    @tla.kernel
    def copy(src: tla.Tensor, dst: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simd"):
                value = src.load(
                    NormalLoadParams(
                        LoadDist.DIST_NORM,
                        PostMode.POST_MODE_NORMAL,
                        stride,
                        addr_mode=mode,
                    )
                )
                dst.store(
                    value,
                    NormalStoreParams(
                        store_dist=StoreDist.DIST_NORM,
                        post_update_stride=stride,
                        addr_mode=mode,
                    ),
                )

    ir = compiler_tlair(copy, type_args=(_tile(tla.Int32), _tile(tla.Int32)))
    assert ir.count("#tla.addr_mode<areg>") == 2


def test_areg_rejects_simt(compiler_tlair):
    @tla.kernel
    def reject(src: tla.Tensor):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                src.load(NormalLoadParams(addr_mode=AddrMode.AREG))

    with pytest.raises(
        (tla.TlaCoreAPIError, TlaLoweringError),
        match="only supported inside tla.vec.func.*simd",
    ):
        compiler_tlair(reject, type_args=(_tile(tla.Float32),))
