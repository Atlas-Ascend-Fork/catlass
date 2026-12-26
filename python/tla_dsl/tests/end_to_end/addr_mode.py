# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check SIMD address-register transfers against a CPU byte permutation."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from catlass import tla
from catlass.params import (
    AddrMode,
    LoadDist,
    MaskLoadDist,
    MaskLoadParams,
    MaskStoreDist,
    MaskStoreParams,
    NormalLoadParams,
    NormalStoreParams,
    PostMode,
    StoreDist,
    UnalignLoadParams,
    UnalignStoreParams,
)
from catlass.tla.runtime import make_fake_tensor

_TYPES = {
    1: (
        "Bool",
        "Int8",
        "UInt8",
        "HiFloat8",
        "Float8E4M3FN",
        "Float8E5M2",
        "Float8E8M0",
        "Float4E2M1x2",
        "Float4E1M2x2",
        "Int4x2",
    ),
    2: ("Float16", "BFloat16", "Int16", "UInt16"),
    4: ("Float32", "Int32", "UInt32"),
    8: ("Int64", "UInt64", "Float64"),
}
_SIZE = 6656
_PARTIAL_ELEMENTS = 13


def make_kernel(dtype, width, mode, am=AddrMode.AREG):
    vl = 256 // width
    interleaved = mode in ("dual", "stream-pair")
    streaming = mode in ("stream", "stream-pair")
    boundary = mode.startswith("count-")
    resume = mode in ("resume-zero", "resume-two")
    lanes = {"wide": 64, "short": 13}.get(mode, vl)
    tag = tla.arch.zN if mode == "zn" else tla.arch.zNUnAlign
    step = vl * (2 if interleaved else 1)
    src_pitch, dst_pitch = 2 * step + 1, 2 * step + 3
    offset = 1 if streaming or mode == "unaligned" else 32 // width
    suffix = min(4, width) * 8
    read_step = vl // 2 if mode == "slide" else vl
    write_step = vl
    load_dist, store_dist = LoadDist.DIST_NORM, StoreDist.DIST_NORM
    if interleaved:
        load_dist = getattr(LoadDist, f"DIST_DINTLV_B{suffix}")
        store_dist = getattr(StoreDist, f"DIST_INTLV_B{suffix}")
    elif mode == "e2b":
        load_dist = LoadDist.DIST_E2B_B16
        offset = read_step = 8
    elif mode == "scalar":
        load_dist = getattr(LoadDist, f"DIST_BRC_B{suffix}")
        store_dist = getattr(StoreDist, f"DIST_FIRST_ELEMENT_B{suffix}")
        read_step = write_step = 1

    read = NormalLoadParams(load_dist=load_dist, addr_mode=am)
    write = NormalStoreParams(store_dist=store_dist, addr_mode=am)
    if mode == "unaligned":
        read = UnalignLoadParams(addr_mode=am)
        write = UnalignStoreParams(addr_mode=am)
    elif mode == "mask":
        read, write = MaskLoadParams(addr_mode=am), MaskStoreParams(addr_mode=am)
        read_step = write_step = 32 // width
    elif mode in ("mask-us-pack", "mask-ds-pack"):
        upsample = mode == "mask-us-pack"
        dist = MaskLoadDist.DIST_US if upsample else MaskLoadDist.DIST_DS
        read = MaskLoadParams(load_dist=dist, addr_mode=am)
        write = MaskStoreParams(store_dist=MaskStoreDist.DIST_PACK, addr_mode=am)
        read_step, write_step = (16 if upsample else 64), 16

    update = PostMode.POST_MODE_UPDATE
    advance = {
        "no-advance": 0,
        "partial": _PARTIAL_ELEMENTS,
        "conditional": _PARTIAL_ELEMENTS,
    }.get(mode, step)
    # Conditional updates use NORMAL because they cross a branch.
    stream_options = {
        "post_mode": update,
        "post_update_stride": advance,
        "addr_mode": AddrMode.NORMAL if mode == "conditional" else am,
    }
    load_update = UnalignLoadParams(load_dist=load_dist, **stream_options)
    store_update = UnalignStoreParams(store_dist=store_dist, **stream_options)

    @tla.kernel
    def transfer(source: tla.Tensor, output: tla.Tensor, count: tla.Int32):
        src = tla.allocate(_SIZE, tla.UInt8, tla.AddressSpace.ub, 256)
        dst = tla.allocate(_SIZE, tla.UInt8, tla.AddressSpace.ub, 256)
        src_bytes = tla.make_tensor_like(src, source, tla.arch.RowMajor)
        dst_bytes = tla.make_tensor_like(dst, output, tla.arch.RowMajor)
        if tla.const_expr(mode == "dynamic"):
            view = tla.make_layout(tla.make_shape(count), tla.make_stride(1))
        else:
            view = tla.make_layout(tla.make_shape(lanes), tla.make_stride(1))
        full = tla.make_layout(tla.make_shape(vl), tla.make_stride(1))
        xp = tla.recast_ptr(src, dtype=dtype) + offset
        yp = tla.recast_ptr(dst, dtype=dtype) + offset * 2
        ready = tla.flag("ready", tla.pipes.MTE2, tla.pipes.VECTOR)
        done = tla.flag("done", tla.pipes.VECTOR, tla.pipes.MTE3)
        with tla.vector():
            tla.copy(src_bytes, source)
            tla.copy(dst_bytes, output)
            tla.set_flag(ready)
            tla.wait_flag(ready)
            with tla.vec.func(mode="simd"):
                if tla.const_expr(boundary):
                    # Constant addresses make every trip safe, even for a bad counter.
                    # The two possible exits write to different sentinel regions.
                    counter = tla.Int32(0)
                    fixed = tla.make_tensor(xp, view)
                    fixed_out = tla.make_tensor(yp, view)
                    for trip in tla.range(count):
                        fixed_value = fixed.load(read)
                        fixed_out.store(fixed_value, write)
                        counter = counter + 1
                    if counter == count:
                        exit_tile = tla.make_tensor(yp + vl, view)
                        exit_tile.store(fixed.load())
                elif tla.const_expr(mode == "runtime-step"):
                    for row in tla.range(4, 4 + 3 * count, count):
                        incoming_row = tla.make_tensor(xp + row * vl, view)
                        outgoing_row = tla.make_tensor(yp + (8 - row) * vl, view)
                        outgoing_row.store(incoming_row.load(read), write)
                elif tla.const_expr(mode == "nonunit"):
                    for off in tla.range(0, 32, 8):
                        current = tla.make_tensor(xp + off, view)
                        result = tla.make_tensor(yp + off * 8, view)
                        result.store(current.load(read), write)
                elif tla.const_expr(mode == "branches"):
                    for index in tla.range(count):
                        if index == 0:
                            first_row = tla.make_tensor(xp + index * vl, view)
                            out_first = tla.make_tensor(yp + index * vl, view)
                            out_first.store(first_row.load(read))
                        else:
                            last_row = tla.make_tensor(xp + 8 + index * vl, view)
                            out_last = tla.make_tensor(yp + index * vl, view)
                            out_last.store(last_row.load(read))
                elif tla.const_expr(mode in ("zn", "zn-unalign")):
                    layout = tla.make_layout_with_tag((8, 8), dtype, tag)
                    matrix = tla.make_tensor(xp, layout, tla.make_coord(1, 0))
                    copied = matrix.load()
                    tgt = tla.make_tensor(yp, view)
                    tgt.store(copied)
                elif tla.const_expr(mode == "coord"):
                    sub = tla.make_tensor(xp, view, tla.make_coord(64))
                    base = tla.make_tensor(sub.ptr, view)
                    shifted = tla.make_tensor(sub.ptr_with_coord, view)
                    first = tla.make_tensor(yp, view)
                    second = tla.make_tensor(yp + vl, view)
                    first.store(base.load(read))
                    second.store(shifted.load(read))
                elif tla.const_expr(mode == "rebase"):
                    start = tla.make_tensor(xp, view)
                    initial, next_win = start.load(
                        UnalignLoadParams(post_mode=update, addr_mode=am)
                    )
                    after = next_win.load()
                    at_y = tla.make_tensor(yp + vl, view)
                    at_y.store(after, write)
                elif tla.const_expr(mode in ("partial", "no-advance")):
                    head = tla.make_tensor(xp, view)
                    sink = tla.make_tensor(yp, view)
                    prefix_data, rest = head.load(load_update)
                    remainder = sink.store(prefix_data, store_update)
                    remainder.store(
                        rest.load(UnalignLoadParams()), UnalignStoreParams()
                    )
                elif tla.const_expr(mode == "conditional"):
                    for side in tla.range(count):
                        incoming = tla.make_tensor(xp + side * vl, view)
                        outgoing = tla.make_tensor(yp + side * vl, view)
                        if side == 0:
                            a, ax = incoming.load(UnalignLoadParams(post_mode=update))
                            _ay = outgoing.store(
                                a, UnalignStoreParams(post_mode=update)
                            )
                        else:
                            b, bx = incoming.load(load_update)
                            _by = outgoing.store(b, store_update)
                elif tla.const_expr(streaming):
                    for stream_row in tla.range(2):
                        stream_x = tla.make_tensor(xp + stream_row * src_pitch, view)
                        stream_y = tla.make_tensor(yp + stream_row * dst_pitch, view)
                        for stream_col in tla.range(2):
                            stream_data, stream_x = stream_x.load(load_update)
                            if tla.const_expr(interleaved):
                                stream_data = (stream_data[1], stream_data[0])
                            stream_y = stream_y.store(stream_data, store_update)
                elif tla.const_expr(mode == "guarded-rows"):
                    for row_id in tla.range(3):
                        if row_id < count:
                            row_x = tla.make_tensor(xp + row_id * (3 * vl), view)
                            row_y = tla.make_tensor(yp + row_id * (3 * vl), view)
                            for col_id in tla.range(count):
                                chunk, row_x = row_x.load(load_update)
                                row_y = row_y.store(chunk, store_update)
                elif tla.const_expr(
                    resume or mode in ("negative", "zero", "one", "two")
                ):
                    guard_x = tla.make_tensor(xp, view)
                    guard_y = tla.make_tensor(yp, view)
                    total = tla.Int32(0)
                    for i in tla.range(count):
                        part, guard_x = guard_x.load(load_update)
                        guard_y = guard_y.store(part, store_update)
                        total = total + vl
                    if tla.const_expr(resume):
                        guard_data, _ = guard_x.load(load_update)
                        _next_y = guard_y.store(guard_data, store_update)
                    else:
                        guard_data = guard_x.load(NormalLoadParams())
                        guard_y.store(guard_data, NormalStoreParams())
                    tail = tla.make_tensor(yp + 4 * vl + total, view)
                    tail.store(guard_data, NormalStoreParams())
                elif tla.const_expr(mode == "wide"):
                    wide_x = tla.make_tensor(xp, view)
                    wide_y = tla.make_tensor(yp, view)
                    wide_data = wide_x.load(
                        NormalLoadParams(length=tla.arch.VLx2, addr_mode=am)
                    )
                    active, _ = tla.update_mask(64, dtype=dtype, length=tla.arch.VLx2)
                    wide_y.store(wide_data, write, mask=active)
                elif tla.const_expr(interleaved):
                    for dual_row in tla.range(2):
                        for dual_col in tla.range(2):
                            pos = dual_row * (2 * step) + dual_col * step
                            dual_x = tla.make_tensor(xp + pos, view)
                            dual_y = tla.make_tensor(yp + pos, view)
                            lo, hi = dual_x.load(read)
                            dual_y.store((hi, lo), write)
                elif tla.const_expr(mode in ("aligned", "short", "dynamic")):
                    for batch in tla.range(2):
                        for head in tla.range(3):
                            for four_row in tla.range(2):
                                for four_col in tla.range(2):
                                    left = (
                                        batch * 12 + head * 4 + four_row * 2 + four_col
                                    )
                                    right = (
                                        head * 8 + batch * 4 + four_row * 2 + four_col
                                    )
                                    four_x = tla.make_tensor(xp + left * vl, full)
                                    four_y = tla.make_tensor(yp + right * vl, view)
                                    value = four_x.load(read)
                                    four_y.store(value, write)
                else:
                    for i in tla.range(count):
                        x = tla.make_tensor(xp + i * read_step, view)
                        y = tla.make_tensor(yp + i * write_step, view)
                        data = x.load(read)
                        if tla.const_expr(mode == "masked"):
                            prefix, _ = tla.update_mask(13, dtype=dtype)
                            y.store(data, write, mask=prefix)
                        else:
                            y.store(data, write)
            tla.set_flag(done)
            tla.wait_flag(done)
            tla.copy(output, dst_bytes)
            tla.pipe_barrier(tla.pipes.ALL)

    return transfer


def reference(source, width, mode, count):
    expected = np.full(_SIZE, 0xA5, np.uint8)
    if mode.startswith("count-"):
        if count:
            expected[64:320] = source[32:288]
        expected[320:576] = source[32:288]
    elif mode == "runtime-step":
        for row in range(4, 4 + 3 * count, count):
            start = 32 + row * 256
            dest = 64 + (8 - row) * 256
            expected[dest : dest + 256] = source[start : start + 256]
    elif mode == "nonunit":
        for block in range(4):
            start = 32 + block * 32
            dest = 64 + block * 256
            expected[dest : dest + 256] = source[start : start + 256]
    elif mode == "branches":
        expected[64:320] = source[32:288]
        expected[320:576] = source[320:576]
    elif mode in ("zn", "zn-unalign"):
        expected[64:320] = source[64:320]
    elif mode in ("coord", "wide"):
        expected[64:576] = source[32:544]
    elif mode == "rebase":
        expected[320:576] = source[288:544]
    elif mode == "conditional":
        # The second UPDATE writes only the requested elements, even if
        # its returned pointer is unused. The rest must retain the sentinel.
        expected[64:320] = source[32:288]
        size = _PARTIAL_ELEMENTS * width
        expected[320 : 320 + size] = source[288 : 288 + size]
    elif mode in ("partial", "no-advance"):
        advance = 0 if mode == "no-advance" else _PARTIAL_ELEMENTS
        size = 256 + advance * width
        expected[64 : 64 + size] = source[32 : 32 + size]
    elif mode == "guarded-rows":
        # The last row and the third register in each row stay untouched.
        for row in range(2):
            start = 32 + row * 768
            dest = 64 + row * 768
            expected[dest : dest + 512] = source[start : start + 512]
    elif mode in ("negative", "zero", "one", "two", "resume-zero", "resume-two"):
        n = max(0, count) * 256
        expected[64 : 320 + n] = source[32 : 288 + n]
        expected[1088 + n : 1344 + n] = source[32 + n : 288 + n]
    elif mode == "unaligned":
        expected[2 * width : 2 * width + 512] = source[width : width + 512]
    elif mode == "slide":
        expected[64:320] = source[32:288]
        expected[320:576] = source[160:416]
    elif mode in ("mask-us-pack", "mask-ds-pack"):
        bits = np.unpackbits(source[32:160], bitorder="little")
        expanded = np.repeat(bits[:256], 2) if mode == "mask-us-pack" else bits[::2]
        expected[64:96] = np.packbits(expanded[::2], bitorder="little")
    elif mode == "masked":
        for index in range(2):
            start = 32 + index * 256
            dest = 64 + index * 256
            expected[dest : dest + 13 * width] = source[start : start + 13 * width]
    elif mode == "e2b":
        # Each of the eight b16 elements per load fills one 32-byte block.
        expected[32:544] = np.repeat(source[16:48].reshape(-1, 2), 16, axis=0).reshape(
            -1
        )
    elif mode == "scalar":
        expected[64 : 64 + 2 * width] = source[32 : 32 + 2 * width]
    elif mode in ("aligned", "short", "dynamic"):
        blocks = source[32:6176].reshape(2, 3, 2, 2, 256)
        lanes = {"short": 13 * width, "dynamic": 2 * width}.get(mode, 256)
        expected[64:6208].reshape(-1, 256)[:, :lanes] = blocks.swapaxes(0, 1).reshape(
            -1, 256
        )[:, :lanes]
    elif mode == "mask":
        expected[64:128] = source[32:96]
    else:
        pair = mode != "stream"
        row_bytes = 1024 if pair else 512
        unit = min(width, 4)
        for row in range(2):
            if mode == "dual":
                start, dest = 32 + row * row_bytes, 64 + row * row_bytes
            else:
                start = width + row * (row_bytes + width)
                dest = 2 * width + row * (row_bytes + 3 * width)
            data = source[start : start + row_bytes]
            if pair:
                data = data.reshape(-1, 2, unit)[:, ::-1, :].ravel()
            expected[dest : dest + row_bytes] = data
    return expected


def _check(status):
    if status:
        raise RuntimeError(f"ACL status {status}")


def _buffer(stack, acl, host):
    ptr, status = acl.rt.malloc(host.nbytes, 0)
    _check(status)
    stack.callback(lambda: _check(acl.rt.free(ptr)))
    _check(acl.rt.memcpy(ptr, host.nbytes, host.ctypes.data, host.nbytes, 1))
    layout = tla.make_layout(
        tla.make_shape(_SIZE), tla.make_stride(1), layoutTag=tla.arch.RowMajor
    )
    return tla.make_tensor(tla.make_ptr(tla.UInt8, ptr, tla.AddressSpace.gm), layout)


def _count(mode):
    if mode.startswith("count-"):
        return int(mode.split("-")[1])
    return {"negative": -1, "zero": 0, "resume-zero": 0, "one": 1}.get(mode, 2)


def run(compiled, width, mode, device):
    import acl

    try:
        import torch
    except ImportError:
        torch = None
    if hasattr(torch, "npu"):
        torch.npu.set_device(device)
    status = acl.init()
    if status != 100002:  # ACL_ERROR_REPEAT_INITIALIZE in a shared battery process
        _check(status)
    _check(acl.rt.set_device(device))
    with (
        patch.dict("os.environ", CATLASS_DSL_NPU_DEVICE=str(device)),
        ExitStack() as stack,
    ):
        stream, status = acl.rt.create_stream()
        _check(status)
        stack.callback(lambda: _check(acl.rt.destroy_stream(stream)))
        source = np.random.default_rng(42).integers(0, 256, _SIZE, dtype=np.uint8)
        src = _buffer(stack, acl, source)
        # Exercise both directions with one compiled kernel and fresh sentinels.
        counts = (1, -1, 2, -2) if mode == "runtime-step" else (_count(mode),)
        for count in counts:
            output = np.full_like(source, 0xA5)
            dst = _buffer(stack, acl, output)
            compiled(src, dst, tla.Int32(count), stream=stream, block_num=1)
            _check(acl.rt.synchronize_stream(stream))
            _check(acl.rt.memcpy(output.ctypes.data, _SIZE, dst.data_ptr, _SIZE, 2))
            np.testing.assert_array_equal(output, reference(source, width, mode, count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--dtype",
        choices=[name for group in _TYPES.values() for name in group],
        required=True,
    )
    parser.add_argument(
        "--mode",
        choices=(
            "aligned dual stream stream-pair mask scalar short dynamic "
            "negative zero one two slide unaligned wide branches nonunit runtime-step "
            "count-0 count-1 count-32767 count-32768 count-65535 count-65536 "
            "partial no-advance conditional guarded-rows rebase coord zn zn-unalign "
            "mask-us-pack mask-ds-pack masked e2b resume-zero resume-two"
        ).split(),
        default="aligned",
    )
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    width = next(size for size, names in _TYPES.items() if args.dtype in names)
    tensor = make_fake_tensor(
        tla.UInt8,
        (_SIZE,),
        (1,),
        addrspace=tla.AddressSpace.gm,
        layout_tag=tla.arch.RowMajor,
    )
    kernel = make_kernel(getattr(tla, args.dtype), width, args.mode)
    compiled = kernel.compile(
        type_args=(tensor, tensor, tla.Int32(2)), options="--npu-arch 3510"
    )
    print(args.mode, args.dtype, compiled.kernel_binary_path, flush=True)
    if not args.compile_only:
        run(compiled, width, args.mode, args.device)


if __name__ == "__main__":
    main()
