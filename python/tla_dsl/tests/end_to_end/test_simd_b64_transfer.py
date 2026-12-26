"""Check mixed-VL B64 gather and the window returned by packed UPDATE."""

from catlass import tla
from catlass.tla.runtime import from_dlpack


@tla.kernel
def gather_mixed(src: tla.Tensor, indices: tla.Tensor, dst: tla.Tensor, valid: tla.Int32, masked: tla.Constexpr):
    dtype = src.element_type
    src_ub = tla.make_tensor_like(tla.allocate(32, dtype, tla.AddressSpace.ub, 32), src, tla.arch.RowMajor)
    index_ub = tla.make_tensor_like(tla.allocate(64, tla.UInt64, tla.AddressSpace.ub, 32), indices, tla.arch.RowMajor)
    dst_ub = tla.make_tensor_like(tla.allocate(32, dtype, tla.AddressSpace.ub, 32), dst, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(src_ub, src)
        tla.copy(index_ub, indices)
        tla.copy(dst_ub, dst)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            offsets = index_ub.load(tla.params.NormalLoadParams(length=tla.arch.VLx2))
            if tla.const_expr(masked):
                active, _ = tla.update_mask(valid, dtype=dtype)
                values = tla.gather(src_ub, offsets, mask=active)
                dst_ub.store(values, mask=active)
            else:
                dst_ub.store(tla.gather(src_ub, offsets))
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(dst, dst_ub)
        tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel
def packed_update(src: tla.Tensor, dst: tla.Tensor, valid: tla.Int32, stride: tla.Int32):
    dtype = src.element_type
    src_ub = tla.make_tensor_like(tla.allocate(128, dtype, tla.AddressSpace.ub, 32), src, tla.arch.RowMajor)
    dst_ptr = tla.allocate(160, dtype, tla.AddressSpace.ub, 32)
    dst_ub = tla.make_tensor_like(dst_ptr, dst, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(src_ub, src)
        tla.copy(dst_ub, dst)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            length = tla.arch.VLx2
            shape = tla.make_shape(64)
            load = tla.params.NormalLoadParams(length=length)
            first = tla.tile_view(src_ub, shape, tla.make_coord(0)).load(load)
            second = tla.tile_view(src_ub, shape, tla.make_coord(1)).load(load)
            active, _ = tla.update_mask(valid, dtype=dtype, length=length)
            window = tla.make_tensor(dst_ptr + 4, tla.make_layout(shape, tla.make_stride(1)))
            params = tla.params.NormalStoreParams(
                store_dist=tla.params.StoreDist.DIST_PACK_B64,
                post_mode=tla.params.PostMode.POST_MODE_UPDATE,
                post_update_stride=stride,
            )
            next_window = window.store(first, params, mask=active)
            tla.local_mem_bar(tla.params.MemType.VEC_STORE, tla.params.MemType.VEC_STORE)
            next_window.store(second, params, mask=active)
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(dst, dst_ub)
        tla.pipe_barrier(tla.pipes.ALL)


def check_b64_gather_mixed(device, dtype, masked):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    logical_indices = (torch.arange(64, dtype=torch.int64) * 19 + 3) % 32
    # The second index half holds different offsets and must not be read by the result.
    logical_indices[32:] = (logical_indices[32:] + 1) % 32
    indices = logical_indices + ((torch.arange(64, dtype=torch.int64) + 1) << 32)
    source = (torch.arange(32, dtype=torch.int64) - 17) * ((1 << 37) + 37)
    initial = torch.full((32,), -0x12345678, dtype=torch.int64)
    src, idx, dst = (t.npu() for t in (source, indices, initial))
    args = tuple(
        from_dlpack(t, layout_tag=tla.arch.RowMajor, element_type=typ)
        for t, typ in zip((src, idx, dst), (dtype, tla.UInt64, dtype), strict=True)
    )
    valid = 17 if masked else 32
    compiled = tla.compile(gather_mixed, *args, tla.Int32(valid), masked, options="--npu-arch 3510")
    compiled(*args, valid, block_num=1)
    torch.npu.synchronize()
    expected = initial.clone()
    expected[:valid] = source[logical_indices[:valid]]
    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


def check_b64_store_packed_update(device, dtype):
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    source = (torch.arange(128, dtype=torch.int64) - 71) * ((1 << 36) + 1234567) + 31
    initial = torch.full((160,), -0x1256347812763498, dtype=torch.int64)
    src, dst = source.npu(), initial.npu()
    args = tuple(from_dlpack(t, layout_tag=tla.arch.RowMajor, element_type=dtype) for t in (src, dst))
    compiled = tla.compile(packed_update, *args, tla.Int32(43), tla.Int32(64), options="--npu-arch 3510")
    for valid, stride in ((0, 64), (43, 16), (43, 64), (64, 64)):
        dst.copy_(initial)
        compiled(*args, valid, stride, block_num=1)
        torch.npu.synchronize()
        expected = initial.clone()
        words = expected.view(torch.int32)
        low_words = source.to(torch.int32)
        for group in range(2):
            base = 2 * (4 + group * stride)
            low, high = min(valid, 32), max(valid - 32, 0)
            second_half = base + 2 * min(stride, 32)
            words[base : base + low] = low_words[64 * group : 64 * group + low]
            words[second_half : second_half + high] = low_words[64 * group + 32 : 64 * group + 32 + high]
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    for dtype in (tla.Int64, tla.UInt64):
        for masked in (False, True):
            check_b64_gather_mixed(args.device, dtype, masked)
        check_b64_store_packed_update(args.device, dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
