"""Check the signed and unsigned minimum of a masked B64 register pair."""

from catlass import tla
from catlass.tla.runtime import from_dlpack


@tla.kernel
def reduce_min(src: tla.Tensor, dst: tla.Tensor, valid: tla.Int32):
    dtype = src.element_type
    src_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), src, tla.arch.RowMajor)
    dst_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), dst, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(src_ub, src)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            length = tla.arch.VLx2
            load = tla.params.NormalLoadParams(length=length)
            active, _ = tla.update_mask(valid, dtype=dtype, length=length)
            minimum = src_ub.load(load).reduce(tla.ReductionOp.MIN, mask=active)
            dst_ub.store(
                tla.full(minimum, dtype=dtype, length=length),
                mask=tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=length),
            )
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(dst, dst_ub)
        tla.pipe_barrier(tla.pipes.ALL)


def check_b64_reduce_min(device, dtype):
    import numpy as np
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    np_dtype = np.uint64 if dtype is tla.UInt64 else np.int64
    lanes = np.arange(64, dtype=np.int64)
    source = ((lanes - 64) * ((1 << 35) + 9)).view(np_dtype)
    # Two active lanes share a high word. A still smaller value sits just outside the short prefix.
    high = (1 << 34) if dtype is tla.UInt64 else -(1 << 62)
    source[[3, 37, 43]] = [high + 0x80000001, high + 5, high + 1]
    src = torch.from_numpy(source.view(np.int64)).npu()
    dst = torch.empty(64, dtype=torch.int64, device=f"npu:{device}")
    args = tuple(from_dlpack(x, layout_tag=tla.arch.RowMajor, element_type=dtype) for x in (src, dst))
    compiled = tla.compile(reduce_min, *args, tla.Int32(64), options="--npu-arch 3510")
    for valid in (0, 1, 43, 64):
        compiled(*args, valid, block_num=1)
        torch.npu.synchronize()
        want = source[:valid].min() if valid else np.iinfo(np_dtype).max
        expected = np.full(64, want, dtype=np_dtype)
        np.testing.assert_array_equal(dst.cpu().numpy().view(np_dtype), expected)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    for dtype in (tla.Int64, tla.UInt64):
        check_b64_reduce_min(args.device, dtype)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
