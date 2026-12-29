"""Check double-VL Axpy and AbsSub against wrapped 64-bit arithmetic."""

from catlass import tla
from catlass.tla.runtime import from_dlpack


@tla.kernel
def compound(lhs: tla.Tensor, rhs: tla.Tensor, dst: tla.Tensor, scalar, valid: tla.Int32, op: tla.Constexpr):
    dtype = lhs.element_type
    left_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), lhs, tla.arch.RowMajor)
    right_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), rhs, tla.arch.RowMajor)
    dst_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), dst, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(left_ub, lhs)
        tla.copy(right_ub, rhs)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            length = tla.arch.VLx2
            load = tla.params.NormalLoadParams(length=length)
            active, _ = tla.update_mask(valid, dtype=dtype, length=length)
            x = left_ub.load(load)
            y = right_ub.load(load)
            if tla.const_expr(op == "axpy"):
                result = tla.arch.axpy(x, y, scalar, mask=active)
            else:
                result = tla.arch.sub_abs(x, y, mask=active)
            all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=length)
            dst_ub.store(result, mask=all_lanes)
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(dst, dst_ub)
        tla.pipe_barrier(tla.pipes.ALL)


def check_b64_compound(device, dtype, op):
    import numpy as np
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    lanes = np.arange(64, dtype=np.int64)
    lhs = (lanes - 40) * ((1 << 48) + 11)
    rhs = (50 - lanes) * ((1 << 42) + 33)
    lhs[[0, 32, 63]] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max, 0]
    rhs[[0, 32, 63]] = [0, -7, np.iinfo(np.int64).min]
    np_dtype = np.uint64 if dtype is tla.UInt64 else np.int64
    lhs = lhs.view(np_dtype)
    rhs = rhs.view(np_dtype)
    scalar = (1 << 63) + 29 if dtype is tla.UInt64 else -(1 << 39) + 11
    reference = lhs * np_dtype(scalar) + rhs if op == "axpy" else np.abs(lhs - rhs)
    buffers = [torch.from_numpy(x.view(np.int64)).npu() for x in (lhs, rhs)]
    result = torch.empty(64, dtype=torch.int64, device=f"npu:{device}")
    args = tuple(from_dlpack(x, layout_tag=tla.arch.RowMajor, element_type=dtype) for x in (*buffers, result))
    compiled = tla.compile(compound, *args, dtype(scalar), tla.Int32(64), op, options="--npu-arch 3510")
    for valid in (0, 43, 64):
        compiled(*args, dtype(scalar), valid, block_num=1)
        torch.npu.synchronize()
        expected = reference.copy()
        expected[valid:] = 0
        np.testing.assert_array_equal(result.cpu().numpy().view(np_dtype), expected)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    for dtype in (tla.Int64, tla.UInt64):
        check_b64_compound(args.device, dtype, "axpy")
    check_b64_compound(args.device, tla.Int64, "abs-sub")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
