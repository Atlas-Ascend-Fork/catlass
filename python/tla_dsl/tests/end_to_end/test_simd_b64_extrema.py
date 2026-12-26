"""Validate masked extrema and unary arithmetic on B64 register pairs."""

from catlass import tla
from catlass.tla.runtime import from_dlpack


@tla.kernel
def extrema(src: tla.Tensor, rhs: tla.Tensor, dst: tla.Tensor, scalar, valid: tla.Int32, op: tla.Constexpr):
    dtype = src.element_type
    src_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), src, tla.arch.RowMajor)
    rhs_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), rhs, tla.arch.RowMajor)
    dst_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), dst, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(src_ub, src)
        if tla.const_expr(op in ("max", "min")):
            tla.copy(rhs_ub, rhs)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            length = tla.arch.VLx2
            load = tla.params.NormalLoadParams(length=length)
            active, _ = tla.update_mask(valid, dtype=dtype, length=length)
            value = src_ub.load(load)
            if tla.const_expr(op == "max"):
                result = tla.max(value, rhs_ub.load(load), mask=active)
            elif tla.const_expr(op == "min"):
                result = tla.min(value, rhs_ub.load(load), mask=active)
            elif tla.const_expr(op == "maxs"):
                result = tla.max(value, scalar, mask=active)
            elif tla.const_expr(op == "mins"):
                result = tla.min(scalar, value, mask=active)
            elif tla.const_expr(op == "abs"):
                result = tla.abs(value, mask=active)
            elif tla.const_expr(op == "neg"):
                result = tla.neg(value, mask=active)
            else:
                result = tla.relu(value, mask=active)
            all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=length)
            dst_ub.store(result, mask=all_lanes)
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(dst, dst_ub)
        tla.pipe_barrier(tla.pipes.ALL)


def check_b64_extrema(device: int, dtype, op) -> None:
    import numpy as np
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    lanes = np.arange(64, dtype=np.int64)
    values = (lanes - 30) * ((1 << 35) + 17) + 5
    values[[0, 32, 42]] = np.iinfo(np.int64).min
    rhs = (36 - lanes) * ((1 << 37) + 37) + 11
    np_dtype = np.uint64 if dtype is tla.UInt64 else np.int64
    values = values.view(np_dtype)
    rhs = rhs.view(np_dtype)
    scalar = (1 << 63) + 19 if dtype is tla.UInt64 else -(1 << 36) + 17
    if op in ("max", "maxs", "min", "mins"):
        function = np.maximum if op.startswith("max") else np.minimum
        reference = function(values, np_dtype(scalar) if op.endswith("s") else rhs)
    elif op == "abs":
        reference = np.abs(values)
    elif op == "neg":
        reference = np.negative(values)
    else:
        reference = np.maximum(values, 0)

    buffers = [torch.from_numpy(x.view(np.int64)).npu() for x in (values, rhs)]
    result = torch.empty(64, dtype=torch.int64, device=f"npu:{device}")
    args = tuple(from_dlpack(x, layout_tag=tla.arch.RowMajor, element_type=dtype) for x in (*buffers, result))
    compiled = tla.compile(extrema, *args, dtype(scalar), tla.Int32(64), op, options="--npu-arch 3510")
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
        for op in ("max", "min", "maxs", "mins"):
            check_b64_extrema(args.device, dtype, op)
        if dtype is tla.Int64:
            for op in ("abs", "neg", "relu"):
                check_b64_extrema(args.device, dtype, op)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
