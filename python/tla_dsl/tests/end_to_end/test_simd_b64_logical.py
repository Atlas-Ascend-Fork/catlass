"""Check B64 register-pair bitwise operations and both shift directions."""

from catlass import tla
from catlass.tla.runtime import from_dlpack

_BITWISE = ("not", "and", "or", "xor")


@tla.kernel
def logical(
    src: tla.Tensor,
    rhs: tla.Tensor,
    dst: tla.Tensor,
    scalar: tla.Int16,
    valid: tla.Int32,
    op: tla.Constexpr,
    form: tla.Constexpr,
):
    dtype = src.element_type
    src_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), src, tla.arch.RowMajor)
    rhs_ub = tla.make_tensor_like(tla.allocate(64, rhs.element_type, tla.AddressSpace.ub, 32), rhs, tla.arch.RowMajor)
    dst_ub = tla.make_tensor_like(tla.allocate(64, dtype, tla.AddressSpace.ub, 32), dst, tla.arch.RowMajor)
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.copy(src_ub, src)
        if tla.const_expr(op != "not" and form != "scalar"):
            tla.copy(rhs_ub, rhs)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            length = tla.arch.VLx2
            load = tla.params.NormalLoadParams(length=length)
            value = src_ub.load(load)
            active, _ = tla.update_mask(valid, dtype=dtype, length=length)
            if tla.const_expr(op == "not"):
                result = tla.bitwise_not(value, mask=active)
            elif tla.const_expr(op == "and"):
                result = tla.bitwise_and(value, rhs_ub.load(load), mask=active)
            elif tla.const_expr(op == "or"):
                result = tla.bitwise_or(value, rhs_ub.load(load), mask=active)
            elif tla.const_expr(op == "xor"):
                result = tla.bitwise_xor(value, rhs_ub.load(load), mask=active)
            else:
                if tla.const_expr(form == "scalar"):
                    amount = scalar
                elif tla.const_expr(form == "i32"):
                    amount = rhs_ub.load()
                else:
                    amount = rhs_ub.load(load)
                if tla.const_expr(op == "left"):
                    result = tla.shift_left(value, amount, mask=active)
                else:
                    result = tla.shift_right(value, amount, mask=active)
            dst_ub.store(result, mask=tla.create_mask(pattern=tla.mask.ALL, dtype=dtype, length=length))
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(dst, dst_ub)
        tla.pipe_barrier(tla.pipes.ALL)


def _shift(value, amount, left):
    if amount >= 64:
        return 0 if left or value >= 0 else -1
    return value << amount if left else value >> amount


def check_b64_logical(device, dtype, op, form):
    import numpy as np
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    np_dtype = np.uint64 if dtype is tla.UInt64 else np.int64
    lanes = np.arange(64, dtype=np.int64)
    values = ((lanes - 25) * ((1 << 48) + 12345)).view(np_dtype)
    values.view(np.int64)[[0, 32, 39, 63]] = [-(1 << 63), -(1 << 62), (1 << 63) - 1, -1]
    amounts = np.resize(np.array([0, 1, 31, 32, 33, 63, 64, 65, 127, (1 << 31) - 1], dtype=np.int32), 64)
    if op in _BITWISE:
        rhs = ((46 - lanes) * ((1 << 46) + 61)).view(np_dtype)
        rhs_dtype = dtype
        functions = {"and": np.bitwise_and, "or": np.bitwise_or, "xor": np.bitwise_xor}
        reference = np.bitwise_not(values) if op == "not" else functions[op](values, rhs)
    elif form == "i32":
        rhs, rhs_dtype = amounts, tla.Int32
    else:
        # Encode junk in the upper word. The low word remains a valid signed shift count.
        rhs, rhs_dtype = amounts.astype(np.int64) + ((lanes + 1) << 32), tla.Int64
    x = torch.from_numpy(values.view(np.int64)).npu()
    y = torch.from_numpy(rhs.view(np.int64) if rhs.dtype.itemsize == 8 else rhs).npu()
    result = torch.empty(64, dtype=torch.int64, device=f"npu:{device}")
    args = tuple(
        from_dlpack(buffer, layout_tag=tla.arch.RowMajor, element_type=element)
        for buffer, element in zip((x, y, result), (dtype, rhs_dtype, dtype), strict=True)
    )
    compiled = tla.compile(logical, *args, tla.Int16(0), tla.Int32(64), op, form, options="--npu-arch 3510")
    for valid, amount in ((43, 33), (64, 32767)):
        if op not in _BITWISE:
            shifts = [amount] * 64 if form == "scalar" else amounts.tolist()
            reference = np.array(
                [
                    _shift(int(value), shift, op == "left") & ((1 << 64) - 1)
                    for value, shift in zip(values, shifts, strict=True)
                ],
                dtype=np.uint64,
            ).view(np_dtype)
        compiled(*args, tla.Int16(amount), valid, block_num=1)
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
        for op in _BITWISE:
            check_b64_logical(args.device, dtype, op, "pair")
        for op in ("left", "right"):
            for form in ("i32", "i64", "scalar"):
                check_b64_logical(args.device, dtype, op, form)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
