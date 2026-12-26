"""Check masked 64-lane Float32-to-Int64 and Int64-to-Int32 conversions."""

from catlass import tla
from catlass.tla.runtime import from_dlpack


@tla.kernel
def cast_pair(
    floats: tla.Tensor,
    integers: tla.Tensor,
    wide_dst: tla.Tensor,
    narrow_dst: tla.Tensor,
    valid: tla.Int32,
    sat: tla.Constexpr,
    rounding: tla.Constexpr,
):
    floats_ub = tla.make_tensor_like(tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32), floats, tla.arch.RowMajor)
    int_ub = tla.make_tensor_like(tla.allocate(64, tla.Int64, tla.AddressSpace.ub, 32), integers, tla.arch.RowMajor)
    wide_ub = tla.make_tensor_like(tla.allocate(64, tla.Int64, tla.AddressSpace.ub, 32), wide_dst, tla.arch.RowMajor)
    narrow_ub = tla.make_tensor_like(
        tla.allocate(64, tla.Int32, tla.AddressSpace.ub, 32), narrow_dst, tla.arch.RowMajor
    )
    loaded = tla.flag("loaded", tla.pipes.MTE2, tla.pipes.VECTOR)
    stored = tla.flag("stored", tla.pipes.VECTOR, tla.pipes.MTE3)
    with tla.vector():
        tla.arch.set_ctrl(tla.params.CTRLValue(saturation_strategy=tla.params.OverrideStrategy.USE_API))
        tla.copy(floats_ub, floats)
        tla.copy(int_ub, integers)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        with tla.vec.func(mode="simd"):
            length = tla.arch.VLx2
            active, _ = tla.update_mask(valid, dtype=tla.Int64, length=length)
            wide = floats_ub.load().to(
                tla.Int64, tla.params.CastParams(sat_mode=sat, round_mode=rounding), length=length, mask=active
            )
            data = int_ub.load(tla.params.NormalLoadParams(length=length))
            narrow = data.to(tla.Int32, tla.params.CastParams(sat_mode=sat), mask=active)
            all_lanes = tla.create_mask(pattern=tla.mask.ALL, dtype=tla.Int64, length=length)
            wide_ub.store(wide, mask=all_lanes)
            narrow_ub.store(narrow)
        tla.set_flag(stored)
        tla.wait_flag(stored)
        tla.copy(wide_dst, wide_ub)
        tla.copy(narrow_dst, narrow_ub)
        tla.pipe_barrier(tla.pipes.ALL)


def check_b64_cast(device, sat, rounding):
    import numpy as np
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    lanes = np.arange(64, dtype=np.int64)
    lower, upper = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    floats = ((lanes - 31) * 2.5 + 0.5).astype(np.float32)
    floats[[2, 32, 42, 63]] = [-(1 << 42), 1 << 42, 1 << 50, -(1 << 50)]
    integers = (lanes - 33) * ((1 << 38) + 17)
    integers[[0, 1, 32, 33, 41, 42]] = [lower, lower - 1, upper, upper + 1, 123, -456]
    wide_reference = (np.floor(floats) if rounding is tla.params.RoundMode.CAST_FLOOR else np.rint(floats)).astype(
        np.int64
    )
    if sat is tla.params.SatMode.SAT:
        integers_narrowed = np.clip(integers, lower, upper)
    else:
        integers_narrowed = integers
    narrow_reference = integers_narrowed.astype(np.int32)
    wide = torch.empty(64, dtype=torch.int64, device=f"npu:{device}")
    narrow = torch.empty(64, dtype=torch.int32, device=f"npu:{device}")
    buffers = (torch.from_numpy(floats).npu(), torch.from_numpy(integers).npu(), wide, narrow)
    args = tuple(from_dlpack(data, layout_tag=tla.arch.RowMajor) for data in buffers)
    compiled = tla.compile(cast_pair, *args, tla.Int32(64), sat, rounding, options="--npu-arch 3510")
    for valid in (0, 43, 64):
        compiled(*args, valid, block_num=1)
        torch.npu.synchronize()
        expected_wide, expected_narrow = wide_reference.copy(), narrow_reference.copy()
        expected_wide[valid:] = 0
        expected_narrow[valid:] = 0
        np.testing.assert_array_equal(wide.cpu().numpy(), expected_wide)
        np.testing.assert_array_equal(narrow.cpu().numpy(), expected_narrow)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    for sat in (tla.params.SatMode.SAT, tla.params.SatMode.NOSAT):
        for rounding in (tla.params.RoundMode.CAST_FLOOR, tla.params.RoundMode.CAST_NONE):
            check_b64_cast(args.device, sat, rounding)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
