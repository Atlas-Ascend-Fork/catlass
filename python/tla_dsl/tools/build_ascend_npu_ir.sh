#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
project_root="$(cd "${script_dir}/.." && pwd -P)"
# Keep this revision aligned with the AscendNPU-IR gitlink in CATLASS.
readonly repository="https://gitcode.com/Ascend/AscendNPU-IR.git"
readonly revision="693abf31f3d88d13d30d9578fcf6513b90c0ee33"
patch_root="${CATLASS_DSL_PATCH_ROOT:-${project_root}/tools/patches}"
patch_dir="${patch_root}/AscendNPU-IR"
source_root="${CATLASS_DSL_ASCENDNPU_IR_ROOT:-${project_root}/3rdparty/AscendNPU-IR}"
build_type="Release"
jobs="${CATLASS_DSL_ASCENDNPU_IR_BUILD_JOBS:-64}"
do_clean=0
prune=0

usage() {
  cat <<'EOF'
Usage: build_ascend_npu_ir.sh [options]

Prepare and build the pinned AscendNPU-IR dependency for CATLASS Python.
Source checkout, CATLASS patches, lit installation and artifact checks are automatic.

Options:
  --source PATH  Source/build root (default: the repository submodule)
  --jobs N       Build parallelism (default: 64)
  --debug        Build with Debug configuration (default: Release)
  --clean        Remove build artifacts before rebuilding
  --prune        Keep only installed artifacts and MLIR sources after a fresh checkout
  -h, --help     Show this help

Environment variables:
  CATLASS_DSL_ASCENDNPU_IR_ROOT        Default source/build root
  CATLASS_DSL_ASCENDNPU_IR_BUILD_JOBS  Default build parallelism
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source|--jobs)
      [[ $# -ge 2 && -n "$2" && "$2" != -* ]] || {
        echo "ERROR: $1 requires a value." >&2
        exit 2
      }
      case "$1" in
        --source) source_root="$2" ;;
        --jobs) jobs="$2" ;;
      esac
      shift 2
      ;;
    --debug) build_type="Debug"; shift ;;
    --clean) do_clean=1; shift ;;
    --prune) prune=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ ! "$jobs" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --jobs must be a positive integer: $jobs" >&2
  exit 2
fi

cc_command="${CC:-clang}"
cxx_command="${CXX:-clang++}"
python_command="${CATLASS_DSL_PYTHON:-python}"
for tool in git "$cc_command" "$cxx_command" ld.lld cmake ninja "$python_command"; do
  command -v "$tool" >/dev/null || { echo "ERROR: required tool not found: $tool" >&2; exit 1; }
done
clang_bin="$(command -v "$cc_command")"
clangxx_bin="$(command -v "$cxx_command")"

# Only discard source files when this invocation owns a fresh checkout.
if [[ -e "$source_root/.git" ]]; then
  if [[ "$prune" -eq 1 ]]; then
    echo "ERROR: --prune requires a new or empty source directory." >&2
    exit 1
  fi
else
  if [[ -e "$source_root" && ( ! -d "$source_root" || -n "$(ls -A "$source_root")" ) ]]; then
    echo "ERROR: source directory is not an empty directory or Git checkout: $source_root" >&2
    exit 1
  fi
  mkdir -p "$source_root"
  git init --quiet "$source_root"
  git -C "$source_root" remote add origin "$repository"
  git -C "$source_root" fetch --depth 1 origin "$revision"
  git -C "$source_root" checkout --detach FETCH_HEAD
fi
source_root="$(cd "$source_root" && pwd -P)"
if [[ "$(git -C "$source_root" rev-parse HEAD)" != "$revision" ]]; then
  echo "ERROR: AscendNPU-IR checkout must match CATLASS revision $revision." >&2
  exit 1
fi
# Torch-MLIR's nested LLVM/StableHLO checkouts are unused by this build.
git -C "$source_root" submodule update --init --depth 1

# Apply each repository patch once; incompatible patches fail before compiling.
shopt -s nullglob
patches=("$patch_dir"/*.patch)
if [[ ${#patches[@]} -eq 0 ]]; then
  echo "ERROR: CATLASS patches are missing: $patch_dir" >&2
  exit 1
fi
for patch_file in "${patches[@]}"; do
  if git -C "$source_root" apply --check "$patch_file"; then
    git -C "$source_root" apply "$patch_file"
  elif git -C "$source_root" apply --reverse --check "$patch_file" 2>/dev/null; then
    echo "==> Patch already applied: $(basename "$patch_file")"
  else
    echo "ERROR: incompatible CATLASS patch: $patch_file" >&2
    exit 1
  fi
done

# Install lit from the same LLVM tree, without importing from its source root.
"$python_command" -I -m pip install --no-cache-dir "$source_root/third-party/llvm-project/llvm/utils/lit"
build_dir="$source_root/build"
if [[ "$do_clean" -eq 1 ]]; then
  rm -rf "$build_dir"
fi
printf '%s\n' "==> Building AscendNPU-IR $revision ($build_type, $jobs jobs)"
(
  cd "$source_root"
  ./build-tools/build.sh \
    --c-compiler "$clang_bin" \
    --cxx-compiler "$clangxx_bin" \
    '--add-cmake-options=-DCMAKE_SYSROOT=/' \
    '--add-cmake-options=-DLLVM_ENABLE_ZSTD=OFF' \
    '--add-cmake-options=-DLLVM_ENABLE_RTTI=ON' \
    --build-type "$build_type" \
    -j "$jobs" \
    --enable-assertion \
    --disable-werror \
    --disable-mlir-werror \
    --disable-bishengir-werror \
    --build-triton \
    --enable-lld \
    --bishengir-publish OFF \
    --build ./build
)

required_paths=(
  include/bishengir/Dialect/HIVM/IR/HIVM.h
  include/bishengir/Interfaces/BiShengIREnums.h.inc
  lib/cmake/mlir/MLIRConfig.cmake
  lib/cmake/llvm/LLVMConfig.cmake
  lib/libBiShengIRHIVMDialect.a
  lib/libMLIRHIVMAVEToStandard.a
)
for path in "${required_paths[@]}"; do
  if [[ ! -f "$build_dir/install/$path" ]]; then
    echo "ERROR: required artifact is missing: $build_dir/install/$path" >&2
    exit 1
  fi
done
test -d "$source_root/third-party/llvm-project/mlir"

if [[ "$prune" -eq 1 ]]; then
  find "$source_root" -name .git -prune -exec rm -rf '{}' +
  find "$build_dir" -mindepth 1 -maxdepth 1 ! -name install -exec rm -rf '{}' +
  find "$source_root/third-party/llvm-project" -mindepth 1 -maxdepth 1 \
    ! -name mlir -exec rm -rf '{}' +
  rm -rf "$source_root/third-party/torch-mlir" "$source_root/third-party/shmem" \
    "$source_root/bishengir" "$source_root/build-tools" "$source_root/docs"
fi

printf '%s\n' "==> AscendNPU-IR ready: $source_root" \
  "export CATLASS_DSL_PREBUILT_ASCENDNPU_IR=\"$source_root\""
