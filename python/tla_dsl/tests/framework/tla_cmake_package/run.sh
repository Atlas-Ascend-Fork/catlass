#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Build the standalone downstream example against the installed CatlassTla
# package. This is a manual check, not part of the pytest or lit suites.
#
# Overrides:
#   CATLASS_TLA_INSTALL_PREFIX  install prefix (default: csrc/mlir/build/install)
#   CatlassTla_DIR              path to the CatlassTla CMake package directory
#   TLA_FRAMEWORK_BUILD_DIR     build directory (default: tests/framework/tla_cmake_package/build)
#   CMAKE_ARGS                  extra arguments appended to the configure command

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tla_dsl_root="$(cd "${here}/../../.." && pwd)"
install_prefix="${CATLASS_TLA_INSTALL_PREFIX:-${tla_dsl_root}/csrc/mlir/build/install}"
# CMAKE_INSTALL_LIBDIR is lib or lib64 depending on the platform, as with MLIR.
catlass_tla_dir="${CatlassTla_DIR:-}"
if [[ -z "${catlass_tla_dir}" ]]; then
  for candidate in "${install_prefix}/catlass"/lib*/cmake/CatlassTla; do
    if [[ -f "${candidate}/CatlassTlaConfig.cmake" ]]; then
      catlass_tla_dir="${candidate}"
      break
    fi
  done
fi
build_dir="${TLA_FRAMEWORK_BUILD_DIR:-${here}/build}"

if [[ ! -f "${catlass_tla_dir}/CatlassTlaConfig.cmake" ]]; then
  echo "error: CatlassTla package not found at ${catlass_tla_dir}" >&2
  echo "build the upstream TLA first: bash ${tla_dsl_root}/build.sh" >&2
  echo "or set CatlassTla_DIR / CATLASS_TLA_INSTALL_PREFIX" >&2
  exit 1
fi

cmake_args=(
  -S "${here}"
  -B "${build_dir}"
  -G Ninja
  -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
  -DCMAKE_SYSROOT=/
  -DCatlassTla_DIR="${catlass_tla_dir}"
)
if [[ -n "${CMAKE_ARGS:-}" ]]; then
  read -r -a extra_args <<< "${CMAKE_ARGS}"
  cmake_args+=("${extra_args[@]}")
fi

echo "==> Configuring ${build_dir}"
cmake "${cmake_args[@]}"
echo "==> Building downstream_example"
cmake --build "${build_dir}"

library="${build_dir}/libdownstream_example.so"
if [[ -f "${library}" ]] && command -v readelf >/dev/null 2>&1; then
  echo "==> ${library} dependencies:"
  readelf -d "${library}" | grep NEEDED || true
fi

echo "downstream CMake package example built successfully: ${build_dir}"
