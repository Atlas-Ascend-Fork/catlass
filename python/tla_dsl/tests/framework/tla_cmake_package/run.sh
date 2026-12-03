#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Build and run the standalone downstream compiler example. This is a manual
# check, not part of the pytest or lit suites. It needs the catlass Python
# package installed first, e.g.:
#
#   python -m pip install -e python/tla_dsl
#
# Overrides:
#   CatlassTla_DIR              path to the CatlassTla CMake package directory
#   CATLASS_TLA_INSTALL_PREFIX  build-tree install prefix fallback
#   TLA_FRAMEWORK_BUILD_DIR     build directory (default: tests/framework/tla_cmake_package/build)
#   CMAKE_ARGS                  extra arguments appended to the configure command

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tla_dsl_root="$(cd "${here}/../../.." && pwd)"
build_dir="${TLA_FRAMEWORK_BUILD_DIR:-${here}/build}"

# Prefer the installed catlass package: pip install places the TLA headers and
# the CatlassTla package beside the catlass module.
catlass_tla_dir="${CatlassTla_DIR:-}"
if [[ -z "${catlass_tla_dir}" ]]; then
  python_bin="${PYTHON:-python}"
  if command -v "${python_bin}" >/dev/null 2>&1; then
    installed_catlass="$("${python_bin}" -c \
      'import os, catlass; print(os.path.dirname(catlass.__file__))' 2>/dev/null || true)"
    for candidate in "${installed_catlass}"/lib*/cmake/CatlassTla; do
      if [[ -f "${candidate}/CatlassTlaConfig.cmake" ]]; then
        catlass_tla_dir="${candidate}"
        break
      fi
    done
  fi
fi

# Fall back to the install tree produced by build.sh.
if [[ -z "${catlass_tla_dir}" ]]; then
  install_prefix="${CATLASS_TLA_INSTALL_PREFIX:-${tla_dsl_root}/csrc/mlir/build/install}"
  # CMAKE_INSTALL_LIBDIR is lib or lib64 depending on the platform, as with MLIR.
  for candidate in "${install_prefix}/catlass"/lib*/cmake/CatlassTla; do
    if [[ -f "${candidate}/CatlassTlaConfig.cmake" ]]; then
      catlass_tla_dir="${candidate}"
      break
    fi
  done
fi

if [[ ! -f "${catlass_tla_dir}/CatlassTlaConfig.cmake" ]]; then
  echo "error: CatlassTla package not found" >&2
  echo "install the catlass Python package first:" >&2
  echo "  python -m pip install -e ${tla_dsl_root}" >&2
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
echo "==> Building the downstream compiler"
cmake --build "${build_dir}"

echo "==> Lowering tlaext.add to tla.add"
"${build_dir}/tlaext-compile" "${here}/examples/add.tlaext.mlir" \
  > "${build_dir}/add.tla.mlir"
diff -u "${here}/examples/add.tla.mlir" "${build_dir}/add.tla.mlir"

library="${build_dir}/libtlaext.so"
if [[ -f "${library}" ]] && command -v readelf >/dev/null 2>&1; then
  echo "==> ${library} dependencies:"
  readelf -d "${library}" | grep NEEDED || true
fi

echo "downstream compiler example built and verified: ${build_dir}"
