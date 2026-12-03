# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Standalone example: build a small dialect against the installed CatlassTla
# CMake package. It is not part of the pytest or lit suites; run it by hand with
# tests/framework/tla_cmake_package/run.sh.
cmake_minimum_required(VERSION 3.20)
project(tla_downstream_example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CatlassTla CONFIG REQUIRED)

foreach(_target TLA::Compiler TLA::Passes TLA::Headers)
  if(NOT TARGET ${_target})
    message(FATAL_ERROR "CatlassTla did not export ${_target}")
  endif()
endforeach()

# Generate Ops.h.inc / Ops.cpp.inc for the example dialect with the same
# mlir-tblgen the compiler itself was built with.
tla_tablegen_dialect_ops(
  NAME downstream
  TD_FILE "${CMAKE_CURRENT_SOURCE_DIR}/include/downstream/DownstreamOps.td"
  OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/tblgen"
  # AscendNPU-IR's MLIR TableGen files select the patched Type/AttrDef
  # definitions under this define; the compiler itself builds with it too.
  DEFINES BSPUB_DAVINCI_BISHENGIR_A5
)

add_library(downstream_example SHARED src/DownstreamOps.cpp)
target_include_directories(downstream_example PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${downstream_TABLEGEN_INCLUDE_DIR}")
target_compile_definitions(downstream_example PRIVATE BSPUB_DAVINCI_BISHENGIR_A5)
target_link_libraries(downstream_example PRIVATE TLA::Passes)
add_dependencies(downstream_example ${downstream_TABLEGEN_TARGET})
