---
nav_order: 40
---

# Building AscendNPU-IR

CATLASS Python builds the TLA Dialect on top of the AscendNPU-IR Dialect. The source headers, generated headers, static libraries, MLIR CMake packages, and Python bindings required for the build all come from AscendNPU-IR.

The AscendNPU-IR version is the submodule gitlink recorded in the CATLASS parent repository (path `python/tla_dsl/3rdparty/AscendNPU-IR`, currently `stable@693abf31…`). `.gitmodules` only records the submodule URL and tracking branch `stable`; it does not pin a commit. For specific environment version requirements, see [Environment Preparation](environment.md#build-environment-requirements).

## Building with the Script

The build script `python/tla_dsl/tools/build_ascend_npu_ir.sh` automatically handles AscendNPU-IR source checkout or validation, submodule initialization, CATLASS patch application, `lit` installation, compilation, and build artifact verification. Replace `/path/to/catlass` with the actual CATLASS repository path and run:

```bash
cd /path/to/catlass
bash python/tla_dsl/tools/build_ascend_npu_ir.sh --jobs 128
```

`--jobs 128` is only an example; the default is `64`. Adjust it based on available CPU, memory, and disk I/O, since too much concurrency can exhaust resources.

By default, the script uses `python/tla_dsl/3rdparty/AscendNPU-IR` as the source and build root. If the directory is empty or does not exist, the script performs a shallow clone at the fixed revision `693abf31f3d88d13d30d9578fcf6513b90c0ee33`; if the directory is already a Git repository, the script verifies that its `HEAD` matches the fixed revision and exits on a mismatch; if the directory is non-empty and not a Git repository, the script reports an error and exits. Use `--source PATH` or the `CATLASS_DSL_ASCENDNPU_IR_ROOT` environment variable to specify another source directory, with the same rules.

Before building, the script checks `git`, `clang`, `clang++`, `ld.lld`, `cmake`, `ninja`, and Python, and exits with an error if any is missing. The compilers default to `clang` and `clang++`, and can be specified with `CC` and `CXX`; Python defaults to `python`, and can be specified with `CATLASS_DSL_PYTHON`. For example:

```bash
CC="$(command -v clang-19)" \
CXX="$(command -v clang++-19)" \
CATLASS_DSL_PYTHON=python3 \
bash python/tla_dsl/tools/build_ascend_npu_ir.sh --jobs 128
```

Common options:

| Option | Description |
| --- | --- |
| `--source PATH` | Source and build root (default: `python/tla_dsl/3rdparty/AscendNPU-IR`) |
| `--jobs N` | Build parallelism (default: `64`) |
| `--debug` | Build with the Debug configuration (default: Release) |
| `--clean` | Remove the existing `build` directory before building |
| `--prune` | After building, keep only installed artifacts and MLIR sources, removing `.git`, intermediate build files, and unused sources; only applies to a new or empty source directory |
| `-h`, `--help` | Show help |

Available environment variables include `CATLASS_DSL_ASCENDNPU_IR_ROOT`, `CATLASS_DSL_ASCENDNPU_IR_BUILD_JOBS`, `CATLASS_DSL_PATCH_ROOT`, `CC`, `CXX`, and `CATLASS_DSL_PYTHON`.

## Verifying Build Artifacts

After compilation, the script checks the following installed artifacts and exits with a non-zero status if any is missing:

```text
build/install/include/bishengir/Dialect/HIVM/IR/HIVM.h
build/install/include/bishengir/Interfaces/BiShengIREnums.h.inc
build/install/lib/cmake/mlir/MLIRConfig.cmake
build/install/lib/cmake/llvm/LLVMConfig.cmake
build/install/lib/libBiShengIRHIVMDialect.a
build/install/lib/libMLIRHIVMAVEToStandard.a
```

After a successful build, the script prints the export command for `CATLASS_DSL_PREBUILT_ASCENDNPU_IR`. Set this environment variable, return to the Python subproject, and continue with [Building CATLASS Python](build.md) and [Running Test Cases](testing.md):

```bash
export CATLASS_DSL_PREBUILT_ASCENDNPU_IR="/path/to/catlass/python/tla_dsl/3rdparty/AscendNPU-IR"
```
