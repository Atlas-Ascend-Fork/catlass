---
nav_order: 40
---

# 构建 AscendNPU-IR

CATLASS Python 基于 AscendNPU-IR 的 Dialect 构建 TLA Dialect。构建所需的源码头文件、生成头文件、静态库、MLIR CMake 包和 Python bindings 均来自 AscendNPU-IR。

AscendNPU-IR 的版本以 CATLASS 父仓库中的子模块 gitlink 为准（路径 `python/tla_dsl/3rdparty/AscendNPU-IR`，当前为 `stable@693abf31…`）。`.gitmodules` 只记录子模块 URL 与跟踪分支 `stable`，不锁具体 commit。具体的环境版本要求统一见[环境准备](environment.md#构建环境要求)。

## 使用脚本构建

构建脚本 `python/tla_dsl/tools/build_ascend_npu_ir.sh` 自动完成 AscendNPU-IR 源码获取或校验、子模块初始化、CATLASS 补丁应用、`lit` 安装、编译和构建产物校验。将 `/path/to/catlass` 替换为实际 CATLASS 仓库路径后执行：

```bash
cd /path/to/catlass
bash python/tla_dsl/tools/build_ascend_npu_ir.sh --jobs 128
```

`--jobs 128` 只是示例，默认值为 `64`，可根据可用 CPU、内存和磁盘 I/O 调整；并发数过大时可能耗尽资源。

脚本默认使用 `python/tla_dsl/3rdparty/AscendNPU-IR` 作为源码与构建根目录。目录为空或不存在时，脚本按固定 revision `693abf31f3d88d13d30d9578fcf6513b90c0ee33` 做浅克隆；目录已是 Git 仓库时，脚本校验其 `HEAD` 与固定 revision 一致，不一致时直接退出；目录非空且不是 Git 仓库时报错退出。可通过 `--source PATH` 或环境变量 `CATLASS_DSL_ASCENDNPU_IR_ROOT` 指定其他源码目录，规则相同。

脚本在构建前检查 `git`、`clang`、`clang++`、`ld.lld`、`cmake`、`ninja` 和 Python，缺失时输出错误并退出。编译器默认使用 `clang`、`clang++`，可通过 `CC`、`CXX` 指定；Python 默认使用 `python`，可通过 `CATLASS_DSL_PYTHON` 指定。例如：

```bash
CC="$(command -v clang-19)" \
CXX="$(command -v clang++-19)" \
CATLASS_DSL_PYTHON=python3 \
bash python/tla_dsl/tools/build_ascend_npu_ir.sh --jobs 128
```

常用选项：

| 选项 | 说明 |
| --- | --- |
| `--source PATH` | 指定源码与构建根目录，默认 `python/tla_dsl/3rdparty/AscendNPU-IR` |
| `--jobs N` | 设置编译并发数，默认 `64` |
| `--debug` | 使用 Debug 配置构建，默认 Release |
| `--clean` | 构建前清理已有 `build` 目录 |
| `--prune` | 构建后仅保留安装产物和 MLIR 源码，移除 `.git`、构建中间文件及未使用源码；仅适用于新建或空源码目录 |
| `-h`、`--help` | 显示帮助信息 |

可用环境变量包括 `CATLASS_DSL_ASCENDNPU_IR_ROOT`、`CATLASS_DSL_ASCENDNPU_IR_BUILD_JOBS`、`CATLASS_DSL_PATCH_ROOT`、`CC`、`CXX` 和 `CATLASS_DSL_PYTHON`。

## 验证构建产物

脚本在编译完成后检查以下安装产物，任一缺失时以非零状态退出：

```text
build/install/include/bishengir/Dialect/HIVM/IR/HIVM.h
build/install/include/bishengir/Interfaces/BiShengIREnums.h.inc
build/install/lib/cmake/mlir/MLIRConfig.cmake
build/install/lib/cmake/llvm/LLVMConfig.cmake
build/install/lib/libBiShengIRHIVMDialect.a
build/install/lib/libMLIRHIVMAVEToStandard.a
```

构建成功后脚本输出 `CATLASS_DSL_PREBUILT_ASCENDNPU_IR` 的导出命令，设置该环境变量后返回 Python 子项目，按照[构建 CATLASS Python](build.md)和[运行测试用例](testing.md)继续：

```bash
export CATLASS_DSL_PREBUILT_ASCENDNPU_IR="/path/to/catlass/python/tla_dsl/3rdparty/AscendNPU-IR"
```
