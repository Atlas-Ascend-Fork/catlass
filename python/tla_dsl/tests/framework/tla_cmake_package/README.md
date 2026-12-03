# TlaExt：下游编译器示例

本目录是一个独立的下游编译器示例，基于已安装的 catlass Python 包提供的 `CatlassTla` CMake 包，构建一个名为 `TlaExt` 的 dialect，并把其中的 `tlaext.add` 降到 TLA 的 `tla.add`。

示例验证了这些能力：

- `find_package(CatlassTla CONFIG)` 能找到包并导出 `TLA::Compiler`、`TLA::Passes`、`TLA::Headers`
- `tla_tablegen_dialect_ops()` 能用构建时同版本的 `mlir-tblgen` 生成下游 dialect 的 `Ops.h.inc` / `Ops.cpp.inc`
- 下游 op 直接复用 TLA 的数据结构（`!tla.vector<...>` 即 `Tla_VectorSSAType`），因此降级是对 `tla.add` 的一对一替换
- 下游代码可以包含 TLA 的 `Passes.h`、TLA 生成的 `TlaOps.h` 并链接 `TLA::Passes`

**本目录不属于 pytest / lit 运行套件**，仅作为手工用例，不会随测试自动执行。

## 运行

先安装 catlass Python 包（同时会把 TLA 头文件和 `CatlassTla` CMake 包安装到 `catlass` 包目录下）：

```bash
python -m pip install -e python/tla_dsl
```

再运行本示例：

```bash
bash python/tla_dsl/tests/framework/tla_cmake_package/run.sh
```

脚本会：

1. 从已安装的 `catlass` 包中定位 `CatlassTla` CMake 包；
2. 构建 `libtlaext.so` 和 `tlaext-compile`；
3. 用 `tlaext-compile` 把 `examples/add.tlaext.mlir` 降成 TLA MLIR，并与 `examples/add.tla.mlir` 逐行对比。

也可以手动运行：

```bash
cd python/tla_dsl/tests/framework/tla_cmake_package
./build/tlaext-compile examples/add.tlaext.mlir
```

未安装包时，脚本回退到 `csrc/mlir/build/install` 构建目录；也可用环境变量覆盖：

| 变量 | 作用 |
| --- | --- |
| `CatlassTla_DIR` | `CatlassTlaConfig.cmake` 所在目录 |
| `CATLASS_TLA_INSTALL_PREFIX` | 构建目录回退前缀（默认 `csrc/mlir/build/install`） |
| `TLA_FRAMEWORK_BUILD_DIR` | 构建目录（默认 `tests/framework/tla_cmake_package/build`） |
| `CMAKE_ARGS` | 追加给 `cmake` 的额外参数 |

产物 `libtlaext.so` 只依赖 `libCatlassAggregateCAPI.so.19.1`（TLA 的聚合库），不引入第二份 MLIR 运行时。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `CMakeLists.txt` | 下游工程：`find_package` + `tla_tablegen_dialect_ops` + 构建 dialect、pass 和驱动 |
| `include/tlaext/TlaExtOps.td` | `TlaExt` dialect 与 `TlaExtAddOp` 的 ODS 定义，操作数复用 `Tla_VectorSSAType` |
| `include/tlaext/TlaExtDialect.h` | dialect 声明 |
| `include/tlaext/TlaExtOps.h` | 包含生成的 `Ops.h.inc` |
| `include/tlaext/Passes.h` | `tlaext-to-tla` pass 工厂声明 |
| `src/TlaExtDialect.cpp` | dialect 注册 |
| `src/TlaExtOps.cpp` | 包含生成的 `Ops.cpp.inc` |
| `src/TlaExtToTla.cpp` | 把 `tlaext.add` 替换为 `tla.add` 的 pass |
| `tools/tlaext-compile.cpp` | 驱动：解析 MLIR、运行 pass、打印 TLA MLIR |
| `examples/add.tlaext.mlir` | 输入：用 `tlaext.add` 写的加法 kernel |
| `examples/add.tla.mlir` | 期望输出：降级后的 TLA MLIR |
| `run.sh` | 定位 CMake 包、构建并验证降级结果 |
