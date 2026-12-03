# 下游 CMake 包示例

本目录是一个独立的下游工程，用来手工验证 `CatlassTla` CMake 包是否可用：

- `find_package(CatlassTla CONFIG)` 能找到包并导出 `TLA::Compiler`、`TLA::Passes`、`TLA::Headers`
- `tla_tablegen_dialect_ops()` 能用构建时同版本的 `mlir-tblgen` 生成下游 dialect 的 `Ops.h.inc` / `Ops.cpp.inc`
- 下游代码可以包含 TLA 的 `Passes.h` 并链接 `TLA::Passes`

**本目录不属于 pytest / lit 运行套件**，仅作为手工用例，不会随测试自动执行。

## 运行

先构建上游 TLA（会安装 `TlaDialect` 组件到 `csrc/mlir/build/install`）：

```bash
bash python/tla_dsl/build.sh
```

再运行本示例：

```bash
bash python/tla_dsl/tests/framework/tla_cmake_package/run.sh
```

脚本默认在 `csrc/mlir/build/install/catlass/lib*/cmake/CatlassTla` 下查找（`CMAKE_INSTALL_LIBDIR` 在部分平台为 `lib64`）。装在其它位置时通过环境变量覆盖：

| 变量 | 作用 |
| --- | --- |
| `CatlassTla_DIR` | `CatlassTlaConfig.cmake` 所在目录 |
| `CATLASS_TLA_INSTALL_PREFIX` | 安装前缀（默认 `csrc/mlir/build/install`） |
| `TLA_FRAMEWORK_BUILD_DIR` | 构建目录（默认 `tests/framework/tla_cmake_package/build`） |
| `CMAKE_ARGS` | 追加给 `cmake` 的额外参数 |

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `CMakeLists.txt` | 下游工程：`find_package` + `tla_tablegen_dialect_ops` + 链接 `TLA::Passes` |
| `include/downstream/DownstreamOps.td` | 示例 dialect 的 ODS 定义 |
| `include/downstream/DownstreamOps.h` | 包含生成的 `Ops.h.inc` |
| `src/DownstreamOps.cpp` | 包含生成的 `Ops.cpp.inc`，并构造一个上游 TLA pass 证明头文件和链接可用 |
| `run.sh` | 配置并构建示例，打印生成的共享库依赖 |
