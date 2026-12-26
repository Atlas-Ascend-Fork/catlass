# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate the built compiler's C++ runtime and native-module coexistence."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import catlass
from catlass import _mlir


def test_compiler_uses_shared_cxx_runtime():
    if shutil.which("readelf") is None:
        pytest.skip("readelf is required to inspect the native compiler")
    library_dir = Path(_mlir.__file__).resolve().parent / "_mlir_libs"
    library = next(library_dir.glob("libCatlassAggregateCAPI.so*"))
    dynamic = subprocess.check_output(["readelf", "-dW", str(library)], text=True)
    assert any(name in dynamic for name in ("libstdc" + "++.so", "libc++.so")), dynamic
    symbols = subprocess.check_output(["readelf", "--dyn-syms", "-W", str(library)], text=True)
    exception_runtime = {"__cxa_allocate_exception", "__cxa_free_exception", "__cxa_throw"}
    for line in symbols.splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[7].split("@")[0] in exception_runtime:
            assert fields[6] == "UND", f"Compiler embeds a private C++ exception runtime: {line}"


@pytest.mark.parametrize("order", ("torch-first", "catlass-first"))
def test_compiler_coexists_with_torch(order, isolated_compile_cache):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("PyTorch is required for the coexistence regression")
    probe = Path(__file__).parent / "fixtures" / "compiler_runtime_coexist.py"
    package_root = Path(catlass.__file__).absolute().parents[1]
    env = {
        **os.environ,
        "CATLASS_DSL_CACHE_DIR": str(isolated_compile_cache),
        "CATLASS_DSL_FORCE_RECOMPILE": "1",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
    }
    result = subprocess.run(
        [sys.executable, "-I", str(probe), order, str(package_root)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "COMPILE_OK" in result.stdout
