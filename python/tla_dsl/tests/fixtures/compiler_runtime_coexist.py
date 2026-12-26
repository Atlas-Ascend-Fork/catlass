# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile with both native modules loaded; run only in a fresh subprocess."""

import faulthandler
from pathlib import Path
import resource
import sys

resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
faulthandler.enable()
sys.path.insert(0, sys.argv[2])

if sys.argv[1] == "torch-first":
    import torch
    import catlass.tla as tla
else:
    import catlass.tla as tla
    import torch


@tla.kernel
def empty_kernel():
    pass


compiled = tla.compile(empty_kernel, options="--npu-arch 3510")
assert Path(compiled.artifacts.BINARY).read_bytes().startswith(b"\x7fELF")
print("COMPILE_OK", torch.__version__, flush=True)
