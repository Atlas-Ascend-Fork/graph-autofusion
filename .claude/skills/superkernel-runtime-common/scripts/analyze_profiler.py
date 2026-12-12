#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Compatibility launcher for the sibling fusion-performance skill."""

import runpy
from pathlib import Path


TARGET = (
    Path(__file__).resolve().parents[2]
    / "superkernel-fusion-performance-analysis"
    / "scripts"
    / "analyze_fusion_performance.py"
)

if not TARGET.is_file():
    raise SystemExit(
        "missing sibling skill superkernel-fusion-performance-analysis; "
        "install it before running profiling analysis"
    )

runpy.run_path(str(TARGET), run_name="__main__")
