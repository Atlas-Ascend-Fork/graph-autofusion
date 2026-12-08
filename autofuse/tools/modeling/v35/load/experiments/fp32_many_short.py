# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""FP32 many-short-row Compact Load, with a core-count sweep."""

from ._raw import fitter, raw_inputs


def commands(args, output):
    plan, paths = raw_inputs(
        args,
        output,
        "fp32_many_short",
        (
            ("high_core", "cases-fp32-many-short.csv", "N"),
            ("core_sweep", "cases-fp32-many-short-cores.csv", "N"),
        ),
        "nddma_long",
        pool_gib=16,
    )
    if paths:
        first, second = paths
        plan.append(fitter("fit_fp32_short_compact.py", *first, "--also", *second))
    return plan
