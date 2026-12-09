# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""FP16 packed 2D short-row Compact Load (SelectPackedShortRowLoad)."""

from ._raw import fitter, raw_inputs


def commands(args, output):
    plan, paths = raw_inputs(
        args,
        output,
        "fp16_packed_dim2",
        (("normal", "cases-fp16-packed-dim2.csv", "N"),),
        "nddma",
        pool_gib=4,
    )
    return plan + [
        fitter(
            "fit_dma_factor_model.py",
            "fp16_packed_dim2",
            *pair,
            "--output",
            str(output / "fit.json"),
        )
        for pair in paths
    ]
