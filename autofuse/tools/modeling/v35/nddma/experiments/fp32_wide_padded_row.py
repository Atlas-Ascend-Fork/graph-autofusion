# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""FP32 wide padded-row production-grid NDDMA residual scaling."""

from ._sparse import sparse_residual_commands


def commands(args, output):
    return sparse_residual_commands(
        args,
        output,
        "fp32_wide_padded_row",
        (("normal", "cases-fp32-wide-padded-row.csv", "N"),),
        collector="nddma_grid",
        pool_gib=4,
        extra_fit_args=("--window", "1", "9", "4"),
    )
