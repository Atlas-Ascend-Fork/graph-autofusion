# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""FP32 Load with narrow rows and a large GM pitch."""

from v35.dma.payload_experiment import payload_commands


def commands(args, output):
    return payload_commands(
        args,
        output,
        name="wide_pitch_128b",
        model="LoadWidePitch128B",
        cases="mte2/load/cases.csv",
        collector="nddma_long",
        policies=(("C", "C"),),
        fit="frozen",
        metric="slope",
        frozen="mte2/load/results/pr2921-d68/samples.csv",
        pool_gib=4,
    )
