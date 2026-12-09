# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""FP32 and UINT8 strided Normal Load fitted independently."""

from ._raw import fitter, raw_inputs


def commands(args, output):
    plan, paths = raw_inputs(
        args,
        output,
        "strided_payload",
        (
            ("normal", "cases-strided-payload.csv", "N"),
            ("bypass", "cases-strided-payload.csv", "C"),
        ),
        "nddma_long",
        schema="payload",
        pool_gib=32,
    )
    for (cases, samples), policy in zip(paths, ("N", "C")):
        for dtype in ("float32", "uint8"):
            plan.append(
                fitter(
                    "fit_payload_load.py",
                    cases,
                    samples,
                    "--policy",
                    policy,
                    "--dtype",
                    dtype,
                )
            )
    return plan
