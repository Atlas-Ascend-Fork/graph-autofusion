# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Compare frozen merged Compact Load estimates with and without the GM pitch term."""

from ._raw import ARCHIVED_LOAD, fitter, raw_inputs


CASES = "cases-fp32-merged-compact-pitch.csv"


def commands(args, output):
    plan, _ = raw_inputs(
        args,
        output,
        "fp32_merged_compact_pitch",
        (("N", CASES, "N"), ("C", CASES, "C")),
        "transpose_pipeline",
    )
    if args.mode != "check":
        data = (
            output
            if args.mode == "measure"
            else args.samples_dir / "fp32_merged_compact_pitch" / "samples.csv"
        )
        plan.append(
            fitter(
                "evaluate_merged_compact_pitch.py",
                str(ARCHIVED_LOAD / CASES),
                str(data),
            )
        )
    return plan
