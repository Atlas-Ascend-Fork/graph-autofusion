# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Offline fit of padded FP32 NG2 from archived forward/reverse samples."""

import sys

from v35.dma.model_io import read_rows
from v35.dma.payload_experiment import TOOL
from ._sparse import ARCHIVED_NDDMA

MODEL = "NG2 padded FP32"
POLICY = "forward/reverse"


def commands(args, output):
    cases = ARCHIVED_NDDMA / "cases.csv"
    calibrator = TOOL.parent / "mte2/calibrate.py"
    if args.mode == "check":
        rows = [
            row
            for row in read_rows(cases)
            if (row["model"], row["policy"]) == (MODEL, POLICY)
        ]
        if not rows or not {"train", "holdout"} <= {row["role"] for row in rows}:
            raise ValueError(f"{cases}: missing {MODEL} train/holdout rows")
        if not calibrator.is_file():
            raise ValueError(f"Missing {calibrator}")
        print(f"padded_ng2: {len(rows)} archived descriptors")
        return []
    if args.mode == "measure":
        raise ValueError(
            "padded_ng2: no independent forward/reverse collector is available in this repository"
        )
    samples = args.samples_dir / "padded_ng2.csv"
    return [
        [
            sys.executable,
            str(calibrator),
            str(cases),
            str(samples),
            "--fit",
            MODEL,
            "--policy",
            POLICY,
        ]
    ]
