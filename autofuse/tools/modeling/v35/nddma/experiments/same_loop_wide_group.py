# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Offline fit of same-loop wide NDDMA read groups."""

import sys

from v35.dma.model_io import read_rows
from v35.dma.payload_experiment import ARCHIVE, TOOL


def commands(args, output):
    cases = ARCHIVE / "mte2/nddma/cases-same-loop-wide-group.csv"
    fitter = TOOL.parent / "mte2/fit_wide_nddma_group.py"
    if args.mode == "check":
        rows = read_rows(cases)
        required = {
            "case_id",
            "role",
            "tile_rows",
            "tile_cols",
            "outer_rows",
            "active_cores",
            "fp32_pitch_bytes",
            "normal_l2",
            "relative_offsets_bytes",
        }
        if not rows or not required <= rows[0].keys():
            raise ValueError(f"{cases}: missing rows or required columns")
        if not {"train", "holdout"} <= {row["role"] for row in rows}:
            raise ValueError(f"{cases}: train and holdout are required")
        if any(
            row["role"]
            not in {
                "train",
                "holdout",
                "boundary_holdout",
                "mechanism",
                "relative_address",
            }
            for row in rows
        ):
            raise ValueError(f"{cases}: invalid role")
        if not fitter.is_file():
            raise ValueError(f"Missing {fitter}")
        return []
    if args.mode == "measure":
        raise ValueError(
            "same_loop_wide_group: no independent collector is available in this repository"
        )
    return [
        [
            sys.executable,
            str(fitter),
            str(cases),
            str(args.samples_dir / "same_loop_wide_group.csv"),
        ]
    ]
