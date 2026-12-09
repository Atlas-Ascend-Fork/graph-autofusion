# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""FP32 NDDMA direct-store contention residual."""

import sys

from v35.dma.model_io import read_rows
from v35.dma.payload_experiment import ARCHIVE, TOOL


def commands(args, output):
    cases = ARCHIVE / "mte2/nddma/results/direct-store-v1/cases.csv"
    fitter = TOOL / "fit_direct_store.py"
    summarizer = TOOL / "summarize_nddma.py"
    if args.mode == "check":
        rows = read_rows(cases)
        required = {
            "factor_id",
            "role",
            "dtype",
            "dtype_size",
            "block_dim",
            "api",
            "dims",
            "gm_or_input_strides",
            "ub_or_output_strides",
            "bytes_per_call",
        }
        if not rows or not required <= rows[0].keys():
            raise ValueError(f"{cases}: missing rows or required columns")
        if not {"train", "holdout"} <= {row["role"] for row in rows}:
            raise ValueError(f"{cases}: train and holdout are required")
        if any(row["role"] not in {"train", "holdout", "known"} for row in rows):
            raise ValueError(f"{cases}: invalid role")
        for path in (fitter, summarizer, TOOL / "collect.sh"):
            if not path.is_file():
                raise ValueError(f"Missing {path}")
        return [[sys.executable, str(TOOL / "load_profile_csv.py"), str(cases)]]
    if args.mode == "fit":
        samples = args.samples_dir / "direct_store.json"
        return [[sys.executable, str(fitter), str(samples), str(output / "fit.json")]]
    if not args.build_dir:
        raise ValueError("direct_store: specify --build-dir with the DMA collector")
    run = output / "collection"
    samples = output / "samples.json"
    return [
        [
            "env",
            "ATT_FIXED_POOL_GIB=4",
            "bash",
            str(TOOL / "collect.sh"),
            "nddma_full_store",
            str(args.build_dir),
            str(cases),
            "N",
            str(args.device_lock),
            str(run),
        ],
        [sys.executable, str(summarizer), str(cases), str(run), str(samples)],
        [sys.executable, str(fitter), str(samples), str(output / "fit.json")],
    ]
