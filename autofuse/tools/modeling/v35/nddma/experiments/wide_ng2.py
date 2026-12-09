# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Wide-pitch packed FP16 NG2 bandwidth calibration."""

import sys

from v35.dma.payload_experiment import TOOL
from ._sparse import ARCHIVED_NDDMA

BATCHES = ("balanced-grid", "address-order", "address-spacing", "input-count")


def commands(args, output):
    cases = ARCHIVED_NDDMA / "cases-wide-fp16.csv"
    profiler = TOOL / "wide_ng2_profile.py"
    fitter = TOOL / "fit_wide_ng2.py"
    if args.mode == "check":
        for path in (profiler, fitter, TOOL / "collect.sh"):
            if not path.is_file():
                raise ValueError(f"Missing {path}")
        return [[sys.executable, str(profiler), str(cases)]]
    if args.mode == "fit":
        samples = args.samples_dir / "wide_ng2.csv"
        return [[sys.executable, str(fitter), str(cases), str(samples)]]
    if not args.build_dir:
        raise ValueError("wide_ng2: specify --build-dir containing att_dma_wide_ng2")
    plan = []
    run_args = []
    for batch in BATCHES:
        factors = output / f"{batch}-factors.csv"
        run = output / batch
        plan.append(
            [
                sys.executable,
                str(profiler),
                str(cases),
                "--prepare-batch",
                batch,
                "--output",
                str(factors),
            ]
        )
        plan.append(
            [
                "bash",
                str(TOOL / "collect.sh"),
                "wide_ng2",
                str(args.build_dir),
                str(factors),
                "normal",
                str(args.device_lock),
                str(run),
            ]
        )
        run_args.extend(["--run", f"{batch}={run}"])
    samples = output / "samples.csv"
    plan.append(
        [
            sys.executable,
            str(profiler),
            str(cases),
            "--summarize",
            *run_args,
            "--policy",
            "normal",
            "--output",
            str(samples),
        ]
    )
    plan.append([sys.executable, str(fitter), str(cases), str(samples)])
    return plan
