# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""FP32 narrow contiguous source NDDMA calibration."""

import os
import sys

from v35.dma.payload_experiment import TOOL
from ._sparse import ARCHIVED_NDDMA

MODEL = "NG2 narrow source FP32"
POLICY = "N_fresh_normal"
SHORT_ROLES = ("train", "holdout", "known", "domain_control")
LONG_ROLES = ("frozen_fit_validation",)


def commands(args, output):
    cases = ARCHIVED_NDDMA / "cases-narrow-source.csv"
    profiler = TOOL / "narrow_source_profile.py"
    calibrator = TOOL.parent / "mte2/calibrate.py"
    if args.mode == "check":
        for path in (
            profiler,
            calibrator,
            TOOL / "prepare_cases.py",
            TOOL / "collect.sh",
        ):
            if not path.is_file():
                raise ValueError(f"Missing {path}")
        return [[sys.executable, str(profiler), str(cases)]]
    if args.mode == "fit":
        samples = args.samples_dir / "narrow_source.csv"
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
    if not args.build_dir:
        raise ValueError(
            "narrow_source: specify --build-dir with the DMA collector binaries"
        )
    short_factors = output / "nddma-factors.csv"
    long_factors = output / "nddma-long-factors.csv"
    short_run = output / "nddma-run"
    long_run = output / "nddma-long-run"
    samples = output / "samples.csv"

    def collect_cmd(collector, factors, run):
        cmd = [
            "bash",
            str(TOOL / "collect.sh"),
            collector,
            str(args.build_dir),
            str(factors),
            "N",
            str(args.device_lock),
            str(run),
        ]
        if "ATT_FIXED_POOL_GIB" not in os.environ:
            cmd = ["env", "ATT_FIXED_POOL_GIB=49", *cmd]
        return cmd

    short_role_args = []
    long_role_args = []
    for role in SHORT_ROLES:
        short_role_args.extend(("--role", role))
    for role in LONG_ROLES:
        long_role_args.extend(("--role", role))
    return [
        [
            sys.executable,
            str(TOOL / "prepare_cases.py"),
            str(cases),
            MODEL,
            POLICY,
            str(short_factors),
            *short_role_args,
        ],
        collect_cmd("nddma", short_factors, short_run),
        [
            sys.executable,
            str(TOOL / "prepare_cases.py"),
            str(cases),
            MODEL,
            POLICY,
            str(long_factors),
            *long_role_args,
        ],
        collect_cmd("nddma_long", long_factors, long_run),
        [
            sys.executable,
            str(profiler),
            str(cases),
            "--summarize",
            "--nddma-factors",
            str(short_factors),
            "--nddma-run",
            str(short_run),
            "--nddma-long-factors",
            str(long_factors),
            "--nddma-long-run",
            str(long_run),
            "--output",
            str(samples),
        ],
        [
            sys.executable,
            str(calibrator),
            str(cases),
            str(samples),
            "--fit",
            MODEL,
            "--policy",
            POLICY,
        ],
    ]
