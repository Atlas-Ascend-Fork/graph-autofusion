# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""FP16 and FP32 IsInf repeat-time sweep."""

import os
from pathlib import Path
import sys


def commands(args, output):
    tool = Path(__file__).resolve().parents[1]
    bench = [sys.executable, str(tool / "run_bench.py")]
    if args.mode == "check":
        return [bench + ["--check-cases"]]
    if args.mode == "fit":
        samples = args.samples_dir / "aligned.csv"
        collect = []
    else:
        samples = output / "samples.csv"
        arch = os.environ.get("NPU_ARCH")
        if not arch:
            raise ValueError("Set NPU_ARCH to match the IsInf target device")
        command = [
            "flock",
            "-x",
            str(args.device_lock),
            *bench,
            "--arch",
            arch,
            "--build-dir",
            str(args.build_dir or output / "build"),
            "--profile-dir",
            str(output / "profiling"),
            "--output",
            str(samples),
        ]
        if args.build_dir:
            command.append("--skip-build")
        collect = [command]
    return collect + [
        [
            sys.executable,
            str(tool / "fit_curve.py"),
            "--result",
            str(samples),
            "--report",
            str(output / "report.md"),
        ]
    ]
