# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Batch adapter for archived DMA payload and Store descriptor experiments."""

from pathlib import Path
import sys

TOOL = Path(__file__).resolve().parent
ARCHIVE = TOOL.parents[4] / "autofuse" / "att" / "modeling" / "v35"


def payload_commands(
    args,
    output,
    *,
    name,
    model,
    cases,
    collector,
    policies,
    fit="payload",
    metric="slope",
    frozen=None,
    pool_gib=None,
    no_point_flush=False,
):
    if args.mode == "measure" and not args.build_dir:
        raise ValueError(f"{name}: specify --build-dir with the DMA collector binaries")
    commands = []
    for policy, cache_mode in policies:
        command = [
            sys.executable,
            str(TOOL / "run_payload_model.py"),
            "--mode",
            args.mode,
            "--model",
            model,
            "--cases",
            str(ARCHIVE / cases),
            "--collector",
            collector,
            "--policy",
            policy,
            "--cache-mode",
            cache_mode,
            "--fit",
            fit,
            "--metric",
            metric,
        ]
        if no_point_flush:
            command.append("--no-point-flush")
        if frozen:
            command.extend(["--frozen", str(ARCHIVE / frozen)])
        if args.mode != "check":
            command.extend(["--output", str(output / policy)])
        if args.mode == "measure":
            command.extend(
                [
                    "--build-dir",
                    str(args.build_dir),
                    "--device-lock",
                    str(args.device_lock),
                ]
            )
            if pool_gib:
                command.extend(["--pool-gib", str(pool_gib)])
        if args.mode == "fit":
            command.extend(
                ["--samples", str(args.samples_dir / name / f"{policy}.csv")]
            )
        commands.append(command)
    return commands
