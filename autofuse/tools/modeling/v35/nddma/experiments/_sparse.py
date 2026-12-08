# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Shared batch helpers for archived v35 NDDMA factor-CSV experiments."""

import os
import sys

from v35.dma.model_io import read_rows
from v35.dma.payload_experiment import ARCHIVE, TOOL

ARCHIVED_NDDMA = ARCHIVE / "mte2" / "nddma"


def nddma_raw_inputs(args, output, name, batches, collector, *, pool_gib=4):
    commands = []
    paths = []
    for batch, filename, policy in batches:
        cases = ARCHIVED_NDDMA / filename
        summarizer = [sys.executable, str(TOOL / "load_profile_csv.py"), str(cases)]
        if args.mode == "check":
            rows = read_rows(cases)
            if not rows or not {"train", "holdout"} <= {row["role"] for row in rows}:
                raise ValueError(f"{cases}: train and holdout are required")
            commands.append(summarizer)
            continue
        sample_name = f"{batch}.csv"
        samples = (
            args.samples_dir / name if args.mode == "fit" else output
        ) / sample_name
        paths.append((str(cases), str(samples)))
        if args.mode == "measure":
            if not args.build_dir:
                raise ValueError(
                    f"{name}: specify --build-dir with the DMA collector binaries"
                )
            run = output / batch
            collect = [
                "bash",
                str(TOOL / "collect.sh"),
                collector,
                str(args.build_dir),
                str(cases),
                policy,
                str(args.device_lock),
                str(run),
            ]
            if pool_gib and "ATT_FIXED_POOL_GIB" not in os.environ:
                collect = ["env", f"ATT_FIXED_POOL_GIB={pool_gib}", *collect]
            commands.append(collect)
            commands.append(
                summarizer
                + [
                    "--run",
                    str(run),
                    "--output",
                    str(samples),
                    "--schema",
                    "compact",
                    "--collector",
                    collector,
                    "--policy",
                    policy,
                ]
            )
    return commands, paths


def sparse_residual_commands(
    args, output, name, batches, *, collector="nddma", pool_gib=4, extra_fit_args=()
):
    plan, paths = nddma_raw_inputs(
        args, output, name, batches, collector, pool_gib=pool_gib
    )
    if paths:
        first, *rest = paths
        fit_cmd = [sys.executable, str(TOOL / "fit_sparse_nddma.py"), *first]
        for pair in rest:
            fit_cmd.extend(["--also", *pair])
        fit_cmd.extend(extra_fit_args)
        plan.append(fit_cmd)
    return plan


def factor_model_commands(
    args, output, name, filename, *, collector="nddma", pool_gib=4
):
    plan, paths = nddma_raw_inputs(
        args, output, name, (("normal", filename, "N"),), collector, pool_gib=pool_gib
    )
    for pair in paths:
        plan.append(
            [
                sys.executable,
                str(TOOL / "fit_dma_factor_model.py"),
                name,
                *pair,
                "--output",
                str(output / "fit.json"),
            ]
        )
    return plan
