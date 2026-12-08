# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Reuse the exact Load collectors and historical specialized fitters."""

import os
import sys

from v35.dma.payload_experiment import ARCHIVE, TOOL, payload_commands

ARCHIVED_LOAD = ARCHIVE / "mte2" / "load"


def raw_inputs(
    args, output, name, batches, collector, *, schema="compact", pool_gib=None
):
    commands = []
    paths = []
    for batch, filename, policy in batches:
        cases = ARCHIVED_LOAD / filename
        summarizer = [sys.executable, str(TOOL / "load_profile_csv.py"), str(cases)]
        if args.mode == "check":
            commands.append(summarizer)
            continue
        filename = f"{batch}.csv"
        samples = (args.samples_dir / name if args.mode == "fit" else output) / filename
        paths.append((str(cases), str(samples)))
        if args.mode == "measure":
            if not args.build_dir:
                raise ValueError(
                    f"{name}: specify --build-dir with the DMA collector binaries"
                )
            run = output / batch
            command = [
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
                command = ["env", f"ATT_FIXED_POOL_GIB={pool_gib}", *command]
            commands.append(command)
            if collector != "transpose_pipeline":
                commands.append(
                    summarizer
                    + [
                        "--run",
                        str(run),
                        "--output",
                        str(samples),
                        "--schema",
                        schema,
                        "--collector",
                        collector,
                        "--policy",
                        policy,
                    ]
                )
    return commands, paths


def fitter(script, *args):
    return [sys.executable, str(TOOL / script), *args]


def loop_factor_commands(args, output, name, relative_cases):
    from v35.dma.model_io import read_rows

    cases = ARCHIVED_LOAD / relative_cases
    if args.mode == "check":
        rows = read_rows(cases)
        if not rows or not {"train", "holdout"} <= {row["role"] for row in rows}:
            raise ValueError(f"{cases}: train and holdout are required")
        return [[sys.executable, str(TOOL / "load_profile_csv.py"), str(cases)]]
    if args.mode == "fit":
        samples = args.samples_dir / name / "samples.json"
        return [
            fitter(
                "fit_dma_factor_model.py",
                name,
                str(cases),
                str(samples),
                "--output",
                str(output / "fit.json"),
            )
        ]
    if not args.build_dir:
        raise ValueError(f"{name}: specify --build-dir with the DMA collector binaries")
    run = output / "collection"
    samples = output / "samples.json"
    collect = [
        "bash",
        str(TOOL / "collect.sh"),
        "loop",
        str(args.build_dir),
        str(cases),
        "C",
        str(args.device_lock),
        str(run),
    ]
    if "ATT_FIXED_POOL_GIB" not in os.environ:
        collect = ["env", "ATT_FIXED_POOL_GIB=4", *collect]
    return [
        collect,
        [
            sys.executable,
            str(TOOL / "summarize_nddma.py"),
            str(cases),
            str(run),
            str(samples),
            "--samples-per-k",
            "16",
        ],
        fitter(
            "fit_dma_factor_model.py",
            name,
            str(cases),
            str(samples),
            "--output",
            str(output / "fit.json"),
        ),
    ]


_STANDARD_LOAD_MODELS = {
    "aligned_dense": ("LoadAlignedDensePayload", "stability", "frozen"),
    "aligned_loop": ("LoadAlignedLoopPayload", "stability", "frozen"),
    "narrow_loop": ("LoadNarrowLoopPayload", "loop", "payload"),
    "small_payload": ("LoadSmallPayload", "steady", "payload"),
    "small_payload_compact": ("LoadSmallPayloadCompact", "steady", "payload"),
}


def standard_load_commands(args, output, name):
    model, collector, fit = _STANDARD_LOAD_MODELS[name]
    policies, metric = {
        "steady": ((("N", "N"), ("C", "C")), "slope"),
        "loop": (
            (("N-forward", "N"), ("C-forward", "C"), ("N-reverse", "N")),
            "first_call",
        ),
        "stability": (
            (("N-forward", "N"), ("C-forward", "C"), ("N-reverse", "N")),
            "first_call",
        ),
    }[collector]
    return payload_commands(
        args,
        output,
        name=name,
        model=model,
        cases="mte2/load/cases.csv",
        collector=collector,
        policies=policies,
        fit=fit,
        metric=metric,
        frozen="mte2/load/results/pr2921-d68/samples.csv",
        pool_gib=6 if name == "small_payload_compact" else None,
    )
