# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Validate a Load profiling run and export raw cycles for the calibrated fitters."""

import argparse
import csv
from functools import partial
from pathlib import Path

from payload_profile import LOAD_WINDOWS, normalize_load, read_launch_cycles

SHORT_COLLECTORS = ("nddma", "nddma_long", "nddma_grid")
COMPACT_COLUMNS = ("factor_id", "policy", "calls", "sample", "mte2_cycles_per_core")
PAYLOAD_COLUMNS = ("factor", "policy", "calls", "sample", "warmup", "cycles")


def read_cases(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        cases = {}
        for row in reader:
            key = row["factor_id"]
            dims = row["dims"].split("x")
            gm = row["gm_or_input_strides"].split("x")
            ub = row["ub_or_output_strides"].split("x")
            if (
                not key
                or key in cases
                or not 1 <= int(row["block_dim"]) <= 64
                or not len(dims) == len(gm) == len(ub)
                or any(int(value) <= 0 for value in dims)
                or any(int(value) < 0 for value in gm + ub)
            ):
                raise ValueError(f"{path}: invalid or duplicate descriptor {key!r}")
            cases[key] = row
    if not cases:
        raise ValueError(f"{path}: empty case inventory")
    return cases


def write_cycles(args, cases):
    calls, warmups, samples = LOAD_WINDOWS[args.collector]
    sync_mode = "matrix_store" if args.collector == "nddma_grid" else "tail_store"
    windows = read_launch_cycles(
        args.run,
        "att_mte2_fixed_pool_kernel",
        "mte2",
        cases,
        args.policy,
        partial(normalize_load, sync_mode=sync_mode),
        warmups,
        samples,
    )
    if windows.keys() != {(case, count) for case in cases for count in calls}:
        raise ValueError("Profile windows do not cover the full Load case inventory")
    with args.output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            COMPACT_COLUMNS if args.schema == "compact" else PAYLOAD_COLUMNS
        )
        for (case, count), values in windows.items():
            for sample, value in sorted(values.items()):
                if args.schema == "compact":
                    if sample >= warmups:
                        writer.writerow((case, args.policy, count, sample, value))
                else:
                    writer.writerow(
                        (case, args.policy, count, sample, sample < warmups, value)
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--collector", choices=SHORT_COLLECTORS)
    parser.add_argument("--policy", choices=("N", "C"), default="N")
    parser.add_argument("--schema", choices=("compact", "payload"), default="compact")
    args = parser.parse_args()
    if args.run and not (args.output and args.collector):
        parser.error("--run requires --output and --collector")
    try:
        cases = read_cases(args.cases)
        if args.run:
            write_cycles(args, cases)
        else:
            print(f"{args.cases.name}: {len(cases)} Load descriptors")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
