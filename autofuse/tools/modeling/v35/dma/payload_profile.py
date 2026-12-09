# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Read effective MTE2/MTE3 cost from the DMA microbenchmarks."""

import csv
import json
import math
from collections import defaultdict
from decimal import Decimal
from statistics import median, mean


LOAD_WINDOWS = {
    "steady": ((16, 32, 64, 128), 3, 10),
    "stability": ((1, 2, 4, 10), 32, 64),
    "loop": ((1, 2, 4, 10), 16, 16),
    "nddma": ((1, 2, 4, 10), 3, 10),
    "nddma_full_store": ((1, 2, 4, 10), 3, 10),
    "nddma_long": ((1, 2, 3, 4), 1, 4),
    "nddma_grid": ((1, 3, 6, 9), 1, 4),
}


def kernel_rows(run, name):
    profiles = list((run / "profile").rglob("op_summary*.csv"))
    if len(profiles) != 1:
        raise ValueError(f"{run}: expected one op_summary CSV, found {len(profiles)}")
    with profiles[0].open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if name in row["Op Name"]]
    return sorted(rows, key=lambda row: Decimal(row["Task Start Time(us)"].strip()))


def read_launch_cycles(run, name, pipe, cases, protocol, normalize, warmups, samples):
    rows = kernel_rows(run, name)
    with (run / "launches.jsonl").open() as stream:
        launches = [json.loads(line) for line in stream]
    if not launches or len(rows) != len(launches):
        raise ValueError(f"{run}: launch/profile count mismatch")
    windows = defaultdict(dict)
    for index, (launch, row) in enumerate(zip(launches, rows)):
        case, calls, warmup = normalize(launch, cases, protocol)
        if int(row["Block Num"]) != launch["cores"] or launch["launch"] != index:
            raise ValueError(
                f"{run}: kernel/profile identity mismatch at launch {index}"
            )
        sample = launch["sample"]
        window = windows[case, calls]
        if (
            not 0 <= sample < warmups + samples
            or (sample < warmups) != warmup
            or sample in window
        ):
            raise ValueError(f"{case}: unexpected or repeated sample {sample}")
        cycles = (
            float(row["aiv_total_cycles"])
            * float(row[f"aiv_{pipe}_ratio"])
            / launch["cores"]
        )
        if not math.isfinite(cycles) or cycles < 0:
            raise ValueError(f"{case}: invalid {pipe} cycles")
        window[sample] = cycles
    for (case, calls), window in windows.items():
        if len(window) != warmups + samples:
            raise ValueError(f"{case}: incomplete call window K={calls}")
    return windows


def read_windows(run, name, pipe, cases, protocol, normalize, warmups, samples):
    windows = read_launch_cycles(
        run, name, pipe, cases, protocol, normalize, warmups, samples
    )
    medians = defaultdict(dict)
    for (case, calls), window in windows.items():
        medians[case][calls] = median(
            window[i] for i in range(warmups, warmups + samples)
        )
    return medians


def normalize_load(launch, cases, protocol, sync_mode="tail_store"):
    factor = cases[launch["factor"]]
    expected_protocol = {
        "N": "N_fresh_normal",
        "C": "C_unique_disable",
        "H": "H_reuse_normal",
    }[protocol]
    if (
        int(factor["block_dim"]) != launch["cores"]
        or factor["api"] != launch["api"]
        or launch["verify"]
        or launch["sync_mode"] != sync_mode
        or launch["protocol"] != expected_protocol
        or int(factor["dtype_size"]) != launch["dtype_size"]
    ):
        raise ValueError(f"{launch['factor']}: Load descriptor or protocol mismatch")
    return factor["factor_id"], launch["calls"], launch["warmup"]


def normalize_store(launch, cases, protocol):
    factor = cases[launch["case"]]
    keys = (
        "dtype",
        "role",
        "block_count",
        "block_bytes",
        "stride_bytes",
        "cores",
        "repeat",
    )
    if (
        any(str(launch[key]) != factor[key] for key in keys)
        or launch["l2_hint"] != {"normal": "normal", "bypass": "disable"}[protocol]
    ):
        raise ValueError(f"{launch['case']}: Store descriptor or protocol mismatch")
    return factor["point_id"], launch["repeat"], launch["prewarm"]


def per_call(values, calls, method):
    if values.keys() != set(calls):
        raise ValueError(f"Expected calls {calls}, got {sorted(values)}")
    if method == "first_call":
        measured = values[1]
    else:
        avg = mean(calls)
        measured = sum((k - avg) * values[k] for k in calls) / sum(
            (k - avg) ** 2 for k in calls
        )
    if not math.isfinite(measured) or measured <= 0:
        raise ValueError(f"Non-positive per-call cycles: {measured:.6g}")
    return measured
