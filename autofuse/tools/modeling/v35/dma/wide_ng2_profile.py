#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate, prepare, and summarize wide FP16 NG2 collector runs."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from payload_profile import kernel_rows

BATCHES = ("balanced-grid", "address-order", "address-spacing", "input-count")
BENCH_COLUMNS = (
    "id",
    "role",
    "rows",
    "row_length",
    "inner_width",
    "tile_rows",
    "cores",
    "rounds",
    "inputs",
    "pitch_padding_elt",
    "sample_band_skew_elt",
    "order",
    "input_skew_elt",
)
VALID_ROLES = {"train", "holdout", "known", "control"}


def read_cases(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"batch", *BENCH_COLUMNS}
    if not rows or not required <= set(rows[0].keys()):
        raise ValueError(f"{path}: missing rows or required columns")
    seen = set()
    for row in rows:
        key = (row["batch"], row["id"])
        if not row["batch"] or not row["id"] or key in seen:
            raise ValueError(f"{path}: empty or duplicate case {key!r}")
        if row["role"] not in VALID_ROLES:
            raise ValueError(f"{path}: invalid role {row['role']!r}")
        for col in BENCH_COLUMNS[2:]:
            value = int(row[col])
            if col in ("pitch_padding_elt", "sample_band_skew_elt", "input_skew_elt"):
                if value < 0:
                    raise ValueError(f"{path}: negative {col} in {key!r}")
            elif value <= 0:
                raise ValueError(f"{path}: non-positive {col} in {key!r}")
        seen.add(key)
    roles = {row["role"] for row in rows}
    if not {"train", "holdout"} <= roles:
        raise ValueError(f"{path}: train and holdout are required")
    return rows


def prepare_batch(rows, batch, output):
    selected = [row for row in rows if row["batch"] == batch]
    if not selected:
        raise ValueError(f"No wide_ng2 cases found for batch {batch!r}")
    with output.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=BENCH_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(selected)


def summarize_runs(rows, run_specs, policy, output):
    by_batch = defaultdict(dict)
    for row in rows:
        by_batch[row["batch"]][row["id"]] = row
    run_map = {}
    for spec in run_specs:
        if "=" not in spec:
            raise ValueError(f"Expected BATCH=RUN_DIR, got {spec!r}")
        batch, run_dir = spec.split("=", 1)
        run_map[batch] = Path(run_dir)
    if set(run_map) != set(by_batch):
        raise ValueError(
            f"Run batches {sorted(run_map)} do not match CSV batches {sorted(by_batch)}"
        )

    records = []
    for batch, expected_cases in by_batch.items():
        run = run_map[batch]
        profile_rows = kernel_rows(run, "ProductionWideNddma")
        with (run / "launches.jsonl").open() as stream:
            launches = [json.loads(line) for line in stream]
        if not launches or len(profile_rows) != len(launches):
            raise ValueError(f"{run}: launch/profile count mismatch")
        seen_samples = defaultdict(set)
        for launch, prow in zip(launches, profile_rows):
            case_id = launch["case"]
            if case_id not in expected_cases:
                raise ValueError(f"{run}: unexpected case {case_id!r}")
            expected = expected_cases[case_id]
            sample = int(launch["sample"])
            cores = int(launch["cores"])
            if (
                cores != int(expected["cores"])
                or int(prow["Block Num"]) != cores
                or int(launch["repeat"]) != int(expected["rounds"])
                or launch["role"] != expected["role"]
                or not 0 <= sample < 13
                or bool(launch["warmup"]) != (sample < 3)
                or sample in seen_samples[case_id]
            ):
                raise ValueError(f"{run}: identity mismatch for {batch}/{case_id}")
            seen_samples[case_id].add(sample)
            if sample < 3:
                continue
            cycles = (
                float(prow["aiv_total_cycles"]) * float(prow["aiv_mte2_ratio"]) / cores
            )
            if not math.isfinite(cycles) or cycles <= 0:
                raise ValueError(f"{run}: invalid mte2 cycles for {batch}/{case_id}")
            records.append((batch, case_id, policy, cycles))
        for case_id in expected_cases:
            if len(seen_samples[case_id]) != 13:
                raise ValueError(f"{run}: incomplete samples for {batch}/{case_id}")

    with output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("batch", "id", "policy", "mte2_cycles_per_core"))
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--prepare-batch")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--policy", choices=("normal", "bypass"), default="normal")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        rows = read_cases(args.cases)
        if args.prepare_batch:
            if not args.output:
                parser.error("--prepare-batch requires --output")
            prepare_batch(rows, args.prepare_batch, args.output)
        elif args.summarize:
            if not args.output or not args.run:
                parser.error("--summarize requires --output and --run")
            summarize_runs(rows, args.run, args.policy, args.output)
        else:
            print(
                f"{args.cases.name}: {len(rows)} wide_ng2 cases across {len({r['batch'] for r in rows})} batches"
            )
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
