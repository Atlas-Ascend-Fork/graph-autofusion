#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate and summarize narrow-source NDDMA runs for calibrate.py."""

import argparse
import csv
from pathlib import Path

from model_io import read_rows
from payload_profile import LOAD_WINDOWS, normalize_load, per_call, read_windows
from prepare_cases import factor_id, prepare

MODEL = "NG2 narrow source FP32"
POLICY = "N_fresh_normal"
SHORT_ROLES = ("train", "holdout", "known", "domain_control")
LONG_ROLES = ("frozen_fit_validation",)


def validate_cases(cases_path):
    rows = read_rows(cases_path)
    short_rows = prepare(rows, MODEL, POLICY, list(SHORT_ROLES), None)
    long_rows = prepare(rows, MODEL, POLICY, list(LONG_ROLES), None)
    by_factor = {}
    for row in rows:
        if (row["model"], row["policy"]) != (MODEL, POLICY):
            raise ValueError(
                f"{cases_path}: unexpected model/policy in {row['case_id']!r}"
            )
        fid = factor_id(row["case_id"])
        if fid in by_factor:
            raise ValueError(f"{cases_path}: duplicate normalized factor_id {fid!r}")
        by_factor[fid] = row["case_id"]
    if len(short_rows) + len(long_rows) != len(rows):
        raise ValueError(
            f"{cases_path}: prepared rows ({len(short_rows)}+{len(long_rows)}) do not cover {len(rows)} cases"
        )
    return rows, by_factor


def summarize(cases_path, nddma_factors, nddma_run, long_factors, long_run, output):
    rows, by_factor = validate_cases(cases_path)
    measured = {}
    for collector, factors_path, run_dir in (
        ("nddma", nddma_factors, nddma_run),
        ("nddma_long", long_factors, long_run),
    ):
        calls, warmups, samples = LOAD_WINDOWS[collector]
        factors = {row["factor_id"]: row for row in read_rows(factors_path)}
        windows = read_windows(
            run_dir,
            "att_mte2_fixed_pool_kernel",
            "mte2",
            factors,
            "N",
            normalize_load,
            warmups,
            samples,
        )
        if windows.keys() != factors.keys():
            raise ValueError(f"{run_dir}: measured factors do not match {factors_path}")
        for fid, values in windows.items():
            case_id = by_factor[fid]
            measured[case_id] = per_call(values, calls, "slope")

    expected_ids = [row["case_id"] for row in rows]
    if set(measured) != set(expected_ids):
        raise ValueError(
            "Summarized narrow_source runs do not cover all archived case IDs"
        )

    with output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case_id", "measured_cycles", "model_predict_cycles"))
        for case_id in expected_ids:
            writer.writerow((case_id, measured[case_id], ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--nddma-factors", type=Path)
    parser.add_argument("--nddma-run", type=Path)
    parser.add_argument("--nddma-long-factors", type=Path)
    parser.add_argument("--nddma-long-run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.summarize:
            required = (
                args.nddma_factors,
                args.nddma_run,
                args.nddma_long_factors,
                args.nddma_long_run,
                args.output,
            )
            if not all(required):
                parser.error("--summarize requires factor CSVs, run dirs, and --output")
            summarize(
                args.cases,
                args.nddma_factors,
                args.nddma_run,
                args.nddma_long_factors,
                args.nddma_long_run,
                args.output,
            )
        else:
            rows, _ = validate_cases(args.cases)
            print(f"{args.cases.name}: {len(rows)} narrow_source descriptors")
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
