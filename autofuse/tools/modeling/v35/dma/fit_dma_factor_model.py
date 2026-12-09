#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fit or validate archived v35 DMA factor-CSV models."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median


MODELS = (
    "aligned_few_core",
    "normal_loop_aligned",
    "fp16_packed_dim2",
    "fp32_narrow_source_extended",
    "fp32_packed_unit_axis",
    "fp16_medium_pitch_ng2",
)


def read_cases(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{path}: empty case inventory")
    return rows


def read_summary_json(cases, sample_path):
    records = json.loads(sample_path.read_text())
    by_id = {}
    for record in records:
        key = record["factor_id"]
        measured = float(record["cycles_per_api"])
        if not math.isfinite(measured) or measured <= 0:
            raise ValueError(f"{key}: non-positive cycles_per_api")
        by_id[key] = measured
    points = []
    for row in cases:
        key = row["factor_id"]
        if key not in by_id:
            raise ValueError(f"{key}: missing measurement in {sample_path}")
        points.append((row, by_id[key]))
    return points


def read_compact_slopes(cases, sample_path, window):
    short_calls, long_calls, samples_per_call = window
    samples = defaultdict(list)
    with sample_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["policy"] == "N" and row.get("warmup", "false").lower() != "true":
                samples[row["factor_id"], int(row["calls"])].append(
                    float(row["mte2_cycles_per_core"])
                )
    points = []
    for row in cases:
        key = row["factor_id"]
        short = samples[key, short_calls]
        long = samples[key, long_calls]
        if len(short) != samples_per_call or len(long) != samples_per_call:
            raise ValueError(
                f"{key}: requires {samples_per_call} samples for K={short_calls} and K={long_calls}"
            )
        measured = (median(long) - median(short)) / (long_calls - short_calls)
        if not math.isfinite(measured) or measured <= 0:
            raise ValueError(f"{key}: non-positive call slope")
        points.append((row, measured))
    return points


def payload_bytes(row):
    dims = [int(value) for value in row["dims"].split("x")]
    return math.prod(dims) * int(row["dtype_size"])


def fit_linear_bandwidth(points):
    """Weighted least squares for h + bytes / a (b = 0), matching LoadStoreFunc."""
    train = [
        (payload_bytes(row), measured)
        for row, measured in points
        if row["role"] == "train"
    ]
    if len(train) < 2:
        raise ValueError("at least two training points are required")
    s0 = sx = sxx = sy = sxy = 0.0
    for x, y in train:
        w = 1.0 / (y * y)
        s0 += w
        sx += w * x
        sxx += w * x * x
        sy += w * y
        sxy += w * x * y
    det = s0 * sxx - sx * sx
    if det <= 0:
        raise ValueError("training points do not identify intercept and bandwidth")
    head = (sy * sxx - sxy * sx) / det
    inv_a = (s0 * sxy - sx * sy) / det
    if head < 0:
        head, inv_a = 0.0, sxy / sxx
    if inv_a <= 0:
        raise ValueError("fit produced non-positive bandwidth slope")
    bandwidth = 1.0 / inv_a
    outcomes = []
    for row, measured in points:
        predicted = head + payload_bytes(row) / bandwidth
        outcomes.append(
            {
                "id": row["factor_id"],
                "role": row["role"],
                "measured": measured,
                "predicted": predicted,
                "relative_error": abs(predicted / measured - 1),
            }
        )
    return {
        "formula": "h + bytes / a",
        "h": head,
        "a": bandwidth,
        "b": 0.0,
        "points": outcomes,
    }


def evaluate_frozen(points, formula, predict_fn):
    outcomes = []
    for row, measured in points:
        predicted = predict_fn(row)
        outcomes.append(
            {
                "id": row["factor_id"],
                "role": row["role"],
                "measured": measured,
                "predicted": predicted,
                "relative_error": abs(predicted / measured - 1),
            }
        )
    return {"formula": formula, "points": outcomes}


def fit_fp16_medium_pitch_ng2(points):
    """Keep large-inner FP16 NG2 baseline and refit payload_delta on train."""
    records = []
    for row, measured in points:
        rows, width = map(int, row["dims"].split("x"))
        _, gm_pitch = map(int, row["gm_or_input_strides"].split("x"))
        cores = int(row["block_dim"])
        b_large = 2 * rows * width / 65536.0
        shared = max(cores - 32, 0) / 24.0
        gap = min(1, max(gm_pitch - rows, 0))
        base = 171.48824711051748 + b_large * (
            8983.8345837638135
            + 28.059865391365431 * shared
            + 35.194618896097147 * shared * gap
        )
        records.append((row, b_large, base, measured))
    train = [rec for rec in records if rec[0]["role"] == "train"]
    if not train:
        raise ValueError("no training points")
    denom = sum((x / y) ** 2 for _, x, _, y in train)
    if denom <= 0:
        raise ValueError("degenerate training points")
    payload_delta = sum((x / y) * (1.0 - b / y) for _, x, b, y in train) / denom
    outcomes = []
    for row, b_large, base, measured in records:
        predicted = base + payload_delta * b_large
        outcomes.append(
            {
                "id": row["factor_id"],
                "role": row["role"],
                "measured": measured,
                "before": base,
                "predicted": predicted,
                "relative_error": abs(predicted / measured - 1),
            }
        )
    return {
        "formula": "large_inner_fp16_ng2 + payload_delta * bytes / 65536",
        "payload_delta": payload_delta,
        "points": outcomes,
    }


def run_model(model, cases, sample_path):
    if model in ("aligned_few_core", "normal_loop_aligned"):
        points = read_summary_json(cases, sample_path)
        report = fit_linear_bandwidth(points)
    elif model == "fp16_packed_dim2":
        points = read_compact_slopes(cases, sample_path, (2, 10, 10))
        report = evaluate_frozen(
            points,
            "160 + bytes / (11.8292 + 6.6155 / cores)",
            lambda row: 160.0
            + payload_bytes(row) / (11.8292 + 6.6155 / int(row["block_dim"])),
        )
    elif model == "fp32_narrow_source_extended":
        points = read_compact_slopes(cases, sample_path, (1, 4, 4))
        report = evaluate_frozen(
            points,
            "267.664177 + n * (4.98188927 + 4.53423011 * max(cores - 32, 0) / 24)",
            lambda row: 267.664177
            + int(row["dims"].split("x")[-1])
            * (4.98188927 + 4.53423011 * max(int(row["block_dim"]) - 32, 0) / 24.0),
        )
    elif model == "fp32_packed_unit_axis":
        points = read_compact_slopes(cases, sample_path, (2, 10, 10))
        report = evaluate_frozen(
            points,
            "177.398972 + 76.277101 * bytes / 1024",
            lambda row: 177.398972 + 76.277101 * payload_bytes(row) / 1024.0,
        )
    else:
        points = read_compact_slopes(cases, sample_path, (2, 10, 10))
        report = fit_fp16_medium_pitch_ng2(points)

    holdout = []
    for item in report["points"]:
        if item["role"] == "holdout":
            holdout.append(item["relative_error"])
    if not holdout:
        raise ValueError("independent holdout is required")
    report["model"] = model
    report["max_holdout_error"] = max(holdout)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("cases", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        cases = read_cases(args.cases)
        report = run_model(args.model, cases, args.samples)
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"{exc}\n")
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")
    return int(report["max_holdout_error"] > 0.5)


if __name__ == "__main__":
    raise SystemExit(main())
