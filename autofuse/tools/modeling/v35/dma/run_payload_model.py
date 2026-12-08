# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Prepare, profile or refit one archived Load or Store descriptor family."""

import argparse
import csv
import json
import os
from functools import partial
from pathlib import Path
import subprocess
import sys
from statistics import mean

from model_io import collect_dma, read_rows
from payload_profile import (
    LOAD_WINDOWS,
    normalize_load,
    normalize_store,
    per_call,
    read_windows,
)
from prepare_cases import LOAD_FIELDS, STORE_FIELDS, factor_id, prepare

TOOL = Path(__file__).resolve().parent
sys.path.append(str(TOOL.parent / "mte2"))
from calibrate import cycles, fit, read_by_id, summarize  # noqa: E402

STORE_WINDOWS = {
    "store": (4, 16),
    "store_compact_loop": (1, 4, 16),
}


def load_factors(args, rows):
    selected = [
        row
        for row in rows
        if (row["model"], row["policy"]) == (args.model, args.policy)
    ]
    prepared = prepare(
        selected,
        args.model,
        args.policy,
        [],
        None,
        point_flush=int(not args.no_point_flush),
    )
    factors = [dict(zip(LOAD_FIELDS, fields)) for fields in prepared]
    if args.policy == "N-reverse":
        factors.reverse()
    points = {factor_id(row["case_id"]): row for row in selected}
    if len(points) != len(selected):
        raise ValueError("Load case identifiers are not unique after normalization")
    return (
        LOAD_FIELDS,
        factors,
        {factor["factor_id"]: points[factor["factor_id"]] for factor in factors},
    )


def normalized_store_factors(args, rows):
    if args.model == "StoreSmallPayload":
        selected = [row for row in rows if row["policy"] == args.policy]
        prepared = prepare(selected, args.model, args.policy, [], None)
        factors = [dict(zip(STORE_FIELDS, values)) for values in prepared]
        ids = {factor_id(row["case_id"]): row["case_id"] for row in selected}
    else:
        factors = [{**row, "id": row.get("id") or row["case"]} for row in rows]
        for factor in factors:
            factor.pop("case", None)
        ids = {}
    points = {}
    repeats = {}
    for factor in factors:
        base, suffix = factor["id"].rsplit("_", 1)
        if int(suffix) != int(factor["repeat"]):
            raise ValueError(f"{factor['id']}: repeat does not match identifier")
        point_id = ids.get(base, base)
        factor["point_id"] = point_id
        # Remove the repeat axis; a single fitted point has the same descriptor at each K.
        descriptor = {k: str(v) for k, v in factor.items() if k not in ("id", "repeat")}
        if point_id in points and points[point_id]["descriptor"] != descriptor:
            raise ValueError(f"{point_id}: different Store descriptors across repeats")
        points[point_id] = {
            "case_id": point_id,
            "dtype": factor["dtype"],
            "role": factor["role"],
            "dims": str(int(factor["block_bytes"]) // 4),
            "blocks": str(factor["cores"]),
            "rows": int(factor["block_count"]),
            "descriptor": descriptor,
        }
        counts = repeats.setdefault(point_id, [])
        counts.append(int(suffix))
    if not points or any(
        sorted(values) != list(STORE_WINDOWS[args.collector])
        for values in repeats.values()
    ):
        raise ValueError(
            "Store case inventory must cover all repeat windows exactly once"
        )
    extra = (
        ("outer", "ub_pitch_bytes", "gm_pitch_bytes")
        if args.collector == "store_compact_loop"
        else ()
    )
    return (*STORE_FIELDS, *extra), factors, points


def collect(args, fields, factors, points):
    run = args.output / "measure"
    factors_path = args.output / "factors.csv"
    with factors_path.open("x", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(factors)
    env = os.environ.copy()
    if args.pool_gib is not None:
        env.setdefault("ATT_FIXED_POOL_GIB", str(args.pool_gib))
    collect_dma(
        args.collector,
        args.build_dir,
        factors_path,
        args.cache_mode,
        args.device_lock,
        run,
        env=env,
        log=True,
    )
    if args.collector in LOAD_WINDOWS:
        calls, warmup, samples = LOAD_WINDOWS[args.collector]
        lookup = {}
        for row in factors:
            lookup[row["factor_id"]] = {k: str(v) for k, v in row.items()}
        sync_mode = (
            "span_store" if args.collector == "nddma_full_store" else "tail_store"
        )
        windows = read_windows(
            run,
            "att_mte2_fixed_pool_kernel",
            "mte2",
            lookup,
            args.cache_mode,
            partial(normalize_load, sync_mode=sync_mode),
            warmup,
            samples,
        )
    else:
        calls = STORE_WINDOWS[args.collector]
        lookup = {row["id"]: {k: str(v) for k, v in row.items()} for row in factors}
        windows = read_windows(
            run,
            "store_stride_dtype_kernel",
            "mte3",
            lookup,
            args.cache_mode,
            normalize_store,
            3,
            10,
        )
    if windows.keys() != points.keys():
        raise ValueError("Measured point IDs do not match the descriptor inventory")
    measured = {}
    for key, point in points.items():
        try:
            measured[point["case_id"]] = per_call(windows[key], calls, args.metric)
        except ValueError as exc:
            raise ValueError(f"{point['case_id']}: {exc}") from exc
    with (args.output / "samples.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case_id", "measured_cycles"))
        writer.writerows(measured.items())
    (args.output / "windows.json").write_text(json.dumps(windows, indent=2) + "\n")
    return measured


def fit_compact_store(points):
    one = []
    for point in points:
        if point["role"] == "train_1row" and point["rows"] == 1:
            one.append(point["measured"])
    multi = [p for p in points if p["role"] == "train" and p["rows"] > 1]
    if (
        not one
        or len({p["rows"] for p in multi}) < 2
        or not any(p["role"] == "holdout" for p in points)
    ):
        raise ValueError(
            "Compact Store needs independent one-row/multirow training and holdout"
        )
    xbar = mean(p["rows"] for p in multi)
    slope = sum((p["rows"] - xbar) * p["measured"] for p in multi) / sum(
        (p["rows"] - xbar) ** 2 for p in multi
    )
    intercept = mean(p["measured"] for p in multi) - slope * xbar
    single = mean(one)
    for point in points:
        point["predicted"] = (
            single if point["rows"] == 1 else intercept + slope * point["rows"]
        )
    if any(point["predicted"] <= 0 for point in points):
        raise ValueError("Compact Store fitted a non-positive estimate")
    return {
        "parameters": {"single_row": single, "intercept": intercept, "slope": slope},
        "errors_by_role": summarize(points),
    }


def evaluate(args, points, measured, frozen):
    evaluated = []
    for point in points.values():
        case = point["case_id"]
        prediction = frozen.get(case, {}).get("model_predict_cycles")
        evaluated.append(
            {
                **point,
                "measured": measured[case],
                "predicted": cycles(prediction) if prediction else None,
            }
        )
    frozen_errors = summarize(evaluated)
    if args.fit == "payload":
        report = fit(evaluated, args.model)
        report["formula"] = "h + bytes / (a + b / cores)"
        if "k" in report["parameters"]:
            report["formula"] += " + k * capped_gm_gap_bytes * rows"
    elif args.fit == "compact":
        report = fit_compact_store(evaluated)
        report["formula"] = "single_row if rows == 1 else intercept + slope * rows"
    else:
        report = {"errors_by_role": frozen_errors}
    if frozen and args.fit != "frozen":
        report["frozen_errors_by_role"] = frozen_errors
    report.update(
        model=args.model,
        policy=args.policy,
        cache_mode=args.cache_mode,
        collector=args.collector,
        measurement_mode=args.mode,
        device_metric=args.metric,
        fit=args.fit,
        case_count=len(evaluated),
    )
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("check", "measure", "fit"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--policy", required=True)
    parser.add_argument(
        "--collector", choices=(*LOAD_WINDOWS, *STORE_WINDOWS), required=True
    )
    parser.add_argument(
        "--cache-mode", choices=("N", "C", "H", "normal", "bypass"), required=True
    )
    parser.add_argument(
        "--fit", choices=("payload", "compact", "frozen"), required=True
    )
    parser.add_argument("--metric", choices=("slope", "first_call"), default="slope")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--device-lock", type=Path)
    parser.add_argument("--pool-gib", type=int)
    parser.add_argument("--no-point-flush", action="store_true")
    args = parser.parse_args()
    if args.mode != "check" and not args.output:
        parser.error("--output is required to measure or fit")
    if args.mode == "measure" and (not args.build_dir or not args.device_lock):
        parser.error("--build-dir and --device-lock are required for measure")
    if args.mode == "fit" and not args.samples:
        parser.error("--samples is required for fit")
    try:
        rows = read_rows(args.cases)
        prepare_factors = (
            load_factors if args.collector in LOAD_WINDOWS else normalized_store_factors
        )
        fields, factors, points = prepare_factors(args, rows)
        frozen = read_by_id(args.frozen) if args.frozen else {}
        if args.mode == "check":
            print(
                f"{args.model}/{args.policy}: {len(points)} descriptors, {len(factors)} input rows ({args.fit})"
            )
            return
        args.output.mkdir()
        if args.mode == "measure":
            measured = collect(args, fields, factors, points)
        else:
            samples = read_by_id(args.samples)
            measured = {
                row["case_id"]: cycles(samples[row["case_id"]]["measured_cycles"])
                for row in points.values()
            }
        evaluate(args, points, measured, frozen)
    except (
        ImportError,
        KeyError,
        OSError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
