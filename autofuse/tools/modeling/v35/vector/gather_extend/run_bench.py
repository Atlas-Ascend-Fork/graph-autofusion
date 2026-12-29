#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Build, run and profile the GatherExtend bench for a set of cases."""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from case_io import ARCHIVE, ARGS, BATCHES, PATHS, RESULTS, TYPES, load_cases, write_csv


def execute(cmd, log, count):
    with log.open("w") as output:
        subprocess.run(
            cmd, stdout=output, stderr=subprocess.STDOUT, check=True, timeout=300
        )
    results = re.findall(r"^VERIFY,(PASS|FAILED),(\d+)$", log.read_text(), re.M)
    if len(results) != count:
        raise ValueError(
            f"expected {count} validation records, got {len(results)} in {log}"
        )
    return results


def parse_tasks(path, rows, repeats):
    with path.open() as f:
        tasks = [r for r in csv.DictReader(f) if "gather_bench" in r["OP Type"]]
    tasks.sort(key=lambda t: Decimal(t["Task Start Time(us)"].strip()))
    if (
        len(tasks) != len(rows) * repeats
        or len({t["Stream ID"] for t in tasks}) != 1
        or len({t["Task ID"] for t in tasks}) != len(tasks)
    ):
        raise ValueError("ambiguous task mapping")
    for i, task in enumerate(tasks):
        row = rows[i // repeats]
        dtype = "i" if row["index_bits"] == "32" else "l"
        code = TYPES.index(row.get("dtype", "fp32"))
        negative = int(int(row.get("mode", 0)) in (1, 2))
        symbol = f"gather_benchILi{code}E{dtype}Li{int(row['case_number']) - 1}ELi{row.get('axes', 1)}ELb{negative}EE"
        # A non-positive Block Num means msprof reported no valid core count; count it as a single block.
        block_num = int(task["Block Num"])
        if block_num <= 0:
            block_num = 1
        if (
            symbol not in task["OP Type"]
            or block_num != 1
            or task["Task Type"] != "AI_VECTOR_CORE"
        ):
            raise ValueError(f"task mismatch at {row['case_id']}")
    return tasks


def delta_samples(rows):
    result = []
    for i in range(0, len(rows), 3):
        end = i + 3
        group = rows[i:end]
        row = {
            k: v
            for k, v in group[0].items()
            if k not in ("calls", "duration_us", "cycles", "task_ids")
        }
        row.update(
            status="FAILED",
            measured_cycles="",
            delta12="",
            delta24="",
            delta_gap_pct="",
        )
        result.append(row)
        if any(r["status"] != "PASS" for r in group):
            continue
        a, b, c = (r["measured_cycles"] for r in group)
        d1, d2 = b - a, (c - b) / 2
        row.update(delta12=d1, delta24=d2)
        if min(d1, d2) > 0:
            cost = (c - a) / 3
            row.update(
                status="PASS",
                measured_cycles=cost,
                delta_gap_pct=100 * abs(d1 - d2) / cost,
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ARCHIVE / "cases.csv")
    parser.add_argument(
        "--batch", action="append", choices=BATCHES, help="run only these experiments"
    )
    parser.add_argument("--delta", action="store_true")
    parser.add_argument("--repeats", type=int, default=5, choices=range(1, 32))
    opts = parser.parse_args()
    cases = opts.cases if opts.cases.exists() else ARCHIVE / opts.cases
    rows = []
    for row in load_cases(cases):
        if not opts.batch or row.get("batch") in opts.batch:
            rows.append(row)
    run = ARCHIVE / "profiling" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    print(run, flush=True)
    write_csv(run / "cases.csv", rows)
    tiles = run / "tiles.txt"
    args = ARGS
    suffix = []
    if opts.delta:
        expanded = []
        for r in rows:
            for c in (1, 2, 4):
                expanded.append(dict(r, calls=str(c)))
        rows = expanded
        args = ARGS + ["calls"]
        suffix = ["--delta"]
    tiles.write_text(
        "".join(
            " ".join(r[k] for k in args)
            + f" {TYPES.index(r.get('dtype', 'fp32'))} {r.get('axes', 1)} {r.get('gap', 0)}"
            f" {r.get('radix', 2)} {r.get('mode', 0)}\n"
            for r in rows
        )
    )
    for row in rows:
        row.update(
            actual_branch="",
            status="FAILED",
            task_ids="",
            cycles="",
            measured_cycles="",
            duration_us="",
        )
    probe = ["./build/gather_probe", str(tiles), "1"] + suffix
    app = ["./build/gather_bench", str(tiles), str(opts.repeats)] + suffix
    cmd = ["msprof", f"--output={run}", "--application=" + " ".join(app)]
    header = Path("gather.h")
    if not header.exists():
        header = Path("../../../../../v35/ascendc/api_regbase/gather.h")
    artifacts = [
        header,
        Path("build/gather_probe"),
        Path("build/gather_bench"),
        run / "cases.csv",
    ]
    manifest = dict(
        commands=[probe, cmd],
        msprof=str(Path(shutil.which("msprof")).resolve()),
        sha256={
            str(p.relative_to(ARCHIVE) if p.is_absolute() else p): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in artifacts
        },
    )
    try:
        diagnostic = execute(probe, run / "probe.log", len(rows))
        manifest["device"] = next(
            s
            for s in (run / "probe.log").read_text().splitlines()
            if s.startswith("DEVICE,")
        )
        for row, (_, code) in zip(rows, diagnostic):
            row["actual_branch"] = PATHS[int(code)]
        print(
            "probe matches",
            sum(r["expected_branch"] == r["actual_branch"] for r in rows),
            flush=True,
        )
        verified = execute(cmd, run / "bench.log", len(rows))
        (summary,) = run.rglob("op_summary_*.csv")
        manifest["summary"] = str(summary.relative_to(ARCHIVE))
        tasks = parse_tasks(summary, rows, opts.repeats)
        for i, row in enumerate(rows):
            begin = i * opts.repeats
            end = (i + 1) * opts.repeats
            group = tasks[begin:end]
            row["task_ids"] = " ".join(t["Task ID"] for t in group)
            row["cycles"] = " ".join(t["aiv_total_cycles"] for t in group)
            if (
                diagnostic[i][0] != "PASS"
                or verified[i][0] != "PASS"
                or row["expected_branch"] != row["actual_branch"]
            ):
                continue
            try:
                cycles = [float(t["aiv_total_cycles"]) for t in group]
                duration = [float(t["Task Duration(us)"]) for t in group]
            except ValueError:
                continue
            if all(math.isfinite(x) and x > 0 for x in cycles + duration):
                row.update(
                    status="PASS",
                    measured_cycles=statistics.median(cycles),
                    duration_us=statistics.median(duration),
                )
    finally:
        if opts.delta:
            write_csv(run / "raw.csv", rows)
            rows = delta_samples(rows)
        write_csv(run / "samples.csv", rows)
        (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"append the rows of {run / 'samples.csv'} to {RESULTS}", flush=True)
    failed = [r["case_id"] for r in rows if r["status"] != "PASS"]
    print(len(rows), "cases, failed", failed)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
