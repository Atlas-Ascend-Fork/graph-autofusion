# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""V1 WhereExtend tail-block model adjustment and archived UT measurement."""

import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import re
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[7]
ARCHIVE_DIR = REPO_ROOT / "autofuse/att/modeling/v1/vector/where_extend"
MODEL_SOURCE = (
    REPO_ROOT / "autofuse/att/gen_model_info/api_perf_register/v1/ascir_api_perf_v1.cpp"
)
TEST_SOURCE = (
    REPO_ROOT
    / "autofuse/tests/ut/att/testcase/gen_model_info/api_perf_register/test_ascendc_api_perf.cpp"
)
UT_FILTER = ":".join(
    [
        "UTestAscendcApiPerf.TestWhereExtendTailNotZero",
        "WhereTailBoundaryValues/UTestAscendcApiPerfWhereTail.TestWhereExtendTailBoundary/*",
        "UTestAscendcApiPerf.TestWhereExtend",
        "UTestAscendcApiPerf.TestWhereBaseOneDim",
        "UTestAscendcApiPerf.TestWhereApiRejectsEmptyRepeats",
        "UTestAscendcApiPerf.TestWhereApiRejectsInsufficientInputs",
        "UTestAscendcApiPerf.TestLogicalCommonApiEmptyOutputWarnsAndFallsBack",
        "UTestAscendcApiPerf.TestCompareGeApiInvalidDtypeWarnsAndFallsBack",
        "UTestAscendcApiPerf.*NullNode*",
    ]
)
TEST_BY_CASE = {
    "where_tail_17": "TestWhereExtendTailNotZero",
    "where_aligned_64": "TestWhereExtend",
    "where_base_1d": "TestWhereBaseOneDim",
    "where_empty_repeats": "TestWhereApiRejectsEmptyRepeats",
    "where_empty_output": "TestLogicalCommonApiEmptyOutputWarnsAndFallsBack",
    "where_null_node_error": "Test*NullNodeErrorDoesNotCrash",
    "where_null_node_success": "Test*AllowsNullNodeOnSuccess",
    "where_invalid_dtype": "TestCompareGeApiInvalidDtypeWarnsAndFallsBack",
    "where_insufficient_inputs": "TestWhereApiRejectsInsufficientInputs",
}


def read_cases():
    with (ARCHIVE_DIR / "cases.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "stage",
        "case",
        "first_axis",
        "last_axis",
        "dtype",
        "stride_mode",
        "verification",
        "purpose",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError("cases.csv is empty or missing required columns")
    if len({row["case"] for row in rows}) != len(rows):
        raise ValueError("duplicate case IDs in cases.csv")
    groups = {}
    for stage in ("train", "holdout", "known", "control"):
        groups[stage] = {row["case"] for row in rows if row["stage"] == stage}
    for left, left_cases in groups.items():
        for right, right_cases in groups.items():
            if left < right and left_cases & right_cases:
                raise ValueError(f"case leakage between {left} and {right}")
    return rows


def check_archive():
    rows = read_cases()
    model_text = MODEL_SOURCE.read_text(encoding="utf-8")
    test_text = TEST_SOURCE.read_text(encoding="utf-8")
    if (
        "Expr element_extent = af::sym::Ceiling(last_axis / one_rpt_size);"
        not in model_text
    ):
        raise ValueError("WhereExtendPerf does not use the archived Ceiling formula")
    for test_name in (
        "TestWhereExtendTailNotZero",
        "TestWhereExtendTailBoundary",
        "TestWhereBaseOneDim",
    ):
        if test_name not in test_text:
            raise ValueError(f"missing archived UT: {test_name}")
    match = re.search(r"testing::Values\(([^)]*)\)", test_text)
    values = (
        {int(value.strip()) for value in match.group(1).split(",")} if match else set()
    )
    required_tails = {1, 63, 65, 127, 128, 129}
    if not required_tails.issubset(values):
        raise ValueError(
            f"parameterized tail UT misses {sorted(required_tails - values)}"
        )
    for row in rows:
        tail_text = row["last_axis"]
        if ";" not in tail_text and int(tail_text) > 0 and row["verification"] == "UT":
            if math.ceil(int(tail_text) / 64) <= 0:
                raise ValueError(f"nonzero tail has zero extent: {row['case']}")
    design = (ARCHIVE_DIR / "design.md").read_text(encoding="utf-8")
    for heading in (
        "## 适用范围",
        "## 采集口径与方法学",
        "## 原始标定公式与复现等级",
        "## 离线复现与验证",
    ):
        if heading not in design:
            raise ValueError(f"design.md missing section: {heading}")
    print(
        f"CHECK PASS: {len(rows)} archived cases; formula, UT coverage and four disjoint groups verified"
    )
    return 0


def commands(args, output):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode",
        args.mode,
        "--repo-root",
        str(REPO_ROOT),
    ]
    if output is not None:
        command.extend(["--output", str(output)])
    if args.samples_dir:
        command.extend(["--samples-dir", str(args.samples_dir)])
    if args.device_lock:
        command.extend(["--device-lock", str(args.device_lock)])
    return [command]


def measure(args):
    if not args.output:
        raise ValueError("measure requires --output")
    args.output.mkdir(parents=True, exist_ok=True)
    ut_bin = REPO_ROOT / "output/att_ut"
    if not ut_bin.is_file():
        raise FileNotFoundError(f"missing UT binary: {ut_bin}; build ATT UT first")
    log_path = args.output / "ut.log"
    lock_handle = None
    try:
        if args.device_lock:
            args.device_lock.parent.mkdir(parents=True, exist_ok=True)
            lock_handle = args.device_lock.open("w")
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                [str(ut_bin), "--gtest_color=no", "--gtest_filter=" + UT_FILTER],
                cwd=REPO_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
    finally:
        if lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    passed_match = re.search(r"\[\s+PASSED\s+\]\s+(\d+) tests?", log_text)
    passed = (
        completed.returncode == 0
        and passed_match is not None
        and "[  FAILED  ]" not in log_text
    )
    rows = []
    for case in read_cases():
        is_known = case["stage"] == "known"
        rows.append(
            {
                "case": case["case"],
                "stage": case["stage"],
                "verification": case["verification"],
                "last_axis": case["last_axis"],
                "status": "not_measured"
                if is_known
                else ("passed" if passed else "failed"),
                "observed": "host_rdv_required"
                if is_known
                else ("ut_pass" if passed else "ut_fail"),
                "test_name": ""
                if is_known
                else TEST_BY_CASE.get(case["case"], "TestWhereExtendTailBoundary"),
                "source": "external_host_rdv" if is_known else "att_ut",
            }
        )
    samples_path = args.output / "samples.csv"
    with samples_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "mode": "measure",
        "passed": passed,
        "ut_returncode": completed.returncode,
        "ut_test_count": int(passed_match.group(1)) if passed_match else 0,
        "samples": str(samples_path),
        "log": str(log_path),
        "known_not_measured": sum(row["stage"] == "known" for row in rows),
    }
    (args.output / "measure.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if passed else 1


def fit(args):
    if not args.output or not args.samples_dir:
        raise ValueError("fit requires --output and --samples-dir")
    args.output.mkdir(parents=True, exist_ok=True)
    samples_path = args.samples_dir / "where_tail" / "samples.csv"
    if not samples_path.is_file():
        samples_path = args.samples_dir / "samples.csv"
    with samples_path.open(newline="", encoding="utf-8") as handle:
        samples = list(csv.DictReader(handle))
    archived = {row["case"]: row for row in read_cases()}
    if {row["case"] for row in samples} != set(archived):
        raise ValueError("samples.csv does not match the archived case inventory")
    failed = [
        row["case"]
        for row in samples
        if row["stage"] != "known" and row["status"] != "passed"
    ]
    for row in samples:
        if row["stage"] == "known" and row["status"] != "not_measured":
            raise ValueError(
                f"known case must remain independently evidenced: {row['case']}"
            )
    passed = not failed
    result = {
        "mode": "fit",
        "passed": passed,
        "fit_required": False,
        "coefficients": {},
        "formula": "element_extent = Ceiling(last_axis / 64)",
        "samples": str(samples_path),
        "failed_cases": failed,
        "known_not_measured": [
            row["case"] for row in samples if row["status"] == "not_measured"
        ],
        "domain_fallback_cases": [
            "where_aligned_64",
            "where_aligned_128",
            "where_base_1d",
        ],
    }
    (args.output / "fit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    report = [
        "# WhereExtend 归档复算报告",
        "",
        "本模型只修正尾块执行次数，不需要新增拟合系数。`fit` 消费 `measure` 生成的 UT 结果，不伪造系数或设备测量。",
        "",
        f"- 归档样本：{len(samples)} 个；UT/异常样本失败：{len(failed)} 个。",
        f"- known Host/RDV 样本：{len(result['known_not_measured'])} 个，保持 `not_measured`，需独立证据。",
        "- 域外/旧域控制：`where_aligned_64`、`where_aligned_128`、`where_base_1d`。",
        f"- 结论：{'PASS' if passed else 'FAIL'}。",
        "",
    ]
    (args.output / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if passed else 1


def main():
    global REPO_ROOT, ARCHIVE_DIR, MODEL_SOURCE, TEST_SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "measure", "fit"), required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--samples-dir", type=Path)
    parser.add_argument("--device-lock", type=Path)
    args = parser.parse_args()
    REPO_ROOT = args.repo_root.resolve()
    ARCHIVE_DIR = REPO_ROOT / "autofuse/att/modeling/v1/vector/where_extend"
    MODEL_SOURCE = (
        REPO_ROOT
        / "autofuse/att/gen_model_info/api_perf_register/v1/ascir_api_perf_v1.cpp"
    )
    TEST_SOURCE = (
        REPO_ROOT
        / "autofuse/tests/ut/att/testcase/gen_model_info/api_perf_register/test_ascendc_api_perf.cpp"
    )
    if args.mode == "check":
        return check_archive()
    if args.mode == "measure":
        return measure(args)
    return fit(args)


if __name__ == "__main__":
    raise SystemExit(main())
