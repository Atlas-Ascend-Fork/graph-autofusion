# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Contracts for archived v35 MTE2 Load and NDDMA batch experiments."""

import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[4]
LOAD_RUNNER = ROOT / "autofuse/tools/modeling/v35/load/run_models.py"
NDDMA_RUNNER = ROOT / "autofuse/tools/modeling/v35/nddma/run_models.py"
DMA_TOOL = ROOT / "autofuse/tools/modeling/v35/dma"
ARCHIVE_LOAD = ROOT / "autofuse/att/modeling/v35/mte2/load"
ARCHIVE_NDDMA = ROOT / "autofuse/att/modeling/v35/mte2/nddma"

NEW_LOAD_EXPERIMENTS = (
    "aligned_few_core",
    "normal_loop_aligned",
    "fp16_packed_dim2",
)
SPARSE_NDDMA_EXPERIMENTS = (
    ("fp16_sparse_rank3", 8, "nddma", None),
    ("fp16_two_level_sparse", 4, "nddma", None),
    ("fp16_commensurate_strides", 8, "nddma", None),
    ("fp16_short_inner_stride", 4, "nddma", None),
    ("fp32_sparse_wide_plane", 4, "nddma", None),
    ("fp32_packed_short", 4, "nddma", None),
    ("fp32_wide_padded_row", 4, "nddma_grid", ("--window", "1", "9", "4")),
)
FACTOR_NDDMA_EXPERIMENTS = (
    ("fp32_narrow_source_extended", 12, "nddma_long"),
    ("fp32_packed_unit_axis", 4, "nddma"),
    ("fp16_medium_pitch_ng2", 4, "nddma"),
)


def run_runner(runner, *args):
    return subprocess.run(
        [sys.executable, str(runner), *map(str, args)],
        text=True,
        capture_output=True,
        check=False,
    )


def write_compact_samples(cases_path, output_path, window, slope_fn):
    short_k, long_k, samples_per_k = window
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with cases_path.open(newline="") as src, output_path.open("w", newline="") as dst:
        writer = csv.writer(dst, lineterminator="\n")
        writer.writerow(
            ("factor_id", "policy", "calls", "sample", "mte2_cycles_per_core")
        )
        for row in csv.DictReader(src):
            slope = slope_fn(row)
            for k in (short_k, long_k):
                for sample in range(samples_per_k):
                    writer.writerow(
                        (row["factor_id"], "N", k, sample, 100.0 + k * slope)
                    )


def test_new_load_experiments_check_and_measure_plan(tmp_path):
    assert (
        run_runner(LOAD_RUNNER, *NEW_LOAD_EXPERIMENTS, "--mode", "check").returncode
        == 0
    )
    for name, expected_collector, expected_fitter in (
        ("aligned_few_core", "loop", "fit_dma_factor_model.py"),
        ("normal_loop_aligned", "loop", "fit_dma_factor_model.py"),
        ("fp16_packed_dim2", "nddma", "fit_dma_factor_model.py"),
    ):
        plan = run_runner(
            LOAD_RUNNER,
            name,
            "--mode",
            "measure",
            "--dry-run",
            "--output",
            tmp_path / name,
            "--build-dir",
            tmp_path / "build",
            "--device-lock",
            tmp_path / "lock",
        )
        assert plan.returncode == 0, plan.stdout + plan.stderr
        assert "ATT_FIXED_POOL_GIB=4" in plan.stdout
        assert expected_collector in plan.stdout
        assert expected_fitter in plan.stdout


def test_new_load_experiments_offline_fit(tmp_path):
    samples_dir = tmp_path / "samples"
    for name, rel, h, a in (
        ("aligned_few_core", "results/aligned-few-core-v1/cases.csv", 290.0, 164.0),
        (
            "normal_loop_aligned",
            "results/normal-loop-aligned-v1/cases.csv",
            248.0,
            36.0,
        ),
    ):
        cases = ARCHIVE_LOAD / rel
        records = []
        with cases.open(newline="") as stream:
            for row in csv.DictReader(stream):
                payload = math.prod(map(int, row["dims"].split("x"))) * int(
                    row["dtype_size"]
                )
                records.append(
                    {"factor_id": row["factor_id"], "cycles_per_api": h + payload / a}
                )
        target = samples_dir / name / "samples.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(records))

    write_compact_samples(
        ARCHIVE_LOAD / "cases-fp16-packed-dim2.csv",
        samples_dir / "fp16_packed_dim2" / "normal.csv",
        (2, 10, 10),
        lambda row: 160.0
        + math.prod(map(int, row["dims"].split("x")))
        * 2
        / (11.8292 + 6.6155 / int(row["block_dim"])),
    )

    result = run_runner(
        LOAD_RUNNER,
        *NEW_LOAD_EXPERIMENTS,
        "--mode",
        "fit",
        "--samples-dir",
        samples_dir,
        "--output",
        tmp_path / "out",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for name in NEW_LOAD_EXPERIMENTS:
        report = json.loads((tmp_path / "out" / name / "fit.json").read_text())
        assert report["max_holdout_error"] < 1e-6


def test_archived_nddma_check_and_measure_plan(tmp_path):
    all_new_nddma = (
        "direct_store",
        "same_loop_wide_group",
        "wide_ng2",
        "narrow_source",
        "padded_ng2",
        *(item[0] for item in SPARSE_NDDMA_EXPERIMENTS),
        *(item[0] for item in FACTOR_NDDMA_EXPERIMENTS),
    )
    res = run_runner(NDDMA_RUNNER, *all_new_nddma, "--mode", "check")
    assert res.returncode == 0, res.stdout + res.stderr

    plan = run_runner(
        NDDMA_RUNNER,
        "direct_store",
        "--mode",
        "measure",
        "--dry-run",
        "--output",
        tmp_path / "direct",
        "--build-dir",
        tmp_path / "build",
        "--device-lock",
        tmp_path / "lock",
    )
    assert plan.returncode == 0
    assert "ATT_FIXED_POOL_GIB=4" in plan.stdout
    assert "nddma_full_store" in plan.stdout
    assert "summarize_nddma.py" in plan.stdout
    assert "fit_direct_store.py" in plan.stdout

    wide_plan = run_runner(
        NDDMA_RUNNER,
        "wide_ng2",
        "--mode",
        "measure",
        "--dry-run",
        "--output",
        tmp_path / "wide",
        "--build-dir",
        tmp_path / "build",
        "--device-lock",
        tmp_path / "lock",
    )
    assert wide_plan.returncode == 0
    assert "wide_ng2_profile.py" in wide_plan.stdout
    assert "collect.sh wide_ng2" in wide_plan.stdout
    assert "fit_wide_ng2.py" in wide_plan.stdout

    narrow_plan = run_runner(
        NDDMA_RUNNER,
        "narrow_source",
        "--mode",
        "measure",
        "--dry-run",
        "--output",
        tmp_path / "narrow",
        "--build-dir",
        tmp_path / "build",
        "--device-lock",
        tmp_path / "lock",
    )
    assert narrow_plan.returncode == 0
    assert "ATT_FIXED_POOL_GIB=49" in narrow_plan.stdout
    assert "nddma_long" in narrow_plan.stdout
    assert "narrow_source_profile.py" in narrow_plan.stdout
    assert "calibrate.py" in narrow_plan.stdout

    grid_plan = run_runner(
        NDDMA_RUNNER,
        "fp32_wide_padded_row",
        "--mode",
        "measure",
        "--dry-run",
        "--output",
        tmp_path / "grid",
        "--build-dir",
        tmp_path / "build",
        "--device-lock",
        tmp_path / "lock",
    )
    assert grid_plan.returncode == 0
    assert "nddma_grid" in grid_plan.stdout
    assert "--window 1 9 4" in grid_plan.stdout

    rank3_plan = run_runner(
        NDDMA_RUNNER,
        "fp16_sparse_rank3",
        "--mode",
        "measure",
        "--dry-run",
        "--output",
        tmp_path / "rank3",
        "--build-dir",
        tmp_path / "build",
        "--device-lock",
        tmp_path / "lock",
    )
    assert rank3_plan.returncode == 0
    assert "ATT_FIXED_POOL_GIB=8" in rank3_plan.stdout
    assert "--also" in rank3_plan.stdout

    ext_plan = run_runner(
        NDDMA_RUNNER,
        "fp32_narrow_source_extended",
        "--mode",
        "measure",
        "--dry-run",
        "--output",
        tmp_path / "ext",
        "--build-dir",
        tmp_path / "build",
        "--device-lock",
        tmp_path / "lock",
    )
    assert ext_plan.returncode == 0
    assert "ATT_FIXED_POOL_GIB=12" in ext_plan.stdout
    assert "nddma_long" in ext_plan.stdout


@pytest.mark.parametrize("name", ("same_loop_wide_group", "padded_ng2"))
def test_offline_only_nddma_reports_missing_collector(tmp_path, name):
    result = run_runner(
        NDDMA_RUNNER,
        name,
        "--mode",
        "measure",
        "--dry-run",
        "--output",
        tmp_path / name,
        "--device-lock",
        tmp_path / "lock",
    )
    assert result.returncode != 0
    assert "no independent" in result.stdout


def test_direct_store_offline_fit_with_archived_samples(tmp_path):
    samples = ARCHIVE_NDDMA / "results/direct-store-v1/samples.json"
    (tmp_path / "direct_store.json").write_bytes(samples.read_bytes())
    result = run_runner(
        NDDMA_RUNNER,
        "direct_store",
        "--mode",
        "fit",
        "--samples-dir",
        tmp_path,
        "--output",
        tmp_path / "out",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "out/direct_store/fit.json").is_file()


def test_same_loop_offline_fit_with_synthetic_samples(tmp_path):
    cases = ARCHIVE_NDDMA / "cases-same-loop-wide-group.csv"
    with (
        cases.open(newline="") as source,
        (tmp_path / "same_loop_wide_group.csv").open("w", newline="") as destination,
    ):
        writer = csv.DictWriter(
            destination, fieldnames=["case_id", "wide_mask", "mte2_cycles_per_core"]
        )
        writer.writeheader()
        for row in csv.DictReader(source):
            calls = (
                4
                * int(row["tile_rows"])
                * int(row["tile_cols"])
                * int(row["outer_rows"])
                / int(row["active_cores"])
            )
            for mask, increment in ((0, 0), (1, 10), (2, 20), (7, 40)):
                for _ in range(4):
                    writer.writerow(
                        {
                            "case_id": row["case_id"],
                            "wide_mask": mask,
                            "mte2_cycles_per_core": 1000 + calls * increment,
                        }
                    )
    result = run_runner(
        NDDMA_RUNNER,
        "same_loop_wide_group",
        "--mode",
        "fit",
        "--samples-dir",
        tmp_path,
        "--output",
        tmp_path / "out",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"validation"' in (tmp_path / "out/same_loop_wide_group/run.log").read_text()


def test_wide_ng2_prepare_summarize_and_fit(tmp_path):
    sys.path.insert(0, str(DMA_TOOL))
    import fit_wide_ng2

    cases = ARCHIVE_NDDMA / "cases-wide-fp16.csv"
    with cases.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    run_args = []
    for batch in ("balanced-grid", "address-order", "address-spacing", "input-count"):
        factors = tmp_path / f"{batch}-factors.csv"
        prep = subprocess.run(
            [
                sys.executable,
                str(DMA_TOOL / "wide_ng2_profile.py"),
                str(cases),
                "--prepare-batch",
                batch,
                "--output",
                str(factors),
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        assert prep.returncode == 0
        with factors.open(newline="") as stream:
            prepared_rows = list(csv.DictReader(stream))
        assert "batch" not in prepared_rows[0]

        run_dir = tmp_path / batch
        (run_dir / "profile").mkdir(parents=True)
        launches = []
        op_rows = []
        ts = 1000
        for row in [r for r in rows if r["batch"] == batch]:
            fact = fit_wide_ng2.features(row)
            if fact is None:
                cycles = 2000.0
            else:
                base, payload, shared = fact
                cycles = base + payload * 1750.0 + shared * 750.0
            cores = int(row["cores"])
            for sample in range(13):
                launches.append(
                    json.dumps(
                        {
                            "case": row["id"],
                            "role": row["role"],
                            "cores": cores,
                            "repeat": int(row["rounds"]),
                            "sample": sample,
                            "warmup": sample < 3,
                        }
                    )
                )
                op_rows.append(
                    {
                        "Op Name": "ProductionWideNddma",
                        "Task Start Time(us)": str(ts),
                        "Block Num": str(cores),
                        "aiv_total_cycles": str(cycles * cores * 2.0),
                        "aiv_mte2_ratio": "0.5",
                    }
                )
                ts += 10
        (run_dir / "launches.jsonl").write_text("\n".join(launches) + "\n")
        with (run_dir / "profile/op_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(op_rows[0].keys()))
            writer.writeheader()
            writer.writerows(op_rows)
        run_args.extend(["--run", f"{batch}={run_dir}"])

    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    samples_csv = samples_dir / "wide_ng2.csv"
    subprocess.run(
        [
            sys.executable,
            str(DMA_TOOL / "wide_ng2_profile.py"),
            str(cases),
            "--summarize",
            *run_args,
            "--policy",
            "normal",
            "--output",
            str(samples_csv),
        ],
        check=True,
    )
    fit_res = run_runner(
        NDDMA_RUNNER,
        "wide_ng2",
        "--mode",
        "fit",
        "--samples-dir",
        samples_dir,
        "--output",
        tmp_path / "out",
    )
    assert fit_res.returncode == 0, fit_res.stdout + fit_res.stderr
    log = (tmp_path / "out/wide_ng2/run.log").read_text()
    assert "1750.0" in log and "750.0" in log


def test_narrow_source_profile_restores_exact_case_ids(tmp_path):
    cases = ARCHIVE_NDDMA / "cases-narrow-source.csv"
    short_factors = tmp_path / "short.csv"
    long_factors = tmp_path / "long.csv"
    subprocess.run(
        [
            sys.executable,
            str(DMA_TOOL / "prepare_cases.py"),
            str(cases),
            "NG2 narrow source FP32",
            "N_fresh_normal",
            str(short_factors),
            "--role",
            "train",
            "--role",
            "holdout",
            "--role",
            "known",
            "--role",
            "domain_control",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(DMA_TOOL / "prepare_cases.py"),
            str(cases),
            "NG2 narrow source FP32",
            "N_fresh_normal",
            str(long_factors),
            "--role",
            "frozen_fit_validation",
        ],
        check=True,
    )

    def fake_run(factors_path, run_dir, calls, warmups, active):
        (run_dir / "profile").mkdir(parents=True)
        launches = []
        op_rows = []
        idx = 0
        for row in csv.DictReader(factors_path.open()):
            cores = int(row["block_dim"])
            for k in calls:
                for sample in range(warmups + active):
                    launches.append(
                        json.dumps(
                            {
                                "launch": idx,
                                "factor": row["factor_id"],
                                "api": row["api"],
                                "protocol": "N_fresh_normal",
                                "sync_mode": "tail_store",
                                "dtype_size": int(row["dtype_size"]),
                                "calls": k,
                                "sample": sample,
                                "warmup": sample < warmups,
                                "verify": False,
                                "cores": cores,
                            }
                        )
                    )
                    op_rows.append(
                        {
                            "Op Name": "att_mte2_fixed_pool_kernel",
                            "Task Start Time(us)": str(1000 + idx * 10),
                            "Block Num": str(cores),
                            "aiv_total_cycles": str((50.0 + 500.0 * k) * cores),
                            "aiv_mte2_ratio": "1.0",
                        }
                    )
                    idx += 1
        (run_dir / "launches.jsonl").write_text("\n".join(launches) + "\n")
        with (run_dir / "profile/op_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(op_rows[0].keys()))
            writer.writeheader()
            writer.writerows(op_rows)

    fake_run(short_factors, tmp_path / "run-short", (1, 2, 4, 10), 3, 10)
    fake_run(long_factors, tmp_path / "run-long", (1, 2, 3, 4), 1, 4)

    out_samples = tmp_path / "narrow_source.csv"
    subprocess.run(
        [
            sys.executable,
            str(DMA_TOOL / "narrow_source_profile.py"),
            str(cases),
            "--summarize",
            "--nddma-factors",
            str(short_factors),
            "--nddma-run",
            str(tmp_path / "run-short"),
            "--nddma-long-factors",
            str(long_factors),
            "--nddma-long-run",
            str(tmp_path / "run-long"),
            "--output",
            str(out_samples),
        ],
        check=True,
    )
    expected_ids = [row["case_id"] for row in csv.DictReader(cases.open())]
    actual_rows = list(csv.DictReader(out_samples.open()))
    assert [row["case_id"] for row in actual_rows] == expected_ids
    assert all(abs(float(row["measured_cycles"]) - 500.0) < 1e-6 for row in actual_rows)


def test_sparse_and_factor_nddma_offline_fit(tmp_path):
    sys.path.insert(0, str(DMA_TOOL))
    import fit_sparse_nddma

    samples_dir = tmp_path / "samples"
    sparse_specs = (
        (
            "fp16_sparse_rank3",
            "rank3",
            "cases-fp16-sparse-rank3.csv",
            (2, 10, 10),
            0.041,
        ),
        (
            "fp16_sparse_rank3",
            "packed",
            "cases-fp16-sparse-packed.csv",
            (2, 10, 10),
            0.041,
        ),
        (
            "fp16_two_level_sparse",
            "normal",
            "cases-fp16-two-level-sparse.csv",
            (2, 10, 10),
            0.008,
        ),
        (
            "fp16_commensurate_strides",
            "normal",
            "cases-fp16-commensurate-strides.csv",
            (2, 10, 10),
            0.012,
        ),
        (
            "fp16_short_inner_stride",
            "normal",
            "cases-fp16-short-inner-stride.csv",
            (2, 10, 10),
            0.379,
        ),
        (
            "fp32_sparse_wide_plane",
            "normal",
            "cases-fp32-sparse-wide-plane.csv",
            (2, 10, 10),
            0.076,
        ),
        (
            "fp32_packed_short",
            "normal",
            "cases-fp32-packed-short.csv",
            (2, 10, 10),
            0.105,
        ),
        (
            "fp32_wide_padded_row",
            "normal",
            "cases-fp32-wide-padded-row.csv",
            (1, 9, 4),
            1.972,
        ),
    )
    for exp_name, batch, csv_name, window, scale in sparse_specs:
        cases = ARCHIVE_NDDMA / csv_name
        write_compact_samples(
            cases,
            samples_dir / exp_name / f"{batch}.csv",
            window,
            lambda row, s=scale: fit_sparse_nddma.legacy_cost(row)[0]
            + s * fit_sparse_nddma.legacy_cost(row)[1],
        )

    write_compact_samples(
        ARCHIVE_NDDMA / "cases-fp32-narrow-source-extended.csv",
        samples_dir / "fp32_narrow_source_extended" / "normal.csv",
        (1, 4, 4),
        lambda row: 267.664177
        + int(row["dims"].split("x")[-1])
        * (4.98188927 + 4.53423011 * max(int(row["block_dim"]) - 32, 0) / 24.0),
    )
    write_compact_samples(
        ARCHIVE_NDDMA / "cases-fp32-packed-unit-axis.csv",
        samples_dir / "fp32_packed_unit_axis" / "normal.csv",
        (2, 10, 10),
        lambda row: 177.398972
        + 76.277101 * math.prod(map(int, row["dims"].split("x"))) * 4 / 1024.0,
    )
    write_compact_samples(
        ARCHIVE_NDDMA / "cases-fp16-medium-pitch-ng2.csv",
        samples_dir / "fp16_medium_pitch_ng2" / "normal.csv",
        (2, 10, 10),
        lambda row: 171.48824711051748
        + (2 * math.prod(map(int, row["dims"].split("x"))) / 65536.0)
        * (
            8983.8345837638135
            + 3918.5085980813437
            + (28.059865391365431 + 35.194618896097147)
            * max(int(row["block_dim"]) - 32, 0)
            / 24.0
        ),
    )

    targets = [
        "fp16_sparse_rank3",
        "fp16_two_level_sparse",
        "fp16_commensurate_strides",
        "fp16_short_inner_stride",
        "fp32_sparse_wide_plane",
        "fp32_packed_short",
        "fp32_wide_padded_row",
        "fp32_narrow_source_extended",
        "fp32_packed_unit_axis",
        "fp16_medium_pitch_ng2",
    ]
    res = run_runner(
        NDDMA_RUNNER,
        *targets,
        "--mode",
        "fit",
        "--samples-dir",
        samples_dir,
        "--output",
        tmp_path / "out",
    )
    assert res.returncode == 0, res.stdout + res.stderr
    for name in (
        "fp32_narrow_source_extended",
        "fp32_packed_unit_axis",
        "fp16_medium_pitch_ng2",
    ):
        report = json.loads((tmp_path / "out" / name / "fit.json").read_text())
        assert report["max_holdout_error"] < 1e-6
