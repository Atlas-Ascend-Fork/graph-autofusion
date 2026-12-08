# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Regression checks for archived DMA measurement protocols."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / "autofuse/tools/modeling/v35/dma"
sys.path.insert(0, str(TOOL))
run = importlib.import_module("run_payload_model")
prepare = importlib.import_module("prepare_cases")
fit = importlib.import_module("fit_transpose_copy")


def test_reverse_policy_reverses_actual_factor_order():
    cases = run.read_rows(ROOT / "autofuse/att/modeling/v35/mte2/load/cases.csv")
    args = SimpleNamespace(
        model="LoadAlignedDensePayload", policy="N-reverse", no_point_flush=False
    )
    selected = [
        row
        for row in cases
        if row["model"] == args.model and row["policy"] == args.policy
    ]
    expected = prepare.prepare(
        selected, args.model, args.policy, [], None, point_flush=1
    )
    _, factors, _ = run.load_factors(args, cases)
    assert [item["factor_id"] for item in factors] == [
        item[0] for item in reversed(expected)
    ]
    assert len(factors) > 1


def test_fitter_rejects_missing_training_and_nonpositive_measurements():
    with pytest.raises(ValueError, match="no training samples"):
        fit.series(
            "example", [{"role": "holdout"}], lambda sample: 1, lambda sample: 1, [0]
        )
    with pytest.raises(ValueError, match="must be positive"):
        fit.series(
            "example", [{"role": "train"}], lambda sample: 1, lambda sample: 0, [0]
        )


def test_load_measure_commands_set_required_pool(tmp_path):
    root = ROOT / "autofuse/tools/modeling"
    sys.path.insert(0, str(root))
    single = importlib.import_module("v35.load.experiments.aligned_single_row")
    raw = importlib.import_module("v35.load.experiments._raw")
    args = SimpleNamespace(
        mode="measure", build_dir=tmp_path, device_lock=tmp_path / "lock"
    )
    for command, expected in [
        (single.commands(args, tmp_path)[0], "24"),
        (raw.standard_load_commands(args, tmp_path, "small_payload_compact")[0], "6"),
    ]:
        assert command[command.index("--pool-gib") + 1] == expected


def test_reproduction_output_cannot_reuse_directory(tmp_path):
    reproduce = importlib.import_module("reproduce_transpose_copy")
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "marker"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        reproduce.configure(
            SimpleNamespace(output=output, replay_from=None, mode="default")
        )
    assert marker.read_text() == "keep"


def test_isinf_runner_accepts_relative_build_directory(tmp_path):
    import subprocess

    binary = tmp_path / "build" / "isinf_perf_bench"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\necho VERIFY,PASS\n")
    binary.chmod(0o755)
    cases = tmp_path / "cases.csv"
    cases.write_text("combo,count,repeat,loop_count\nbool_float,64,1,1\n")
    script = ROOT / "autofuse/tools/modeling/v35/vector/isinf/run_bench.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--run-mode",
            "cpu",
            "--skip-build",
            "--build-dir",
            "./build",
            "--cases",
            str(cases),
            "--output",
            str(tmp_path / "results.csv"),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "PASS" in result.stdout
