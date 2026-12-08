# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Contract checks for the shared DMA experiment I/O."""

import importlib.util
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[4]
TOOL = ROOT / "autofuse/tools/modeling/v35/dma/model_io.py"
SPEC = importlib.util.spec_from_file_location("dma_model_io", TOOL)
MODEL_IO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODEL_IO)


def test_read_rows_preserves_csv_values(tmp_path):
    cases = tmp_path / "cases.csv"
    cases.write_text('name,shape\ncase1,"2,4"\n', encoding="utf-8")
    assert MODEL_IO.read_rows(cases) == [{"name": "case1", "shape": "2,4"}]


def test_collect_dma_forwards_arguments_environment_and_errors(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        MODEL_IO.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    env = {"ATT_FIXED_POOL_GIB": "4"}
    MODEL_IO.collect_dma(
        "loop",
        tmp_path / "build",
        tmp_path / "cases",
        "C",
        tmp_path / "lock",
        tmp_path / "out",
        env=env,
    )
    args, kwargs = calls[0]
    assert args[0] == [
        "bash",
        str(TOOL.parent / "collect.sh"),
        "loop",
        str(tmp_path / "build"),
        str(tmp_path / "cases"),
        "C",
        str(tmp_path / "lock"),
        str(tmp_path / "out"),
    ]
    assert kwargs == {"env": env, "check": True}


def test_collect_dma_propagates_failure(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])

    monkeypatch.setattr(MODEL_IO.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        MODEL_IO.collect_dma("loop", tmp_path, tmp_path, "N", tmp_path, tmp_path)
