# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes
import json

import pytest

from compile_test_utils import load_asc_codegen_compile_module


class _FakeGetTilingDataSize:
    def __init__(self, size):
        self._size = size
        self.argtypes = None
        self.restype = None

    def __call__(self):
        return self._size


class _FakeLib:
    def __init__(self, size):
        self._get_tiling_data_size = _FakeGetTilingDataSize(size)

    def __getattr__(self, name):
        if name == "GetTilingDataSize":
            return self._get_tiling_data_size
        raise AttributeError(name)


@pytest.mark.parametrize(
    ("op_debug_config", "tiling_data_size", "parameters", "expected_op_para_size"),
    [
        # parameters 已包含 input/output 和末尾的 workspace 占位；
        # oom 场景额外预留 atomicIndex 槽位（8B）和 DFX 参数空间（8B/参数）
        ("oom", 20, [None, None, None], 56),
        ("oom", 16, [None], 32),
        ("oom", 17, [None, None, None, None], 64),
        # 非 oom 场景仅按 CANN 侧语义为 atomicIndex 预留 8B
        ("", 20, [None, None, None], 28),
        ("", 16, [None], 24),
        ("", 17, [None, None, None, None], 25),
    ],
)
def test_modify_json_file_reserves_memcheck_dfx_space(
    monkeypatch,
    tmp_path,
    op_debug_config,
    tiling_data_size,
    parameters,
    expected_op_para_size,
):
    json_file = tmp_path / "kernel.json"
    json_file.write_text(
        json.dumps(
            {
                "binFileName": "kernel",
                "parameters": parameters,
                "workspace": {"num": 0, "size": [], "type": []},
            }
        )
    )

    with load_asc_codegen_compile_module() as module:
        monkeypatch.setattr(ctypes, "CDLL", lambda path: _FakeLib(tiling_data_size))
        monkeypatch.setattr(
            module.CommonUtility, "print_compile_log", lambda *args, **kwargs: None
        )
        monkeypatch.setattr(module.AscendCLogLevel, "LOG_INFO", "info", raising=False)
        monkeypatch.setattr(
            module,
            "get_current_build_config",
            lambda key: op_debug_config if key == "tir.op_debug_config" else "",
        )

        module.modify_json_file(str(json_file), "/fake/host.so")

    data = json.loads(json_file.read_text())
    assert data["opParaSize"] == expected_op_para_size
    assert data["workspace"] == {"num": 1, "size": [-1], "type": [0]}
