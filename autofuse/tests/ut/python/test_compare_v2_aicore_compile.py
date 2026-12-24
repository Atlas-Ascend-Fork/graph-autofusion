# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for the full text of the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A
# PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""half 标量广播 Compare 的 aicore 设备编译门禁。

ICPU 模拟器允许在 aicore 函数内做 half 标量运算，因此 TestApiCompareV2UT 无法发现这类回归。
本用例直接用 bisheng 编译 CompareNormal 的 half 标量广播实例，守住真实设备编译路径。
"""

import os
import platform
import subprocess
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[4]
API_DIR = ROOT_DIR / "autofuse/ascendc/api"

KERNEL_TEMPLATE = """#include "kernel_operator.h"
using namespace AscendC;
#include "utils.h"
#include "compare_v2.h"

extern "C" __global__ __aicore__ __vector__ void compare_half_scalar_broadcast(GM_ADDR dst) {{
  TPipe tpipe;
  TBuf<TPosition::VECCALC> x1buf, x2buf, ybuf, tmp;
  tpipe.InitBuffer(x1buf, sizeof(half) * 2 * 32);
  tpipe.InitBuffer(x2buf, ONE_BLK_SIZE);
  tpipe.InitBuffer(ybuf, 64);
  tpipe.InitBuffer(tmp, 8192);
  auto lhs = x1buf.Get<half>();
  auto rhs = x2buf.Get<half>();
  auto out = ybuf.Get<uint8_t>();
  auto scratch = tmp.Get<uint8_t>();
  CompareExtend<half, CMPMODE::{mode}>(out, lhs, rhs, 2, 28, 32, 32, scratch, ONE_BLK_SIZE);
}}
"""


def _find_bisheng():
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    if not ascend_home:
        return None
    bisheng = Path(ascend_home) / "tools/bisheng_compiler/bin/bisheng"
    if bisheng.is_file():
        return bisheng
    bisheng = Path(ascend_home) / "bin/bisheng"
    return bisheng if bisheng.is_file() else None


def _get_cann_arch_dir(ascend_home):
    # CANN 按主机架构分目录，x86_64 与 aarch64 的安装布局一致但目录名不同
    machine_dir = Path(ascend_home) / f"{platform.machine()}-linux"
    return machine_dir if machine_dir.is_dir() else None


@pytest.mark.skipif(
    _find_bisheng() is None,
    reason="需要 CANN 环境（ASCEND_HOME_PATH 指向含 bisheng 的安装目录）",
)
@pytest.mark.parametrize("mode", ["EQ", "GT", "LE", "NE"])
def test_half_scalar_broadcast_compiles_for_aicore(tmp_path, mode):
    bisheng = _find_bisheng()
    ascend_home = os.environ["ASCEND_HOME_PATH"]
    arch_dir = _get_cann_arch_dir(ascend_home)
    assert arch_dir is not None, f"未找到 CANN 架构目录: {ascend_home}"

    source = tmp_path / f"compare_half_scalar_broadcast_{mode.lower()}.cpp"
    source.write_text(KERNEL_TEMPLATE.format(mode=mode), encoding="utf-8")

    command = [
        os.fspath(bisheng),
        f"-I{arch_dir / 'asc/include'}",
        f"-I{arch_dir / 'ascendc/include/highlevel_api'}",
        f"-I{API_DIR}",
        "-fPIC",
        "--npu-arch=dav-2201",
        "--cce-aicore-only",
        "-c",
        "-x",
        "asc",
        os.fspath(source),
        "-o",
        os.fspath(tmp_path / f"{source.stem}.o"),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, (
        f"half 标量广播 Compare({mode}) 的 aicore 设备编译失败:\n{result.stderr}"
    )
