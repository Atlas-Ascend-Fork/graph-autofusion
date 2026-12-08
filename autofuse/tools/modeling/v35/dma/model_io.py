# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Shared CSV reading and device collector invocation for DMA experiments."""

import csv
from pathlib import Path
import shlex
import subprocess


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def collect_dma(
    collector, build, cases, policy, device_lock, output, *, env=None, log=False
):
    command = [
        "bash",
        str(Path(__file__).resolve().parent / "collect.sh"),
        collector,
        str(build),
        str(cases),
        policy,
        str(device_lock),
        str(output),
    ]
    if log:
        print(shlex.join(command), flush=True)
    subprocess.run(command, env=env, check=True)
