# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Adapt a DMA recipe to the API batch interface."""

from pathlib import Path
import sys


def commands_for(name, args, output):
    command = [sys.executable, str(Path(__file__).with_name("run_model.py")), name]
    if args.mode == "check":
        return [command + ["--check"]]
    command.extend(["--output", str(output / "model")])
    if args.mode == "fit":
        command.extend(["--samples", str(args.samples_dir / f"{name}.json")])
    else:
        if not args.build_dir:
            raise ValueError(
                f"{name}: specify --build-dir containing att_dma_load_nddma"
            )
        command.extend(
            ["--build-dir", str(args.build_dir), "--device-lock", str(args.device_lock)]
        )
    return [command]
