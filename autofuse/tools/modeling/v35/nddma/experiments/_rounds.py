# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Adapt the historical NDDMA collect, fit and draw scripts."""

from pathlib import Path
import sys


def round_commands(name, design, args, output, baseline=None):
    tool = Path(__file__).resolve().parents[1]
    scripts = tool / "Modeling" / "Data_collection" / name / "scripts"
    collect, fit, draw = [scripts / f"{step}.py" for step in ("collect", "fit", "draw")]
    if args.mode == "check":
        paths = [tool / "DOC" / design, collect, fit, draw]
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Missing {path}")
        print(f"{name}: {paths[0]}")
        return []
    fitted = output / "model"
    fit_command = [sys.executable, str(fit), f"--output-dir={fitted}"]
    if baseline:
        dependency, filename = baseline
        upstream = output.parent / dependency / "model" / filename
        fit_command.append(f"--{dependency}-model={upstream}")
    commands = []
    if args.mode == "fit":
        fit_command.append(f"--measurement-csv={args.samples_dir / (name + '.csv')}")
    else:
        collection = output / "collection"
        commands.append(
            [
                "flock",
                "-x",
                str(args.device_lock),
                sys.executable,
                str(collect),
                f"--output-dir={collection}",
                f"--factor-csv={output / 'factors.csv'}",
            ]
        )
        fit_command.append(f"--data-dir={collection}")
    commands.extend(
        [
            fit_command,
            [
                sys.executable,
                str(draw),
                f"--input-dir={fitted}",
                f"--output-dir={output / 'figures'}",
            ],
        ]
    )
    return commands
