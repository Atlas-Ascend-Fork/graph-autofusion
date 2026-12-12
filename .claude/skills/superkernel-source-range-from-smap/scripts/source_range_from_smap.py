#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Forward the standalone source-range entry to the shared session controller."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main(argv=None):
    controller = (
        Path(__file__).resolve().parents[2]
        / "superkernel-auto-tune"
        / "scripts"
        / "auto_tune_session.py"
    )
    if not controller.is_file():
        raise SystemExit(
            "missing sibling skill superkernel-auto-tune; install the source-range "
            "entrypoint with its dependencies"
        )
    arguments = sys.argv[1:] if argv is None else argv
    os.execv(
        sys.executable,
        [sys.executable, str(controller), "source-range-from-smap", *arguments],
    )


if __name__ == "__main__":
    main()
