# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Archive only the portable report, publishing atomically after successful compression."""

from __future__ import annotations

import os
from pathlib import Path
import tarfile
import tempfile
import zipfile


def archive_report(
    html_path: Path, mode: str = "auto", threshold_mb: float = 50
) -> Path | None:
    if mode not in {"auto", "none", "zip", "tar.gz"} or threshold_mb < 0:
        raise ValueError("Invalid archive mode or negative size threshold")
    if mode == "none" or (
        mode == "auto" and html_path.stat().st_size <= threshold_mb * 1024 * 1024
    ):
        return None
    fmt = "zip" if mode == "auto" else mode
    destination = html_path.with_suffix("." + fmt)
    fd, name = tempfile.mkstemp(prefix=".report-archive-", dir=html_path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        if fmt == "zip":
            with zipfile.ZipFile(
                temporary, "w", compression=zipfile.ZIP_DEFLATED
            ) as archive:
                archive.write(html_path, arcname=html_path.name)
        else:
            with tarfile.open(temporary, "w:gz") as archive:
                archive.add(html_path, arcname=html_path.name, recursive=False)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
