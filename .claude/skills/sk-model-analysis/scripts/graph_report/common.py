# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Small, source-independent values shared by report orchestration."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def issue(code: str, message: str, *, severity: str = "warning", **extra: Any) -> dict:
    payload = {
        "domain": "parsing",
        "severity": severity,
        "code": code,
        "message": message,
        **extra,
    }
    payload["id"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]
    return payload


def unavailable(source: str = "") -> dict:
    return {"status": "unavailable", "nodes": [], "edges": [], "source": source}


def empty_result(parser: str, diagnostics: list | None = None) -> dict:
    return {
        "parser": parser,
        "instance_id": "mi01",
        "before": unavailable(),
        "after": unavailable(),
        "scopes": [],
        "user_scopes": [],
        "fusions": [],
        "queues": [],
        "runtime": {
            "status": "insufficient",
            "conclusion": "缺少运行诊断证据",
            "issues": [],
            "evidence": {},
        },
        "diagnostics": diagnostics or [],
        "capabilities": dict.fromkeys(
            ("scopes", "fusions", "queues", "runtime"), "unavailable"
        ),
        "source_files": [],
    }
