#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Add return codes at the real branch sites in a diagnostic-only header."""

from pathlib import Path


def replace(text, anchor, new):
    if text.count(anchor) != 1:
        raise ValueError(f"check gather.h version: {anchor}")
    return text.replace(anchor, new)


def instrument(text):
    for name in ("GatherExtendDataCopy", "GatherExtendShortVector", "GatherExtend"):
        text = replace(text, f"void {name}(", f"int {name}(")
    before, dispatch = text.split("int GatherExtend(")
    before = replace(
        before,
        "  } else if (pre_gather_idx_from",
        "    return 3;\n  } else if (pre_gather_idx_from",
    )
    before = replace(
        before,
        "  } else {\n    GatherExtendDefault<",
        "    return 2;\n  } else {\n    GatherExtendDefault<",
    )
    before = replace(
        before,
        "PASS_VECTORIZED_AXIS_PARAMS_SIMD(8));\n  }\n}",
        "PASS_VECTORIZED_AXIS_PARAMS_SIMD(8));\n    return 4;\n  }\n}",
    )
    condition = (
        "if (param_size <= 20000 && tmp_buf_size > 8192 && x2_tensor_size >= 750) {"
    )
    before = replace(
        before, condition, "int path = 6;\n  " + condition + "\n    path = 5;"
    )
    pos = before.rindex("}")
    before = before[:pos] + "  return path;\n" + before[pos:]
    for name in ("GatherExtendDataCopy", "GatherExtendShortVector"):
        dispatch = replace(dispatch, f"      {name}<", f"      return {name}<")
    dispatch = dispatch.replace("      return;", "      return 1;", 1).replace(
        "      return;\n", ""
    )
    return before + "int GatherExtend(" + replace(dispatch, "  return;", "  return 7;")


if __name__ == "__main__":
    header = Path("gather.h")
    if not header.exists():
        header = Path("../../../../../v35/ascendc/api_regbase/gather.h")
    Path("gather_probe.h").write_text(instrument(header.read_text()))
