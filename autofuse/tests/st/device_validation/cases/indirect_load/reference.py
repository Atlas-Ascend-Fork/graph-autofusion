# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import json
from pathlib import Path

import numpy as np


def compute_reference(values, indices, *extra):
    config = json.loads(Path(__file__).with_name("input.json").read_text())
    axis = config["axis"]
    if config.get("source_pitch"):
        if values.ndim == 3:
            return np.take_along_axis(
                values[:, :, : config["source_shape"][2]], indices, axis=axis
            )
        return np.take_along_axis(
            values[:, : config["source_shape"][1]], indices, axis=axis
        )
    mode = config.get("graph_mode")
    if mode == "embedding_bag":
        return values[indices].sum(axis=1, dtype=np.float32)[..., None]
    if mode == "embedding":
        gathered = values[indices]
    elif mode == "embedding_rank2":
        gathered = values[indices[:, 0]]
    else:
        gathered = np.take_along_axis(values, indices, axis=axis)
    if mode == "multi_gather":
        return gathered + np.take_along_axis(extra[0], indices, axis=axis)
    if mode == "post_reduce":
        return gathered.sum(axis=0, keepdims=True)
    if mode == "fanout":
        return [gathered, np.exp(gathered)]
    if config["dtype"] == "bfloat16":
        # Values and golden are bfloat16 bit patterns; a gather copies bits exactly.
        return gathered.astype(np.uint16)
    return gathered
