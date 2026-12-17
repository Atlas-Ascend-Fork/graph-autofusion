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


def to_bfloat16(values):
    """Round FP32 to bfloat16 and keep the 16-bit patterns in a uint16 buffer (2 bytes per element)."""
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def generate_inputs(shape):
    config = json.loads(Path(__file__).with_name("input.json").read_text())
    if list(shape) != config["index_shape"]:
        raise ValueError("runner shape differs from the frozen index shape")
    axis = config["axis"]
    limit = config["source_shape"][axis]
    value_rng = np.random.default_rng(config["seed"])
    index_rng = np.random.default_rng(config["seed"] + 1)
    mode = config.get("graph_mode")
    if mode == "post_reduce" and config["dtype"] == "float32":
        # Dyadic inputs make the FP32 sum exact across reduction trees.
        values = (
            value_rng.integers(-64, 65, size=config["source_shape"]).astype(np.float32)
            / 16
        )
    else:
        values = (
            value_rng.standard_normal(config["source_shape"]).astype(config["dtype"])
            if config["dtype"] != "bfloat16"
            else to_bfloat16(value_rng.standard_normal(config["source_shape"]))
        )
    kind = config["distribution"]
    dtype = config["index_dtype"]
    if config.get("graph_mode") == "multi_gather":
        # Two independent sources gathered with the same index and summed.
        values2 = value_rng.standard_normal(config["source_shape"]).astype(
            config["dtype"]
        )
        indices = index_rng.integers(config["source_shape"][1], size=shape, dtype=dtype)
        return values, indices, values2
    if config.get("source_pitch"):
        pitch = int(config["source_pitch"])
        if len(config["source_shape"]) == 3:
            # Rank-3 pitched buffer [rows, table, pitch * inner]; the view keeps the first inner columns.
            buffer_shape = config["source_shape"][:2] + [
                pitch * config["source_shape"][2]
            ]
            values = value_rng.standard_normal(buffer_shape).astype(config["dtype"])
            indices = index_rng.integers(
                config["source_shape"][1], size=shape, dtype=dtype
            )
            return values, indices
        buffer_shape = [config["source_shape"][0], pitch * config["source_shape"][1]]
        values = value_rng.standard_normal(buffer_shape).astype(config["dtype"])
        indices = index_rng.integers(config["source_shape"][1], size=shape, dtype=dtype)
        return values, indices
    if mode == "embedding_bag":
        # Dyadic inputs make the FP32 sum exact across reduction trees.
        values = (
            value_rng.integers(-64, 65, size=config["source_shape"]).astype(np.float32)
            / 16
        )
        indices = index_rng.integers(limit, size=shape, dtype=dtype)
        return values, indices
    if config.get("graph_mode") in ("embedding", "embedding_rank2"):
        # One table row per index entry; the payload axis is carried by the source.
        row_limit = config["source_shape"][0]
        if kind == "hot":
            row_limit = min(4, row_limit)
        indices = index_rng.integers(row_limit, size=shape, dtype=dtype)
        return values, indices
    if kind in ("uniform", "negative_mixed"):
        indices = index_rng.integers(limit, size=shape, dtype=dtype)
        if kind == "negative_mixed":
            indices.flat[::2] -= limit
    elif kind == "hot":
        indices = index_rng.integers(min(4, limit), size=shape, dtype=dtype)
    elif kind == "zero":
        indices = np.zeros(shape, dtype=dtype)
    else:
        coords = np.indices(shape, dtype=np.int64)[axis]
        if kind == "nearby":
            coords += index_rng.integers(-2, 3, size=shape)
        elif kind != "sequential":
            raise ValueError(f"unknown index distribution {kind}")
        indices = (coords % limit).astype(dtype)
    return values, indices
