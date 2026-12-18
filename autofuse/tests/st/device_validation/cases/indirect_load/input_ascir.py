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
import argparse
import json
import os
import re
from pathlib import Path


def build_embedding_graph(config, ascir):
    """Embedding: source [V, inner], index [rows, columns], output [rows, columns, inner].

    Each index entry selects one table row; the payload axis shares the index along inner.
    """
    source_shape = config["source_shape"]
    index_shape = config["index_shape"]
    inner = source_shape[1]
    graph = ascir.HintGraph("indirect_load_bench")
    axes = [
        graph.create_axis(f"z{i}", ascir.SizeExpr(dim))
        for i, dim in enumerate(index_shape)
    ]
    payload = graph.create_axis("payload", ascir.SizeExpr(inner))
    out_axes = [*axes, payload]
    table_axis = graph.create_axis("table", ascir.SizeExpr(source_shape[0]))
    source_axes = [axes[0], table_axis, payload]
    operators = []
    value_dtype = getattr(ascir.dtypes, config["dtype"])
    index_dtype = getattr(ascir.dtypes, config["index_dtype"])
    one = ascir.SizeExpr(1)

    def set_view(op, shape, dtype, view_axes, strides=None):
        op.y.axis = view_axes
        op.y.size = [ascir.SizeExpr(dim) for dim in shape]
        if strides is None:
            strides = []
            stride = 1
            for dim in reversed(shape):
                strides.insert(0, ascir.SizeExpr(stride))
                stride *= dim
        op.y.strides = strides
        op.y.dtype = dtype

    def load(name, number, shape, dtype, view_axes, strides=None, buffer_shape=None):
        data = ascir.ops.Data(name, graph)
        data.attr.ir_attr.index = number
        data.attr.sched.axis = view_axes
        if buffer_shape is None:
            set_view(data, shape, dtype, view_axes, strides)
        else:
            # The GM tensor is the full buffer; the Load view below is strided.
            data.y.axis = view_axes
            data.y.size = [ascir.SizeExpr(dim) for dim in buffer_shape]
            data.y.strides = [ascir.SizeExpr(buffer_shape[1]), one]
            data.y.dtype = dtype
        op = ascir.ops.Load(f"load_{name}")
        op.attr.sched.axis = view_axes
        op.attr.ir_attr.offset = ascir.SizeExpr(0)
        op.x = data.y
        set_view(op, shape, dtype, view_axes, strides)
        operators.extend((data, op))
        return op.y

    def broadcast(name, source, shape, dtype, strides):
        op = ascir.ops.Broadcast(name, graph)
        op.attr.sched.axis = out_axes
        op.x = source
        set_view(op, shape, dtype, out_axes, strides)
        operators.append(op)
        return op.y

    # The validator requires the index and output logical shapes to match and the source to cover
    # the output on every non-gather axis. Both views carry zero-stride axes on the Load nodes
    # themselves; no Broadcast op is needed (the UB filter sizes the buffers identically either way).
    x = load(
        "source",
        0,
        [index_shape[0], source_shape[0], inner],
        value_dtype,
        source_axes,
        [ascir.SizeExpr(0), ascir.SizeExpr(inner), one],
    )
    index = load(
        "index",
        1,
        [*index_shape, inner],
        index_dtype,
        [*axes, payload],
        [ascir.SizeExpr(index_shape[1]), one, ascir.SizeExpr(0)],
    )
    gather = ascir.ops.IndirectLoad("gather")
    gather.attr.sched.axis = out_axes
    gather.attr.ir_attr.axis = 1
    gather.x1 = x
    gather.x2 = index
    set_view(gather, [*index_shape, inner], value_dtype, out_axes)
    store = ascir.ops.Store("store")
    store.attr.sched.axis = out_axes
    store.attr.ir_attr.offset = ascir.SizeExpr(0)
    store.x = gather.y
    set_view(store, [*index_shape, inner], value_dtype, out_axes)
    output = ascir.ops.Output("output")
    output.attr.ir_attr.index = 0
    output.x = store.y
    set_view(output, [*index_shape, inner], value_dtype, out_axes)
    graph.infer_dtypes()
    return graph, operators + [gather, store, output]


def build_embedding_rank2_graph(config, ascir):
    """Rank-2 embedding: source [table, inner], index [rows, 1], output [rows, inner]."""
    table, inner = config["source_shape"]
    rows = config["index_shape"][0]
    graph = ascir.HintGraph("indirect_load_bench")
    row = graph.create_axis("row", ascir.SizeExpr(rows))
    tab = graph.create_axis("table", ascir.SizeExpr(table))
    payload = graph.create_axis("payload", ascir.SizeExpr(inner))
    one = ascir.SizeExpr(1)
    zero = ascir.SizeExpr(0)
    value_dtype = getattr(ascir.dtypes, config["dtype"])
    index_dtype = getattr(ascir.dtypes, config["index_dtype"])
    operators = []

    def view(op, axes, shape, strides, dtype):
        op.y.axis = axes
        op.y.size = [ascir.SizeExpr(size) for size in shape]
        op.y.strides = strides
        op.y.dtype = dtype

    def load(name, number, axes, shape, strides, dtype):
        data = ascir.ops.Data(name, graph)
        data.attr.ir_attr.index = number
        data.attr.sched.axis = axes
        view(data, axes, shape, strides, dtype)
        op = ascir.ops.Load(f"load_{name}")
        op.attr.sched.axis = axes
        op.attr.ir_attr.offset = zero
        op.x = data.y
        view(op, axes, shape, strides, dtype)
        operators.extend((data, op))
        return op.y

    source = load(
        "source",
        0,
        [tab, payload],
        [table, inner],
        [ascir.SizeExpr(inner), one],
        value_dtype,
    )
    index = load("index", 1, [row, payload], [rows, inner], [one, zero], index_dtype)
    gather = ascir.ops.IndirectLoad("gather")
    gather.attr.sched.axis = [row, payload]
    gather.attr.ir_attr.axis = 0
    gather.x1 = source
    gather.x2 = index
    view(
        gather, [row, payload], [rows, inner], [ascir.SizeExpr(inner), one], value_dtype
    )
    store = ascir.ops.Store("store")
    store.attr.sched.axis = [row, payload]
    store.attr.ir_attr.offset = zero
    store.x = gather.y
    view(
        store, [row, payload], [rows, inner], [ascir.SizeExpr(inner), one], value_dtype
    )
    output = ascir.ops.Output("output")
    output.attr.ir_attr.index = 0
    output.x = store.y
    view(
        output, [row, payload], [rows, inner], [ascir.SizeExpr(inner), one], value_dtype
    )
    graph.infer_dtypes()
    return graph, operators + [gather, store, output]


def build_embedding_bag_graph(config, ascir):
    """Project the table and index onto [batch, payload, bag_size], then reduce the bag."""
    rows, payload = config["source_shape"]
    batch, bag_size = config["index_shape"]
    graph = ascir.HintGraph("indirect_load_bench")
    axes = [
        graph.create_axis(name, ascir.SizeExpr(size))
        for name, size in zip(("batch", "payload", "bag"), (batch, payload, bag_size))
    ]
    value_dtype = ascir.dtypes.float32
    index_dtype = ascir.dtypes.int32
    operators = []

    def view(op, shape, strides, dtype, view_axes=axes):
        op.attr.sched.axis = view_axes
        op.y.axis = view_axes
        op.y.size = [ascir.SizeExpr(size) for size in shape]
        op.y.strides = [ascir.SizeExpr(stride) for stride in strides]
        op.y.dtype = dtype

    def load(
        name, number, shape, strides, dtype, data_axes, logical_shape, logical_strides
    ):
        data = ascir.ops.Data(name, graph)
        data.attr.ir_attr.index = number
        view(data, shape, strides, dtype, data_axes)
        op = ascir.ops.Load(f"load_{name}")
        op.attr.ir_attr.offset = ascir.SizeExpr(0)
        op.x = data.y
        view(op, logical_shape, logical_strides, dtype)
        operators.extend((data, op))
        return op.y

    gathered_shape = [batch, payload, bag_size]
    source = load(
        "source",
        0,
        [rows, payload],
        [payload, 1],
        value_dtype,
        axes[:2],
        [rows, payload, bag_size],
        [payload, 1, 0],
    )
    index = load(
        "index",
        1,
        [batch, bag_size],
        [bag_size, 1],
        index_dtype,
        [axes[0], axes[2]],
        gathered_shape,
        [bag_size, 0, 1],
    )
    gather = ascir.ops.IndirectLoad("gather")
    gather.attr.ir_attr.axis = 0
    gather.x1 = source
    gather.x2 = index
    view(gather, gathered_shape, [payload * bag_size, bag_size, 1], value_dtype)
    reduced_shape = [batch, payload, 1]
    reduced_strides = [payload, 1, 0]
    reduce = ascir.ops.Sum("bag_sum")
    reduce.x = gather.y
    view(reduce, reduced_shape, reduced_strides, value_dtype)
    store = ascir.ops.Store("store")
    store.attr.ir_attr.offset = ascir.SizeExpr(0)
    store.x = reduce.y
    view(store, reduced_shape, reduced_strides, value_dtype)
    output = ascir.ops.Output("output")
    output.attr.ir_attr.index = 0
    output.x = store.y
    view(output, reduced_shape, reduced_strides, value_dtype)
    graph.infer_dtypes()
    return graph, operators + [gather, reduce, store, output]


def build_dynamic_strided_graph(config, ascir):
    """Dynamic-shape rank-3 gather over a pitched source: symbolic sizes, kStrided, axis 1.

    Every size is a named symbolic size (s_rows, s_ic, s_inner, s_table); the generated host takes
    them as tiling parameters and the SIMT lowering falls back to uint64 offsets with a dual
    uint32/uint64 body. The source buffer is [rows, table, pitch * inner]; the Load view keeps the
    pitch on the payload axis.
    """
    rows, table, inner = config["source_shape"]
    pitch = int(config.get("source_pitch") or 1)
    graph = ascir.HintGraph("indirect_load_bench")
    size_names = ("s_rows", "s_ic", "s_inner", "s_table")
    s_rows, s_ic, s_inner, s_table = (graph.create_size(name) for name in size_names)
    z0 = graph.create_axis("z0", s_rows)
    z1 = graph.create_axis("z1", s_ic)
    z2 = graph.create_axis("z2", s_inner)
    tab = graph.create_axis("table", s_table)
    one = ascir.SizeExpr(1)
    source_axes, out_axes = [z0, tab, z2], [z0, z1, z2]
    value_dtype = getattr(ascir.dtypes, config["dtype"])
    index_dtype = getattr(ascir.dtypes, config["index_dtype"])

    def view(op, shape, dtype, axes, strides):
        op.y.axis = axes
        op.y.size = list(shape)
        op.y.strides = list(strides)
        op.y.dtype = dtype

    src = ascir.ops.Data("source", graph)
    src.attr.ir_attr.index = 0
    src.attr.sched.axis = source_axes
    view(
        src,
        [one, s_table, s_inner * pitch],
        value_dtype,
        source_axes,
        [s_table * s_inner * pitch, s_inner * pitch, one],
    )
    load = ascir.ops.Load("load_source")
    load.attr.sched.axis = source_axes
    load.attr.ir_attr.offset = ascir.SizeExpr(0)
    load.x = src.y
    view(
        load,
        [s_rows, s_table, s_inner],
        value_dtype,
        source_axes,
        [s_table * s_inner * pitch, s_inner * pitch, one],
    )
    idx = ascir.ops.Data("index", graph)
    idx.attr.ir_attr.index = 1
    idx.attr.sched.axis = out_axes
    view(
        idx,
        [s_rows, s_ic, s_inner],
        index_dtype,
        out_axes,
        [s_ic * s_inner, s_inner, one],
    )
    iload = ascir.ops.Load("load_index")
    iload.attr.sched.axis = out_axes
    iload.attr.ir_attr.offset = ascir.SizeExpr(0)
    iload.x = idx.y
    view(
        iload,
        [s_rows, s_ic, s_inner],
        index_dtype,
        out_axes,
        [s_ic * s_inner, s_inner, one],
    )
    gather = ascir.ops.IndirectLoad("gather")
    gather.attr.sched.axis = out_axes
    gather.attr.ir_attr.axis = 1
    gather.x1 = load.y
    gather.x2 = iload.y
    view(
        gather,
        [s_rows, s_ic, s_inner],
        value_dtype,
        out_axes,
        [s_ic * s_inner, s_inner, one],
    )
    store = ascir.ops.Store("store_output")
    store.attr.sched.axis = out_axes
    store.attr.ir_attr.offset = ascir.SizeExpr(0)
    store.x = gather.y
    view(
        store,
        [s_rows, s_ic, s_inner],
        value_dtype,
        out_axes,
        [s_ic * s_inner, s_inner, one],
    )
    out = ascir.ops.Output("output")
    out.attr.ir_attr.index = 0
    out.x = store.y
    view(
        out,
        [s_rows, s_ic, s_inner],
        value_dtype,
        out_axes,
        [s_ic * s_inner, s_inner, one],
    )
    graph.infer_dtypes()
    return graph, [src, load, idx, iload, gather, store, out]


def build_chain_graph(config, ascir):
    """Gather followed by extra consumers: post_reduce, fanout or a second gather sharing the index."""
    mode = config["graph_mode"]
    source_shape = config["source_shape"]
    index_shape = config["index_shape"]
    gather_axis = config["axis"]
    graph = ascir.HintGraph("indirect_load_bench")
    axes = [
        graph.create_axis(f"z{i}", ascir.SizeExpr(dim))
        for i, dim in enumerate(index_shape)
    ]
    source_axes = list(axes)
    source_axes[gather_axis] = graph.create_axis(
        "table", ascir.SizeExpr(source_shape[gather_axis])
    )
    one = ascir.SizeExpr(1)
    operators = []
    value_dtype = getattr(ascir.dtypes, config["dtype"])
    index_dtype = getattr(ascir.dtypes, config["index_dtype"])

    def set_view(op, shape, dtype, view_axes, strides=None):
        op.y.axis = view_axes
        op.y.size = [ascir.SizeExpr(dim) for dim in shape]
        if strides is None:
            strides = []
            stride = 1
            for dim in reversed(shape):
                strides.insert(0, ascir.SizeExpr(stride))
                stride *= dim
        op.y.strides = strides
        op.y.dtype = dtype

    def load(name, number, shape, dtype, view_axes):
        data = ascir.ops.Data(name, graph)
        data.attr.ir_attr.index = number
        data.attr.sched.axis = view_axes
        set_view(data, shape, dtype, view_axes)
        op = ascir.ops.Load(f"load_{name}")
        op.attr.sched.axis = view_axes
        op.attr.ir_attr.offset = ascir.SizeExpr(0)
        op.x = data.y
        set_view(op, shape, dtype, view_axes)
        operators.extend((data, op))
        return op.y

    def output(name, index, source, shape, dtype, view_axes, strides=None):
        store = ascir.ops.Store(f"store_{name}")
        store.attr.sched.axis = view_axes
        store.attr.ir_attr.offset = ascir.SizeExpr(0)
        store.x = source
        set_view(store, shape, dtype, view_axes, strides)
        out = ascir.ops.Output(name)
        out.attr.ir_attr.index = index
        out.x = store.y
        set_view(out, shape, dtype, view_axes, strides)
        operators.extend((store, out))

    x = load("source", 0, source_shape, value_dtype, source_axes)
    if config.get("index_source") == "arange":
        # Device-generated index: an Arange chain over the index axes instead of a GM load, so the
        # SIMT lowering can plan an index prepass.
        # Tail-axis ramp (varies along the gather axis only) plus a constant offset, the chain the
        # SIMT prepass planner accepts.
        index = ascir.ops.Arange("index_arange", graph)
        index.attr.ir_attr.base = ascir.SizeExpr(0)
        index.attr.ir_attr.step = ascir.SizeExpr(1)
        index.attr.sched.axis = axes
        index.y.axis = axes
        # `y.size` carries the repeat counts: the ramp varies along the gather axis only.
        index.y.size = [ascir.SizeExpr(1), ascir.SizeExpr(index_shape[1])]
        index.y.strides = [ascir.SizeExpr(0), one]
        index.y.dtype = index_dtype
        operators.append(index)
        offset = ascir.ops.Scalar("index_offset", graph)
        offset.attr.ir_attr.value = "1"
        offset.y.dtype = index_dtype
        operators.append(offset)
        ramp = ascir.ops.Add("index_ramp", graph)
        ramp.attr.sched.axis = axes
        ramp.x1 = index.y
        ramp.x2 = offset.y
        set_view(ramp, index_shape, index_dtype, axes)
        operators.append(ramp)
        index = ramp.y
    else:
        index = load("index", 1, index_shape, index_dtype, axes)
    gather = ascir.ops.IndirectLoad("gather")
    gather.attr.sched.axis = axes
    gather.attr.ir_attr.axis = gather_axis
    if config.get("distribution") == "negative_mixed":
        gather.attr.ir_attr.negative_index_support = True
    gather.x1 = x
    gather.x2 = index
    set_view(gather, index_shape, value_dtype, axes)
    operators.append(gather)
    if mode == "post_reduce":
        reduce = ascir.ops.Sum("reduce")
        reduce.attr.sched.axis = axes
        reduce.x = gather.y
        # The reduced axis keeps size 1 with a zero stride.
        reduced_shape = [1, index_shape[1]]
        set_view(reduce, reduced_shape, value_dtype, axes, [ascir.SizeExpr(0), one])
        operators.append(reduce)
        output("output", 0, reduce.y, reduced_shape, value_dtype, axes)
    elif mode == "fanout":
        exp = ascir.ops.Exp("exp")
        exp.attr.sched.axis = axes
        exp.x = gather.y
        set_view(exp, index_shape, value_dtype, axes)
        operators.append(exp)
        output("output", 0, gather.y, index_shape, value_dtype, axes)
        output("second", 1, exp.y, index_shape, value_dtype, axes)
    elif mode == "plain":
        output("output", 0, gather.y, index_shape, value_dtype, axes)
    elif mode == "multi_gather":
        x2 = load("source2", 2, source_shape, value_dtype, source_axes)
        gather2 = ascir.ops.IndirectLoad("gather2")
        gather2.attr.sched.axis = axes
        gather2.attr.ir_attr.axis = gather_axis
        gather2.x1 = x2
        gather2.x2 = index
        set_view(gather2, index_shape, value_dtype, axes)
        operators.append(gather2)
        add = ascir.ops.Add("add")
        add.attr.sched.axis = axes
        add.x1 = gather.y
        add.x2 = gather2.y
        set_view(add, index_shape, value_dtype, axes)
        operators.append(add)
        output("output", 0, add.y, index_shape, value_dtype, axes)
    else:
        raise ValueError(f"unknown chain graph mode {mode}")
    graph.infer_dtypes()
    return graph, operators


def build_graph(config, ascir):
    if config.get("graph_mode") == "embedding":
        return build_embedding_graph(config, ascir)
    if config.get("graph_mode") == "embedding_rank2":
        return build_embedding_rank2_graph(config, ascir)
    if config.get("graph_mode") == "embedding_bag":
        return build_embedding_bag_graph(config, ascir)
    if config.get("graph_mode") == "dynamic_strided":
        return build_dynamic_strided_graph(config, ascir)
    if config.get("graph_mode") in ("post_reduce", "fanout", "multi_gather"):
        return build_chain_graph(config, ascir)
    if config.get("index_source"):
        config = {**config, "graph_mode": "plain"}
        return build_chain_graph(config, ascir)
    source_shape = config["source_shape"]
    index_shape = config["index_shape"]
    gather_axis = config["axis"]
    graph = ascir.HintGraph("indirect_load_bench")
    axes = [
        graph.create_axis(f"z{i}", ascir.SizeExpr(dim))
        for i, dim in enumerate(index_shape)
    ]
    source_axes = list(axes)
    source_axes[gather_axis] = graph.create_axis(
        "table", ascir.SizeExpr(source_shape[gather_axis])
    )
    one = ascir.SizeExpr(1)
    operators = []
    value_dtype = getattr(ascir.dtypes, config["dtype"])
    index_dtype = getattr(ascir.dtypes, config["index_dtype"])

    def set_view(op, shape, dtype, view_axes, strides=None):
        op.y.axis = view_axes
        op.y.size = [ascir.SizeExpr(dim) for dim in shape]
        if strides is None:
            # Contiguous row-major strides for any rank; the 2D fixtures keep [shape[1], 1].
            strides = []
            stride = 1
            for dim in reversed(shape):
                strides.insert(0, ascir.SizeExpr(stride))
                stride *= dim
        op.y.strides = strides
        op.y.dtype = dtype

    def load(name, number, shape, dtype, view_axes, strides=None, buffer_shape=None):
        data = ascir.ops.Data(name, graph)
        data.attr.ir_attr.index = number
        data.attr.sched.axis = view_axes
        if buffer_shape is None:
            set_view(data, shape, dtype, view_axes, strides)
        else:
            # The GM tensor is the full buffer; the Load view below is strided.
            data.y.axis = view_axes
            data.y.size = [ascir.SizeExpr(dim) for dim in buffer_shape]
            data.y.strides = [ascir.SizeExpr(buffer_shape[1]), ascir.SizeExpr(1)]
            data.y.dtype = dtype
        op = ascir.ops.Load(f"load_{name}")
        op.attr.sched.axis = view_axes
        op.attr.ir_attr.offset = ascir.SizeExpr(0)
        op.x = data.y
        set_view(op, shape, dtype, view_axes, strides)
        operators.extend((data, op))
        return op.y

    pitch = int(config.get("source_pitch") or 0)
    if pitch > 0:
        # Column-sliced source: the GM buffer holds [rows, pitch * columns] and the view takes the
        # first `columns` of every row, so the source rows are strided.
        x = load(
            "source",
            0,
            source_shape,
            value_dtype,
            source_axes,
            [ascir.SizeExpr(pitch * source_shape[1]), one],
            [source_shape[0], pitch * source_shape[1]],
        )
    else:
        x = load("source", 0, source_shape, value_dtype, source_axes)
    index = load("index", 1, index_shape, index_dtype, axes)
    gather = ascir.ops.IndirectLoad("gather")
    gather.attr.sched.axis = axes
    gather.attr.ir_attr.axis = gather_axis
    if config.get("distribution") == "negative_mixed":
        gather.attr.ir_attr.negative_index_support = True
    gather.x1 = x
    gather.x2 = index
    set_view(gather, index_shape, value_dtype, axes)

    store = ascir.ops.Store("store")
    store.attr.sched.axis = axes
    store.attr.ir_attr.offset = ascir.SizeExpr(0)
    store.x = gather.y
    set_view(store, index_shape, value_dtype, axes)
    output = ascir.ops.Output("output")
    output.attr.ir_attr.index = 0
    output.x = store.y
    set_view(output, index_shape, value_dtype, axes)
    graph.infer_dtypes()
    return graph, operators + [gather, store, output]


def observe_model(host, directory):
    # Reuse the generated production expression for the actual winning tiling,
    # including for a forced result. Keep the observed tiling read-only.
    intervals = re.findall(
        r"^    auto interval = \[\]\(int32_t index, AutofuseTilingData &candidate, "
        r"double &lower, double &upper\) \{\n(.*?)^    \};",
        host,
        re.M | re.S,
    )
    intervals = [body for body in intervals if "::GetPerf(" in body]
    if not intervals:
        return ""
    if len(intervals) != 1:
        raise ValueError("ambiguous generated result cost")
    result_path = json.dumps(str(directory / "tiling.model"))
    interval = intervals[0].replace(
        "return std::isfinite(upper);",
        "estimate = cost;\n          return std::isfinite(upper);",
    )
    return f"""  auto evaluate_model = [](int32_t index, AutofuseTilingData &candidate,
                            double &lower, double &upper, double &estimate) {{
{interval}  }};
  auto model_tiling = *tiling;
  double lower = 0.0;
  double upper = 0.0;
  double estimate = 0.0;
  if (evaluate_model(result, model_tiling, lower, upper, estimate)) {{
    std::ofstream model({result_path});
    model.precision(17);
    model << estimate << " " << lower << " " << upper << "\\n";
    model.close();
    if (!model) {{
      return -1;
    }}
  }}
"""


def force_modeled_result(host, result):
    # Build every result using the default generation path. Select a fixed
    # candidate at the same entry as the production comparator, after scoring.
    marker = "  if (tiling_case_id == -1 && ori_block_dim > 0U && ori_block_dim <= 32U && scores[max_index] != -1) {"
    if host.count(marker) != 1:
        raise ValueError("generated result comparison is unavailable")
    if result is not None:
        functions = re.search(r"\bkScheduleResultFunctions = \{([^}]+)\};", host)
        if functions is None or not 0 <= result < len(
            re.findall(r"\bGetScheduleResult\d+\b", functions[1])
        ):
            raise ValueError("requested modeled result is out of range")
    fixed = (
        ""
        if result is None
        else f"""  if (scores[{result}] == -1) {{
    return false;
  }}
  if (!kScheduleResultFunctions[{result}](ori_block_dim, tiling_case_id, tiling_data,
                                         cur_perf, best_perf, cur_block_dim)) {{
    return false;
  }}
  return GetResultSummary(best_perf, tiling_data);
"""
    )
    return host.replace(marker, fixed + marker, 1)


def make_tiling_entry_static(host, runtime_sizes):
    """Rewrite a dynamic-shape ``AutofuseTiling(<size args>, tiling, ...)`` entry into a
    static 4-arg entry that forwards the requested runtime sizes (matched by parameter name).
    """
    match = re.search(r'extern "C" int64_t AutofuseTiling\(([^)]*)\)\s*\{', host)
    if match is None:
        return host
    parameters = [item.strip() for item in match.group(1).split(",")]
    size_params = []
    for parameter in parameters:
        size_match = re.fullmatch(r"((?:u?int(?:32|64)_t))\s+([A-Za-z_]\w*)", parameter)
        if size_match is None:
            break
        size_params.append(size_match.groups())
    if not size_params:
        return host
    missing = [name for _, name in size_params if name not in runtime_sizes]
    if missing:
        raise ValueError(
            f"runtime sizes missing for dynamic tiling parameters: {missing}"
        )
    signature = match.group(0)
    renamed = "AutofuseTilingBenchSizes"
    host = host.replace(
        signature, signature.replace("AutofuseTiling(", renamed + "(", 1), 1
    )
    # The runner loads the four-argument symbol. Keep the generated V2 entry
    # forwarding its own runtime symbols to the original dynamic implementation.
    host = re.sub(
        r'(extern "C" int64_t AutofuseTilingV2\([^)]*\)\s*\{[^}]*\}\s*return )AutofuseTiling\(',
        rf"\g<1>{renamed}(",
        host,
        count=1,
    )
    forwarded = ", ".join(
        [
            *(str(runtime_sizes[name]) for _, name in size_params),
            "tiling",
            "workspaceSize",
            "blockDim",
            "res_limit",
        ]
    )
    size_args = ", ".join(f"{dtype} {name}" for dtype, name in size_params)
    adapter = (
        "struct ResLimit;\n"
        f'extern "C" int64_t {renamed}({size_args}, AutofuseTilingData *tiling, uint64_t *workspaceSize, '
        "uint32_t *blockDim, ResLimit *res_limit);\n"
        'extern "C" int64_t AutofuseTiling(AutofuseTilingData *tiling, uint64_t *workspaceSize, '
        "uint32_t *blockDim, ResLimit *res_limit) {\n"
        f"  return {renamed}({forwarded});\n"
        "}\n"
    )
    anchor = "struct ResLimit {"
    if anchor not in host:
        raise ValueError(
            "generated host has no ResLimit definition to anchor the tiling adapter"
        )
    return host.replace(anchor, adapter + anchor, 1)


def observe_tiling(
    tiling,
    host,
    directory,
    aiv_budget=0,
    observe_production_model=False,
    runtime_sizes=None,
):
    host = make_tiling_entry_static(host, runtime_sizes or {})
    entry = 'extern "C" int64_t AutofuseTiling(AutofuseTilingData'
    if host.count(entry) != 1 or "graph1_tiling_key" in tiling:
        raise ValueError("benchmark requires the static, single-result-set tiling ABI")
    keys = re.findall(
        r"TILING_DATA_FIELD_DEF_T_STRUCT\((\w+), (graph0_result(\d+)_g(\d+)_tiling_data)\);",
        tiling,
    )
    structures = dict(
        re.findall(
            r"^BEGIN_TILING_DATA_DEF_T\((\w+)\)(.*?)^END_TILING_DATA_DEF_T;",
            tiling,
            re.M | re.S,
        )
    )

    def scalar_fields(structure):
        return re.findall(
            r"TILING_DATA_FIELD_DEF_T\(\w+, (\w+)\);", structures[structure]
        )

    top_fields = scalar_fields("AutofuseTilingData")
    flat = (
        not keys
        and "tiling_key" in top_fields
        and "graph0_tiling_key" not in top_fields
    )
    if not keys and not flat:
        raise ValueError("generated result keys are missing")
    result_expr = "0U" if flat else "tiling->get_graph0_tiling_key()"
    host = host.replace(
        entry,
        "#include <fstream>\nstatic int64_t BenchOriginalTiling(AutofuseTilingData",
        1,
    )
    groups = "\n".join(
        f'  if (result == {result}U) keys << "{group} " << tiling->{field}.get_tiling_key() << "\\n";'
        for _, field, result, group in keys
    )
    active_fields = [
        f'  active << "{name} " << tiling->get_{name}() << "\\n";'
        for name in scalar_fields("AutofuseTilingData")
        if not name.startswith("workspace")
    ]
    partitioned = {result for _, _, result, group in keys if int(group) > 0}
    for name in scalar_fields("AutofuseTilingData"):
        if name.startswith("workspace") and partitioned:
            condition = " || ".join(
                f"result == {result}U" for result in sorted(partitioned)
            )
            active_fields.append(
                f'  if ({condition}) active << "{name} " << tiling->get_{name}() << "\\n";'
            )
    if flat:
        groups = '  keys << "0 " << tiling->get_tiling_key() << "\\n";'
        active_fields = [
            f'  active << "0.{name} " << tiling->get_{name}() << "\\n";'
            for name in top_fields
        ]
    for structure, field, result, group in keys:
        active_fields.extend(
            f'  if (result == {result}U) active << "{group}.{name} " << tiling->{field}.get_{name}() << "\\n";'
            for name in scalar_fields(structure)
        )
    active_source = "\n".join(active_fields)
    model_source = observe_model(host, directory) if observe_production_model else ""
    if observe_production_model and not model_source:
        raise ValueError("generated result model is unavailable")
    active_path = json.dumps(str(directory / "tiling.active"))
    snapshot_path = json.dumps(str(directory / "tiling.bin"))
    key_path = json.dumps(str(directory / "tiling.keys"))
    replay_path = json.dumps(str(directory / "tiling.replayed"))
    limit = ""
    if aiv_budget:
        limit = f"""  ResLimit bench_limit = GetResLimit(res_limit);
  bench_limit.aiv_num = {aiv_budget}U;
  res_limit = &bench_limit;
"""
    wrapper = f"""
extern "C" int64_t AutofuseTiling(AutofuseTilingData *tiling, uint64_t *workspace, uint32_t *blocks,
                                  ResLimit *res_limit) {{
  std::ifstream frozen({snapshot_path}, std::ios::binary);
  if (frozen) {{
    if (!frozen.read(reinterpret_cast<char *>(tiling), sizeof(*tiling)) ||
        frozen.peek() != std::ifstream::traits_type::eof()) {{
      return -1;
    }}
    std::ifstream keys({key_path});
    uint32_t saved_result = 0;
    if (!(keys >> saved_result >> *blocks >> *workspace) ||
        saved_result != {result_expr}) {{
      return -1;
    }}
    std::ofstream replay({replay_path});
    replay << saved_result << " " << *blocks << " " << *workspace << "\\n";
    replay.close();
    return replay ? 0 : -1;
  }}
{limit}  const int64_t status = BenchOriginalTiling(tiling, workspace, blocks, res_limit);
  if (status != 0) {{
    return status;
  }}
  std::ofstream snapshot({snapshot_path}, std::ios::binary);
  snapshot.write(reinterpret_cast<const char *>(tiling), sizeof(*tiling));
  snapshot.close();
  std::ofstream keys({key_path});
  const uint32_t result = {result_expr};
  keys << result << " " << *blocks << " " << *workspace << "\\n";
{groups}
  keys.close();
  std::ofstream active({active_path});
  active << "result/blocks/workspace " << result << " " << *blocks << " " << *workspace << "\\n";
{active_source}
  active.close();
{model_source}  return snapshot && keys && active ? status : -1;
}}
"""
    next_entry = 'extern "C" int64_t AutofuseTilingWithConfig('
    if host.count(next_entry) != 1:
        raise ValueError("tiling wrapper insertion point is missing")
    return host.replace(next_entry, wrapper + next_entry, 1)


def repeat_indirect_load_calls(device, repeats, result, mode):
    # The generated source also contains helper implementations that call the
    # facades. Repeat only their final call sites inside generated kernel groups.
    group = re.compile(r"(?m)^inline __aicore__ void \w+\([^\n]*\) \{\n.*?^}", re.S)
    pattern = re.compile(
        r"(?m)^( +)(AscendC::IndirectLoad(?:SimdGatherApi|Simd|Sk)<[^;]*;)"
    )
    call_count = 0
    result_prefix = f"graph0_result{result}_"
    dispatch = device.rsplit('extern "C" __global__ __aicore__ void ', 1)[-1]
    result_groups = set(
        re.findall(
            rf"if \(t\.{result_prefix}g\d+_tiling_data\.tiling_key == \d+\) \{{\s*(\w+)\(",
            dispatch,
        )
    )
    if not result_groups:
        raise ValueError(
            "cannot bind isolated repetition to the forced schedule result"
        )

    def repeat_call(match, source):
        indent, call = match.groups()
        is_gather = call.startswith("AscendC::IndirectLoadSimdGatherApi<")
        if is_gather and mode not in ("restore", "restore_control"):
            raise ValueError("Gather API repetition requires index restoration")
        if is_gather:
            operands = re.match(
                r"AscendC::IndirectLoadSimdGatherApi<half, int32_t, 2, 1>\(\s*\w+,\s*(\w+),",
                call,
            )
            if operands is None:
                raise ValueError(
                    "restoration requires the FP16/int32, dense 2D Gather API"
                )
            copies = re.findall(
                rf"(?m)^ +"
                rf"(DataCopyPadExtend<int32_t, AscendC::PaddingMode::Normal>"
                rf"\({operands[1]}\[0\], global_\d+\[[^\n]+;)$",
                source,
            )
            if len(copies) != 1:
                raise ValueError(
                    "cannot identify the unique GM copy that produces the index buffer"
                )
            invoke = (
                f"{indent}  if (af_bench_repeat + 1U == {repeats}U) {{ {call} }}\n"
                if mode == "restore_control"
                else f"{indent}  {call}\n"
            )
            return (
                f"{indent}for (uint32_t af_bench_repeat = 0; af_bench_repeat < {repeats}U; ++af_bench_repeat) {{\n"
                f"{indent}  AscendC::PipeBarrier<PIPE_ALL>();\n"
                f"{indent}  {copies[0]}\n"
                f"{indent}  AscendC::PipeBarrier<PIPE_ALL>();\n"
                f"{indent}  // af_bench_index_{mode}\n"
                f"{invoke}"
                f"{indent}  AscendC::PipeBarrier<PIPE_ALL>();\n"
                f"{indent}}}"
            )
        if mode not in (None, "barrier", "barrier_control"):
            raise ValueError("index restoration requires the actual Gather API facade")
        invoke = (
            f"{indent}  if (af_bench_repeat + 1U == {repeats}U) {{ {call} }}\n"
            if mode == "barrier_control"
            else f"{indent}  {call}\n"
        )
        return (
            f"{indent}for (uint32_t af_bench_repeat = 0; af_bench_repeat < {repeats}U; ++af_bench_repeat) {{\n"
            f"{indent}  // af_bench_{mode or 'repeat'}\n"
            f"{invoke}"
            f"{indent}  AscendC::PipeBarrier<PIPE_V>();\n"
            f"{indent}}}"
        )

    def repeat_group(group_match):
        nonlocal call_count
        source = group_match[0]
        function = source.split("(", 1)[0].split()[-1]
        if function not in result_groups:
            return source
        source, count = pattern.subn(lambda match: repeat_call(match, source), source)
        call_count += count
        return source

    device = group.sub(repeat_group, device)
    if not call_count:
        raise ValueError("no emitted SIMD or SK group call can be repeated")
    return device


def main(args):
    # The codegen subprocess archives DFX independently of the executor's JSON output.
    os.environ["ASCEND_SLOG_PRINT_TO_STDOUT"] = "1"
    os.environ["ASCEND_GLOBAL_LOG_LEVEL"] = "1"
    from autofuse.pyautofuse import Autofuser, AutofuserOptions, ascir

    config = json.loads(Path(__file__).with_name("input.json").read_text())
    runner_shape = [args.rows, args.cols] if args.dims is None else args.dims
    if config["index_shape"] != runner_shape or (
        args.dims is None and args.cols is None
    ):
        raise ValueError("runner shape differs from the frozen index shape")
    platform = json.loads(Path(args.profile).read_text())["ascir"]
    ascir.utils.set_platform(
        platform["platform"], platform["core_type"], platform["ub_size"]
    )
    fuser = Autofuser(AutofuserOptions(graph_type=1))
    graph, operators = build_graph(
        config, ascir
    )  # Keep the Python IR operators alive through Codegen.
    scheduled = fuser.schedule(graph)
    output = Path(args.output_dir)
    tiling, host, device = fuser.codegen(scheduled)
    if config.get("api_repeats"):
        device = repeat_indirect_load_calls(
            device,
            config["api_repeats"],
            config["result"],
            config.get("api_repeat_mode"),
        )
    observe_production_model = config.get("observe_production_model", False)
    if observe_production_model:
        host = force_modeled_result(host, config["result"])
    host = observe_tiling(
        tiling,
        host,
        output,
        config.get("aiv_budget", 0),
        observe_production_model,
        config.get("runtime_sizes"),
    )
    for name, data in (
        ("tiling.h", tiling),
        ("host_impl.cpp", host),
        ("device_impl.cpp", device),
    ):
        (output / name).write_text(data, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    index_shape = parser.add_mutually_exclusive_group(required=True)
    index_shape.add_argument(
        "--rows", type=int, help="first index dimension of a 2-D fixture"
    )
    index_shape.add_argument(
        "--dims", nargs="+", type=int, help="index dimensions of a rank-N fixture"
    )
    parser.add_argument(
        "--cols", type=int, help="second index dimension of a 2-D fixture"
    )
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output-dir", required=True)
    main(parser.parse_args())
