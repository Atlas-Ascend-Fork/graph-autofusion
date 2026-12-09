// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt --afir-kernel-body-signature --afir-loop-generate %s | FileCheck %s

// The reduction and subtraction each read a private Load -> Sigmoid chain.
// Only the second chain moves; it must run after Mean has finished all tiles.
// CHECK-LABEL: func.func private @streaming_sigmoid_subtraction
// CHECK: %[[REDUCE_TILE:[^ ]+]] = afir.sigmoid
// CHECK: afir.mean %[[REDUCE_TILE]] outs(%[[MEAN_DST:[^)]+]])
// CHECK-NOT: afir.sigmoid
// CHECK: } {afir.axis_binding = #afir.axis_binding<axis = 4, role = loop>}
// CHECK: scf.for
// CHECK: %[[TILE:[^ ]+]] = afir.load
// CHECK: %[[SIGMOID:[^ ]+]] = afir.sigmoid %[[TILE]]
// CHECK: %[[DIFF:[^ ]+]] = afir.sub %[[SIGMOID]], %[[MEAN_DST]]
// CHECK: afir.mul %[[DIFF]], %[[DIFF]]
// CHECK: afir.sum
// CHECK: } {afir.axis_binding = #afir.axis_binding<axis = 4, role = loop>}
// CHECK: afir.truediv

#desc0 = #afir.tensor_desc<role = <input>>
#desc1 = #afir.tensor_desc<role = <output>>
#desc2 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"(1076 / (a0t_size))">, <"a0t_size">],strides = [<"0">, <"0">, <"1076">, <"a0t_size">, <"1">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"1">],role = <compute>>
#desc3 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"1">, <"1">],strides = [<"0">, <"0">, <"1">, <"0">, <"0">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"0">],role = <compute>>
#desc4 = #afir.tensor_desc<role = <compute>>
#desc5 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"1">, <"1">],strides = [<"0">, <"0">, <"1">, <"0">, <"0">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"0">],role = <output>>

#map = affine_map<(d0, d1, d2, d3, d4) -> ()>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
module @streaming_sigmoid_subtraction attributes {afir.cube_type = -1 : i64, afir.enable_group_parallel = false, afir.is_reduce_mem_reuse = false, afir.module_kind = "plan", afir.target = #afir.target<soc = "Ascend910_9362", aiv_num = 40, ub_size = 196608>, afir.workspace_tensor_ids = array<i64: 1, 2, 4, 6, 7>, afplan.candidate = #afplan.candidate<subgraph = 0, plan = 2>, afplan.stages = #afplan.stages<template_counts = [1]>, autofuse.kernel_task_type = "KERNEL_TYPE_MIX_AIV_1_0"} {
  func.func private @streaming_sigmoid_subtraction(%arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>}, %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = output, index = 1>}) attributes {afir.arg_descs = [#desc0, #desc1], afir.asc_graph = #afir.asc_graph<tiling_key = 0,axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"1076">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((1076 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>, afir.buffer_ids = array<i64: 0, 1, 2, 3, 4, 5, 6, 7>, afir.double_buffer = false, afir.function_role = #afir.function_role<kernel_body>, afir.original_graph_name = "streaming_sigmoid_subtraction", afir.queue_ids = array<i64: 0, 1, 2>, afir.workspace_plan = [#afir.buffer_desc<space = <gm>, buffer_id = 1, size_bytes_expr = <"4304">, life_time_axis_id = -1>, #afir.buffer_desc<space = <gm>, buffer_id = 2, size_bytes_expr = <"4">, life_time_axis_id = -1>, #afir.buffer_desc<space = <gm>, buffer_id = 4, size_bytes_expr = <"4">, life_time_axis_id = -1>, #afir.buffer_desc<space = <gm>, buffer_id = 6, size_bytes_expr = <"(4 * A_org_size * Rm_org_size)">, life_time_axis_id = -1>, #afir.buffer_desc<space = <gm>, buffer_id = 7, size_bytes_expr = <"(4 * A_org_size * Rm_org_size)">, life_time_axis_id = -1>], afir.workspace_size = #afir.expr<"0">, afplan.variant = #afplan.variant<stage = 0, template = 0>} {
    %0 = afir.tiling_param "b1_size" : index
    %1 = afir.tiling_param "b0_size" : index
    %2 = afir.tiling_param "b2_size" : index
    %3 = afir.tiling_param "a0t_size" : index
    %4 = afir.symbolic_eval %3 {afir.non_negative, expr = #afir.expr<"(1076 / (__arg0))">} : (index) -> index
    %5 = afir.symbolic_eval %3 {afir.non_negative, expr = #afir.expr<"(1076 / (__arg0))">} : (index) -> index
    %6 = afir.symbolic_eval %3 {afir.non_negative, expr = #afir.expr<"(1076 / (__arg0))">} : (index) -> index
    %7 = afir.symbolic_eval %3 {afir.non_negative, expr = #afir.expr<"(1076 / (__arg0))">} : (index) -> index
    %8 = afir.symbolic_eval %3 {afir.non_negative, expr = #afir.expr<"(1076 / (__arg0))">} : (index) -> index
    %9 = afir.symbolic_eval %3 {afir.non_negative, expr = #afir.expr<"(1076 / (__arg0))">} : (index) -> index
    %alloc = memref.alloc(%4, %3) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %10 = afir.load %arg0 outs(%alloc) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1076 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]} : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_0 = memref.alloc(%5, %3) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_1 = memref.alloc(%2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %11 = afir.sigmoid %10 outs(%alloc_0) tmp(%alloc_1) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1076 / (a0t_size))">, #afir.expr<"a0t_size">]} : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_2 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 4, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc_3 = memref.alloc(%2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %alloc_4 = memref.alloc(%1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %12 = afir.mean %11 outs(%alloc_2) scratch(%alloc_3, %alloc_4) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc2], afir.reduction_domain = #afir.reduction_domain<axes = [1], sizes = [<"1076">]>, afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.scratch_roles = ["api_scratch", "round_result"], afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc_5 = memref.alloc(%6, %3) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 3, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %13 = afir.load %arg0 outs(%alloc_5) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1076 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]} : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_6 = memref.alloc(%7, %3) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_7 = memref.alloc(%2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %14 = afir.sigmoid %13 outs(%alloc_6) tmp(%alloc_7) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1076 / (a0t_size))">, #afir.expr<"a0t_size">]} : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_8 = memref.alloc(%8, %3) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 6, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_9 = memref.alloc(%2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %15 = afir.sub %14, %12 outs(%alloc_8) tmp(%alloc_9) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc3], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1076 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_10 = memref.alloc(%9, %3) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 6, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %16 = afir.mul %15, %15 outs(%alloc_10) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1076 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_11 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 7, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc_12 = memref.alloc(%2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %alloc_13 = memref.alloc(%0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %17 = afir.sum %16 outs(%alloc_11) scratch(%alloc_12, %alloc_13) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc2], afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.scratch_roles = ["api_scratch", "round_result"], afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %cst = arith.constant 1.076000e+03 : f32
    %alloc_14 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 8, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc_15 = memref.alloc(%2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %18 = afir.truediv %17, %cst outs(%alloc_14) tmp(%alloc_15) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc3, #desc4], afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : (memref<1x1x1x1x1xf32, #afir.space<ub>>, f32), memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    afir.store %18 outs(%arg1) {afir.destination_descs = [#desc5], afir.operand_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">], indexing_maps = [#map1, #map]} : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }
}
