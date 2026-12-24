// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt --afir-kernel-body-signature --afir-loop-generate %s | FileCheck %s
// RUN: af-opt --afir-plan-candidate-lowering-pipeline --target=Ascend910B4 %s -o /dev/null
// RUN: sed 's/afir.mul %recompute_a, %recompute_b/afir.mul %mean_a, %recompute_b/' %s | not af-opt --afir-kernel-body-signature --afir-loop-generate 2>&1 | FileCheck %s --check-prefix=SHARED
// SHARED: error: InvalidSchedule: 'afir.mul' result escapes its schedule scope

// VarMean recompute schedules can recompute a streaming binary op (both repeated-operand
// mul(x, x) from pow(x, 2) and two-input mul(x, y)) immediately after mean, followed by
// sub(mul, mean) annotated at the outer block-inner loop. Separate the closed private tile
// subgraph into a sibling tile loop after mean completes.
// CHECK-LABEL: func.func private @stage0_template0
// CHECK: scf.for
// CHECK: scf.for
// CHECK: afir.load
// CHECK: afir.mul
// CHECK: afir.mean
// CHECK: scf.for
// CHECK: %[[SQ_LOAD:.*]] = afir.load
// CHECK: %[[SQ_MUL:.*]] = afir.mul %[[SQ_LOAD]], %[[SQ_LOAD]]
// CHECK: %[[SQ_SUB:.*]] = afir.sub %[[SQ_MUL]], %{{.*}}
// CHECK: %[[SQ_DIFF2:.*]] = afir.mul %[[SQ_SUB]], %[[SQ_SUB]]
// CHECK: afir.sum %[[SQ_DIFF2]]
// CHECK: afir.truediv
// CHECK: afir.store

// CHECK-LABEL: func.func private @stage1_template0
// CHECK: scf.for
// CHECK: scf.for
// CHECK: afir.load
// CHECK: afir.load
// CHECK: afir.mul
// CHECK: afir.mean
// CHECK: scf.for
// CHECK: %[[A_LOAD:.*]] = afir.load
// CHECK: %[[B_LOAD:.*]] = afir.load
// CHECK: %[[AB_MUL:.*]] = afir.mul %[[A_LOAD]], %[[B_LOAD]]
// CHECK: %[[AB_SUB:.*]] = afir.sub %[[AB_MUL]], %{{.*}}
// CHECK: %[[AB_DIFF2:.*]] = afir.mul %[[AB_SUB]], %[[AB_SUB]]
// CHECK: afir.sum %[[AB_DIFF2]]
// CHECK: afir.truediv
// CHECK: afir.store

#desc0 = #afir.tensor_desc<role = <input>>
#desc1 = #afir.tensor_desc<role = <output>>
#desc_scalar = #afir.tensor_desc<role = <compute>>
#desc2 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"(1969 / (a0t_size))">, <"a0t_size">],strides = [<"0">, <"0">, <"1969">, <"a0t_size">, <"1">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"1">],role = <compute>>
#desc3 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"1">, <"1">],strides = [<"0">, <"0">, <"1">, <"0">, <"0">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"0">],role = <compute>>
#desc4 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"1">, <"1">],strides = [<"0">, <"0">, <"1">, <"0">, <"0">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"0">],role = <output>>
#map = affine_map<(d0, d1, d2, d3, d4) -> ()>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
module @var_mean_recompute_mul attributes {
  afir.cube_type = -1 : i64,
  afir.enable_group_parallel = false,
  afir.is_reduce_mem_reuse = false,
  afir.module_kind = "plan",
  afir.target = #afir.target<soc = "Ascend910_9362", aiv_num = 40, ub_size = 196608>,
  afir.workspace_tensor_ids = array<i64: 1>,
  afplan.candidate = #afplan.candidate<subgraph = 0, plan = 2>,
  afplan.score_func = "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\0A  return 1;\0A}\0A",
  afplan.stages = #afplan.stages<template_counts = [1, 1]>,
  autofuse.kernel_task_type = "KERNEL_TYPE_MIX_AIV_1_0"
} {
  func.func private @stage0_template0(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>}) attributes {
    afir.arg_descs = [#desc0, #desc1],
    afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [
      <id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>,
      <id = 1, name = "a0", axis_type = Original, size = <"1969">, align = <"-1">>,
      <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>,
      <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>,
      <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((1969 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>,
      <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>,
      <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>,
      <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>
    ], type = Compute, size_var = [<"a0t_size">]>,
    afir.buffer_ids = array<i64: 0, 1, 2, 3, 4, 5, 6, 7>,
    afir.double_buffer = false,
    afir.function_role = #afir.function_role<kernel_body>,
    afir.original_graph_name = "graph_hint_norm_recompute_sq",
    afir.queue_ids = array<i64: 0, 1, 2, 3>,
    afir.workspace_plan = [],
    afir.workspace_size = #afir.expr<"0">,
    afplan.variant = #afplan.variant<stage = 0, template = 0>
  } {
    %b0 = afir.tiling_param "b0_size" : index
    %b1 = afir.tiling_param "b1_size" : index
    %b2 = afir.tiling_param "b2_size" : index
    %t = afir.tiling_param "a0t_size" : index
    %n = afir.symbolic_eval %t {afir.non_negative, expr = #afir.expr<"(1969 / (__arg0))">} : (index) -> index
    %cst = arith.constant 1.968000e+03 : f32

    %alloc0 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%alloc0) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]} : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc1 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 1, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %sq0 = afir.mul %l0, %l0 outs(%alloc1) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc2 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc3 = memref.alloc(%b2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %alloc4 = memref.alloc(%b0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %mean = afir.mean %sq0 outs(%alloc2) scratch(%alloc3, %alloc4) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc2], afir.reduction_domain = #afir.reduction_domain<axes = [1], sizes = [<"1969">]>, afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.scratch_roles = ["api_scratch", "round_result"], afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>

    %alloc5 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 2, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l1 = afir.load %arg0 outs(%alloc5) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]} : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc6 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 3, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %sq1 = afir.mul %l1, %l1 outs(%alloc6) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc7 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 6, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc8 = memref.alloc(%b2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %sub = afir.sub %sq1, %mean outs(%alloc7) tmp(%alloc8) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc3], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc9 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 4, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %diff2 = afir.mul %sub, %sub outs(%alloc9) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc10 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 7, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc11 = memref.alloc(%b2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %alloc12 = memref.alloc(%b1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %sum = afir.sum %diff2 outs(%alloc10) scratch(%alloc11, %alloc12) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc2], afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.scratch_roles = ["api_scratch", "round_result"], afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc13 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, reuse_id = 5, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc14 = memref.alloc(%b2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %var = afir.truediv %sum, %cst outs(%alloc13) tmp(%alloc14) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc3, #desc_scalar], afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : (memref<1x1x1x1x1xf32, #afir.space<ub>>, f32), memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    afir.store %var outs(%arg1) {afir.destination_descs = [#desc4], afir.operand_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">], indexing_maps = [#map1, #map]} : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @stage1_template0(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>}) attributes {
    afir.arg_descs = [#desc0, #desc0, #desc1],
    afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [
      <id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>,
      <id = 1, name = "a0", axis_type = Original, size = <"1969">, align = <"-1">>,
      <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>,
      <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>,
      <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((1969 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>,
      <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>,
      <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>,
      <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>
    ], type = Compute, size_var = [<"a0t_size">]>,
    afir.buffer_ids = array<i64: 0, 1, 2, 3, 4, 5, 6, 7>,
    afir.double_buffer = false,
    afir.function_role = #afir.function_role<kernel_body>,
    afir.original_graph_name = "graph_hint_norm_recompute_mul",
    afir.queue_ids = array<i64: 0, 1, 2, 3>,
    afir.workspace_plan = [],
    afir.workspace_size = #afir.expr<"0">,
    afplan.variant = #afplan.variant<stage = 1, template = 0>
  } {
    %b0 = afir.tiling_param "b0_size" : index
    %b1 = afir.tiling_param "b1_size" : index
    %b2 = afir.tiling_param "b2_size" : index
    %t = afir.tiling_param "a0t_size" : index
    %n = afir.symbolic_eval %t {afir.non_negative, expr = #afir.expr<"(1969 / (__arg0))">} : (index) -> index
    %cst = arith.constant 1.968000e+03 : f32

    %alloc0 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %mean_a = afir.load %arg0 outs(%alloc0) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]} : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc1 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 1, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %mean_b = afir.load %arg1 outs(%alloc1) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]} : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc2 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 2, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %prod0 = afir.mul %mean_a, %mean_b outs(%alloc2) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc3 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc4 = memref.alloc(%b2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %alloc5 = memref.alloc(%b0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %mean = afir.mean %prod0 outs(%alloc3) scratch(%alloc4, %alloc5) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc2], afir.reduction_domain = #afir.reduction_domain<axes = [1], sizes = [<"1969">]>, afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.scratch_roles = ["api_scratch", "round_result"], afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>

    %alloc6 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 3, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %recompute_a = afir.load %arg0 outs(%alloc6) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]} : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc7 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 4, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %recompute_b = afir.load %arg1 outs(%alloc7) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]} : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc8 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 5, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %prod1 = afir.mul %recompute_a, %recompute_b outs(%alloc8) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc9 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 6, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc10 = memref.alloc(%b2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %sub = afir.sub %prod1, %mean outs(%alloc9) tmp(%alloc10) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc3], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc11 = memref.alloc(%n, %t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 6, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %diff2 = afir.mul %sub, %sub outs(%alloc11) {afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(1969 / (a0t_size))">, #afir.expr<"a0t_size">]} : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc12 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 7, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc13 = memref.alloc(%b2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %alloc14 = memref.alloc(%b1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %sum = afir.sum %diff2 outs(%alloc12) scratch(%alloc13, %alloc14) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc2], afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.scratch_roles = ["api_scratch", "round_result"], afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc15 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, reuse_id = 7, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %alloc16 = memref.alloc(%b2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %var = afir.truediv %sum, %cst outs(%alloc15) tmp(%alloc16) {afir.destination_descs = [#desc3], afir.operand_descs = [#desc3, #desc_scalar], afir.result_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]} : (memref<1x1x1x1x1xf32, #afir.space<ub>>, f32), memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    afir.store %var outs(%arg2) {afir.destination_descs = [#desc4], afir.operand_descs = [#desc3], afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">], indexing_maps = [#map1, #map]} : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }
}
