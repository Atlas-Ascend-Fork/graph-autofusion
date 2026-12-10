// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt --afir-kernel-body-signature --afir-loop-generate %s | FileCheck %s

// 1. Paired tile broadcasts feeding afir.minimum stay in the same tile loop.
// CHECK-LABEL: func.func private @paired_tile_broadcast_pulled_into_loop
// CHECK: scf.for
// CHECK: scf.for
// CHECK: %[[B0:.*]] = afir.broadcast
// CHECK: %[[B1:.*]] = afir.broadcast
// CHECK: %[[MIN:.*]] = afir.minimum %[[B0]], %[[B1]]
// CHECK: afir.store %[[MIN]]
// CHECK-NOT: scf.for

// 2. Invariant read-only GM loads (NoCache and cached Broadcast) hoist to parent loop.
// CHECK-LABEL: func.func private @invariant_input_load_hoisted_to_parent
// CHECK: scf.for
// CHECK: %[[INV0:.*]] = afir.load %arg0
// CHECK: afir.ln %[[INV0]]
// CHECK: %[[INV1:.*]] = afir.load %arg1
// CHECK: afir.broadcast %[[INV1]]
// CHECK-NOT: scf.for

// 3. Invariant private load->cast chain hoists to parent loop and drops empty tile loop.
// CHECK-LABEL: func.func private @invariant_cast_chain_hoisted_to_parent
// CHECK: scf.for
// CHECK: %[[LOAD_INV:.*]] = afir.load %arg0
// CHECK: %[[CAST_INV:.*]] = afir.cast %[[LOAD_INV]]
// CHECK: afir.ln %[[CAST_INV]]
// CHECK-NOT: scf.for

// 4. Private load->pow(x,x)->cast chain in a sibling loop migrates after mean reduction.
// CHECK-LABEL: func.func private @pow_square_chain_after_mean_reduce
// CHECK: scf.for
// CHECK: afir.ln
// CHECK: scf.for
// CHECK: afir.mean
// CHECK: scf.for
// CHECK: %[[L_POW:.*]] = afir.load %arg0
// CHECK: %[[POW:.*]] = afir.pow %[[L_POW]], %[[L_POW]]
// CHECK: %[[CAST_POW:.*]] = afir.cast %[[POW]]
// CHECK: %[[SUB_POW:.*]] = afir.sub %[[CAST_POW]], %{{.*}}
// CHECK: afir.store %[[SUB_POW]]
// CHECK-NOT: scf.for

// 5. Streaming binary sharing a cache exec_condition with its producer stays in the tile loop.
// CHECK-LABEL: func.func private @matching_cache_exec_condition_streaming_sub
// CHECK: scf.for
// CHECK: scf.for
// CHECK: %[[LC:.*]] = afir.load %arg0
// CHECK: %[[L_INV:.*]] = afir.load %arg1
// CHECK: %[[SUB_C:.*]] = afir.sub %[[LC]], %[[L_INV]]
// CHECK: afir.store %[[SUB_C]]
// CHECK-NOT: scf.for

// 6. Mid-loop invariant GM load in an earlier tile loop moves into the sibling consumer loop.
// CHECK-LABEL: func.func private @sibling_loop_invariant_input_load
// CHECK: scf.for
// CHECK: scf.for
// CHECK: afir.max
// CHECK: afir.ln
// CHECK: scf.for
// CHECK: %[[L_STREAM:.*]] = afir.load %arg0
// CHECK: %[[L_SIB_INV:.*]] = afir.load %arg1
// CHECK: %[[SUB_SIB:.*]] = afir.sub %[[L_SIB_INV]], %[[L_STREAM]]
// CHECK: afir.store %[[SUB_SIB]]
// CHECK-NOT: scf.for

// 7. Private streaming binary chain (load->cast->maximum) migrates into sibling loop before minimum.
// CHECK-LABEL: func.func private @sibling_loop_streaming_binary_chain
// CHECK: scf.for
// CHECK: afir.ln
// CHECK: scf.for
// CHECK: %[[L_B:.*]] = afir.load %arg1
// CHECK: %[[L_A:.*]] = afir.load %arg0
// CHECK: %[[C_A:.*]] = afir.cast %[[L_A]]
// CHECK: %[[MAX_A:.*]] = afir.maximum %[[C_A]], %{{.*}}
// CHECK: %[[MIN_AB:.*]] = afir.minimum %[[MAX_A]], %[[L_B]]
// CHECK: afir.store %[[MIN_AB]]
// CHECK-NOT: scf.for

// 8. Invariant private load->exp chain hoists to parent loop; the chain head is not afir.cast.
// CHECK-LABEL: func.func private @invariant_unary_chain_hoisted_to_parent
// CHECK: scf.for
// CHECK: %[[LOAD_UN:.*]] = afir.load %arg0
// CHECK: %[[EXP_UN:.*]] = afir.exp %[[LOAD_UN]]
// CHECK: afir.ln %[[EXP_UN]]
// CHECK-NOT: scf.for

// 9. afir.ge consuming a streaming tile load and an invariant load is placed in the tile loop.
// CHECK-LABEL: func.func private @streaming_ge_consumes_tile_load
// CHECK: scf.for
// CHECK: scf.for
// CHECK: %[[GE_L0:.*]] = afir.load %arg0
// CHECK: %[[GE_L1:.*]] = afir.load %arg1
// CHECK: %[[GE:.*]] = afir.ge %[[GE_L0]], %[[GE_L1]]
// CHECK: afir.store %[[GE]]
// CHECK-NOT: scf.for

#desc0 = #afir.tensor_desc<role = <input>>
#desc1 = #afir.tensor_desc<role = <output>>
#desc2 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5], repeats = [<"1">, <"1">, <"1">, <"(24634 / (a0t_size))">, <"a0t_size">], strides = [<"0">, <"0">, <"24634">, <"a0t_size">, <"1">], vectorized_axis = [3, 5], vectorized_strides = [<"0">, <"1">], role = <compute>>
#desc3 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5], repeats = [<"1">, <"1">, <"1">, <"1">, <"1">], strides = [<"0">, <"0">, <"1">, <"0">, <"0">], vectorized_axis = [3, 5], vectorized_strides = [<"0">, <"0">], role = <compute>>
#desc4 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5], repeats = [<"1">, <"1">, <"1">, <"(24634 / (a0t_size))">, <"a0t_size">], strides = [<"0">, <"0">, <"24634">, <"a0t_size">, <"1">], vectorized_axis = [3, 5], vectorized_strides = [<"0">, <"1">], role = <output>>
#map = affine_map<(d0, d1, d2, d3, d4) -> ()>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>

module @tile_placement_coverage attributes {
  afir.cube_type = -1 : i64,
  afir.enable_group_parallel = false,
  afir.is_reduce_mem_reuse = false,
  afir.module_kind = "plan",
  afir.target = #afir.target<soc = "Ascend910_9362", aiv_num = 40, ub_size = 196608>,
  afplan.candidate = #afplan.candidate<subgraph = 0, plan = 2>,
  afplan.stages = #afplan.stages<template_counts = [1]>,
  autofuse.kernel_task_type = "KERNEL_TYPE_MIX_AIV_1_0"
} {
  func.func private @paired_tile_broadcast_pulled_into_loop(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3, 4>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0, 1>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %c2 = afir.tiling_param "a0t_size" : index
    %s0 = afir.symbolic_eval %c2 {expr = #afir.expr<"(24634 / (__arg0))">} : (index) -> index
    %a0 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%a0) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a1 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %b0 = afir.broadcast %l0 outs(%a1) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc3], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a2 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l1 = afir.load %arg1 outs(%a2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a3 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %b1 = afir.broadcast %l1 outs(%a3) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc3], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a4 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 4, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %m = afir.minimum %b0, %b1 outs(%a4) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    afir.store %m outs(%arg2) {
      afir.destination_descs = [#desc4], afir.operand_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @invariant_input_load_hoisted_to_parent(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %a0 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%a0) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a1 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %ln = afir.ln %l0 outs(%a1) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a2 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l1 = afir.load %arg1 outs(%a2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a3 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %b = afir.broadcast %l1 outs(%a3) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    afir.store %ln outs(%arg2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    afir.store %b outs(%arg2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @invariant_cast_chain_hoisted_to_parent(
      %arg0: memref<f16, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"2">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %c1 = afir.tiling_param "b3_size" : index
    %a0 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf16, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%a0) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f16, #afir.space<gm>>, memref<1x1x1x1x1xf16, #afir.space<ub>> -> memref<1x1x1x1x1xf16, #afir.space<ub>>
    %a1 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %tmp0 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %cast0 = afir.cast %l0 outs(%a1) tmp(%tmp0) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf16, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a2 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %ln = afir.ln %cast0 outs(%a2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    afir.store %ln outs(%arg1) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @pow_square_chain_after_mean_reduce(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3, 4, 5, 6, 7>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0, 1>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %c0 = afir.tiling_param "b0_size" : index
    %c1 = afir.tiling_param "b3_size" : index
    %c2 = afir.tiling_param "a0t_size" : index
    %s0 = afir.symbolic_eval %c2 {expr = #afir.expr<"(24634 / (__arg0))">} : (index) -> index
    %a0 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%a0) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a1 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %tmp0 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %pow0 = afir.pow %l0, %l0 outs(%a1) tmp(%tmp0) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a2 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %tmp1 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %cast0 = afir.cast %pow0 outs(%a2) tmp(%tmp1) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a_sep = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 4, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l_sep = afir.load %arg1 outs(%a_sep) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a_ln = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %ln_sep = afir.ln %l_sep outs(%a_ln) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a_in1 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 1, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l1 = afir.load %arg1 outs(%a_in1) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a_mean = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 6, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %tmp2 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %tmp3 = memref.alloc(%c0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %mean = afir.mean %l1 outs(%a_mean) scratch(%tmp2, %tmp3) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc2], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.scratch_roles = ["api_scratch", "round_result"],
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a_sub = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 7, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %tmp4 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %sub = afir.sub %cast0, %mean outs(%a_sub) tmp(%tmp4) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc3], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    afir.store %sub outs(%arg2) {
      afir.destination_descs = [#desc4], afir.operand_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    afir.store %ln_sep outs(%arg2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @matching_cache_exec_condition_streaming_sub(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0, 1>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %c1 = afir.tiling_param "b3_size" : index
    %c2 = afir.tiling_param "a0t_size" : index
    %s0 = afir.symbolic_eval %c2 {expr = #afir.expr<"(24634 / (__arg0))">} : (index) -> index
    %a0 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%a0) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a1 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l1 = afir.load %arg1 outs(%a1) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a2 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %tmp = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %sub = afir.sub %l0, %l1 outs(%a2) tmp(%tmp) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc3], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7, exec_condition = cache_block_split_fused_brc_axis>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    afir.store %sub outs(%arg2) {
      afir.destination_descs = [#desc4], afir.operand_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @sibling_loop_invariant_input_load(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3, 4, 5, 6>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0, 1, 2>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %c0 = afir.tiling_param "b0_size" : index
    %c1 = afir.tiling_param "b3_size" : index
    %c2 = afir.tiling_param "a0t_size" : index
    %s0 = afir.symbolic_eval %c2 {expr = #afir.expr<"(24634 / (__arg0))">} : (index) -> index
    %a_inv = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 4, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l_inv = afir.load %arg1 outs(%a_inv) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a_max_in = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 1, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l_max_in = afir.load %arg0 outs(%a_max_in) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a_max = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %t0 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %t1 = memref.alloc(%c0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %max = afir.max %l_max_in outs(%a_max) scratch(%t0, %t1) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc2], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.scratch_roles = ["api_scratch", "round_result"],
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a_ln = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 6, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %ln = afir.ln %max outs(%a_ln) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a_s = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 2, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l_s = afir.load %arg0 outs(%a_s) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a_sub = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %t2 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %sub = afir.sub %l_inv, %l_s outs(%a_sub) tmp(%t2) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc3, #desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    afir.store %sub outs(%arg2) {
      afir.destination_descs = [#desc4], afir.operand_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    afir.store %ln outs(%arg2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @sibling_loop_streaming_binary_chain(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3, 4, 5, 6>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0, 1>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %c1 = afir.tiling_param "b3_size" : index
    %c2 = afir.tiling_param "a0t_size" : index
    %s0 = afir.symbolic_eval %c2 {expr = #afir.expr<"(24634 / (__arg0))">} : (index) -> index
    %a_s = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l_s = afir.load %arg1 outs(%a_s) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a0 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%a0) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a1 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %t0 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %c0 = afir.cast %l0 outs(%a1) tmp(%t0) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a2 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 4, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %max0 = afir.maximum %c0, %l_s outs(%a2) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc3], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a_ln = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %ln = afir.ln %l_s outs(%a_ln) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a_b = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, reuse_id = 1, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l_b = afir.load %arg1 outs(%a_b) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a_min = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 6, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %min0 = afir.minimum %max0, %l_b outs(%a_min) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    afir.store %min0 outs(%arg2) {
      afir.destination_descs = [#desc4], afir.operand_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    afir.store %ln outs(%arg2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @invariant_unary_chain_hoisted_to_parent(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %a0 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%a0) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a1 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %exp0 = afir.exp %l0 outs(%a1) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a2 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %ln = afir.ln %exp0 outs(%a2) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    afir.store %ln outs(%arg1) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }

  func.func private @streaming_ge_consumes_tile_load(
      %arg0: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<ui8, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"1">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>})
      attributes {
        afir.arg_descs = [#desc0, #desc0, #desc1],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"24634">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((24634 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0, 1>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %c1 = afir.tiling_param "b3_size" : index
    %c2 = afir.tiling_param "a0t_size" : index
    %s0 = afir.symbolic_eval %c2 {expr = #afir.expr<"(24634 / (__arg0))">} : (index) -> index
    %a0 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %l0 = afir.load %arg0 outs(%a0) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %a1 = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %l1 = afir.load %arg1 outs(%a1) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %a2 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xui8, #afir.space<ub>>
    %tmp = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %mask = afir.ge %l0, %l1 outs(%a2) tmp(%tmp) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc3], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>), memref<1x1x1x?x?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xui8, #afir.space<ub>>
    afir.store %mask outs(%arg2) {
      afir.destination_descs = [#desc4], afir.operand_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xui8, #afir.space<ub>>, memref<ui8, #afir.space<gm>>
    return
  }
}
