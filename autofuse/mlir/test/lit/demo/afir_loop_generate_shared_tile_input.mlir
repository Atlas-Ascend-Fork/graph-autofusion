// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt --afir-kernel-body-signature --afir-loop-generate %s | FileCheck %s
// RUN: sed 's/buffer_id = 5, size_from_resource = true/buffer_id = 1, size_from_resource = true/' %s | not af-opt --afir-kernel-body-signature --afir-loop-generate 2>&1 | FileCheck %s --check-prefix=CONFLICT
// RUN: sed 's/buffer_id = 6, size_from_resource = true/buffer_id = 1, size_from_resource = true/' %s | not af-opt --afir-kernel-body-signature --afir-loop-generate 2>&1 | FileCheck %s --check-prefix=CONFLICT

// Pull the shared producer into its users' tile loop after the outer load.
// A preceding cast can reuse its temporary buffer, while the non-queue
// destination must remain live across the first user. Sharing the buffer with
// a preceding cast destination also blocks migration.
// CHECK-LABEL: func.func private @shared_tile_input
// CHECK: afir.load %arg1
// CHECK: scf.for
// CHECK: afir.cast
// CHECK: %[[LOAD:.*]] = afir.load %arg0
// CHECK-NEXT: %[[CAST:.*]] = afir.cast %[[LOAD]]
// CHECK-NEXT: %[[ABS:.*]] = afir.abs %[[CAST]]
// CHECK-NEXT: %[[MASK:.*]] = afir.ge %[[CAST]], %[[ABS]]
// CHECK-NEXT: afir.store %[[MASK]]
// CHECK-NOT: scf.for
// CONFLICT: error: InvalidSchedule: 'afir.cast' result escapes its schedule scope

#desc0 = #afir.tensor_desc<role = <input>>
#desc1 = #afir.tensor_desc<role = <output>>
#desc2 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"(24634 / (a0t_size))">, <"a0t_size">],strides = [<"0">, <"0">, <"24634">, <"a0t_size">, <"1">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"1">],role = <compute>>
#desc3 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"1">, <"1">],strides = [<"0">, <"0">, <"1">, <"0">, <"0">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"0">],role = <compute>>
#desc4 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"(24634 / (a0t_size))">, <"a0t_size">],strides = [<"0">, <"0">, <"24634">, <"a0t_size">, <"1">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"1">],role = <output>>
#map = affine_map<(d0, d1, d2, d3, d4) -> ()>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>
module @shared_tile_input attributes {
  afir.cube_type = -1 : i64,
  afir.enable_group_parallel = false,
  afir.is_reduce_mem_reuse = false,
  afir.module_kind = "plan",
  afir.target = #afir.target<soc = "Ascend910_9362", aiv_num = 40, ub_size = 196608>,
  afplan.candidate = #afplan.candidate<subgraph = 0, plan = 2>,
  afplan.stages = #afplan.stages<template_counts = [1]>,
  autofuse.kernel_task_type = "KERNEL_TYPE_MIX_AIV_1_0"
} {
  func.func private @shared_tile_input(
      %arg0: memref<f16, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"2">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>,
          afir.kernel_arg = #afir.kernel_arg<role = input, index = 1>},
      %arg2: memref<ui8, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"1">, life_time_axis_id = -1>,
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
    %c1 = afir.tiling_param "b3_size" : index
    %c2 = afir.tiling_param "a0t_size" : index
    %s0 = afir.symbolic_eval %c2 {expr = #afir.expr<"(24634 / (__arg0))">} : (index) -> index
    %alloc0 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf16, #afir.space<ub>>
    %0 = afir.load %arg0 outs(%alloc0) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc0], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map, #map1]
    } : memref<f16, #afir.space<gm>>, memref<1x1x1x?x?xf16, #afir.space<ub>> -> memref<1x1x1x?x?xf16, #afir.space<ub>>
    %alloc1 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %tmp0 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %1 = afir.cast %0 outs(%alloc1) tmp(%tmp0) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : memref<1x1x1x?x?xf16, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_scalar = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %2 = afir.load %arg1 outs(%alloc_scalar) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc0], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">],
      indexing_maps = [#map, #map1]
    } : memref<f32, #afir.space<gm>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    %prefix_dest = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 6, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf16, #afir.space<ub>>
    %prefix_tmp = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %prefix = afir.cast %2 outs(%prefix_dest) tmp(%prefix_tmp) {
      afir.destination_descs = [#desc3], afir.operand_descs = [#desc3], afir.result_descs = [#desc3],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf16, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x1x1xf16, #afir.space<ub>>
    %abs_dest = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %abs = afir.abs %1 outs(%abs_dest) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc2 = memref.alloc(%s0, %c2) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 4, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xui8, #afir.space<ub>>
    %tmp1 = memref.alloc(%c1) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %3 = afir.ge %1, %abs outs(%alloc2) tmp(%tmp1) {
      afir.destination_descs = [#desc2], afir.operand_descs = [#desc2, #desc2], afir.result_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>), memref<1x1x1x?x?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xui8, #afir.space<ub>>
    afir.store %3 outs(%arg2) {
      afir.destination_descs = [#desc4], afir.operand_descs = [#desc2],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(24634 / (a0t_size))">, #afir.expr<"a0t_size">],
      indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xui8, #afir.space<ub>>, memref<ui8, #afir.space<gm>>
    return
  }
}
