// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt --afir-kernel-body-signature --afir-loop-generate %s | FileCheck %s
// RUN: sed 's|// SIBLING-IR: ||' %s | af-opt --afir-kernel-body-signature --afir-loop-generate | FileCheck %s --check-prefix=SIBLING
// RUN: sed 's|// BARRIER-IR: ||' %s | not af-opt --afir-kernel-body-signature --afir-loop-generate 2>&1 | FileCheck %s --check-prefix=BARRIER --implicit-check-not=error:
// RUN: sed 's|// NESTED-IR: ||' %s | not af-opt --afir-kernel-body-signature --afir-loop-generate 2>&1 | FileCheck %s --check-prefix=NESTED --implicit-check-not=error:
// RUN: sed -e 's|// SIBLING-IR: ||' -e 's/afir.sub %4, %2/afir.sub %4, %outer/' %s | not af-opt --afir-kernel-body-signature --afir-loop-generate 2>&1 | FileCheck %s --check-prefix=OUTER --implicit-check-not=error:

// A tile input may be recomputed after a completed reduction even when an
// intervening store separates the reduce and the private input chain.
// CHECK-LABEL: func.func private @completed_reduction_tile_input
// CHECK: scf.for
// CHECK: afir.mean {{%[^ ]+}} outs(%[[MEAN:[^ )]+]])
// CHECK-NEXT: afir.store {{.*}} outs(%arg1)
// CHECK-NEXT: } {{.*}}axis = 4, role = loop
// CHECK-NEXT: scf.for
// CHECK: %[[LOAD:.*]] = afir.load %arg0
// CHECK-NEXT: %[[CAST:.*]] = afir.cast %[[LOAD]]
// CHECK-NEXT: %[[SUB:.*]] = afir.sub %[[CAST]], %[[MEAN]]
// CHECK-NEXT: afir.store %[[SUB]] outs(%arg2)
// CHECK-NEXT: } {{.*}}axis = 4, role = loop
// CHECK-NOT: scf.for
// SIBLING-LABEL: func.func private @completed_reduction_tile_input
// SIBLING: scf.for
// SIBLING: afir.mean {{%[^ ]+}} outs(%[[MEAN:[^ )]+]])
// SIBLING: } {{.*}}axis = 4, role = loop
// SIBLING-NEXT: afir.abs %[[MEAN]]
// SIBLING-NEXT: scf.for
// SIBLING: afir.load %arg0
// SIBLING: %[[LOAD:.*]] = afir.load %arg0
// SIBLING-NEXT: %[[CAST:.*]] = afir.cast %[[LOAD]]
// SIBLING-NEXT: %[[SUB:.*]] = afir.sub %[[CAST]], %[[MEAN]]
// SIBLING-NEXT: afir.store %[[SUB]] outs(%arg2)
// An explicit barrier between the reduce and the private chain blocks the split.
// BARRIER: error: InvalidSchedule: 'afir.cast' result escapes its schedule scope
// A nested loop between the reduce and the private chain blocks the split.
// NESTED: error: InvalidSchedule: 'afir.cast' result escapes its schedule scope
// In the sibling case an invariant outer operand alone cannot trigger reduction placement.
// OUTER: error: InvalidSchedule: 'afir.cast' result escapes its schedule scope

#input_f16 = #afir.tensor_desc<role = <input>>
#output_f32 = #afir.tensor_desc<role = <output>>
#tile_f16 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"(8 / (a0t_size))">, <"a0t_size">],strides = [<"0">, <"0">, <"8">, <"a0t_size">, <"1">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"1">],role = <compute>>
#tile_f32 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"(8 / (a0t_size))">, <"a0t_size">],strides = [<"0">, <"0">, <"8">, <"a0t_size">, <"1">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"1">],role = <compute>>
#scalar_f32 = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"1">, <"1">],strides = [<"0">, <"0">, <"1">, <"0">, <"0">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"0">],role = <compute>>
#tile_f32_out = #afir.tensor_desc<axis = [6, 7, 3, 4, 5],repeats = [<"1">, <"1">, <"1">, <"(8 / (a0t_size))">, <"a0t_size">],strides = [<"0">, <"0">, <"8">, <"a0t_size">, <"1">],vectorized_axis = [3, 5],vectorized_strides = [<"0">, <"1">],role = <output>>
#map = affine_map<(d0, d1, d2, d3, d4) -> ()>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>

module @completed_reduction_tile_input attributes {
  afir.cube_type = -1 : i64,
  afir.enable_group_parallel = false,
  afir.is_reduce_mem_reuse = false,
  afir.module_kind = "plan",
  afir.target = #afir.target<soc = "Ascend910_9362", aiv_num = 40, ub_size = 196608>
} {
  func.func private @completed_reduction_tile_input(
      %arg0: memref<f16, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"2">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>},
      %arg1: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = output, index = 1>},
      %arg2: memref<f32, #afir.space<gm>> {afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"4">, life_time_axis_id = -1>, afir.kernel_arg = #afir.kernel_arg<role = output, index = 2>})
      attributes {
        afir.arg_descs = [#input_f16, #output_f32, #output_f32],
        afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [<id = 0, name = "axis_1d", axis_type = Original, size = <"1">, align = <"-1">>, <id = 1, name = "a0", axis_type = Original, size = <"8">, align = <"-1">>, <id = 2, name = "axis_1dT", axis_type = TileOuter, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 3>, <id = 3, name = "axis_1dt", axis_type = TileInner, size = <"1">, align = <"1">, from = [0], split_pair_other_id = 2>, <id = 4, name = "a0T", axis_type = TileOuter, size = <"Ceiling((8 / (a0t_size)))">, align = <"1">, from = [1], split_pair_other_id = 5>, <id = 5, name = "a0t", axis_type = TileInner, size = <"a0t_size">, align = <"1">, from = [1], split_pair_other_id = 4>, <id = 6, name = "axis_1dTB", axis_type = BlockOuter, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 7>, <id = 7, name = "axis_1dTb", axis_type = BlockInner, size = <"1">, align = <"1">, from = [2], split_pair_other_id = 6>], type = Compute, size_var = [<"a0t_size">]>,
        afir.buffer_ids = array<i64: 0, 1, 2, 3, 4, 5, 6>,
        afir.double_buffer = false,
        afir.function_role = #afir.function_role<kernel_body>,
        afir.queue_ids = array<i64: 0, 1, 2, 3, 4>,
        afir.workspace_size = #afir.expr<"0">,
        afplan.variant = #afplan.variant<stage = 0, template = 0>
      } {
    %c0 = afir.tiling_param "b0_size" : index
    %a0t = afir.tiling_param "a0t_size" : index
    %tiles = afir.symbolic_eval %a0t {expr = #afir.expr<"(8 / (__arg0))">} : (index) -> index
    %alloc0 = memref.alloc(%tiles, %a0t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf16, #afir.space<ub>>
    %0 = afir.load %arg0 outs(%alloc0) {
      afir.destination_descs = [#tile_f16], afir.operand_descs = [#input_f16], afir.result_descs = [#tile_f16],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]
    } : memref<f16, #afir.space<gm>>, memref<1x1x1x?x?xf16, #afir.space<ub>> -> memref<1x1x1x?x?xf16, #afir.space<ub>>
    %alloc1 = memref.alloc(%tiles, %a0t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 1, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %tmp0 = memref.alloc(%c0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %1 = afir.cast %0 outs(%alloc1) tmp(%tmp0) {
      afir.destination_descs = [#tile_f32], afir.operand_descs = [#tile_f16], afir.result_descs = [#tile_f32],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : memref<1x1x1x?x?xf16, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc_mean = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    %scratch0 = memref.alloc(%c0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %scratch1 = memref.alloc(%c0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 4, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %2 = afir.mean %1 outs(%alloc_mean) scratch(%scratch0, %scratch1) {
      afir.destination_descs = [#scalar_f32], afir.operand_descs = [#tile_f32], afir.result_descs = [#scalar_f32],
      afir.reduction_domain = #afir.reduction_domain<axes = [1], sizes = [<"8">]>,
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.scratch_roles = ["api_scratch", "round_result"],
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>, scratch(memref<?xui8, #afir.space<ub>>, memref<?xui8, #afir.space<ub>>) -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    afir.store %1 outs(%arg1) {
      afir.destination_descs = [#tile_f32_out], afir.operand_descs = [#tile_f32],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    // BARRIER-IR: afir.pipe_barrier vector
    // NESTED-IR: %nested_queue = memref.alloc(%tiles, %a0t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 4, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf16, #afir.space<ub>>
    // NESTED-IR: %nested_tile = afir.load %arg0 outs(%nested_queue) {afir.destination_descs = [#tile_f16], afir.operand_descs = [#input_f16], afir.result_descs = [#tile_f16],
    // NESTED-IR:   afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 3>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]}
    // NESTED-IR:   : memref<f16, #afir.space<gm>>, memref<1x1x1x?x?xf16, #afir.space<ub>> -> memref<1x1x1x?x?xf16, #afir.space<ub>>
    %alloc2 = memref.alloc(%tiles, %a0t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 2, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf16, #afir.space<ub>>
    %3 = afir.load %arg0 outs(%alloc2) {
      afir.destination_descs = [#tile_f16], afir.operand_descs = [#input_f16], afir.result_descs = [#tile_f16],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]
    } : memref<f16, #afir.space<gm>>, memref<1x1x1x?x?xf16, #afir.space<ub>> -> memref<1x1x1x?x?xf16, #afir.space<ub>>
    %alloc3 = memref.alloc(%tiles, %a0t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 3, slot_count = 1, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %tmp1 = memref.alloc(%c0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    %4 = afir.cast %3 outs(%alloc3) tmp(%tmp1) {
      afir.destination_descs = [#tile_f32], afir.operand_descs = [#tile_f16], afir.result_descs = [#tile_f32],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : memref<1x1x1x?x?xf16, #afir.space<ub>>, memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    %alloc4 = memref.alloc(%tiles, %a0t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf32, #afir.space<ub>>
    %tmp2 = memref.alloc(%c0) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_from_resource = true, alignment_bytes = 32, life_time_axis_id = -1>} : memref<?xui8, #afir.space<ub>>
    // An outer op finishes the mean loop before a separate tile loop opens.
    // SIBLING-IR: %outer_alloc = memref.alloc() {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 6, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x1x1xf32, #afir.space<ub>>
    // SIBLING-IR: %outer = afir.abs %2 outs(%outer_alloc) {afir.destination_descs = [#scalar_f32], afir.operand_descs = [#scalar_f32], afir.result_descs = [#scalar_f32],
    // SIBLING-IR:   afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">]}
    // SIBLING-IR:   : memref<1x1x1x1x1xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>> -> memref<1x1x1x1x1xf32, #afir.space<ub>>
    // SIBLING-IR: %extra_queue = memref.alloc(%tiles, %a0t) {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 4, slot_count = 2, queue_depth = 2, size_from_resource = true, life_time_axis_id = -1>} : memref<1x1x1x?x?xf16, #afir.space<ub>>
    // SIBLING-IR: %extra_tile = afir.load %arg0 outs(%extra_queue) {afir.destination_descs = [#tile_f16], afir.operand_descs = [#input_f16], afir.result_descs = [#tile_f16],
    // SIBLING-IR:   afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>, afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map, #map1]}
    // SIBLING-IR:   : memref<f16, #afir.space<gm>>, memref<1x1x1x?x?xf16, #afir.space<ub>> -> memref<1x1x1x?x?xf16, #afir.space<ub>>
    %5 = afir.sub %4, %2 outs(%alloc4) tmp(%tmp2) {
      afir.destination_descs = [#tile_f32], afir.operand_descs = [#tile_f32, #scalar_f32], afir.result_descs = [#tile_f32],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 7>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">]
    } : (memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<1x1x1x1x1xf32, #afir.space<ub>>), memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<?xui8, #afir.space<ub>> -> memref<1x1x1x?x?xf32, #afir.space<ub>>
    afir.store %5 outs(%arg2) {
      afir.destination_descs = [#tile_f32_out], afir.operand_descs = [#tile_f32],
      afir.sched = #afir.sched<axis = [6, 7, 4, 3, 5], loop_axis = 4>,
      afir.symbolic_shape = [#afir.expr<"1">, #afir.expr<"1">, #afir.expr<"1">, #afir.expr<"(8 / (a0t_size))">, #afir.expr<"a0t_size">], indexing_maps = [#map1, #map]
    } : memref<1x1x1x?x?xf32, #afir.space<ub>>, memref<f32, #afir.space<gm>>
    return
  }
}
