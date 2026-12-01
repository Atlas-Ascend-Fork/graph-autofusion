// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


// RUN: af-opt --afir-select-implementation --convert-afir-to-ascendc --target=Ascend910B1 %s | FileCheck %s
// RUN: sed 's/, afir.sched = #schedule//' %s | not af-opt --afir-select-implementation --target=Ascend910B1 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNSCHEDULED
// RUN: sed 's/, exec_condition = cache_block_split_fused_brc_axis//' %s \
// RUN:   | not af-opt --afir-select-implementation --convert-afir-to-ascendc --target=Ascend910B1 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNCACHED

// F7200: the row is reused across the outer schedule axis. Its logical
// stride comes from the input view, while the loaded UB row has unit stride.
#row = #afir.tensor_desc<axis = [0, 1], repeats = [<"1">, <"32">],
    strides = [<"0">, <"2">], vectorized_axis = [1], vectorized_strides = [<"1">], role = <compute>>
#tile = #afir.tensor_desc<axis = [0, 1], repeats = [<"8">, <"32">],
    strides = [<"32">, <"1">], vectorized_axis = [1], vectorized_strides = [<"1">], role = <compute>>
#schedule = #afir.sched<axis = [0, 1], loop_axis = 0>

// CHECK-LABEL: func.func @sub_outer_broadcast
// CHECK: %[[LHS:.*]] = ascendc.local_tensor.subindex %arg0
// CHECK: %[[RHS:.*]] = ascendc.local_tensor.subindex %arg1
// CHECK: %[[DST:.*]] = ascendc.local_tensor.subindex %arg2
// CHECK: %[[COUNT:.*]] = arith.constant 32 : index
// CHECK: ascendc.sub_l2 %[[DST]], %[[LHS]], %[[RHS]], %[[COUNT]]
// CHECK-NOT: afir.sub
// UNSCHEDULED: error: 'afir.sub' op has no supported Ascend implementation
func.func @sub_outer_broadcast(%full: !ascendc.local_tensor<8x32xi32>, %row: !ascendc.local_tensor<1x32xi32>,
                              %dst: !ascendc.local_tensor<8x32xi32>, %tmp: !ascendc.local_tensor<32xui8>) {
  %result = afir.sub %full, %row outs(%dst) tmp(%tmp) {
    afir.operand_descs = [#tile, #row], afir.destination_descs = [#tile],
    afir.result_descs = [#tile], afir.sched = #schedule
  } : (!ascendc.local_tensor<8x32xi32>, !ascendc.local_tensor<1x32xi32>),
      !ascendc.local_tensor<8x32xi32>, !ascendc.local_tensor<32xui8> -> !ascendc.local_tensor<8x32xi32>
  return
}

// A cached broadcast outside the row split loop fills the full UB tile.
// The row tail binding exists only where the split loop executes.
#cached_src = #afir.tensor_desc<axis = [0, 1, 2, 3], repeats = [<"4">, <"1">, <"1">, <"32">],
    strides = [<"32">, <"0">, <"0">, <"1">], vectorized_axis = [2, 3],
    vectorized_strides = [<"0">, <"1">], role = <compute>>
#cached_dst = #afir.tensor_desc<axis = [0, 1, 2, 3], repeats = [<"4">, <"2">, <"rt_size">, <"32">],
    strides = [<"256">, <"128">, <"32">, <"1">], vectorized_axis = [2, 3],
    vectorized_strides = [<"32">, <"1">], role = <compute>>

// CHECK-LABEL: func.func @cached_broadcast_outside_split
// CHECK: %[[TILING_ROWS:.*]] = emitasc.member %arg4 "rt_size"
// CHECK: %[[ROWS:.*]] = arith.index_cast %[[TILING_ROWS]]
// CHECK: %[[WIDTH:.*]] = arith.constant 32 : index
// CHECK: ascendc.broadcast_dim3 %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %[[WIDTH]], %{{[^,]+}}, %[[ROWS]], %[[WIDTH]]
// CHECK-NOT: afir.broadcast
// UNCACHED: error: failed to legalize operation 'afir.broadcast'
func.func @cached_broadcast_outside_split(
    %src: !ascendc.local_tensor<?xf32>, %dst: !ascendc.local_tensor<?xf32>, %tmp: !ascendc.local_tensor<?xui8>,
    %workspace: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>},
    %tiling: !emitasc.py_struct<"TilingData", [i64], ["rt_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}
) attributes {
  afir.asc_graph = #afir.asc_graph<tiling_key = 0,
    axes = [<id = 0, name = "batch", axis_type = Original, size = <"4">>,
            <id = 1, name = "rt_outer", axis_type = TileOuter, size = <"2">, from = [4], split_pair_other_id = 2>,
            <id = 2, name = "rt_inner", axis_type = TileInner, size = <"rt_size">, from = [4], split_pair_other_id = 1>,
            <id = 3, name = "width", axis_type = Original, size = <"32">>,
            <id = 4, name = "rows", axis_type = Original, size = <"7">>],
    type = Compute>
} {
  %result = afir.broadcast %src outs(%dst) tmp(%tmp) {
    afir.operand_descs = [#cached_src], afir.destination_descs = [#cached_dst], afir.result_descs = [#cached_dst],
    afir.sched = #afir.sched<axis = [0, 2, 3], loop_axis = 0, exec_condition = cache_block_split_fused_brc_axis>
  } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xui8>
       -> !ascendc.local_tensor<?xf32>
  return
}
