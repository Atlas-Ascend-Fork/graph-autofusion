// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Multi-axis RA must prove contiguous rows; outer tails are safe, inner tails are not.
// RUN: not af-opt --afir-to-ascendc-pipeline --target=Ascend910B1 --split-input-file %s 2>&1 | FileCheck %s
// CHECK: ascendc.reduce_sum_2d_l2
// CHECK: ascendc.reduce_sum_2d_l2
// CHECK: error: 'afir.mean' op has no supported Ascend implementation
// CHECK: error: 'afir.mean' op has no supported Ascend implementation
// CHECK: ascendc.reduce_sum_2d_l2
// CHECK: error: 'afir.mean' op has no supported Ascend implementation

module {
func.func private @ra_full(
 %src: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_bytes_expr = <"192">, life_time_axis_id = -1>},
 %dst: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_bytes_expr = <"32">, life_time_axis_id = -1>},
 %tmp: !ascendc.local_tensor<?xui8> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_bytes_expr = <"2048">, life_time_axis_id = -1>},
 %workspace: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>},
 %tiling: !emitasc.py_struct<"TilingData", [i64], ["t_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}) attributes {
 afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [
 <id = 0, name = "r0", axis_type = Original, size = <"2">, align = <"1">>,
 <id = 1, name = "r1", axis_type = Original, size = <"3">, align = <"1">>,
 <id = 2, name = "a", axis_type = Original, size = <"5">, align = <"1">>,
 <id = 3, name = "outer", axis_type = Original, size = <"1">, align = <"1">>
 ], type = Compute, size_var = [<"t_size">]>
} {
 %nominal = afir.tiling_param "t_size" : index

 %result = afir.mean %src outs(%dst) scratch(%tmp) {afir.scratch_roles = ["api_scratch"],
 afir.reduction_domain = #afir.reduction_domain<axes = [0, 1], sizes = [<"2">, <"3">]>,
 afir.operand_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"2">, <"3">, <"5">], strides = [<"0">, <"24">, <"8">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"24">, <"8">, <"1">], role = <compute>>],
 afir.destination_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"1">, <"1">, <"5">], strides = [<"0">, <"0">, <"0">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"0">, <"0">, <"1">], role = <compute>>],
 afir.result_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"1">, <"1">, <"5">], strides = [<"0">, <"0">, <"0">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"0">, <"0">, <"1">], role = <compute>>],
 afir.sched = #afir.sched<axis = [3, 0, 1, 2], loop_axis = 3>
 } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, scratch(!ascendc.local_tensor<?xui8>) -> !ascendc.local_tensor<?xf32>
 return
}
}

// -----

module {
func.func private @ra_outer_tail(
 %src: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_bytes_expr = <"192">, life_time_axis_id = -1>},
 %dst: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_bytes_expr = <"32">, life_time_axis_id = -1>},
 %tmp: !ascendc.local_tensor<?xui8> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_bytes_expr = <"2048">, life_time_axis_id = -1>},
 %workspace: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>},
 %tiling: !emitasc.py_struct<"TilingData", [i64], ["t_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}) attributes {
 afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [
 <id = 0, name = "r0", axis_type = Original, size = <"t_size">, align = <"1">>,
 <id = 1, name = "r1", axis_type = Original, size = <"3">, align = <"1">>,
 <id = 2, name = "a", axis_type = Original, size = <"5">, align = <"1">>,
 <id = 3, name = "outer", axis_type = Original, size = <"1">, align = <"1">>
 ], type = Compute, size_var = [<"t_size">]>
} {
 %nominal = afir.tiling_param "t_size" : index
 %actual = "arith.constant"() {value = 1 : index, afir.axis_binding = #afir.axis_binding<axis = 0, role = actual_size>} : () -> index
 %result = afir.mean %src outs(%dst) scratch(%tmp) {afir.scratch_roles = ["api_scratch"],
 afir.reduction_domain = #afir.reduction_domain<axes = [0, 1], sizes = [<"t_size">, <"3">]>,
 afir.operand_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"t_size">, <"3">, <"5">], strides = [<"0">, <"24">, <"8">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"24">, <"8">, <"1">], role = <compute>>],
 afir.destination_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"1">, <"1">, <"5">], strides = [<"0">, <"0">, <"0">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"0">, <"0">, <"1">], role = <compute>>],
 afir.result_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"1">, <"1">, <"5">], strides = [<"0">, <"0">, <"0">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"0">, <"0">, <"1">], role = <compute>>],
 afir.sched = #afir.sched<axis = [3, 0, 1, 2], loop_axis = 3>
 } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, scratch(!ascendc.local_tensor<?xui8>) -> !ascendc.local_tensor<?xf32>
 return
}
}

// -----

module {
func.func private @ra_inner_tail(
 %src: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_bytes_expr = <"192">, life_time_axis_id = -1>},
 %dst: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_bytes_expr = <"32">, life_time_axis_id = -1>},
 %tmp: !ascendc.local_tensor<?xui8> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_bytes_expr = <"2048">, life_time_axis_id = -1>},
 %workspace: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>},
 %tiling: !emitasc.py_struct<"TilingData", [i64], ["t_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}) attributes {
 afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [
 <id = 0, name = "r0", axis_type = Original, size = <"2">, align = <"1">>,
 <id = 1, name = "r1", axis_type = Original, size = <"t_size">, align = <"1">>,
 <id = 2, name = "a", axis_type = Original, size = <"5">, align = <"1">>,
 <id = 3, name = "outer", axis_type = Original, size = <"1">, align = <"1">>
 ], type = Compute, size_var = [<"t_size">]>
} {
 %nominal = afir.tiling_param "t_size" : index
 %actual = "arith.constant"() {value = 1 : index, afir.axis_binding = #afir.axis_binding<axis = 1, role = actual_size>} : () -> index
 %result = afir.mean %src outs(%dst) scratch(%tmp) {afir.scratch_roles = ["api_scratch"],
 afir.reduction_domain = #afir.reduction_domain<axes = [0, 1], sizes = [<"2">, <"t_size">]>,
 afir.operand_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"2">, <"t_size">, <"5">], strides = [<"0">, <"(8 * t_size)">, <"8">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"(8 * t_size)">, <"8">, <"1">], role = <compute>>],
 afir.destination_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"1">, <"1">, <"5">], strides = [<"0">, <"0">, <"0">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"0">, <"0">, <"1">], role = <compute>>],
 afir.result_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"1">, <"1">, <"5">], strides = [<"0">, <"0">, <"0">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"0">, <"0">, <"1">], role = <compute>>],
 afir.sched = #afir.sched<axis = [3, 0, 1, 2], loop_axis = 3>
 } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, scratch(!ascendc.local_tensor<?xui8>) -> !ascendc.local_tensor<?xf32>
 return
}
}

// -----

module {
func.func private @ra_bad_stride(
 %src: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_bytes_expr = <"192">, life_time_axis_id = -1>},
 %dst: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_bytes_expr = <"32">, life_time_axis_id = -1>},
 %tmp: !ascendc.local_tensor<?xui8> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_bytes_expr = <"2048">, life_time_axis_id = -1>},
 %workspace: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>},
 %tiling: !emitasc.py_struct<"TilingData", [i64], ["t_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}) attributes {
 afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [
 <id = 0, name = "r0", axis_type = Original, size = <"2">, align = <"1">>,
 <id = 1, name = "r1", axis_type = Original, size = <"3">, align = <"1">>,
 <id = 2, name = "a", axis_type = Original, size = <"5">, align = <"1">>,
 <id = 3, name = "outer", axis_type = Original, size = <"1">, align = <"1">>
 ], type = Compute, size_var = [<"t_size">]>
} {
 %nominal = afir.tiling_param "t_size" : index

 %result = afir.mean %src outs(%dst) scratch(%tmp) {afir.scratch_roles = ["api_scratch"],
 afir.reduction_domain = #afir.reduction_domain<axes = [0, 1], sizes = [<"2">, <"3">]>,
 afir.operand_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"2">, <"3">, <"5">], strides = [<"0">, <"16">, <"8">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"16">, <"8">, <"1">], role = <compute>>],
 afir.destination_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"1">, <"1">, <"5">], strides = [<"0">, <"0">, <"0">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"0">, <"0">, <"1">], role = <compute>>],
 afir.result_descs = [#afir.tensor_desc<axis = [3, 0, 1, 2], repeats = [<"1">, <"1">, <"1">, <"5">], strides = [<"0">, <"0">, <"0">, <"1">], vectorized_axis = [0, 1, 2], vectorized_strides = [<"0">, <"0">, <"1">], role = <compute>>],
 afir.sched = #afir.sched<axis = [3, 0, 1, 2], loop_axis = 3>
 } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, scratch(!ascendc.local_tensor<?xui8>) -> !ascendc.local_tensor<?xf32>
 return
}
}

// -----

module {
func.func private @ra_padded_kept_axes(
 %src: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_bytes_expr = <"384">, life_time_axis_id = -1>},
 %dst: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_bytes_expr = <"64">, life_time_axis_id = -1>},
 %tmp: !ascendc.local_tensor<?xui8> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_bytes_expr = <"2048">, life_time_axis_id = -1>},
 %workspace: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>},
 %tiling: !emitasc.py_struct<"TilingData", [i64], ["t_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}) attributes {
 afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [
 <id = 0, name = "r0", axis_type = Original, size = <"2">, align = <"1">>,
 <id = 1, name = "r1", axis_type = Original, size = <"3">, align = <"1">>,
 <id = 2, name = "a", axis_type = Original, size = <"5">, align = <"1">>,
 <id = 3, name = "outer", axis_type = Original, size = <"1">, align = <"1">>,
 <id = 4, name = "a_outer", axis_type = Original, size = <"2">, align = <"1">>
 ], type = Compute, size_var = [<"t_size">]>
} {
 %nominal = afir.tiling_param "t_size" : index

 %result = afir.mean %src outs(%dst) scratch(%tmp) {afir.scratch_roles = ["api_scratch"],
 afir.reduction_domain = #afir.reduction_domain<axes = [0, 1], sizes = [<"2">, <"3">]>,
 afir.operand_descs = [#afir.tensor_desc<axis = [3, 0, 1, 4, 2], repeats = [<"1">, <"2">, <"3">, <"2">, <"5">], strides = [<"0">, <"48">, <"16">, <"8">, <"1">], vectorized_axis = [0, 1, 4, 2], vectorized_strides = [<"48">, <"16">, <"8">, <"1">], role = <compute>>],
 afir.destination_descs = [#afir.tensor_desc<axis = [3, 0, 1, 4, 2], repeats = [<"1">, <"1">, <"1">, <"2">, <"5">], strides = [<"0">, <"0">, <"0">, <"8">, <"1">], vectorized_axis = [0, 1, 4, 2], vectorized_strides = [<"0">, <"0">, <"8">, <"1">], role = <compute>>],
 afir.result_descs = [#afir.tensor_desc<axis = [3, 0, 1, 4, 2], repeats = [<"1">, <"1">, <"1">, <"2">, <"5">], strides = [<"0">, <"0">, <"0">, <"8">, <"1">], vectorized_axis = [0, 1, 4, 2], vectorized_strides = [<"0">, <"0">, <"8">, <"1">], role = <compute>>],
 afir.sched = #afir.sched<axis = [3, 0, 1, 4, 2], loop_axis = 3>
 } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, scratch(!ascendc.local_tensor<?xui8>) -> !ascendc.local_tensor<?xf32>
 return
}
}


// -----

module {
func.func private @ra_wrong_kept_stride(
 %src: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, size_bytes_expr = <"384">, life_time_axis_id = -1>},
 %dst: !ascendc.local_tensor<?xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_bytes_expr = <"64">, life_time_axis_id = -1>},
 %tmp: !ascendc.local_tensor<?xui8> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 2, size_bytes_expr = <"2048">, life_time_axis_id = -1>},
 %workspace: memref<ui8, 22 : i32> {afir.kernel_arg = #afir.kernel_arg<role = workspace>},
 %tiling: !emitasc.py_struct<"TilingData", [i64], ["t_size"]> {afir.kernel_arg = #afir.kernel_arg<role = tiling>}) attributes {
 afir.asc_graph = #afir.asc_graph<tiling_key = 0, axes = [
 <id = 0, name = "r0", axis_type = Original, size = <"2">, align = <"1">>,
 <id = 1, name = "r1", axis_type = Original, size = <"3">, align = <"1">>,
 <id = 2, name = "a", axis_type = Original, size = <"5">, align = <"1">>,
 <id = 3, name = "outer", axis_type = Original, size = <"1">, align = <"1">>,
 <id = 4, name = "a_outer", axis_type = Original, size = <"2">, align = <"1">>
 ], type = Compute, size_var = [<"t_size">]>
} {
 %nominal = afir.tiling_param "t_size" : index

 %result = afir.mean %src outs(%dst) scratch(%tmp) {afir.scratch_roles = ["api_scratch"],
 afir.reduction_domain = #afir.reduction_domain<axes = [0, 1], sizes = [<"2">, <"3">]>,
 afir.operand_descs = [#afir.tensor_desc<axis = [3, 0, 1, 4, 2], repeats = [<"1">, <"2">, <"3">, <"2">, <"5">], strides = [<"0">, <"48">, <"16">, <"8">, <"1">], vectorized_axis = [0, 1, 4, 2], vectorized_strides = [<"48">, <"16">, <"8">, <"1">], role = <compute>>],
 afir.destination_descs = [#afir.tensor_desc<axis = [3, 0, 1, 4, 2], repeats = [<"1">, <"1">, <"1">, <"2">, <"5">], strides = [<"0">, <"0">, <"0">, <"8">, <"1">], vectorized_axis = [0, 1, 4, 2], vectorized_strides = [<"0">, <"0">, <"5">, <"1">], role = <compute>>],
 afir.result_descs = [#afir.tensor_desc<axis = [3, 0, 1, 4, 2], repeats = [<"1">, <"1">, <"1">, <"2">, <"5">], strides = [<"0">, <"0">, <"0">, <"8">, <"1">], vectorized_axis = [0, 1, 4, 2], vectorized_strides = [<"0">, <"0">, <"5">, <"1">], role = <compute>>],
 afir.sched = #afir.sched<axis = [3, 0, 1, 4, 2], loop_axis = 3>
 } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, scratch(!ascendc.local_tensor<?xui8>) -> !ascendc.local_tensor<?xf32>
 return
}
}
