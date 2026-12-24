// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// 没有 `buffer_desc` 的张量没有资源模型兜底：容量只能回落到形状乘积（`localShapeCapacityBytes`），
// 于是 lane 跨度超出形状容量的描述符仍按原判据拒收——这是 `expand_0015` 一类双广播模板形态
// （内层广播把所有轴压成一根，最终 lane 走位远大于形状乘积）。带 `size_from_resource` 的
// 张量走的是资源模型分配的容量，不受这条约束（正例见 afir-elementwise-local-gm-layout.mlir）。
// RUN: not af-opt --afir-select-implementation --target=Ascend910B1 %s 2>&1 | FileCheck %s
// CHECK: 'afir.abs' op has no supported Ascend implementation

#padded_lane = #afir.tensor_desc<axis = [0, 1, 2], repeats = [<"2">, <"4">, <"8">],
  strides = [<"32">, <"8">, <"1">],
  vectorized_axis = [1, 2], vectorized_strides = [<"32">, <"1">], role = <compute>>
#graph = #afir.asc_graph<tiling_key = 0, axes = [
  <id = 0, name = "outer", axis_type = Original, size = <"2">>,
  <id = 1, name = "row", axis_type = Original, size = <"4">>,
  <id = 2, name = "col", axis_type = Original, size = <"8">>], type = Compute>

module {
  func.func @abs_padded_lane_bare(%a: !ascendc.local_tensor<2x4x8xf32>, %dst: !ascendc.local_tensor<2x4x8xf32>, %tmp: !ascendc.local_tensor<128xui8>) attributes {afir.asc_graph = #graph} {
    %r = afir.abs %a outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#padded_lane], afir.destination_descs = [#padded_lane], afir.result_descs = [#padded_lane],
      afir.sched = #afir.sched<axis = [0, 1, 2], loop_axis = 0>
    } : !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<2x4x8xf32>
    return
  }
}
