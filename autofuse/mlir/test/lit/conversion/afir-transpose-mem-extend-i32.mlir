// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// i32 的 mem 档正例（MF3025）：2D `[1, 0]` perm 折成 `TRANSPOSE_ND2ND_ONLY`——i32/ui32 在
// mem 档的实证覆盖仅此形态（能力查询按此收窄，见 `Implementations/Transpose.cpp` 的
// `queryLowering`）。IR 是 `afir-transpose-mem-extend.mlir` 的 `@two_dim_only`（f16）换
// dtype：descriptor 的 strides 是元素计数，dtype 无关；GM 的 `size_bytes_expr` 按 4 字节
// 折算。选型与下降的 CHECK 与 f16 版一致——mem 档选中 `transpose.ub_ub_extend` 并发出
// `ascendc.confusion_transpose`。
//
// 精度注记：本用例钉「选型/下降」这一层，不钉数值——i32 在 32B 布局与 ConfusionTranspose
// 16 元素公式的口径差下，数值正确性取决于运行期 tile 宽度（真机实证：104 过、43 错，机制
// 未定位，见关联 issue）；tile 宽度由 host tiling 求解，lit 层不可控。

// RUN: af-opt --target=Ascend910B1 --afir-kernel-body-signature --afir-materialize-tiling-params \
// RUN:   --afir-loop-generate --afir-memory-allocate --afir-select-implementation %s \
// RUN:   | FileCheck %s --check-prefix=SELECT
// RUN: af-opt --target=Ascend910B1 --afir-kernel-body-signature --afir-materialize-tiling-params \
// RUN:   --afir-loop-generate --afir-memory-allocate --afir-select-implementation --convert-afir-to-ascendc %s \
// RUN:   | FileCheck %s --check-prefix=IR

#axes2d = #afir.asc_graph<
  tiling_key = 0,
  axes = [<id = 0, name = "b", axis_type = Original, size = #afir.expr<"1024">, split_pair_other_id = 0>,
          <id = 1, name = "w", axis_type = Original, size = #afir.expr<"8">, split_pair_other_id = 1>,
          <id = 2, name = "bt", axis_type = TileInner, size = #afir.expr<"bt_size">, from = [0],
           split_pair_other_id = 5>,
          <id = 3, name = "bTB", axis_type = BlockOuter,
           size = #afir.expr<"Ceiling((Ceiling((1024 / (bt_size))) / (bTb_size)))">, from = [5],
           split_pair_other_id = 4>,
          <id = 4, name = "bTb", axis_type = BlockInner, size = #afir.expr<"bTb_size">, from = [5],
           split_pair_other_id = 3>,
          <id = 5, name = "bT", axis_type = TileOuter, size = #afir.expr<"Ceiling((1024 / (bt_size)))">,
           from = [0], split_pair_other_id = 2>],
  type = Compute,
  size_var = [#afir.expr<"bt_size">, #afir.expr<"bTb_size">]>

#gm2d = #afir.tensor_desc<axis = [0, 1],
    repeats = [#afir.expr<"1024">, #afir.expr<"8">],
    strides = [#afir.expr<"8">, #afir.expr<"1">], role = <input>>
#src2d = #afir.tensor_desc<axis = [3, 4, 2, 1],
    repeats = [#afir.expr<"(1024 / (bTb_size * bt_size))">, #afir.expr<"bTb_size">, #afir.expr<"bt_size">,
               #afir.expr<"8">],
    strides = [#afir.expr<"(8 * bTb_size * bt_size)">, #afir.expr<"(8 * bt_size)">, #afir.expr<"8">,
               #afir.expr<"1">],
    vectorized_axis = [2, 1],
    vectorized_strides = [#afir.expr<"8">, #afir.expr<"1">],
    role = <compute>>
#dst2d = #afir.tensor_desc<axis = [3, 4, 1, 2],
    repeats = [#afir.expr<"(1024 / (bTb_size * bt_size))">, #afir.expr<"bTb_size">, #afir.expr<"8">,
               #afir.expr<"bt_size">],
    strides = [#afir.expr<"(8 * bTb_size * bt_size)">, #afir.expr<"(8 * bt_size)">, #afir.expr<"bt_size">,
               #afir.expr<"1">],
    vectorized_axis = [1, 2],
    vectorized_strides = [#afir.expr<"bt_size">, #afir.expr<"1">],
    role = <compute>>

func.func private @i32_nd2nd_only(
    %input: memref<1024x8xi32> {afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>,
                                afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"32768">,
                                                                     life_time_axis_id = -1>}) attributes {
  afir.arg_descs = [#gm2d],
  afir.asc_graph = #axes2d,
  afir.api_tiling_fields = [{field = "transpose_tilingData_0", type = "ConfusionTransposeTiling",
                             fields = ["param0", "param1", "param2", "param3", "param4", "param5",
                                       "param6", "param7", "param8", "param9", "param10", "param11"]}],
  afir.function_role = #afir.function_role<kernel_body>
} {
  %tile = afir.tiling_param "bt_size" : index
  %block = afir.tiling_param "bTb_size" : index
  %outer = afir.symbolic_eval %block, %tile {expr = #afir.expr<"(1024 / (__arg0 * __arg1))">}
      : (index, index) -> index
  %src = memref.alloc(%outer, %block, %tile) {
      afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0,
                                           size_from_resource = true, life_time_axis_id = -1>}
      : memref<?x?x?x8xi32>
  %dst = memref.alloc(%outer, %block, %tile) {
      afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 1,
                                           queue_depth = 2, size_from_resource = true,
                                           life_time_axis_id = -1>}
      : memref<?x?x8x?xi32>
  %tmp = memref.alloc(%tile) {
      afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 0,
                                           size_from_resource = true, life_time_axis_id = -1>}
      : memref<?xui8>
  %loaded = afir.load %input outs(%src) {
    afir.destination_descs = [#src2d],
    afir.operand_descs = [#gm2d],
    afir.result_descs = [#src2d],
    afir.sched = #afir.sched<axis = [3, 4, 2, 1], loop_axis = 4>,
    indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d2, d3, d4, d1)>]
  } : memref<1024x8xi32>, memref<?x?x?x8xi32> -> memref<?x?x?x8xi32>
  %result = afir.transpose %loaded outs(%dst) tmp(%tmp) {
    afir.operand_descs = [#src2d],
    afir.destination_descs = [#dst2d],
    afir.result_descs = [#dst2d],
    afir.sched = #afir.sched<axis = [3, 4, 2, 1], loop_axis = 4>,
    indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                     affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>],
    api_tiling_field = "transpose_tilingData_0"
  } : memref<?x?x?x8xi32>, memref<?x?x8x?xi32>, memref<?xui8> -> memref<?x?x8x?xi32>
  return
}

// SELECT-LABEL: func.func private @i32_nd2nd_only
// SELECT: ascend.implementation = {id = "transpose.ub_ub_extend", kind = "ascendc_api"}
// IR-LABEL: func.func private @i32_nd2nd_only
// IR: emitasc.member {{.*}} "transpose_tilingData_0"
// IR: ascendc.confusion_transpose
// IR-SAME: transposeType = 0 : i32
// IR-NOT: ascendc.transpose_extend_reg_base
