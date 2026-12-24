// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Equal UB views must remain compatible when GM strides prevent transfer-axis merging.
// Exercise both implementation selection and conversion, on both API families.
// RUN: af-opt --afir-to-ascendc-pipeline --target=Ascend910B1 %s | tee %t.mem-base.out | FileCheck %s --check-prefixes=CHECK,MEM
// RUN: sed '/^\/\//!s/ tmp(%%tmp)//; /^\/\//!s/, %%tmp: !ascendc.local_tensor<128xui8>//; /^\/\//!s/, !ascendc.local_tensor<128xui8>//' %s > %t.reg.mlir
// RUN: af-opt --afir-to-ascendc-pipeline --target=Ascend950DT_950x %t.reg.mlir | tee %t.reg-base.out | FileCheck %s --check-prefixes=CHECK,REG
// RUN: sed 's/size_from_resource = true/size_bytes_expr = <"256">/g' %s > %t.fixed.mlir
// RUN: not af-opt --afir-select-implementation --target=Ascend910B1 %t.fixed.mlir 2>&1 | FileCheck %s --check-prefix=REJECT
// `strides` 是调度器的 origin-format 记账：它既不界定资源容量（容量由 ATT 按 vectorized
// 几何聚合，见 common/ub_expr/asc_graph_ub_expr_builder.cpp），也不驱动 elementwise 寻址
// （寻址取 vectorized_strides，见 dialect/AFIR/Analysis/VectorSegmentation.cpp）。把这一格
// 换成别的值，降级结果必须逐字相同——这里测的是这条不变性本身，不是某一格该不该放行：
// 如果哪天有人让 elementwise 的容量判定或寻址重新依赖 strides，diff 会先红。
// mem 与 reg 两侧各测一遍：两档的实现选择与出码是两套代码。
// RUN: sed '/^#padded_lane_ok = /,+1s/strides = \[<"32">, <"8">, <"1">\]/strides = [<"128">, <"32">, <"1">]/' %s > %t.stride-replaced.mlir
// RUN: af-opt --afir-to-ascendc-pipeline --target=Ascend910B1 %t.stride-replaced.mlir > %t.mem-stride-replaced.out
// RUN: diff %t.mem-base.out %t.mem-stride-replaced.out
// RUN: sed '/^#padded_lane_ok = /,+1s/strides = \[<"32">, <"8">, <"1">\]/strides = [<"128">, <"32">, <"1">]/' %t.reg.mlir > %t.reg-stride-replaced.mlir
// RUN: af-opt --afir-to-ascendc-pipeline --target=Ascend950DT_950x %t.reg-stride-replaced.mlir > %t.reg-stride-replaced.out
// RUN: diff %t.reg-base.out %t.reg-stride-replaced.out
// 固定大小缓冲那一半仍然生效：容量已知且装不下时必须拒收。
// REJECT: 'afir.abs' op has no supported Ascend implementation
// AbsExtend requires scratch on the mem-based family; AbsL2 takes none on the
// reg-based family. Keep the same GM/UB descriptors in both inputs.

#src = #afir.tensor_desc<axis = [0, 1, 2], repeats = [<"2">, <"4">, <"8">],
  strides = [<"32">, <"8">, <"1">], vectorized_axis = [1, 2], vectorized_strides = [<"8">, <"1">], role = <compute>>
#dst = #afir.tensor_desc<axis = [0, 1, 2], repeats = [<"2">, <"4">, <"8">],
  strides = [<"128">, <"32">, <"1">], vectorized_axis = [1, 2], vectorized_strides = [<"8">, <"1">], role = <compute>>
#graph = #afir.asc_graph<tiling_key = 0, axes = [
  <id = 0, name = "outer", axis_type = Original, size = <"2">>,
  <id = 1, name = "row", axis_type = Original, size = <"4">>,
  <id = 2, name = "col", axis_type = Original, size = <"8">>], type = Compute>

// Complete local views work with unbound GM strides and no schedule or graph metadata.
#dense = #afir.tensor_desc<axis = [0, 1, 2], repeats = [<"2">, <"4">, <"8">],
  strides = [<"gm_outer">, <"gm_row">, <"gm_col">],
  vectorized_axis = [1, 2], vectorized_strides = [<"8">, <"1">], role = <compute>>
#pitched = #afir.tensor_desc<axis = [0, 1, 2], repeats = [<"2">, <"4">, <"8">],
  strides = [<"gm_outer">, <"gm_row">, <"gm_col">],
  vectorized_axis = [1, 2], vectorized_strides = [<"16">, <"1">], role = <compute>>
// 行垫整 lane 跨度（1+7×1+3×32=104）超出形状容量 64，但缓冲由资源模型
// size_from_resource 按对齐几何加大分配（参数带 buffer_desc），所以放行；
// 缺 buffer_desc 的裸张量没有资源模型兜底，仍按原判据拒收
// （expand_0015 的双广播模板形态）。
#padded_lane_ok = #afir.tensor_desc<axis = [0, 1, 2], repeats = [<"2">, <"4">, <"8">],
  strides = [<"32">, <"8">, <"1">],
  vectorized_axis = [1, 2], vectorized_strides = [<"32">, <"1">], role = <compute>>

// MF2793 的真实几何：tile 内轴 923 列（不是 32B 块整数倍），行距按对齐后 928 走；
// `strides` 里则是调度器带下来的 origin-format 行距 2769（3×923），跨度 20306 超过
// shape 乘积 7384。分配与寻址都不用它，只有旧的能力判据会拿它跟 shape 比——那样这类
// 合法图会被判成越界。这条用例钉住"能编过"，不钉具体 reason。
#unaligned_pitch = #afir.tensor_desc<axis = [0, 1, 2], repeats = [<"1">, <"8">, <"923">],
  strides = [<"22152">, <"2769">, <"1">],
  vectorized_axis = [1, 2], vectorized_strides = [<"928">, <"1">], role = <compute>>
// 轴长必须与张量形状一致：共用 #graph（2/4/8）会让"真实几何"只存在于描述子里。
#graph_unaligned = #afir.asc_graph<tiling_key = 0, axes = [
  <id = 0, name = "outer", axis_type = Original, size = <"1">>,
  <id = 1, name = "row", axis_type = Original, size = <"8">>,
  <id = 2, name = "col", axis_type = Original, size = <"923">>], type = Compute>

module {
  func.func @abs_different_gm(%a: !ascendc.local_tensor<2x4x8xf32>, %b: !ascendc.local_tensor<2x4x8xf32>, %dst: !ascendc.local_tensor<2x4x8xf32>, %tmp: !ascendc.local_tensor<128xui8>) attributes {afir.asc_graph = #graph} {
    %r = afir.abs %a outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#src], afir.destination_descs = [#dst], afir.result_descs = [#dst],
      afir.sched = #afir.sched<axis = [0, 1, 2], loop_axis = 0>
    } : !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<2x4x8xf32>
    return
  }
  func.func @add_different_gm(%a: !ascendc.local_tensor<2x4x8xf32>, %b: !ascendc.local_tensor<2x4x8xf32>, %dst: !ascendc.local_tensor<2x4x8xf32>) attributes {afir.asc_graph = #graph} {
    %r = afir.add %a, %b outs(%dst) {
      afir.operand_descs = [#src, #dst], afir.destination_descs = [#dst], afir.result_descs = [#dst],
      afir.sched = #afir.sched<axis = [0, 1, 2], loop_axis = 0>
    } : (!ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<2x4x8xf32>), !ascendc.local_tensor<2x4x8xf32> -> !ascendc.local_tensor<2x4x8xf32>
    return
  }
  func.func @abs_padded_lane_span(%a: !ascendc.local_tensor<2x4x8xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>}, %dst: !ascendc.local_tensor<2x4x8xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, size_from_resource = true, life_time_axis_id = -1>}, %tmp: !ascendc.local_tensor<128xui8>) attributes {afir.asc_graph = #graph} {
    %r = afir.abs %a outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#padded_lane_ok], afir.destination_descs = [#padded_lane_ok], afir.result_descs = [#padded_lane_ok],
      afir.sched = #afir.sched<axis = [0, 1, 2], loop_axis = 0>
    } : !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<2x4x8xf32>
    return
  }
  func.func @abs_static_unaligned(%a: !ascendc.local_tensor<1x8x923xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, life_time_axis_id = -1>}, %dst: !ascendc.local_tensor<1x8x923xf32> {afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 3, size_from_resource = true, life_time_axis_id = -1>}, %tmp: !ascendc.local_tensor<128xui8>) attributes {afir.asc_graph = #graph_unaligned} {
    %r = afir.abs %a outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#unaligned_pitch], afir.destination_descs = [#unaligned_pitch], afir.result_descs = [#unaligned_pitch],
      afir.sched = #afir.sched<axis = [0, 1, 2], loop_axis = 0>
    } : !ascendc.local_tensor<1x8x923xf32>, !ascendc.local_tensor<1x8x923xf32>, !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<1x8x923xf32>
    return
  }
  func.func @abs_different_ub(%a: !ascendc.local_tensor<2x4x8xf32>, %dst: !ascendc.local_tensor<2x4x8xf32>, %tmp: !ascendc.local_tensor<128xui8>) {
    %r = afir.abs %a outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#pitched], afir.destination_descs = [#dense], afir.result_descs = [#dense]
    } : !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<2x4x8xf32>
    return
  }
  func.func @add_different_ub(%a: !ascendc.local_tensor<2x4x8xf32>, %b: !ascendc.local_tensor<2x4x8xf32>, %dst: !ascendc.local_tensor<2x4x8xf32>) {
    %r = afir.add %a, %b outs(%dst) {
      afir.operand_descs = [#pitched, #dense], afir.destination_descs = [#dense], afir.result_descs = [#dense]
    } : (!ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<2x4x8xf32>), !ascendc.local_tensor<2x4x8xf32> -> !ascendc.local_tensor<2x4x8xf32>
    return
  }
  func.func @clip_different_ub(%a: !ascendc.local_tensor<2x4x8xf32>, %b: !ascendc.local_tensor<2x4x8xf32>, %c: !ascendc.local_tensor<2x4x8xf32>, %dst: !ascendc.local_tensor<2x4x8xf32>, %tmp: !ascendc.local_tensor<128xui8>) {
    %r = afir.clip_by_value %a, %b, %c outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#dense, #pitched, #dense], afir.destination_descs = [#dense], afir.result_descs = [#dense]
    } : (!ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<2x4x8xf32>), !ascendc.local_tensor<2x4x8xf32>, !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<2x4x8xf32>
    return
  }

}
// CHECK-LABEL: func.func @abs_different_gm
// MEM: ascendc.abs_extend
// REG: ascendc.abs_l2
// CHECK-NOT: afir.abs
// CHECK-LABEL: func.func @add_different_gm
// CHECK: ascendc.
// CHECK-NOT: afir.add
// CHECK-LABEL: func.func @abs_padded_lane_span
// MEM: ascendc.abs_extend
// REG: ascendc.abs_l2
// CHECK-NOT: afir.abs
// CHECK-LABEL: func.func @abs_static_unaligned
// MEM: ascendc.abs_extend
// REG: ascendc.abs_l2
// CHECK-NOT: afir.abs
// CHECK-LABEL: func.func @abs_different_ub
// CHECK-NOT: ascendc.local_tensor.get_size
// CHECK: scf.for
// CHECK: ascendc.local_tensor.subindex
// CHECK: ascendc.local_tensor.subindex
// MEM: ascendc.abs_extend
// REG: ascendc.abs_l2
// CHECK-LABEL: func.func @add_different_ub
// CHECK-NOT: ascendc.local_tensor.get_size
// CHECK: scf.for
// CHECK: ascendc.local_tensor.subindex
// CHECK: ascendc.local_tensor.subindex
// MEM: ascendc.add_l2
// REG: ascendc.add_l2
// CHECK-LABEL: func.func @clip_different_ub
// CHECK-NOT: ascendc.local_tensor.get_size
// CHECK: scf.for
// CHECK: ascendc.local_tensor.subindex
// CHECK: ascendc.local_tensor.subindex
// MEM: ascendc.clipbyvalue_contiguous
// REG: ascendc.clipbyvalue_contiguous_reg_base
