// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// RUN: af-opt --afir-plan-candidate-lowering-pipeline --target=Ascend910B1 %s -o %t.lowered.mlir
// RUN: FileCheck %s --check-prefix=LOWERED < %t.lowered.mlir
// RUN: af-opt --afir-aggregate-launch --afir-aggregate-launch-graph-name=fused_graph %t.lowered.mlir | FileCheck %s

// 符号形态的无符号整数 IndexExpr（如 ui8）：bridge 用 builtin.unrealized_conversion_cast
// 承接 index -> ui8（arith.index_cast 仅接受 signless 整数），在 ConvertAFIRToAscendC 阶段
// 下降为 emitc.cast 并打印为 (uint8_t) 强转。

#input_desc = #afir.tensor_desc<axis = [0], role = <input>>
#output_desc = #afir.tensor_desc<axis = [0], role = <output>>
#compute_desc = #afir.tensor_desc<axis = [0], repeats = [#afir.expr<"16">], strides = [#afir.expr<"1">], vectorized_axis = [0], vectorized_strides = [#afir.expr<"1">], role = <compute>>
#scalar_desc = #afir.tensor_desc<role = <compute>>
#gm_buffer = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"s0">, life_time_axis_id = -1>
#tmp_buffer = #afir.buffer_desc<space = <ub>, buffer_id = 5, size_bytes_expr = <"64">, alignment_bytes = 32, life_time_axis_id = -1>
#output_queue = #afir.buffer_desc<space = <ub>, buffer_id = 4, slot_count = 2, queue_depth = 2, size_bytes_expr = <"s0">, alignment_bytes = 32, life_time_axis_id = -1>

module @plan0 attributes {
  afir.module_kind = "plan",
  afplan.candidate = #afplan.candidate<subgraph = 0, plan = 0>,
  afplan.stages = #afplan.stages<template_counts = [1]>
} {
  func.func private @stage0_template0(
      %input: memref<16xui8> {afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>, afir.buffer_desc = #gm_buffer},
      %output: memref<16xui8> {afir.kernel_arg = #afir.kernel_arg<role = output, index = 0>, afir.buffer_desc = #gm_buffer}) attributes {
    afir.arg_descs = [#input_desc, #output_desc],
    afir.asc_graph = #afir.asc_graph<
      tiling_key = 10,
      axes = [<id = 0, name = "z", axis_type = Original, size = #afir.expr<"s0">>],
      type = Compute,
      size_var = [#afir.expr<"s0">, #afir.expr<"ks2">]>,
    afir.function_role = #afir.function_role<kernel_body>,
    afplan.variant = #afplan.variant<stage = 0, template = 0>
  } {
    %ks2 = afir.tiling_param "ks2" : index
    %eval = afir.symbolic_eval %ks2 {expr = #afir.expr<"__arg0">} : (index) -> index
    %scalar = builtin.unrealized_conversion_cast %eval : index to ui8
    %brc_tile = memref.alloc() {afir.buffer_desc = #output_queue} : memref<16xui8>
    %brc_tmp = memref.alloc() {afir.buffer_desc = #tmp_buffer} : memref<64xui8>
    %brc = afir.broadcast %scalar outs(%brc_tile) tmp(%brc_tmp) {
      afir.destination_descs = [#compute_desc],
      afir.operand_descs = [#scalar_desc],
      afir.result_descs = [#compute_desc],
      afir.sched = #afir.sched<axis = [0], loop_axis = 0>
    } : ui8, memref<16xui8>, memref<64xui8> -> memref<16xui8>
    afir.store %brc outs(%output) {
      afir.destination_descs = [#output_desc],
      afir.operand_descs = [#compute_desc],
      afir.sched = #afir.sched<axis = [0], loop_axis = 0>,
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>]
    } : memref<16xui8>, memref<16xui8>
    return
  }
}

// LOWERED-NOT: unrealized_conversion_cast
// LOWERED: emitc.cast {{.*}} : index to ui8
// LOWERED-NOT: unrealized_conversion_cast

// CHECK: // -----KERNEL_BODY-----
// CHECK: __aicore__ void plan0_stage0_template0
// CHECK: uint8_t {{v[0-9]+}} = (uint8_t)
// CHECK: // -----AUTOFUSE_LAUNCH-----
// CHECK: extern "C" int64_t AutofuseLaunch(uint32_t blockDim, void* stream, void* input0, void* output0, void* workspace,
