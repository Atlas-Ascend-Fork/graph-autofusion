/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include <cstdint>
#include <string>
#include <vector>

#include "ascgraph_info_complete.h"
#include "ascir_ops.h"
#include "codegen_kernel.h"

namespace {

// 构建 BatchMatMulBias 的一路 Data+Load operand：共用 axis/strides/repeats 布局，
// load 携带 ir_attr offset（Zero 即无偏移），按槽位接入 x1/x2/bias
static void CreateBatchMatmulBiasOperand(af::AscGraph &graph, af::ascir_op::BatchMatMulBias &matmul_bias, int slot,
                                         const char *data_name, const char *load_name, int64_t index,
                                         const std::vector<int64_t> &axes, const std::vector<af::Expression> &strides,
                                         const std::vector<af::Expression> &repeats,
                                         const af::Expression &load_offset) {
  af::ascir_op::Data data(data_name, graph);
  data.attr.sched.axis = axes;
  data.y.dtype = ge::DT_FLOAT;
  *data.y.axis = axes;
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data.y.strides = strides;
  *data.y.repeats = repeats;
  data.ir_attr.SetIndex(index);

  af::ascir_op::Load load(load_name);
  load.attr.sched.axis = axes;
  load.x = data.y;
  load.y.dtype = ge::DT_FLOAT;
  *load.y.axis = axes;
  *load.y.strides = strides;
  *load.y.repeats = repeats;
  load.ir_attr.SetOffset(load_offset);

  if (slot == 0) {
    matmul_bias.x1 = load.y;
  } else if (slot == 1) {
    matmul_bias.x2 = load.y;
  } else {
    matmul_bias.bias = load.y;
  }
}

// 构建 BatchMatMulBias 三输入图：x1/x2/bias 各挂 Data+Load，load 可携带 ir_attr offset
static void CreateBatchMatmulBiasGraph(af::AscGraph &graph, const af::Expression &bias_offset,
                                       const af::Expression &x1_offset) {
  auto s0 = graph.CreateSizeVar(32);
  auto s1 = graph.CreateSizeVar(4);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::BatchMatMulBias matmul_bias("matmul_bias");
  CreateBatchMatmulBiasOperand(graph, matmul_bias, 0, "data0", "load0", 0, {z0.id, z1.id}, {s1, af::ops::One}, {s0, s1},
                               x1_offset);
  CreateBatchMatmulBiasOperand(graph, matmul_bias, 1, "data1", "load1", 1, {z0.id, z1.id}, {af::ops::One, af::ops::One},
                               {s1, af::ops::One}, af::ops::Zero);
  CreateBatchMatmulBiasOperand(graph, matmul_bias, 2, "data2", "load2", 2, {z1.id}, {af::ops::One}, {s1}, bias_offset);
  matmul_bias.attr.sched.axis = {z0.id, z1.id};
  matmul_bias.y.dtype = ge::DT_FLOAT;
  *matmul_bias.y.axis = {z0.id, z1.id};
  *matmul_bias.y.repeats = {s0, s1};
  *matmul_bias.y.strides = {s1, af::ops::One};
  matmul_bias.attr.api.compute_type = af::ComputeType::kComputeCube;
  matmul_bias.ir_attr.SetAdj_x1(0);
  matmul_bias.ir_attr.SetAdj_x2(0);
  matmul_bias.ir_attr.SetHas_relu(0);
  matmul_bias.ir_attr.SetEnable_hf32(0);
  matmul_bias.ir_attr.SetOffset_x(0);

  af::ascir_op::Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul_bias.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};

  af::ascir_op::Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
}

}  // namespace

// bias 槽位折叠常量偏移：28 元素 * 4 字节 = 112 字节；x1/x2 维持原基址绑定，
// 且偏移折叠不外溢到其它 operand
TEST(CubeBiasLoadOffset, FoldsByteOffsetIntoBiasOperandOnly) {
  af::AscGraph graph("cube_bias_offset");
  CreateBatchMatmulBiasGraph(graph, af::Expression::Parse("28"), af::ops::Zero);
  graph.FindNode("data0")->outputs[0].attr.mem.tensor_id = 11;
  graph.FindNode("data1")->outputs[0].attr.mem.tensor_id = 22;
  graph.FindNode("data2")->outputs[0].attr.mem.tensor_id = 33;
  codegen::Kernel kernel("cube_bias_offset");
  kernel.tpipe.is_inductor = true;
  kernel.tpipe.cv_fusion_type = ascir::CubeTemplateType::kFixpip;
  kernel.inputs.emplace_back(codegen::GM_ADDR("unused"));
  kernel.inputs.emplace_back(codegen::GM_ADDR("x2_arg"));
  kernel.inputs.emplace_back(codegen::GM_ADDR("x1_arg"));
  kernel.inputs.emplace_back(codegen::GM_ADDR("bias_arg"));
  kernel.input_tensors = {99, 22, 11, 33};
  kernel.outputs.emplace_back(codegen::GM_ADDR("result"));
  auto call = kernel.GenCubeTilingFuncCall(graph);
  EXPECT_NE(call.find("(GM_ADDR)(bias_arg + 112)"), std::string::npos);
  EXPECT_NE(call.find(">(x1_arg, x2_arg, "), std::string::npos);
  EXPECT_EQ(call.find("(GM_ADDR)(x1_arg"), std::string::npos);
  EXPECT_EQ(call.find("(GM_ADDR)(x2_arg"), std::string::npos);
  EXPECT_EQ(call.find("unused"), std::string::npos);
}

// x1 常量偏移不折叠（当前仅 bias 槽位消费偏移）；bias 非常量（符号）偏移同样不折叠，
// 保持基址绑定
TEST(CubeBiasLoadOffset, KeepsLegacyBindingForNonBiasSlotAndSymbolicOffset) {
  af::AscGraph graph("cube_bias_offset_guard");
  CreateBatchMatmulBiasGraph(graph, af::ops::Zero, af::Expression::Parse("7"));
  graph.FindNode("data0")->outputs[0].attr.mem.tensor_id = 11;
  graph.FindNode("data1")->outputs[0].attr.mem.tensor_id = 22;
  graph.FindNode("data2")->outputs[0].attr.mem.tensor_id = 33;
  codegen::Kernel kernel("cube_bias_offset_guard");
  kernel.tpipe.is_inductor = true;
  kernel.tpipe.cv_fusion_type = ascir::CubeTemplateType::kFixpip;
  kernel.inputs.emplace_back(codegen::GM_ADDR("x2_arg"));
  kernel.inputs.emplace_back(codegen::GM_ADDR("x1_arg"));
  kernel.inputs.emplace_back(codegen::GM_ADDR("bias_arg"));
  kernel.input_tensors = {22, 11, 33};
  kernel.outputs.emplace_back(codegen::GM_ADDR("result"));
  auto call = kernel.GenCubeTilingFuncCall(graph);
  EXPECT_EQ(call.find("(GM_ADDR)("), std::string::npos);
  EXPECT_NE(call.find(">(x1_arg, x2_arg, bias_arg, nullptr, result, "), std::string::npos);

  // bias 非常量（符号）偏移同样不折叠，保持基址绑定
  af::AscGraph symbolic_graph("cube_bias_offset_symbolic");
  const auto dynamic_offset = symbolic_graph.CreateSizeVar("bias_off");
  CreateBatchMatmulBiasGraph(symbolic_graph, dynamic_offset, af::ops::Zero);
  symbolic_graph.FindNode("data0")->outputs[0].attr.mem.tensor_id = 11;
  symbolic_graph.FindNode("data1")->outputs[0].attr.mem.tensor_id = 22;
  symbolic_graph.FindNode("data2")->outputs[0].attr.mem.tensor_id = 33;
  codegen::Kernel symbolic_kernel("cube_bias_offset_symbolic");
  symbolic_kernel.tpipe.is_inductor = true;
  symbolic_kernel.tpipe.cv_fusion_type = ascir::CubeTemplateType::kFixpip;
  symbolic_kernel.inputs.emplace_back(codegen::GM_ADDR("x2_arg"));
  symbolic_kernel.inputs.emplace_back(codegen::GM_ADDR("x1_arg"));
  symbolic_kernel.inputs.emplace_back(codegen::GM_ADDR("bias_arg"));
  symbolic_kernel.input_tensors = {22, 11, 33};
  symbolic_kernel.outputs.emplace_back(codegen::GM_ADDR("result"));
  const auto symbolic_call = symbolic_kernel.GenCubeTilingFuncCall(symbolic_graph);
  EXPECT_EQ(symbolic_call.find("(GM_ADDR)("), std::string::npos);
  EXPECT_NE(symbolic_call.find(">(x1_arg, x2_arg, bias_arg, nullptr, result, "), std::string::npos);
}
