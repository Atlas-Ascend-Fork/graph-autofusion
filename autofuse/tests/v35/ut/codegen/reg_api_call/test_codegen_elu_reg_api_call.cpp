/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"
#include "node_utils_ex.h"
#include "graph_utils.h"
#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "utils/api_call_factory.h"
#include "elewise/elu_api_call.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;

// 设置向量计算节点的 api / sched / 输出内存属性；is_load 为 true 时按 MTE2 Load 节点设置
static void SetEluCodegenNodeAttr(const AscNodePtr &node, bool is_load, uint32_t loop_axis, uint32_t vec_axis,
                                  DataType dtype, af::Position position, int64_t tensor_id, int64_t que_id) {
  node->attr.api.compute_type = is_load ? af::ComputeType::kComputeLoad : af::ComputeType::kComputeElewise;
  node->attr.api.type = af::ApiType::kAPITypeCompute;
  node->attr.api.unit = is_load ? af::ComputeUnit::kUnitMTE2 : af::ComputeUnit::kUnitVector;
  node->attr.sched.loop_axis = loop_axis;
  node->outputs[0].attr.vectorized_axis = {vec_axis};
  node->outputs[0].attr.vectorized_strides = {One};
  node->outputs[0].attr.dtype = dtype;
  node->outputs[0].attr.mem.position = position;
  node->outputs[0].attr.mem.tensor_id = tensor_id;
  node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  node->outputs[0].attr.que.id = que_id;
  node->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

TEST(CodegenKernel, EluV2Call) {
  af::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Elu elu_op("EluExtend");
  graph.AddNode(load_op);
  graph.AddNode(elu_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  elu_op.x = load_op.y;
  elu_op.ir_attr.SetAlpha(0.5);
  elu_op.ir_attr.SetScale(1.5);
  elu_op.ir_attr.SetInput_scale(2.0);
  *elu_op.y.axis = {z0.id, z1.id};
  *elu_op.y.repeats = {s0, s1};
  *elu_op.y.strides = {s1, One};

  auto load = graph.FindNode("load");
  SetEluCodegenNodeAttr(load, true, z0.id, z1.id, af::DT_FLOAT, af::Position::kPositionVecIn, 0, 1);

  auto elu = graph.FindNode("EluExtend");
  SetEluCodegenNodeAttr(elu, false, z0.id, z1.id, af::DT_FLOAT, af::Position::kPositionVecOut, 1, 2);

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(elu->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  codegen::EluApiCall call("EluExtend");
  EXPECT_EQ(call.Init(elu), 0);

  call.inputs.push_back(&x1);

  std::string result;
  call.Generate(tpipe, vector<af::AxisId>{}, result);
  EXPECT_EQ(result, std::string{"EluExtend(local_1[0], local_0[0], (float)0.500000, (float)1.500000, (float)2.000000, "
                                "local_0_actual_size);\n"});
}
