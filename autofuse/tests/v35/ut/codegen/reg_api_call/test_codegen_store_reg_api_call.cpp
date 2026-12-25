/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "reg_store_api_call.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;

TEST(CodegenKernel, StoreRegApiCall_TwoStoreOneOutput) {
  af::AscGraph graph("test_graph");

  auto s0 = af::Symbol(16);
  auto s1 = af::Symbol(3);
  auto s1_0 = af::Symbol(1);
  auto s1_1 = graph.CreateSizeVar("z0_t_size");
  auto s2 = af::Symbol(1);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Store store_op("store");
  af::ascir_op::Store store_op_1("store_1");
  graph.AddNode(load_op);
  graph.AddNode(store_op);
  graph.AddNode(store_op_1);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id};
  *load_op.y.repeats = {s0, s1, s2};
  *load_op.y.strides = {s1, s2, One};
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(af::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1_0, s2};
  *store_op.y.strides = {s2, s2, One};

  store_op_1.x = load_op.y;
  store_op_1.ir_attr.SetOffset(af::Symbol(1));
  *store_op_1.y.axis = {z0.id, z1.id, z2.id};
  *store_op_1.y.repeats = {s0, s1_1, s2};
  *store_op_1.y.strides = {s1_1 * s2, s2, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  load->outputs[0].attr.vectorized_strides = {af::Symbol(8), One};
  load->outputs[0].attr.dtype = af::DT_FLOAT;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = af::ComputeType::kComputeElewise;
  store->attr.api.type = af::ApiType::kAPITypeCompute;
  store->attr.api.unit = af::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  store->outputs[0].attr.vectorized_strides = {af::Symbol(16), One};
  store->outputs[0].attr.dtype = af::DT_INT16;
  store->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto store_1 = graph.FindNode("store_1");
  store_1->attr.api.compute_type = af::ComputeType::kComputeElewise;
  store_1->attr.api.type = af::ApiType::kAPITypeCompute;
  store_1->attr.api.unit = af::ComputeUnit::kUnitVector;
  store_1->attr.sched.loop_axis = z0.id;
  store_1->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  store_1->outputs[0].attr.vectorized_strides = {af::Symbol(16), One};
  store_1->outputs[0].attr.dtype = af::DT_INT16;
  store_1->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  store_1->outputs[0].attr.mem.tensor_id = 1;
  store_1->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  store_1->outputs[0].attr.que.id = 2;
  store_1->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(store_1->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  codegen::StoreRegApiCall call_0("DataCopyPadExtend");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.inputs.push_back(&x1);

  std::string result;
  call_0.Generate(tpipe, vector<af::AxisId>{}, result);
  EXPECT_EQ(
      result,
      std::string{"DataCopyPadExtend<float, AscendC::PaddingMode::Normal>(local_1[0 + 0], local_0[0], 1, 1, 0, 0);\n"});

  codegen::StoreRegApiCall call_1("DataCopyPadExtend");
  EXPECT_EQ(call_1.Init(store_1), 0);
  call_1.inputs.push_back(&x1);
  call_1.Generate(tpipe, vector<af::AxisId>{}, result);
  EXPECT_EQ(result, std::string{"DataCopyPadExtend<float, AscendC::PaddingMode::Normal>(local_1[0 + 1], local_0[0], "
                                "z0_t_size, 1, (8 - 1), 0);\n"});
}

namespace {
void BuildStoreCvUbFuseGraph(af::AscGraph &graph, const af::Expression &s0, const af::Expression &s1,
                             const af::Axis &z0, const af::Axis &z1) {
  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(store_op);

  const std::vector<af::AxisId> axes = {z0.id, z1.id};
  const std::vector<af::Expression> repeats = {s0, s1};
  const std::vector<af::Expression> strides = {s1, One};
  load_op.x = x_op.y;
  load_op.attr.sched.axis = axes;
  *load_op.y.axis = axes;
  *load_op.y.repeats = repeats;
  *load_op.y.strides = strides;
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(af::Symbol(0));
  *store_op.y.axis = axes;
  *store_op.y.repeats = repeats;
  *store_op.y.strides = strides;
}

void InitStoreCvUbFuseAttrs(af::AscGraph &graph, const af::Expression &s1, const af::Axis &z0, const af::Axis &z1) {
  auto load = graph.FindNode("load");
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  auto &load_attr = load->outputs[0].attr;
  load_attr.vectorized_axis = {z0.id, z1.id};
  load_attr.vectorized_strides = {s1, One};
  load_attr.dtype = af::DT_FLOAT16;
  load_attr.mem.position = af::Position::kPositionVecIn;
  load_attr.mem.tensor_id = 0;
  load_attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load_attr.que.id = 1;
  load_attr.opt.merge_scope = af::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = af::ComputeType::kComputeElewise;
  store->attr.api.type = af::ApiType::kAPITypeCompute;
  store->attr.api.unit = af::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  auto &store_attr = store->outputs[0].attr;
  store_attr.vectorized_axis = {z0.id, z1.id};
  store_attr.vectorized_strides = {s1, One};
  store_attr.dtype = af::DT_FLOAT16;
  store_attr.mem.position = af::Position::kPositionVecOut;
  store_attr.mem.tensor_id = 1;
  store_attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  store_attr.que.id = 2;
  store_attr.opt.merge_scope = af::kIdNone;
}

void InitStoreCvUbFuseTpipe(codegen::TPipe &tpipe, codegen::Tiler &tiler, const af::AscGraph &graph,
                            const af::AscNodePtr &load, const af::AscNodePtr &store, const af::Expression &s0,
                            const af::Expression &s1, const af::Axis &z0, const af::Axis &z1) {
  tpipe.cv_fusion_type = ascir::CubeTemplateType::kUBFuse;
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
}
}  // namespace

TEST(CodegenKernel, StoreRegApiCall_CvUbFuseUsesDtypeAwareStrides) {
  af::AscGraph graph("test_graph");

  auto s0 = af::Symbol(16);
  auto s1 = af::Symbol(7);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  BuildStoreCvUbFuseGraph(graph, s0, s1, z0, z1);
  InitStoreCvUbFuseAttrs(graph, s1, z0, z1);

  auto load = graph.FindNode("load");
  auto store = graph.FindNode("store");

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  InitStoreCvUbFuseTpipe(tpipe, tiler, graph, load, store, s0, s1, z0, z1);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  codegen::StoreRegApiCall call_0("DataCopyPadExtend");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.inputs.push_back(&x1);

  std::string result;
  call_0.Generate(tpipe, vector<af::AxisId>{}, result);
  EXPECT_NE(result.find("DataCopyPadExtend<half, AscendC::PaddingMode::Normal>("), std::string::npos);
  EXPECT_NE(result.find("curAivM"), std::string::npos);
  EXPECT_NE(result.find("curAivN"), std::string::npos);
  EXPECT_NE(result.find("KernelUtils::BlkAlign<half>(curAivN)"), std::string::npos);
  EXPECT_NE(result.find("shapeN - curAivN"), std::string::npos);
}

TEST(CodegenKernel, StoreRegApiCall_CubeOutputSyncsWithVector) {
  af::AscGraph graph("test_graph");
  auto s0 = af::Symbol(16);
  auto s1 = af::Symbol(7);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  BuildStoreCvUbFuseGraph(graph, s0, s1, z0, z1);
  InitStoreCvUbFuseAttrs(graph, s1, z0, z1);
  auto load = graph.FindNode("load");
  auto store = graph.FindNode("store");
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  InitStoreCvUbFuseTpipe(tpipe, tiler, graph, load, store, s0, s1, z0, z1);
  codegen::ApiTensor input;
  input.id = load->outputs[0].attr.mem.tensor_id;
  tpipe.cube_output_tensor_id = input.id;
  codegen::StoreRegApiCall call("DataCopyPadExtend");
  ASSERT_EQ(call.Init(store), af::SUCCESS);
  call.inputs.push_back(&input);
  std::string result;
  ASSERT_EQ(call.Generate(tpipe, vector<af::AxisId>{}, result), af::SUCCESS);
  const auto copy = result.find("DataCopyPadExtend<");
  ASSERT_NE(copy, std::string::npos);
  EXPECT_LT(result.find("TQueSync<PIPE_V, PIPE_MTE3>"), copy);
  const auto release = result.find("TQueSync<PIPE_MTE3, PIPE_V>");
  ASSERT_NE(release, std::string::npos);
  EXPECT_GT(release, copy);
  EXPECT_EQ(result.find("MTE3_MTE2"), std::string::npos);
}

TEST(CodegenKernel, StoreRegApiCall_NeetMte3SyncMte2) {
  af::AscGraph graph("test_graph");

  auto s0 = af::Symbol(16);
  auto s1 = af::Symbol(3);
  auto s1_0 = af::Symbol(1);
  auto s1_1 = graph.CreateSizeVar("z0_t_size");
  auto s2 = af::Symbol(1);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Store store_op("store");
  af::ascir_op::Abs abs_op("abs_1");
  graph.AddNode(load_op);
  graph.AddNode(store_op);
  graph.AddNode(abs_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id};
  *load_op.y.repeats = {s0, s1, s2};
  *load_op.y.strides = {s1, s2, One};
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(af::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1_0, s2};
  *store_op.y.strides = {s2, s2, One};

  abs_op.x = load_op.y;
  *abs_op.y.axis = {z0.id, z1.id, z2.id};
  *abs_op.y.repeats = {s0, s1_1, s2};
  *abs_op.y.strides = {s1_1 * s2, s2, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  load->outputs[0].attr.vectorized_strides = {af::Symbol(8), One};
  load->outputs[0].attr.dtype = af::DT_FLOAT;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = af::ComputeType::kComputeElewise;
  store->attr.api.type = af::ApiType::kAPITypeCompute;
  store->attr.api.unit = af::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  store->outputs[0].attr.vectorized_strides = {af::Symbol(16), One};
  store->outputs[0].attr.dtype = af::DT_INT16;
  store->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto abs_1 = graph.FindNode("abs_1");
  abs_1->attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs_1->attr.api.type = af::ApiType::kAPITypeCompute;
  abs_1->attr.api.unit = af::ComputeUnit::kUnitVector;
  abs_1->attr.sched.loop_axis = z0.id;
  abs_1->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  abs_1->outputs[0].attr.vectorized_strides = {af::Symbol(16), One};
  abs_1->outputs[0].attr.dtype = af::DT_INT16;
  abs_1->outputs[0].attr.mem.position = af::Position::kPositionVecCalc;
  abs_1->outputs[0].attr.mem.tensor_id = 1;
  abs_1->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  abs_1->outputs[0].attr.que.id = 2;
  abs_1->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Kernel kernel("test");
  kernel.tpipe.CollectQues(graph);
  EXPECT_EQ(kernel.tpipe.AddTensor(load->outputs[0]), 0);
  auto tensor_ptr = kernel.tpipe.GetTensor(load->outputs[0].attr.mem.tensor_id);
  auto &t = *tensor_ptr;
  t.is_ub_scalar = true;
  EXPECT_EQ(kernel.ParseOptimizeInfo(load, load->outputs[0]), 0);
  EXPECT_EQ(kernel.tpipe.AddTensor(abs_1->outputs[0]), 0);

  kernel.tiler.AddAxis(z0);
  kernel.tiler.AddAxis(z1);
  kernel.tiler.AddAxis(z2);
  kernel.tiler.AddSizeVar(af::SizeVar(s0));
  kernel.tiler.AddSizeVar(af::SizeVar(s1));
  kernel.tiler.AddSizeVar(af::SizeVar(s2));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  // 输入是is_load_link_store_vec
  std::string result;
  codegen::StoreRegApiCall call_1("DataCopyPadExtend");
  EXPECT_EQ(call_1.Init(store), 0);
  call_1.inputs.push_back(&x1);
  x1.reads.push_back(&call_1);
  call_1.Generate(kernel.tpipe, vector<af::AxisId>{}, result);
  EXPECT_EQ(
      result,
      std::string{"DataCopyPadExtend<float, AscendC::PaddingMode::Normal>(local_1[0 + 0], local_0[0], 1, 1, 0, 0);\n"
                  "auto local_0_e_mte3_2_mte2_t_0 = tpipe.AllocEventID<HardEvent::MTE3_MTE2>();\n"
                  "TQueSync<PIPE_MTE3, PIPE_MTE2> local_0_s_mte3_2_mte2_t_0;\n"
                  "local_0_s_mte3_2_mte2_t_0.SetFlag(local_0_e_mte3_2_mte2_t_0);\n"
                  "local_0_s_mte3_2_mte2_t_0.WaitFlag(local_0_e_mte3_2_mte2_t_0);\n"
                  "tpipe.ReleaseEventID<HardEvent::MTE3_MTE2>(local_0_e_mte3_2_mte2_t_0);\n"});
}

TEST(CodegenKernel, StoreRegApiCall_ThreeDimStore) {
  af::AscGraph graph("test_graph");

  af::Expression Two = af::Symbol(2);
  af::Expression Three = af::Symbol(3);
  af::Expression Four = af::Symbol(4);

  auto s0 = af::Symbol(16);
  auto s1 = af::Symbol(8);
  auto s2 = af::Symbol(4);
  auto s3 = af::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *load_op.y.repeats = {s0, s1, s2, s3};
  *load_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(af::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store_op.y.repeats = {s0, s1, s2, s3};
  *store_op.y.strides = {s1 * s2 * s3 * Four, s2 * s3 * Three, s3 * Two, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  load->outputs[0].attr.vectorized_strides = {af::Symbol(8), af::Symbol(2), One};
  load->outputs[0].attr.dtype = af::DT_FLOAT;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = af::ComputeType::kComputeElewise;
  store->attr.api.type = af::ApiType::kAPITypeCompute;
  store->attr.api.unit = af::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id};
  store->outputs[0].attr.vectorized_strides = {af::Symbol(8), af::Symbol(2), One};
  store->outputs[0].attr.dtype = ge::DT_FLOAT;
  store->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddSizeVar(af::SizeVar(s3));

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  codegen::StoreRegApiCall call_0("DataCopyPadExtend");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.inputs.push_back(&x1);

  std::string result;
  call_0.Generate(tpipe, vector<af::AxisId>{}, result);
  EXPECT_EQ(
      result,
      std::string{
          "DataCopyPadExtend<float, AscendC::PaddingMode::Compact>(local_1[0 + 0], local_0[0], 4, 2, (2 - 2), 2, "
          "{static_cast<uint32_t>(8), static_cast<uint32_t>(1), static_cast<uint64_t>(8 * 4), static_cast<uint64_t>(24 "
          "* 4), static_cast<uint64_t>(0 * 4), static_cast<uint64_t>(0 * 4)});\n"});
}

TEST(CodegenKernel, StoreRegApiCall_FiveDimStore) {
  af::AscGraph graph("test_graph");

  af::Expression Two = af::Symbol(2);
  af::Expression Three = af::Symbol(3);
  af::Expression Four = af::Symbol(4);
  af::Expression Five = af::Symbol(5);
  af::Expression Six = af::Symbol(6);

  auto s0 = af::Symbol(16);
  auto s1 = af::Symbol(8);
  auto s2 = af::Symbol(4);
  auto s3 = af::Symbol(2);
  auto s4 = af::Symbol(2);
  auto s5 = af::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);
  auto z4 = graph.CreateAxis("z4", s4);
  auto z5 = graph.CreateAxis("z5", s5);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(store_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  *load_op.y.repeats = {s0, s1, s2, s3, s4, s5};
  *load_op.y.strides = {
      s1 * s2 * s3 * s4 * s5 * Six, s2 * s3 * s4 * s5 * Five, s3 * s4 * s5 * Four, s4 * s5 * Three, s5 * Two, One};
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(af::Symbol(0));
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  *store_op.y.repeats = {s0, s1, s2, s3, s4, s5};
  *store_op.y.strides = {
      s1 * s2 * s3 * s4 * s5 * Six, s2 * s3 * s4 * s5 * Five, s3 * s4 * s5 * Four, s4 * s5 * Three, s5 * Two, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id, z4.id, z5.id};
  load->outputs[0].attr.vectorized_strides = {af::Symbol(32), af::Symbol(8), af::Symbol(4), af::Symbol(2), One};
  load->outputs[0].attr.dtype = af::DT_FLOAT;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = af::ComputeType::kComputeElewise;
  store->attr.api.type = af::ApiType::kAPITypeCompute;
  store->attr.api.unit = af::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = z0.id;
  store->outputs[0].attr.vectorized_axis = {z1.id, z2.id, z3.id, z4.id, z5.id};
  store->outputs[0].attr.vectorized_strides = {af::Symbol(32), af::Symbol(8), af::Symbol(4), af::Symbol(2), One};
  store->outputs[0].attr.dtype = ge::DT_FLOAT;
  store->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(store->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddAxis(z3);
  tiler.AddAxis(z4);
  tiler.AddAxis(z5);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  tiler.AddSizeVar(af::SizeVar(s3));
  tiler.AddSizeVar(af::SizeVar(s4));
  tiler.AddSizeVar(af::SizeVar(s5));
  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;

  codegen::StoreRegApiCall call_0("DataCopyPadExtend");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.inputs.push_back(&x1);

  std::string result;
  call_0.Generate(tpipe, vector<af::AxisId>{}, result);
  EXPECT_EQ(result,
            std::string{"for (int outer_for_0 = 0; outer_for_0 < 8; outer_for_0++) {\nDataCopyPadExtend<float, "
                        "AscendC::PaddingMode::Compact>(local_1[(0 + 0 + "
                        "outer_for_0 * 160)], local_0[outer_for_0 * 32], 2, 2, (2 - 2), 2, {static_cast<uint32_t>(2), "
                        "static_cast<uint32_t>(4), static_cast<uint64_t>(4 * 4), static_cast<uint64_t>(12 * 4), "
                        "static_cast<uint64_t>(8 * 4), "
                        "static_cast<uint64_t>(32 * 4)});\n}\n"});
}

namespace {

void InitDynamicTailStoreNode(const af::AscNodePtr &load, const af::AscNodePtr &store, const af::Expression &width,
                              const std::vector<af::AxisId> &axes) {
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = axes[0];
  load->outputs[0].attr.vectorized_axis = {axes[1], axes[2], axes[3]};
  load->outputs[0].attr.vectorized_strides = {af::Symbol(4) * width, width, One};
  load->outputs[0].attr.dtype = af::DT_FLOAT;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;
  store->attr.api.compute_type = af::ComputeType::kComputeElewise;
  store->attr.api.type = af::ApiType::kAPITypeCompute;
  store->attr.api.unit = af::ComputeUnit::kUnitVector;
  store->attr.sched.loop_axis = axes[0];
  store->outputs[0].attr.vectorized_axis = {axes[1], axes[2], axes[3]};
  store->outputs[0].attr.vectorized_strides = {af::Symbol(4) * width, width, One};
  store->outputs[0].attr.dtype = af::DT_FLOAT;
  store->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  store->outputs[0].attr.mem.tensor_id = 1;
  store->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  store->outputs[0].attr.que.id = 2;
  store->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

void InitDynamicTailTiler(codegen::Tiler &tiler, const af::Expression &width, bool has_tail, bool unknown_actual) {
  tiler.sizes.emplace_back(width, af::Symbol(11));
  if (has_tail) {
    tiler.actual_sizes.emplace_back(width, unknown_actual ? af::Symbol("tile_width_actual") : af::Symbol(4));
  }
}

std::string GenerateStoreWithDynamicTail(const af::Expression &width, bool has_tail, bool unknown_actual = false) {
  af::AscGraph graph("store_dynamic_tail");
  auto s0 = af::Symbol(16);
  auto s1 = af::Symbol(8);
  auto s2 = af::Symbol(4);
  auto z0 = graph.CreateAxis("z0", af::Axis::kAxisTypeTileInner, s0, {}, -1);
  auto z1 = graph.CreateAxis("z1", af::Axis::kAxisTypeTileInner, s1, {}, -1);
  auto z2 = graph.CreateAxis("z2", af::Axis::kAxisTypeTileInner, s2, {}, -1);
  auto z3 = graph.CreateAxis("z3", af::Axis::kAxisTypeTileInner, width, {}, -1);
  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Store store_op("store");
  graph.AddNode(load_op);
  graph.AddNode(store_op);
  const std::vector<af::AxisId> axes = {z0.id, z1.id, z2.id, z3.id};
  const std::vector<af::Expression> repeats = {s0, s1, s2, width};
  const std::vector<af::Expression> strides = {s1 * s2 * width, s2 * width, width, One};
  load_op.x = x_op.y;
  load_op.attr.sched.axis = axes;
  *load_op.y.axis = axes;
  *load_op.y.repeats = repeats;
  *load_op.y.strides = strides;
  store_op.x = load_op.y;
  store_op.ir_attr.SetOffset(af::Symbol(0));
  *store_op.y.axis = axes;
  *store_op.y.repeats = repeats;
  *store_op.y.strides = strides;
  auto load = graph.FindNode("load");
  auto store = graph.FindNode("store");
  InitDynamicTailStoreNode(load, store, width, axes);
  codegen::Tiler tiler;
  for (const auto &axis : {z0, z1, z2, z3}) {
    EXPECT_EQ(tiler.AddAxis(axis), af::SUCCESS);
  }
  InitDynamicTailTiler(tiler, width, has_tail, unknown_actual);
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  EXPECT_EQ(tpipe.AddTensor(load->outputs[0]), af::SUCCESS);
  EXPECT_EQ(tpipe.AddTensor(store->outputs[0]), af::SUCCESS);
  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::StoreRegApiCall call_0("DataCopyPadExtend");
  EXPECT_EQ(call_0.Init(store), 0);
  call_0.inputs.push_back(&x1);
  std::string result;
  EXPECT_EQ(call_0.Generate(tpipe, std::vector<af::AxisId>{}, result), af::SUCCESS);
  return result;
}

}  // namespace

TEST(CodegenKernel, StoreRegApiCall_DynamicTailNonzeroGapUsesNormal) {
  const auto result = GenerateStoreWithDynamicTail(af::Symbol("tile_width"), true);
  EXPECT_NE(result.find("DataCopyPadExtend<float, AscendC::PaddingMode::Normal>("), std::string::npos) << result;
}

TEST(CodegenKernel, StoreRegApiCall_DynamicTailZeroGapKeepsCompact) {
  const auto result = GenerateStoreWithDynamicTail(af::Symbol("tile_width"), false);
  EXPECT_NE(result.find("DataCopyPadExtend<float, AscendC::PaddingMode::Compact>("), std::string::npos) << result;
}

TEST(CodegenKernel, StoreRegApiCall_DynamicTailUnknownGapUsesNormal) {
  const auto result = GenerateStoreWithDynamicTail(af::Symbol("tile_width"), true, true);
  EXPECT_NE(result.find("DataCopyPadExtend<float, AscendC::PaddingMode::Normal>("), std::string::npos) << result;
}
