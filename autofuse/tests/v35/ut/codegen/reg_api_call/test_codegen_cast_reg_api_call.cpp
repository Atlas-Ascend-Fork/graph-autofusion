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
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common_utils.h"
#include "utils/api_call_factory.h"
#include "cast_v2_api_call.h"
#include "ascir/generator/v2_ascir_codegen_impl.h"
#include "ascir_node_param/ascir_node_param.h"
#include "floor_to_int_api_call.h"
#include "round_to_int_api_call.h"
#include "trunc_to_int_api_call.h"

using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;

namespace {
template <typename OpT, typename ApiCallT>
void BuildToIntCvStageGraph(af::AscGraph &graph, const std::string &api_name, const af::Expression &s0,
                            const af::Expression &s1, const af::Axis &z0, const af::Axis &z1) {
  Data x_op("x", graph);
  Load load_op("load");
  OpT to_int_op(api_name.c_str());
  graph.AddNode(load_op);
  graph.AddNode(to_int_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  to_int_op.x = load_op.y;
  *to_int_op.y.axis = {z0.id, z1.id};
  *to_int_op.y.repeats = {s0, s1};
  *to_int_op.y.strides = {s1, One};
}

void InitToIntCvStageAttrs(af::AscGraph &graph, const std::string &api_name, const af::Expression &s1,
                           const af::Axis &z0, const af::Axis &z1) {
  auto load = graph.FindNode("load");
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load->outputs[0].attr.vectorized_strides = {s1, One};
  load->outputs[0].attr.dtype = af::DT_FLOAT16;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto to_int = graph.FindNode(api_name.c_str());
  to_int->attr.api.compute_type = af::ComputeType::kComputeElewise;
  to_int->attr.api.type = af::ApiType::kAPITypeCompute;
  to_int->attr.api.unit = af::ComputeUnit::kUnitVector;
  to_int->attr.sched.loop_axis = z0.id;
  to_int->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  to_int->outputs[0].attr.vectorized_strides = {s1, One};
  to_int->outputs[0].attr.dtype = af::DT_INT32;
  to_int->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  to_int->outputs[0].attr.mem.tensor_id = 1;
  to_int->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  to_int->outputs[0].attr.que.id = 2;
  to_int->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

void InitToIntCvStageTpipe(codegen::TPipe &tpipe, codegen::Tiler &tiler, const af::AscNodePtr &load,
                           const af::AscNodePtr &to_int, const af::Expression &s0, const af::Expression &s1,
                           const af::Axis &z0, const af::Axis &z1) {
  tpipe.cv_fusion_type = ascir::CubeTemplateType::kUBFuse;
  tpipe.is_inductor = false;
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(to_int->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
}

template <typename OpT, typename ApiCallT>
void ExpectToIntCvStageUsesDtypeAwareStrides(const std::string &api_name, const std::string &round_mode) {
  af::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  BuildToIntCvStageGraph<OpT, ApiCallT>(graph, api_name, s0, s1, z0, z1);
  InitToIntCvStageAttrs(graph, api_name, s1, z0, z1);

  auto load = graph.FindNode("load");
  auto to_int = graph.FindNode(api_name.c_str());
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  InitToIntCvStageTpipe(tpipe, tiler, load, to_int, s0, s1, z0, z1);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  ApiCallT call(api_name);
  EXPECT_EQ(call.Init(to_int), 0);
  call.api_call_context.stage = codegen::ComputeStage::kCVFuseStage1;
  call.inputs.push_back(&x1);

  std::string result;
  EXPECT_EQ(call.Generate(tpipe, std::vector<af::AxisId>{z0.id}, result), 0);
  EXPECT_EQ(result,
            "local_1_actual_size = curAivM * ((curAivN + 8 - 1) / 8 * 8);\n"
            "AscendC::Cast(local_1[0], local_0[0], " +
                round_mode +
                ", {ConvertToUint32(curAivM), ConvertToUint32(curAivN)}, "
                "{ConvertToUint32(((curAivN + 8 - 1) / 8 * 8)), ConvertToUint32(1)}, "
                "{ConvertToUint32(((curAivN + 16 - 1) / 16 * 16)), ConvertToUint32(1)});\n");
}
}  // namespace

TEST(ToIntApiCallTest, RoundToIntCvStageUsesDtypeAwareStrides) {
  ExpectToIntCvStageUsesDtypeAwareStrides<RoundToInt, RoundToIntApiCall>("RoundToInt", "AscendC::RoundMode::CAST_RINT");
}

TEST(ToIntApiCallTest, TruncToIntCvStageUsesDtypeAwareStrides) {
  ExpectToIntCvStageUsesDtypeAwareStrides<TruncToInt, TruncToIntApiCall>("TruncToInt",
                                                                         "AscendC::RoundMode::CAST_TRUNC");
}

TEST(ToIntApiCallTest, FloorToIntCvStageUsesDtypeAwareStrides) {
  ExpectToIntCvStageUsesDtypeAwareStrides<FloorToInt, FloorToIntApiCall>("FloorToInt",
                                                                         "AscendC::RoundMode::CAST_FLOOR");
}

TEST(CastV2ApiCallTest, CastV2ApiCall_Zero_Stride) {
  af::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Cast cast_op("cast");
  graph.AddNode(load_op);
  graph.AddNode(cast_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id};
  *load_op.y.repeats = {s0, One, s2};
  *load_op.y.strides = {s2, Zero, One};
  cast_op.x = load_op.y;
  *cast_op.y.axis = {z0.id, z1.id, z2.id};
  *cast_op.y.repeats = {s0, One, s2};
  *cast_op.y.strides = {s2, Zero, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;

  auto size = af::GetSizeByDataType(af::DT_FLOAT16);
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  load->outputs[0].attr.vectorized_strides = {Zero, One};
  load->outputs[0].attr.dtype = af::DT_FLOAT;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto cast = graph.FindNode("cast");
  cast->attr.api.compute_type = af::ComputeType::kComputeElewise;
  cast->attr.api.type = af::ApiType::kAPITypeCompute;
  cast->attr.api.unit = af::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  cast->outputs[0].attr.vectorized_strides = {Zero, One};
  cast->outputs[0].attr.dtype = af::DT_INT16;
  cast->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 1;
  cast->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 2;
  cast->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  std::vector<af::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::CastV2ApiCall call("CastExtend");
  EXPECT_EQ(call.Init(cast), 0);
  call.inputs.push_back(&x1);

  std::string result;
  call.Generate(tpipe, current_axis, result);
  EXPECT_EQ(result, std::string{"CastExtend(local_1[0], local_0[0], {ConvertToUint32(local_0_actual_size)}, "
                                "{ConvertToUint32(1)}, {ConvertToUint32(1)});\n"});

  const auto params = ascir_param::GetAscirNodeParams(cast);
  ASSERT_NE(params, nullptr);
  const auto *cast_params = std::get_if<ascir_param::CastNodeParams>(&params->specific_params);
  ASSERT_NE(cast_params, nullptr);
  ASSERT_EQ(cast_params->output_dims.size(), 1U);
  ASSERT_EQ(cast_params->output_strides.size(), 1U);
  ASSERT_EQ(cast_params->input_strides.size(), 1U);
  EXPECT_STREQ(cast_params->output_dims[0].Serialize().get(), "s2");
  EXPECT_STREQ(cast_params->output_strides[0].Serialize().get(), "1");
  EXPECT_STREQ(cast_params->input_strides[0].Serialize().get(), "1");
}

namespace {
void BuildCastCvUbFuseGraph(af::AscGraph &graph, const af::Expression &s0, const af::Expression &s1, const af::Axis &z0,
                            const af::Axis &z1, const af::Expression &output_stride0);
}  // namespace

TEST(CastV2ApiCallTest, CastV2ApiCallTwoDimension) {
  af::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  BuildCastCvUbFuseGraph(graph, s0, s1, z0, z1, s1 + s1);

  auto load = graph.FindNode("load");
  auto size = af::GetSizeByDataType(af::DT_FLOAT16);
  auto stride = af::sym::Align(z1.size, 32 / size);
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load->outputs[0].attr.vectorized_strides = {stride, One};
  load->outputs[0].attr.dtype = af::DT_FLOAT16;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto cast = graph.FindNode("cast");
  auto size1 = af::GetSizeByDataType(af::DT_FLOAT);
  auto stride1 = af::sym::Align(z1.size, 32 / size1);
  cast->attr.api.compute_type = af::ComputeType::kComputeElewise;
  cast->attr.api.type = af::ApiType::kAPITypeCompute;
  cast->attr.api.unit = af::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  cast->outputs[0].attr.vectorized_strides = {stride1, One};
  cast->outputs[0].attr.dtype = af::DT_FLOAT;
  cast->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 1;
  cast->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 2;
  cast->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  std::vector<af::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::CastV2ApiCall call("CastExtend");
  EXPECT_EQ(call.Init(cast), 0);
  call.inputs.push_back(&x1);

  std::string result;
  call.Generate(tpipe, current_axis, result);
  EXPECT_EQ(result,
            std::string{"CastExtend(local_1[0], local_0[0], {ConvertToUint32(t->s0), ConvertToUint32(t->s1)}, "
                        "{ConvertToUint32(((8 * Ceiling((Rational(1 , 8) * t->s1))))/(1)), ConvertToUint32(1)}, "
                        "{ConvertToUint32(((16 * Ceiling((Rational(1 , 16) * t->s1))))/(1)), ConvertToUint32(1)});\n"});

  const auto params = ascir_param::GetAscirNodeParams(cast);
  ASSERT_NE(params, nullptr);
  const auto *cast_params = std::get_if<ascir_param::CastNodeParams>(&params->specific_params);
  ASSERT_NE(cast_params, nullptr);
  ASSERT_EQ(cast_params->output_dims.size(), 2U);
  ASSERT_EQ(cast_params->output_strides.size(), 2U);
  ASSERT_EQ(cast_params->input_strides.size(), 2U);
  EXPECT_STREQ(cast_params->output_dims[0].Serialize().get(), "s0");
  EXPECT_STREQ(cast_params->output_dims[1].Serialize().get(), "s1");
  EXPECT_STREQ(cast_params->output_strides[0].Serialize().get(), "(8 * Ceiling((Rational(1 , 8) * s1)))");
  EXPECT_STREQ(cast_params->output_strides[1].Serialize().get(), "1");
  EXPECT_STREQ(cast_params->input_strides[0].Serialize().get(), "(16 * Ceiling((Rational(1 , 16) * s1)))");
  EXPECT_STREQ(cast_params->input_strides[1].Serialize().get(), "1");
}

namespace {
void BuildCastCvUbFuseGraph(af::AscGraph &graph, const af::Expression &s0, const af::Expression &s1, const af::Axis &z0,
                            const af::Axis &z1, const af::Expression &output_stride0) {
  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Cast cast_op("cast");
  graph.AddNode(load_op);
  graph.AddNode(cast_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, s1};
  *load_op.y.strides = {s1, One};
  cast_op.x = load_op.y;
  *cast_op.y.axis = {z0.id, z1.id};
  *cast_op.y.repeats = {s0, s1};
  *cast_op.y.strides = {output_stride0, One};
}

void InitCastCvUbFuseAttrs(af::AscGraph &graph, const af::Expression &s1, const af::Axis &z0, const af::Axis &z1) {
  auto load = graph.FindNode("load");
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  load->outputs[0].attr.vectorized_strides = {s1, One};
  load->outputs[0].attr.dtype = af::DT_FLOAT16;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto cast = graph.FindNode("cast");
  cast->attr.api.compute_type = af::ComputeType::kComputeElewise;
  cast->attr.api.type = af::ApiType::kAPITypeCompute;
  cast->attr.api.unit = af::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z0.id, z1.id};
  cast->outputs[0].attr.vectorized_strides = {s1, One};
  cast->outputs[0].attr.dtype = af::DT_FLOAT;
  cast->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 1;
  cast->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 2;
  cast->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

void InitCastCvUbFuseTpipe(codegen::TPipe &tpipe, codegen::Tiler &tiler, const af::AscNodePtr &load,
                           const af::AscNodePtr &cast, const af::Expression &s0, const af::Expression &s1,
                           const af::Axis &z0, const af::Axis &z1) {
  tpipe.cv_fusion_type = ascir::CubeTemplateType::kUBFuse;
  tpipe.is_inductor = false;
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
}
}  // namespace

TEST(CastV2ApiCallTest, CastV2ApiCallCvUbFuseUsesDtypeAlignedStrides) {
  af::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  BuildCastCvUbFuseGraph(graph, s0, s1, z0, z1, s1);
  InitCastCvUbFuseAttrs(graph, s1, z0, z1);

  auto load = graph.FindNode("load");
  auto cast = graph.FindNode("cast");

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  InitCastCvUbFuseTpipe(tpipe, tiler, load, cast, s0, s1, z0, z1);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::CastV2ApiCall call("CastExtend");
  EXPECT_EQ(call.Init(cast), 0);
  call.api_call_context.stage = codegen::ComputeStage::kCVFuseStage1;
  call.inputs.push_back(&x1);

  std::string result;
  call.Generate(tpipe, std::vector<af::AxisId>{z0.id}, result);
  EXPECT_EQ(result, std::string{"local_1_actual_size = curAivM * ((curAivN + 8 - 1) / 8 * 8);\n"
                                "CastExtend(local_1[0], local_0[0], {ConvertToUint32(curAivM), "
                                "ConvertToUint32(curAivN)}, {ConvertToUint32(((curAivN + 8 - 1) / 8 * 8)), "
                                "ConvertToUint32(1)}, {ConvertToUint32(((curAivN + 16 - 1) / 16 * 16)), "
                                "ConvertToUint32(1)});\n"});
}

TEST(CastV2ApiCallTest, CastV2ApiCallThreeDimension) {
  af::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Cast cast_op("cast");
  graph.AddNode(load_op);
  graph.AddNode(cast_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id};
  *load_op.y.repeats = {s0, s1, s2};
  *load_op.y.strides = {s1 * s2, s2, One};
  cast_op.x = load_op.y;
  *cast_op.y.axis = {z0.id, z1.id, z2.id};
  *cast_op.y.repeats = {s0, s1, s2};
  *cast_op.y.strides = {s1 * s2 + s1 * s2 + s1 * s2, s2 + s2, One};

  auto load = graph.FindNode("load");
  auto size = af::GetSizeByDataType(af::DT_FLOAT16);
  auto stride = af::sym::Align(z2.size, 32 / size);
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id, z2.id};
  load->outputs[0].attr.vectorized_strides = {stride * z1.size, stride, One};
  load->outputs[0].attr.dtype = af::DT_FLOAT16;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto cast = graph.FindNode("cast");
  auto size1 = af::GetSizeByDataType(af::DT_FLOAT);
  auto stride1 = af::sym::Align(z2.size, 32 / size1);
  cast->attr.api.compute_type = af::ComputeType::kComputeElewise;
  cast->attr.api.type = af::ApiType::kAPITypeCompute;
  cast->attr.api.unit = af::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z0.id, z1.id, z2.id};
  cast->outputs[0].attr.vectorized_strides = {stride1 * z1.size + stride1 * z1.size, stride1, One};
  cast->outputs[0].attr.dtype = af::DT_FLOAT;
  cast->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 1;
  cast->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 2;
  cast->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  std::vector<af::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::CastV2ApiCall call("CastExtend");
  EXPECT_EQ(call.Init(cast), 0);
  call.inputs.push_back(&x1);

  std::string result;
  call.Generate(tpipe, current_axis, result);
  EXPECT_EQ(result,
            std::string{
                "for(int outer_for_0 = 0; outer_for_0 < t->s0; outer_for_0++) {\nCastExtend(local_1[outer_for_0 * ((16 "
                "* Ceiling((Rational(1 , 8) * t->s2)) * t->s1))/(1)], local_0[outer_for_0 * ((16 * Ceiling((Rational(1 "
                ", 16) * t->s2)) * t->s1))/(1)], {ConvertToUint32(t->s1), ConvertToUint32(t->s2)}, "
                "{ConvertToUint32(((8 * Ceiling((Rational(1 , 8) * t->s2))))/(1)), ConvertToUint32(1)}, "
                "{ConvertToUint32(((16 * Ceiling((Rational(1 , 16) * t->s2))))/(1)), ConvertToUint32(1)});\n\n}\n"});

  const auto params = ascir_param::GetAscirNodeParams(cast);
  ASSERT_NE(params, nullptr);
  const auto *cast_params = std::get_if<ascir_param::CastNodeParams>(&params->specific_params);
  ASSERT_NE(cast_params, nullptr);
  ASSERT_EQ(cast_params->output_dims.size(), 2U);
  EXPECT_STREQ(cast_params->output_dims[0].Serialize().get(), "(s0 * s1)");
  EXPECT_STREQ(cast_params->output_dims[1].Serialize().get(), "s2");
}

TEST(CastV2ApiCallTest, CastV2ApiCall_Offset) {
  af::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Cast cast_op("cast");
  graph.AddNode(load_op);
  graph.AddNode(cast_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id};
  *load_op.y.repeats = {s0, s1, s2};
  *load_op.y.strides = {s1 * s2, s2, One};
  cast_op.x = load_op.y;
  *cast_op.y.axis = {z0.id, z1.id, z2.id};
  *cast_op.y.repeats = {s0, s1, s2};
  *cast_op.y.strides = {s1 * s2, s2, One};

  auto load = graph.FindNode("load");
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;

  auto size = af::GetSizeByDataType(af::DT_FLOAT16);
  auto stride = af::sym::Align(z2.size, 32 / size);
  load->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  load->outputs[0].attr.vectorized_strides = {stride, One};
  load->outputs[0].attr.dtype = af::DT_FLOAT;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto cast = graph.FindNode("cast");
  cast->attr.api.compute_type = af::ComputeType::kComputeElewise;
  cast->attr.api.type = af::ApiType::kAPITypeCompute;
  cast->attr.api.unit = af::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
  cast->outputs[0].attr.vectorized_strides = {stride, One};
  cast->outputs[0].attr.dtype = af::DT_INT16;
  cast->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 1;
  cast->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 2;
  cast->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  std::vector<af::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::CastV2ApiCall call("CastExtend");
  EXPECT_EQ(call.Init(cast), 0);
  call.inputs.push_back(&x1);

  std::string result;
  call.Generate(tpipe, current_axis, result);
  EXPECT_EQ(result,
            std::string{"CastExtend(local_1[0], local_0[0], {ConvertToUint32(t->s1), ConvertToUint32(t->s2)}, "
                        "{ConvertToUint32(((16 * Ceiling((Rational(1 , 16) * t->s2))))/(1)), ConvertToUint32(1)}, "
                        "{ConvertToUint32(((16 * Ceiling((Rational(1 , 16) * t->s2))))/(1)), ConvertToUint32(1)});\n"});
}

TEST(CastV2ApiCallTest, CastV2ApiCallThreeDimensionNotSupportNormal) {
  af::AscGraph graph("test_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x_op("x", graph);
  Load load_op("load");
  af::ascir_op::Cast cast_op("cast");
  graph.AddNode(load_op);
  graph.AddNode(cast_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load_op.y.axis = {z0.id, z1.id, z2.id};
  *load_op.y.repeats = {s0, s1, s2};
  *load_op.y.strides = {s1 * s2, s2, One};
  cast_op.x = load_op.y;
  *cast_op.y.axis = {z0.id, z1.id, z2.id};
  *cast_op.y.repeats = {s0, s1, s2};
  *cast_op.y.strides = {s1 * s2 + s1 * s2 + s1 * s2, s2 + s2, One};

  auto load = graph.FindNode("load");
  auto size = af::GetSizeByDataType(af::DT_INT64);
  auto stride = af::sym::Align(z2.size, 32 / size);
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load->attr.sched.loop_axis = z0.id;
  load->outputs[0].attr.vectorized_axis = {z0.id, z1.id, z2.id};
  load->outputs[0].attr.vectorized_strides = {stride * z1.size, stride, One};
  load->outputs[0].attr.dtype = af::DT_INT64;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.tensor_id = 0;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.que.id = 1;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto cast = graph.FindNode("cast");
  auto size1 = af::GetSizeByDataType(af::DT_UINT8);
  auto stride1 = af::sym::Align(z2.size, 32 / size1);
  cast->attr.api.compute_type = af::ComputeType::kComputeElewise;
  cast->attr.api.type = af::ApiType::kAPITypeCompute;
  cast->attr.api.unit = af::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z0.id, z1.id, z2.id};
  cast->outputs[0].attr.vectorized_strides = {stride1 * z1.size + stride1 * z1.size, stride1, One};
  cast->outputs[0].attr.dtype = af::DT_UINT8;
  cast->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 1;
  cast->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 2;
  cast->outputs[0].attr.opt.merge_scope = af::kIdNone;

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(load->outputs[0]);
  tpipe.AddTensor(cast->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddAxis(z1);
  tiler.AddAxis(z2);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.AddSizeVar(af::SizeVar(s1));
  tiler.AddSizeVar(af::SizeVar(s2));
  std::vector<af::AxisId> current_axis;
  current_axis.push_back(z0.id);

  codegen::ApiTensor x1;
  x1.id = load->outputs[0].attr.mem.tensor_id;
  codegen::CastV2ApiCall call("CastExtend");
  EXPECT_EQ(call.Init(cast), 0);
  call.inputs.push_back(&x1);

  std::string result;
  call.Generate(tpipe, current_axis, result);
  std::cout << "=============search me============" << "\n";
  std::cout << result << "\n";
  EXPECT_EQ(result,
            std::string{
                "for(int outer_for_0 = 0; outer_for_0 < t->s0; outer_for_0++) {\nCastExtend(local_1[outer_for_0 * ((64 "
                "* Ceiling((Rational(1 , 32) * t->s2)) * t->s1))/(1)], local_0[outer_for_0 * ((4 * Ceiling((Rational(1 "
                ", 4) * t->s2)) * t->s1))/(1)], {ConvertToUint32(t->s1), ConvertToUint32(t->s2)}, "
                "{ConvertToUint32(((32 * Ceiling((Rational(1 , 32) * t->s2))))/(1)), ConvertToUint32(1)}, "
                "{ConvertToUint32(((4 * Ceiling((Rational(1 , 4) * t->s2))))/(1)), ConvertToUint32(1)});\n\n}\n"});
}

TEST(CastV2ApiCallTest, CastV2ApiCall_WithMaskMode) {
  std::vector<std::tuple<af::DataType, af::DataType, std::string>> x_y_max_size_list = {
      // x_dtype, y_dtype, max_dtype_size
      std::make_tuple(af::DT_UINT8, af::DT_FLOAT16, "2"),

      std::make_tuple(af::DT_INT64, af::DT_FLOAT, "8"),   std::make_tuple(af::DT_INT64, af::DT_INT32, "8"),

      std::make_tuple(af::DT_FLOAT16, af::DT_FLOAT, "4"), std::make_tuple(af::DT_FLOAT16, af::DT_INT32, "4"),
      std::make_tuple(af::DT_FLOAT16, af::DT_INT16, "2"), std::make_tuple(af::DT_FLOAT16, af::DT_INT8, "2"),
      std::make_tuple(af::DT_FLOAT16, af::DT_UINT8, "2"), std::make_tuple(af::DT_FLOAT16, af::DT_INT4, "2"),

      std::make_tuple(af::DT_FLOAT, af::DT_FLOAT16, "4"), std::make_tuple(af::DT_FLOAT, af::DT_INT64, "8"),
      std::make_tuple(af::DT_FLOAT, af::DT_INT32, "4"),   std::make_tuple(af::DT_FLOAT, af::DT_INT16, "4"),
      std::make_tuple(af::DT_FLOAT, af::DT_BF16, "4"),

      std::make_tuple(af::DT_INT4, af::DT_FLOAT16, "2"),

      std::make_tuple(af::DT_INT16, af::DT_FLOAT16, "2"), std::make_tuple(af::DT_INT16, af::DT_FLOAT, "4"),

      std::make_tuple(af::DT_INT32, af::DT_FLOAT, "4"),   std::make_tuple(af::DT_INT32, af::DT_INT64, "8"),
      std::make_tuple(af::DT_INT32, af::DT_INT16, "4"),   std::make_tuple(af::DT_INT32, af::DT_FLOAT16, "4"),

      std::make_tuple(af::DT_FLOAT16, af::DT_FLOAT, "4"), std::make_tuple(af::DT_FLOAT16, af::DT_INT32, "4"),
  };
  for (const auto &t : x_y_max_size_list) {
    af::AscGraph graph("test_graph");
    std::string max_size = std::get<2>(t);
    auto s0 = graph.CreateSizeVar("s0");
    auto s1 = graph.CreateSizeVar("s1");
    auto s2 = graph.CreateSizeVar("s2");
    auto z0 = graph.CreateAxis("z0", s0);
    auto z1 = graph.CreateAxis("z1", s1);
    auto z2 = graph.CreateAxis("z2", s2);

    Data x_op("x", graph);
    Load load_op("load");
    af::ascir_op::Cast cast_op("cast");
    graph.AddNode(load_op);
    graph.AddNode(cast_op);

    load_op.x = x_op.y;
    load_op.attr.sched.axis = {z0.id, z1.id, z2.id};
    *load_op.y.axis = {z0.id, z1.id, z2.id};
    *load_op.y.repeats = {s0, s1, s2};
    *load_op.y.strides = {s1 * s2, s2, One};
    cast_op.x = load_op.y;
    *cast_op.y.axis = {z0.id, z1.id, z2.id};
    *cast_op.y.repeats = {s0, s1, s2};
    *cast_op.y.strides = {s1 * s2, s2, One};

    auto load = graph.FindNode("load");
    load->attr.api.compute_type = af::ComputeType::kComputeLoad;
    load->attr.api.type = af::ApiType::kAPITypeCompute;
    load->attr.api.unit = af::ComputeUnit::kUnitMTE2;
    load->attr.sched.loop_axis = z0.id;

    auto size = af::GetSizeByDataType(af::DT_FLOAT16);
    auto stride = af::sym::Align(z2.size, 32 / size);
    load->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
    load->outputs[0].attr.vectorized_strides = {stride, One};
    load->outputs[0].attr.dtype = std::get<0>(t);
    load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
    load->outputs[0].attr.mem.tensor_id = 0;
    load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
    load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    load->outputs[0].attr.que.id = 1;
    load->outputs[0].attr.opt.merge_scope = af::kIdNone;

    auto cast = graph.FindNode("cast");
    cast->attr.api.compute_type = af::ComputeType::kComputeElewise;
    cast->attr.api.type = af::ApiType::kAPITypeCompute;
    cast->attr.api.unit = af::ComputeUnit::kUnitVector;
    cast->attr.sched.loop_axis = z0.id;
    cast->outputs[0].attr.vectorized_axis = {z1.id, z2.id};
    cast->outputs[0].attr.vectorized_strides = {stride, One};
    cast->outputs[0].attr.dtype = std::get<1>(t);
    cast->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
    cast->outputs[0].attr.mem.tensor_id = 1;
    cast->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    cast->outputs[0].attr.que.id = 2;
    cast->outputs[0].attr.opt.merge_scope = af::kIdNone;

    codegen::Tiler tiler;
    codegen::TPipe tpipe("tpipe", tiler);

    tpipe.AddTensor(load->outputs[0]);
    tpipe.AddTensor(cast->outputs[0]);

    tiler.AddAxis(z0);
    tiler.AddAxis(z1);
    tiler.AddAxis(z2);
    tiler.AddSizeVar(af::SizeVar(s0));
    tiler.AddSizeVar(af::SizeVar(s1));
    tiler.AddSizeVar(af::SizeVar(s2));
    std::vector<af::AxisId> current_axis;
    current_axis.push_back(z0.id);

    codegen::ApiTensor x1;
    x1.id = load->outputs[0].attr.mem.tensor_id;
    codegen::CastV2ApiCall call("Cast");
    EXPECT_EQ(call.Init(cast), 0);
    call.inputs.push_back(&x1);

    std::string result;
    call.Generate(tpipe, current_axis, result);
    std::string expect =
        "Cast(local_1[0], local_0[0], {ConvertToUint32(t->s1), ConvertToUint32(t->s2)}, {ConvertToUint32(((16 * "
        "Ceiling((Rational(1 , 16) * t->s2))))/(1)), ConvertToUint32(1)}, {ConvertToUint32(((16 * Ceiling((Rational(1 "
        ", 16) * t->s2))))/(1)), ConvertToUint32(1)});\n";
    EXPECT_EQ(result, expect);
  }
}

namespace {
// 构造 Scalar(常量 half 标量) -> Cast 的一维图，返回 cast 节点；cast 输出 dtype 由 out_dtype 指定。
af::AscNodePtr BuildConstScalarCastGraph(af::AscGraph &graph, const af::Expression &s0, const af::Axis &z0,
                                         af::DataType out_dtype, ge::DataType in_dtype = ge::DT_FLOAT16) {
  af::ascir_op::Scalar scalar_op("scalar", graph);
  af::ascir_op::Cast cast_op("cast");
  graph.AddNode(scalar_op);
  graph.AddNode(cast_op);
  scalar_op.ir_attr.SetValue("0");
  scalar_op.y.dtype = in_dtype;
  // 广播标量：各轴 size 为 1、stride 为 0
  *scalar_op.y.axis = {z0.id};
  *scalar_op.y.repeats = {One};
  *scalar_op.y.strides = {Zero};
  cast_op.x = scalar_op.y;
  *cast_op.y.axis = {z0.id};
  *cast_op.y.repeats = {s0};
  *cast_op.y.strides = {One};
  auto cast = graph.FindNode("cast");
  auto scalar = graph.FindNode("scalar");
  scalar->outputs[0].attr.vectorized_axis = {z0.id};
  scalar->outputs[0].attr.vectorized_strides = {Zero};
  cast->attr.api.compute_type = af::ComputeType::kComputeElewise;
  cast->attr.api.type = af::ApiType::kAPITypeCompute;
  cast->attr.api.unit = af::ComputeUnit::kUnitVector;
  cast->attr.sched.loop_axis = z0.id;
  cast->outputs[0].attr.vectorized_axis = {z0.id};
  cast->outputs[0].attr.vectorized_strides = {One};
  cast->outputs[0].attr.dtype = out_dtype;
  cast->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  cast->outputs[0].attr.mem.tensor_id = 1;
  cast->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  cast->outputs[0].attr.que.id = 2;
  cast->outputs[0].attr.opt.merge_scope = af::kIdNone;
  return cast;
}

// 常量标量输入 + 指定输出 dtype 的 CastV2ApiCall 生成文本
std::string GenConstScalarCast(af::DataType out_dtype) {
  af::AscGraph graph("test_const_scalar_cast");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  auto cast = BuildConstScalarCastGraph(graph, s0, z0, out_dtype);
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(cast->outputs[0]);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));
  codegen::CastV2ApiCall call("CastExtend");
  EXPECT_EQ(call.Init(cast), 0);
  call.tmp_buf_id[-1] = 0;
  std::string x_dtype_name;
  std::string y_dtype_name;
  codegen::Tensor::DtypeName(ge::DT_FLOAT16, x_dtype_name);
  codegen::Tensor::DtypeName(out_dtype, y_dtype_name);
  codegen::Tensor x_tensor("0", graph.FindNode("scalar")->outputs[0], x_dtype_name, "scalar_0");
  codegen::Tensor y_tensor(cast->outputs[0], y_dtype_name);
  EXPECT_EQ(x_tensor.Init(), 0);
  EXPECT_EQ(y_tensor.Init(), 0);
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {x_tensor}, {y_tensor}, result), 0);
  return result;
}
}  // namespace

TEST(CastV2ApiCallTest, CastV2ApiCallConstScalarToInt4DuplicatesToTmpThenCast) {
  const std::string result = GenConstScalarCast(ge::DT_INT4);
  // int4x2_t 不支持 static_cast<int4x2_t>(scalar)，常量需先 Duplicate 成 half 广播到 tmp 再 CastExtend。
  std::string expect =
      "Duplicate(tmp_buf_0.template ReinterpretCast<half>()[0], static_cast<half>(0), local_1_actual_size);\n"
      "AscendC::PipeBarrier<PIPE_V>();\n"
      "CastExtend(local_1[(int64_t)z0], tmp_buf_0.template ReinterpretCast<half>()[0], "
      "{ConvertToUint32(local_1_actual_size)}, {ConvertToUint32(1)}, {ConvertToUint32(1)});\n";
  EXPECT_EQ(result, expect);
}

TEST(CastV2ApiCallTest, CastV2ApiCallConstScalarToFloatKeepsDuplicateShortcut) {
  const std::string result = GenConstScalarCast(ge::DT_FLOAT);
  EXPECT_EQ(result, std::string{"Duplicate(local_1[(int64_t)z0], static_cast<float>(0), local_1_actual_size);\n"});
}

TEST(CastV2ApiCallTest, CalcCastTmpSizeV2OnlyForConstScalarToInt4) {
  af::ascir::CastAscIrCodegenImplV2 codegen;
  {
    // 常量 half 广播缓冲：sizeof(half) * 输出元素数，经 GetTmpBuffer 取上限
    af::AscGraph graph("test_cast_tmp_size");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    auto cast = BuildConstScalarCastGraph(graph, s0, z0, ge::DT_INT4);
    const auto tmp_buffers = codegen.CalcTmpBufSize(*cast);
    ASSERT_EQ(tmp_buffers.size(), 1U);
    const auto expect_size = af::ascir::GetTmpBuffer(af::sym::Align(af::Symbol(2) * s0, 32))[0]->size;
    EXPECT_STREQ(tmp_buffers[0]->size.Str().get(), expect_size.Str().get());
  }
  {
    // 非 int4 输出不申请 tmp：常量直接走 Duplicate 捷径
    af::AscGraph graph("test_cast_tmp_size_float");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    auto cast = BuildConstScalarCastGraph(graph, s0, z0, ge::DT_FLOAT);
    EXPECT_TRUE(codegen.CalcTmpBufSize(*cast).empty());
  }
  {
    // 常量 uint8 输入：tmp 按输入 dtype 大小申请（sizeof(uint8) * 输出元素数）
    af::AscGraph graph("test_cast_tmp_size_u8");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    auto cast = BuildConstScalarCastGraph(graph, s0, z0, ge::DT_INT4, ge::DT_UINT8);
    const auto tmp_buffers = codegen.CalcTmpBufSize(*cast);
    ASSERT_EQ(tmp_buffers.size(), 1U);
    const auto expect_size = af::ascir::GetTmpBuffer(af::sym::Align(af::Symbol(1) * s0, 32))[0]->size;
    EXPECT_STREQ(tmp_buffers[0]->size.Str().get(), expect_size.Str().get());
  }
  {
    // int4 输出但输入非常量（Load）：直接 CastExtend，无需 tmp
    af::AscGraph graph("test_cast_tmp_size_load");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    Data x_op("x", graph);
    Load load_op("load");
    af::ascir_op::Cast cast_op("cast");
    graph.AddNode(load_op);
    graph.AddNode(cast_op);
    load_op.x = x_op.y;
    load_op.attr.sched.axis = {z0.id};
    *load_op.y.axis = {z0.id};
    *load_op.y.repeats = {s0};
    *load_op.y.strides = {One};
    cast_op.x = load_op.y;
    *cast_op.y.axis = {z0.id};
    *cast_op.y.repeats = {s0};
    *cast_op.y.strides = {One};
    cast_op.y.dtype = ge::DT_INT4;
    EXPECT_TRUE(codegen.CalcTmpBufSize(*graph.FindNode("cast")).empty());
  }
}
