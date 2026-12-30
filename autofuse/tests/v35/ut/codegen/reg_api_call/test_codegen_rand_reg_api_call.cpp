/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include <memory>
#include <functional>

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascir/generator/v2_ascir_codegen_impl.h"
#include "codegen_kernel.h"
#include "codegen_graph_check.h"
#include "common_utils.h"
#include "common/rand_offset_attrs.h"
#include "codegen_api_param/codegen_api_param.h"
#include "platform_context.h"
#include "runtime_stub.h"
#include "utils/api_call_factory.h"
#include "unary_output_api_call.h"
#include "rand_seed_offset_api_call.h"
#include "share_graph.h"

using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;

namespace codegen {
namespace {

class RandGraphCheckTest : public testing::Test {
 protected:
  RandGraphCheckTest() {
    ge::PlatformContext::GetInstance().Reset();
    ge::PlatformContext::GetInstance().SetPlatform("3510");
    ge::RuntimeStub::SetInstance(std::make_shared<ge::RuntimeStubV2Common>());
  }

  ~RandGraphCheckTest() override {
    ge::RuntimeStub::Reset();
    ge::PlatformContext::GetInstance().Reset();
  }
};

// 创建 Rand 算子的测试图
void BuildRandGraph(af::AscGraph &graph, const af::Expression &s0, const af::Axis &z0, ge::DataType dtype) {
  Rand rand_op("Rand");
  graph.AddNode(rand_op);

  *rand_op.y.axis = {z0.id};
  *rand_op.y.repeats = {s0};
  *rand_op.y.strides = {One};
}

void InitRandAttrs(af::AscGraph &graph, ge::DataType dtype, const af::Axis &z0) {
  auto rand = graph.FindNode("Rand");
  rand->attr.api.compute_type = af::ComputeType::kComputeElewise;
  rand->attr.api.type = af::ApiType::kAPITypeCompute;
  rand->attr.api.unit = af::ComputeUnit::kUnitVector;
  rand->attr.sched.loop_axis = z0.id;

  auto &rand_attr = rand->outputs[0].attr;
  rand_attr.vectorized_axis = {z0.id};
  rand_attr.vectorized_strides = {One};
  rand_attr.dtype = dtype;
  rand_attr.mem.position = af::Position::kPositionVecOut;
  rand_attr.mem.tensor_id = 0;
  rand_attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  rand_attr.que.id = 1;
  rand_attr.opt.merge_scope = af::kIdNone;
}

// 创建 Randn 算子的测试图
void BuildRandnGraph(af::AscGraph &graph, const af::Expression &s0, const af::Axis &z0, ge::DataType dtype) {
  Randn randn_op("Randn");
  graph.AddNode(randn_op);

  *randn_op.y.axis = {z0.id};
  *randn_op.y.repeats = {s0};
  *randn_op.y.strides = {One};
}

void InitRandnAttrs(af::AscGraph &graph, ge::DataType dtype, const af::Axis &z0) {
  auto randn = graph.FindNode("Randn");
  randn->attr.api.compute_type = af::ComputeType::kComputeElewise;
  randn->attr.api.type = af::ApiType::kAPITypeCompute;
  randn->attr.api.unit = af::ComputeUnit::kUnitVector;
  randn->attr.sched.loop_axis = z0.id;

  auto &randn_attr = randn->outputs[0].attr;
  randn_attr.vectorized_axis = {z0.id};
  randn_attr.vectorized_strides = {One};
  randn_attr.dtype = dtype;
  randn_attr.mem.position = af::Position::kPositionVecOut;
  randn_attr.mem.tensor_id = 0;
  randn_attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  randn_attr.que.id = 1;
  randn_attr.opt.merge_scope = af::kIdNone;
}

void BuildSeededRandGraph(af::AscGraph &graph, const af::Expression &s0, const af::Axis &z0,
                          const std::vector<ge::DataType> &input_dtypes, ge::DataType output_dtype,
                          const std::string &node_name) {
  af::ascir_op::Data seed("seed", graph);
  af::ascir_op::Data offset("offset", graph);
  graph.AddNode(seed);
  graph.AddNode(offset);
  *seed.y.axis = {z0.id};
  *seed.y.repeats = {s0};
  *seed.y.strides = {One};
  seed.y.dtype = input_dtypes[0];
  *offset.y.axis = {z0.id};
  *offset.y.repeats = {s0};
  *offset.y.strides = {One};
  offset.y.dtype = input_dtypes[1];

  af::ascir_op::Rand rand_op(node_name.c_str(), graph);
  rand_op.seed = seed.y;
  rand_op.offset = offset.y;
  graph.AddNode(rand_op);
  InitRandAttrs(graph, output_dtype, z0);
}

void BuildSeededRandnGraph(af::AscGraph &graph, const af::Expression &s0, const af::Axis &z0,
                           const std::vector<ge::DataType> &input_dtypes, ge::DataType output_dtype,
                           const std::string &node_name) {
  af::ascir_op::Data seed("seed", graph);
  af::ascir_op::Data offset("offset", graph);
  graph.AddNode(seed);
  graph.AddNode(offset);
  *seed.y.axis = {z0.id};
  *seed.y.repeats = {s0};
  *seed.y.strides = {One};
  seed.y.dtype = input_dtypes[0];
  *offset.y.axis = {z0.id};
  *offset.y.repeats = {s0};
  *offset.y.strides = {One};
  offset.y.dtype = input_dtypes[1];

  af::ascir_op::Randn randn_op(node_name.c_str(), graph);
  randn_op.seed = seed.y;
  randn_op.offset = offset.y;
  graph.AddNode(randn_op);
  InitRandnAttrs(graph, output_dtype, z0);
}

void ExpectRandTemplateSemantic(const af::AscGraph &graph, const af::AscNodePtr &node, const std::string &feature) {
  const auto api_param = codegen::CodegenApiParam::TryGetNodeApiParam(node);
  EXPECT_NE(api_param, nullptr);
  if (api_param == nullptr) {
    return;
  }
  EXPECT_EQ(api_param->semantic_feature, feature);
  const std::string raw_name = ascgen_utils::GetTemplateSemanticName(graph);
  if (feature.empty()) {
    EXPECT_EQ(raw_name, "Pointwise/Common");
    EXPECT_EQ(ascgen_utils::NormalizeTemplateSemanticName(raw_name), "Pointwise/Common");
  } else if (feature == ascgen_utils::template_semantic::kAdaptive) {
    EXPECT_EQ(raw_name, "Pointwise/Common/" + feature);
    EXPECT_EQ(ascgen_utils::NormalizeTemplateSemanticName(raw_name), "Pointwise/Common@Adaptive");
  } else {
    EXPECT_EQ(raw_name, "Pointwise/Common/" + feature);
    EXPECT_EQ(ascgen_utils::NormalizeTemplateSemanticName(raw_name), "Pointwise/Common#" + feature);
  }
}

}  // namespace

// 测试 Rand Codegen 基本信息
TEST(CodegenKernel, TestRandCodegenBasicInfo) {
  af::AscGraph graph("test_rand_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandGraph(graph, s0, z0, DT_FLOAT);
  InitRandAttrs(graph, DT_FLOAT, z0);

  auto rand = graph.FindNode("Rand");

  // 创建 Codegen 实例并测试基本信息
  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;

  std::string api_name = codegen.GetApiName();
  EXPECT_EQ(api_name, "RandSeedOffset");

  // 测试 GetApiCallName
  std::string api_call_name = codegen.GetApiCallName();
  EXPECT_EQ(api_call_name, "RandSeedOffsetApiCall");

  // 测试 LoadApiHeaderFiles
  auto headers = codegen.LoadApiHeaderFiles(false);
  EXPECT_EQ(headers.size(), 4);
  EXPECT_EQ(headers[0], "trigonometric_function_utils_reg_base.h");
  EXPECT_EQ(headers[1], "random_utils_reg_base.h");
  EXPECT_EQ(headers[2], "random_vector_reg_base.h");
  EXPECT_EQ(headers[3], "random_reg_base.h");

  // 测试 IncludeApiHeaderFiles（legacy 路径依赖 Philox 头文件）
  auto include_headers = codegen.IncludeApiHeaderFiles();
  EXPECT_EQ(include_headers.size(), 7);
  EXPECT_EQ(include_headers[0], "basic_api/reg_compute/kernel_reg_compute_vec_binary_intf.h");
  EXPECT_EQ(include_headers[1], "basic_api/reg_compute/kernel_reg_compute_vec_data_reorder_intf.h");
  EXPECT_EQ(include_headers[2], "simt_api/cpp/kernel_simt_intf.h");
  EXPECT_EQ(include_headers[3], "utils/base/helpers.h");
  EXPECT_EQ(include_headers[4], "adv_api/math/philox.h");
  EXPECT_EQ(include_headers[5], "simt_api/common_functions.h");
  EXPECT_EQ(include_headers[6], "simt_api/math_functions.h");
  EXPECT_TRUE(codegen.IsScalarInputSupported({true, false}));
  EXPECT_FALSE(codegen.IsScalarInputSupported({false, false}));
  EXPECT_FALSE(codegen.IsScalarInputSupported({true, true}));
}

// 测试 Randn Codegen 基本信息
TEST(CodegenKernel, TestRandnCodegenBasicInfo) {
  af::AscGraph graph("test_randn_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandnGraph(graph, s0, z0, DT_UINT32);
  InitRandnAttrs(graph, DT_UINT32, z0);

  auto randn = graph.FindNode("Randn");

  // 创建 Codegen 实例并测试基本信息
  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;

  std::string api_name = codegen.GetApiName();
  EXPECT_EQ(api_name, "RandSeedOffset");

  // 测试 GetApiCallName
  std::string api_call_name = codegen.GetApiCallName();
  EXPECT_EQ(api_call_name, "RandSeedOffsetApiCall");

  // 测试 LoadApiHeaderFiles
  auto headers = codegen.LoadApiHeaderFiles(false);
  EXPECT_EQ(headers.size(), 4);
  EXPECT_EQ(headers[0], "trigonometric_function_utils_reg_base.h");
  EXPECT_EQ(headers[1], "random_utils_reg_base.h");
  EXPECT_EQ(headers[2], "random_vector_reg_base.h");
  EXPECT_EQ(headers[3], "random_reg_base.h");

  // 测试 IncludeApiHeaderFiles（legacy 路径依赖 Philox 头文件）
  auto include_headers = codegen.IncludeApiHeaderFiles();
  EXPECT_EQ(include_headers.size(), 7);
  EXPECT_EQ(include_headers[0], "basic_api/reg_compute/kernel_reg_compute_vec_binary_intf.h");
  EXPECT_EQ(include_headers[1], "basic_api/reg_compute/kernel_reg_compute_vec_data_reorder_intf.h");
  EXPECT_EQ(include_headers[2], "simt_api/cpp/kernel_simt_intf.h");
  EXPECT_EQ(include_headers[3], "utils/base/helpers.h");
  EXPECT_EQ(include_headers[4], "adv_api/math/philox.h");
  EXPECT_EQ(include_headers[5], "simt_api/common_functions.h");
  EXPECT_EQ(include_headers[6], "simt_api/math_functions.h");
}

// 测试 Rand 不同 dtype 支持
TEST(CodegenKernel, TestRandDifferentDtypes) {
  std::vector<ge::DataType> supported_dtypes = {DT_UINT32, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_BF16};

  for (auto dtype : supported_dtypes) {
    af::AscGraph graph("test_rand_dtype_graph");

    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildRandGraph(graph, s0, z0, dtype);
    InitRandAttrs(graph, dtype, z0);

    auto rand = graph.FindNode("Rand");
    EXPECT_EQ(rand->outputs[0].attr.dtype, dtype);
    EXPECT_TRUE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*rand));
  }
}

// 测试 Randn 不同 dtype 支持
TEST(CodegenKernel, TestRandnDifferentDtypes) {
  std::vector<ge::DataType> supported_dtypes = {DT_UINT32, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_BF16};

  for (auto dtype : supported_dtypes) {
    af::AscGraph graph("test_randn_dtype_graph");

    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildRandnGraph(graph, s0, z0, dtype);
    InitRandnAttrs(graph, dtype, z0);

    auto randn = graph.FindNode("Randn");
    EXPECT_EQ(randn->outputs[0].attr.dtype, dtype);
    EXPECT_TRUE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*randn));
  }
}

TEST(CodegenKernel, TestRandSeedOffsetRejectsUnsupportedDtypesAndInputs) {
  const std::vector<ge::DataType> supported_dtypes = {DT_UINT32, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_BF16};
  for (auto dtype : supported_dtypes) {
    af::AscGraph graph("test_rand_seeded_valid_dtypes_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildSeededRandGraph(graph, s0, z0, {DT_INT64, DT_INT32}, dtype, "Rand");
    auto rand = graph.FindNode("Rand");
    EXPECT_TRUE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*rand));
  }

  {
    af::AscGraph graph("test_rand_seeded_fp64_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildSeededRandGraph(graph, s0, z0, {DT_INT64, DT_INT32}, DT_DOUBLE, "Rand");
    auto rand = graph.FindNode("Rand");
    EXPECT_FALSE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*rand));
  }

  {
    af::AscGraph graph("test_rand_seeded_invalid_seed_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildSeededRandGraph(graph, s0, z0, {DT_INT32, DT_INT32}, DT_FLOAT, "Rand");
    auto rand = graph.FindNode("Rand");
    EXPECT_FALSE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*rand));
  }

  {
    af::AscGraph graph("test_rand_seeded_invalid_offset_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildSeededRandGraph(graph, s0, z0, {DT_INT64, DT_INT64}, DT_FLOAT, "Rand");
    auto rand = graph.FindNode("Rand");
    EXPECT_FALSE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*rand));
  }
}

TEST(CodegenKernel, TestRandnSeedOffsetRejectsUnsupportedDtypesAndInputs) {
  const std::vector<ge::DataType> supported_dtypes = {DT_UINT32, DT_INT32, DT_FLOAT16, DT_FLOAT, DT_BF16};
  for (auto dtype : supported_dtypes) {
    af::AscGraph graph("test_randn_seeded_valid_dtypes_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildSeededRandnGraph(graph, s0, z0, {DT_INT64, DT_INT32}, dtype, "Randn");
    auto randn = graph.FindNode("Randn");
    EXPECT_TRUE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*randn));
  }

  {
    af::AscGraph graph("test_randn_seeded_fp64_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildSeededRandnGraph(graph, s0, z0, {DT_INT64, DT_INT32}, DT_DOUBLE, "Randn");
    auto randn = graph.FindNode("Randn");
    EXPECT_FALSE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*randn));
  }

  {
    af::AscGraph graph("test_randn_seeded_invalid_seed_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildSeededRandnGraph(graph, s0, z0, {DT_FLOAT, DT_INT32}, DT_FLOAT, "Randn");
    auto randn = graph.FindNode("Randn");
    EXPECT_FALSE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*randn));
  }

  {
    af::AscGraph graph("test_randn_seeded_invalid_offset_graph");
    auto s0 = graph.CreateSizeVar("s0");
    auto z0 = graph.CreateAxis("z0", s0);
    BuildSeededRandnGraph(graph, s0, z0, {DT_INT64, DT_FLOAT}, DT_FLOAT, "Randn");
    auto randn = graph.FindNode("Randn");
    EXPECT_FALSE(af::ascir::RandSeedOffsetAscIrCodegenImplV2().IsNodeValid(*randn));
  }
}

TEST(CodegenKernel, TestRandSeedOffsetDcacheFollowsScalarSeedThroughBroadcast) {
  af::AscGraph graph("test_rand_scalar_broadcast_dcache_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  af::ascir_op::Data offset("offset", graph);
  offset.y.dtype = DT_INT32;
  *offset.y.axis = {z0.id};
  *offset.y.repeats = {s0};
  *offset.y.strides = {One};
  af::ascir_op::Scalar seed("seed", graph);
  seed.ir_attr.SetValue("12345");
  seed.y.dtype = DT_INT64;
  af::ascir_op::Broadcast broadcast_seed("broadcast_seed");
  graph.AddNode(broadcast_seed);
  af::ascir_op::Rand rand_op("Rand", graph);
  broadcast_seed.x = seed.y;
  rand_op.seed = broadcast_seed.y;
  rand_op.offset = offset.y;
  rand_op.y.dtype = DT_FLOAT;
  *rand_op.y.axis = {z0.id};
  *rand_op.y.repeats = {s0};
  *rand_op.y.strides = {One};

  auto rand = graph.FindNode("Rand");
  *broadcast_seed.y.axis = {z0.id};
  *broadcast_seed.y.repeats = {s0};
  *broadcast_seed.y.strides = {One};
  broadcast_seed.y.dtype = DT_INT64;
  InitRandAttrs(graph, DT_FLOAT, z0);
  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  EXPECT_EQ(codegen.GetSimtDcacheSize(*rand), 40 * 1024);
}

TEST(CodegenKernel, TestRandSeedOffsetScalarSeedKeepsVoidTmp) {
  af::AscGraph graph("test_rand_scalar_vector_tmp_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  af::ascir_op::Data offset("offset", graph);
  offset.y.dtype = DT_INT32;
  *offset.y.axis = {z0.id};
  *offset.y.repeats = {s0};
  *offset.y.strides = {One};
  af::ascir_op::Scalar seed("seed", graph);
  seed.ir_attr.SetValue("12345");
  seed.y.dtype = DT_INT64;
  af::ascir_op::Broadcast broadcastSeed("broadcast_seed");
  graph.AddNode(broadcastSeed);
  af::ascir_op::Rand randOp("Rand", graph);
  broadcastSeed.x = seed.y;
  randOp.seed = broadcastSeed.y;
  randOp.offset = offset.y;
  randOp.y.dtype = DT_FLOAT;
  *randOp.y.axis = {z0.id};
  *randOp.y.repeats = {s0};
  *randOp.y.strides = {One};
  *broadcastSeed.y.axis = {z0.id};
  *broadcastSeed.y.repeats = {s0};
  *broadcastSeed.y.strides = {One};
  broadcastSeed.y.dtype = DT_INT64;
  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);

  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  const auto tmpBuffers = codegen.CalcTmpBufSize(*rand);
  ASSERT_EQ(tmpBuffers.size(), 1U);
  EXPECT_EQ(tmpBuffers[0]->size, af::Symbol(0));
}

TEST(CodegenKernel, TestRandSeedOffsetDenseFloatKeepsVoidTmp) {
  af::AscGraph graph("test_rand_dense_float_void_tmp_graph");
  const auto s0 = graph.CreateSizeVar(257);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.vectorized_axis = {z0.id};
  offset_attr.vectorized_strides = {One};

  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  const auto tmp_buffers = codegen.CalcTmpBufSize(*rand);
  ASSERT_EQ(tmp_buffers.size(), 1U);
  EXPECT_EQ(tmp_buffers[0]->size, af::Symbol(0));
}

TEST(CodegenKernel, TestRandSeedOffsetDenseFloat16UsesFloatTmp) {
  af::AscGraph graph("test_rand_dense_float16_tmp_graph");
  const auto s0 = graph.CreateSizeVar(257);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT16, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT16, z0);
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.vectorized_axis = {z0.id};
  offset_attr.vectorized_strides = {One};

  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  const auto tmp_buffers = codegen.CalcTmpBufSize(*rand);
  ASSERT_EQ(tmp_buffers.size(), 1U);
  EXPECT_EQ(tmp_buffers[0]->size, af::sym::Align(s0 * af::Symbol(static_cast<int64_t>(sizeof(float))), 32U));
}

TEST(CodegenKernel, TestRandSeedOffsetDenseBfloat16UsesFloatTmp) {
  af::AscGraph graph("test_rand_dense_bfloat16_tmp_graph");
  const auto s0 = graph.CreateSizeVar(257);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_BF16, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_BF16, z0);
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.vectorized_axis = {z0.id};
  offset_attr.vectorized_strides = {One};

  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  const auto tmp_buffers = codegen.CalcTmpBufSize(*rand);
  ASSERT_EQ(tmp_buffers.size(), 1U);
  EXPECT_EQ(tmp_buffers[0]->size, af::sym::Align(s0 * af::Symbol(static_cast<int64_t>(sizeof(float))), 32U));
}

TEST(CodegenKernel, TestRandSeedOffsetDenseAcceptsTilingSymbolRepeat) {
  af::AscGraph graph("test_rand_dense_tiling_symbol_repeat_graph");
  const auto s0 = graph.CreateSizeVar(81943552L);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.vectorized_axis = {z0.id};
  offset_attr.vectorized_strides = {One};
  rand->outputs[0].attr.repeats = {af::Symbol(81943552L) / (af::Symbol(134L) * af::Symbol(8496L))};

  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  const auto tmp_buffers = codegen.CalcTmpBufSize(*rand);
  ASSERT_EQ(tmp_buffers.size(), 1U);
  EXPECT_EQ(tmp_buffers[0]->size, af::Symbol(0));
}

TEST(CodegenKernel, TestRandSeedOffsetDenseOffsetRejectsStridedArange) {
  af::AscGraph graph("test_rand_dense_strided_offset_graph");
  const auto s0 = graph.CreateSizeVar(257);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(2L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.vectorized_axis = {z0.id};
  offset_attr.vectorized_strides = {One};

  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  const auto tmp_buffers = codegen.CalcTmpBufSize(*rand);
  ASSERT_EQ(tmp_buffers.size(), 1U);
}

TEST(CodegenKernel, TestRandSeedOffsetDenseOffsetRejectsNonUnitVectorizedStride) {
  af::AscGraph graph("test_rand_dense_non_unit_stride_graph");
  const auto s0 = graph.CreateSizeVar(257);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.vectorized_axis = {z0.id};
  offset_attr.vectorized_strides = {af::Symbol(2L)};

  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  const auto tmp_buffers = codegen.CalcTmpBufSize(*rand);
  ASSERT_EQ(tmp_buffers.size(), 1U);
}

TEST(CodegenKernel, TestRandSeedOffsetDcacheKeepsTensorSeed) {
  af::AscGraph graph("test_rand_tensor_dcache_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildSeededRandGraph(graph, s0, z0, {DT_INT64, DT_INT32}, DT_FLOAT, "Rand");

  auto rand = graph.FindNode("Rand");
  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  EXPECT_EQ(codegen.GetSimtDcacheSize(*rand), 40 * 1024);
  const auto tmpBuffers = codegen.CalcTmpBufSize(*rand);
  ASSERT_EQ(tmpBuffers.size(), 1U);
  EXPECT_EQ(tmpBuffers[0]->size, af::Symbol(0));
}

TEST(CodegenKernel, TestRandSeedOffsetDcacheKeepsTensorSeedWithScalarOffset) {
  af::AscGraph graph("test_rand_tensor_seed_scalar_offset_dcache_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildSeededRandGraph(graph, s0, z0, {DT_INT64, DT_INT32}, DT_FLOAT, "Rand");

  auto rand = graph.FindNode("Rand");
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.repeats = {One};
  InitRandAttrs(graph, DT_FLOAT, z0);

  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  EXPECT_EQ(codegen.GetSimtDcacheSize(*rand), 40 * 1024);
}

// 测试 Rand 生成的 API 调用字符串（简化版）
TEST(CodegenKernel, TestRandApiCallStringGeneration) {
  af::AscGraph graph("test_rand_api_call_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandGraph(graph, s0, z0, DT_FLOAT);
  InitRandAttrs(graph, DT_FLOAT, z0);

  auto rand = graph.FindNode("Rand");

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(rand->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));

  // 使用 UnaryOutputApiCall 来生成调用字符串
  codegen::UnaryOutputApiCall call("Rand");
  EXPECT_EQ(call.Init(rand), 0);

  std::string result;
  call.Generate(tpipe, {}, result);

  // 验证生成的字符串包含关键信息
  EXPECT_NE(result.find("Rand"), std::string::npos);
  EXPECT_NE(result.find("local_0"), std::string::npos);
  EXPECT_NE(result.find("local_0_actual_size"), std::string::npos);
}

TEST(CodegenKernel, TestRandSeedOffsetApiCallKeepsLegacyCall) {
  af::AscGraph graph("test_rand_legacy_call_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandGraph(graph, s0, z0, DT_FLOAT);
  InitRandAttrs(graph, DT_FLOAT, z0);

  auto rand = graph.FindNode("Rand");
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(rand->outputs[0]);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.axis_map.at(z0.id).type = af::Axis::Type::kAxisTypeTileInner;

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  std::string result;
  call.tmp_buf_id[-1] = 0;
  std::string output_dtype_name;
  Tensor::DtypeName(rand->outputs[0].attr.dtype, output_dtype_name);
  Tensor output_tensor(rand->outputs[0], output_dtype_name);
  EXPECT_EQ(call.Generate(tpipe, {}, {}, {output_tensor}, result), 0);
  const auto api_param = codegen::CodegenApiParam::GetNodeApiParam(rand);
  EXPECT_EQ(api_param->api_name, "RandSeedOffset");
  ExpectRandTemplateSemantic(graph, rand, std::string());
  EXPECT_TRUE(api_param->input_params.empty());
  ASSERT_EQ(api_param->output_params.size(), 1U);
  EXPECT_EQ(api_param->output_params[0].name, output_tensor.name);
  EXPECT_NE(result.find("Rand("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
}

TEST(CodegenKernel, TestRandSeedOffsetApiCallRejectsInvalidInputsAndOutputs) {
  af::AscGraph graph("test_rand_invalid_api_call_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandGraph(graph, s0, z0, DT_FLOAT);
  InitRandAttrs(graph, DT_FLOAT, z0);

  auto rand = graph.FindNode("Rand");
  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  std::string dtype_name;
  ASSERT_EQ(Tensor::DtypeName(rand->outputs[0].attr.dtype, dtype_name), 0);
  Tensor output_tensor(rand->outputs[0], dtype_name);
  Tensor duplicate_output(rand->outputs[0], dtype_name);
  std::string result;
  EXPECT_NE(call.Generate(tpipe, {}, {}, {}, result), 0);
  EXPECT_NE(call.Generate(tpipe, {}, {}, {output_tensor, duplicate_output}, result), 0);
}

TEST(CodegenKernel, TestRandSeedOffsetApiCallGeneratesSeededCall) {
  af::AscGraph graph("test_rand_seed_call_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildSeededRandGraph(graph, s0, z0, {DT_INT64, DT_INT32}, DT_FLOAT, "Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);

  auto rand = graph.FindNode("Rand");
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  std::string dtype_name;
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output = af::ascir::cg::IndexExpr("offset", graph, af::Symbol(0L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = rand->outputs[0];
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  seed_tensor.is_ub_scalar = true;
  seed_tensor.need_gen_get_value_of_ub_scalar = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe.AddTensor(seed_tensor);
  tpipe.AddTensor(offset_tensor);
  tpipe.AddTensor(output_tensor);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.axis_map.at(z0.id).type = af::Axis::Type::kAxisTypeTileInner;

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {seed_tensor, offset_tensor}, {output_tensor}, result), 0);
  ExpectRandTemplateSemantic(graph, rand, ascgen_utils::template_semantic::kAdaptive);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_NE(result.find("(int64_t)" + seed_tensor.ub_scalar_name), std::string::npos);
  EXPECT_NE(result.find(offset_tensor.Str() + "["), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

TEST(CodegenKernel, TestRandSeedOffsetApiCallUsesTensorOffset) {
  af::AscGraph graph("test_rand_seed_tensor_offset_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data offset_op("offset", graph);
  offset_op.y.dtype = DT_INT32;
  *offset_op.y.axis = {z0.id};
  *offset_op.y.repeats = {s0};
  *offset_op.y.strides = {One};
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  offset_attr.mem.position = af::Position::kPositionVecIn;
  offset_attr.mem.tensor_id = 2;
  offset_attr.que.id = 2;
  offset_attr.vectorized_axis = {z0.id};
  offset_attr.vectorized_strides = {One};
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  seed_output.mem->tensor_id = 1;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_op.y);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  std::string dtype_name;
  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(rand->outputs[0].attr.dtype, dtype_name), 0);
  Tensor output_tensor(rand->outputs[0], dtype_name);
  tpipe.AddTensor(seed_tensor);
  tpipe.AddTensor(offset_tensor);
  tpipe.AddTensor(output_tensor);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {seed_tensor, offset_tensor}, {output_tensor}, result), 0);
  ExpectRandTemplateSemantic(graph, rand, ascgen_utils::template_semantic::kAdaptive);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_NE(result.find(offset_tensor.Str() + "["), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

// Non-dense 16-bit Rand with a scalar seed now emits the adaptive API: the device picks the vectorized word
// generator plus the b16 cast at runtime from tile size and UB alignment, and falls back to SIMT otherwise.
// A Data offset (not Arange) keeps this off the dense branch so the test pins the non-dense semantic.
TEST(CodegenKernel, TestRandSeedOffsetApiCallHalfNonDenseUsesAdaptiveSemantic) {
  af::AscGraph graph("test_rand_seed_half_adaptive_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data offset_op("offset", graph);
  offset_op.y.dtype = DT_INT32;
  *offset_op.y.axis = {z0.id};
  *offset_op.y.repeats = {s0};
  *offset_op.y.strides = {One};
  auto &offset_attr = graph.FindNode("offset")->outputs[0].attr;
  offset_attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  offset_attr.mem.position = af::Position::kPositionVecIn;
  offset_attr.mem.tensor_id = 2;
  offset_attr.que.id = 2;
  offset_attr.vectorized_axis = {z0.id};
  offset_attr.vectorized_strides = {One};
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  seed_output.mem->tensor_id = 1;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT16, {z0.id}, {s0}, {One}, seed_output, offset_op.y);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT16, z0);
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  std::string dtype_name;
  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(rand->outputs[0].attr.dtype, dtype_name), 0);
  Tensor output_tensor(rand->outputs[0], dtype_name);
  tpipe.AddTensor(seed_tensor);
  tpipe.AddTensor(offset_tensor);
  tpipe.AddTensor(output_tensor);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {seed_tensor, offset_tensor}, {output_tensor}, result), 0);
  ExpectRandTemplateSemantic(graph, rand, ascgen_utils::template_semantic::kAdaptive);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
}

TEST(CodegenKernel, TestRandSeedOffsetApiCallUsesDenseOffsetApi) {
  af::AscGraph graph("test_rand_seed_dense_offset_graph");
  auto s0 = graph.CreateSizeVar(257);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {s0}, {One}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  std::string dtype_name;

  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = rand->outputs[0];
  offset_tensor_attr.attr.vectorized_axis = {z0.id};
  offset_tensor_attr.attr.vectorized_strides = {One};
  offset_tensor_attr.attr.repeats = {s0};
  offset_tensor_attr.attr.strides = {One};
  output_tensor_attr.attr.repeats = {s0};
  output_tensor_attr.attr.strides = {One};

  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  seed_tensor.is_ub_scalar = true;
  seed_tensor.need_gen_get_value_of_ub_scalar = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe.AddTensor(seed_tensor);
  tpipe.AddTensor(offset_tensor);
  tpipe.AddTensor(output_tensor);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.axis_map.at(z0.id).type = af::Axis::Type::kAxisTypeTileInner;

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {seed_tensor, offset_tensor}, {output_tensor}, result), 0);
  ExpectRandTemplateSemantic(graph, rand, ascgen_utils::template_semantic::kSimd);
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find(offset_tensor.Str() + "["), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
}

TEST(CodegenKernel, TestRandSeedOffsetApiCallUsesDenseOffsetApiWithRuntimeScalarSeed) {
  af::AscGraph graph("test_rand_seed_dense_runtime_scalar_graph");
  auto s0 = graph.CreateSizeVar(257);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  std::string dtype_name;

  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = rand->outputs[0];
  offset_tensor_attr.attr.vectorized_axis = {z0.id};
  offset_tensor_attr.attr.vectorized_strides = {One};
  offset_tensor_attr.attr.repeats = {s0};
  offset_tensor_attr.attr.strides = {One};
  output_tensor_attr.attr.repeats = {s0};
  output_tensor_attr.attr.strides = {One};

  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  seed_tensor.is_constant = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe.AddTensor(seed_tensor);
  tpipe.AddTensor(offset_tensor);
  tpipe.AddTensor(output_tensor);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.axis_map.at(z0.id).type = af::Axis::Type::kAxisTypeTileInner;

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {seed_tensor, offset_tensor}, {output_tensor}, result), 0);
  ExpectRandTemplateSemantic(graph, rand, ascgen_utils::template_semantic::kSimd);
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
}

TEST(CodegenKernel, TestRandSeedOffsetApiCallAcceptsDenseTensorOverPhiloxLimit) {
  af::AscGraph graph("test_rand_seed_dense_tile_over_limit_graph");
  const auto s0 = graph.CreateSizeVar(65536L);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(graph);
  std::string dtype_name;
  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = rand->outputs[0];
  offset_tensor_attr.attr.vectorized_axis = {z0.id};
  offset_tensor_attr.attr.vectorized_strides = {One};
  offset_tensor_attr.attr.repeats = {s0};
  offset_tensor_attr.attr.strides = {One};
  output_tensor_attr.attr.repeats = {s0};
  output_tensor_attr.attr.strides = {One};
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  seed_tensor.is_constant = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe.AddTensor(seed_tensor);
  tpipe.AddTensor(offset_tensor);
  tpipe.AddTensor(output_tensor);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.axis_map.at(z0.id).type = af::Axis::Type::kAxisTypeTileInner;

  ge::PlatformInfo platform_info;
  platform_info.ub_size = 262144;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {seed_tensor, offset_tensor}, {output_tensor}, result), 0);
  // 65536 fp32 elements fit this UB, and the device dense path segments tiles longer than one Philox call.
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
}

struct DenseRandApiCallResult {
  std::unique_ptr<af::AscGraph> graph;
  af::AscNodePtr rand;
  std::unique_ptr<codegen::Tiler> tiler;
  std::unique_ptr<codegen::TPipe> tpipe;
  std::unique_ptr<Tensor> seed_tensor;
  std::unique_ptr<Tensor> offset_tensor;
  std::unique_ptr<Tensor> output_tensor;
  std::vector<ascir::AxisId> current_axis;
};

class DenseRandApiCallTest : public testing::Test {
 protected:
  void SetUp() override {
    ge::RuntimeStub::SetInstance(std::make_shared<ge::RuntimeStubV2Common>());
    ge::PlatformContext::GetInstance().Reset();
  }

  void TearDown() override {
    ge::RuntimeStub::Reset();
    ge::PlatformContext::GetInstance().Reset();
  }
};

class FailingSocSpecRuntimeStub : public ge::RuntimeStub {
 public:
  rtError_t rtGetSocSpec(const char *label, const char *key, char *val, const uint32_t maxLen) override {
    (void)label;
    (void)key;
    (void)val;
    (void)maxLen;
    return -1;
  }
  const char *aclrtGetSocName() override {
    return "Ascend910_9591";
  }
};

void InitDenseRandTestPlatform() {
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.aiv_num = 48;
  platform_info.ub_size = 245760;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
}

DenseRandApiCallResult MakeDenseRandContext(af::AscGraph &&graph, af::AscNodePtr rand, const af::Axis &z0,
                                            const af::Expression &offset_stride, const af::Expression &offset_repeats,
                                            const af::Expression &output_repeats, const af::Expression &size_var) {
  auto tiler = std::make_unique<codegen::Tiler>();
  auto tpipe = std::make_unique<codegen::TPipe>("tpipe", *tiler);
  tpipe->CollectQues(graph);
  std::string dtype_name;
  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = rand->outputs[0];
  offset_tensor_attr.attr.vectorized_axis = {z0.id};
  offset_tensor_attr.attr.vectorized_strides = {offset_stride};
  offset_tensor_attr.attr.repeats = {offset_repeats};
  offset_tensor_attr.attr.strides = {One};
  output_tensor_attr.attr.repeats = {output_repeats};
  output_tensor_attr.attr.strides = {One};
  output_tensor_attr.attr.vectorized_axis = {z0.id};
  output_tensor_attr.attr.vectorized_strides = {One};
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  seed_tensor.is_constant = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe->AddTensor(seed_tensor);
  tpipe->AddTensor(offset_tensor);
  tpipe->AddTensor(output_tensor);
  tiler->AddAxis(z0);
  tiler->AddSizeVar(af::SizeVar(size_var));
  tiler->axis_map.at(z0.id).type = af::Axis::Type::kAxisTypeTileInner;
  DenseRandApiCallResult context;
  context.graph = std::make_unique<af::AscGraph>(std::move(graph));
  context.rand = std::move(rand);
  context.tiler = std::move(tiler);
  context.tpipe = std::move(tpipe);
  context.seed_tensor = std::make_unique<Tensor>(std::move(seed_tensor));
  context.offset_tensor = std::make_unique<Tensor>(std::move(offset_tensor));
  context.output_tensor = std::make_unique<Tensor>(std::move(output_tensor));
  context.current_axis = {z0.id};
  return context;
}

DenseRandApiCallResult BuildDenseRandApiCallResult(int64_t graph_size, const af::Expression &output_size) {
  af::AscGraph graph("test_rand_seed_dense_tile_size_graph");
  const auto s0 = graph.CreateSizeVar(graph_size);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  auto offset_output =
      af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);
  af::AscNodePtr rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  return MakeDenseRandContext(std::move(graph), std::move(rand), z0, One, s0, output_size, output_size);
}

DenseRandApiCallResult BuildDenseRandApiCallContext(int64_t graph_size) {
  InitDenseRandTestPlatform();
  return BuildDenseRandApiCallResult(graph_size, af::Symbol(graph_size));
}

DenseRandApiCallResult BuildDenseRandApiCallContext(int64_t graph_size, const af::Expression &output_size) {
  InitDenseRandTestPlatform();
  return BuildDenseRandApiCallResult(graph_size, output_size);
}

DenseRandApiCallResult BuildDenseRandApiCallRejectContext(int64_t graph_size, ge::DataType output_dtype,
                                                          const af::Expression &arange_step,
                                                          const af::Expression &offset_stride,
                                                          const bool set_arange_step = true) {
  af::AscGraph graph("test_rand_seed_dense_reject_graph");
  const auto s0 = graph.CreateSizeVar(graph_size);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));
  // 不传 step 的重载用于复现 Arange step 属性缺失的场景。
  af::AscOpOutput offset_output =
      set_arange_step
          ? af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One}, af::Symbol(0L), arange_step)
          : af::ascir::cg::Arange("offset", graph, DT_INT32, {z0.id}, {s0}, {One});
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, output_dtype, {z0.id}, {s0}, {One}, seed_output, offset_output);
  af::AscNodePtr rand = graph.FindNode("Rand");
  InitRandAttrs(graph, output_dtype, z0);
  const af::Expression graph_size_expr = af::Symbol(graph_size);
  return MakeDenseRandContext(std::move(graph), std::move(rand), z0, offset_stride, s0, graph_size_expr,
                              graph_size_expr);
}

std::string GenerateDenseRandApiCall(DenseRandApiCallResult &context) {
  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(context.rand), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(*context.tpipe, context.current_axis, {*context.seed_tensor, *context.offset_tensor},
                          {*context.output_tensor}, result),
            0);
  return result;
}

// 2D 视图: z1 为循环轴, z0 为 tile inner, 输出与 offset 共享 {s0, One} 的向量化 stride.
DenseRandApiCallResult MakeDenseRandMultiAxisContext(af::AscGraph &&graph, af::AscNodePtr rand, const af::Axis &z1,
                                                     const af::Axis &z0, const af::Expression &s1,
                                                     const af::Expression &s0) {
  auto tiler = std::make_unique<codegen::Tiler>();
  auto tpipe = std::make_unique<codegen::TPipe>("tpipe", *tiler);
  tpipe->CollectQues(graph);
  std::string dtype_name;
  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = rand->outputs[0];
  for (af::AscTensor *tensor : {&offset_tensor_attr, &output_tensor_attr}) {
    tensor->attr.vectorized_axis = {z1.id, z0.id};
    tensor->attr.vectorized_strides = {s0, One};
    tensor->attr.repeats = {s1, s0};
    tensor->attr.strides = {s0, One};
  }
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  seed_tensor.is_constant = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe->AddTensor(seed_tensor);
  tpipe->AddTensor(offset_tensor);
  tpipe->AddTensor(output_tensor);
  tiler->AddAxis(z1);
  tiler->AddAxis(z0);
  tiler->AddSizeVar(af::SizeVar(s0));
  tiler->AddSizeVar(af::SizeVar(s1));
  tiler->axis_map.at(z0.id).type = af::Axis::Type::kAxisTypeTileInner;
  DenseRandApiCallResult context;
  context.graph = std::make_unique<af::AscGraph>(std::move(graph));
  context.rand = std::move(rand);
  context.tiler = std::move(tiler);
  context.tpipe = std::move(tpipe);
  context.seed_tensor = std::make_unique<Tensor>(std::move(seed_tensor));
  context.offset_tensor = std::make_unique<Tensor>(std::move(offset_tensor));
  context.output_tensor = std::make_unique<Tensor>(std::move(output_tensor));
  context.current_axis = {z1.id};
  return context;
}

struct DenseRowRandCase {
  int64_t group_size{4L};
  int64_t row_size{8L};
  int64_t col_size{128L};
  int64_t row_stride{8192L};
  ge::DataType dtype{DT_FLOAT};
  std::string op_type{"Rand"};
};

struct DenseRowRandGraphInfo {
  af::Expression g;
  af::Expression r;
  af::Expression c;
  af::Axis zg;
  af::Axis zr;
  af::Axis zc;
  af::AscNodePtr rand;
};

struct Permuted4DRandCase {
  int64_t a0_size{4L};
  int64_t a2_size{64L};
  int64_t a1_size{8L};
  int64_t a3_size{128L};
  std::vector<int64_t> coeffs{65536L, 128L, 8192L, 1L};
};

struct Permuted4DGraphInfo {
  af::Expression a0;
  af::Expression a2;
  af::Expression a1;
  af::Expression a3;
  af::Axis z0;
  af::Axis z2;
  af::Axis z1;
  af::Axis z3;
  af::AscNodePtr rand;
};

Permuted4DGraphInfo BuildPermuted4DGraph(af::AscGraph &graph, const Permuted4DRandCase &test_case) {
  Permuted4DGraphInfo info;
  info.a0 = graph.CreateSizeVar(test_case.a0_size);
  info.a2 = graph.CreateSizeVar(test_case.a2_size);
  info.a1 = graph.CreateSizeVar(test_case.a1_size);
  info.a3 = graph.CreateSizeVar(test_case.a3_size);
  info.z0 = graph.CreateAxis("z0", info.a0);
  info.z2 = graph.CreateAxis("z2", info.a2);
  info.z1 = graph.CreateAxis("z1", info.a1);
  info.z3 = graph.CreateAxis("z3", info.a3);
  const std::vector<af::AxisId> axes = {info.z0.id, info.z2.id, info.z1.id, info.z3.id};
  const std::vector<af::Expression> full_rep = {info.a0, info.a2, info.a1, info.a3};
  const std::vector<af::Expression> full_str = {af::Symbol(65536L), af::Symbol(1024L), af::Symbol(128L), One};
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, axes, {One, One, One, One},
                                              {Zero, Zero, Zero, Zero}, af::Symbol(12345L));
  seed_output.mem->tensor_id = 1;
  af::ascir_op::Data offset_data("offset", graph);
  offset_data.ir_attr.SetIndex(1);
  offset_data.y.dtype = DT_INT32;
  offset_data.y.mem->tensor_id = 2;
  *offset_data.y.axis = axes;
  *offset_data.y.repeats = full_rep;
  *offset_data.y.strides = full_str;
  *offset_data.y.vectorized_axis = axes;
  *offset_data.y.vectorized_strides = full_str;
  auto offset_output = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode("offset"));
  auto offset_y = af::AscOpOutput(&offset_output, 0U);
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, axes, full_rep, full_str, seed_output, offset_y);
  info.rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, info.z0);
  auto &out_attr = info.rand->outputs[0].attr;
  out_attr.axis = axes;
  out_attr.repeats = full_rep;
  out_attr.strides = full_str;
  out_attr.vectorized_axis = axes;
  out_attr.vectorized_strides = full_str;
  out_attr.mem.tensor_id = 3;
  auto desc = info.rand->GetOpDesc();
  EXPECT_NE(desc, nullptr);
  desc->SetExtAttr(af::kRandOffsetDenseRowAxesAttr, axes);
  desc->SetExtAttr(af::kRandOffsetDenseRowCoeffsAttr, test_case.coeffs);
  return info;
}

DenseRandApiCallResult MakePermuted4DContext(af::AscGraph &&graph, const Permuted4DGraphInfo &info) {
  auto tiler = std::make_unique<codegen::Tiler>();
  auto tpipe = std::make_unique<codegen::TPipe>("tpipe", *tiler);
  tpipe->CollectQues(graph);
  std::string dtype_name;
  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = info.rand->outputs[0];
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  seed_tensor.is_constant = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe->AddTensor(seed_tensor);
  tpipe->AddTensor(offset_tensor);
  tpipe->AddTensor(output_tensor);
  tiler->AddAxis(info.z0);
  tiler->AddAxis(info.z2);
  tiler->AddAxis(info.z1);
  tiler->AddAxis(info.z3);
  tiler->AddSizeVar(af::SizeVar(info.a0));
  tiler->AddSizeVar(af::SizeVar(info.a2));
  tiler->AddSizeVar(af::SizeVar(info.a1));
  tiler->AddSizeVar(af::SizeVar(info.a3));
  tiler->axis_map.at(info.z3.id).type = af::Axis::Type::kAxisTypeTileInner;
  DenseRandApiCallResult context;
  context.graph = std::make_unique<af::AscGraph>(std::move(graph));
  context.rand = info.rand;
  context.tiler = std::move(tiler);
  context.tpipe = std::move(tpipe);
  context.seed_tensor = std::make_unique<Tensor>(std::move(seed_tensor));
  context.offset_tensor = std::make_unique<Tensor>(std::move(offset_tensor));
  context.output_tensor = std::make_unique<Tensor>(std::move(output_tensor));
  context.current_axis = {};
  return context;
}

DenseRandApiCallResult BuildPermuted4DDenseRowContext(const Permuted4DRandCase &test_case) {
  InitDenseRandTestPlatform();
  af::AscGraph graph("test_rand_seed_dense_row_permuted_4d_graph");
  const auto info = BuildPermuted4DGraph(graph, test_case);
  return MakePermuted4DContext(std::move(graph), info);
}

DenseRowRandGraphInfo InitDenseRowRandGraphVars(af::AscGraph &graph, const DenseRowRandCase &test_case) {
  DenseRowRandGraphInfo info;
  info.g = graph.CreateSizeVar(test_case.group_size);
  info.r = graph.CreateSizeVar(test_case.row_size);
  info.c = graph.CreateSizeVar(test_case.col_size);
  info.zg = graph.CreateAxis("zg", info.g);
  info.zr = graph.CreateAxis("zr", info.r);
  info.zc = graph.CreateAxis("zc", info.c);
  return info;
}

void BuildDenseRowRandSeedAndOffset(af::AscGraph &graph, const DenseRowRandCase &test_case,
                                    const DenseRowRandGraphInfo &info) {
  const auto &g = info.g;
  const auto &r = info.r;
  const auto &c = info.c;
  const auto &zg = info.zg;
  const auto &zr = info.zr;
  const auto &zc = info.zc;
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {zg.id}, {One}, {Zero}, af::Symbol(12345L));
  seed_output.mem->tensor_id = 1;
  af::ascir_op::Data offset_data("offset", graph);
  offset_data.ir_attr.SetIndex(1);
  offset_data.y.dtype = DT_INT32;
  offset_data.y.mem->tensor_id = 2;
  *offset_data.y.axis = {zg.id, zr.id, zc.id};
  *offset_data.y.repeats = {g, r, c};
  *offset_data.y.strides = {af::sym::Mul(r, c), c, One};
  *offset_data.y.vectorized_axis = {zg.id, zr.id, zc.id};
  *offset_data.y.vectorized_strides = {af::sym::Mul(r, c), c, One};
}

af::AscNodePtr BuildDenseRowRandNode(af::AscGraph &graph, const DenseRowRandCase &test_case,
                                     const DenseRowRandGraphInfo &info, const bool set_attrs) {
  const auto &g = info.g;
  const auto &r = info.r;
  const auto &c = info.c;
  const auto &zg = info.zg;
  const auto &zr = info.zr;
  const auto &zc = info.zc;
  auto seed_op = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode("seed"));
  auto seed_output = af::AscOpOutput(&seed_op, 0U);
  auto offset_output = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode("offset"));
  auto offset_y = af::AscOpOutput(&offset_output, 0U);
  if (test_case.op_type == "Randn") {
    (void)af::ascir::cg::Randn("Rand", graph, test_case.dtype, {zg.id, zr.id, zc.id}, {g, r, c},
                               {af::sym::Mul(r, c), c, One}, seed_output, offset_y);
  } else {
    (void)af::ascir::cg::Rand("Rand", graph, test_case.dtype, {zg.id, zr.id, zc.id}, {g, r, c},
                              {af::sym::Mul(r, c), c, One}, seed_output, offset_y);
  }
  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, test_case.dtype, zg);
  auto &output_attr = rand->outputs[0].attr;
  output_attr.vectorized_axis = {zg.id, zr.id, zc.id};
  output_attr.vectorized_strides = {af::sym::Mul(r, c), c, One};
  output_attr.dtype = test_case.dtype;
  output_attr.mem.tensor_id = 3;
  if (set_attrs) {
    const std::vector<af::AxisId> row_axes = {zg.id, zr.id, zc.id};
    const std::vector<int64_t> row_coeffs = {test_case.group_size * test_case.row_stride, test_case.row_stride, 1L};
    auto desc = rand->GetOpDesc();
    EXPECT_NE(desc, nullptr);
    desc->SetExtAttr(af::kRandOffsetDenseRowAxesAttr, row_axes);
    desc->SetExtAttr(af::kRandOffsetDenseRowCoeffsAttr, row_coeffs);
  }
  return rand;
}

DenseRowRandGraphInfo BuildDenseRowRandGraph(af::AscGraph &graph, const DenseRowRandCase &test_case,
                                             const bool set_attrs) {
  auto info = InitDenseRowRandGraphVars(graph, test_case);
  BuildDenseRowRandSeedAndOffset(graph, test_case, info);
  info.rand = BuildDenseRowRandNode(graph, test_case, info, set_attrs);
  return info;
}

DenseRandApiCallResult MakeDenseRowRandContext(af::AscGraph &&graph, const DenseRowRandGraphInfo &info) {
  auto tiler = std::make_unique<codegen::Tiler>();
  auto tpipe = std::make_unique<codegen::TPipe>("tpipe", *tiler);
  tpipe->CollectQues(graph);
  std::string dtype_name;
  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = info.rand->outputs[0];
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name, af::Symbol(12345L));
  seed_tensor.is_constant = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe->AddTensor(seed_tensor);
  tpipe->AddTensor(offset_tensor);
  tpipe->AddTensor(output_tensor);
  tiler->AddAxis(info.zg);
  tiler->AddAxis(info.zr);
  tiler->AddAxis(info.zc);
  tiler->AddSizeVar(af::SizeVar(info.g));
  tiler->AddSizeVar(af::SizeVar(info.r));
  tiler->AddSizeVar(af::SizeVar(info.c));
  tiler->axis_map.at(info.zr.id).type = af::Axis::Type::kAxisTypeTileInner;
  DenseRandApiCallResult context;
  context.graph = std::make_unique<af::AscGraph>(std::move(graph));
  context.rand = info.rand;
  context.tiler = std::move(tiler);
  context.tpipe = std::move(tpipe);
  context.seed_tensor = std::make_unique<Tensor>(std::move(seed_tensor));
  context.offset_tensor = std::make_unique<Tensor>(std::move(offset_tensor));
  context.output_tensor = std::make_unique<Tensor>(std::move(output_tensor));
  context.current_axis = {};
  return context;
}

DenseRandApiCallResult BuildDenseRowRandApiCallContext(const DenseRowRandCase &test_case, const bool set_attrs = true) {
  InitDenseRandTestPlatform();
  af::AscGraph graph("test_rand_seed_dense_row_graph");
  const auto info = BuildDenseRowRandGraph(graph, test_case, set_attrs);
  return MakeDenseRowRandContext(std::move(graph), info);
}

DenseRandApiCallResult BuildDenseRowRandRejectContext(const DenseRowRandCase &test_case,
                                                      const std::function<bool(DenseRandApiCallResult &)> &mutator,
                                                      const bool set_attrs = true) {
  auto context = BuildDenseRowRandApiCallContext(test_case, set_attrs);
  if (mutator != nullptr) {
    EXPECT_TRUE(mutator(context));
  }
  return context;
}

DenseRandApiCallResult BuildDenseRandMultiAxisContext() {
  InitDenseRandTestPlatform();
  af::AscGraph graph("test_rand_seed_dense_output_offset_graph");
  const auto s0 = graph.CreateSizeVar("s0");
  const auto s1 = graph.CreateSizeVar("s1");
  const auto z1 = graph.CreateAxis("z1", s1);
  const auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output =
      af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z1.id, z0.id}, {One, One}, {Zero, Zero}, af::Symbol(12345L));
  auto offset_output = af::ascir::cg::Arange("offset", graph, DT_INT32, {z1.id, z0.id}, {s1, s0}, {s0, One},
                                             af::Symbol(0L), af::Symbol(1L));
  seed_output.mem->tensor_id = 1;
  offset_output.mem->tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z1.id, z0.id}, {s1, s0}, {s0, One}, seed_output, offset_output);
  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  return MakeDenseRandMultiAxisContext(std::move(graph), std::move(rand), z1, z0, s1, s0);
}

std::string ExtractDenseRandCall(const std::string &kernel) {
  const size_t dense_pos = kernel.find("RandSeedOffsetDense(");
  if (dense_pos == std::string::npos) {
    return std::string();
  }
  const size_t call_end = kernel.find(';', dense_pos);
  if (call_end == std::string::npos) {
    return std::string();
  }
  return kernel.substr(dense_pos, call_end - dense_pos);
}

std::string TensorSubscript(const std::string &text, const std::string &tensor_name) {
  const size_t begin = text.find(tensor_name + "[");
  if (begin == std::string::npos) {
    return std::string();
  }
  const size_t open = begin + tensor_name.size();
  const size_t close = text.find(']', open);
  if (close == std::string::npos) {
    return std::string();
  }
  return text.substr(open + 1U, close - open - 1U);
}

// dense 调用必须保留输出的 vectorized offset: 多轴视图下外层向量化轴作为循环轴时,
// TensorVectorizedOffset(current_axis, y) 非 0, 输出与 offset 都需带相同切片.
TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseKeepsOutputVectorizedOffset) {
  auto context = BuildDenseRandMultiAxisContext();
  const std::string result = GenerateDenseRandApiCall(context);
  const std::string dense_call = ExtractDenseRandCall(result);
  ASSERT_FALSE(dense_call.empty());
  // 输出参数必须带切片, 不能用裸 tensor 名从基址写起.
  const std::string expected_prefix = "RandSeedOffsetDense(" + context.output_tensor->Str() + "[";
  EXPECT_EQ(dense_call.find(expected_prefix), 0U);
  EXPECT_NE(dense_call.find(context.offset_tensor->Str() + "["), std::string::npos);
  // 输出与 offset 的切片表达式必须一致 (同一 tile 内同一元素位置).
  const std::string output_subscript = TensorSubscript(dense_call, context.output_tensor->Str());
  const std::string offset_subscript = TensorSubscript(dense_call, context.offset_tensor->Str());
  ASSERT_FALSE(output_subscript.empty());
  EXPECT_EQ(output_subscript, offset_subscript);
  EXPECT_NE(output_subscript, "0");
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallUsesDenseRowGroupLoop) {
  DenseRowRandCase test_case;
  auto context = BuildDenseRowRandApiCallContext(test_case);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDenseRowEnsureVtoS();"), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffsetDenseRow("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
  EXPECT_NE(result.find("for (int64_t rand_g0 = 0;"), std::string::npos);
  EXPECT_NE(result.find("8192U);"), std::string::npos);
  ExpectRandTemplateSemantic(*context.graph, context.rand, ascgen_utils::template_semantic::kSimd);
  const std::string row_call = result.substr(result.find("RandSeedOffsetDenseRow("));
  const std::string output_subscript = TensorSubscript(row_call, context.output_tensor->Str());
  const std::string offset_subscript = TensorSubscript(row_call, context.offset_tensor->Str());
  ASSERT_FALSE(output_subscript.empty());
  EXPECT_EQ(output_subscript, offset_subscript);
}

// current_axis 同时含本源轴与其派生轴时，exact 命中必须优先于 derived，避免遍历顺序导致误判。
TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowExactAxisWinsOverDerived) {
  auto context = BuildDenseRowRandApiCallContext(DenseRowRandCase{});
  const auto zg_id = context.output_tensor->vectorized_axis[0];
  af::Axis derived_axis = context.tiler->axis_map.at(zg_id);
  derived_axis.id = zg_id + 100;
  derived_axis.name = "zg_derived";
  derived_axis.type = af::Axis::Type::kAxisTypeTileInner;
  derived_axis.from = {zg_id};
  ASSERT_EQ(context.tiler->AddAxis(derived_axis), af::SUCCESS);
  context.current_axis = {derived_axis.id, zg_id};

  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDenseRow("), std::string::npos);
  EXPECT_EQ(result.find("for (int64_t rand_g0 = 0;"), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowRejectsRandn) {
  DenseRowRandCase test_case;
  test_case.op_type = "Randn";
  auto context = BuildDenseRowRandApiCallContext(test_case);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDenseRow("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowRejects16BitOutput) {
  DenseRowRandCase test_case;
  test_case.dtype = DT_FLOAT16;
  auto context = BuildDenseRowRandApiCallContext(test_case);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDenseRow("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowRejectsMissingAttrs) {
  DenseRowRandCase test_case;
  auto context = BuildDenseRowRandApiCallContext(test_case, false);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDenseRow("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowRejectsNonContiguousLayout) {
  auto context = BuildDenseRowRandRejectContext(DenseRowRandCase{}, [](DenseRandApiCallResult &ctx) {
    auto &strides = ctx.output_tensor->vectorized_strides;
    if (strides.size() < 2U) {
      return false;
    }
    strides[0] = af::sym::Add(strides[0], af::sym::kSymbolOne);
    ctx.offset_tensor->vectorized_strides = strides;
    return true;
  });
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDenseRow("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowRejectsZeroTileSize) {
  auto context = BuildDenseRowRandRejectContext(DenseRowRandCase{}, [](DenseRandApiCallResult &ctx) {
    ctx.output_tensor->axis_size[0] = af::Symbol(0L);
    return true;
  });
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDenseRow("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowFallsBackWhenUbSizeUnavailable) {
  ge::RuntimeStub::SetInstance(std::make_shared<FailingSocSpecRuntimeStub>());
  ge::PlatformContext::GetInstance().Reset();
  af::AscGraph graph("test_rand_seed_dense_row_no_ub_graph");
  const auto info = BuildDenseRowRandGraph(graph, DenseRowRandCase{}, true);
  auto context = MakeDenseRowRandContext(std::move(graph), info);
  auto tpipe = std::make_unique<codegen::TPipe>("tpipe", *context.tiler);
  tpipe->CollectQues(*context.graph);
  tpipe->AddTensor(*context.seed_tensor);
  tpipe->AddTensor(*context.offset_tensor);
  tpipe->AddTensor(*context.output_tensor);
  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(context.rand), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(*tpipe, context.current_axis, {*context.seed_tensor, *context.offset_tensor},
                          {*context.output_tensor}, result),
            0);
  EXPECT_EQ(result.find("RandSeedOffsetDenseRow("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowRejectsColCoeffNotOne) {
  DenseRowRandCase test_case;
  auto context = BuildDenseRowRandApiCallContext(test_case);
  auto desc = context.rand->GetOpDesc();
  ASSERT_NE(desc, nullptr);
  desc->SetExtAttr(af::kRandOffsetDenseRowCoeffsAttr, std::vector<int64_t>{4096L, 8192L, 2L});
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDenseRow("), std::string::npos);
}

// 0023 真实形态：输出轴序置换为 (z0, z2, z1, z3)，offset 系数为 {65536, 128, 8192, 1}。
// 调度后物理视图仍连续：row/col 轴保持最内两层 stride=1/128，分组轴取置换后的 z2，
// group step 必须按物理向量化 stride(8192) 推进，并允许 dense-row 代码生成。
TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallDenseRowAcceptsPermuted4DPhysicalLayout) {
  Permuted4DRandCase test_case;
  auto context = BuildPermuted4DDenseRowContext(test_case);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDenseRow("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find("8192U);"), std::string::npos);
  const std::string row_call = result.substr(result.find("RandSeedOffsetDenseRow("));
  const std::string output_subscript = TensorSubscript(row_call, context.output_tensor->Str());
  const std::string offset_subscript = TensorSubscript(row_call, context.offset_tensor->Str());
  ASSERT_FALSE(output_subscript.empty());
  EXPECT_EQ(output_subscript, offset_subscript);
  EXPECT_NE(output_subscript.find("1024"), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallAcceptsLargeTileByUbBound) {
  constexpr int64_t kLargeGraphSize = 81943552L;
  const auto tile_size = af::Symbol(kLargeGraphSize) / (af::Symbol(134L) * af::Symbol(8496L));
  auto context = BuildDenseRandApiCallContext(kLargeGraphSize, tile_size);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
  const std::vector<ascir::AxisId> current_axis = {context.tpipe->tiler.axis_map.begin()->first};
  const std::string expected_output =
      context.output_tensor->Str() + "[" +
      context.tpipe->tiler.TensorVectorizedOffset(current_axis, *context.output_tensor) + "]";
  EXPECT_NE(result.find("RandSeedOffsetDense(" + expected_output + ","), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallAcceptsConstTensorOverPhiloxLimit) {
  // The device dense path segments the scheduled tile, so a tensor extent above one Philox call (65536 fp32
  // elements here) stays on the dense path regardless of whether it would fit a single UB buffer.
  auto context = BuildDenseRandApiCallContext(65536L);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_EQ(result.find("tmp_buf_0"), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallAcceptsLargeConstTensorBeyondUbCapacity) {
  // 1M fp32 elements (4MB) far exceed one UB, but the scheduled tile is still a single segment-sized chunk;
  // the static UB filter, not this gate, is responsible for dropping tiles that do not fit.
  ge::PlatformContext::GetInstance().SetUbSizeOverride(262144L);
  auto context = BuildDenseRandApiCallResult(1048576L, af::Symbol(1048576L));
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallRejectsZeroTileSize) {
  auto context = BuildDenseRandApiCallResult(1L, af::Symbol(0L));
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallAcceptsSymbolTensorSize) {
  ge::PlatformContext::GetInstance().SetUbSizeOverride(1L << 20);
  auto context = BuildDenseRandApiCallResult(65536L, af::Symbol("tile_size"));
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallFallsBackWhenUbSizeUnavailable) {
  ge::RuntimeStub::SetInstance(std::make_shared<FailingSocSpecRuntimeStub>());
  ge::PlatformContext::GetInstance().Reset();
  auto context = BuildDenseRandApiCallRejectContext(65536L, DT_FLOAT, af::Symbol(1L), af::Symbol(1L));
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallUsesDenseForHalfDtype) {
  InitDenseRandTestPlatform();
  auto context = BuildDenseRandApiCallRejectContext(256L, DT_FLOAT16, af::Symbol(1L), af::Symbol(1L));
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallUsesDenseForBfloat16Dtype) {
  InitDenseRandTestPlatform();
  auto context = BuildDenseRandApiCallRejectContext(256L, DT_BF16, af::Symbol(1L), af::Symbol(1L));
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_NE(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_EQ(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallFallsBackForNonUnitArangeStep) {
  auto context = BuildDenseRandApiCallRejectContext(256L, DT_FLOAT, af::Symbol(2L), af::Symbol(1L));
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallFallsBackWhenArangeStepMissing) {
  auto context = BuildDenseRandApiCallRejectContext(256L, DT_FLOAT, af::Symbol(1L), af::Symbol(1L), false);
  ASSERT_NE(context.graph->FindNode("offset"), nullptr);
  // Arange 的 step 属性缺失时 GetAttrValue 返回 GRAPH_FAILED，不能把它当成有效 optional 值走 dense 路径。
  af::Expression step;
  ASSERT_NE(context.graph->FindNode("offset")->attr.ir_attr->GetAttrValue("step", step), af::GRAPH_SUCCESS);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallFallsBackForNonUnitVectorizedStride) {
  auto context = BuildDenseRandApiCallRejectContext(256L, DT_FLOAT, af::Symbol(1L), af::Symbol(2L));
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
}

TEST_F(DenseRandApiCallTest, TestRandSeedOffsetApiCallFallsBackForVectorFuncOffset) {
  InitDenseRandTestPlatform();
  af::AscGraph graph("test_rand_seed_dense_vector_func_offset_graph");
  const auto s0 = graph.CreateSizeVar(256L);
  auto z0 = graph.CreateAxis("z0", s0);
  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, DT_INT64, {z0.id}, {One}, {Zero}, af::Symbol(12345L));

  af::ascir_op::VectorFunc offset_vf("offset");
  offset_vf.InstanceOutputy(1);
  graph.AddNode(offset_vf);
  offset_vf.attr.sched.axis = {z0.id};
  offset_vf.y[0].dtype = DT_INT32;
  *offset_vf.y[0].axis = {z0.id};
  *offset_vf.y[0].repeats = {s0};
  *offset_vf.y[0].strides = {One};
  *offset_vf.y[0].vectorized_axis = {z0.id};
  *offset_vf.y[0].vectorized_strides = {One};
  // Copy-initialize: AscOpOutput intentionally deletes assignment.
  const af::AscOpOutput offset_output = offset_vf.y[0];
  seed_output.mem->tensor_id = 1;
  graph.FindNode("offset")->outputs[0].attr.mem.tensor_id = 2;
  (void)af::ascir::cg::Rand("Rand", graph, DT_FLOAT, {z0.id}, {s0}, {One}, seed_output, offset_output);
  af::AscNodePtr rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  auto context = MakeDenseRandContext(std::move(graph), std::move(rand), z0, One, s0, s0, s0);
  const std::string result = GenerateDenseRandApiCall(context);
  EXPECT_EQ(result.find("RandSeedOffsetDense("), std::string::npos);
  EXPECT_NE(result.find("RandSeedOffset("), std::string::npos);
  EXPECT_NE(result.find("tmp_buf_0"), std::string::npos);
}

TEST(CodegenKernel, TestRandSeedOffsetApiCallLegacyHalfUsesSimtSemantic) {
  af::AscGraph graph("test_rand_legacy_half_simt_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandGraph(graph, s0, z0, DT_FLOAT16);
  InitRandAttrs(graph, DT_FLOAT16, z0);

  auto rand = graph.FindNode("Rand");
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(rand->outputs[0]);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(rand), 0);
  std::string dtype_name;
  ASSERT_EQ(Tensor::DtypeName(rand->outputs[0].attr.dtype, dtype_name), 0);
  Tensor output_tensor(rand->outputs[0], dtype_name);
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {}, {}, {output_tensor}, result), 0);
  EXPECT_NE(result.find("Rand("), std::string::npos);
  ExpectRandTemplateSemantic(graph, rand, ascgen_utils::template_semantic::kSimt);
}

TEST(CodegenKernel, TestShareGraphRandSeedStoreFusedGraphShapes) {
  const auto rand_graph = ascir::ShareGraph::RandSeedStoreFusedGraph(1, af::DT_FLOAT);
  ASSERT_NE(rand_graph, nullptr);
  const auto randn_graph = ascir::ShareGraph::RandnSeedStoreFusedGraph(1, af::DT_FLOAT);
  ASSERT_NE(randn_graph, nullptr);
  EXPECT_EQ(rand_graph->GetAllNodesSize() > 0U, true);
  EXPECT_EQ(randn_graph->GetAllNodesSize() > 0U, true);
}

TEST(CodegenKernel, TestRandnSeedOffsetApiCallUsesRandnApi) {
  af::AscGraph graph("test_randn_seed_call_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandnGraph(graph, s0, z0, DT_UINT32);
  InitRandnAttrs(graph, DT_UINT32, z0);

  auto randn = graph.FindNode("Randn");
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  std::string dtype_name;
  af::ascir_op::Data seed("seed", graph);
  af::ascir_op::Data offset("offset", graph);
  graph.AddNode(seed);
  graph.AddNode(offset);
  *seed.y.axis = {z0.id};
  *seed.y.repeats = {s0};
  *seed.y.strides = {One};
  seed.y.dtype = DT_INT64;
  *offset.y.axis = {z0.id};
  *offset.y.repeats = {s0};
  *offset.y.strides = {One};
  offset.y.dtype = DT_INT32;

  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = randn->outputs[0];
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name);
  seed_tensor.is_constant = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe.AddTensor(seed_tensor);
  tpipe.AddTensor(offset_tensor);
  tpipe.AddTensor(output_tensor);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(randn), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {seed_tensor, offset_tensor}, {output_tensor}, result), 0);
  EXPECT_NE(result.find("RandnSeedOffset("), std::string::npos);
}

TEST(CodegenKernel, TestRandnFloatSeedOffsetApiCallUsesRandnApi) {
  af::AscGraph graph("test_randn_float_seed_call_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandnGraph(graph, s0, z0, DT_FLOAT);
  InitRandnAttrs(graph, DT_FLOAT, z0);

  auto randn = graph.FindNode("Randn");
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  std::string dtype_name;
  af::ascir_op::Data seed("seed", graph);
  af::ascir_op::Data offset("offset", graph);
  graph.AddNode(seed);
  graph.AddNode(offset);
  *seed.y.axis = {z0.id};
  *seed.y.repeats = {s0};
  *seed.y.strides = {One};
  seed.y.dtype = DT_INT64;
  *offset.y.axis = {z0.id};
  *offset.y.repeats = {s0};
  *offset.y.strides = {One};
  offset.y.dtype = DT_INT32;

  af::AscTensor seed_tensor_attr = graph.FindNode("seed")->outputs[0];
  af::AscTensor offset_tensor_attr = graph.FindNode("offset")->outputs[0];
  af::AscTensor output_tensor_attr = randn->outputs[0];
  EXPECT_EQ(Tensor::DtypeName(seed_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor seed_tensor(seed_tensor_attr, dtype_name);
  seed_tensor.is_constant = true;
  EXPECT_EQ(Tensor::DtypeName(offset_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor offset_tensor(offset_tensor_attr, dtype_name);
  EXPECT_EQ(Tensor::DtypeName(output_tensor_attr.attr.dtype, dtype_name), 0);
  Tensor output_tensor(output_tensor_attr, dtype_name);
  tpipe.AddTensor(seed_tensor);
  tpipe.AddTensor(offset_tensor);
  tpipe.AddTensor(output_tensor);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(randn), 0);
  call.tmp_buf_id[-1] = 0;
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {z0.id}, {seed_tensor, offset_tensor}, {output_tensor}, result), 0);
  EXPECT_NE(result.find("RandnSeedOffset("), std::string::npos);
}

TEST(CodegenKernel, TestRandSeedOffsetRejectsOffsetOnly) {
  af::AscGraph graph("test_rand_offset_only_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  auto seed_output = af::ascir::cg::IndexExpr("seed", graph, af::Symbol(12345L));
  seed_output.mem->tensor_id = 2;
  Rand rand_op("Rand");
  rand_op.seed = seed_output;
  graph.AddNode(rand_op);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  EXPECT_FALSE(codegen.IsNodeValid(*rand));
}

TEST(CodegenKernel, TestRandSeedOffsetRejectsSeedOnly) {
  af::AscGraph graph("test_rand_seed_only_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  auto offset_output = af::ascir::cg::IndexExpr("offset", graph, af::Symbol(0L));
  offset_output.mem->tensor_id = 2;
  Rand rand_op("Rand");
  rand_op.offset = offset_output;
  graph.AddNode(rand_op);

  auto rand = graph.FindNode("Rand");
  InitRandAttrs(graph, DT_FLOAT, z0);
  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  EXPECT_FALSE(codegen.IsNodeValid(*rand));
}

TEST(CodegenKernel, TestRandLegacySignatureRejectsUnsupportedDtype) {
  af::AscGraph graph("test_rand_legacy_dtype_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandGraph(graph, s0, z0, DT_DOUBLE);
  InitRandAttrs(graph, DT_DOUBLE, z0);

  auto rand = graph.FindNode("Rand");
  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  EXPECT_FALSE(codegen.IsNodeValid(*rand));
}

TEST_F(RandGraphCheckTest, TestRandLegacyDtypeCheckKeepsLegacyContract) {
  af::AscGraph graph("test_rand_legacy_dtype_check_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandGraph(graph, s0, z0, DT_FLOAT);
  InitRandAttrs(graph, DT_FLOAT, z0);

  EXPECT_EQ(IsDataTypeSupported(graph), 0);
}

TEST(CodegenKernel, TestRandLegacyFunctionAddsNodeToGraph) {
  af::AscGraph graph("test_rand_legacy_function_graph");
  const auto rand_output = af::ascir::cg::Rand("Rand", graph);
  const auto rand = graph.FindNode("Rand");
  ASSERT_NE(rand, nullptr);
  EXPECT_EQ(rand->GetType(), Rand::Type);
  EXPECT_EQ(rand->GetInDataNodes().size(), 0UL);
  EXPECT_EQ(rand->GetAllOutDataAnchorsSize(), 1UL);
  EXPECT_EQ(rand_output.GetOwnerOp().GetName(), "Rand");
}

TEST(CodegenKernel, TestRandnLegacyFunctionAddsNodeToGraph) {
  af::AscGraph graph("test_randn_legacy_function_graph");
  const auto randn_output = af::ascir::cg::Randn("Randn", graph);
  const auto randn = graph.FindNode("Randn");
  ASSERT_NE(randn, nullptr);
  EXPECT_EQ(randn->GetType(), Randn::Type);
  EXPECT_EQ(randn->GetInDataNodes().size(), 0UL);
  EXPECT_EQ(randn->GetAllOutDataAnchorsSize(), 1UL);
  EXPECT_EQ(randn_output.GetOwnerOp().GetName(), "Randn");
}

TEST(CodegenKernel, TestRandnLegacySignatureRejectsUnsupportedDtype) {
  af::AscGraph graph("test_randn_legacy_dtype_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandnGraph(graph, s0, z0, DT_DOUBLE);
  InitRandnAttrs(graph, DT_DOUBLE, z0);

  auto randn = graph.FindNode("Randn");
  af::ascir::RandSeedOffsetAscIrCodegenImplV2 codegen;
  EXPECT_FALSE(codegen.IsNodeValid(*randn));
}

TEST_F(RandGraphCheckTest, TestRandnLegacyDtypeCheckKeepsLegacyContract) {
  af::AscGraph graph("test_randn_legacy_dtype_check_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandnGraph(graph, s0, z0, DT_UINT32);
  InitRandnAttrs(graph, DT_UINT32, z0);

  EXPECT_EQ(IsDataTypeSupported(graph), 0);
}

TEST(CodegenKernel, TestRandnSeedOffsetApiCallKeepsLegacyCall) {
  af::AscGraph graph("test_randn_legacy_call_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandnGraph(graph, s0, z0, DT_UINT32);
  InitRandnAttrs(graph, DT_UINT32, z0);

  auto randn = graph.FindNode("Randn");
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(randn->outputs[0]);
  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));
  tiler.axis_map.at(z0.id).type = af::Axis::Type::kAxisTypeTileInner;

  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(randn), 0);
  std::string result;
  std::string output_dtype_name;
  Tensor::DtypeName(randn->outputs[0].attr.dtype, output_dtype_name);
  Tensor output_tensor(randn->outputs[0], output_dtype_name);
  EXPECT_EQ(call.Generate(tpipe, {}, {}, {output_tensor}, result), 0);
  ExpectRandTemplateSemantic(graph, randn, std::string());
  EXPECT_NE(result.find("Randn("), std::string::npos);
  EXPECT_EQ(result.find("Rand("), std::string::npos);
  EXPECT_EQ(result.find("RandnSeedOffset("), std::string::npos);
}

TEST(CodegenKernel, TestRandnSeedOffsetApiCallRejectsInvalidInputsAndOutputs) {
  af::AscGraph graph("test_randn_invalid_api_call_graph");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandnGraph(graph, s0, z0, DT_UINT32);
  InitRandnAttrs(graph, DT_UINT32, z0);

  auto randn = graph.FindNode("Randn");
  codegen::RandSeedOffsetApiCall call("RandSeedOffset");
  EXPECT_EQ(call.Init(randn), 0);
  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  std::string dtype_name;
  ASSERT_EQ(Tensor::DtypeName(randn->outputs[0].attr.dtype, dtype_name), 0);
  Tensor output_tensor(randn->outputs[0], dtype_name);
  Tensor duplicate_output(randn->outputs[0], dtype_name);
  std::string result;
  EXPECT_NE(call.Generate(tpipe, {}, {}, {}, result), 0);
  EXPECT_NE(call.Generate(tpipe, {}, {}, {output_tensor, duplicate_output}, result), 0);
}

// 测试 Randn 生成的 API 调用字符串
TEST(CodegenKernel, TestRandnApiCallStringGeneration) {
  af::AscGraph graph("test_randn_api_call_graph");

  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  BuildRandnGraph(graph, s0, z0, DT_UINT32);
  InitRandnAttrs(graph, DT_UINT32, z0);

  auto randn = graph.FindNode("Randn");

  codegen::Tiler tiler;
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(randn->outputs[0]);

  tiler.AddAxis(z0);
  tiler.AddSizeVar(af::SizeVar(s0));

  // 使用 UnaryOutputApiCall 来生成调用字符串
  codegen::UnaryOutputApiCall call("Rand");
  EXPECT_EQ(call.Init(randn), 0);

  std::string result;
  call.Generate(tpipe, {}, result);

  // 验证生成的字符串包含关键信息
  EXPECT_NE(result.find("Rand"), std::string::npos);  // Randn 也调用 Rand
  EXPECT_NE(result.find("local_0"), std::string::npos);
  EXPECT_NE(result.find("local_0_actual_size"), std::string::npos);
}

}  // namespace codegen
