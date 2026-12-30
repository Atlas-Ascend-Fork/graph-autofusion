/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <vector>

#include "ascir_ops.h"
#include "common/platform_context.h"
#include "v35/att/api_perf_register/indirect_load_perf.h"
#include "gen_model_info/api_perf_register/api_perf_factory.h"
#include "gen_model_info/api_perf_register/ascendc_api_perf.h"
#include "gen_model_info/parser/tuning_space.h"
#include "gen_model_info/expr_gen/pipe_perf_expr.h"
#include "reuse_group_utils/reuse_group_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "indirect_load/indirect_load_layout.h"
#include "indirect_load/indirect_load_simd_metadata.h"
#include "indirect_load/indirect_load_simt_resource_model.h"
#include "indirect_load/indirect_load_template_attrs.h"

namespace att {
namespace {
using ascgen_utils::indirect_load::SimtAddressPolicy;
using ascgen_utils::indirect_load::SimtOffsetWidth;
using ascir_param::IndirectLoadCall;

IndirectLoadCall::View MakeDenseNdView(const std::vector<int64_t> &sizes) {
  IndirectLoadCall::View view;
  int64_t stride = 1;
  std::vector<Expr> strides(sizes.size());
  for (size_t dim = sizes.size(); dim-- > 0U;) {
    strides[dim] = CreateExpr(stride);
    stride *= sizes[dim];
  }
  for (int64_t size : sizes) {
    view.sizes.push_back(CreateExpr(size));
  }
  view.strides = strides;
  return view;
}

IndirectLoadCall::View MakeDenseView(int64_t rows, int64_t columns) {
  IndirectLoadCall::View view;
  view.sizes = {CreateExpr(rows), CreateExpr(columns)};
  view.strides = {CreateExpr(columns), af::sym::kSymbolOne};
  return view;
}

// One direct GM SIMT VF per block on a static dense 2D inner-axis gather.
IndirectLoadCall MakeSimtCall(SimtAddressPolicy policy, af::DataType value, af::DataType index, int64_t rows,
                              int64_t columns, int64_t index_columns, int64_t block_elements) {
  IndirectLoadCall call;
  call.template_id = ascir::TemplateId::kIndirectLoadSimt;
  call.simt.policy = policy;
  call.simt.offset_width = SimtOffsetWidth::kUint32;
  call.is_simt_linear_gather = true;
  call.size_kind = IndirectLoadCall::SizeKind::kBlockInnerExtent;
  call.execution.mode = ascir_param::CacheExecutionMode::kNoGuard;
  call.axis = 1;
  call.input = MakeDenseView(rows, columns);
  call.index = MakeDenseView(rows, index_columns);
  call.output = MakeDenseView(rows, index_columns);
  call.input_dtype = value;
  call.index_dtype = index;
  call.full_size = CreateExpr(block_elements);
  return call;
}

IndirectLoadCall MakeSimdRowCall(af::DataType value, af::DataType index, int64_t rows, int64_t columns,
                                 int64_t index_columns) {
  IndirectLoadCall call;
  call.template_id = ascir::TemplateId::kIndirectLoadSimd;
  call.simd.fallback = ascgen_utils::indirect_load::SimdFallback::kRegisterGather;
  call.size_kind = IndirectLoadCall::SizeKind::kTensorActualSize;
  call.execution.mode = ascir_param::CacheExecutionMode::kNoGuard;
  ascir_param::CacheLoopInfo rows_loop;
  rows_loop.extent = CreateExpr(16);
  call.execution.loops.push_back(rows_loop);
  call.axis = 1;
  call.input = MakeDenseView(rows, columns);
  call.index = MakeDenseView(rows, index_columns);
  call.output = MakeDenseView(rows, index_columns);
  call.input_dtype = value;
  call.index_dtype = index;
  call.full_size = CreateExpr(index_columns);
  call.input_full_size = CreateExpr(columns);
  return call;
}

void ExpectPerfBreakdownItems(const PerfOutputInfo &perf, const char *title, size_t item_count,
                              const std::vector<Expr> &expected) {
  const auto group = std::find_if(perf.perf_breakdowns.begin(), perf.perf_breakdowns.end(),
                                  [title](const auto &item) { return item.title == title; });
  ASSERT_NE(group, perf.perf_breakdowns.end());
  ASSERT_EQ(group->items.size(), item_count);
  for (size_t index = 0U; index < expected.size(); ++index) {
    EXPECT_EQ(group->items[index].expr, expected[index]);
  }
}

void ExpectFirstPerfBreakdownItem(const PerfOutputInfo &perf, const char *title, const Expr &expected) {
  const auto group = std::find_if(perf.perf_breakdowns.begin(), perf.perf_breakdowns.end(),
                                  [title](const auto &item) { return item.title == title; });
  ASSERT_NE(group, perf.perf_breakdowns.end());
  EXPECT_EQ(group->items.front().expr, expected);
}

void ExpectNoPipeOrSkScalarCost(const PerfOutputInfo &perf) {
  EXPECT_TRUE(perf.pipe_res.empty());
  EXPECT_EQ(std::count_if(perf.perf_breakdowns.begin(), perf.perf_breakdowns.end(),
                          [](const auto &group) { return group.title == "IndirectLoad SK scalar cost"; }),
            0);
}

NodeInfo MakeDirectGmEmbeddingOwner(af::AscGraph &graph, SubAxis &loop) {
  auto call = MakeSimtCall(SimtAddressPolicy::kEmbedding, af::DT_FLOAT, af::DT_INT32, 770, 64, 64, 770 * 64);
  call.axis = 0;
  call.input = MakeDenseView(2048, 64);
  call.size_kind = IndirectLoadCall::SizeKind::kEmbeddingRows;
  call.simt_embedding_mte_body_eligible = true;
  call.simt.input_axis_stride = 64;
  af::ascir_op::IndirectLoad gather("owner");
  graph.AddNode(gather);
  NodeInfo owner;
  owner.node_ptr = graph.FindNode("owner");
  owner.name = "owner";
  owner.node_type = kIndirectLoad;
  owner.node_unit = kUnitVector;
  owner.exec_once_per_block = true;
  owner.indirect_load_node_params.calls = {call};
  loop.repeat = CreateExpr(17);
  owner.loop_axes.push_back(&loop);
  return owner;
}

void ExpectCustomParamsIncreasePipes(const IndirectLoadPerfParams &defaults, const IndirectLoadPerfParams &custom,
                                     const IndirectLoadCall &call, const std::vector<TensorShapeInfo> &shapes,
                                     size_t pipes) {
  ascir_param::IndirectLoadNodeParams node_params;
  node_params.calls = {call};
  PerfOutputInfo before;
  PerfOutputInfo after;
  ASSERT_EQ(EvaluateIndirectLoad(shapes, node_params, before, defaults), af::SUCCESS);
  ASSERT_EQ(EvaluateIndirectLoad(shapes, node_params, after, custom), af::SUCCESS);
  ASSERT_EQ(before.pipe_res.size(), pipes);
  ASSERT_EQ(after.pipe_res.size(), pipes);
  for (const auto &pipe : before.pipe_res) {
    EXPECT_NE(after.pipe_res.at(pipe.first).Simplify(), pipe.second.Simplify());
    double before_cycles = 0.0;
    double after_cycles = 0.0;
    if (pipe.second.GetConstValue(before_cycles) && after.pipe_res.at(pipe.first).GetConstValue(after_cycles)) {
      EXPECT_GT(after_cycles, before_cycles);
    }
  }
}

}  // namespace

TEST(IndirectLoadFallbackPerfTest, LocalOutputKeepsLegacyUnitVector) {
  NodeInfo node;
  const auto api = ApiPerfFactory::Instance().Create(kIndirectLoad + "V2");
  ASSERT_NE(api, nullptr);
  PerfOutputInfo perf;
  ASSERT_EQ(api->GetPerfFunc()({}, {TensorShapeInfo{}}, node, perf), af::SUCCESS);
  ASSERT_EQ(perf.pipe_res.size(), 1U);
  ASSERT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
  EXPECT_EQ(perf.pipe_res.at(PipeType::AIV_VEC), af::sym::kSymbolOne);
}

TEST(IndirectLoadFallbackPerfTest, MissingEmissionDoesNotInventGmDirectCall) {
  NodeInfo node;
  const auto api = ApiPerfFactory::Instance().Create(kIndirectLoad + "V2");
  ASSERT_NE(api, nullptr);
  PerfOutputInfo perf;
  EXPECT_NE(api->GetPerfFunc()({}, {}, node, perf), af::SUCCESS);
}

class IndirectLoadExperimentalPerfTest : public testing::Test {
 protected:
  void SetUp() override {
    ge::PlatformContext::GetInstance().SetPlatform("3510");
  }

  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
  }
};

TEST_F(IndirectLoadExperimentalPerfTest, DelegatedUbOutputDoesNotChargeAnotherPipe) {
  NodeInfo node;
  node.indirect_load_node_params.owner = "fused_owner";
  PerfOutputInfo perf;
  ASSERT_EQ(EvaluateIndirectLoad({TensorShapeInfo{}}, node.indirect_load_node_params, perf), af::SUCCESS);
  EXPECT_TRUE(perf.pipe_res.empty());
}

TEST_F(IndirectLoadExperimentalPerfTest, RegisterGatherOnUbChargesOnlyVec) {
  for (const auto value : {af::DT_FLOAT16, af::DT_BF16, af::DT_FLOAT}) {
    for (const auto index : {af::DT_INT32, af::DT_INT64}) {
      auto call = MakeSimdRowCall(value, index, 64, 256, 96);
      call.writes_ub = true;
      NodeInfo node;
      node.indirect_load_node_params.calls = {call};
      TensorShapeInfo tile{};
      tile.repeats = tile.origin_repeats = {CreateExpr(96)};
      tile.strides = {af::sym::kSymbolOne};
      PerfOutputInfo perf;
      ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, perf), af::SUCCESS);
      EXPECT_EQ(perf.pipe_res.size(), 1U);
      EXPECT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
      const auto &vec = perf.pipe_res.at(PipeType::AIV_VEC);
      EXPECT_NE(vec, af::sym::kSymbolOne);
      node.indirect_load_node_params.calls.front().negative_index_support = true;
      PerfOutputInfo negative;
      ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, negative), af::SUCCESS);
      ASSERT_EQ(negative.pipe_res.size(), 1U);
      EXPECT_EQ(af::SymbolicUtils::StaticCheckGt(negative.pipe_res.at(PipeType::AIV_VEC), vec), af::TriBool::kTrue);
    }
  }
}

TEST_F(IndirectLoadExperimentalPerfTest, GroupedSimtClipsTheLastRuntimeBlock) {
  auto call = MakeSimtCall(SimtAddressPolicy::kEmbedding, af::DT_FLOAT, af::DT_INT32, 17, 64, 64, 512);
  call.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
  call.tile_group_elements = 256;
  call.output.sizes[0] = CreateExpr("runtime_rows");
  NodeInfo node;
  node.indirect_load_node_params.calls = {call};
  PerfOutputInfo perf;
  ASSERT_EQ(EvaluateIndirectLoad({}, node.indirect_load_node_params, perf), af::SUCCESS);
  EXPECT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
  const auto rows = CreateExpr("runtime_rows");
  const auto score = std::find_if(perf.perf_breakdowns.begin(), perf.perf_breakdowns.end(),
                                  [](const auto &item) { return item.title == "IndirectLoad grouped SIMT score"; });
  ASSERT_NE(score, perf.perf_breakdowns.end());
  ASSERT_EQ(score->items.size(), 3U);
  EXPECT_EQ(score->items[0].expr.Replace({{rows, CreateExpr(17)}}).Simplify(), CreateExpr(512));
  EXPECT_EQ(score->items[1].expr.Replace({{rows, CreateExpr(17)}}).Simplify(), CreateExpr(3));
  double cycles = 0.0;
  ASSERT_TRUE(perf.pipe_res.at(PipeType::AIV_VEC).Replace({{rows, CreateExpr(17)}}).Simplify().GetConstValue(cycles));
  EXPECT_NEAR(cycles, 900.0 + 0.61 * 512 + 80.0 * 3, 1e-6);
}

TEST_F(IndirectLoadExperimentalPerfTest, GroupedStaticInnerUsesTheCalibratedStageCost) {
  auto call = MakeSimtCall(SimtAddressPolicy::kStaticInner, af::DT_FLOAT16, af::DT_INT32, 49, 129, 47, 576);
  call.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
  call.tile_group_elements = 32;
  NodeInfo node;
  node.indirect_load_node_params.calls = {call};
  PerfOutputInfo perf;
  ASSERT_EQ(ApiPerfFactory::Instance().Create(kIndirectLoad + "V2")->GetPerfFunc()({}, {}, node, perf), af::SUCCESS);
  ASSERT_EQ(perf.pipe_res.size(), 1U);
  double cycles = 0.0;
  ASSERT_TRUE(perf.pipe_res.at(PipeType::AIV_VEC).GetConstValue(cycles));
  EXPECT_NEAR(cycles, 640.0 + 0.34 * 576 + 14.0 * 4, 1e-6);
}

TEST_F(IndirectLoadExperimentalPerfTest, GatherApiChargesOffsetVfWithoutDma) {
  auto call = MakeSimdRowCall(af::DT_FLOAT, af::DT_INT64, 64, 256, 96);
  call.simd.fallback = ascgen_utils::indirect_load::SimdFallback::kGatherApi;
  call.writes_ub = true;
  NodeInfo node;
  node.indirect_load_node_params.calls = {call};
  TensorShapeInfo tile{};
  tile.repeats = tile.origin_repeats = {CreateExpr(96)};
  tile.strides = {af::sym::kSymbolOne};
  PerfOutputInfo perf;
  ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, perf), af::SUCCESS);
  ASSERT_EQ(perf.pipe_res.size(), 1U);
  ASSERT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
  const auto offsets = std::find_if(perf.perf_breakdowns.begin(), perf.perf_breakdowns.end(), [](const auto &group) {
    return group.title == "IndirectLoad GatherApi offset VF";
  });
  ASSERT_NE(offsets, perf.perf_breakdowns.end());
  ASSERT_EQ(offsets->items.size(), 2U);
  EXPECT_EQ(offsets->items[0].expr, CreateExpr(2));
  EXPECT_EQ(offsets->items[1].expr, CreateExpr(1));
}

TEST_F(IndirectLoadExperimentalPerfTest, RankThreePow2HoistsOnlyPositionVectors) {
  using ascgen_utils::indirect_load::SimdFallback;
  for (const auto fallback : {SimdFallback::kRegisterGather, SimdFallback::kGatherApi}) {
    for (const int elements : {32, 96, 160}) {
      auto call = MakeSimdRowCall(af::DT_FLOAT16, af::DT_INT64, 48, 64, elements);
      call.simd.fallback = fallback;
      call.input = MakeDenseNdView({48, 64, 32});
      call.index = call.output = MakeDenseNdView({48, elements / 32, 32});
      call.input_full_size = CreateExpr(2048);
      call.writes_ub = true;
      call.negative_index_support = true;
      NodeInfo node;
      node.indirect_load_node_params.calls = {call};
      TensorShapeInfo tile{};
      tile.repeats = tile.origin_repeats = {CreateExpr(elements)};
      tile.strides = {af::sym::kSymbolOne};
      PerfOutputInfo perf;
      ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, perf), af::SUCCESS);
      ASSERT_EQ(perf.pipe_res.size(), 1U);
      ASSERT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
      const auto address =
          std::find_if(perf.perf_breakdowns.begin(), perf.perf_breakdowns.end(),
                       [](const auto &group) { return group.title == "IndirectLoad SIMD dense address"; });
      ASSERT_NE(address, perf.perf_breakdowns.end());
      EXPECT_EQ(address->items[0].expr, CreateExpr(1));
      EXPECT_EQ(address->items[1].expr, CreateExpr((elements + 63) / 64));
    }
  }
}

TEST_F(IndirectLoadExperimentalPerfTest, RankTwoBf16GatherApiUsesTheSixteenBitCurve) {
  TensorShapeInfo tile{};
  tile.repeats = tile.origin_repeats = {CreateExpr(96)};
  tile.strides = {af::sym::kSymbolOne};
  for (const auto index : {af::DT_INT32, af::DT_INT64}) {
    auto call = MakeSimdRowCall(af::DT_FLOAT16, index, 64, 256, 96);
    call.simd.fallback = ascgen_utils::indirect_load::SimdFallback::kGatherApi;
    call.writes_ub = true;
    NodeInfo node;
    node.indirect_load_node_params.calls = {call};
    PerfOutputInfo fp16;
    ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, fp16), af::SUCCESS);
    node.indirect_load_node_params.calls.front().input_dtype = af::DT_BF16;
    PerfOutputInfo bf16;
    ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, bf16), af::SUCCESS);
    ASSERT_EQ(fp16.pipe_res.size(), 1U);
    ASSERT_EQ(bf16.pipe_res.size(), 1U);
    EXPECT_EQ(
        af::SymbolicUtils::StaticCheckEq(fp16.pipe_res.at(PipeType::AIV_VEC), bf16.pipe_res.at(PipeType::AIV_VEC)),
        af::TriBool::kTrue);
  }
}

TEST_F(IndirectLoadExperimentalPerfTest, SkWindowCountsDescriptorsAcrossAnUnalignedStart) {
  NodeInfo node;
  auto call = MakeSimdRowCall(af::DT_FLOAT, af::DT_INT32, 64, 256, 96);
  call.template_id = ascir::TemplateId::kIndirectLoadSK;
  call.output_offset = CreateExpr(95);
  call.writes_ub = true;
  node.indirect_load_node_params.calls.push_back(call);
  TensorShapeInfo tile{};
  tile.repeats = tile.origin_repeats = {CreateExpr(96)};
  tile.strides = {af::sym::kSymbolOne};
  PerfOutputInfo perf;
  ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, perf), af::SUCCESS);
  ASSERT_NO_FATAL_FAILURE(
      ExpectPerfBreakdownItems(perf, "IndirectLoad SK window", 5U,
                               {CreateExpr(96), CreateExpr(1), CreateExpr(2), CreateExpr(1024), CreateExpr(2048)}));
  EXPECT_EQ(perf.pipe_res.count(PipeType::AIV_MTE2), 1U);
  ASSERT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
  // The VEC owner carries the Gather cost plus the int32 window scalar loop.
  constexpr double kSkScalarSlopeInt32 = 40.66;
  constexpr double kSkScalarHeadInt32 = 20.0;
  double gather_cycles = 0.0;
  ASSERT_TRUE(perf.pipe_res.at(PipeType::AIV_VEC).GetConstValue(gather_cycles));
  EXPECT_NEAR(gather_cycles, 15.0 + 0.1875 * 96.0 + kSkScalarSlopeInt32 * 96.0 + kSkScalarHeadInt32, 1e-6);
  ASSERT_NO_FATAL_FAILURE(ExpectFirstPerfBreakdownItem(perf, "IndirectLoad SK scalar cost",
                                                       CreateExpr(kSkScalarSlopeInt32 * 96.0 + kSkScalarHeadInt32)));
  EXPECT_EQ(perf.pipe_res.count(PipeType::AIV_MTE3), 0U);

  const auto block = CreateExpr("block_index");
  const auto row = CreateExpr("row_index");
  const auto rows_per_block = CreateExpr("rows_per_block");
  const auto aligned = CreateExpr(96) * block * rows_per_block + CreateExpr(96) * row;
  node.indirect_load_node_params.calls.front().output_offset = aligned;
  PerfOutputInfo aligned_perf;
  ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, aligned_perf), af::SUCCESS);
  ASSERT_EQ(aligned_perf.pipe_res.count(PipeType::AIV_MTE2), 1U);
  auto expected_dma = aligned_perf.pipe_res.at(PipeType::AIV_MTE2) * CreateExpr(2);
  expected_dma.Simplify();
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(perf.pipe_res.at(PipeType::AIV_MTE2), expected_dma), af::TriBool::kTrue);

  node.indirect_load_node_params.calls.front().output_offset = aligned + row;
  PerfOutputInfo unknown_perf;
  ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, unknown_perf), af::SUCCESS);
  ExpectNoPipeOrSkScalarCost(unknown_perf);

  auto &negative_call = node.indirect_load_node_params.calls.front();
  negative_call.output_offset = aligned;
  negative_call.negative_index_support = true;
  PerfOutputInfo negative_perf;
  ASSERT_EQ(EvaluateIndirectLoad({tile}, node.indirect_load_node_params, negative_perf), af::SUCCESS);
  ExpectNoPipeOrSkScalarCost(negative_perf);
}

TEST_F(IndirectLoadExperimentalPerfTest, RankTwoEmbeddingFastPathOwnsOnlyDmaForCompleteRows) {
  auto call = MakeSimtCall(SimtAddressPolicy::kEmbedding, af::DT_FLOAT, af::DT_INT32, 770, 64, 64, 770 * 64);
  call.axis = 0;
  call.size_kind = IndirectLoadCall::SizeKind::kEmbeddingRows;
  call.simt_embedding_mte_body_eligible = true;
  call.simt.input_axis_stride = 64;
  NodeInfo node;
  node.indirect_load_node_params.calls = {call};
  PerfOutputInfo perf;
  ASSERT_EQ(EvaluateIndirectLoad({}, node.indirect_load_node_params, perf), af::SUCCESS);
  EXPECT_EQ(perf.pipe_res.count(PipeType::AIV_MTE2), 1U);
  EXPECT_EQ(perf.pipe_res.count(PipeType::AIV_MTE3), 1U);
  ASSERT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
  EXPECT_NE(perf.pipe_res.at(PipeType::AIV_VEC), CreateExpr(0));
  const auto work = std::find_if(perf.perf_breakdowns.begin(), perf.perf_breakdowns.end(), [](const auto &group) {
    return group.title == "IndirectLoad aligned embedding rows";
  });
  ASSERT_NE(work, perf.perf_breakdowns.end());
  const auto blocks = CreateExpr("block_dim");
  EXPECT_EQ(work->items[0].expr.Replace({{blocks, CreateExpr(1)}}).Simplify(), CreateExpr(770));
  EXPECT_EQ(work->items[2].expr.Replace({{blocks, CreateExpr(1)}}).Simplify(), CreateExpr(2));
  EXPECT_EQ(work->items[3].expr.Replace({{blocks, CreateExpr(1)}}).Simplify(), CreateExpr(3));
  EXPECT_EQ(work->items[2].expr.Replace({{blocks, CreateExpr(2)}}).Simplify(), CreateExpr(1));
  auto &emitted = node.indirect_load_node_params.calls.front();
  emitted.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
  emitted.tile_group_elements = 64;
  const auto groups_per_block = CreateExpr("groups_per_block");
  emitted.full_size = groups_per_block * CreateExpr(64);
  PerfOutputInfo grouped;
  ASSERT_EQ(EvaluateIndirectLoad({}, node.indirect_load_node_params, grouped), af::SUCCESS);
  EXPECT_EQ(grouped.pipe_res.count(PipeType::AIV_MTE2), 1U);
  EXPECT_EQ(grouped.pipe_res.count(PipeType::AIV_MTE3), 1U);
  const auto grouped_work =
      std::find_if(grouped.perf_breakdowns.begin(), grouped.perf_breakdowns.end(),
                   [](const auto &item) { return item.title == "IndirectLoad aligned embedding rows"; });
  ASSERT_NE(grouped_work, grouped.perf_breakdowns.end());
  EXPECT_EQ(grouped_work->items[0].expr.Replace({{groups_per_block, CreateExpr(768)}}).Simplify(), CreateExpr(768));
  EXPECT_EQ(grouped_work->items[3].expr.Replace({{groups_per_block, CreateExpr(768)}}).Simplify(), CreateExpr(1));
  EXPECT_EQ(grouped_work->items[0].expr.Replace({{groups_per_block, CreateExpr(800)}}).Simplify(), CreateExpr(770));
  for (const auto pipe : {PipeType::AIV_MTE2, PipeType::AIV_VEC, PipeType::AIV_MTE3}) {
    EXPECT_EQ(grouped.pipe_res.at(pipe).Replace({{groups_per_block, CreateExpr(800)}}).Simplify(),
              perf.pipe_res.at(pipe).Replace({{blocks, CreateExpr(1)}}).Simplify());
  }
  emitted.simt_embedding_mte_body_eligible = false;
  PerfOutputInfo rejected;
  ASSERT_EQ(EvaluateIndirectLoad({}, node.indirect_load_node_params, rejected), af::SUCCESS);
  EXPECT_EQ(rejected.pipe_res.count(PipeType::AIV_VEC), 1U);
}

TEST_F(IndirectLoadExperimentalPerfTest, GraphScoringSkipsUnemittedSkBoundaryLoad) {
  namespace indirect_load = ascgen_utils::indirect_load;
  af::AscGraph graph("sk_boundary_cost");
  af::ascir_op::Load input("sk_input");
  graph.AddNode(input);
  NodeInfo boundary;
  boundary.name = "sk_input";
  boundary.node_type = kLoad;
  boundary.skips_api_emit = true;
  boundary.node_ptr = graph.FindNode(boundary.name.c_str());
  ASSERT_NE(boundary.node_ptr, nullptr);
  ASSERT_EQ(indirect_load::SetTemplateRole(boundary.node_ptr, indirect_load::TemplateRole::kSkInputBoundary),
            af::SUCCESS);

  const auto space = std::make_shared<TuningSpace>();
  space->node_infos.push_back(boundary);
  PipePerfExpr model(space);
  std::map<PipeType, Expr> pipes;
  std::map<Expr, TernaryOp, ExprCmp> expressions;
  std::vector<PerfBreakdownGroup> breakdowns;
  Expr head;
  ASSERT_EQ(model.GetPerfExpr(pipes, expressions, breakdowns, head), af::SUCCESS);
  EXPECT_TRUE(pipes.empty());
  EXPECT_TRUE(expressions.empty());
}

TEST_F(IndirectLoadExperimentalPerfTest, ReuseRejectsDifferentEmittedSubcaseIdentity) {
  af::AscGraph graph("equivalent_shapes");
  const std::vector<std::vector<std::vector<std::vector<af::AscGraph>>>> graphs{{{{graph, graph}, {graph, graph}}}};
  FusedParsedScheduleResult parsed;
  auto &groups = parsed[0][0].groups_tiling_model_info;
  for (size_t group = 0U; group < 2U; ++group) {
    auto &models = groups[group];
    models.resize(2);
    for (size_t key = 0U; key < models.size(); ++key) {
      models[key].schedule_group_ident = {0U, 0U, group};
      models[key].tiling_case_id = key;
      models[key].has_indirect_load = true;
      models[key].semantic_name = "SIMD/RegisterGather";
    }
    ASSERT_EQ(ReuseGroupUtils::InitReuseScheduleGroup({0U, 0U, group}, models), af::SUCCESS);
  }

  groups[1][1].semantic_name = "SIMD/RegisterGather/NegIndex";
  ASSERT_EQ(ReuseGroupUtils::MergeAllReusableGroups(graphs, parsed), af::SUCCESS);
  EXPECT_NE(groups[0][0].reuse_schedule_group, groups[1][0].reuse_schedule_group);
  EXPECT_NE(groups[0][1].reuse_schedule_group, groups[1][1].reuse_schedule_group);

  groups[1][1].semantic_name = groups[0][1].semantic_name;
  ASSERT_EQ(ReuseGroupUtils::MergeAllReusableGroups(graphs, parsed), af::SUCCESS);
  EXPECT_EQ(groups[0][0].reuse_schedule_group, groups[1][0].reuse_schedule_group);
  EXPECT_EQ(groups[0][1].reuse_schedule_group, groups[1][1].reuse_schedule_group);
}

TEST_F(IndirectLoadExperimentalPerfTest, StandardGraphScoringAddsAllDirectGmPipesOnce) {
  const auto space = std::make_shared<TuningSpace>();
  af::AscGraph graph("multi_pipe");
  SubAxis loop;
  space->node_infos.push_back(MakeDirectGmEmbeddingOwner(graph, loop));
  PipePerfExpr model(space);
  std::map<PipeType, Expr> pipes;
  std::map<Expr, TernaryOp, ExprCmp> expressions;
  std::vector<PerfBreakdownGroup> breakdowns;
  Expr head;
  ASSERT_EQ(model.GetPerfExpr(pipes, expressions, breakdowns, head), af::SUCCESS);
  EXPECT_EQ(pipes.size(), 3U);
  EXPECT_TRUE(space->supports_model_tuning);
  for (const auto pipe : {PipeType::AIV_MTE2, PipeType::AIV_VEC, PipeType::AIV_MTE3}) {
    EXPECT_EQ(pipes.count(pipe), 1U);
  }
  EXPECT_EQ(expressions.at(CreateExpr("owner_exe_time")).GetTernaryOpStr(), "1");
  EXPECT_FALSE(breakdowns.empty());

  NodeInfo boundary;
  boundary.name = "member";
  boundary.node_type = kLoad;
  boundary.skips_api_emit = true;
  space->node_infos.push_back(boundary);
  const auto expected = pipes;
  pipes.clear();
  expressions.clear();
  ASSERT_EQ(model.GetPerfExpr(pipes, expressions, breakdowns, head), af::SUCCESS);
  EXPECT_EQ(pipes, expected);

  space->node_infos.front().indirect_load_node_params.calls.front().negative_index_support = true;
  pipes.clear();
  expressions.clear();
  ASSERT_EQ(model.GetPerfExpr(pipes, expressions, breakdowns, head), af::SUCCESS);
  EXPECT_TRUE(pipes.empty());
  EXPECT_FALSE(space->supports_model_tuning);
}

TEST_F(IndirectLoadExperimentalPerfTest, SimtVfCountsGroupedItemsAndNegativeIndexTraffic) {
  auto call = MakeSimtCall(SimtAddressPolicy::kStaticInner, af::DT_FLOAT, af::DT_INT64, 40, 256, 32, 2048);
  call.simt.offset_width = SimtOffsetWidth::kUint64;
  call.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
  call.tile_group_elements = 32;
  call.negative_index_support = true;
  NodeInfo node;
  node.indirect_load_node_params.calls = {call};
  PerfOutputInfo perf;
  ASSERT_EQ(EvaluateIndirectLoad({}, node.indirect_load_node_params, perf), af::SUCCESS);
  ASSERT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
  double vf_cycles = 0.0;
  ASSERT_TRUE(perf.pipe_res.at(PipeType::AIV_VEC).GetConstValue(vf_cycles));
  const auto *params = FindIndirectLoadPerfParams("3510");
  ASSERT_NE(params, nullptr);
  constexpr double kItems = 1280.0;
  const double cost_per_element = params->grouped_per_element + params->grouped_static_div +
                                  params->grouped_wide_offset + params->grouped_negative_index;
  EXPECT_NEAR(vf_cycles, params->grouped_head + cost_per_element * kItems + params->grouped_per_block, 1e-6);
  ASSERT_NO_FATAL_FAILURE(
      ExpectPerfBreakdownItems(perf, "IndirectLoad grouped SIMT score", 3U, {CreateExpr(1280), CreateExpr(1)}));

  node.indirect_load_node_params.calls.front().negative_index_support = false;
  PerfOutputInfo non_negative;
  ASSERT_EQ(EvaluateIndirectLoad({}, node.indirect_load_node_params, non_negative), af::SUCCESS);
  double non_negative_cycles = 0.0;
  ASSERT_TRUE(non_negative.pipe_res.at(PipeType::AIV_VEC).GetConstValue(non_negative_cycles));
  EXPECT_NEAR(vf_cycles - non_negative_cycles, params->grouped_negative_index * kItems, 1e-6);

  node.indirect_load_node_params.calls.front().negative_index_support = true;
  for (const auto &[policy, policy_div] : std::vector<std::pair<SimtAddressPolicy, double>>{
           {SimtAddressPolicy::kStaticPowerOfTwo, 0.0},
           {SimtAddressPolicy::kStaticInner, params->grouped_static_div},
           {SimtAddressPolicy::kStructuredMagic, params->grouped_structured_div}}) {
    node.indirect_load_node_params.calls.front().simt.policy = policy;
    PerfOutputInfo policy_perf;
    ASSERT_EQ(EvaluateIndirectLoad({}, node.indirect_load_node_params, policy_perf), af::SUCCESS);
    ASSERT_EQ(policy_perf.pipe_res.count(PipeType::AIV_VEC), 1U);
    double policy_cycles = 0.0;
    ASSERT_TRUE(policy_perf.pipe_res.at(PipeType::AIV_VEC).GetConstValue(policy_cycles));
    EXPECT_NEAR(policy_cycles, vf_cycles + (policy_div - params->grouped_static_div) * kItems, 1e-6);
  }
}

TEST_F(IndirectLoadExperimentalPerfTest, ModeledStaticInnerReusesEmittedCost) {
  NodeInfo node;
  auto &params = node.indirect_load_node_params;
  params.calls.push_back(
      MakeSimtCall(SimtAddressPolicy::kStaticInner, af::DT_FLOAT16, af::DT_INT32, 57, 192, 71, 1024));
  ASSERT_EQ(IsIndirectLoadPerfSupported(params), true);
  node.exec_once_per_block = true;
  PerfOutputInfo modeled;
  PerfOutputInfo experimental;
  const auto api = ApiPerfFactory::Instance().Create(kIndirectLoad + "V2");
  ASSERT_NE(api, nullptr);
  ASSERT_EQ(api->GetPerfFunc()({}, {}, node, modeled), af::SUCCESS);
  ASSERT_EQ(IndirectLoadPerf({}, {}, node, experimental), af::SUCCESS);
  ASSERT_FALSE(modeled.pipe_res.empty());
  EXPECT_EQ(modeled.pipe_res, experimental.pipe_res);
  double cycles = 0.0;
  ASSERT_TRUE(modeled.pipe_res.at(PipeType::AIV_VEC).GetConstValue(cycles));
  EXPECT_NEAR(cycles, 1326.218750 + 0.382099 * 1024 + 35.964819 * 4, 1e-6);

  auto &call = params.calls.front();
  call.output.sizes.front() = CreateExpr("dynamic_rows");
  EXPECT_EQ(IsIndirectLoadPerfSupported(params), false);
  call = MakeSimtCall(SimtAddressPolicy::kStaticInner, af::DT_FLOAT, af::DT_INT32, 57, 192, 71, 1024);
  EXPECT_EQ(IsIndirectLoadPerfSupported(params), true);
  call = MakeSimtCall(SimtAddressPolicy::kStrided, af::DT_FLOAT16, af::DT_INT32, 57, 192, 71, 1024);
  EXPECT_EQ(IsIndirectLoadPerfSupported(params), false);
}

TEST_F(IndirectLoadExperimentalPerfTest, SimdAndSkCoverageFollowsTheEmittedGeometry) {
  ascir_param::IndirectLoadNodeParams params;
  auto &call = params.calls.emplace_back();
  for (const auto fallback : {ascgen_utils::indirect_load::SimdFallback::kRegisterGather,
                              ascgen_utils::indirect_load::SimdFallback::kGatherApi}) {
    call = MakeSimdRowCall(af::DT_FLOAT16, af::DT_INT32, 32, 64, 32);
    call.writes_ub = true;
    call.simd.fallback = fallback;
    EXPECT_EQ(IsIndirectLoadPerfSupported(params), true);
    call.negative_index_support = true;
    EXPECT_EQ(IsIndirectLoadPerfSupported(params), false);
    call = MakeSimdRowCall(af::DT_BF16, af::DT_INT64, 80, 256, 128);
    call.writes_ub = true;
    call.simd.fallback = fallback;
    EXPECT_EQ(IsIndirectLoadPerfSupported(params), true);
    call.index = call.output = MakeDenseView(80, 129);
    EXPECT_EQ(IsIndirectLoadPerfSupported(params), true);
    call.input.strides.back() = CreateExpr(2);
    EXPECT_EQ(IsIndirectLoadPerfSupported(params), false);
  }
  call = MakeSimdRowCall(af::DT_FLOAT, af::DT_INT64, 57, 192, 71);
  call.writes_ub = true;
  call.template_id = ascir::TemplateId::kIndirectLoadSK;
  EXPECT_EQ(IsIndirectLoadPerfSupported(params), true);
  call.input = MakeDenseNdView({30, 6, 23});
  call.index = call.output = MakeDenseNdView({30, 3, 23});
  EXPECT_EQ(IsIndirectLoadPerfSupported(params), true);
  call.window_iter_axes.push_back(0U);
  EXPECT_EQ(IsIndirectLoadPerfSupported(params), false);
}

TEST_F(IndirectLoadExperimentalPerfTest, Fp32Int32SkDoesNotRequireWorkspacePromotion) {
  ascir_param::IndirectLoadNodeParams params;
  auto call = MakeSimdRowCall(af::DT_FLOAT, af::DT_INT32, 57, 192, 71);
  call.template_id = ascir::TemplateId::kIndirectLoadSK;
  call.writes_ub = true;
  params.calls.push_back(call);
  EXPECT_EQ(IsIndirectLoadPerfSupported(params), true);
  params.calls.front().window_iter_axes.push_back(0U);
  EXPECT_EQ(IsIndirectLoadPerfSupported(params), false);
}

TEST_F(IndirectLoadExperimentalPerfTest, GeneralizedShapesFollowFormulaPreconditions) {
  for (const auto value : {af::DT_FLOAT16, af::DT_BF16, af::DT_FLOAT}) {
    for (const auto index : {af::DT_INT32, af::DT_INT64}) {
      NodeInfo node;
      auto &params = node.indirect_load_node_params;
      auto &call = params.calls.emplace_back();
      call = MakeSimtCall(SimtAddressPolicy::kEmbedding, value, index, 1703, 128, 128, 4096);
      call.axis = 0;
      call.input = MakeDenseView(4096, 128);
      call.size_kind = IndirectLoadCall::SizeKind::kEmbeddingRows;
      call.simt_embedding_mte_body_eligible = true;
      call.simt.input_axis_stride = 128;
      EXPECT_TRUE(IsIndirectLoadPerfSupported(params));
      PerfOutputInfo embedding;
      ASSERT_EQ(EvaluateIndirectLoad({}, params, embedding), af::SUCCESS);
      EXPECT_EQ(embedding.pipe_res.size(), 3U);
      call.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
      call.tile_group_elements = 256;
      EXPECT_TRUE(IsIndirectLoadPerfSupported(params));
      call.tile_group_elements = 127;
      EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
      call.output = MakeDenseView(1703, 16);
      EXPECT_FALSE(IsIndirectLoadPerfSupported(params));

      call = MakeSimtCall(SimtAddressPolicy::kStaticInner, value, index, 401, 513, 137, 2048);
      EXPECT_TRUE(IsIndirectLoadPerfSupported(params));
      PerfOutputInfo simt;
      ASSERT_EQ(EvaluateIndirectLoad({}, params, simt), af::SUCCESS);
      EXPECT_EQ(simt.pipe_res.size(), 1U);
      call.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
      call.tile_group_elements = 32;
      EXPECT_TRUE(IsIndirectLoadPerfSupported(params));

      call = MakeSimdRowCall(value, index, 17, 513, 137);
      call.writes_ub = true;
      for (const auto fallback : {ascgen_utils::indirect_load::SimdFallback::kRegisterGather,
                                  ascgen_utils::indirect_load::SimdFallback::kGatherApi}) {
        call.simd.fallback = fallback;
        EXPECT_TRUE(IsIndirectLoadPerfSupported(params));
        TensorShapeInfo tile{};
        tile.repeats = tile.origin_repeats = {CreateExpr(137)};
        tile.strides = {af::sym::kSymbolOne};
        PerfOutputInfo simd;
        ASSERT_EQ(EvaluateIndirectLoad({tile}, params, simd), af::SUCCESS);
        EXPECT_EQ(simd.pipe_res.size(), 1U);
      }
      call.template_id = ascir::TemplateId::kIndirectLoadSK;
      call.output_offset = af::sym::kSymbolZero;
      EXPECT_TRUE(IsIndirectLoadPerfSupported(params));
    }
  }
}

TEST_F(IndirectLoadExperimentalPerfTest, ApiChecksScheduledAndEmittedCallCounts) {
  NodeInfo node;
  auto call = MakeSimdRowCall(af::DT_FLOAT, af::DT_INT32, 17, 513, 137);
  call.writes_ub = true;
  node.indirect_load_node_params.calls = {call};
  SubAxis axis;
  axis.repeat = CreateExpr(16);
  node.loop_axes = {&axis};
  EXPECT_TRUE(IsIndirectLoadPerfSupported(node));
  axis.repeat = CreateExpr(15);
  EXPECT_FALSE(IsIndirectLoadPerfSupported(node));
  const auto api = ApiPerfFactory::Instance().Create(kIndirectLoad + "V2");
  TensorShapeInfo tile{};
  tile.repeats = tile.origin_repeats = {CreateExpr(137)};
  tile.strides = {af::sym::kSymbolOne};
  PerfOutputInfo fallback;
  ASSERT_EQ(api->GetPerfFunc()({}, {tile}, node, fallback), af::SUCCESS);
  EXPECT_FALSE(fallback.supports_model_tuning);
  axis.repeat = CreateExpr(16);
  PerfOutputInfo modeled;
  ASSERT_EQ(api->GetPerfFunc()({}, {tile}, node, modeled), af::SUCCESS);
  EXPECT_TRUE(modeled.supports_model_tuning);
  node.exec_once_per_block = true;
  axis.repeat = CreateExpr(15);
  EXPECT_TRUE(IsIndirectLoadPerfSupported(node));
}

TEST_F(IndirectLoadExperimentalPerfTest, ScalarGatherModelDoesNotRequireMteIdentityOutput) {
  ascir_param::IndirectLoadNodeParams params;
  auto &call = params.calls.emplace_back();
  call = MakeSimtCall(SimtAddressPolicy::kStaticInner, af::DT_FLOAT, af::DT_INT64, 401, 513, 137, 2048);
  ASSERT_FALSE(call.is_simt_identity_gather);
  ASSERT_FALSE(call.simt_embedding_mte_body_eligible);
  ASSERT_TRUE(call.is_simt_linear_gather);
  EXPECT_TRUE(IsIndirectLoadPerfSupported(params));
  call.is_simt_linear_gather = false;
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
}

TEST_F(IndirectLoadExperimentalPerfTest, CommonSemanticExclusionsKeepFallback) {
  ascir_param::IndirectLoadNodeParams params;
  const auto supported = MakeSimtCall(SimtAddressPolicy::kStaticInner, af::DT_FLOAT, af::DT_INT64, 401, 513, 137, 2048);
  params.calls = {supported};
  ASSERT_TRUE(IsIndirectLoadPerfSupported(params));
  params.owner = "owner";
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
  params.owner.clear();
  params.calls.push_back(supported);
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
  params.calls.resize(1U);
  auto &call = params.calls.front();
  for (auto *flag : {&call.negative_index_support, &call.uses_dual_offset, &call.has_index_prepass}) {
    *flag = true;
    EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
    *flag = false;
  }
  call.simt_pointwise_chain_count = 1U;
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
  call = supported;
  call.implementation = ascgen_utils::indirect_load::Implementation::kEmbeddingBagReduce;
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
  call = supported;
  call.simt_gm_store_count = 2U;
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
  call = supported;
  call.input_dtype = af::DT_INT32;
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
  call = supported;
  call.index_dtype = af::DT_FLOAT;
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
  call = supported;
  call.axis = 2;
  EXPECT_FALSE(IsIndirectLoadPerfSupported(params));
}

TEST_F(IndirectLoadExperimentalPerfTest, EmbeddingRowGeometryRespectsAlignmentAndUbCapacity) {
  ascir_param::IndirectLoadNodeParams params;
  auto &call = params.calls.emplace_back();
  call = MakeSimtCall(SimtAddressPolicy::kEmbedding, af::DT_FLOAT, af::DT_INT64, 1703, 128, 128, 4096);
  call.axis = 0;
  call.size_kind = IndirectLoadCall::SizeKind::kEmbeddingRows;
  call.simt_embedding_mte_body_eligible = true;
  const auto *hardware = FindIndirectLoadPerfParams("3510");
  ASSERT_NE(hardware, nullptr);
  for (const auto width : {hardware->warp_size, hardware->warp_size + 1,
                           hardware->simt_embedding_mte_buffer_bytes / 4 + hardware->alignment_bytes / 4}) {
    call.input = MakeDenseView(4096, width);
    call.output = MakeDenseView(1703, width);
    call.simt.input_axis_stride = width;
    EXPECT_FALSE(IsIndirectLoadPerfSupported(params)) << width;
  }
  call.input = MakeDenseView(4096, 128);
  call.output = MakeDenseView(1703, 128);
  call.simt.input_axis_stride = 128;
  EXPECT_TRUE(IsIndirectLoadPerfSupported(params));
}

TEST_F(IndirectLoadExperimentalPerfTest, CustomArchitectureParamsChangePipeEstimates) {
  const std::string npu_arch = "3510";
  const auto *defaults = FindIndirectLoadPerfParams(npu_arch);
  ASSERT_NE(defaults, nullptr);
  EXPECT_EQ(FindIndirectLoadPerfParams("910B"), nullptr);
  EXPECT_EQ(FindIndirectLoadPerfParams(""), nullptr);
  auto custom = *defaults;
  custom.embedding_mte2_per_row *= 2.0;
  custom.embedding_control_per_row *= 2.0;
  custom.embedding_mte3_per_row *= 2.0;
  custom.static_inner_per_element *= 2.0;
  custom.grouped_static_per_element *= 2.0;
  custom.register_gather_scale = 2.0;
  custom.gather_api_scale = 2.0;
  custom.sk_dma_scale = 2.0;
  custom.sk_scalar_slope_int32 *= 2.0;
  custom.sk_scalar_slope_int64 *= 2.0;
  TensorShapeInfo tile{};
  tile.repeats = tile.origin_repeats = {CreateExpr(96)};
  tile.strides = {af::sym::kSymbolOne};
  auto simd = MakeSimdRowCall(af::DT_FLOAT, af::DT_INT32, 64, 256, 96);
  simd.writes_ub = true;
  ExpectCustomParamsIncreasePipes(*defaults, custom, simd, {tile}, 1U);
  simd.simd.fallback = ascgen_utils::indirect_load::SimdFallback::kGatherApi;
  ExpectCustomParamsIncreasePipes(*defaults, custom, simd, {tile}, 1U);
  auto sk = simd;
  sk.template_id = ascir::TemplateId::kIndirectLoadSK;
  sk.output_offset = CreateExpr(0);
  for (const auto dtype : {af::DT_INT32, af::DT_INT64}) {
    sk.index_dtype = dtype;
    ExpectCustomParamsIncreasePipes(*defaults, custom, sk, {tile}, 2U);
  }
  auto simt = MakeSimtCall(SimtAddressPolicy::kStaticInner, af::DT_FLOAT16, af::DT_INT32, 57, 192, 71, 1024);
  ExpectCustomParamsIncreasePipes(*defaults, custom, simt, {}, 1U);
  simt.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
  simt.tile_group_elements = 32;
  ExpectCustomParamsIncreasePipes(*defaults, custom, simt, {}, 1U);
  auto embedding = MakeSimtCall(SimtAddressPolicy::kEmbedding, af::DT_FLOAT, af::DT_INT32, 257, 64, 64, 257 * 64);
  embedding.axis = 0;
  embedding.input = MakeDenseView(2048, 64);
  embedding.size_kind = IndirectLoadCall::SizeKind::kEmbeddingRows;
  embedding.simt_embedding_mte_body_eligible = true;
  embedding.simt.input_axis_stride = 64;
  // Fix block_dim only for this parameter sensitivity check.
  embedding.size_kind = IndirectLoadCall::SizeKind::kGroupedElements;
  embedding.tile_group_elements = 64;
  ExpectCustomParamsIncreasePipes(*defaults, custom, embedding, {}, 3U);
}

TEST(IndirectLoadSafeFallbackTest, UnsupportedCallUsesLegacyPerf) {
  const auto api = ApiPerfFactory::Instance().Create(kIndirectLoad + "V2");
  ASSERT_NE(api, nullptr);
  const auto legacy = EvalCosts::Instance().GetFunc(kUnitVector);
  ASSERT_NE(legacy, nullptr);

  NodeInfo node;
  node.indirect_load_node_params.calls.push_back(
      MakeSimtCall(SimtAddressPolicy::kStaticInner, af::DT_FLOAT, af::DT_INT64, 64, 256, 96, 1536));
  node.indirect_load_node_params.calls.front().simt.offset_width = SimtOffsetWidth::kUint64;
  const std::vector<TensorShapeInfo> output_shapes(1U);
  PerfOutputInfo actual;
  PerfOutputInfo expected;
  ASSERT_EQ(legacy({}, output_shapes, node, expected), af::SUCCESS);
  ASSERT_EQ(api->GetPerfFunc()({}, output_shapes, node, actual), af::SUCCESS);
  EXPECT_EQ(actual.pipe_res, expected.pipe_res);
}

TEST_F(IndirectLoadExperimentalPerfTest, MissingTileEstimatePreservesFallbackAndDisablesTuning) {
  const auto api = ApiPerfFactory::Instance().Create(kIndirectLoad + "V2");
  ASSERT_NE(api, nullptr);
  NodeInfo node;
  auto call = MakeSimdRowCall(af::DT_FLOAT, af::DT_INT32, 64, 256, 96);
  call.writes_ub = true;
  node.indirect_load_node_params.calls = {call};
  PerfOutputInfo perf;
  ASSERT_EQ(api->GetPerfFunc()({}, {TensorShapeInfo{}}, node, perf), af::SUCCESS);
  EXPECT_FALSE(perf.supports_model_tuning);
  ASSERT_EQ(perf.pipe_res.size(), 1U);
  EXPECT_EQ(perf.pipe_res.at(PipeType::AIV_VEC), af::sym::kSymbolOne);
}

TEST_F(IndirectLoadExperimentalPerfTest, EmbeddingBagKeepsUpstreamCost) {
  namespace indirect_load = ascgen_utils::indirect_load;
  af::AscGraph graph("embedding_bag_cost");
  af::ascir_op::IndirectLoad gather("gather");
  graph.AddNode(gather);
  NodeInfo node;
  node.node_ptr = graph.FindNode("gather");
  ASSERT_NE(node.node_ptr, nullptr);
  ASSERT_EQ(indirect_load::SetImplementation(node.node_ptr, indirect_load::Implementation::kEmbeddingBagReduce),
            af::SUCCESS);
  indirect_load::TemplateLogicalView view;
  view.output.axis_ids = {0, 1, 2};
  view.output.sizes = {CreateExpr(16), CreateExpr(128), CreateExpr(32)};
  view.output.strides = {CreateExpr(4096), CreateExpr(32), CreateExpr(1)};
  ASSERT_EQ(indirect_load::ClassifyIndirectLoadLayout(view.output, view.input), af::SUCCESS);
  ASSERT_EQ(indirect_load::ClassifyIndirectLoadLayout(view.output, view.index), af::SUCCESS);
  ASSERT_EQ(indirect_load::SetTemplateLogicalView(node.node_ptr, view), af::SUCCESS);

  const auto api = ApiPerfFactory::Instance().Create(kIndirectLoad + "V2");
  ASSERT_NE(api, nullptr);
  node.indirect_load_node_params.calls.emplace_back();
  node.indirect_load_node_params.calls.front().implementation = indirect_load::Implementation::kEmbeddingBagReduce;
  const auto evaluate = api->GetPerfFunc();
  ASSERT_NE(evaluate, nullptr);
  for (const int64_t pairs : {128, 256}) {
    TensorShapeInfo output;
    output.dims = {CreateExpr(pairs), CreateExpr(32)};
    PerfOutputInfo perf;
    ASSERT_EQ(evaluate({}, {output}, node, perf), af::SUCCESS);
    ASSERT_EQ(perf.pipe_res.size(), 1U);
    ASSERT_EQ(perf.pipe_res.count(PipeType::AIV_VEC), 1U);
    double cycles = 0;
    ASSERT_TRUE(perf.pipe_res.at(PipeType::AIV_VEC).GetConstValue(cycles));
    const int64_t groups = (pairs - 1) / 128 + 2;
    EXPECT_NEAR(cycles, 8600.0 + groups * 32 * 128 * 0.22, 1e-6);
    PerfOutputInfo experiment;
    ASSERT_EQ(IndirectLoadPerf({}, {output}, node, experiment), af::SUCCESS);
    EXPECT_EQ(experiment.pipe_res, perf.pipe_res);
  }
}
}  // namespace att
