/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "perf_scenario_utils.h"
#include "ascir_ops.h"
#include "api_perf_register/utils/api_perf_utils.h"
#include "attr_utils.h"
#include "codegen_api_param/codegen_api_param.h"
#include "common/platform_context.h"
#include "common_utils.h"
#include "gen_model_info.h"
#include "graph_construct_utils.h"
#include "l2_cache_hint_manager.h"
#include "tests/common/att/soc_perf_test_config.h"
#include "tests/ut/att/testcase/gen_model_info/api_perf_register/runtime_stub.h"
#include "v35/att/api_perf_register/ascendc_api_perf/data_move_api_perf_v2.h"
#include "v35/att/api_perf_register/ascir_api_perf_v2.h"

using namespace att;
using namespace af::sym;
using namespace af::ascir;
using namespace att::perf_scenario;

namespace {
class CalibratedDynamicLoadPerfV2 : public ::testing::Test {
 protected:
  void SetUp() override {
    ge::RuntimeStub::Install(&runtime_);
    ASSERT_EQ(soc_perf_test::SetSocPerfTestPlatform(soc_perf_test::kV35NpuArch, soc_perf_test::kSocEmpty), af::SUCCESS);
  }

  void TearDown() override {
    ge::RuntimeStub::UnInstall(&runtime_);
    ge::PlatformContext::GetInstance().Reset();
  }

 private:
  ge::RuntimeStubV2 runtime_;
};

void ExpectDmaDomain(const Expr &condition, const std::vector<Expr> &symbols,
                     const std::vector<std::vector<int32_t>> &points, af::TriBool expected) {
  for (const auto &values : points) {
    ASSERT_EQ(symbols.size(), values.size());
    std::vector<std::pair<Expr, Expr>> bindings;
    for (size_t i = 0; i < symbols.size(); ++i) {
      bindings.emplace_back(symbols[i], CreateExpr(values[i]));
    }
    EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(condition.Replace(bindings), af::sym::kSymbolZero), expected);
  }
}

codegen::CombinedExpression ConstantDmaExpr(int32_t value) {
  return codegen::CombinedExpression(
      codegen::ExpressionItem(CreateExpr(value), codegen::ExpressionConvertMethod::kActualSize));
}

codegen::CodegenApiParamPtr MakeCompactLoadApi(int32_t rows, int32_t width, int32_t src_stride) {
  const auto api = std::make_shared<codegen::CodegenApiParam>();
  api->template_params = {"float", "AscendC::PaddingMode::Compact"};
  auto &copy = api->specific_params.emplace<codegen::DmaSpecificParams>().data_copy_params;
  copy.valid = true;
  copy.block_count = ConstantDmaExpr(rows);
  copy.block_len = ConstantDmaExpr(width);
  copy.src_stride = ConstantDmaExpr(src_stride);
  copy.dst_stride = ConstantDmaExpr(0);
  return api;
}

void CheckCompactLoopLoadTailAndDescriptorGuards(const TensorShapeInfo &shape, const NodeInfo &node, ApiPerf &load,
                                                 codegen::DmaSpecificParams &dma, const Expr &loop_count,
                                                 const Expr &inner_tile) {
  const auto branch = CreateExpr("load_compact_loop_floor_node");
  auto &loop = dma.loop_mode_params;
  auto tail_shape = shape;
  tail_shape.repeats[0] = tail_shape.dims[0] = CreateExpr(1);
  PerfOutputInfo tail;
  ASSERT_EQ(load.GetPerfFunc()({tail_shape}, {tail_shape}, node, tail), af::SUCCESS);
  EXPECT_EQ(tail.ternary_ops.count(branch), 0U);
  loop.valid = false;
  PerfOutputInfo tail_legacy;
  ASSERT_EQ(load.GetPerfFunc()({tail_shape}, {tail_shape}, node, tail_legacy), af::SUCCESS);
  const std::vector<std::pair<Expr, Expr>> tail_bindings{
      {CreateExpr("block_dim"), CreateExpr(64)}, {loop_count, CreateExpr(128)}, {inner_tile, CreateExpr(1)}};
  EXPECT_DOUBLE_EQ(EvaluatePipeCycles(tail, PipeType::AIV_MTE2, tail_bindings),
                   EvaluatePipeCycles(tail_legacy, PipeType::AIV_MTE2, tail_bindings));
  loop.valid = true;

  loop.loop_src_strides[0] = ConstantDmaExpr(39 * 64);
  PerfOutputInfo at_plane_boundary;
  ASSERT_EQ(load.GetPerfFunc()({shape}, {shape}, node, at_plane_boundary), af::SUCCESS);
  EXPECT_EQ(at_plane_boundary.ternary_ops.count(branch), 1U);
  // A nonoverlapping plane without the last full row pitch is outside the calibrated domain.
  loop.loop_src_strides[0] = ConstantDmaExpr(39 * 64 - 8);
  PerfOutputInfo below_plane_boundary;
  ASSERT_EQ(load.GetPerfFunc()({shape}, {shape}, node, below_plane_boundary), af::SUCCESS);
  EXPECT_EQ(below_plane_boundary.ternary_ops.count(branch), 0U);
  loop.loop_src_strides[0] = ConstantDmaExpr(640576);

  loop.loop_sizes[1] = ConstantDmaExpr(2);
  PerfOutputInfo two_loops;
  ASSERT_EQ(load.GetPerfFunc()({shape}, {shape}, node, two_loops), af::SUCCESS);
  EXPECT_EQ(two_loops.ternary_ops.count(branch), 0U);
  loop.loop_sizes[1] = ConstantDmaExpr(1);

  dma.data_copy_params.block_len = ConstantDmaExpr(16);
  dma.data_copy_params.src_stride = ConstantDmaExpr(64 - 16);
  loop.loop_dst_strides[0] = ConstantDmaExpr(39 * 16);
  PerfOutputInfo wide_row;
  ASSERT_EQ(load.GetPerfFunc()({shape}, {shape}, node, wide_row), af::SUCCESS);
  EXPECT_EQ(wide_row.ternary_ops.count(branch), 0U);
}

TEST_F(CalibratedDynamicLoadPerfV2, TestAlignedDenseWideInt64LoadKeepsPhysicalDescriptorDomain) {
  const Expr rows = CreateExpr("wide_int64_rows");
  const Expr width = CreateExpr("wide_int64_width");
  const Expr cores = CreateExpr("block_dim");
  const Expr gm_gap = CreateExpr("wide_int64_gm_gap");
  const Expr ub_gap = CreateExpr("wide_int64_ub_gap");
  NodeDetail node;
  node.name = "Load";
  node.optype = kLoad;
  node.input_dtype = {"int64"};
  node.output_dtype = {"int64"};
  node.input_dims = {rows, width};
  node.gm_stride = gm_gap;
  node.ub_stride = ub_gap;
  PerfOutputInfo perf;
  ASSERT_EQ(ascendcapi_v2::LoadPerf(node, perf), af::SUCCESS);
  const Expr calibrated = CreateExpr("LoadAlignedDenseWideInt64Payload_small_dma_node");
  const auto it = perf.ternary_ops.find(calibrated);
  ASSERT_NE(it, perf.ternary_ops.end());
  const auto guard = it->second.DeepCopyIfCase();
  ExpectDmaDomain(guard->GetCondLeft(), {rows, width, cores, gm_gap, ub_gap},
                  {{5, 2048, 6, 0, 0}, {24, 512, 56, 0, 0}, {14, 1024, 6, 0, 0}}, af::TriBool::kTrue);
  ExpectDmaDomain(guard->GetCondLeft(), {rows, width, cores, gm_gap, ub_gap},
                  {{4, 1024, 12, 0, 0},
                   {25, 1024, 12, 0, 0},
                   {14, 508, 12, 0, 0},
                   {14, 2052, 12, 0, 0},
                   {14, 1025, 12, 0, 0},
                   {5, 512, 6, 0, 0},
                   {24, 2048, 24, 0, 0},
                   {14, 1024, 5, 0, 0},
                   {14, 1024, 57, 0, 0},
                   {14, 1024, 12, 8, 0},
                   {14, 1024, 12, 0, 8}},
                  af::TriBool::kFalse);
  const auto bindings = std::vector<std::pair<Expr, Expr>>{{rows, CreateExpr(14)},
                                                           {width, CreateExpr(1024)},
                                                           {cores, CreateExpr(6)},
                                                           {gm_gap, CreateExpr(0)},
                                                           {ub_gap, CreateExpr(0)}};
  constexpr double kKnownCycles = 1985.0725146014;
  EXPECT_NEAR(EvaluatePipeCycles(perf, PipeType::AIV_MTE2, bindings), kKnownCycles, 0.01);
}

TEST_F(CalibratedDynamicLoadPerfV2, TestAlignedDenseWideInt64LoadKeepsLegacyForOtherControls) {
  const Expr rows = CreateExpr("wide_int64_rows");
  const Expr width = CreateExpr("wide_int64_width");
  NodeDetail node;
  node.name = "Load";
  node.optype = kLoad;
  node.input_dtype = {"int64"};
  node.output_dtype = {"int64"};
  node.input_dims = {rows, width};
  node.gm_stride = CreateExpr("wide_int64_gm_gap");
  node.ub_stride = CreateExpr("wide_int64_ub_gap");
  const Expr calibrated = CreateExpr("LoadAlignedDenseWideInt64Payload_small_dma_node");
  const auto expect_unchanged = [&](const NodeDetail &input) {
    PerfOutputInfo fallback;
    ASSERT_EQ(ascendcapi_v2::LoadPerf(input, fallback), af::SUCCESS);
    EXPECT_EQ(fallback.ternary_ops.count(calibrated), 0U);
  };
  auto control = node;
  control.input_dtype = {"float32"};
  control.output_dtype = {"float32"};
  expect_unchanged(control);
  control = node;
  control.input_dtype = {"uint64"};
  control.output_dtype = {"uint64"};
  expect_unchanged(control);
  control = node;
  control.input_dims = {af::sym::kSymbolOne, width};
  expect_unchanged(control);
  control = node;
  control.vectorized_shape = {rows, af::sym::kSymbolOne, width};
  expect_unchanged(control);
}

TEST_F(CalibratedDynamicLoadPerfV2, TestAlignedDenseWideInt64LoadSkipsStreamingOverlap) {
  const Expr rows = CreateExpr("wide_int64_rows");
  const Expr width = CreateExpr("wide_int64_width");
  NodeDetail node;
  node.name = "Load";
  node.optype = kLoad;
  node.input_dtype = {"int64"};
  node.output_dtype = {"int64"};
  node.input_dims = {rows, width};
  node.gm_stride = CreateExpr("wide_int64_gm_gap");
  node.ub_stride = CreateExpr("wide_int64_ub_gap");
  node.streaming_input = true;
  const Expr wide_key = CreateExpr("LoadAlignedDenseWideInt64Payload_small_dma_node");
  node.bypass_input_l2 = true;
  PerfOutputInfo bypass;
  ASSERT_EQ(ascendcapi_v2::LoadPerf(node, bypass), af::SUCCESS);
  EXPECT_EQ(bypass.ternary_ops.count(wide_key), 0U);
  EXPECT_EQ(bypass.ternary_ops.count(CreateExpr("LoadAlignedDenseInt64BypassL2Payload_small_dma_node")), 1U);
  node.bypass_input_l2 = false;
  PerfOutputInfo normal;
  ASSERT_EQ(ascendcapi_v2::LoadPerf(node, normal), af::SUCCESS);
  EXPECT_EQ(normal.ternary_ops.count(wide_key), 0U);
  EXPECT_EQ(normal.ternary_ops.count(CreateExpr("LoadAlignedDenseInt64Payload_small_dma_node")), 1U);
}

TEST_F(CalibratedDynamicLoadPerfV2, TestAlignedDenseWideLowCoreLoadKeepsPhysicalDescriptorDomain) {
  const Expr rows = CreateExpr("wide_low_core_rows");
  const Expr width = CreateExpr("wide_low_core_width");
  const Expr cores = CreateExpr("block_dim");
  const Expr gm_gap = CreateExpr("wide_low_core_gm_gap");
  const Expr ub_gap = CreateExpr("wide_low_core_ub_gap");
  NodeDetail node;
  node.name = "Load";
  node.optype = kLoad;
  node.input_dtype = {"float32"};
  node.output_dtype = {"float32"};
  node.input_dims = {rows, width};
  node.gm_stride = gm_gap;
  node.ub_stride = ub_gap;
  PerfOutputInfo perf;
  ASSERT_EQ(ascendcapi_v2::LoadPerf(node, perf), af::SUCCESS);
  const Expr calibrated = CreateExpr("LoadAlignedDenseWideLowCorePayload_small_dma_node");
  const auto it = perf.ternary_ops.find(calibrated);
  ASSERT_NE(it, perf.ternary_ops.end());
  const auto guard = it->second.DeepCopyIfCase();
  ExpectDmaDomain(guard->GetCondLeft(), {rows, width, cores, gm_gap, ub_gap},
                  {{5, 4096, 4, 0, 0}, {24, 1280, 5, 0, 0}, {21, 1024, 4, 0, 0}}, af::TriBool::kTrue);
  ExpectDmaDomain(guard->GetCondLeft(), {rows, width, cores, gm_gap, ub_gap},
                  {{5, 4096, 3, 0, 0},
                   {5, 4096, 6, 0, 0},
                   {4, 1024, 4, 0, 0},
                   {25, 1024, 4, 0, 0},
                   {12, 1025, 4, 0, 0},
                   {12, 1024, 5, 8, 0},
                   {12, 1024, 5, 0, 8},
                   {24, 1536, 5, 0, 0}},
                  af::TriBool::kFalse);
  const auto bindings = std::vector<std::pair<Expr, Expr>>{{rows, CreateExpr(21)},
                                                           {width, CreateExpr(1024)},
                                                           {cores, CreateExpr(4)},
                                                           {gm_gap, CreateExpr(0)},
                                                           {ub_gap, CreateExpr(0)}};
  constexpr double kKnownCycles = 86016.0 / 52.880513868571825;
  EXPECT_NEAR(EvaluatePipeCycles(perf, PipeType::AIV_MTE2, bindings), kKnownCycles, 0.01);
}

TEST_F(CalibratedDynamicLoadPerfV2, TestAlignedDenseWideLowCoreLoadKeepsLegacyForOtherControls) {
  const Expr rows = CreateExpr("wide_low_core_rows");
  const Expr width = CreateExpr("wide_low_core_width");
  NodeDetail node;
  node.name = "Load";
  node.optype = kLoad;
  node.input_dtype = {"float32"};
  node.output_dtype = {"float32"};
  node.input_dims = {rows, width};
  node.gm_stride = CreateExpr("wide_low_core_gm_gap");
  node.ub_stride = CreateExpr("wide_low_core_ub_gap");
  const Expr calibrated = CreateExpr("LoadAlignedDenseWideLowCorePayload_small_dma_node");
  const auto expect_unchanged = [&](const NodeDetail &input) {
    PerfOutputInfo fallback;
    ASSERT_EQ(ascendcapi_v2::LoadPerf(input, fallback), af::SUCCESS);
    EXPECT_EQ(fallback.ternary_ops.count(calibrated), 0U);
  };
  auto control = node;
  control.input_dtype = {"float16"};
  control.output_dtype = {"float16"};
  expect_unchanged(control);
  control = node;
  control.vectorized_shape = {rows, af::sym::kSymbolOne, width};
  expect_unchanged(control);
  control = node;
  control.input_dims = {af::sym::kSymbolOne, width};
  expect_unchanged(control);
}

TEST_F(CalibratedDynamicLoadPerfV2, CompactLoadLoopUsesGmDataBlockFloorForShortRows) {
  TensorShapeInfo shape;
  shape.data_type = "float32";
  shape.data_type_size = sizeof(float);
  const auto inner_tile = CreateExpr("inner_tile");
  shape.dims = {CreateExpr(128), CreateExpr(39), inner_tile, CreateExpr(2)};
  shape.repeats = shape.origin_repeats = shape.dims;
  shape.gm_strides = {CreateExpr(640576), CreateExpr(64), CreateExpr(2), CreateExpr(1)};
  shape.strides = {CreateExpr(80), CreateExpr(2) * inner_tile, CreateExpr(2), CreateExpr(1)};
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Load", 1, 1);
  ASSERT_NE(node.node_ptr, nullptr);
  const auto load = ApiPerfFactory::Instance().Create("LoadV2");
  ASSERT_NE(load, nullptr);
  const auto api = MakeCompactLoadApi(39, 2, 62);
  ASSERT_EQ(codegen::CodegenApiParam::Register(node.node_ptr, api), af::SUCCESS);
  auto &dma = std::get<codegen::DmaSpecificParams>(api->specific_params);
  const auto block_dim = CreateExpr("block_dim");
  const auto loop_count = CreateExpr("loop_count");
  const auto at = [&](const PerfOutputInfo &perf, int cores, int loops) {
    return EvaluatePipeCycles(
        perf, PipeType::AIV_MTE2,
        {{block_dim, CreateExpr(cores)}, {loop_count, CreateExpr(loops)}, {inner_tile, CreateExpr(1)}});
  };

  PerfOutputInfo legacy;
  ASSERT_EQ(load->GetPerfFunc()({shape}, {shape}, node, legacy), af::SUCCESS);
  auto &loop = dma.loop_mode_params;
  loop.valid = true;
  loop.loop_sizes = {
      codegen::CombinedExpression(codegen::ExpressionItem(loop_count, codegen::ExpressionConvertMethod::kActualSize)),
      ConstantDmaExpr(1)};
  loop.loop_src_strides = {ConstantDmaExpr(640576), ConstantDmaExpr(0)};
  loop.loop_dst_strides = {ConstantDmaExpr(80), ConstantDmaExpr(0)};
  PerfOutputInfo calibrated;
  ASSERT_EQ(load->GetPerfFunc()({shape}, {shape}, node, calibrated), af::SUCCESS);
  EXPECT_NEAR(at(calibrated, 64, 128), 12229.23, 0.1);
  EXPECT_NEAR(at(calibrated, 65, 128), 12230.64, 0.1);
  EXPECT_NEAR(at(calibrated, 72, 128), 12239.39, 0.1);
  EXPECT_GT(at(calibrated, 80, 128), at(legacy, 80, 128));
  EXPECT_DOUBLE_EQ(at(calibrated, 64, 1), at(legacy, 64, 1));
  EXPECT_GT(at(calibrated, 32, 128), at(legacy, 32, 128));
  EXPECT_DOUBLE_EQ(at(calibrated, 31, 128), at(legacy, 31, 128));

  const auto branch = CreateExpr("load_compact_loop_floor_node");
  EXPECT_EQ(calibrated.ternary_ops.count(branch), 1U);
  CheckCompactLoopLoadTailAndDescriptorGuards(shape, node, *load, dma, loop_count, inner_tile);
}

TEST_F(CalibratedDynamicLoadPerfV2, CompactLoadWorkingSetCalibrationRequiresDefaultL2Hint) {
  struct CompactCase {
    int64_t rows;
    int64_t width;
    int64_t pitch;
    const char *symbol;
    double cycles;
  };
  const CompactCase cases[] = {
      {150, 8, 4096, "load_compact_short_row_node", 368.31114623},
      {300, 32, 96, "load_compact_packed_row_node", 831.84400964},
  };
  const auto load = ApiPerfFactory::Instance().Create("LoadV2");
  ASSERT_NE(load, nullptr);
  for (const auto &sample : cases) {
    TensorShapeInfo shape;
    shape.data_type = "float32";
    shape.data_type_size = sizeof(float);
    shape.repeats = {CreateExpr(sample.rows), CreateExpr(sample.width)};
    shape.origin_repeats = shape.repeats;
    shape.gm_strides = {CreateExpr(sample.pitch), af::sym::kSymbolOne};
    shape.strides = {CreateExpr(sample.width), af::sym::kSymbolOne};
    NodeInfo node;
    node.node_ptr = GraphConstructUtils::ConstructSingleOp("Load", 1, 1);
    ASSERT_NE(node.node_ptr, nullptr);
    const auto api = MakeCompactLoadApi(sample.rows, sample.width, sample.pitch - sample.width);
    ASSERT_EQ(codegen::CodegenApiParam::Register(node.node_ptr, api), af::SUCCESS);
    const auto symbol = CreateExpr(sample.symbol);
    for (auto bypass : {std::optional<bool>{}, std::optional<bool>{true}, std::optional<bool>{false}}) {
      node.bypass_input_l2 = bypass;
      PerfOutputInfo perf;
      ASSERT_EQ(load->GetPerfFunc()({shape}, {shape}, node, perf), af::SUCCESS);
      EXPECT_EQ(perf.ternary_ops.count(symbol), bypass == false ? 1U : 0U);
      if (bypass == false) {
        EXPECT_NEAR(EvaluatePipeCycles(perf, PipeType::AIV_MTE2, {{CreateExpr("block_dim"), CreateExpr(64)}}),
                    sample.cycles, 0.01);
      }
    }
  }
}

TEST_F(CalibratedDynamicLoadPerfV2, CompactLoadPrunesStaticRowsOutsideCalibrationWithSymbolicCores) {
  const auto load = ApiPerfFactory::Instance().Create("LoadV2");
  ASSERT_NE(load, nullptr);
  TensorShapeInfo shape;
  shape.data_type = "float32";
  shape.data_type_size = sizeof(float);
  shape.repeats = {CreateExpr(100), CreateExpr(8)};
  shape.origin_repeats = shape.repeats;
  shape.gm_strides = {CreateExpr(4096), af::sym::kSymbolOne};
  shape.strides = {CreateExpr(8), af::sym::kSymbolOne};
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Load", 1, 1);
  ASSERT_NE(node.node_ptr, nullptr);
  node.bypass_input_l2 = false;
  ASSERT_EQ(codegen::CodegenApiParam::Register(node.node_ptr, MakeCompactLoadApi(100, 8, 4088)), af::SUCCESS);
  PerfOutputInfo perf;
  ASSERT_EQ(load->GetPerfFunc()({shape}, {shape}, node, perf), af::SUCCESS);
  EXPECT_EQ(perf.ternary_ops.count(CreateExpr("load_compact_short_row_node")), 0U);
}
}  // namespace
