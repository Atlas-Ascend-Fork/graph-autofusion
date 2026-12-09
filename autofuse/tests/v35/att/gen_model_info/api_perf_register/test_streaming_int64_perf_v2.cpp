/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <memory>

#include "perf_scenario_utils.h"
#include "ascir_ops.h"
#include "api_perf_register/utils/api_perf_utils.h"
#include "codegen_api_param/codegen_api_param.h"
#include "common/platform_context.h"
#include "common_utils.h"
#include "gen_model_info.h"
#include "l2_cache_hint_manager.h"
#include "attr_utils.h"
#include "graph_construct_utils.h"
#include "tests/common/att/soc_perf_test_config.h"
#include "tests/ut/att/testcase/gen_model_info/api_perf_register/runtime_stub.h"
#include "v35/att/api_perf_register/ascendc_api_perf/data_move_api_perf_v2.h"
#include "v35/att/api_perf_register/ascir_api_perf_v2.h"

using namespace att;
using namespace af::sym;
using namespace af::ascir;
using namespace att::perf_scenario;

namespace {
class StreamingInt64PerfV2 : public ::testing::Test {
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

TEST_F(StreamingInt64PerfV2, StaticL2PolicyMatchesCodegenAndRespectsInputExemptions) {
  af::AscGraph graph("l2_policy");
  af::ascir_op::Data data("input", graph);
  ASSERT_EQ(data.ir_attr.SetIndex(0), af::GRAPH_SUCCESS);
  const auto input = graph.FindNode("input");
  ASSERT_NE(input, nullptr);

  constexpr int64_t kL2Bytes = 128 * 1024 * 1024;
  const auto size = CreateExpr(kL2Bytes);
  ascir::GmTensorSizes sizes{size, kL2Bytes, {size}, {CreateExpr(0)}};
  using Hints = optimize::L2CacheHintManager;
  EXPECT_EQ(Hints::ResolveHintMode(sizes, graph, kL2Bytes), Hints::HintMode::kOmit);
  EXPECT_EQ(Hints::GetStaticInputBypass(sizes, graph, input, kL2Bytes), false);
  sizes.total_size = size + CreateExpr(1);
  EXPECT_EQ(Hints::ResolveHintMode(sizes, graph, kL2Bytes), Hints::HintMode::kAlways);
  EXPECT_EQ(Hints::GetStaticInputBypass(sizes, graph, input, kL2Bytes), true);
  EXPECT_EQ(Hints::GetStaticInputBypass(sizes, graph, input, 0), true);
  sizes.total_size = graph.CreateSizeVar("dynamic_working_set");
  sizes.min_total_size = 0;
  EXPECT_EQ(Hints::ResolveHintMode(sizes, graph, kL2Bytes), Hints::HintMode::kRuntime);
  EXPECT_EQ(Hints::GetStaticInputBypass(sizes, graph, input, kL2Bytes), std::nullopt);
  sizes.min_total_size = kL2Bytes + 1;
  EXPECT_EQ(Hints::GetStaticInputBypass(sizes, graph, input, kL2Bytes), true);
  ASSERT_TRUE(af::AttrUtils::SetBool(input->GetOpDesc(), Hints::kSkipL2CacheHintAttr, true));
  EXPECT_EQ(Hints::GetStaticInputBypass(sizes, graph, input, kL2Bytes), false);
}

constexpr int64_t kStreamingInt64Rows = 131072;
constexpr int64_t kStreamingInt64Width = 256;
constexpr int64_t kStreamingInt64Bytes = kStreamingInt64Rows * kStreamingInt64Width * sizeof(int64_t);

af::Status BuildStreamingInt64LoadGraph(af::AscGraph &graph) {
  namespace ascir = af::ascir;
  using namespace af::ascir::cg;
  const auto rows = graph.CreateAxis("rows", CreateExpr(kStreamingInt64Rows));
  const auto width = graph.CreateAxis("width", CreateExpr(kStreamingInt64Width));
  auto [row_tiles, tile_rows] = graph.TileSplit(rows.id);
  auto [blocks, tiles_per_block] = graph.BlockSplit(row_tiles->id);
  auto [width_tiles, tile_width] = graph.TileSplit(width.id);
  auto data = graph.CreateContiguousData("input", ge::DT_INT64, {rows, width}, 0);
  LOOP(*blocks) {
    LOOP(*tiles_per_block) {
      LOOP(*width_tiles) {
        auto load = Load("load", data).TQue(af::Position::kPositionVecIn, 1, 2);
        auto store = Store("store", load);
        load.dtype = ge::DT_INT64;
        store.dtype = ge::DT_INT64;
        const auto rows_per_block = tiles_per_block->size * tile_rows->size;
        for (auto *tensor : {&load, &store}) {
          *tensor->axis = {blocks->id, tiles_per_block->id, tile_rows->id, width_tiles->id, tile_width->id};
          *tensor->vectorized_axis = {tile_rows->id, tile_width->id};
          *tensor->repeats = {rows.size / rows_per_block, tiles_per_block->size, tile_rows->size,
                              width.size / tile_width->size, tile_width->size};
          *tensor->strides = {rows_per_block * width.size, tile_rows->size * width.size, width.size, tile_width->size,
                              af::sym::kSymbolOne};
        }
        (void)Output("output", store);
      }
    }
  }
  GraphConstructUtils::UpdateGraphVectorizedStride(graph);
  return af::SUCCESS;
}

ascir::ScheduledResult MakeStreamingLoadResult(const af::AscGraph &graph) {
  ascir::ScheduledResult result;
  result.semantic_name = ascgen_utils::MakeTemplateSemanticName(ascgen_utils::template_semantic::kPointwise,
                                                                ascgen_utils::template_semantic::kCommon);
  ascir::ScheduleGroup group;
  group.impl_graphs.push_back(graph);
  result.schedule_groups.push_back(group);
  return result;
}

bool HasModelVariable(const ModelInfo &model, const std::string &name) {
  return std::any_of(model.ternary_op_map.cbegin(), model.ternary_op_map.cend(), [&name](const auto &entry) {
    const auto expr_name = entry.first.Str();
    return expr_name != nullptr && std::string(expr_name.get()).find(name) != std::string::npos;
  });
}

std::string ModelVariables(const ModelInfo &model) {
  std::string result;
  for (const auto &entry : model.ternary_op_map) {
    result += Str(entry.first) + ", ";
  }
  return result;
}

TEST_F(StreamingInt64PerfV2, StreamingInt64DataLoadUsesGraphCachePolicyAndSeparatesReuse) {
  ge::PlatformInfo platform{soc_perf_test::kV35NpuArch, 64, 253952, kStreamingInt64Bytes / 2};
  ASSERT_EQ(ge::PlatformContext::GetInstance().SetPlatformTarget(platform, soc_perf_test::kSocEmpty), af::SUCCESS);
  af::AscGraph bypass("bypass");
  af::AscGraph keep_default("keep_default");
  ASSERT_EQ(BuildStreamingInt64LoadGraph(bypass), af::SUCCESS);
  ASSERT_EQ(BuildStreamingInt64LoadGraph(keep_default), af::SUCCESS);
  using Hints = optimize::L2CacheHintManager;
  const Expr bytes = CreateExpr(kStreamingInt64Bytes);
  ascir::FusedScheduledResult schedule;
  schedule.node_idx_to_scheduled_results = {{MakeStreamingLoadResult(bypass), MakeStreamingLoadResult(keep_default)}};
  schedule.gm_tensor_sizes = {bytes * CreateExpr(2), kStreamingInt64Bytes * 2, {bytes}, {bytes}};
  schedule.gm_tensor_sizes.total_size.Simplify();
  FusedParsedScheduleResult same_policy;
  ASSERT_EQ(GetModelInfoMap(schedule, {}, same_policy, true), af::SUCCESS);
  EXPECT_EQ(same_policy.at(0).at(0).groups_tiling_model_info.at(0).at(0).reuse_schedule_group,
            same_policy.at(0).at(1).groups_tiling_model_info.at(0).at(0).reuse_schedule_group);

  const auto &scheduled_graph = schedule.node_idx_to_scheduled_results[0][1].schedule_groups[0].impl_graphs[0];
  const auto scheduled_input = scheduled_graph.FindNode("input");
  ASSERT_NE(scheduled_input, nullptr);
  ASSERT_TRUE(af::AttrUtils::SetBool(scheduled_input->GetOpDesc(), Hints::kSkipL2CacheHintAttr, true));
  FusedParsedScheduleResult models;
  ASSERT_EQ(GetModelInfoMap(schedule, {}, models, true), af::SUCCESS);
  const auto &bypass_model = models.at(0).at(0).groups_tiling_model_info.at(0).at(0);
  const auto &default_model = models.at(0).at(1).groups_tiling_model_info.at(0).at(0);
  EXPECT_TRUE(HasModelVariable(bypass_model, "LoadAlignedDenseInt64BypassL2Payload")) << ModelVariables(bypass_model);
  EXPECT_TRUE(HasModelVariable(default_model, "LoadAlignedDenseInt64Payload")) << ModelVariables(default_model);
  EXPECT_NE(bypass_model.reuse_schedule_group, default_model.reuse_schedule_group);
  EXPECT_EQ(bypass_model.reuse_schedule_group->reuse_group_ident.impl_graph_id, 0U);
  EXPECT_EQ(default_model.reuse_schedule_group->reuse_group_ident.impl_graph_id, 1U);
  EXPECT_EQ(bypass_model.semantic_name, schedule.node_idx_to_scheduled_results[0][0].semantic_name);
  EXPECT_EQ(default_model.semantic_name, bypass_model.semantic_name);

  const auto source = schedule.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].FindNode("input");
  ASSERT_NE(source, nullptr);
  source->outputs[0].attr.strides[0] = CreateExpr(kStreamingInt64Width + 16);
  FusedParsedScheduleResult sliced;
  ASSERT_EQ(GetModelInfoMap(schedule, {}, sliced, true), af::SUCCESS);
  EXPECT_FALSE(HasModelVariable(sliced.at(0).at(0).groups_tiling_model_info.at(0).at(0), "LoadAlignedDenseInt64"));
}

TEST_F(StreamingInt64PerfV2, StreamingInt64DataLoadKeepsLegacyWhenCachePolicyIsRuntime) {
  ge::PlatformInfo platform{soc_perf_test::kV35NpuArch, 64, 253952, kStreamingInt64Bytes / 2};
  ASSERT_EQ(ge::PlatformContext::GetInstance().SetPlatformTarget(platform, soc_perf_test::kSocEmpty), af::SUCCESS);
  af::AscGraph graph("dynamic_policy");
  ASSERT_EQ(BuildStreamingInt64LoadGraph(graph), af::SUCCESS);
  const auto total = graph.CreateSizeVar("runtime_total_bytes");
  const Expr bytes = CreateExpr(kStreamingInt64Bytes);
  ascir::FusedScheduledResult schedule;
  schedule.node_idx_to_scheduled_results = {{MakeStreamingLoadResult(graph)}};
  schedule.gm_tensor_sizes = {total, 0, {bytes}, {bytes}};
  FusedParsedScheduleResult models;
  ASSERT_EQ(GetModelInfoMap(schedule, {}, models, true), af::SUCCESS);
  const auto &model = models.at(0).at(0).groups_tiling_model_info.at(0).at(0);
  EXPECT_FALSE(HasModelVariable(model, "LoadAlignedDenseInt64"));
}

void CheckFp32CachePolicy(::ascir::FusedScheduledResult &schedule, const Expr &bytes, int64_t kL2Bytes) {
  const auto scheduled_load =
      schedule.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].FindNode("load");
  ASSERT_NE(scheduled_load, nullptr);
  ASSERT_NE(codegen::CodegenApiParam::TryGetNodeApiParam(scheduled_load), nullptr);
  for (const auto total : {kL2Bytes, kL2Bytes + 1}) {
    schedule.gm_tensor_sizes = {CreateExpr(total), total, {bytes}, {bytes}};
    FusedParsedScheduleResult models;
    ASSERT_EQ(GetModelInfoMap(schedule, {}, models, true), af::SUCCESS);
    const auto &model = models.at(0).at(0).groups_tiling_model_info.at(0).at(0);
    EXPECT_EQ(HasModelVariable(model, "load_compact_short_row_node"), total <= kL2Bytes) << ModelVariables(model);
  }
}

TEST_F(StreamingInt64PerfV2, Fp32GraphReadUsesCacheResidentCalibrationOnlyWithinL2) {
  namespace ascir = af::ascir;
  using namespace af::ascir::cg;
  constexpr int64_t kL2Bytes = 128 * 1024 * 1024;
  ge::PlatformInfo platform{soc_perf_test::kV35NpuArch, 64, 253952, kL2Bytes};
  ASSERT_EQ(ge::PlatformContext::GetInstance().SetPlatformTarget(platform, soc_perf_test::kSocEmpty), af::SUCCESS);
  af::AscGraph graph("fp32_compact_cache_policy");
  const auto rows = graph.CreateAxis("rows", CreateExpr(192));
  const auto width = graph.CreateAxis("width", CreateExpr(8));
  auto [row_tiles, tile_rows] = graph.TileSplit(rows.id);
  auto [blocks, tiles_per_block] = graph.BlockSplit(row_tiles->id);
  auto data = graph.CreateContiguousData("input", ge::DT_FLOAT, {rows, width}, 0);
  *data.strides = {CreateExpr(4096), af::sym::kSymbolOne};
  LOOP(*blocks) {
    LOOP(*tiles_per_block) {
      auto load = Load("load", data).TQue(af::Position::kPositionVecIn, 1, 2);
      auto store = Store("store", load);
      load.dtype = ge::DT_FLOAT;
      store.dtype = ge::DT_FLOAT;
      const auto rows_per_block = tiles_per_block->size * tile_rows->size;
      for (auto *tensor : {&load, &store}) {
        *tensor->axis = {blocks->id, tiles_per_block->id, tile_rows->id, width.id};
        *tensor->vectorized_axis = {tile_rows->id, width.id};
        *tensor->repeats = {rows.size / rows_per_block, tiles_per_block->size, tile_rows->size, width.size};
        *tensor->strides = {rows_per_block * width.size, tile_rows->size * width.size, width.size, af::sym::kSymbolOne};
      }
      (void)Output("output", store);
    }
  }
  GraphConstructUtils::UpdateGraphVectorizedStride(graph);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  load_node->outputs[0].attr.strides[2] = CreateExpr(4096);
  load_node->outputs[0].attr.vectorized_strides = {CreateExpr(8), af::sym::kSymbolOne};
  const auto api = std::make_shared<codegen::CodegenApiParam>();
  api->template_params = {"float", "AscendC::PaddingMode::Compact"};
  auto &copy = api->specific_params.emplace<codegen::DmaSpecificParams>().data_copy_params;
  const auto combined = [](const Expr &value) {
    return codegen::CombinedExpression(codegen::ExpressionItem(value, codegen::ExpressionConvertMethod::kActualSize));
  };
  copy.valid = true;
  copy.block_count = combined(tile_rows->size);
  copy.block_len = combined(width.size);
  copy.src_stride = combined(CreateExpr(4088));
  copy.dst_stride = combined(af::sym::kSymbolZero);
  ASSERT_EQ(codegen::CodegenApiParam::Register(load_node, api), af::SUCCESS);
  const Expr bytes = CreateExpr(kL2Bytes / 2);
  ::ascir::FusedScheduledResult schedule;
  schedule.node_idx_to_scheduled_results = {{MakeStreamingLoadResult(graph)}};
  CheckFp32CachePolicy(schedule, bytes, kL2Bytes);
}

TEST_F(StreamingInt64PerfV2, StreamingWorkingSetValidatesRuntimeTargetAndL2Size) {
  ge::PlatformInfo platform;
  platform.soc_ver = soc_perf_test::kV35NpuArch;
  const std::vector<Expr> repeats = {CreateExpr(131072), CreateExpr(256)};
  const std::vector<Expr> strides = {CreateExpr(256), CreateExpr(1)};
  ASSERT_EQ(ge::PlatformContext::GetInstance().SetPlatformTarget(platform, ""), af::SUCCESS);
  EXPECT_FALSE(ascendcapi_v2::HasStreamingDmaWorkingSet(repeats, strides, CreateExpr(8)));
  ASSERT_EQ(ge::PlatformContext::GetInstance().SetPlatformTarget(platform, "different-target"), af::SUCCESS);
  EXPECT_FALSE(ascendcapi_v2::HasStreamingDmaWorkingSet(repeats, strides, CreateExpr(8)));
  const char *runtime_soc = aclrtGetSocName();
  ASSERT_NE(runtime_soc, nullptr);
  ASSERT_EQ(ge::PlatformContext::GetInstance().SetPlatformTarget(platform, runtime_soc), af::SUCCESS);
  EXPECT_TRUE(ascendcapi_v2::HasStreamingDmaWorkingSet(repeats, strides, CreateExpr(8)));
}

void BuildStreamingNddmaSource(af::AscGraph &graph, NodeInfo &node, SubAxis &row_axis, SubAxis &width_axis) {
  const auto width = CreateExpr(kStreamingInt64Width);
  const auto &rows = graph.CreateAxis("rows", CreateExpr(kStreamingInt64Rows));
  const auto &lanes = graph.CreateAxis("lanes", width);
  af::ascir_op::Data data("input", graph);
  af::ascir_op::Nddma nddma("read");
  node.node_ptr = graph.AddNode(nddma);
  ASSERT_NE(node.node_ptr, nullptr);
  width_axis.axis_type = AxisPosition::INNER;
  node.outputs.emplace_back(std::make_shared<Tensor>());
  node.outputs[0]->dim_info = {&row_axis, &width_axis};
  nddma.x = data.y;
  const auto source = graph.FindNode("input");
  ASSERT_NE(source, nullptr);
  auto &gm = source->outputs[0].attr;
  gm.dtype = ge::DT_INT64;
  gm.repeats = {CreateExpr(kStreamingInt64Rows), width};
  gm.strides = {width, af::sym::kSymbolOne};
  auto &out = node.node_ptr->outputs[0].attr;
  out.dtype = gm.dtype;
  out.repeats = gm.repeats;
  out.strides = out.vectorized_strides = gm.strides;
  out.axis = out.vectorized_axis = {rows.id, lanes.id};
}

TEST_F(StreamingInt64PerfV2, StreamingInt64NddmaRequiresDefaultHintAndDenseGmSource) {
  ge::PlatformInfo platform{soc_perf_test::kV35NpuArch, 64, 253952, kStreamingInt64Bytes / 2};
  ASSERT_EQ(ge::PlatformContext::GetInstance().SetPlatformTarget(platform, soc_perf_test::kSocEmpty), af::SUCCESS);
  af::AscGraph graph("streaming_nddma");
  const auto width = CreateExpr(kStreamingInt64Width);
  NodeInfo node;
  SubAxis row_axis;
  SubAxis width_axis;
  ASSERT_NO_FATAL_FAILURE(BuildStreamingNddmaSource(graph, node, row_axis, width_axis));
  const auto source = graph.FindNode("input");
  ASSERT_NE(source, nullptr);
  auto &gm = source->outputs[0].attr;
  EXPECT_TRUE(ascendcapi_v2::HasStreamingDmaWorkingSet(gm.repeats, gm.strides, CreateExpr(8)));
  EXPECT_EQ(node.node_ptr->GetInDataNodesSize(), 1U);
  TensorShapeInfo shape;
  shape.data_type = "int64";
  shape.data_type_size = sizeof(int64_t);
  shape.dims = shape.repeats = {CreateExpr(56), width};
  shape.origin_repeats = gm.repeats;
  shape.gm_strides = shape.strides = gm.strides;
  const auto api = ApiPerfFactory::Instance().Create("NddmaV2");
  ASSERT_NE(api, nullptr);
  const auto evaluate = [&] {
    PerfOutputInfo perf;
    EXPECT_EQ(api->GetPerfFunc()({shape}, {shape}, node, perf), af::SUCCESS);
    return EvaluatePipeCycles(perf, PipeType::AIV_MTE2, {{CreateExpr("block_dim"), CreateExpr(64)}});
  };
  const double legacy = evaluate();
  node.bypass_input_l2 = true;
  EXPECT_DOUBLE_EQ(evaluate(), legacy);
  node.bypass_input_l2 = false;
  constexpr double kHoldoutCycles = 8997.0;
  EXPECT_NEAR(evaluate(), kHoldoutCycles, kHoldoutCycles * 0.05);
  gm.strides[0] = CreateExpr(272);
  EXPECT_DOUBLE_EQ(evaluate(), legacy);
  gm.repeats.clear();
  gm.strides.clear();
  EXPECT_NEAR(evaluate(), kHoldoutCycles, kHoldoutCycles * 0.05);
}

}  // namespace
