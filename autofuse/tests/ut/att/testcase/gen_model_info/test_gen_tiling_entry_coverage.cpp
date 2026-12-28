/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <gtest/gtest.h>
#include "autofuse_config/auto_fuse_config.h"
#include "base/att_const_values.h"
#include "common_utils.h"
#include "gen_model_info.h"
#include "gen_tiling_impl.h"
#include "generator/preprocess/args_manager.h"
#include "graph_construct_utils.h"
#include "test_fa_ascir_graph.h"
#include "util/duration.h"
#include "util/thread_local_context.h"

namespace att {
namespace {
class GenTilingEntryCoverageTest : public testing::Test {
 protected:
  void SetUp() override {
    for (const auto name : {"AUTOFUSE_FLAGS", "AUTOFUSE_DFX_FLAGS"}) {
      const auto value = std::getenv(name);
      if (value != nullptr) {
        environment_[name] = value;
      }
      unsetenv(name);
    }
    AutoFuseConfig::MutableAttStrategyConfig().Reset();
    AutoFuseConfig::MutablePgoStrategyConfig() = PgoStrategyConfig();
    GetThreadLocalContext().SetOption({});
    kg_duration_level = 0U;
  }

  void TearDown() override {
    for (const auto name : {"AUTOFUSE_FLAGS", "AUTOFUSE_DFX_FLAGS"}) {
      const auto iter = environment_.find(name);
      if (iter == environment_.end()) {
        unsetenv(name);
      } else {
        setenv(name, iter->second.c_str(), 1);
      }
    }
    AutoFuseConfig::MutableAttStrategyConfig() = saved_att_;
    AutoFuseConfig::MutablePgoStrategyConfig() = saved_pgo_;
    GetThreadLocalContext() = saved_context_;
    kg_duration_level = saved_duration_;
  }

  af::AscGraph MakeGraph() const {
    af::AscGraph graph("entry_coverage");
    FaBeforeAutoFuse(graph);
    FaAfterScheduler(graph);
    FaAfterQueBufAlloc(graph);
    GraphConstructUtils::UpdateGraphVectorizedStride(graph);
    return graph;
  }

  ascir::FusedScheduledResult Schedule(const af::AscGraph &graph) const {
    ascir::ScheduleGroup group;
    group.impl_graphs.emplace_back(graph);
    ascir::ScheduledResult schedule;
    schedule.schedule_groups.emplace_back(group);
    ascir::FusedScheduledResult fused;
    fused.node_idx_to_scheduled_results = {{schedule}};
    return fused;
  }

 private:
  AttStrategyConfig saved_att_ = AutoFuseConfig::GetAttStrategyConfig();
  PgoStrategyConfig saved_pgo_ = AutoFuseConfig::GetPgoStrategyConfig();
  ThreadLocalContext saved_context_ = GetThreadLocalContext();
  uint32_t saved_duration_ = kg_duration_level;
  std::map<std::string, std::string> environment_;
};

TEST_F(GenTilingEntryCoverageTest, RejectsEmptyGraphListWithoutChangingOptions) {
  std::map<std::string, std::string> options{{kGenConfigType, "HighPerf"}};
  const auto original = options;
  EXPECT_FALSE(GenTilingImpl("Empty", {}, options));
  EXPECT_EQ(options, original);
}

TEST_F(GenTilingEntryCoverageTest, RejectsGraphWithInvalidAxisIdentifier) {
  auto graph = MakeGraph();
  ASSERT_FALSE(graph.GetAllAxis().empty());
  graph.GetAllAxis().front()->id = -1;
  ASSERT_FALSE(graph.CheckValid());
  std::map<std::string, std::string> options;
  EXPECT_FALSE(GenTilingImpl("InvalidAxis", {graph}, options));
}

TEST_F(GenTilingEntryCoverageTest, RejectsUnregisteredOptionBeforeGeneratingFiles) {
  auto graph = MakeGraph();
  ASSERT_TRUE(graph.CheckValid());
  std::map<std::string, std::string> options{{"unknown_option", "1"}};
  EXPECT_FALSE(GenTilingImpl("InvalidOption", {graph}, options));
  EXPECT_EQ(options.size(), 1U);
}

TEST_F(GenTilingEntryCoverageTest, InvalidDurationFallsBackToUnprofiledGeneratedCode) {
  auto graph = MakeGraph();
  const auto schedules = Schedule(graph);
  std::map<std::string, std::string> options{
      {kGenConfigType, "HighPerf"}, {kTilingDataTypeName, "EntryTilingData"}, {kDurationLevelName, "invalid"}};
  std::map<std::string, std::string> generated{{"existing", "previous contents"}};
  ASSERT_TRUE(GenTilingImplAutoFuseV3("Entry", schedules, options, generated, false));
  EXPECT_EQ(generated.at("existing"), "previous contents");
  ASSERT_NE(generated.find(kTilingHeadIdentify), generated.end());
  for (const auto &entry : generated) {
    EXPECT_EQ(entry.second.find("namespace duration_utils"), std::string::npos);
  }
  EXPECT_EQ(kg_duration_level, 0U);
  options[kDurationLevelName] = "999999999999999999999999";
  generated.clear();
  ASSERT_TRUE(GenTilingImplAutoFuseV3("Entry", schedules, options, generated, false));
  ASSERT_NE(generated.find(kTilingHeadIdentify), generated.end());
  for (const auto &entry : generated) {
    EXPECT_EQ(entry.second.find("namespace duration_utils"), std::string::npos);
  }
  EXPECT_EQ(kg_duration_level, 0U);
}

TEST_F(GenTilingEntryCoverageTest, ExplicitPgoOptionOverridesEnvironmentInBothDirections) {
  auto graph = MakeGraph();
  const auto schedules = Schedule(graph);
  for (const bool enabled : {false, true}) {
    SCOPED_TRACE(enabled);
    setenv("AUTOFUSE_FLAGS", enabled ? "--autofuse_enable_pgo=false" : "--autofuse_enable_pgo=true", 1);
    AutoFuseConfig::MutableAttStrategyConfig().Reset();
    AutoFuseConfig::MutablePgoStrategyConfig() = PgoStrategyConfig();
    std::map<std::string, std::string> options{{kGenConfigType, "AxesReorder"},
                                               {kTilingDataTypeName, "EntryTilingData"},
                                               {kInternalEnableAutofusePgo, enabled ? "true" : "false"}};
    std::map<std::string, std::string> generated;
    ASSERT_TRUE(GenTilingImplAutoFuseV3("Entry", schedules, options, generated, false));
    std::string combined;
    for (const auto &entry : generated) {
      combined += entry.second;
    }
    EXPECT_EQ(combined.find("PGOByCoreNumSearchTilingKey") != std::string::npos, enabled);
    EXPECT_EQ(AutoFuseConfig::GetPgoStrategyConfig().enable_autofuse_pgo, enabled ? "false" : "true");
  }
}

TEST_F(GenTilingEntryCoverageTest, HighPerfRejectsPgoBeforeGeneratingCode) {
  auto graph = MakeGraph();
  const auto schedules = Schedule(graph);
  setenv("AUTOFUSE_FLAGS", "--autofuse_enable_pgo=false", 1);
  std::map<std::string, std::string> options{
      {kGenConfigType, "HighPerf"}, {kTilingDataTypeName, "EntryTilingData"}, {kInternalEnableAutofusePgo, "true"}};
  std::map<std::string, std::string> generated;
  EXPECT_FALSE(GenTilingImplAutoFuseV3("HighPerfPgo", schedules, options, generated, false));
  EXPECT_TRUE(generated.empty());
}

TEST_F(GenTilingEntryCoverageTest, TailFailureDoesNotPublishPartialSources) {
  auto graph = MakeGraph();
  auto schedules = Schedule(graph);
  auto &groups = schedules.node_idx_to_scheduled_results[0][0].schedule_groups;
  groups.push_back(groups.front());
  setenv("AUTOFUSE_DFX_FLAGS", "--force_schedule_result=1", 1);
  std::map<std::string, std::string> options{{kGenConfigType, "HighPerf"}, {kTilingDataTypeName, "EntryTilingData"}};
  std::map<std::string, std::string> generated{{"existing", "previous contents"}};
  const auto original = generated;
  EXPECT_FALSE(GenTilingImplAutoFuseV3("Entry", schedules, options, generated, false));
  EXPECT_EQ(generated, original);
}

TEST_F(GenTilingEntryCoverageTest, MixedQueueGroupOverwritesSlotsForEveryCandidate) {
  auto fixed = MakeGraph();
  for (const auto &node : fixed.GetAllNodes()) {
    for (const auto &output : node->outputs()) {
      if (output->attr.mem.alloc_type == af::AllocType::kAllocTypeQueue) {
        output->attr.que.buf_num = 1;
      }
    }
  }
  auto adaptive = MakeGraph();
  ASSERT_EQ(ascgen_utils::SetAdaptiveQueueBuffers(adaptive, true), af::SUCCESS);
  const auto name = ascgen_utils::kQueueBufferNum;
  const auto slots = CreateExpr(name);
  const auto budget = CreateExpr("ub_size");
  TilingModelInfo models;
  ASSERT_EQ(GenerateModelInfo({fixed, adaptive, MakeGraph()}, models, {}), af::SUCCESS);
  ASSERT_EQ(models.size(), 3U);
  EXPECT_EQ(models[0].container_exprs.at(name), CreateExpr(1));
  EXPECT_EQ(models[2].container_exprs.at(name), CreateExpr(2));
  const auto &count = models[1].container_exprs.at(name);
  EXPECT_TRUE(count.ContainVar(budget));
  EXPECT_FALSE(count.ContainVar(slots));
  ArgsManager args(models[1]);
  ASSERT_TRUE(args.Process(false));
  const auto used = args.GetTotalHardwareCons().at(HardwareDef::UB);
  EXPECT_FALSE(used.ContainVar(slots));
  std::vector<std::pair<Expr, Expr>> tile;
  for (const auto &axis : args.GetSearchableVars()) {
    EXPECT_FALSE(count.ContainVar(axis));
    tile.emplace_back(axis, args.GetMinValue(axis));
  }
  for (const auto &var : args.GetConstVars()) {
    tile.emplace_back(var.first, CreateExpr(var.second));
  }
  std::vector<std::pair<Expr, Expr>> inputs;
  for (const auto &input : args.GetInputVars()) {
    inputs.emplace_back(input, CreateExpr(64));
  }
  // 同一个最小 tile，预算恰好等于双槽占用时可用双槽，少一字节时必须降为单槽。
  const auto bytes = used.Replace(tile).Replace(inputs);
  const auto full = bytes.Replace({{budget, CreateExpr(1U << 30U)}}).Simplify();
  ASSERT_TRUE(full.IsConstExpr());
  const auto selected = count.Replace(inputs);
  EXPECT_EQ(selected.Replace({{budget, full}}).Simplify(), CreateExpr(2));
  EXPECT_EQ(selected.Replace({{budget, full - CreateExpr(1)}}).Simplify(), CreateExpr(1));
}

TEST_F(GenTilingEntryCoverageTest, AdaptiveQueueUsesRuntimeBudgetWithoutOverwritingIt) {
  auto graph = MakeGraph();
  ASSERT_EQ(ascgen_utils::SetAdaptiveQueueBuffers(graph, true), af::SUCCESS);
  const auto schedules = Schedule(graph);
  std::map<std::string, std::string> options{{kGenConfigType, "AxesReorder"}, {kTilingDataTypeName, "EntryTilingData"}};
  std::map<std::string, std::string> generated;
  ASSERT_TRUE(GenTilingImplAutoFuseV3("DerivedBuffers", schedules, options, generated, false));
  std::string code;
  for (const auto &entry : generated) {
    code += entry.second;
  }
  EXPECT_NE(code.find("tiling_data.set_queue_buffer_num("), std::string::npos);
  EXPECT_NE(code.find("ub_size.value = tiling_data.get_ub_size();"), std::string::npos);
  EXPECT_EQ(code.find("Variable queue_buffer_num;"), std::string::npos);
  EXPECT_EQ(code.find("int64_t ub_size = tiling_data.get_ub_size();"), std::string::npos);
  EXPECT_EQ(code.find("set_ub_size(ub_size_upper_bound)"), std::string::npos);
}

TEST_F(GenTilingEntryCoverageTest, LateHighPerfOverrideKeepsDoubleBufferAndGraphReusable) {
  auto graph = MakeGraph();
  ASSERT_EQ(ascgen_utils::SetAdaptiveQueueBuffers(graph, true), af::SUCCESS);
  const auto schedules = Schedule(graph);
  std::map<std::string, std::string> options{{kGenConfigType, "HighPerf"}, {kTilingDataTypeName, "EntryTilingData"}};
  std::map<std::string, std::string> generated;
  ASSERT_TRUE(GenTilingImplAutoFuseV3("FixedBuffers", schedules, options, generated, false));
  std::string code;
  for (const auto &entry : generated) {
    code += entry.second;
  }
  EXPECT_NE(code.find("tiling_data.set_queue_buffer_num(static_cast<uint32_t>(2"), std::string::npos);
  EXPECT_EQ(code.find("queue_buffer_num.value"), std::string::npos);
  EXPECT_TRUE(ascgen_utils::UsesAdaptiveQueueBuffers(graph));
}

TEST_F(GenTilingEntryCoverageTest, HighPerfWithoutPgoGeneratesCode) {
  auto graph = MakeGraph();
  const auto schedules = Schedule(graph);
  setenv("AUTOFUSE_FLAGS", "--autofuse_enable_pgo=true", 1);
  std::map<std::string, std::string> options{
      {kGenConfigType, "HighPerf"}, {kTilingDataTypeName, "EntryTilingData"}, {kInternalEnableAutofusePgo, "false"}};
  std::map<std::string, std::string> generated;
  ASSERT_TRUE(GenTilingImplAutoFuseV3("HighPerfWithoutPgo", schedules, options, generated, false));
  EXPECT_NE(generated.find(kTilingHeadIdentify), generated.end());
}

TEST_F(GenTilingEntryCoverageTest, ConvertsMissingWorkspaceOutputExceptionToFailure) {
  auto graph = MakeGraph();
  af::Operator workspace("missing_output", "Workspace");
  const auto node = graph.AddNode(workspace);
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->outputs().empty());
  ASSERT_TRUE(graph.CheckValid());
  std::map<std::string, std::string> options{{kGenConfigType, "HighPerf"}};
  EXPECT_FALSE(GenTilingImpl("MissingOutput", {graph}, options));
  EXPECT_EQ(kg_duration_level, 0U);
}

TEST_F(GenTilingEntryCoverageTest, AutofuseEntryDoesNotPropagateInvalidWorkspaceException) {
  auto graph = MakeGraph();
  af::Operator workspace("missing_output", "Workspace");
  const auto node = graph.AddNode(workspace);
  ASSERT_NE(node, nullptr);
  ASSERT_TRUE(node->outputs().empty());
  const auto schedules = Schedule(graph);
  std::map<std::string, std::string> options{{kGenConfigType, "HighPerf"}, {kTilingDataTypeName, "EntryTilingData"}};
  std::map<std::string, std::string> generated{{"existing", "previous contents"}};
  const auto original = generated;
  bool success = true;
  EXPECT_NO_THROW(success = GenTilingImplAutoFuseV3("MissingOutput", schedules, options, generated, false));
  EXPECT_FALSE(success);
  EXPECT_EQ(generated, original);
}
}  // namespace
}  // namespace att
