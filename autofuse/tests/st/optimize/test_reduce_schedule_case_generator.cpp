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

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "asc_graph_builder.h"
#include "common_utils.h"
#include "schedule_result.h"
#include "task_generator/reduce_schedule_case_generator.h"

using namespace af::ascir_op;

namespace optimize {
namespace {
bool HasReduceTemplateType(const std::vector<ScheduleTask> &tasks, ReduceTemplateType reduce_type) {
  for (const auto &task : tasks) {
    if (task.reduce_type == reduce_type) {
      return true;
    }
  }
  return false;
}

bool HasTemplateSemanticName(const std::vector<ScheduleTask> &tasks, const std::string &semantic_name) {
  for (const auto &task : tasks) {
    if (task.semantic_name == semantic_name) {
      return true;
    }
  }
  return false;
}

std::vector<af::AxisId> CreateFourAxes(af::AscGraph &graph, std::vector<af::Expression> &sizes) {
  sizes = {graph.CreateSizeVar(128), graph.CreateSizeVar(64), graph.CreateSizeVar(32), graph.CreateSizeVar(16)};
  auto z0 = graph.CreateAxis("z0", sizes[0]);
  auto z1 = graph.CreateAxis("z1", sizes[1]);
  auto z2 = graph.CreateAxis("z2", sizes[2]);
  auto z3 = graph.CreateAxis("z3", sizes[3]);
  return {z0.id, z1.id, z2.id, z3.id};
}

void InitFourAxisLoad(Load &load, af::AscGraph &graph, const std::vector<af::AxisId> &axes,
                      const std::vector<af::Expression> &sizes) {
  Data data("data", graph);
  data.y.dtype = af::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  load.attr.sched.axis = axes;
  load.x = data.y;
  *load.y.axis = axes;
  load.y.dtype = af::DT_FLOAT;
  *load.y.strides = {sizes[1] * sizes[2] * sizes[3], sizes[2] * sizes[3], sizes[3], af::ops::One};
  *load.y.repeats = sizes;
}

af::AscGraph ConstructReduceTailFullLoadFourAxis(const std::string &name, int32_t native_attr = -1) {
  af::AscGraph graph(name.c_str());
  std::vector<af::Expression> sizes;
  const auto axes = CreateFourAxes(graph, sizes);
  Load load("load");
  InitFourAxisLoad(load, graph, axes, sizes);

  Sum sum("sum");
  if (native_attr >= 0) {
    EXPECT_EQ(sum.ir_attr.SetNative_layernorm_reduce(native_attr != 0), af::GRAPH_SUCCESS);
  }
  sum.attr.sched.axis = axes;
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.x = load.y;
  *sum.y.axis = axes;
  sum.y.dtype = af::DT_FLOAT;
  *sum.y.repeats = {sizes[0], sizes[1], sizes[2], af::ops::One};
  *sum.y.strides = {sizes[1] * sizes[2], sizes[2], af::ops::One, af::ops::Zero};

  Store store_op("store");
  store_op.attr.sched.axis = axes;
  store_op.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op.x = sum.y;
  *store_op.y.axis = *sum.y.axis;
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = *sum.y.strides;
  *store_op.y.repeats = *sum.y.repeats;

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  return graph;
}

af::AscGraph ConstructSoftmaxUnchangedTailRepeatFourAxis(const std::string &name) {
  af::AscGraph graph(name.c_str());
  std::vector<af::Expression> sizes;
  const auto axes = CreateFourAxes(graph, sizes);
  Load load("load");
  InitFourAxisLoad(load, graph, axes, sizes);

  Softmax softmax("softmax");
  softmax.attr.sched.axis = axes;
  softmax.attr.api.compute_type = af::ComputeType::kComputeReduce;
  softmax.x = load.y;
  *softmax.y.axis = axes;
  softmax.y.dtype = af::DT_FLOAT;
  *softmax.y.strides = *load.y.strides;
  *softmax.y.repeats = *load.y.repeats;

  Store store_op("store");
  store_op.attr.sched.axis = axes;
  store_op.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op.x = softmax.y;
  *store_op.y.axis = *softmax.y.axis;
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = *softmax.y.strides;
  *store_op.y.repeats = *softmax.y.repeats;

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  return graph;
}

ascir::ScheduledResult MakeReduceTemplateResult(const af::AscGraph &graph, bool is_all_load) {
  ascir::ScheduledResult result;
  result.is_reduce_mem_reuse = is_all_load;
  ascir::ScheduleGroup group;
  group.impl_graphs.emplace_back(graph.GetName().c_str());
  EXPECT_TRUE(group.impl_graphs.back().CopyFrom(graph));
  result.schedule_groups.emplace_back(std::move(group));
  return result;
}

void AppendReduceTemplates(ascir::FusedScheduledResult &fused, const af::AscGraph &graph, size_t common_count,
                           size_t all_load_count) {
  std::vector<ascir::ScheduledResult> results;
  for (size_t i = 0U; i < common_count; ++i) {
    results.emplace_back(MakeReduceTemplateResult(graph, false));
  }
  for (size_t i = 0U; i < all_load_count; ++i) {
    results.emplace_back(MakeReduceTemplateResult(graph, true));
  }
  fused.node_idx_to_scheduled_results.emplace_back(std::move(results));
}
}  // namespace

TEST(ReduceScheduleCaseGeneratorSt, TestReduce_AllLoadTailReduceFourAxis) {
  auto graph = ConstructReduceTailFullLoadFourAxis("REDUCE_TAIL_FULL_LOAD_FOUR_AXIS");
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST(ReduceScheduleCaseGeneratorSt, TestReduce_NativeLayerNormFullTailKeepsCommonFallback) {
  auto graph = ConstructReduceTailFullLoadFourAxis("REDUCE_NATIVE_LAYERNORM_FULL_TAIL", 1);
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST(ReduceScheduleCaseGeneratorSt, TestReduce_AllLoadSoftmaxUnchangedTailRepeat) {
  auto graph = ConstructSoftmaxUnchangedTailRepeatFourAxis("REDUCE_SOFTMAX_UNCHANGED_TAIL_REPEAT");
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

// 嵌套分叉结构: 外层 load0 分叉 {element0, element1}, 内层 element1 分叉 {reduce0, reduce1},
// element0 分支与 reduce0 分支在 merge 汇聚(存在经过 load0 的 norm 环):
//   load0 ──► element0 ──────────────► merge ──► store0 ──► output0
//     │                                     ▲
//     └──► element1 ──► reduce0 ────────────┘
//                 └──► reduce1 ──► store1 ──► output1
// FindInputMultiOutputNode 从 reduce0 沿输入方向 BFS 命中最近的(内层)多输出节点 element1 即止,
// 外层分叉点 load0 被遮蔽, 重计算切分只拆散 element1 的分叉, 经 load0 的 fork-reconverge 环
// 残留。兜底校验检出残留环, 判定不符合重计算模板生成条件, 丢弃该模板, 图由 Common/AllLoad 兜底。
TEST(ReduceScheduleCaseGeneratorSt, TestReduce_NormRecomputeNestedForkResidualLoopSkipsTemplate) {
  auto graph = af::testing::AscGraphBuilder("REDUCE_NORM_RECOMPUTE_NESTED_FORK")
                   .Loops({af::testing::Sym(128), af::testing::Sym(64)})
                   .Data("data0", 0)
                   .Load("load0", "data0")
                   .Abs("element0", "load0")
                   .Relu("element1", "load0")
                   .Sum("reduce0", "element1", {1})
                   .Sum("reduce1", "element1", {1})
                   .Mul("merge", "element0", "reduce0")
                   .Store("store0", "merge")
                   .Output("output0", "store0", 0)
                   .Store("store1", "reduce1")
                   .Output("output1", "store1", 1)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  // 残留环未消解, NormRecompute 模板被兜底丢弃; 图仍由其余模板兜底
  EXPECT_FALSE(HasTemplateSemanticName(tasks, ascgen_utils::template_semantic::kReduceNormRecompute));
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST(ReduceScheduleCaseGeneratorSt, TestPreferAllLoadForOrderedLayerNorm_DropsOtherTemplatesWhenAllLoadSurvives) {
  auto graph = ConstructReduceTailFullLoadFourAxis("NATIVE_LAYERNORM_PREFER_ALL_LOAD", 1);
  ascir::FusedScheduledResult fused;
  AppendReduceTemplates(fused, graph, 2U, 1U);
  ASSERT_EQ(ReducePartitionCaseGenerator::PreferAllLoadForOrderedLayerNorm(fused), af::SUCCESS);
  const auto &kept = fused.node_idx_to_scheduled_results[0];
  ASSERT_EQ(kept.size(), 1U);
  EXPECT_TRUE(kept[0].is_reduce_mem_reuse);
}

TEST(ReduceScheduleCaseGeneratorSt, TestPreferAllLoadForOrderedLayerNorm_KeepsFallbackWithoutAllLoad) {
  auto graph = ConstructReduceTailFullLoadFourAxis("NATIVE_LAYERNORM_WITHOUT_ALL_LOAD", 1);
  ascir::FusedScheduledResult fused;
  AppendReduceTemplates(fused, graph, 2U, 0U);
  ASSERT_EQ(ReducePartitionCaseGenerator::PreferAllLoadForOrderedLayerNorm(fused), af::SUCCESS);
  const auto &kept = fused.node_idx_to_scheduled_results[0];
  ASSERT_EQ(kept.size(), 2U);
  EXPECT_FALSE(kept[0].is_reduce_mem_reuse);
  EXPECT_FALSE(kept[1].is_reduce_mem_reuse);
}

TEST(ReduceScheduleCaseGeneratorSt, TestPreferAllLoadForOrderedLayerNorm_IgnoresGraphsWithoutNativeLayerNorm) {
  auto plain_graph = ConstructReduceTailFullLoadFourAxis("PLAIN_REDUCE_PREFER_ALL_LOAD");
  auto graph = ConstructReduceTailFullLoadFourAxis("NATIVE_LAYERNORM_PREFER_ALL_LOAD_SECOND_NODE", 1);
  ascir::FusedScheduledResult fused;
  AppendReduceTemplates(fused, plain_graph, 1U, 1U);
  AppendReduceTemplates(fused, graph, 1U, 1U);
  ASSERT_EQ(ReducePartitionCaseGenerator::PreferAllLoadForOrderedLayerNorm(fused), af::SUCCESS);
  EXPECT_EQ(fused.node_idx_to_scheduled_results[0].size(), 2U);
  ASSERT_EQ(fused.node_idx_to_scheduled_results[1].size(), 1U);
  EXPECT_TRUE(fused.node_idx_to_scheduled_results[1][0].is_reduce_mem_reuse);
}
}  // namespace optimize
