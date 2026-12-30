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

#include <string>
#include <vector>

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph_utils.h"
#include "node_utils.h"
#include "optimize/graph_pass/cyclic_external_lift_pass.h"
#include "optimize/platform/v1/pass_runner_v1.h"
#include "schedule_utils.h"

namespace optimize {
namespace {
using af::Expression;
using af::ascir_op::Add;
using af::ascir_op::Broadcast;
using af::ascir_op::Data;
using af::ascir_op::Load;
using af::ascir_op::Mean;
using af::ascir_op::Output;
using af::ascir_op::Store;

class ScopedTestPlatform {
 public:
  explicit ScopedTestPlatform(const char *platform) {
    ge::PlatformContext::GetInstance().SetPlatform(platform);
  }
  ~ScopedTestPlatform() {
    ge::PlatformContext::GetInstance().Reset();
  }
};

void SetTensorAttr(af::AscOpOutput &tensor, const std::vector<af::AxisId> &axes,
                   const std::vector<af::Expression> &repeats, const std::vector<af::Expression> &strides) {
  tensor.dtype = ge::DT_FLOAT16;
  *tensor.axis = axes;
  *tensor.repeats = repeats;
  *tensor.strides = strides;
}

template <typename Op>
void SetComputeAttr(Op &op, const std::vector<af::AxisId> &axes) {
  op.attr.sched.axis = axes;
  op.attr.sched.loop_axis = axes.front();
}

std::vector<af::AscNodePtr> FindNodesByType(const af::AscGraph &graph, const std::string &type) {
  std::vector<af::AscNodePtr> nodes;
  for (const auto &node : af::AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetType() == type) {
      nodes.emplace_back(std::dynamic_pointer_cast<af::AscNode>(node));
    }
  }
  return nodes;
}

struct LiftConfig {
  bool lift_a = true;
  bool lift_b = true;
  bool lift_c = true;
  bool lift_d = false;
  bool reduce_node = false;
  bool middle_broadcast = false;
  bool ub_scalar_input = false;
  bool view_axis_in_broadcast = false;
};

struct LiftGraph {
  af::AscGraph graph{"cyclic_external_lift"};
  af::Expression A;
  af::Expression B;
  af::Expression C;
  af::Expression D;
  af::Expression E;
};

// 构造 5 轴(A B C D E)图: Data 紧凑 + Load + 显式 Broadcast 链(每个 Broadcast 展开一轴) + Add + Store + Output
struct LiftGraphExpr {
  Expression A;
  Expression B;
  Expression C;
  Expression D;
  Expression E;
  Expression ONE;
  Expression ZERO;
  std::vector<Expression> compact_repeats;
  std::vector<Expression> compact_strides;
  std::vector<Expression> ub_scalar_repeats;
};

std::vector<af::AxisId> InitLiftGraph(LiftGraph &result, LiftGraphExpr &expr) {
  af::AscGraph &graph = result.graph;
  expr.ONE = af::Symbol(1);
  expr.ZERO = af::Symbol(0);
  result.A = graph.CreateSizeVar("A");
  result.B = graph.CreateSizeVar("B");
  result.C = graph.CreateSizeVar("C");
  result.D = graph.CreateSizeVar("D");
  result.E = graph.CreateSizeVar("E");
  expr.A = result.A;
  expr.B = result.B;
  expr.C = result.C;
  expr.D = result.D;
  expr.E = result.E;
  const auto a = graph.CreateAxis("A", expr.A);
  const auto b = graph.CreateAxis("B", expr.B);
  const auto c = graph.CreateAxis("C", expr.C);
  const auto d = graph.CreateAxis("D", expr.D);
  const auto e = graph.CreateAxis("E", expr.E);
  std::vector<af::AxisId> axes{a.id, b.id, c.id, d.id, e.id};
  expr.compact_repeats = {expr.ONE, expr.ONE, expr.ONE, expr.D, expr.E};
  expr.compact_strides = {expr.ZERO, expr.ZERO, expr.ZERO, expr.E, expr.ONE};
  expr.ub_scalar_repeats = {expr.ONE, expr.ONE, expr.ONE, expr.ONE, expr.ONE};
  return axes;
}

void ConnectMiddleBroadcastInput(const std::vector<af::AxisId> &axes, const LiftGraphExpr &expr,
                                 af::AscOpOutput &load_y, Add *mid_add, Broadcast *mid_brc, Add *add) {
  mid_add->x1 = load_y;
  mid_add->x2 = load_y;
  SetComputeAttr(*mid_add, axes);
  mid_add->attr.api.compute_type = af::ComputeType::kComputeElewise;
  mid_add->attr.api.type = af::ApiType::kAPITypeCompute;
  SetTensorAttr(mid_add->y, axes, expr.compact_repeats, expr.compact_strides);

  mid_brc->x = mid_add->y;
  SetComputeAttr(*mid_brc, axes);
  mid_brc->attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  mid_brc->attr.api.type = af::ApiType::kAPITypeCompute;
  SetTensorAttr(mid_brc->y, axes, {expr.A, expr.B, expr.C, expr.D, expr.E},
                {expr.B * expr.C * expr.D * expr.E, expr.C * expr.D * expr.E, expr.D * expr.E, expr.E, expr.ONE});

  add->x1 = mid_brc->y;
  add->x2 = mid_brc->y;
}

void ConnectBroadcastChainInput(const LiftConfig &config, const std::vector<af::AxisId> &axes,
                                const LiftGraphExpr &expr, af::AscOpOutput &load_y, Broadcast *brc_d, Broadcast *brc_c,
                                Broadcast *brc_b, Broadcast *brc_a, Mean *mean, Add *add) {
  af::AscOpOutput *cur_out = &load_y;
  std::vector<Expression> cur_repeats = config.ub_scalar_input ? expr.ub_scalar_repeats : expr.compact_repeats;
  const std::vector<std::pair<Broadcast *, size_t>> chain{{brc_d, 3U}, {brc_c, 2U}, {brc_b, 1U}, {brc_a, 0U}};
  const std::vector<bool> lift_flags{config.lift_d, config.lift_c, config.lift_b, config.lift_a};
  const std::vector<Expression> axis_symbols{expr.A, expr.B, expr.C, expr.D, expr.E};
  for (size_t i = 0U; i < chain.size(); ++i) {
    if (!lift_flags[i]) {
      continue;
    }
    auto next_repeats = cur_repeats;
    next_repeats[chain[i].second] = axis_symbols[chain[i].second];
    std::vector<Expression> next_strides;
    EXPECT_EQ(ScheduleUtils::RecalculateStridesFromRepeats(next_repeats, next_strides), af::SUCCESS);
    Broadcast *brc = chain[i].first;
    brc->x = *cur_out;
    SetComputeAttr(*brc, axes);
    brc->attr.api.compute_type = af::ComputeType::kComputeBroadcast;
    brc->attr.api.type = af::ApiType::kAPITypeCompute;
    SetTensorAttr(brc->y, axes, next_repeats, next_strides);
    cur_out = &brc->y;
    cur_repeats = next_repeats;
  }

  if (config.reduce_node) {
    mean->x = *cur_out;
    SetComputeAttr(*mean, axes);
    mean->attr.api.compute_type = af::ComputeType::kComputeReduce;
    mean->attr.api.type = af::ApiType::kAPITypeCompute;
    std::vector<Expression> mean_strides;
    EXPECT_EQ(ScheduleUtils::RecalculateStridesFromRepeats(cur_repeats, mean_strides), af::SUCCESS);
    SetTensorAttr(mean->y, axes, cur_repeats, mean_strides);
    add->x1 = mean->y;
  } else {
    add->x1 = *cur_out;
  }
  add->x2 = *cur_out;
}

void ConnectLiftGraphOutput(const LiftConfig &config, const std::vector<af::AxisId> &axes, const LiftGraphExpr &expr,
                            Add *add, Store *store, Output *output, af::AxisId loop_axis) {
  SetComputeAttr(*add, axes);
  add->attr.api.compute_type = af::ComputeType::kComputeElewise;
  add->attr.api.type = af::ApiType::kAPITypeCompute;
  if (config.view_axis_in_broadcast) {
    SetTensorAttr(add->y, axes, {expr.A, expr.ONE, expr.C, expr.D, expr.E},
                  {expr.C * expr.D * expr.E, expr.ZERO, expr.D * expr.E, expr.E, expr.ONE});
  } else {
    SetTensorAttr(add->y, axes, {expr.A, expr.B, expr.C, expr.D, expr.E},
                  {expr.B * expr.C * expr.D * expr.E, expr.C * expr.D * expr.E, expr.D * expr.E, expr.E, expr.ONE});
  }

  store->x = add->y;
  SetComputeAttr(*store, axes);
  store->attr.api.compute_type = af::ComputeType::kComputeStore;
  store->attr.api.type = af::ApiType::kAPITypeCompute;
  SetTensorAttr(store->y, axes, {expr.A, expr.B, expr.C, expr.D, expr.E},
                {expr.B * expr.C * expr.D * expr.E, expr.C * expr.D * expr.E, expr.D * expr.E, expr.E, expr.ONE});

  output->x = store->y;
  output->ir_attr.SetIndex(0);
  output->attr.sched.axis = axes;
  output->attr.sched.loop_axis = loop_axis;
  output->attr.api.type = af::ApiType::kAPITypeBuffer;
  output->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  SetTensorAttr(output->y, axes, {expr.A, expr.B, expr.C, expr.D, expr.E},
                {expr.B * expr.C * expr.D * expr.E, expr.C * expr.D * expr.E, expr.D * expr.E, expr.E, expr.ONE});
}

LiftGraph BuildLiftGraph(const LiftConfig &config) {
  LiftGraph result;
  LiftGraphExpr expr;
  std::vector<af::AxisId> axes = InitLiftGraph(result, expr);
  af::AscGraph &graph = result.graph;

  Data data("data", graph);
  data.ir_attr.SetIndex(0);
  data.attr.sched.axis = axes;
  data.attr.sched.loop_axis = axes[2];
  SetTensorAttr(data.y, axes, config.ub_scalar_input ? expr.ub_scalar_repeats : expr.compact_repeats,
                expr.compact_strides);

  Load load("load");
  load.x = data.y;
  SetComputeAttr(load, axes);
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.type = af::ApiType::kAPITypeCompute;
  SetTensorAttr(load.y, axes, config.ub_scalar_input ? expr.ub_scalar_repeats : expr.compact_repeats,
                expr.compact_strides);

  Broadcast brc_d("brc_d");
  Broadcast brc_c("brc_c");
  Broadcast brc_b("brc_b");
  Broadcast brc_a("brc_a");
  Add mid_add("mid_add");
  Broadcast mid_brc("mid_brc");
  Mean mean("mean");
  Add add("add");
  Store store("store");
  Output output("output");

  if (config.middle_broadcast) {
    ConnectMiddleBroadcastInput(axes, expr, load.y, &mid_add, &mid_brc, &add);
  } else {
    ConnectBroadcastChainInput(config, axes, expr, load.y, &brc_d, &brc_c, &brc_b, &brc_a, &mean, &add);
  }
  ConnectLiftGraphOutput(config, axes, expr, &add, &store, &output, axes[2]);

  EXPECT_EQ(ScheduleUtils::TopologicalSorting(graph), af::SUCCESS);
  return result;
}
}  // namespace

// 对照 GE Adaption_CyclicExternalLiftPassMutilReference_OK: 外轴连续广播外提到 Store 前
TEST(CyclicExternalLiftPassTest, LiftsOuterBroadcastToStore) {
  ScopedTestPlatform platform("2201");
  auto lift_graph = BuildLiftGraph(LiftConfig{});
  auto &graph = lift_graph.graph;

  CyclicExternalLiftPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  // 原广播链删除, Store 前新插 3 个 Broadcast
  EXPECT_EQ(graph.FindNode("brc_c"), nullptr);
  EXPECT_EQ(graph.FindNode("brc_b"), nullptr);
  EXPECT_EQ(graph.FindNode("brc_a"), nullptr);
  const auto broadcasts = FindNodesByType(graph, af::ascir_op::Broadcast::Type);
  ASSERT_EQ(broadcasts.size(), 3UL);

  // 拓扑序属性逐一对照 GE 断言: 贴 peer 的紧凑, 贴 store 的完整展开
  const auto ONE = af::Symbol(1);
  const auto ZERO = af::Symbol(0);
  const auto &A = lift_graph.A;
  const auto &B = lift_graph.B;
  const auto &C = lift_graph.C;
  const auto &D = lift_graph.D;
  const auto &E = lift_graph.E;
  const std::vector<af::AxisId> expect_axis{0, 1, 2, 3, 4};
  const std::vector<std::vector<af::Expression>> expect_repeats{
      {ONE, ONE, C, D, E}, {ONE, B, C, D, E}, {A, B, C, D, E}};
  const std::vector<std::vector<af::Expression>> expect_strides{
      {ZERO, ZERO, D * E, E, ONE}, {ZERO, C * D * E, D * E, E, ONE}, {B * C * D * E, C * D * E, D * E, E, ONE}};
  for (size_t i = 0U; i < broadcasts.size(); ++i) {
    const auto &attr = broadcasts[i]->outputs[0].attr;
    EXPECT_EQ(attr.axis, expect_axis);
    EXPECT_EQ(attr.repeats, expect_repeats[i]);
    EXPECT_EQ(attr.strides, expect_strides[i]);
    EXPECT_EQ(attr.dtype, ge::DT_FLOAT16);
  }

  // Store 的直接前驱是 Broadcast
  const auto store = graph.FindNode("store");
  ASSERT_NE(store, nullptr);
  const auto store_peer = store->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
  EXPECT_EQ(store_peer->GetType(), af::ascir_op::Broadcast::Type);

  // Add 的广播轴 repeat 已压缩为 1
  const auto add = graph.FindNode("add");
  ASSERT_NE(add, nullptr);
  EXPECT_EQ(add->outputs[0].attr.repeats, std::vector<af::Expression>({ONE, ONE, ONE, D, E}));
}

TEST(CyclicExternalLiftPassTest, SkipsWhenReduceExists) {
  ScopedTestPlatform platform("2201");
  LiftConfig config;
  config.reduce_node = true;
  auto lift_graph = BuildLiftGraph(config);
  auto &graph = lift_graph.graph;

  CyclicExternalLiftPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_NE(graph.FindNode("brc_a"), nullptr);
  EXPECT_EQ(FindNodesByType(graph, af::ascir_op::Broadcast::Type).size(), 3UL);
}

TEST(CyclicExternalLiftPassTest, SkipsWhenBroadcastNotAfterLoad) {
  ScopedTestPlatform platform("2201");
  LiftConfig config;
  config.middle_broadcast = true;
  auto lift_graph = BuildLiftGraph(config);
  auto &graph = lift_graph.graph;

  CyclicExternalLiftPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_NE(graph.FindNode("mid_brc"), nullptr);
  EXPECT_EQ(FindNodesByType(graph, af::ascir_op::Broadcast::Type).size(), 1UL);
}

TEST(CyclicExternalLiftPassTest, SkipsWhenInputIsUbScalar) {
  ScopedTestPlatform platform("2201");
  LiftConfig config;
  config.ub_scalar_input = true;
  auto lift_graph = BuildLiftGraph(config);
  auto &graph = lift_graph.graph;

  CyclicExternalLiftPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_NE(graph.FindNode("brc_a"), nullptr);
  EXPECT_EQ(FindNodesByType(graph, af::ascir_op::Broadcast::Type).size(), 3UL);
}

TEST(CyclicExternalLiftPassTest, SkipsWhenAxisNotOuterContinuous) {
  ScopedTestPlatform platform("2201");
  LiftConfig config;
  config.lift_a = false;
  config.lift_c = false;
  config.lift_d = true;
  auto lift_graph = BuildLiftGraph(config);
  auto &graph = lift_graph.graph;

  CyclicExternalLiftPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_NE(graph.FindNode("brc_b"), nullptr);
  EXPECT_NE(graph.FindNode("brc_d"), nullptr);
  EXPECT_EQ(FindNodesByType(graph, af::ascir_op::Broadcast::Type).size(), 2UL);
}

TEST(CyclicExternalLiftPassTest, SkipsWhenViewOpAxisInBroadcastAxis) {
  ScopedTestPlatform platform("2201");
  LiftConfig config;
  config.lift_c = false;
  config.view_axis_in_broadcast = true;
  auto lift_graph = BuildLiftGraph(config);
  auto &graph = lift_graph.graph;

  CyclicExternalLiftPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_NE(graph.FindNode("brc_a"), nullptr);
  EXPECT_NE(graph.FindNode("brc_b"), nullptr);
  EXPECT_EQ(FindNodesByType(graph, af::ascir_op::Broadcast::Type).size(), 2UL);
}

// V1 平台管线装载验证: 外提在 V1 runner 中生效(原广播链被删除)
TEST(CyclicExternalLiftPassTest, RunsInV1Pipeline) {
  ScopedTestPlatform platform("2201");
  auto lift_graph = BuildLiftGraph(LiftConfig{});
  auto &graph = lift_graph.graph;

  PassRunnerV1 runner;
  ASSERT_EQ(runner.RunPasses(graph), af::SUCCESS);

  EXPECT_EQ(graph.FindNode("brc_a"), nullptr);
  EXPECT_EQ(graph.FindNode("brc_c"), nullptr);
}

}  // namespace optimize
