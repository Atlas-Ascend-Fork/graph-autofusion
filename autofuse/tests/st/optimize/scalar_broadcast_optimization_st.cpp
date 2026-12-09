/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "platform_context.h"
#include "optimize/graph_pass/scalar_broadcast_optimization.h"

namespace {
// 给 op 的输出设置完整的 schedule/tensor attr（repeats 表示张量视图）
template <typename Op>
void SetTensorAttrs(Op &op, const std::vector<af::AxisId> &axes, const std::vector<af::Expression> &repeats,
                    const std::vector<af::Expression> &strides, af::ComputeType compute_type, ge::DataType dtype) {
  op.attr.sched.axis = axes;
  op.attr.sched.loop_axis = axes.front();
  op.attr.api.compute_type = compute_type;
  op.attr.api.type = af::ApiType::kAPITypeCompute;
  op.y.dtype = dtype;
  *op.y.axis = axes;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
  *op.y.vectorized_axis = axes;
  *op.y.vectorized_strides = strides;
}

std::string PeerOwnerName(const af::AscNodePtr &node, int idx) {
  const auto in_anchor = node->GetInDataAnchor(idx);
  if (in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
    return "";
  }
  return std::string(in_anchor->GetPeerOutAnchor()->GetOwnerNode()->GetNamePtr());
}

// 共享标量广播 + RandInt 用例的公共建图参数
struct RandIntGraphView {
  std::vector<af::AxisId> axes;
  std::vector<af::Expression> repeats;
  std::vector<af::Expression> strides;
};

RandIntGraphView MakeRandIntGraphView(af::AscGraph &graph) {
  const auto s0 = graph.CreateSizeVar(16);
  const auto s1 = graph.CreateSizeVar(32);
  const auto z0 = graph.CreateAxis("z0", s0);
  const auto z1 = graph.CreateAxis("z1", s1);
  RandIntGraphView view;
  view.axes = {z0.id, z1.id};
  view.repeats = {s0, s1};
  view.strides = {s1, af::ops::One};
  return view;
}

// low 广播与 Mul 共享、high 广播仅喂 RandInt.x4
void BuildRandIntLowHighWithOtherConsumer(af::AscGraph &graph) {
  const auto view = MakeRandIntGraphView(graph);
  af::ascir_op::Scalar seed_s("seed_s", graph);
  seed_s.ir_attr.SetValue("42");
  seed_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Scalar low_s("low_s", graph);
  low_s.ir_attr.SetValue("0");
  low_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Scalar high_s("high_s", graph);
  high_s.ir_attr.SetValue("24");
  high_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Broadcast brc_low("brc_low");
  brc_low.x = low_s.y;
  SetTensorAttrs(brc_low, view.axes, view.repeats, view.strides, af::ComputeType::kComputeBroadcast, ge::DT_INT64);
  af::ascir_op::Broadcast brc_high("brc_high");
  brc_high.x = high_s.y;
  SetTensorAttrs(brc_high, view.axes, view.repeats, view.strides, af::ComputeType::kComputeBroadcast, ge::DT_INT64);
  af::ascir_op::Data counter_d("counter_d", graph);
  counter_d.ir_attr.SetIndex(0);
  af::ascir_op::Load counter_l("counter_l");
  counter_l.x = counter_d.y;
  SetTensorAttrs(counter_l, view.axes, view.repeats, view.strides, af::ComputeType::kComputeLoad, ge::DT_INT32);
  af::ascir_op::Data other_d("other_d", graph);
  other_d.ir_attr.SetIndex(1);
  af::ascir_op::Load other_l("other_l");
  other_l.x = other_d.y;
  SetTensorAttrs(other_l, view.axes, view.repeats, view.strides, af::ComputeType::kComputeLoad, ge::DT_INT64);
  af::ascir_op::RandInt rand_op("rand");
  rand_op.x1 = seed_s.y;
  rand_op.x2 = counter_l.y;
  rand_op.x3 = brc_low.y;
  rand_op.x4 = brc_high.y;
  SetTensorAttrs(rand_op, view.axes, view.repeats, view.strides, af::ComputeType::kComputeElewise, ge::DT_INT64);
  af::ascir_op::Mul mul_op("mul");
  mul_op.x1 = brc_low.y;
  mul_op.x2 = other_l.y;
  SetTensorAttrs(mul_op, view.axes, view.repeats, view.strides, af::ComputeType::kComputeElewise, ge::DT_INT64);
}

// 共享广播的全部消费者都是 RandInt（x3/x4）
void BuildRandIntAllConsumersRerouted(af::AscGraph &graph) {
  const auto view = MakeRandIntGraphView(graph);
  af::ascir_op::Scalar seed_s("seed_s", graph);
  seed_s.ir_attr.SetValue("42");
  seed_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Scalar low_s("low_s", graph);
  low_s.ir_attr.SetValue("0");
  low_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Broadcast brc_low("brc_low");
  brc_low.x = low_s.y;
  SetTensorAttrs(brc_low, view.axes, view.repeats, view.strides, af::ComputeType::kComputeBroadcast, ge::DT_INT64);
  af::ascir_op::Data counter_d("counter_d", graph);
  counter_d.ir_attr.SetIndex(0);
  af::ascir_op::Load counter_l("counter_l");
  counter_l.x = counter_d.y;
  SetTensorAttrs(counter_l, view.axes, view.repeats, view.strides, af::ComputeType::kComputeLoad, ge::DT_INT32);
  af::ascir_op::RandInt rand_op("rand");
  rand_op.x1 = seed_s.y;
  rand_op.x2 = counter_l.y;
  rand_op.x3 = brc_low.y;
  rand_op.x4 = brc_low.y;
  SetTensorAttrs(rand_op, view.axes, view.repeats, view.strides, af::ComputeType::kComputeElewise, ge::DT_INT64);
}

// 共享广播喂到 RandInt.x2（counter，必须为张量）
void BuildRandIntCounterInputNotRerouted(af::AscGraph &graph) {
  const auto view = MakeRandIntGraphView(graph);
  af::ascir_op::Scalar seed_s("seed_s", graph);
  seed_s.ir_attr.SetValue("42");
  seed_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Scalar low_s("low_s", graph);
  low_s.ir_attr.SetValue("0");
  low_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Broadcast brc_low("brc_low");
  brc_low.x = low_s.y;
  SetTensorAttrs(brc_low, view.axes, view.repeats, view.strides, af::ComputeType::kComputeBroadcast, ge::DT_INT64);
  af::ascir_op::Data counter_d("counter_d", graph);
  counter_d.ir_attr.SetIndex(0);
  af::ascir_op::Load counter_l("counter_l");
  counter_l.x = counter_d.y;
  SetTensorAttrs(counter_l, view.axes, view.repeats, view.strides, af::ComputeType::kComputeLoad, ge::DT_INT64);
  af::ascir_op::Data other_d("other_d", graph);
  other_d.ir_attr.SetIndex(1);
  af::ascir_op::Load other_l("other_l");
  other_l.x = other_d.y;
  SetTensorAttrs(other_l, view.axes, view.repeats, view.strides, af::ComputeType::kComputeLoad, ge::DT_INT64);
  af::ascir_op::RandInt rand_op("rand");
  rand_op.x1 = seed_s.y;
  rand_op.x2 = brc_low.y;
  rand_op.x3 = counter_l.y;
  rand_op.x4 = other_l.y;
  SetTensorAttrs(rand_op, view.axes, view.repeats, view.strides, af::ComputeType::kComputeElewise, ge::DT_INT64);
  af::ascir_op::Mul mul_op("mul");
  mul_op.x1 = brc_low.y;
  mul_op.x2 = other_l.y;
  SetTensorAttrs(mul_op, view.axes, view.repeats, view.strides, af::ComputeType::kComputeElewise, ge::DT_INT64);
}

// 共享广播的源是标量视图的 Load（非常量 Scalar）
void BuildSharedScalarBrcNonScalarSource(af::AscGraph &graph) {
  const auto view = MakeRandIntGraphView(graph);
  const std::vector<af::Expression> scalar_rep{af::ops::One, af::ops::One};
  const std::vector<af::Expression> scalar_str{af::ops::Zero, af::ops::Zero};
  af::ascir_op::Data data0("data0", graph);
  data0.ir_attr.SetIndex(0);
  af::ascir_op::Load load_scalar("load_scalar");
  load_scalar.x = data0.y;
  SetTensorAttrs(load_scalar, view.axes, scalar_rep, scalar_str, af::ComputeType::kComputeLoad, ge::DT_INT64);
  af::ascir_op::Broadcast brc("brc");
  brc.x = load_scalar.y;
  SetTensorAttrs(brc, view.axes, view.repeats, view.strides, af::ComputeType::kComputeBroadcast, ge::DT_INT64);
  af::ascir_op::Store store1("store1");
  store1.x = brc.y;
  SetTensorAttrs(store1, view.axes, view.repeats, view.strides, af::ComputeType::kComputeStore, ge::DT_INT64);
  af::ascir_op::Store store2("store2");
  store2.x = brc.y;
  SetTensorAttrs(store2, view.axes, view.repeats, view.strides, af::ComputeType::kComputeStore, ge::DT_INT64);
}

// 共享广播 c8 同时喂 RandInt.x4 与 Add.x2：摘掉 RandInt 后广播仍喂 Add（退化为单消费者保留）
void BuildRandIntSharedBrcWithAdd(af::AscGraph &graph) {
  const auto view = MakeRandIntGraphView(graph);
  af::ascir_op::Scalar seed_s("seed_s", graph);
  seed_s.ir_attr.SetValue("42");
  seed_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Scalar low_s("low_s", graph);
  low_s.ir_attr.SetValue("-8");
  low_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Scalar c8_s("c8_s", graph);
  c8_s.ir_attr.SetValue("8");
  c8_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Broadcast brc8("brc8");
  brc8.x = c8_s.y;
  SetTensorAttrs(brc8, view.axes, view.repeats, view.strides, af::ComputeType::kComputeBroadcast, ge::DT_INT64);
  af::ascir_op::Data counter_d("counter_d", graph);
  counter_d.ir_attr.SetIndex(0);
  af::ascir_op::Load counter_l("counter_l");
  counter_l.x = counter_d.y;
  SetTensorAttrs(counter_l, view.axes, view.repeats, view.strides, af::ComputeType::kComputeLoad, ge::DT_INT64);
  af::ascir_op::RandInt rand_op("rand");
  rand_op.x1 = seed_s.y;
  rand_op.x2 = counter_l.y;
  rand_op.x3 = low_s.y;
  rand_op.x4 = brc8.y;
  SetTensorAttrs(rand_op, view.axes, view.repeats, view.strides, af::ComputeType::kComputeElewise, ge::DT_INT64);
  af::ascir_op::Add add_op("add");
  add_op.x1 = rand_op.y;
  add_op.x2 = brc8.y;
  SetTensorAttrs(add_op, view.axes, view.repeats, view.strides, af::ComputeType::kComputeElewise, ge::DT_INT64);
}
}  // namespace

class ScalarBroadcastOptimizationSt : public ::testing::Test {
 protected:
  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
  }
};

// 共享标量广播（out-degree>1）同时喂 RandInt.x3 与 Mul：
// RandInt 改读专属克隆标量（low_s_for_brc_low）；brc_high 只被 RandInt.x4 使用，整体折叠成 high_s。
TEST_F(ScalarBroadcastOptimizationSt, RandIntLowHighStayScalarWithOtherConsumer) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");  // 显式指定 v2 平台以解析 RandInt codegen impl
  af::AscGraph graph("randint_scalar_low_high_with_other_consumer");
  BuildRandIntLowHighWithOtherConsumer(graph);
  optimize::ScalarBroadcastOptimizationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  const auto rand_node = graph.FindNode("rand");
  const auto mul_node = graph.FindNode("mul");
  ASSERT_NE(rand_node, nullptr);
  ASSERT_NE(mul_node, nullptr);
  EXPECT_EQ(PeerOwnerName(rand_node, 2), "low_s_for_brc_low");
  EXPECT_EQ(PeerOwnerName(rand_node, 3), "high_s");
  EXPECT_NE(graph.FindNode("brc_low"), nullptr);
  EXPECT_EQ(graph.FindNode("brc_high"), nullptr);
  EXPECT_EQ(PeerOwnerName(mul_node, 0), "brc_low");
}

// 共享标量广播的消费者全部是 RandInt（x3/x4）：RandInt 改读专属克隆标量，广播被整体移除。
// 共享标量广播的消费者全部是 RandInt（x3/x4）：改接后广播被整体移除，且直接复用原始 Scalar，
// 不产生克隆、不留下孤立 Scalar。
TEST_F(ScalarBroadcastOptimizationSt, RandIntAllConsumersReroutedRemovesBroadcast) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("randint_scalar_all_consumers_rerouted");
  BuildRandIntAllConsumersRerouted(graph);
  optimize::ScalarBroadcastOptimizationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_EQ(graph.FindNode("brc_low"), nullptr);
  const auto rand_node = graph.FindNode("rand");
  const auto low_node = graph.FindNode("low_s");
  ASSERT_NE(rand_node, nullptr);
  ASSERT_NE(low_node, nullptr);
  EXPECT_EQ(PeerOwnerName(rand_node, 2), "low_s");
  EXPECT_EQ(PeerOwnerName(rand_node, 3), "low_s");
  EXPECT_GT(low_node->GetOutDataNodesSize(), 0U);
}

// 共享标量广播喂到 RandInt.x2（counter，必须为张量，不支持标量）：跳过改接，广播保持原样。
TEST_F(ScalarBroadcastOptimizationSt, RandIntCounterInputNotRerouted) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("randint_scalar_counter_input_not_rerouted");
  BuildRandIntCounterInputNotRerouted(graph);
  optimize::ScalarBroadcastOptimizationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_NE(graph.FindNode("brc_low"), nullptr);
  const auto rand_node = graph.FindNode("rand");
  ASSERT_NE(rand_node, nullptr);
  EXPECT_EQ(PeerOwnerName(rand_node, 1), "brc_low");
}

// 共享标量广播的源不是常量 Scalar（这里为标量视图的 Load），无法安全克隆：保持原图不变。
TEST_F(ScalarBroadcastOptimizationSt, SharedScalarBrcFromNonScalarSourcePreserved) {
  af::AscGraph graph("shared_scalar_brc_non_scalar_source");
  BuildSharedScalarBrcNonScalarSource(graph);
  optimize::ScalarBroadcastOptimizationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_NE(graph.FindNode("brc"), nullptr);
  EXPECT_EQ(graph.FindNode("load_scalar_for_brc"), nullptr);
}

// 回归：共享广播被 RandInt 摘边后仍要给其它消费者（Add）供数，其输出 repeats/strides 不能被清空，
// 否则调度阶段会报 empty vectorized_axis / axis split 失败（曾被误判为“单消费者广播视图丢失”）。
TEST_F(ScalarBroadcastOptimizationSt, RandIntSharedBrcKeepsViewForOtherConsumer) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("randint_shared_brc_keeps_view");
  BuildRandIntSharedBrcWithAdd(graph);
  optimize::ScalarBroadcastOptimizationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  const auto brc8 = graph.FindNode("brc8");
  const auto rand_node = graph.FindNode("rand");
  const auto add_node = graph.FindNode("add");
  ASSERT_NE(brc8, nullptr);
  ASSERT_NE(rand_node, nullptr);
  ASSERT_NE(add_node, nullptr);
  // 广播保留给 Add，且视图未被摘边破坏
  EXPECT_EQ(PeerOwnerName(add_node, 1), "brc8");
  EXPECT_FALSE(brc8->outputs[0].attr.repeats.empty());
  EXPECT_FALSE(brc8->outputs[0].attr.strides.empty());
  // RandInt.x4 改接到克隆标量
  EXPECT_EQ(PeerOwnerName(rand_node, 3), "c8_s_for_brc8");
}
