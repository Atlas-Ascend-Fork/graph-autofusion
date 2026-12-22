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

#include "asc_graph_builder.h"
#include "autoschedule/autoschedule.h"
#include "ascgraph_info_complete.h"
#include "runtime_stub.h"

using namespace af;
using namespace af::testing;
using namespace optimize::autoschedule;

namespace {
class AutoScheduleScalarParamLoadTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto stub_v1 = std::make_shared<ge::RuntimeStub>();
    ge::RuntimeStub::SetInstance(stub_v1);
  }

  void TearDown() override {}
};

// 断言 actual 节点的 loop_axis 已赋值，且与 expected 节点的 loop_axis 相同
void ExpectSameLoopAxis(const af::AscGraph &graph, const char *actual, const char *expected) {
  const auto actual_node = graph.FindNode(actual);
  const auto expected_node = graph.FindNode(expected);
  ASSERT_NE(actual_node, nullptr);
  ASSERT_NE(expected_node, nullptr);
  EXPECT_NE(actual_node->attr.sched.loop_axis, af::kIdNone);
  EXPECT_EQ(actual_node->attr.sched.loop_axis, expected_node->attr.sched.loop_axis);
}

// 标量参数 load_s 及其 GM 输入 data_s、workspace 标量 load_ws 及其输入 ws 都是全退化视图：
// 这些退化轴不是归约轴。load_s、load_ws 自身的 loop_axis 应与普通 load_x 一致；
// 直接消费 load_s 的 mul，其 loop_axis 应与只消费 brc 输出的 abs_ref 一致
//   data_x -> load_x -> sum(R) -> brc -+-> abs_ref -+
//                                            +-> add -+-> mul_ws -> store -> out
//   data_s -> load_s(全退化) ----------+-> mul ----+          ^
//   ws(全退化) -> load_ws(全退化) ---------------------------+
TEST_F(AutoScheduleScalarParamLoadTest, DegenerateLoadInputIsNotTreatedAsReduceAxis) {
  const auto &one = af::sym::kSymbolOne;
  const auto &zero = af::sym::kSymbolZero;
  const auto size = Sym(64);
  auto graph = AscGraphBuilder("scalar_param_load_in_reduce_graph")
                   .Loops({size, size})
                   .Data("data_x", 0)
                   .Load("load_x", "data_x", {size, size}, {size, one})
                   .Sum("sum", "load_x", {1})
                   .Broadcast("brc", "sum", {size, size})
                   .Data("data_s", 1, {one, one}, {zero, zero})
                   .Load("load_s", "data_s", {one, one}, {zero, zero})
                   .Abs("abs_ref", "brc")
                   .Mul("mul", "brc", "load_s")
                   .Add("add", "abs_ref", "mul")
                   .Workspace("ws")
                   .Load("load_ws", "ws", {one, one}, {zero, zero})
                   .Mul("mul_ws", "add", "load_ws")
                   .Store("store", "mul_ws")
                   .Output("out", "store")
                   .Build();
  const auto sum_node = graph.FindNode("sum");
  const auto ws_node = graph.FindNode("ws");
  ASSERT_NE(sum_node, nullptr);
  ASSERT_NE(ws_node, nullptr);
  sum_node->outputs[0].attr.strides = {one, zero};
  ws_node->outputs[0].attr.axis = sum_node->outputs[0].attr.axis;
  ws_node->outputs[0].attr.repeats = {one, one};
  ws_node->outputs[0].attr.strides = {zero, zero};
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  std::vector<AutoScheduleOutput> results;
  AutoSchedule schedule(graph, results);
  ASSERT_EQ(schedule.DoAutoSchedule(), af::SUCCESS);
  ASSERT_FALSE(results.empty());

  for (const auto &result : results) {
    ExpectSameLoopAxis(result.scheduled_graph, "load_s", "load_x");
    ExpectSameLoopAxis(result.scheduled_graph, "load_ws", "load_x");
    ExpectSameLoopAxis(result.scheduled_graph, "mul", "abs_ref");
  }
}

// 形状为 (1, 1, 2) 的参数 load_p：前两根轴退化，尾轴 repeat 为 2。
// 未向量化的轴全部退化时，退化轴不再被当作归约轴，load_p 的 loop_axis 与普通 load_x 一致；
// 尾轴本身被切分时仍按原有过滤逻辑选轴，loop_axis 可能与 load_x 不同。
// 两种情况下 load_p 都必须选到有效的 loop_axis（修复前会报 Cannot find loop axis）
//   data_x -> load_x -> sum(R) -> brc -+-> mul -> store -> out
//   data_p -> load_p(1,1,2) ----------+
TEST_F(AutoScheduleScalarParamLoadTest, PartiallyDegenerateLoadKeepsLoopAxisCandidate) {
  auto s0 = Sym(64);
  auto s1 = Sym(64);
  auto c2 = Sym(2);
  auto graph = AscGraphBuilder("partial_degenerate_param_load_in_reduce_graph")
                   .Loops({s0, s1, c2})
                   .Data("data_x", 0)
                   .Load("load_x", "data_x", {s0, s1, c2}, {s1 * c2, c2, af::sym::kSymbolOne})
                   .Sum("sum", "load_x", {1})
                   .Broadcast("brc", "sum", {s0, s1, c2})
                   .Data("data_p", 1, {af::sym::kSymbolOne, af::sym::kSymbolOne, c2},
                         {af::sym::kSymbolZero, af::sym::kSymbolZero, af::sym::kSymbolOne})
                   .Load("load_p", "data_p", {af::sym::kSymbolOne, af::sym::kSymbolOne, c2},
                         {af::sym::kSymbolZero, af::sym::kSymbolZero, af::sym::kSymbolOne})
                   .Mul("mul", "brc", "load_p")
                   .Store("store", "mul")
                   .Output("out", "store")
                   .Build();
  const auto sum_node = graph.FindNode("sum");
  ASSERT_NE(sum_node, nullptr);
  sum_node->outputs[0].attr.strides = {c2, af::sym::kSymbolZero, af::sym::kSymbolOne};
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  std::vector<AutoScheduleOutput> results;
  AutoSchedule schedule(graph, results);
  ASSERT_EQ(schedule.DoAutoSchedule(), af::SUCCESS);
  ASSERT_FALSE(results.empty());

  for (const auto &result : results) {
    const auto load_p_node = result.scheduled_graph.FindNode("load_p");
    ASSERT_NE(load_p_node, nullptr);
    EXPECT_NE(load_p_node->attr.sched.loop_axis, af::kIdNone);
  }
}
}  // namespace
