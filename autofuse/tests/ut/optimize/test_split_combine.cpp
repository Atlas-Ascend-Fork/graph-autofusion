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

#include "asc_graph_builder.h"
#include "ascgraph_info_complete.h"
#include "optimize/graph_pass/split_combine_pass.h"

using af::AscGraph;
using namespace af::testing;

namespace {
bool HasNode(const AscGraph &graph, const std::string &name) {
  return graph.FindNode(name.c_str()) != nullptr;
}

// Data -> Load -> 两个单输出 Split(index 0/1) -> Store -> Output
// 模拟 GE lowering 把原始 Split 逐分支拆成多个单输出 Split 的形态
AscGraph BuildTwoSingleOutputSplitsGraph() {
  auto graph = AscGraphBuilder("split_combine_two_splits")
                   .Loops({Sym(16)})
                   .Data("x", 0, {Sym(16)}, {Sym(1)}, af::DT_FLOAT)
                   .Load("load", "x", {Sym(16)}, {Sym(1)})
                   .Split("s0", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Split("s1", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Store("store0", "s0:0")
                   .Store("store1", "s1:0")
                   .Output("out0", "store0", 0)
                   .Output("out1", "store1", 0)
                   .Build();
  // builder 不设 index，GE lowering 会按分支锚点 id 设，这里手动补齐
  auto s0 = graph.FindNode("s0");
  auto s1 = graph.FindNode("s1");
  if (s0 != nullptr) {
    (void)s0->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(0));
  }
  if (s1 != nullptr) {
    (void)s1->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(1));
  }
  return graph;
}
}  // namespace

TEST(SplitCombineForBackend, CombinesMultipleSingleOutputSplits) {
  auto graph = BuildTwoSingleOutputSplitsGraph();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ASSERT_TRUE(HasNode(graph, "s0"));
  ASSERT_TRUE(HasNode(graph, "s1"));

  ASSERT_EQ(optimize::SplitCombineForBackend(graph), af::SUCCESS);
  EXPECT_FALSE(HasNode(graph, "s0")) << "old single-output Split should be removed";
  EXPECT_FALSE(HasNode(graph, "s1")) << "old single-output Split should be removed";
  EXPECT_TRUE(HasNode(graph, "Split_Combine_load")) << "a merged multi-output Split should be created";

  auto combined = graph.FindNode("Split_Combine_load");
  ASSERT_NE(combined, nullptr);
  EXPECT_EQ(combined->GetAllOutDataAnchorsSize(), 2U) << "merged Split should have 2 outputs";

  // 下游 Store 必须接回到新 Split 的对应输出（旧 store0 -> out0，旧 store1 -> out1）
  auto store0 = graph.FindNode("store0");
  auto store1 = graph.FindNode("store1");
  ASSERT_NE(store0, nullptr);
  ASSERT_NE(store1, nullptr);
  auto store0_src = store0->GetInDataAnchor(0)->GetPeerOutAnchor();
  auto store1_src = store1->GetInDataAnchor(0)->GetPeerOutAnchor();
  ASSERT_NE(store0_src, nullptr);
  ASSERT_NE(store1_src, nullptr);
  EXPECT_EQ(store0_src->GetOwnerNode()->GetName(), "Split_Combine_load");
  EXPECT_EQ(store1_src->GetOwnerNode()->GetName(), "Split_Combine_load");
  EXPECT_NE(store0_src->GetIdx(), store1_src->GetIdx()) << "two branches must land on different outputs";

  // 新 Split 的 sched 必须复制自 Load
  auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);
  EXPECT_EQ(combined->attr.sched.axis, load->attr.sched.axis);
  EXPECT_EQ(combined->attr.sched.loop_axis, load->attr.sched.loop_axis);
}

// 旧 Split 的 index 与创建顺序相反时，新 Split 的输出仍按 index 升序对齐
TEST(SplitCombineForBackend, OrdersOutputsBySplitIndex) {
  auto graph = AscGraphBuilder("split_combine_index_order")
                   .Loops({Sym(16)})
                   .Data("x", 0, {Sym(16)}, {Sym(1)}, af::DT_FLOAT)
                   .Load("load", "x", {Sym(16)}, {Sym(1)})
                   .Split("s_big", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Split("s_small", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Store("store_big", "s_big:0")
                   .Store("store_small", "s_small:0")
                   .Output("out_big", "store_big", 0)
                   .Output("out_small", "store_small", 0)
                   .Build();
  // s_big 创建在前但 index=1；s_small 创建在后但 index=0
  (void)graph.FindNode("s_big")->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(1));
  (void)graph.FindNode("s_small")->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(0));
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ASSERT_EQ(optimize::SplitCombineForBackend(graph), af::SUCCESS);
  auto combined = graph.FindNode("Split_Combine_load");
  ASSERT_NE(combined, nullptr);
  ASSERT_EQ(combined->GetAllOutDataAnchorsSize(), 2U);
  auto store_small_src = graph.FindNode("store_small")->GetInDataAnchor(0)->GetPeerOutAnchor();
  auto store_big_src = graph.FindNode("store_big")->GetInDataAnchor(0)->GetPeerOutAnchor();
  ASSERT_NE(store_small_src, nullptr);
  ASSERT_NE(store_big_src, nullptr);
  EXPECT_EQ(store_small_src->GetIdx(), 0) << "index 0 split must map to output 0";
  EXPECT_EQ(store_big_src->GetIdx(), 1) << "index 1 split must map to output 1";
}

// 重复 index（两个 index=0）应被识别并失败，不能静默接错输出
TEST(SplitCombineForBackend, FailsOnDuplicateSplitIndex) {
  auto graph = AscGraphBuilder("split_combine_dup_index")
                   .Loops({Sym(16)})
                   .Data("x", 0, {Sym(16)}, {Sym(1)}, af::DT_FLOAT)
                   .Load("load", "x", {Sym(16)}, {Sym(1)})
                   .Split("s0", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Split("s1", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Store("store0", "s0:0")
                   .Store("store1", "s1:0")
                   .Output("out0", "store0", 0)
                   .Output("out1", "store1", 0)
                   .Build();
  (void)graph.FindNode("s0")->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(0));
  (void)graph.FindNode("s1")->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(0));
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  EXPECT_NE(optimize::SplitCombineForBackend(graph), af::SUCCESS) << "duplicate split index must fail";
  EXPECT_TRUE(HasNode(graph, "s0"));
  EXPECT_TRUE(HasNode(graph, "s1"));
}

// index 缺失（-1）应失败，不能参与排序
TEST(SplitCombineForBackend, FailsOnMissingSplitIndex) {
  auto graph = AscGraphBuilder("split_combine_missing_index")
                   .Loops({Sym(16)})
                   .Data("x", 0, {Sym(16)}, {Sym(1)}, af::DT_FLOAT)
                   .Load("load", "x", {Sym(16)}, {Sym(1)})
                   .Split("s0", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Split("s1", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Store("store0", "s0:0")
                   .Store("store1", "s1:0")
                   .Output("out0", "store0", 0)
                   .Output("out1", "store1", 0)
                   .Build();
  (void)graph.FindNode("s0")->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(0));
  // s1 不设 index
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  EXPECT_NE(optimize::SplitCombineForBackend(graph), af::SUCCESS) << "missing split index must fail";
  EXPECT_TRUE(HasNode(graph, "s0"));
  EXPECT_TRUE(HasNode(graph, "s1"));
}

// Split 输入不是 Load（例如插了 Cast）应 fail-fast
TEST(SplitCombineForBackend, FailsWhenSplitInputNotLoad) {
  auto graph = AscGraphBuilder("split_combine_not_load")
                   .Loops({Sym(16)})
                   .Data("x", 0, {Sym(16)}, {Sym(1)}, af::DT_FLOAT)
                   .Load("load", "x", {Sym(16)}, {Sym(1)})
                   .Cast("cast", "load", af::DT_FLOAT16)
                   .Split("s0", "cast", {{af::DT_FLOAT16, {}, {Sym(16)}, {Sym(1)}}})
                   .Store("store0", "s0:0")
                   .Output("out0", "store0", 0)
                   .Build();
  (void)graph.FindNode("s0")->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(0));
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  EXPECT_NE(optimize::SplitCombineForBackend(graph), af::SUCCESS);
}

TEST(SplitCombineForBackend, NoOpForSingleSplit) {
  auto graph = AscGraphBuilder("split_combine_single")
                   .Loops({Sym(16)})
                   .Data("x", 0, {Sym(16)}, {Sym(1)}, af::DT_FLOAT)
                   .Load("load", "x", {Sym(16)}, {Sym(1)})
                   .Split("s0", "load", {{af::DT_FLOAT, {}, {Sym(16)}, {Sym(1)}}})
                   .Store("store0", "s0:0")
                   .Output("out0", "store0", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  auto s0 = graph.FindNode("s0");
  if (s0 != nullptr) {
    (void)s0->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(0));
  }

  ASSERT_EQ(optimize::SplitCombineForBackend(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "s0")) << "single Split should not be touched";
  EXPECT_FALSE(HasNode(graph, "Split_Combine_load"));
}
