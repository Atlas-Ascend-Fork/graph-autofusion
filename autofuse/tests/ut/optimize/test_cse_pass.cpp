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
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "optimize/graph_pass/cse_pass.h"

using af::AscGraph;
using namespace af::testing;

namespace {
bool HasNode(const AscGraph &graph, const std::string &name) {
  return af::AscGraphUtils::GetComputeGraph(graph)->FindNode(name) != nullptr;
}

// Data -> Load -> 两个完全相同的 Cast -> Store -> Output，CSE 应合并其中一个 Cast
AscGraph BuildDuplicateCastGraph(af::DataType dtype = af::DT_FLOAT16) {
  return AscGraphBuilder("cse_duplicate_cast")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, af::DT_FLOAT)
      .Load("load", "x")
      .Cast("cast_a", "load", dtype)
      .Cast("cast_b", "load", dtype)
      .Add("add", "cast_a", "cast_b")
      .Store("store", "add")
      .Output("output", "store", 0)
      .Build();
}

// Data -> 两个不同 offset 的 Load，CSE 不应合并
AscGraph BuildDifferentOffsetLoadGraph() {
  return AscGraphBuilder("cse_diff_offset_load")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, af::DT_FLOAT)
      .Load("load_a", "x", {Sym(84), Sym(16)}, {Sym(16), Sym(1)}, Sym(int64_t{0}))
      .Load("load_b", "x", {Sym(84), Sym(16)}, {Sym(16), Sym(1)}, Sym(int64_t{1}))
      .Add("add", "load_a", "load_b")
      .Store("store", "add")
      .Output("output", "store", 0)
      .Build();
}
}  // namespace

TEST(CsePass, MergesDuplicateCast) {
  auto graph = BuildDuplicateCastGraph();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ASSERT_TRUE(HasNode(graph, "cast_a"));
  ASSERT_TRUE(HasNode(graph, "cast_b"));

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "cast_a"));
  EXPECT_FALSE(HasNode(graph, "cast_b")) << "duplicate Cast should be merged";

  // 下游 add 的两个输入都应重连到保留节点 cast_a（结构等价，而非只删不连）
  auto add_node = graph.FindNode("add");
  ASSERT_NE(add_node, nullptr);
  ASSERT_EQ(add_node->GetAllInDataAnchorsSize(), 2U);
  for (size_t i = 0U; i < add_node->GetAllInDataAnchorsSize(); ++i) {
    auto src = add_node->GetInDataAnchor(i)->GetPeerOutAnchor();
    ASSERT_NE(src, nullptr);
    EXPECT_EQ(src->GetOwnerNode()->GetName(), "cast_a");
  }
}

TEST(CsePass, DoesNotMergeDifferentDtype) {
  auto graph = AscGraphBuilder("cse_diff_dtype")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Load("load", "x")
                   .Cast("cast_f16", "load", af::DT_FLOAT16)
                   .Cast("cast_f32", "load", af::DT_FLOAT)
                   .Add("add", "cast_f16", "cast_f32")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "cast_f16"));
  EXPECT_TRUE(HasNode(graph, "cast_f32")) << "different dtype Cast should not merge";
}

TEST(CsePass, DoesNotMergeLoadDifferentOffset) {
  auto graph = BuildDifferentOffsetLoadGraph();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "load_a"));
  EXPECT_TRUE(HasNode(graph, "load_b")) << "Load with different offset should not merge";
}

TEST(CsePass, MergesEqualScalar) {
  auto graph = AscGraphBuilder("cse_equal_scalar")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Load("load", "x")
                   .Scalar("s_a", "1.0")
                   .Scalar("s_b", "1.0")
                   .BroadcastFromScalar("brc_a", "s_a")
                   .BroadcastFromScalar("brc_b", "s_b")
                   .Add("add", "brc_a", "brc_b")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "s_a"));
  EXPECT_FALSE(HasNode(graph, "s_b")) << "equal-value Scalar should be merged";
}

TEST(CsePass, DoesNotMergeDifferentScalarValue) {
  auto graph = AscGraphBuilder("cse_diff_scalar")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Load("load", "x")
                   .Scalar("s_a", "1.0")
                   .Scalar("s_b", "2.0")
                   .BroadcastFromScalar("brc_a", "s_a")
                   .BroadcastFromScalar("brc_b", "s_b")
                   .Add("add", "brc_a", "brc_b")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "s_a"));
  EXPECT_TRUE(HasNode(graph, "s_b")) << "different-value Scalar should not merge";
}

TEST(CsePass, DoesNotMergeDifferentLeakyReluSlope) {
  // key 完备性回归：LeakyRelu 的 negative_slope 存于 ir_attr（非输出张量属性），
  // 若 key 未序列化 ir_attr，两个 slope 不同的 LeakyRelu 会被错误合并。
  auto graph = AscGraphBuilder("cse_diff_leakyrelu_slope")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Load("load", "x")
                   .LeakyRelu("lr_a", "load", 0.1f)
                   .LeakyRelu("lr_b", "load", 0.2f)
                   .Add("add", "lr_a", "lr_b")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "lr_a"));
  EXPECT_TRUE(HasNode(graph, "lr_b")) << "LeakyRelu with different negative_slope should not merge";
}

TEST(CsePass, DoesNotMergeDifferentLoopAxis) {
  // key 含 sched.loop_axis：仅 loop_axis 不同的两个 Cast 不应合并
  auto graph = AscGraphBuilder("cse_diff_loop_axis")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Load("load", "x")
                   .Cast("cast_a", "load", af::DT_FLOAT16)
                   .Cast("cast_b", "load", af::DT_FLOAT16)
                   .Add("add", "cast_a", "cast_b")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  auto axes = graph.GetAllAxis();
  ASSERT_GE(axes.size(), 2U);
  graph.FindNode("cast_a")->attr.sched.loop_axis = axes[0]->id;
  graph.FindNode("cast_b")->attr.sched.loop_axis = axes[1]->id;

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "cast_a"));
  EXPECT_TRUE(HasNode(graph, "cast_b")) << "different loop_axis must not merge";
}

TEST(CsePass, DoesNotMergeDifferentSchedAxis) {
  // key 含 sched.axis：轴集合不同的两个 Cast 不应合并
  auto graph = AscGraphBuilder("cse_diff_sched_axis")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Load("load", "x")
                   .Cast("cast_a", "load", af::DT_FLOAT16)
                   .Cast("cast_b", "load", af::DT_FLOAT16)
                   .Add("add", "cast_a", "cast_b")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  auto axes = graph.GetAllAxis();
  ASSERT_GE(axes.size(), 2U);
  graph.FindNode("cast_a")->attr.sched.axis = {axes[0]->id, axes[1]->id};
  graph.FindNode("cast_b")->attr.sched.axis = {axes[0]->id};

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "cast_a"));
  EXPECT_TRUE(HasNode(graph, "cast_b")) << "different sched.axis must not merge";
}

TEST(CsePass, DoesNotMergeDifferentGatherAxis) {
  // key 含 ir_attr 的 Gather axis：axis 不同的两个 Gather 不应合并
  std::vector<af::Expression> shape = {Sym(84), Sym(16)};
  std::vector<af::Expression> strides = {Sym(16), Sym(1)};
  auto graph = AscGraphBuilder("cse_diff_gather_axis")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Data("idx", 1, af::DT_INT32)
                   .Load("load", "x")
                   .Load("load_idx", "idx")
                   .Gather("gather_a", "load", "load_idx", 0, {}, shape, strides)
                   .Gather("gather_b", "load", "load_idx", 1, {}, shape, strides)
                   .Add("add", "gather_a", "gather_b")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "gather_a"));
  EXPECT_TRUE(HasNode(graph, "gather_b")) << "different gather axis must not merge";
}

TEST(CsePass, DoesNotMergeDifferentSplitIndex) {
  // key 含 ir_attr 的 Split index：index 不同的两个 Split 不应合并
  auto graph = AscGraphBuilder("cse_diff_split_index")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Load("load", "x")
                   .Split("s0", "load", {{af::DT_FLOAT, {}, {Sym(84), Sym(16)}, {Sym(16), Sym(1)}}})
                   .Split("s1", "load", {{af::DT_FLOAT, {}, {Sym(84), Sym(16)}, {Sym(16), Sym(1)}}})
                   .Add("add", "s0:0", "s1:0")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  (void)graph.FindNode("s0")->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(0));
  (void)graph.FindNode("s1")->attr.ir_attr->SetAttrValue("index", static_cast<int64_t>(1));
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "s0"));
  EXPECT_TRUE(HasNode(graph, "s1")) << "different split index must not merge";
}

TEST(CsePass, DoesNotMergeDifferentControlInput) {
  // key 含控制输入：控制依赖不同的两个 Cast 不应合并
  auto graph = AscGraphBuilder("cse_diff_control")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, af::DT_FLOAT)
                   .Data("ctrl_a", 1, af::DT_FLOAT)
                   .Data("ctrl_b", 2, af::DT_FLOAT)
                   .Load("load", "x")
                   .Load("load_ctrl_a", "ctrl_a")
                   .Load("load_ctrl_b", "ctrl_b")
                   .Cast("cast_a", "load", af::DT_FLOAT16)
                   .Cast("cast_b", "load", af::DT_FLOAT16)
                   .Add("add", "cast_a", "cast_b")
                   .Store("store", "add")
                   .Output("output", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  af::GraphUtils::AddEdge(graph.FindNode("load_ctrl_a")->GetOutControlAnchor(),
                          graph.FindNode("cast_a")->GetInControlAnchor());
  af::GraphUtils::AddEdge(graph.FindNode("load_ctrl_b")->GetOutControlAnchor(),
                          graph.FindNode("cast_b")->GetInControlAnchor());

  optimize::CsePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "cast_a"));
  EXPECT_TRUE(HasNode(graph, "cast_b")) << "different control inputs must not merge";
}
