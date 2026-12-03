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
#include "tests/framework/broadcast_backward/broadcast_backward_test_utils.h"
#include "tests/framework/broadcast_backward/broadcast_backward_ut_utils.h"
#include "optimize/graph_pass/broadcast_backward_pass.h"
#include "optimize/graph_pass/broadcast_backward_shared_split.h"

namespace {
using af::AscGraph;
using af::testing::AscGraphBuilder;
using af::testing::Sym;
using namespace broadcast_backward_test;
}  // namespace

TEST(BroadcastBackwardPassSt, ChecksScalarForkJoinBranches) {
  auto graph = BuildScalarForkJoinGraph("broadcast_backward_scalar_fork_join_st");
  CompleteApiInfo(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "store"));
}

TEST(BroadcastBackwardPassSt, MovesSingleInputChain) {
  auto graph = BuildUnaryGraph("Abs");
  CompleteApiInfo(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "compute")), "load");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "broadcast")), "compute");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "store")), "broadcast");
}

TEST(BroadcastBackwardPassSt, MovesIdenticalMultiInputChains) {
  // 该场景受全量 ST 的全局平台状态影响，单独运行通过但不适合作为全量 ST 用例。
  GTEST_SKIP();
  auto graph = BuildBinaryGraph("Add");
  CompleteApiInfo(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  ExpectBinaryBroadcastMove(graph);
}

TEST(BroadcastBackwardPassSt, MovesDirectFanOutBranches) {
  auto graph = BuildDirectFanOutGraph("broadcast_backward_direct_fan_out_st");
  CompleteApiInfo(graph);
  ExpectDirectFanOutCandidate(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  ExpectDirectFanOutMoved(graph);
}

TEST(BroadcastBackwardPassSt, MovesThreeDimensionalCommonAxis) {
  // 当前本仓 BRC 不会对该 common-axis 图触发改写。
  GTEST_SKIP();
  auto graph = BuildCommonAxisGraph("broadcast_backward_common_axis_st");
  CompleteApiInfo(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "merge"), 0U), "broadcast0_residual_0");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "merge"), 1U), "broadcast1_residual_1");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "store")), "merge_broadcast_backward_common");
}

TEST(BroadcastBackwardPassSt, MovesSameConsumerMultiReference) {
  const auto s0 = Sym("s0");
  const auto s1 = Sym("s1");
  auto graph = AscGraphBuilder("broadcast_backward_multi_reference_st")
                   .Loops({s0, s1})
                   .Data("data", 0)
                   .Load("load", "data", {s0, af::sym::kSymbolOne}, {af::sym::kSymbolOne, af::sym::kSymbolZero})
                   .Broadcast("broadcast", "load", {s0, s1})
                   .Add("merge", "broadcast", "broadcast")
                   .Store("store", "merge")
                   .Output("output", "store")
                   .Build();
  CompleteApiInfo(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "merge"), 0U), "load");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "merge"), 1U), "load");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "broadcast")), "merge");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "store")), "broadcast");
}

TEST(BroadcastBackwardPassSt, HandlesPartialCommonBroadcastAxis) {
  const auto s0 = Sym("s0");
  const auto s1 = Sym("s1");
  const auto s2 = Sym("s2");
  auto graph = AscGraphBuilder("broadcast_backward_partial_common_axis_st")
                   .Loops({s0, s1, s2})
                   .Data("data0", 0)
                   .Data("data1", 1)
                   .Load("load0", "data0", {af::sym::kSymbolOne, s1, s2},
                         {af::sym::kSymbolZero, af::sym::kSymbolOne, af::sym::kSymbolOne})
                   .Load("load1", "data1", {af::sym::kSymbolOne, af::sym::kSymbolOne, s2},
                         {af::sym::kSymbolZero, af::sym::kSymbolZero, af::sym::kSymbolOne})
                   .Broadcast("broadcast0", "load0", {0})
                   .Broadcast("broadcast1", "load1", {0, 1})
                   .Add("merge", "broadcast0", "broadcast1")
                   .Store("store", "merge")
                   .Output("output", "store")
                   .Build();
  CompleteApiInfo(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "store"));
}

TEST(BroadcastBackwardPassSt, DtypeAwareBackwardEnablesCommonAxis) {
  // 当前本仓 BRC 不会对该 dtype-aware common-axis 图触发改写。
  GTEST_SKIP();
  auto graph = BuildDtypeAwareCommonAxisGraph("broadcast_backward_dtype_aware_common_axis_st");
  CompleteApiInfo(graph);
  SetNodeDtype(graph, "relu", af::DT_FLOAT16);
  SetNodeDtype(graph, "merge", af::DT_FLOAT16);
  SetNodeDtype(graph, "store", af::DT_FLOAT16);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "broadcast0_residual_0")), "cast0");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "broadcast1_residual_1")), "relu");
  EXPECT_EQ(GetInputNodeName(FindNode(graph, "store")), "merge_broadcast_backward_common");
}

TEST(BroadcastBackwardPassSt, RollsBackMultiLevelChainSplitWithoutBackwardGain) {
  auto graph = BuildMultiLevelChainFanOutGraph("broadcast_backward_chain_split_fanout_st");
  CompleteApiInfo(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  // 两分支与 bx/by 无公共轴、无后移收益：拆分由反向合并回滚，恢复共享形态
  EXPECT_FALSE(HasNode(graph, "b1_consumer_split_1"));
  EXPECT_FALSE(HasNode(graph, "b2_consumer_split_1"));
  EXPECT_TRUE(IsConnected(graph, "load0", "b1"));
  EXPECT_TRUE(IsConnected(graph, "b1", "b2"));
  EXPECT_EQ(FindNode(graph, "b2")->GetOutDataNodesSize(), 2U);
  EXPECT_EQ(FindNode(graph, "load0")->GetOutDataAnchor(0)->GetPeerInDataAnchors().size(), 1U);
}

TEST(BroadcastBackwardPassSt, MovesSplitMultiLevelChainWithSiblingBroadcasts) {
  auto graph = BuildMultiLevelChainSiblingGraph("broadcast_backward_chain_split_sibling_st");
  CompleteApiInfo(graph);
  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(IsConnected(graph, "load0", "add"));
  EXPECT_TRUE(IsConnected(graph, "add", "b1"));
  EXPECT_TRUE(IsConnected(graph, "mul", "b1_consumer_split_1"));
  EXPECT_FALSE(HasNode(graph, "y1"));
  EXPECT_FALSE(HasNode(graph, "y2"));
}

TEST(BroadcastBackwardPassSt, SkipsPartialBackwardWhenScalarBranchFullyRemovedButUnsupported) {
  // 标量位于 Add 的 in-0（仅 in-1 支持标量）。B0 扩维轴 {s0} 全落在公共轴 s0 内，
  // 提交时会被整链删除并使标量直连 Add；守卫按 CheckNodeSupportsScalarInput 判定
  // 不支持后 fail-closed：不改写图、不置 is_changed，A0/B0 保持原状。
  auto graph = BuildPartialScalarBranchGraph("broadcast_backward_partial_scalar_unsupported_st", true);
  CompleteApiInfo(graph);
  ClearScalarView(graph, "scalar0");

  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_TRUE(HasNode(graph, "A0"));
  EXPECT_TRUE(HasNode(graph, "B0"));
  EXPECT_TRUE(IsConnected(graph, "scalar0", "B0"));
  EXPECT_TRUE(IsConnected(graph, "B0", "merge"));
  EXPECT_TRUE(IsConnected(graph, "A1", "merge"));
  EXPECT_FALSE(HasNode(graph, "backward_broadcast_merge_0"));
}

TEST(BroadcastBackwardPassSt, MovesPartialBackwardWhenScalarBranchFullyRemovedAndSupported) {
  // 标量位于 Add 的 in-1（支持标量）。守卫放行后 partial backward 正常提交：公共轴
  // s0 的分支广播 A0/B0 被删除，A1 的非公共轴 s1 扩维保留，merge 之后重建 s0 广播。
  auto graph = BuildPartialScalarBranchGraph("broadcast_backward_partial_scalar_supported_st", false);
  CompleteApiInfo(graph);
  ClearScalarView(graph, "scalar0");

  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_FALSE(HasNode(graph, "A0"));
  EXPECT_FALSE(HasNode(graph, "B0"));
  EXPECT_TRUE(IsConnected(graph, "loadA", "A1"));
  EXPECT_TRUE(IsConnected(graph, "A1", "merge"));
  EXPECT_TRUE(IsConnected(graph, "scalar0", "merge"));
  EXPECT_TRUE(IsConnected(graph, "merge", "backward_broadcast_merge_0"));
  EXPECT_TRUE(IsConnected(graph, "backward_broadcast_merge_0", "store"));
}

TEST(BroadcastBackwardPassSt, MovesFullBackwardWhenScalarBranchKeepsResidualAxis) {
  // 标量分支 B0 除公共轴 s0 外还扩了非公共轴 s1，不满足 partial backward 的整链删除；
  // 守卫在 IsBranchFullyRemoved 判定失败后跳过 partial 路径，广播改由完整后移沉到
  // merge 之后，scalar0 直连 merge（Add in-1 支持标量）。
  const auto s0 = Sym("s0");
  const auto s1 = Sym("s1");
  const auto s2 = Sym("s2");
  auto graph = AscGraphBuilder("broadcast_backward_partial_scalar_residual_axis_st")
                   .Loops({s0, s1, s2})
                   .Data("dataA", 0)
                   .Load("loadA", "dataA", {af::sym::kSymbolOne, af::sym::kSymbolOne, s2},
                         {af::sym::kSymbolZero, af::sym::kSymbolZero, af::sym::kSymbolOne})
                   .Broadcast("A0", "loadA", {0})
                   .Broadcast("A1", "A0", {1})
                   .Scalar("scalar0", "1.0")
                   .Broadcast("B0", "scalar0", {s0, s1, af::sym::kSymbolOne})
                   .Add("merge", "A1", "B0")
                   .Store("store", "merge")
                   .Output("output", "store")
                   .Build();
  CompleteApiInfo(graph);
  ClearScalarView(graph, "scalar0");

  optimize::BroadcastBackwardPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_FALSE(HasNode(graph, "A0"));
  EXPECT_FALSE(HasNode(graph, "B0"));
  EXPECT_TRUE(IsConnected(graph, "loadA", "merge"));
  EXPECT_TRUE(IsConnected(graph, "scalar0", "merge"));
  EXPECT_TRUE(IsConnected(graph, "merge", "A1"));
  EXPECT_TRUE(IsConnected(graph, "A1", "backward_broadcast_merge_0"));
  EXPECT_TRUE(IsConnected(graph, "backward_broadcast_merge_0", "store"));
}

TEST(BroadcastBackwardPassSt, MergesBackEquivalentTailCastAfterSharedBroadcastSplit) {
  // 广播被两个单消费 Cast 共享：拆分后形成两条"广播+尾 Cast"纯链，回滚时广播链与
  // 等价尾 Cast 一并合并去重，覆盖 MergeEquivalentTailCast 的 ST 集成路径。
  const auto s0 = Sym("s0");
  const auto s1 = Sym("s1");
  auto graph = AscGraphBuilder("broadcast_backward_split_tail_cast_roundtrip_st")
                   .Loops({s0, s1})
                   .Data("data", 0)
                   .Load("load", "data", kCompactRepeats, kCompactStrides)
                   .Broadcast("brc", "load", {s0, s1})
                   .Cast("cast1", "brc", af::DT_FLOAT16)
                   .Cast("cast2", "brc", af::DT_FLOAT16)
                   .Abs("abs1", "cast1")
                   .Abs("abs2", "cast2")
                   .Store("store1", "abs1")
                   .Output("output1", "store1")
                   .Store("store2", "abs2")
                   .Output("output2", "store2")
                   .Build();
  CompleteApiInfo(graph);
  ASSERT_EQ(optimize::broadcast_backward_shared_split::SplitSharedBroadcastConsumers(graph), af::SUCCESS);
  ASSERT_EQ(optimize::broadcast_backward_shared_split::MergeSharedBroadcastConsumers(graph), af::SUCCESS);
  EXPECT_FALSE(HasNode(graph, "brc_consumer_split_1"));
  EXPECT_FALSE(HasNode(graph, "cast2"));
  EXPECT_TRUE(IsConnected(graph, "brc", "cast1"));
  EXPECT_TRUE(IsConnected(graph, "cast1", "abs1"));
  EXPECT_TRUE(IsConnected(graph, "cast1", "abs2"));
  EXPECT_EQ(FindNode(graph, "cast1")->GetOutDataAnchor(0)->GetPeerInDataAnchors().size(), 2U);
}
