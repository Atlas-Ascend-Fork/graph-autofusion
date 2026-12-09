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
#include "graph_pass/bool_select_cast_elimination_pass.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "platform_context.h"
#include "runtime_stub.h"

using namespace ge;
using namespace af::testing;
using namespace af::ascir_op;

namespace af {
class TestBoolSelectCastEliminationPass : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

namespace {
// Helper to get input node name at given index
std::string GetInputNodeName(AscGraph &graph, const std::string &node_name, size_t input_index) {
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetName() == node_name) {
      auto asc_node = std::dynamic_pointer_cast<AscNode>(node);
      if (asc_node != nullptr && input_index < asc_node->inputs().size()) {
        return asc_node->inputs()[input_index]->anchor.GetOwnerNode()->GetName();
      }
    }
  }
  return "";
}

// Helper to get input dtype at given index
DataType GetInputDtype(AscGraph &graph, const std::string &node_name, size_t input_index) {
  for (const auto &node : AscGraphUtils::GetComputeGraph(graph)->GetAllNodes()) {
    if (node->GetName() == node_name) {
      auto asc_node = std::dynamic_pointer_cast<AscNode>(node);
      if (asc_node != nullptr && input_index < asc_node->inputs().size()) {
        return asc_node->inputs[input_index].attr.dtype;
      }
    }
  }
  return DT_UNDEFINED;
}

bool HasNode(AscGraph &graph, const std::string &node_name) {
  return AscGraphUtils::GetComputeGraph(graph)->FindNode(node_name) != nullptr;
}

bool HasDataProducer(AscGraph &graph, const std::string &node_name, size_t input_index = 0) {
  auto node = AscGraphUtils::GetComputeGraph(graph)->FindNode(node_name);
  if (node == nullptr) {
    return false;
  }
  auto asc_node = std::dynamic_pointer_cast<AscNode>(node);
  if (asc_node == nullptr || input_index >= asc_node->inputs().size()) {
    return false;
  }
  auto in_anchor = asc_node->GetInDataAnchor(static_cast<int32_t>(input_index));
  return in_anchor != nullptr && in_anchor->GetPeerOutAnchor() != nullptr;
}

// 复刻前端 bool->数值 lowering 物化链(以 tc_af_inductor_any_0019 真实融合图为蓝本):
// data(bool) -> load -> select(brc(1.0), brc(0.0), load) -> cast(u8) -> any -> store -> output
AscGraph BuildBoolSelectCastAnyGraph(const std::string &true_value = "1.0", DataType cond_dtype = DT_BOOL) {
  return AscGraphBuilder("bool_select_cast_any_test")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, cond_dtype)
      .Load("load", "x")
      .Scalar("one", true_value)
      .Scalar("zero", "0.0")
      .BroadcastFromScalar("brc_one", "one")
      .BroadcastFromScalar("brc_zero", "zero")
      .Select("select", "load", "brc_one", "brc_zero")
      .Cast("cast", "select", DT_UINT8)
      .Op<Any>("any", {"cast"})
      .Store("store", "any")
      .Output("output", "store", 0)
      .Build();
}

// Cast 的生产者不是 Select: 即使消费者是 Any, 也不满足模式。
AscGraph BuildBoolSelectCastFromLoadGraph() {
  return AscGraphBuilder("bool_select_cast_from_load_test")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, DT_BOOL)
      .Load("load", "x")
      .Cast("cast", "load", DT_UINT8)
      .Op<Any>("any", {"cast"})
      .Store("store", "any")
      .Output("output", "store", 0)
      .Build();
}

// Select 的两个数据分支直接来自 Scalar(不经 Broadcast), 验证直连常量分支也能识别。
AscGraph BuildBoolSelectCastAnyDirectScalarGraph() {
  return AscGraphBuilder("bool_select_cast_any_direct_scalar_test")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, DT_BOOL)
      .Load("load", "x")
      .Scalar("one", "1.0")
      .Scalar("zero", "0.0")
      .Select("select", "load", "one", "zero")
      .Cast("cast", "select", DT_UINT8)
      .Op<Any>("any", {"cast"})
      .Store("store", "any")
      .Output("output", "store", 0)
      .Build();
}

// Select 的常量分支来自非 Scalar 节点, 应保持 Cast 链不消除。
AscGraph BuildBoolSelectCastAnyNonScalarBranchGraph() {
  return AscGraphBuilder("bool_select_cast_any_non_scalar_branch_test")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, DT_BOOL)
      .Load("load", "x")
      .Data("one", 1)
      .Data("zero", 2)
      .Select("select", "load", "one", "zero")
      .Cast("cast", "select", DT_UINT8)
      .Op<Any>("any", {"cast"})
      .Store("store", "any")
      .Output("output", "store", 0)
      .Build();
}

// 同链但消费者为 All
AscGraph BuildBoolSelectCastAllGraph() {
  return AscGraphBuilder("bool_select_cast_all_test")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, DT_BOOL)
      .Load("load", "x")
      .Scalar("one", "1.0")
      .Scalar("zero", "0.0")
      .BroadcastFromScalar("brc_one", "one")
      .BroadcastFromScalar("brc_zero", "zero")
      .Select("select", "load", "brc_one", "brc_zero")
      .Cast("cast", "select", DT_UINT8)
      .Op<All>("all", {"cast"})
      .Store("store", "all")
      .Output("output", "store", 0)
      .Build();
}

// 同链但 Cast 直接被 Store 消费(非逻辑归约), 不应消除
AscGraph BuildBoolSelectCastStoreGraph() {
  return AscGraphBuilder("bool_select_cast_store_test")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, DT_BOOL)
      .Load("load", "x")
      .Scalar("one", "1.0")
      .Scalar("zero", "0.0")
      .BroadcastFromScalar("brc_one", "one")
      .BroadcastFromScalar("brc_zero", "zero")
      .Select("select", "load", "brc_one", "brc_zero")
      .Cast("cast", "select", DT_UINT8)
      .Store("store", "cast")
      .Output("output", "store", 0)
      .Build();
}

// 复刻 0019 前端真实 lowering 形态: 标量经双层广播进入 Select, 分支为 int64, Cast 回 BOOL。
AscGraph BuildBoolSelectCastAnyChainedBrcGraph() {
  return AscGraphBuilder("bool_select_cast_any_chained_brc_test")
      .Loops({Sym(84), Sym(16)})
      .Data("x", 0, DT_BOOL)
      .Load("load", "x")
      .Scalar("one", "1", DT_INT64)
      .Scalar("zero", "0", DT_INT64)
      .BroadcastFromScalar("brc_one_base", "one")
      .BroadcastFromScalar("brc_zero_base", "zero")
      .Broadcast("brc_one", "brc_one_base", {Sym(84), Sym(16)})
      .Broadcast("brc_zero", "brc_zero_base", {Sym(84), Sym(16)})
      .Select("select", "load", "brc_one", "brc_zero")
      .Cast("cast", "select", DT_BOOL)
      .Op<Any>("any", {"cast"})
      .Store("store", "any")
      .Output("output", "store", 0)
      .Build();
}

// 两个 Select 共享同一条常量广播链，复刻 tc_af_inductor_combo_0022 的失败形态：
// 消除第一个 Select/Cast 时不得删除仍有其它 Select 消费的共享广播及其上游。
AscGraph BuildBoolSelectCastSharedBroadcastGraph(const std::string &second_false_value = "0.0") {
  const std::string second_false = second_false_value == "0.0" ? "zero_leaf" : "two_leaf";
  return AscGraphBuilder("bool_select_cast_shared_broadcast_test")
      .Loops({Sym(12), Sym(1024), Sym(1024)})
      .Data("x", 0, DT_BOOL)
      .Data("x1", 1, DT_BOOL)
      .Load("load", "x")
      .Load("load1", "x1")
      .Scalar("one", "1", DT_INT64)
      .Scalar("zero", "0", DT_INT64)
      .Scalar("two", second_false_value, DT_INT64)
      .BroadcastFromScalar("one_base", "one")
      .BroadcastFromScalar("zero_base", "zero")
      .BroadcastFromScalar("two_base", "two")
      .BroadcastFromScalar("one_mid", "one_base")
      .BroadcastFromScalar("zero_mid", "zero_base")
      .BroadcastFromScalar("two_mid", "two_base")
      .BroadcastFromScalar("one_leaf", "one_mid")
      .BroadcastFromScalar("zero_leaf", "zero_mid")
      .BroadcastFromScalar("two_leaf", "two_mid")
      .Select("select", "load", "one_leaf", "zero_leaf")
      .Cast("cast", "select", DT_UINT8)
      .Op<Any>("any", {"cast"})
      .Store("store", "any")
      .Output("output", "store", 0)
      .Select("select1", "load1", "one_leaf", second_false)
      .Cast("cast1", "select1", DT_UINT8)
      .Op<Any>("any1", {"cast1"})
      .Store("store1", "any1")
      .Output("output1", "store1", 1)
      .Build();
}
}  // namespace

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldEliminateChainForAny
 * @tc.number: BoolSelectCastEliminationPass_Test_001
 * @tc.desc: Verify that select(brc(1.0), brc(0.0), bool)->cast(u8)->any chain is eliminated and
 *           any links to the bool load directly with BOOL dtype input.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldEliminateChainForAny) {
  auto graph = BuildBoolSelectCastAnyGraph();

  // Before pass: any input is cast
  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "cast");

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  // After pass: any input is the bool load, input dtype is BOOL
  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "load") << "Any should link to bool load directly";
  EXPECT_EQ(GetInputDtype(graph, "any", 0), DT_BOOL) << "Any input dtype should be BOOL";

  // Chain nodes are removed
  EXPECT_FALSE(HasNode(graph, "select")) << "Select should be removed";
  EXPECT_FALSE(HasNode(graph, "cast")) << "Cast should be removed";
  EXPECT_FALSE(HasNode(graph, "brc_one")) << "Scalar broadcast should be removed";
  EXPECT_FALSE(HasNode(graph, "brc_zero")) << "Scalar broadcast should be removed";

  // Data path nodes are kept
  EXPECT_TRUE(HasNode(graph, "load"));
  EXPECT_TRUE(HasNode(graph, "any"));
  EXPECT_TRUE(HasNode(graph, "store"));
  EXPECT_TRUE(HasNode(graph, "output"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldEliminateChainForAll
 * @tc.number: BoolSelectCastEliminationPass_Test_002
 * @tc.desc: Verify that the chain feeding All is also eliminated.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldEliminateChainForAll) {
  auto graph = BuildBoolSelectCastAllGraph();

  EXPECT_EQ(GetInputNodeName(graph, "all", 0), "cast");

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "all", 0), "load") << "All should link to bool load directly";
  EXPECT_EQ(GetInputDtype(graph, "all", 0), DT_BOOL);
  EXPECT_FALSE(HasNode(graph, "select"));
  EXPECT_FALSE(HasNode(graph, "cast"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldKeepChainWhenTrueValueIsNotOne
 * @tc.number: BoolSelectCastEliminationPass_Test_003
 * @tc.desc: Verify that select(brc(2.0), brc(0.0), bool)->cast is NOT equivalent to bool tensor and kept.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldKeepChainWhenTrueValueIsNotOne) {
  auto graph = BuildBoolSelectCastAnyGraph("2.0");

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "cast") << "Chain should be kept when true value is not 1";
  EXPECT_TRUE(HasNode(graph, "select"));
  EXPECT_TRUE(HasNode(graph, "cast"));
  EXPECT_TRUE(HasNode(graph, "brc_one"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldKeepChainWhenConsumerIsNotLogicalReduce
 * @tc.number: BoolSelectCastEliminationPass_Test_004
 * @tc.desc: Verify that the chain feeding non-logical-reduce consumer (Store) is kept.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldKeepChainWhenConsumerIsNotLogicalReduce) {
  auto graph = BuildBoolSelectCastStoreGraph();

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "store", 0), "cast") << "Chain should be kept for non-reduce consumer";
  EXPECT_TRUE(HasNode(graph, "select"));
  EXPECT_TRUE(HasNode(graph, "cast"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldKeepChainWhenCondIsNotBool
 * @tc.number: BoolSelectCastEliminationPass_Test_005
 * @tc.desc: Verify that the chain with non-BOOL condition (uint8) is kept.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldKeepChainWhenCondIsNotBool) {
  auto graph = BuildBoolSelectCastAnyGraph("1.0", DT_UINT8);

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "cast") << "Chain should be kept when cond is not BOOL";
  EXPECT_TRUE(HasNode(graph, "select"));
  EXPECT_TRUE(HasNode(graph, "cast"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldEliminateChainThroughChainedBroadcasts
 * @tc.number: BoolSelectCastEliminationPass_Test_006
 * @tc.desc: Verify the real 0019 chain with double-layer scalar broadcasts is eliminated.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldEliminateChainThroughChainedBroadcasts) {
  auto graph = BuildBoolSelectCastAnyChainedBrcGraph();

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "cast");

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "load");
  EXPECT_EQ(GetInputDtype(graph, "any", 0), DT_BOOL);
  EXPECT_FALSE(HasNode(graph, "select"));
  EXPECT_FALSE(HasNode(graph, "cast"));
  EXPECT_FALSE(HasNode(graph, "brc_one"));
  EXPECT_FALSE(HasNode(graph, "brc_zero"));
  EXPECT_FALSE(HasNode(graph, "brc_one_base"));
  EXPECT_FALSE(HasNode(graph, "brc_zero_base"));
  EXPECT_TRUE(HasNode(graph, "load"));
  EXPECT_TRUE(HasNode(graph, "any"));
  EXPECT_TRUE(HasNode(graph, "store"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldKeepChainWhenBroadcastChainIsTooDeep
 * @tc.number: BoolSelectCastEliminationPass_Test_007
 * @tc.desc: Verify that overlong broadcast chains are not treated as constant scalar sources.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldKeepChainWhenBroadcastChainIsTooDeep) {
  auto graph = AscGraphBuilder("bool_select_cast_deep_broadcast_test")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0, DT_BOOL)
                   .Load("load", "x")
                   .Scalar("one", "1", DT_INT64)
                   .Scalar("zero", "0", DT_INT64)
                   .BroadcastFromScalar("brc_one_0", "one")
                   .BroadcastFromScalar("brc_zero_0", "zero")
                   .BroadcastFromScalar("brc_one_1", "brc_one_0")
                   .BroadcastFromScalar("brc_zero_1", "brc_zero_0")
                   .BroadcastFromScalar("brc_one_2", "brc_one_1")
                   .BroadcastFromScalar("brc_zero_2", "brc_zero_1")
                   .BroadcastFromScalar("brc_one_3", "brc_one_2")
                   .BroadcastFromScalar("brc_zero_3", "brc_zero_2")
                   .BroadcastFromScalar("brc_one_4", "brc_one_3")
                   .BroadcastFromScalar("brc_zero_4", "brc_zero_3")
                   .BroadcastFromScalar("brc_one_5", "brc_one_4")
                   .BroadcastFromScalar("brc_zero_5", "brc_zero_4")
                   .BroadcastFromScalar("brc_one_6", "brc_one_5")
                   .BroadcastFromScalar("brc_zero_6", "brc_zero_5")
                   .BroadcastFromScalar("brc_one_7", "brc_one_6")
                   .BroadcastFromScalar("brc_zero_7", "brc_zero_6")
                   .BroadcastFromScalar("brc_one_8", "brc_one_7")
                   .BroadcastFromScalar("brc_zero_8", "brc_zero_7")
                   .BroadcastFromScalar("brc_one_9", "brc_one_8")
                   .BroadcastFromScalar("brc_zero_9", "brc_zero_8")
                   .Select("select", "load", "brc_one_9", "brc_zero_9")
                   .Cast("cast", "select", DT_BOOL)
                   .Op<Any>("any", {"cast"})
                   .Store("store", "any")
                   .Output("output", "store", 0)
                   .Build();

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "cast");
  EXPECT_TRUE(HasNode(graph, "select"));
  EXPECT_TRUE(HasNode(graph, "cast"));
  EXPECT_TRUE(HasNode(graph, "brc_one_9"));
  EXPECT_TRUE(HasNode(graph, "brc_zero_9"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldKeepChainWhenProducerIsNotSelect
 * @tc.number: BoolSelectCastEliminationPass_Test_008
 * @tc.desc: Verify a Cast directly after Load is not rewritten.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldKeepChainWhenProducerIsNotSelect) {
  auto graph = BuildBoolSelectCastFromLoadGraph();

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "cast");
  EXPECT_TRUE(HasNode(graph, "cast"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldEliminateDirectScalarBranches
 * @tc.number: BoolSelectCastEliminationPass_Test_009
 * @tc.desc: Verify Select branches connected to constant Scalar nodes directly are recognized.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldEliminateDirectScalarBranches) {
  auto graph = BuildBoolSelectCastAnyDirectScalarGraph();

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "load");
  EXPECT_EQ(GetInputDtype(graph, "any", 0), DT_BOOL);
  EXPECT_FALSE(HasNode(graph, "select"));
  EXPECT_FALSE(HasNode(graph, "cast"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldKeepChainWhenBranchIsNotScalar
 * @tc.number: BoolSelectCastEliminationPass_Test_010
 * @tc.desc: Verify non-scalar data branches are not treated as constant scalar sources.
 */
TEST_F(TestBoolSelectCastEliminationPass, BoolSelectCastEliminationPass_ShouldKeepChainWhenBranchIsNotScalar) {
  auto graph = BuildBoolSelectCastAnyNonScalarBranchGraph();

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "cast");
  EXPECT_TRUE(HasNode(graph, "select"));
  EXPECT_TRUE(HasNode(graph, "cast"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldEliminateTwoSelectsSharingBroadcastChain
 * @tc.number: BoolSelectCastEliminationPass_Test_011
 * @tc.desc: Two Select/Cast chains share the same constant broadcast chains; both are eliminable and no
 *           Broadcast node may be left without an input.
 */
TEST_F(TestBoolSelectCastEliminationPass,
       BoolSelectCastEliminationPass_ShouldEliminateTwoSelectsSharingBroadcastChain) {
  auto graph = BuildBoolSelectCastSharedBroadcastGraph();

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "load");
  EXPECT_EQ(GetInputDtype(graph, "any", 0), DT_BOOL);
  EXPECT_EQ(GetInputNodeName(graph, "any1", 0), "load1");
  EXPECT_EQ(GetInputDtype(graph, "any1", 0), DT_BOOL);
  EXPECT_FALSE(HasNode(graph, "select"));
  EXPECT_FALSE(HasNode(graph, "cast"));
  EXPECT_FALSE(HasNode(graph, "select1"));
  EXPECT_FALSE(HasNode(graph, "cast1"));
  EXPECT_FALSE(HasNode(graph, "one_leaf"));
  EXPECT_FALSE(HasNode(graph, "zero_leaf"));
  EXPECT_FALSE(HasNode(graph, "one_mid"));
  EXPECT_FALSE(HasNode(graph, "zero_mid"));
}

/**
 * @tc.name: BoolSelectCastEliminationPass_ShouldKeepFullSharedBroadcastChainForOtherSelect
 * @tc.number: BoolSelectCastEliminationPass_Test_012
 * @tc.desc: The second Select is not eliminable (false branch is 2); eliminating the first Select/Cast must
 *           keep the entire shared broadcast chain connected instead of stranding its leaf broadcasts.
 */
TEST_F(TestBoolSelectCastEliminationPass,
       BoolSelectCastEliminationPass_ShouldKeepFullSharedBroadcastChainForOtherSelect) {
  auto graph = BuildBoolSelectCastSharedBroadcastGraph("2.0");

  optimize::BoolSelectCastEliminationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  EXPECT_EQ(GetInputNodeName(graph, "any", 0), "load");
  EXPECT_EQ(GetInputDtype(graph, "any", 0), DT_BOOL);
  EXPECT_EQ(GetInputNodeName(graph, "any1", 0), "cast1");
  EXPECT_TRUE(HasNode(graph, "select1"));
  EXPECT_TRUE(HasNode(graph, "cast1"));

  // one 链被两个 Select 共享，必须整链保留；zero 链仅服务被消除的 Select，可整链删除；
  // two 链仅服务第二个 Select，不受影响。
  EXPECT_TRUE(HasNode(graph, "one_leaf"));
  EXPECT_TRUE(HasNode(graph, "one_mid"));
  EXPECT_TRUE(HasNode(graph, "one_base"));
  EXPECT_FALSE(HasNode(graph, "zero_leaf"));
  EXPECT_FALSE(HasNode(graph, "zero_mid"));
  EXPECT_FALSE(HasNode(graph, "zero_base"));
  EXPECT_TRUE(HasNode(graph, "two_leaf"));
  EXPECT_TRUE(HasNode(graph, "two_mid"));
  EXPECT_TRUE(HasNode(graph, "two_base"));

  EXPECT_TRUE(HasDataProducer(graph, "one_leaf"));
  EXPECT_TRUE(HasDataProducer(graph, "two_leaf"));
  EXPECT_EQ(GetInputNodeName(graph, "one_leaf", 0), "one_mid");
  EXPECT_EQ(GetInputNodeName(graph, "two_leaf", 0), "two_mid");
  EXPECT_EQ(GetInputNodeName(graph, "one_mid", 0), "one_base");
  EXPECT_EQ(GetInputNodeName(graph, "two_mid", 0), "two_base");
  EXPECT_EQ(GetInputNodeName(graph, "select1", 1), "one_leaf");
  EXPECT_EQ(GetInputNodeName(graph, "select1", 2), "two_leaf");
}
}  // namespace af
