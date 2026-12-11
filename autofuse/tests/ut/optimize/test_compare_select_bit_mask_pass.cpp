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

#include "asc_graph_builder.h"
#include "attr_utils.h"
#include "graph_pass/compare_select_bit_mask_pass.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "platform_context.h"
#include "runtime_stub.h"

using namespace ge;
using namespace af::testing;
using namespace af::ascir_op;

namespace af {
class TestCompareSelectBitMaskPass : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

namespace {
using CompareBuilder = AscGraphBuilder &(AscGraphBuilder::*)(const std::string &, const std::string &,
                                                             const std::string &);

bool GetBitMaskAttr(AscGraph &graph, const std::string &node_name, const std::string &attr_name) {
  const auto &node = AscGraphUtils::GetComputeGraph(graph)->FindNode(node_name);
  if (node == nullptr) {
    return false;
  }
  bool value = false;
  (void)af::AttrUtils::GetBool(node->GetOpDesc(), attr_name, value);
  return value;
}

void RunPass(AscGraph &graph) {
  optimize::CompareSelectBitMaskPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
}

// data -> load -> compare(load_x, threshold) -> select(cmp, load_x, load_y) -> store -> output
AscGraph BuildCompareSelectGraph(CompareBuilder compare, const DataType dtype = DT_FLOAT) {
  AscGraphBuilder builder("compare_select_bit_mask_test");
  builder.Loops({Sym(84), Sym(16)})
      .Data("x", 0, dtype)
      .Data("y", 1, dtype)
      .Load("load_x", "x")
      .Load("load_y", "y")
      .Scalar("threshold", "1.0", dtype);
  (builder.*compare)("cmp", "load_x", "threshold");
  builder.Select("select", "cmp", "load_x", "load_y").Store("store", "select").Output("output", "store", 0);
  return builder.Build();
}

af::AscNodePtr GetNode(AscGraph &graph, const std::string &node_name) {
  return std::dynamic_pointer_cast<af::AscNode>(AscGraphUtils::GetComputeGraph(graph)->FindNode(node_name));
}

// 比较节点带 bit 掩码标记，并且它是 select 节点条件输入的生产者
void ExpectMarked(AscGraph &graph) {
  EXPECT_TRUE(GetBitMaskAttr(graph, "cmp", optimize::kCompareOutBitMaskAttr));
  EXPECT_EQ(optimize::GetBitMaskCompareProducer(GetNode(graph, "select")), GetNode(graph, "cmp"));
}

void ExpectNotMarked(AscGraph &graph) {
  EXPECT_FALSE(GetBitMaskAttr(graph, "cmp", optimize::kCompareOutBitMaskAttr));
  EXPECT_EQ(optimize::GetBitMaskCompareProducer(GetNode(graph, "select")), nullptr);
}
}  // namespace

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldMarkScalarCompareFeedingSoleSelect
 * @tc.number: CompareSelectBitMaskPass_Test_001
 * @tc.desc: A float compare with a const scalar whose output only feeds the condition of one Select is marked.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldMarkScalarCompareFeedingSoleSelect) {
  auto graph = BuildCompareSelectGraph(&AscGraphBuilder::Gt);

  ExpectNotMarked(graph);
  RunPass(graph);
  ExpectMarked(graph);
}

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldMarkAllCompareModes
 * @tc.number: CompareSelectBitMaskPass_Test_002
 * @tc.desc: All six ordering/equality compare modes are supported.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldMarkAllCompareModes) {
  const std::vector<CompareBuilder> compare_builders = {&AscGraphBuilder::Gt, &AscGraphBuilder::Ge,
                                                        &AscGraphBuilder::Lt, &AscGraphBuilder::Le,
                                                        &AscGraphBuilder::Eq, &AscGraphBuilder::Ne};
  for (const auto &compare : compare_builders) {
    auto graph = BuildCompareSelectGraph(compare);
    RunPass(graph);
    ExpectMarked(graph);
  }
}

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldMarkWhereConsumer
 * @tc.number: CompareSelectBitMaskPass_Test_003
 * @tc.desc: Where consumes the bit mask condition in the same way as Select.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldMarkWhereConsumer) {
  auto graph = AscGraphBuilder("compare_where_bit_mask_test")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0)
                   .Data("y", 1)
                   .Load("load_x", "x")
                   .Load("load_y", "y")
                   .Scalar("threshold", "1.0")
                   .Gt("cmp", "load_x", "threshold")
                   .Where("where", "cmp", "load_x", "load_y")
                   .Store("store", "where")
                   .Output("output", "store", 0)
                   .Build();

  RunPass(graph);
  EXPECT_EQ(optimize::GetBitMaskCompareProducer(GetNode(graph, "where")), GetNode(graph, "cmp"));
}

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldNotMarkTensorCompare
 * @tc.number: CompareSelectBitMaskPass_Test_004
 * @tc.desc: The second compare operand is a tensor instead of a const scalar.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldNotMarkTensorCompare) {
  auto graph = AscGraphBuilder("compare_select_bit_mask_tensor_cmp_test")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0)
                   .Data("y", 1)
                   .Load("load_x", "x")
                   .Load("load_y", "y")
                   .Gt("cmp", "load_x", "load_y")
                   .Select("select", "cmp", "load_x", "load_y")
                   .Store("store", "select")
                   .Output("output", "store", 0)
                   .Build();

  RunPass(graph);
  ExpectNotMarked(graph);
}

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldNotMarkScalarSelectBranch
 * @tc.number: CompareSelectBitMaskPass_Test_005
 * @tc.desc: A scalar data branch of Select does not share the layout of the compare input.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldNotMarkScalarSelectBranch) {
  auto graph = AscGraphBuilder("compare_select_bit_mask_scalar_branch_test")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0)
                   .Load("load_x", "x")
                   .Scalar("threshold", "1.0")
                   .Scalar("zero", "0.0")
                   .Gt("cmp", "load_x", "threshold")
                   .Select("select", "cmp", "load_x", "zero")
                   .Store("store", "select")
                   .Output("output", "store", 0)
                   .Build();

  RunPass(graph);
  ExpectNotMarked(graph);
}

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldNotMarkSharedMask
 * @tc.number: CompareSelectBitMaskPass_Test_007
 * @tc.desc: The compare output feeds two Select nodes, so it is not consumed by exactly one Select.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldNotMarkSharedMask) {
  auto graph = AscGraphBuilder("compare_select_bit_mask_shared_mask_test")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0)
                   .Data("y", 1)
                   .Load("load_x", "x")
                   .Load("load_y", "y")
                   .Scalar("threshold", "1.0")
                   .Gt("cmp", "load_x", "threshold")
                   .Select("select", "cmp", "load_x", "load_y")
                   .Select("select2", "cmp", "load_y", "load_x")
                   .Store("store", "select")
                   .Store("store2", "select2")
                   .Output("output", "store", 0)
                   .Output("output2", "store2", 1)
                   .Build();

  RunPass(graph);
  ExpectNotMarked(graph);
  EXPECT_EQ(optimize::GetBitMaskCompareProducer(GetNode(graph, "select2")), nullptr);
}

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldNotMarkWhenCompareOperandIsNotLinked
 * @tc.number: CompareSelectBitMaskPass_Test_009
 * @tc.desc: The compared operand is not linked to any producer.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldNotMarkWhenCompareOperandIsNotLinked) {
  auto graph = AscGraphBuilder("compare_select_bit_mask_unlinked_test")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0)
                   .Data("y", 1)
                   .Load("load_x", "x")
                   .Load("load_y", "y")
                   .Scalar("threshold", "1.0")
                   .Gt("cmp", "load_x", "threshold")
                   .Select("select", "cmp", "load_x", "load_y")
                   .Store("store", "select")
                   .Output("output", "store", 0)
                   .Build();
  const af::AscNodePtr cmp = GetNode(graph, "cmp");
  cmp->GetInDataAnchor(1)->UnlinkAll();

  RunPass(graph);
  ExpectNotMarked(graph);
}

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldNotMarkWhenMaskFeedsDataBranch
 * @tc.number: CompareSelectBitMaskPass_Test_012
 * @tc.desc: The compare output only feeds a data branch of a Select instead of its condition.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldNotMarkWhenMaskFeedsDataBranch) {
  auto graph = AscGraphBuilder("compare_select_bit_mask_data_branch_test")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0)
                   .Data("y", 1)
                   .Load("load_x", "x")
                   .Load("load_y", "y")
                   .Scalar("threshold", "1.0")
                   .Gt("cmp", "load_x", "threshold")
                   .Select("select", "load_y", "cmp", "load_x")
                   .Store("store", "select")
                   .Output("output", "store", 0)
                   .Build();

  RunPass(graph);
  ExpectNotMarked(graph);
}

/**
 * @tc.name: CompareSelectBitMaskPass_GetBitMaskCompareProducerShouldRejectInvalidSelect
 * @tc.number: CompareSelectBitMaskPass_Test_010
 * @tc.desc: A node without three inputs is not a Select consuming a bit mask.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_GetBitMaskCompareProducerShouldRejectInvalidSelect) {
  auto graph = BuildCompareSelectGraph(&AscGraphBuilder::Gt);
  RunPass(graph);

  EXPECT_EQ(optimize::GetBitMaskCompareProducer(GetNode(graph, "load_x")), nullptr);
}

/**
 * @tc.name: CompareSelectBitMaskPass_GetBitMaskCompareProducerShouldRequireSoleConsumer
 * @tc.number: CompareSelectBitMaskPass_Test_011
 * @tc.desc: A marked compare whose output is consumed by two Selects is not the producer of either of them.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_GetBitMaskCompareProducerShouldRequireSoleConsumer) {
  auto graph = AscGraphBuilder("compare_select_bit_mask_shared_marked_test")
                   .Loops({Sym(84), Sym(16)})
                   .Data("x", 0)
                   .Data("y", 1)
                   .Load("load_x", "x")
                   .Load("load_y", "y")
                   .Scalar("threshold", "1.0")
                   .Gt("cmp", "load_x", "threshold")
                   .Select("select", "cmp", "load_x", "load_y")
                   .Select("select2", "cmp", "load_y", "load_x")
                   .Store("store", "select")
                   .Store("store2", "select2")
                   .Output("output", "store", 0)
                   .Output("output2", "store2", 1)
                   .Build();
  (void)af::AttrUtils::SetBool(GetNode(graph, "cmp")->GetOpDesc(), optimize::kCompareOutBitMaskAttr, true);

  EXPECT_EQ(optimize::GetBitMaskCompareProducer(GetNode(graph, "select")), nullptr);
  EXPECT_EQ(optimize::GetBitMaskCompareProducer(GetNode(graph, "select2")), nullptr);
}

/**
 * @tc.name: CompareSelectBitMaskPass_ShouldNotMarkNonFloatDtype
 * @tc.number: CompareSelectBitMaskPass_Test_008
 * @tc.desc: Only float compare and Select data are supported.
 */
TEST_F(TestCompareSelectBitMaskPass, CompareSelectBitMaskPass_ShouldNotMarkNonFloatDtype) {
  auto graph = BuildCompareSelectGraph(&AscGraphBuilder::Gt, DT_FLOAT16);

  RunPass(graph);
  ExpectNotMarked(graph);
}
}  // namespace af
