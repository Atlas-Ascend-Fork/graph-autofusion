/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"

#include "graph/operator_reg_af.h"
#include "graph_utils_ex.h"
#include "node_utils.h"
#include "op_desc_utils.h"

#include "ascir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"

#include "../test_util.h"
namespace af {
namespace ascir {
extern std::vector<std::unique_ptr<af::TmpBufDesc>> CalcLogicalOrTmpSize(const af::AscNode &node);

using namespace testing;

static std::shared_ptr<af::AscNode> BuildLogicalOrNode(af::AscGraph &graph, const ge::DataType dtype,
                                                       const af::Expression &tile_size) {
  auto z0 = graph.CreateAxis("z0", tile_size);
  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::LogicalOr logical_or("logical_or");
  x1.attr.sched.axis = {z0.id};
  x1.y.dtype = dtype;
  *x1.y.axis = {z0.id};
  *x1.y.repeats = {tile_size};
  *x1.y.strides = {af::Symbol(1)};
  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id};
  load1.y.dtype = dtype;
  *load1.y.axis = {z0.id};
  *load1.y.repeats = {tile_size};
  *load1.y.strides = {af::Symbol(1)};
  *load1.y.vectorized_axis = {z0.id};
  logical_or.x1 = load1.y;
  logical_or.x2 = load1.y;
  logical_or.attr.sched.axis = {z0.id};
  logical_or.y.dtype = af::DT_UINT8;
  *logical_or.y.axis = {z0.id};
  *logical_or.y.repeats = {tile_size};
  *logical_or.y.strides = {af::Symbol(1)};
  std::shared_ptr<af::AscNode> node = graph.FindNode("logical_or");
  node->inputs[0].attr.vectorized_strides = {af::Symbol(1)};
  return node;
}

class CalcLogicalOrTmpSizeTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

/**
 * @tc.name:CalcLogicalOrTmpSize_ShouldFollowTileSize_WhenInputIsUint8
 * @tc.number: CalcLogicalOrTmpSize_Test_001
 * @tc.desc: Test when input is Uint8 then CalcLogicalOrTmpSize returns four bytes per tile element, not less than the
 * default size
 */
TEST_F(CalcLogicalOrTmpSizeTest, CalcLogicalOrTmpSize_ShouldFollowTileSize_WhenInputIsUint8) {
  af::AscGraph graph("test");
  auto tile_size = graph.CreateSizeVar("tile");
  std::shared_ptr<af::AscNode> node = BuildLogicalOrNode(graph, ge::DT_UINT8, tile_size);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalOrTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(af::Symbol(8192), af::Symbol(4) * tile_size), af::Symbol(65312)));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLogicalOrTmpSize_ShouldFollowTileSize_WhenInputIsFloat
 * @tc.number: CalcLogicalOrTmpSize_Test_002
 * @tc.desc: Test when input is Float then CalcLogicalOrTmpSize returns four bytes per tile element, not less than the
 * default size
 */
TEST_F(CalcLogicalOrTmpSizeTest, CalcLogicalOrTmpSize_ShouldFollowTileSize_WhenInputIsFloat) {
  af::AscGraph graph("test");
  auto tile_size = graph.CreateSizeVar("tile");
  std::shared_ptr<af::AscNode> node = BuildLogicalOrNode(graph, ge::DT_FLOAT, tile_size);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalOrTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(af::Symbol(8192), af::Symbol(4) * tile_size), af::Symbol(65312)));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLogicalOrTmpSize_ShouldKeepDefaultSize_WhenInputIsFloat16
 * @tc.number: CalcLogicalOrTmpSize_Test_003
 * @tc.desc: Test when input is Float16 then CalcLogicalOrTmpSize keeps the default size
 */
TEST_F(CalcLogicalOrTmpSizeTest, CalcLogicalOrTmpSize_ShouldKeepDefaultSize_WhenInputIsFloat16) {
  af::AscGraph graph("test");
  auto tile_size = graph.CreateSizeVar("tile");
  std::shared_ptr<af::AscNode> node = BuildLogicalOrNode(graph, ge::DT_FLOAT16, tile_size);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalOrTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, af::Symbol(8192));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLogicalOrTmpSize_ShouldKeepDefaultSize_WhenInputIsInt32
 * @tc.number: CalcLogicalOrTmpSize_Test_004
 * @tc.desc: Test when input is Int32 then CalcLogicalOrTmpSize keeps the default size
 */
TEST_F(CalcLogicalOrTmpSizeTest, CalcLogicalOrTmpSize_ShouldKeepDefaultSize_WhenInputIsInt32) {
  af::AscGraph graph("test");
  auto tile_size = graph.CreateSizeVar("tile");
  std::shared_ptr<af::AscNode> node = BuildLogicalOrNode(graph, ge::DT_INT32, tile_size);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalOrTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, af::Symbol(8192));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

}  // namespace ascir
}  // namespace af
