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
extern std::vector<std::unique_ptr<af::TmpBufDesc>> CalcLogicalAndTmpSize(const af::AscNode &node);

using namespace testing;

static std::shared_ptr<af::AscNode> BuildLogicalAndNode(af::AscGraph &graph, const ge::DataType dtype,
                                                        const af::Expression &tile_size) {
  auto z0 = graph.CreateAxis("z0", tile_size);
  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::LogicalAnd logical_and("logical_and");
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
  logical_and.x1 = load1.y;
  logical_and.x2 = load1.y;
  logical_and.attr.sched.axis = {z0.id};
  logical_and.y.dtype = af::DT_UINT8;
  *logical_and.y.axis = {z0.id};
  *logical_and.y.repeats = {tile_size};
  *logical_and.y.strides = {af::Symbol(1)};
  std::shared_ptr<af::AscNode> node = graph.FindNode("logical_and");
  node->inputs[0].attr.vectorized_strides = {af::Symbol(1)};
  return node;
}

class CalcLogicalAndTmpSizeTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

/**
 * @tc.name:CalcLogicalAndTmpSize_ShouldFollowTileSize_WhenInputIsUint8
 * @tc.number: CalcLogicalAndTmpSize_Test_001
 * @tc.desc: Test when input is Uint8 then CalcLogicalAndTmpSize returns four bytes per tile element, not less than the
 * default size
 */
TEST_F(CalcLogicalAndTmpSizeTest, CalcLogicalAndTmpSize_ShouldFollowTileSize_WhenInputIsUint8) {
  af::AscGraph graph("test");
  auto tile_size = graph.CreateSizeVar("tile");
  std::shared_ptr<af::AscNode> node = BuildLogicalAndNode(graph, ge::DT_UINT8, tile_size);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalAndTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(af::Symbol(8192), af::Symbol(4) * tile_size), af::Symbol(65312)));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLogicalAndTmpSize_ShouldFollowTileSize_WhenInputIsInt16
 * @tc.number: CalcLogicalAndTmpSize_Test_002
 * @tc.desc: Test when input is Int16 then CalcLogicalAndTmpSize returns four bytes per tile element, not less than the
 * default size
 */
TEST_F(CalcLogicalAndTmpSizeTest, CalcLogicalAndTmpSize_ShouldFollowTileSize_WhenInputIsInt16) {
  af::AscGraph graph("test");
  auto tile_size = graph.CreateSizeVar("tile");
  std::shared_ptr<af::AscNode> node = BuildLogicalAndNode(graph, ge::DT_INT16, tile_size);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalAndTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(af::Symbol(8192), af::Symbol(4) * tile_size), af::Symbol(65312)));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLogicalAndTmpSize_ShouldKeepDefaultSize_WhenInputIsFloat16
 * @tc.number: CalcLogicalAndTmpSize_Test_003
 * @tc.desc: Test when input is Float16 then CalcLogicalAndTmpSize keeps the default size
 */
TEST_F(CalcLogicalAndTmpSizeTest, CalcLogicalAndTmpSize_ShouldKeepDefaultSize_WhenInputIsFloat16) {
  af::AscGraph graph("test");
  auto tile_size = graph.CreateSizeVar("tile");
  std::shared_ptr<af::AscNode> node = BuildLogicalAndNode(graph, ge::DT_FLOAT16, tile_size);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalAndTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, af::Symbol(8192));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLogicalAndTmpSize_ShouldKeepDefaultSize_WhenInputIsInt64
 * @tc.number: CalcLogicalAndTmpSize_Test_004
 * @tc.desc: Test when input is Int64 then CalcLogicalAndTmpSize keeps the default size
 */
TEST_F(CalcLogicalAndTmpSizeTest, CalcLogicalAndTmpSize_ShouldKeepDefaultSize_WhenInputIsInt64) {
  af::AscGraph graph("test");
  auto tile_size = graph.CreateSizeVar("tile");
  std::shared_ptr<af::AscNode> node = BuildLogicalAndNode(graph, ge::DT_INT64, tile_size);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalAndTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, af::Symbol(8192));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLogicalAndTmpSize_ShouldKeepDefaultSize_WhenTileIsSmall
 * @tc.number: CalcLogicalAndTmpSize_Test_005
 * @tc.desc: Test when tile is smaller than the default tmp can hold then CalcLogicalAndTmpSize keeps the default size
 */
TEST_F(CalcLogicalAndTmpSizeTest, CalcLogicalAndTmpSize_ShouldKeepDefaultSize_WhenTileIsSmall) {
  af::AscGraph graph("test");
  std::shared_ptr<af::AscNode> node = BuildLogicalAndNode(graph, ge::DT_UINT8, af::Symbol(64));
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLogicalAndTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, af::Symbol(8192));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}
}  // namespace ascir
}  // namespace af
