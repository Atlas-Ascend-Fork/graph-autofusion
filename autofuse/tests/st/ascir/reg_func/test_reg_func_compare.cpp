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
extern std::vector<std::unique_ptr<af::TmpBufDesc>> CalcGeTmpSize(const af::AscNode &node);
extern std::vector<std::unique_ptr<af::TmpBufDesc>> CalcEqTmpSize(const af::AscNode &node);
extern std::vector<std::unique_ptr<af::TmpBufDesc>> CalcNeTmpSize(const af::AscNode &node);
extern std::vector<std::unique_ptr<af::TmpBufDesc>> CalcGtTmpSize(const af::AscNode &node);
extern std::vector<std::unique_ptr<af::TmpBufDesc>> CalcLeTmpSize(const af::AscNode &node);
extern std::vector<std::unique_ptr<af::TmpBufDesc>> CalcLtTmpSize(const af::AscNode &node);

const Expression MAX_TMP_BUFFER_SIZE = af::Symbol(255 * 256 + 32);

using namespace testing;

class CalcCompareTmpSizeTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

/**
 * @tc.name:CalcGeTmpSize_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcGeTmpSize_Test_001
 * @tc.desc: Test when node is valid then CalcGeTmpSize returns correct size
 */
TEST_F(CalcCompareTmpSizeTest, CalcGeTmpSize_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto zo = graph.CreateAxis("zo", s1 + s2);
  auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, af::kIdNone);
  auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, af::kIdNone);

  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::Ge ge("compare");
  af::ascir_op::Store store("store");
  af::ascir_op::Output y("y");

  x1.attr.sched.axis = {z0.id, zo_s_0.id};
  x1.y.dtype = ge::DT_FLOAT;
  *x1.y.axis = {z0.id, zo_s_0.id};
  *x1.y.repeats = {s0, s1};
  *x1.y.strides = {s1, Symbol(1)};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, zo_s_0.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, zo_s_0.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, Symbol(1)};
  *load1.y.vectorized_axis = {z0.id, zo_s_0.id};

  ge.x1 = load1.y;
  ge.x2 = load1.y;
  ge.attr.sched.axis = {z0.id, zo_s_0.id};
  ge.y.dtype = ge::DT_FLOAT;
  *ge.y.axis = {z0.id, zo_s_0.id};
  *ge.y.repeats = {s0, s1};
  *ge.y.strides = {s1, Symbol(1)};

  store.x = ge.y;
  store.attr.sched.axis = {z0.id, zo_s_0.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, zo_s_0.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, Symbol(1)};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, zo_s_0.id};
  y.y.dtype = ge::DT_FLOAT;
  *y.y.axis = {z0.id, zo_s_0.id};
  *y.y.repeats = {s0, s1};
  *y.y.strides = {s1, Symbol(1)};

  std::shared_ptr<af::AscNode> node = graph.FindNode("compare");
  node->inputs[0].attr.vectorized_strides = {s1, Symbol(1)};
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcGeTmpSize(*node);
  af::Expression tmpByRows = sym::Align(af::Symbol(8) * s0, 32) + af::Symbol(256) * s0;
  af::Expression tmpByLastAxis = sym::Align(sym::Align(s1, 32) / af::Symbol(8), 32) + af::Symbol(2) * s1;
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(tmpByRows, tmpByLastAxis), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcEqTmpSize_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcEqTmpSize_Test_001
 * @tc.desc: Test when node is valid then CalcEqTmpSize returns correct size
 */
TEST_F(CalcCompareTmpSizeTest, CalcEqTmpSize_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto zo = graph.CreateAxis("zo", s1 + s2);
  auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, af::kIdNone);
  auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, af::kIdNone);

  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::Eq eq("compare");
  af::ascir_op::Store store("store");
  af::ascir_op::Output y("y");

  x1.attr.sched.axis = {z0.id, zo_s_0.id};
  x1.y.dtype = ge::DT_FLOAT;
  *x1.y.axis = {z0.id, zo_s_0.id};
  *x1.y.repeats = {s0, s1};
  *x1.y.strides = {s1, Symbol(1)};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, zo_s_0.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, zo_s_0.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, Symbol(1)};
  *load1.y.vectorized_axis = {z0.id, zo_s_0.id};

  eq.x1 = load1.y;
  eq.x2 = load1.y;
  eq.attr.sched.axis = {z0.id, zo_s_0.id};
  eq.y.dtype = ge::DT_FLOAT;
  *eq.y.axis = {z0.id, zo_s_0.id};
  *eq.y.repeats = {s0, s1};
  *eq.y.strides = {s1, Symbol(1)};

  store.x = eq.y;
  store.attr.sched.axis = {z0.id, zo_s_0.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, zo_s_0.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, Symbol(1)};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, zo_s_0.id};
  y.y.dtype = ge::DT_FLOAT;
  *y.y.axis = {z0.id, zo_s_0.id};
  *y.y.repeats = {s0, s1};
  *y.y.strides = {s1, Symbol(1)};

  std::shared_ptr<af::AscNode> node = graph.FindNode("compare");
  node->inputs[0].attr.vectorized_strides = {s1, Symbol(1)};
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcEqTmpSize(*node);
  af::Expression tmpByRows = sym::Align(af::Symbol(8) * s0, 32) + af::Symbol(256) * s0;
  af::Expression tmpByLastAxis = sym::Align(sym::Align(s1, 32) / af::Symbol(8), 32) + af::Symbol(2) * s1;
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(tmpByRows, tmpByLastAxis), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcNeTmpSize_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcNeTmpSize_Test_001
 * @tc.desc: Test when node is valid then CalcNeTmpSize returns correct size
 */
TEST_F(CalcCompareTmpSizeTest, CalcNeTmpSize_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto zo = graph.CreateAxis("zo", s1 + s2);
  auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, af::kIdNone);
  auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, af::kIdNone);

  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::Ne ne("compare");
  af::ascir_op::Store store("store");
  af::ascir_op::Output y("y");

  x1.attr.sched.axis = {z0.id, zo_s_0.id};
  x1.y.dtype = ge::DT_FLOAT;
  *x1.y.axis = {z0.id, zo_s_0.id};
  *x1.y.repeats = {s0, s1};
  *x1.y.strides = {s1, Symbol(1)};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, zo_s_0.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, zo_s_0.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, Symbol(1)};
  *load1.y.vectorized_axis = {z0.id, zo_s_0.id};

  ne.x1 = load1.y;
  ne.x2 = load1.y;
  ne.attr.sched.axis = {z0.id, zo_s_0.id};
  ne.y.dtype = ge::DT_FLOAT;
  *ne.y.axis = {z0.id, zo_s_0.id};
  *ne.y.repeats = {s0, s1};
  *ne.y.strides = {s1, Symbol(1)};

  store.x = ne.y;
  store.attr.sched.axis = {z0.id, zo_s_0.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, zo_s_0.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, Symbol(1)};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, zo_s_0.id};
  y.y.dtype = ge::DT_FLOAT;
  *y.y.axis = {z0.id, zo_s_0.id};
  *y.y.repeats = {s0, s1};
  *y.y.strides = {s1, Symbol(1)};

  std::shared_ptr<af::AscNode> node = graph.FindNode("compare");
  node->inputs[0].attr.vectorized_strides = {s1, Symbol(1)};
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcNeTmpSize(*node);
  af::Expression tmpByRows = sym::Align(af::Symbol(8) * s0, 32) + af::Symbol(256) * s0;
  af::Expression tmpByLastAxis = sym::Align(sym::Align(s1, 32) / af::Symbol(8), 32) + af::Symbol(2) * s1;
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(tmpByRows, tmpByLastAxis), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcGtTmpSize_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcGtTmpSize_Test_001
 * @tc.desc: Test when node is valid then CalcGtTmpSize returns correct size
 */
TEST_F(CalcCompareTmpSizeTest, CalcGtTmpSize_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto zo = graph.CreateAxis("zo", s1 + s2);
  auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, af::kIdNone);
  auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, af::kIdNone);

  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::Gt gt("compare");
  af::ascir_op::Store store("store");
  af::ascir_op::Output y("y");

  x1.attr.sched.axis = {z0.id, zo_s_0.id};
  x1.y.dtype = ge::DT_FLOAT;
  *x1.y.axis = {z0.id, zo_s_0.id};
  *x1.y.repeats = {s0, s1};
  *x1.y.strides = {s1, Symbol(1)};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, zo_s_0.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, zo_s_0.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, Symbol(1)};
  *load1.y.vectorized_axis = {z0.id, zo_s_0.id};

  gt.x1 = load1.y;
  gt.x2 = load1.y;
  gt.attr.sched.axis = {z0.id, zo_s_0.id};
  gt.y.dtype = ge::DT_FLOAT;
  *gt.y.axis = {z0.id, zo_s_0.id};
  *gt.y.repeats = {s0, s1};
  *gt.y.strides = {s1, Symbol(1)};

  store.x = gt.y;
  store.attr.sched.axis = {z0.id, zo_s_0.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, zo_s_0.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, Symbol(1)};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, zo_s_0.id};
  y.y.dtype = ge::DT_FLOAT;
  *y.y.axis = {z0.id, zo_s_0.id};
  *y.y.repeats = {s0, s1};
  *y.y.strides = {s1, Symbol(1)};

  std::shared_ptr<af::AscNode> node = graph.FindNode("compare");
  node->inputs[0].attr.vectorized_strides = {s1, Symbol(1)};
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcGtTmpSize(*node);
  af::Expression tmpByRows = sym::Align(af::Symbol(8) * s0, 32) + af::Symbol(256) * s0;
  af::Expression tmpByLastAxis = sym::Align(sym::Align(s1, 32) / af::Symbol(8), 32) + af::Symbol(2) * s1;
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(tmpByRows, tmpByLastAxis), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLeTmpSize_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcLeTmpSize_Test_001
 * @tc.desc: Test when node is valid then CalcLeTmpSize returns correct size
 */
TEST_F(CalcCompareTmpSizeTest, CalcLeTmpSize_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto zo = graph.CreateAxis("zo", s1 + s2);
  auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, af::kIdNone);
  auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, af::kIdNone);

  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::Le le("compare");
  af::ascir_op::Store store("store");
  af::ascir_op::Output y("y");

  x1.attr.sched.axis = {z0.id, zo_s_0.id};
  x1.y.dtype = ge::DT_FLOAT;
  *x1.y.axis = {z0.id, zo_s_0.id};
  *x1.y.repeats = {s0, s1};
  *x1.y.strides = {s1, Symbol(1)};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, zo_s_0.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, zo_s_0.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, Symbol(1)};
  *load1.y.vectorized_axis = {z0.id, zo_s_0.id};

  le.x1 = load1.y;
  le.x2 = load1.y;
  le.attr.sched.axis = {z0.id, zo_s_0.id};
  le.y.dtype = ge::DT_FLOAT;
  *le.y.axis = {z0.id, zo_s_0.id};
  *le.y.repeats = {s0, s1};
  *le.y.strides = {s1, Symbol(1)};

  store.x = le.y;
  store.attr.sched.axis = {z0.id, zo_s_0.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, zo_s_0.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, Symbol(1)};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, zo_s_0.id};
  y.y.dtype = ge::DT_FLOAT;
  *y.y.axis = {z0.id, zo_s_0.id};
  *y.y.repeats = {s0, s1};
  *y.y.strides = {s1, Symbol(1)};

  std::shared_ptr<af::AscNode> node = graph.FindNode("compare");
  node->inputs[0].attr.vectorized_strides = {s1, Symbol(1)};
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLeTmpSize(*node);
  af::Expression tmpByRows = sym::Align(af::Symbol(8) * s0, 32) + af::Symbol(256) * s0;
  af::Expression tmpByLastAxis = sym::Align(sym::Align(s1, 32) / af::Symbol(8), 32) + af::Symbol(2) * s1;
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(tmpByRows, tmpByLastAxis), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcLtTmpSize_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcLtTmpSize_Test_001
 * @tc.desc: Test when node is valid then CalcLtTmpSize returns correct size
 */
TEST_F(CalcCompareTmpSizeTest, CalcLtTmpSize_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto zo = graph.CreateAxis("zo", s1 + s2);
  auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, af::kIdNone);
  auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, af::kIdNone);

  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::Lt lt("compare");
  af::ascir_op::Store store("store");
  af::ascir_op::Output y("y");

  x1.attr.sched.axis = {z0.id, zo_s_0.id};
  x1.y.dtype = ge::DT_FLOAT;
  *x1.y.axis = {z0.id, zo_s_0.id};
  *x1.y.repeats = {s0, s1};
  *x1.y.strides = {s1, Symbol(1)};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, zo_s_0.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, zo_s_0.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, Symbol(1)};
  *load1.y.vectorized_axis = {z0.id, zo_s_0.id};

  lt.x1 = load1.y;
  lt.x2 = load1.y;
  lt.attr.sched.axis = {z0.id, zo_s_0.id};
  lt.y.dtype = ge::DT_FLOAT;
  *lt.y.axis = {z0.id, zo_s_0.id};
  *lt.y.repeats = {s0, s1};
  *lt.y.strides = {s1, Symbol(1)};

  store.x = lt.y;
  store.attr.sched.axis = {z0.id, zo_s_0.id};
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id, zo_s_0.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, Symbol(1)};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, zo_s_0.id};
  y.y.dtype = ge::DT_FLOAT;
  *y.y.axis = {z0.id, zo_s_0.id};
  *y.y.repeats = {s0, s1};
  *y.y.strides = {s1, Symbol(1)};

  std::shared_ptr<af::AscNode> node = graph.FindNode("compare");
  node->inputs[0].attr.vectorized_strides = {s1, Symbol(1)};
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLtTmpSize(*node);
  af::Expression tmpByRows = sym::Align(af::Symbol(8) * s0, 32) + af::Symbol(256) * s0;
  af::Expression tmpByLastAxis = sym::Align(sym::Align(s1, 32) / af::Symbol(8), 32) + af::Symbol(2) * s1;
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(tmpByRows, tmpByLastAxis), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcFloat16LtTmpSize_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcFloat16LtTmpSize_Test_001
 * @tc.desc: Test when node is valid then CalcLtTmpSize returns correct size
 */
TEST_F(CalcCompareTmpSizeTest, CalcFloat16LtTmpSize_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");

  auto z0 = graph.CreateAxis("z0", s0);
  auto zo = graph.CreateAxis("zo", s1 + s2);
  auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, af::kIdNone);
  auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, af::kIdNone);

  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  af::ascir_op::Lt lt("compare");
  af::ascir_op::Store store("store");
  af::ascir_op::Output y("y");

  x1.attr.sched.axis = {z0.id, zo_s_0.id};
  x1.y.dtype = ge::DT_FLOAT16;
  *x1.y.axis = {z0.id, zo_s_0.id};
  *x1.y.repeats = {s0, s1};
  *x1.y.strides = {s1, Symbol(1)};

  load1.x = x1.y;
  load1.attr.sched.axis = {z0.id, zo_s_0.id};
  load1.y.dtype = ge::DT_FLOAT16;
  *load1.y.axis = {z0.id, zo_s_0.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, Symbol(1)};
  *load1.y.vectorized_axis = {z0.id, zo_s_0.id};

  lt.x1 = load1.y;
  lt.x2 = load1.y;
  lt.attr.sched.axis = {z0.id, zo_s_0.id};
  lt.y.dtype = ge::DT_FLOAT16;
  *lt.y.axis = {z0.id, zo_s_0.id};
  *lt.y.repeats = {s0, s1};
  *lt.y.strides = {s1, Symbol(1)};

  store.x = lt.y;
  store.attr.sched.axis = {z0.id, zo_s_0.id};
  store.y.dtype = ge::DT_FLOAT16;
  *store.y.axis = {z0.id, zo_s_0.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, Symbol(1)};

  y.x = store.y;
  y.attr.sched.axis = {z0.id, zo_s_0.id};
  y.y.dtype = ge::DT_FLOAT16;
  *y.y.axis = {z0.id, zo_s_0.id};
  *y.y.repeats = {s0, s1};
  *y.y.strides = {s1, Symbol(1)};

  std::shared_ptr<af::AscNode> node = graph.FindNode("compare");
  node->inputs[0].attr.vectorized_strides = {s1, Symbol(1)};
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcLtTmpSize(*node);
  af::Expression tmpByRows = sym::Align(af::Symbol(16) * s0, 32) + af::Symbol(256) * s0;
  af::Expression tmpByLastAxis = sym::Align(sym::Align(s1, 32) / af::Symbol(8), 32) + af::Symbol(2) * s1;
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(tmpByRows, tmpByLastAxis), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

// single_axis 为 true 时只有最内轴向量化（repeats 为 s1），否则外层轴与最内轴都向量化（repeats 为 s0、s1）。
template <typename CompareOp>
static std::shared_ptr<af::AscNode> CreateCompareTestNode(af::AscGraph &graph, const af::Expression &s0,
                                                          const af::Expression &s1, ge::DataType dtype,
                                                          bool single_axis) {
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto zo = graph.CreateAxis("zo", s1 + s2);
  auto zo_s_0 = graph.CreateAxis("zo_s_0", Axis::Type::kAxisTypeOriginal, s1, {zo.id}, af::kIdNone);
  auto zo_s_1 = graph.CreateAxis("zo_s_1", Axis::Type::kAxisTypeOriginal, s2, {zo.id}, af::kIdNone);

  std::vector<int64_t> axes = single_axis ? std::vector<int64_t>{zo_s_0.id} : std::vector<int64_t>{z0.id, zo_s_0.id};
  std::vector<Expression> repeats = single_axis ? std::vector<Expression>{s1} : std::vector<Expression>{s0, s1};
  std::vector<Expression> strides =
      single_axis ? std::vector<Expression>{Symbol(1)} : std::vector<Expression>{s1, Symbol(1)};

  af::ascir_op::Data x1("x1", graph);
  af::ascir_op::Load load1("load1");
  CompareOp compare("compare");
  af::ascir_op::Store store("store");
  af::ascir_op::Output y("y");

  auto set_op = [&axes, &repeats, &strides, &dtype](auto &op) {
    op.attr.sched.axis = axes;
    op.y.dtype = dtype;
    *op.y.axis = axes;
    *op.y.repeats = repeats;
    *op.y.strides = strides;
  };
  set_op(x1);

  load1.x = x1.y;
  set_op(load1);
  *load1.y.vectorized_axis = axes;

  compare.x1 = load1.y;
  compare.x2 = load1.y;
  set_op(compare);

  store.x = compare.y;
  set_op(store);

  y.x = store.y;
  set_op(y);

  auto node = graph.FindNode("compare");
  node->inputs[0].attr.vectorized_strides = strides;
  return node;
}

/**
 * @tc.name:CalcGeOneAxisTmpSize_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcGeOneAxisTmpSize_Test_001
 * @tc.desc: 单个向量化轴的 float 比较不低于设备端实现的最小 tmp（1120 字节）
 */
TEST_F(CalcCompareTmpSizeTest, CalcGeOneAxisTmpSize_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto node = CreateCompareTestNode<af::ascir_op::Ge>(graph, s0, s1, ge::DT_FLOAT, true);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcGeTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(af::Symbol(4) * s1, af::Symbol(1120)), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcNeTmpSizeInt32_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcNeTmpSizeInt32_Test_001
 * @tc.desc: int32 NE 的 tmp 取按 repeat/stride 估算的值与 CompareNormalNoLoop 布局的较大值
 */
TEST_F(CalcCompareTmpSizeTest, CalcNeTmpSizeInt32_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto node = CreateCompareTestNode<af::ascir_op::Ne>(graph, s0, s1, ge::DT_INT32, false);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcNeTmpSize(*node);
  af::Expression compareNormalTmpSize =
      sym::Align(af::Symbol(8) * s0, 32) + af::Symbol(256) * ((s0 * af::Symbol(2) + af::Symbol(3)) / af::Symbol(4));
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Max(af::Symbol(288) * s1, compareNormalTmpSize), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcGtTmpSizeInt32_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcGtTmpSizeInt32_Test_001
 * @tc.desc: int32 GT/GE/LE/LT 的 tmp 为 256 * 外层轴 repeat 数
 */
TEST_F(CalcCompareTmpSizeTest, CalcGtTmpSizeInt32_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto node = CreateCompareTestNode<af::ascir_op::Gt>(graph, s0, s1, ge::DT_INT32, false);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcGtTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(af::Symbol(256) * s0, MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}

/**
 * @tc.name:CalcGtTmpSizeInt64_ShouldReturnCorrectSize_WhenNodelsValid
 * @tc.number: CalcGtTmpSizeInt64_Test_001
 * @tc.desc: int64 GT/GE/LE/LT 的 tmp 为 40 * rows * Align(last_axis, 32)
 */
TEST_F(CalcCompareTmpSizeTest, CalcGtTmpSizeInt64_ShouldReturnCorrectSize_WhenNodelsValid) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto node = CreateCompareTestNode<af::ascir_op::Gt>(graph, s0, s1, ge::DT_INT64, false);
  std::vector<std::unique_ptr<af::TmpBufDesc>> result = CalcGtTmpSize(*node);
  ASSERT_EQ(result.size(), 1);
  ASSERT_EQ(result[0]->size, sym::Min(sym::Align(s1, 32) * s0 * af::Symbol(8) * af::Symbol(5), MAX_TMP_BUFFER_SIZE));
  ASSERT_EQ(result[0]->life_time_axis_id, -1);
}
}  // namespace ascir
}  // namespace af
