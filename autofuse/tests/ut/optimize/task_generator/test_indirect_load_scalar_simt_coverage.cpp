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

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "task_generator/indirect_load/indirect_load_template_annotation.h"
#include "task_generator/indirect_load/indirect_load_template_plan.h"

namespace optimize {
namespace indirect_load_detail {
namespace {

using namespace af::ascir_op;

// Scalar/ScalarData 走专用 SIMT 发射路径、无 vectorized 视图，CompletePreservedVectorizedViews
// 应跳过它们而非对其输出做无效张量视图断言。
TEST(IndirectLoadScalarSimtCoverageTest, CompletePreservedVectorizedViewsSkipsScalarAndScalarData) {
  af::AscGraph graph("cv_skip_scalar");
  af::ascir_op::Scalar scalar("scalar", graph);
  scalar.y.dtype = af::DT_FLOAT;
  af::ascir_op::ScalarData scalar_data("scalar_data", graph);
  scalar_data.y.dtype = af::DT_FLOAT;
  ASSERT_EQ(CompletePreservedVectorizedViews(graph), af::SUCCESS);
}

// region 内仅含编译期 Scalar 时，ValidateSimtTemplateRegion 应豁免 CanEmitSimtScalar 门而判合法
// （Scalar 由 EmitSimtScalarInput 内联发射，不实现 IsSimtScalarSupported）。
TEST(IndirectLoadScalarSimtCoverageTest, ValidateSimtTemplateRegionExemptsScalarInRegion) {
  af::AscGraph graph("validate_scalar");
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);
  af::ascir_op::Data x1("x1", graph);
  x1.attr.sched.axis = {z0.id};
  x1.y.dtype = af::DT_FLOAT;
  *x1.y.axis = {z0.id};
  *x1.y.repeats = {s0};
  *x1.y.strides = {af::Symbol(1)};
  af::ascir_op::Load load("load");
  graph.AddNode(load);
  load.x = x1.y;
  load.attr.sched.axis = {z0.id};
  load.y.dtype = af::DT_FLOAT;
  *load.y.axis = {z0.id};
  *load.y.repeats = {s0};
  *load.y.strides = {af::Symbol(1)};
  af::ascir_op::Scalar scalar("scalar", graph);
  scalar.y.dtype = af::DT_FLOAT;

  RewrittenGraphAnalysis analysis;
  analysis.input_boundary = graph.FindNode("load");
  ASSERT_NE(analysis.input_boundary, nullptr);
  analysis.index_region = {graph.FindNode("scalar")};
  bool is_candidate_legal = false;
  ASSERT_EQ(ValidateSimtTemplateRegion(analysis, is_candidate_legal), af::SUCCESS);
  EXPECT_TRUE(is_candidate_legal);
}

}  // namespace
}  // namespace indirect_load_detail
}  // namespace optimize
