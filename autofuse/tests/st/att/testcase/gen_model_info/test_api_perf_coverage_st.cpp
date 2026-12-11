/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "base/att_const_values.h"
#include "graph_construct_utils.h"

namespace att {
namespace {

TensorShapeInfo MakeShape(const std::initializer_list<int64_t> dims, const std::string &dtype = "float16",
                          uint32_t dtype_size = 2U) {
  TensorShapeInfo shape;
  shape.data_type = dtype;
  shape.data_type_size = dtype_size;
  shape.loc = HardwareDef::UB;
  for (const auto dim : dims) {
    shape.dims.emplace_back(CreateExpr(dim));
  }
  shape.repeats = shape.dims;
  shape.origin_repeats = shape.dims;
  shape.strides.assign(shape.dims.size(), CreateExpr(1));
  shape.gm_strides.assign(shape.dims.size(), CreateExpr(1));
  Expr stride = CreateExpr(1);
  for (size_t i = shape.dims.size(); i > 0; --i) {
    shape.strides[i - 1] = stride;
    shape.gm_strides[i - 1] = stride;
    stride = stride * shape.dims[i - 1];
  }
  return shape;
}

af::Status InvokePerf(const std::string &op_type, const std::vector<TensorShapeInfo> &inputs,
                      const std::vector<TensorShapeInfo> &outputs, NodeInfo &node, PerfOutputInfo &perf_res) {
  const auto perf = GetPerfFunc(op_type);
  EXPECT_NE(perf, nullptr) << op_type;
  if (perf == nullptr) {
    return af::FAILED;
  }
  return perf(inputs, outputs, node, perf_res);
}

void ExpectZeroCost(const PerfOutputInfo &perf_res) {
  const auto iter = perf_res.pipe_res.find(PipeType::AIV_VEC);
  ASSERT_NE(iter, perf_res.pipe_res.end());
  EXPECT_TRUE(iter->second == af::sym::kSymbolZero || iter->second == CreateExpr(0.0)) << Str(iter->second);
}

TEST(ApiPerfCoverageST, WhereExtendCountsNonAlignedTail) {
  auto mask = MakeShape({11, 17}, "uint8", 1U);
  auto src = MakeShape({11, 17});
  mask.strides = {CreateExpr(17), CreateExpr(0)};
  src.strides = mask.strides;
  PerfOutputInfo perf_res;
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Where", 3, 1);
  ASSERT_NE(node.node_ptr, nullptr);

  EXPECT_EQ(InvokePerf("Where", {mask, src, src}, {src}, node, perf_res), af::SUCCESS);
  const auto iter = perf_res.pipe_res.find(PipeType::AIV_VEC);
  ASSERT_NE(iter, perf_res.pipe_res.end());
  double cost = 0.0;
  ASSERT_TRUE(iter->second.GetConstValue(cost)) << Str(iter->second);
  EXPECT_GT(cost, 0.0);
}

TEST(ApiPerfCoverageST, WhereReturnsMergeFailureForEmptyRepeats) {
  const auto mask = MakeShape({11, 17}, "uint8", 1U);
  const auto src = MakeShape({11, 17});
  auto output = src;
  output.repeats.clear();
  PerfOutputInfo perf_res;
  NodeInfo node;
  node.node_ptr = GraphConstructUtils::ConstructSingleOp("Where", 3, 1);
  ASSERT_NE(node.node_ptr, nullptr);

  EXPECT_NE(InvokePerf("Where", {mask, src, src}, {output}, node, perf_res), af::SUCCESS);
}

TEST(ApiPerfCoverageST, LogicalCommonEmptyOutputReturnsZeroCost) {
  const auto shape = MakeShape({16, 32});
  PerfOutputInfo perf_res;
  NodeInfo node;

  EXPECT_EQ(InvokePerf("LogicalAnd", {shape}, {}, node, perf_res), af::SUCCESS);
  ExpectZeroCost(perf_res);
}

TEST(ApiPerfCoverageST, LogicalCommonValidInputAllowsNullNode) {
  const auto shape = MakeShape({16, 32});
  PerfOutputInfo perf_res;
  NodeInfo node;

  EXPECT_EQ(InvokePerf("LogicalAnd", {shape}, {shape}, node, perf_res), af::SUCCESS);
}

TEST(ApiPerfCoverageST, LogicalCommonInvalidDtypeAllowsNullNodeOnError) {
  const auto shape = MakeShape({16, 32}, "invalid_dtype", 0U);
  PerfOutputInfo perf_res;
  NodeInfo node;

  EXPECT_NE(InvokePerf("LogicalAnd", {shape}, {shape}, node, perf_res), af::SUCCESS);
}

TEST(ApiPerfCoverageST, BroadcastOneDimAllowsNullNode) {
  const auto shape = MakeShape({32});
  PerfOutputInfo perf_res;
  NodeInfo node;

  EXPECT_EQ(InvokePerf("Broadcast", {shape}, {shape}, node, perf_res), af::SUCCESS);
}

TEST(ApiPerfCoverageST, BroadcastInvalidDtypeAllowsNullNodeOnError) {
  const auto shape = MakeShape({32}, "invalid_dtype", 0U);
  PerfOutputInfo perf_res;
  NodeInfo node;

  EXPECT_NE(InvokePerf("Broadcast", {shape}, {shape}, node, perf_res), af::SUCCESS);
}

TEST(ApiPerfCoverageST, BroadcastUnsupportedRankReturnsZeroCost) {
  const auto shape = MakeShape({2, 3, 4, 5, 6});
  PerfOutputInfo perf_res;
  NodeInfo node;

  EXPECT_EQ(InvokePerf("Broadcast", {shape}, {shape}, node, perf_res), af::SUCCESS);
  ExpectZeroCost(perf_res);
}

TEST(ApiPerfCoverageST, CompareModesGenerateNormalPerf) {
  const auto shape = MakeShape({16, 32});
  for (const auto &op_type : {kGe, kEq, kNe, kGt, kLe, kLt}) {
    SCOPED_TRACE(op_type);
    PerfOutputInfo perf_res;
    NodeInfo node;
    EXPECT_EQ(InvokePerf(op_type, {shape, shape}, {shape}, node, perf_res), af::SUCCESS);
    EXPECT_FALSE(perf_res.ternary_ops.empty());
  }
}

TEST(ApiPerfCoverageST, CompareInvalidDtypeFallsBackToZeroBranchCosts) {
  const auto shape = MakeShape({16, 32}, "invalid_dtype", 0U);
  PerfOutputInfo perf_res;
  NodeInfo node;

  ASSERT_EQ(InvokePerf(kGe, {shape, shape}, {shape}, node, perf_res), af::SUCCESS);
  ASSERT_EQ(perf_res.ternary_ops.size(), 1U);
  const auto root = perf_res.ternary_ops.begin()->second.DeepCopyIfCase();
  ASSERT_NE(root, nullptr);
  ASSERT_FALSE(root->IsLeaf());
  for (const auto &choice : {root->GetChoiceA(), root->GetChoiceB()}) {
    ASSERT_NE(choice, nullptr);
    ASSERT_TRUE(choice->IsLeaf());
    double cost = -1.0;
    ASSERT_TRUE(choice->GetExpr().GetConstValue(cost)) << Str(choice->GetExpr());
    EXPECT_DOUBLE_EQ(cost, 0.0);
  }
}

}  // namespace
}  // namespace att
