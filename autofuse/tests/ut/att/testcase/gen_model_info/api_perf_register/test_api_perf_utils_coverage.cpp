/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "base/att_const_values.h"
#include "common_utils.h"
#include "gen_model_info/api_perf_register/utils/api_perf_utils.h"
#include "util/ternary_op.h"

namespace att {
namespace {

TensorShapeInfo MakeShape(const std::vector<Expr> &dims, const std::string &dtype = "float16") {
  TensorShapeInfo shape;
  shape.data_type = dtype;
  shape.data_type_size = 2U;
  shape.loc = HardwareDef::UB;
  shape.dims = dims;
  shape.repeats = dims;
  shape.origin_repeats = dims;
  shape.strides.assign(dims.size(), CreateExpr(1));
  shape.gm_strides.assign(dims.size(), CreateExpr(1));
  return shape;
}

class ApiPerfUtilsCoverageTest : public testing::Test {};

TEST_F(ApiPerfUtilsCoverageTest, GenNodeDetailUsesUnitDimWhenEmpty) {
  const auto empty = GenNodeDetail("float16", "float32", {});
  ASSERT_EQ(empty.input_dtype.size(), 1U);
  ASSERT_EQ(empty.output_dtype.size(), 1U);
  ASSERT_EQ(empty.input_dims.size(), 1U);
  ASSERT_EQ(empty.output_dims.size(), 1U);
  EXPECT_EQ(empty.input_dtype[0], "float16");
  EXPECT_EQ(empty.output_dtype[0], "float32");
  EXPECT_EQ(Str(empty.input_dims[0]), "1");
  EXPECT_EQ(Str(empty.output_dims[0]), "1");

  const auto populated = GenNodeDetail("int8", "int8", {CreateExpr(4), CreateExpr(8)});
  ASSERT_EQ(populated.input_dims.size(), 2U);
  EXPECT_EQ(Str(populated.input_dims[0]), "4");
  EXPECT_EQ(Str(populated.input_dims[1]), "8");
  EXPECT_EQ(populated.output_dims.size(), populated.input_dims.size());
}

TEST_F(ApiPerfUtilsCoverageTest, SetDimsOverloadsCopyInputAndOutputAxes) {
  NodeDetail node;
  ASSERT_EQ(SetDims({CreateExpr(2), CreateExpr(3)}, node), af::SUCCESS);
  ASSERT_EQ(node.input_dims.size(), 2U);
  ASSERT_EQ(node.output_dims.size(), 2U);
  EXPECT_EQ(Str(node.input_dims[0]), "2");
  EXPECT_EQ(Str(node.output_dims[1]), "3");

  ASSERT_EQ(SetDims({CreateExpr(5)}, {CreateExpr(6), CreateExpr(7)}, node), af::SUCCESS);
  ASSERT_EQ(node.input_dims.size(), 1U);
  ASSERT_EQ(node.output_dims.size(), 2U);
  EXPECT_EQ(Str(node.input_dims[0]), "5");
  EXPECT_EQ(Str(node.output_dims[1]), "7");

  auto shape = MakeShape({CreateExpr(9), CreateExpr(10)});
  shape.repeats = {CreateExpr(9), CreateExpr(10)};
  ASSERT_EQ(SetDims(shape, node), af::SUCCESS);
  EXPECT_EQ(node.repeats.size(), 2U);
  EXPECT_EQ(Str(node.input_dims[0]), "9");
}

TEST_F(ApiPerfUtilsCoverageTest, SetNodeDetailRejectsEmptyAndCopiesDtypes) {
  NodeDetail node;
  EXPECT_NE(SetNodeDetail({}, {MakeShape({CreateExpr(1)})}, node), af::SUCCESS);
  EXPECT_NE(SetNodeDetail({MakeShape({CreateExpr(1)})}, {}, node), af::SUCCESS);

  auto input = MakeShape({CreateExpr(4), CreateExpr(8)}, "float16");
  auto output = MakeShape({CreateExpr(4), CreateExpr(8)}, "float32");
  ASSERT_EQ(SetNodeDetail({input}, {output}, node), af::SUCCESS);
  ASSERT_EQ(node.input_dtype.size(), 1U);
  ASSERT_EQ(node.output_dtype.size(), 1U);
  EXPECT_EQ(node.input_dtype[0], "float16");
  EXPECT_EQ(node.output_dtype[0], "float32");
  EXPECT_EQ(Str(node.input_dims[1]), "8");
  EXPECT_EQ(Str(node.output_dims[0]), "4");
}

TEST_F(ApiPerfUtilsCoverageTest, GetPipeCostReturnsZeroWhenPipeMissing) {
  PerfOutputInfo empty;
  EXPECT_EQ(Str(GetPipeCost(empty, PipeType::AIV_VEC)), "0");
  empty.pipe_res[PipeType::AIV_MTE2] = CreateExpr(42);
  EXPECT_EQ(Str(GetPipeCost(empty, PipeType::AIV_MTE2)), "42");
  EXPECT_EQ(Str(GetPipeCost(empty, PipeType::AIV_VEC)), "0");
}

TEST_F(ApiPerfUtilsCoverageTest, GetOuterParamsSplitsOuterRepeatAndUsedDims) {
  Expr outer = CreateExpr(0);
  std::vector<Expr> used;
  ASSERT_EQ(GetOuterParams({CreateExpr(16)}, outer, used), af::SUCCESS);
  ASSERT_EQ(used.size(), 1U);
  EXPECT_EQ(Str(used[0]), "16");
  EXPECT_EQ(Str(outer), "1");

  used.clear();
  ASSERT_EQ(GetOuterParams({CreateExpr(2), CreateExpr(4), CreateExpr(8)}, outer, used, 2U), af::SUCCESS);
  ASSERT_EQ(used.size(), 2U);
  EXPECT_EQ(Str(used[0]), "4");
  EXPECT_EQ(Str(used[1]), "8");
  EXPECT_EQ(Str(outer), "2");
}

TEST_F(ApiPerfUtilsCoverageTest, GetDmaParamsSupportsSwapAndNonSwapPaths) {
  Expr outer = CreateExpr(0);
  std::vector<Expr> used;
  const std::vector<Expr> dims = {CreateExpr(2), CreateExpr(3), CreateExpr(4), CreateExpr(5)};

  ASSERT_EQ(GetDmaParams(dims, outer, used, 2, false), af::SUCCESS);
  ASSERT_EQ(used.size(), 2U);
  EXPECT_EQ(Str(used[0]), "4");
  EXPECT_EQ(Str(used[1]), "5");

  used.clear();
  ASSERT_EQ(GetDmaParams(dims, outer, used, 2, true), af::SUCCESS);
  ASSERT_EQ(used.size(), 2U);
  EXPECT_EQ(Str(used[0]), "3");
  EXPECT_EQ(Str(used[1]), "5");

  used.clear();
  ASSERT_EQ(GetDmaParams({CreateExpr(7), CreateExpr(9)}, outer, used, 4, false), af::SUCCESS);
  ASSERT_EQ(used.size(), 2U);
  EXPECT_EQ(Str(outer), "1");
}

TEST_F(ApiPerfUtilsCoverageTest, CalculateStrideHandlesSingleDimAndSwapGuard) {
  NodeDetail node;
  node.name = "load";
  node.optype = kLoad;
  auto shape = MakeShape({CreateExpr(8)});
  shape.strides = {CreateExpr(0)};
  shape.gm_strides = {CreateExpr(0)};
  shape.origin_repeats = {CreateExpr(8)};
  auto result = CalculateStride(shape, true, node, 2, false);
  EXPECT_EQ(Str(result.stride), "0");
  EXPECT_EQ(result.block_count_idx, 0);

  shape = MakeShape({CreateExpr(4), CreateExpr(8)});
  shape.strides = {CreateExpr(8), CreateExpr(1)};
  shape.gm_strides = {CreateExpr(8), CreateExpr(1)};
  shape.origin_repeats = {CreateExpr(4), CreateExpr(8)};
  result = CalculateStride(shape, false, node, 2, true);
  // filtered_dim_size == supported_max_dma_len 时 need_swap 直接返回 0
  EXPECT_EQ(Str(result.stride), "0");
}

TEST_F(ApiPerfUtilsCoverageTest, SetStrideUpdatesNodeStrideFields) {
  NodeDetail node;
  node.name = "store";
  node.optype = kStore;
  auto shape = MakeShape({CreateExpr(16), CreateExpr(32)});
  shape.strides = {CreateExpr(32), CreateExpr(1)};
  shape.gm_strides = {CreateExpr(32), CreateExpr(1)};
  shape.origin_repeats = {CreateExpr(16), CreateExpr(32)};
  ASSERT_EQ(SetStride(shape, node, 2, false), af::SUCCESS);
  EXPECT_TRUE(node.gm_stride.IsValid());
  EXPECT_TRUE(node.ub_stride.IsValid());
}

TEST_F(ApiPerfUtilsCoverageTest, HasSmallBlockLenWithUbStrideDetectsShortBlocks) {
  NodeDetail node = GenNodeDetail("float16", "float16", {CreateExpr(4)});
  node.ub_stride = CreateExpr(2);
  EXPECT_TRUE(HasSmallBlockLenWithUbStride(node));

  node = GenNodeDetail("float16", "float16", {CreateExpr(64)});
  node.ub_stride = CreateExpr(2);
  EXPECT_FALSE(HasSmallBlockLenWithUbStride(node));

  node = GenNodeDetail("float16", "float16", {CreateExpr(4)});
  node.ub_stride = CreateExpr(0);
  EXPECT_FALSE(HasSmallBlockLenWithUbStride(node));
}

TEST_F(ApiPerfUtilsCoverageTest, UpdateTenaryMergesPipeResultsAndVariables) {
  PerfOutputInfo source;
  PerfOutputInfo destination;
  const auto variable = CreateExpr("issue347_ternary");
  TernaryOp value(CreateExpr(11));
  value.SetVariable(variable);
  source.ternary_ops.emplace(variable, value);
  source.pipe_res[PipeType::AIV_VEC] = variable;

  ASSERT_EQ(UpdateTenary(source, destination), af::SUCCESS);
  EXPECT_FALSE(destination.ternary_ops.empty());
  EXPECT_NE(destination.pipe_res.find(PipeType::AIV_VEC), destination.pipe_res.end());
}

TEST_F(ApiPerfUtilsCoverageTest, GetNodeOutTensorNameHandlesNullNode) {
  EXPECT_EQ(GetNodeOutTensorName(nullptr, 0U), "nil_out");
}

}  // namespace
}  // namespace att
