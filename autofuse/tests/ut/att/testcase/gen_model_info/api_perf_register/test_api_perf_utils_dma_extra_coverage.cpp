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
#include "graph_construct_utils.h"

namespace att {
namespace {

TensorShapeInfo MakeDmaShape(const std::vector<Expr> &dims) {
  TensorShapeInfo shape;
  shape.data_type = kFloat16;
  shape.data_type_size = 2U;
  shape.loc = HardwareDef::UB;
  shape.dims = dims;
  shape.repeats = dims;
  shape.origin_repeats = dims;
  shape.strides.assign(dims.size(), CreateExpr(1));
  shape.gm_strides.assign(dims.size(), CreateExpr(1));
  if (!dims.empty()) {
    Expr stride = CreateExpr(1);
    for (int64_t i = static_cast<int64_t>(dims.size()) - 1; i >= 0; --i) {
      shape.strides[static_cast<size_t>(i)] = stride;
      shape.gm_strides[static_cast<size_t>(i)] = stride;
      stride = stride * dims[static_cast<size_t>(i)];
    }
  }
  return shape;
}

class ApiPerfUtilsDmaExtraCoverageTest : public testing::Test {};

TEST_F(ApiPerfUtilsDmaExtraCoverageTest, GetApiRegisterVerNameAndOpHeadCost) {
  std::string ver_name = "unset";
  ASSERT_EQ(GetApiRegisterVerName(ver_name), af::SUCCESS);
  // V1 PerfParamTable 默认返回空后缀；非空时也允许（SOC override）。
  EXPECT_NE(ver_name, "unset");

  Expr head_cost = CreateExpr(0);
  ASSERT_EQ(GetOpHeadCost(head_cost), af::SUCCESS);
  EXPECT_TRUE(head_cost.IsValid());
}

TEST_F(ApiPerfUtilsDmaExtraCoverageTest, GetDmaPerfNeedSwapTrueAndFalse) {
  const std::vector<Expr> dims = {CreateExpr(2), CreateExpr(3), CreateExpr(4), CreateExpr(5)};
  auto tensor = MakeDmaShape(dims);

  NodeDetail node_no_swap;
  node_no_swap.name = "Issue347DmaNoSwap";
  node_no_swap.optype = kLoad;
  ASSERT_EQ(SetDims(tensor, node_no_swap), af::SUCCESS);
  node_no_swap.input_dtype = {kFloat16};
  node_no_swap.output_dtype = {kFloat16};
  PerfOutputInfo no_swap_res;
  EXPECT_EQ(GetDmaPerf(tensor, node_no_swap, no_swap_res, 2, false), af::SUCCESS);

  NodeDetail node_swap;
  node_swap.name = "Issue347DmaSwap";
  node_swap.optype = kLoad;
  ASSERT_EQ(SetDims(tensor, node_swap), af::SUCCESS);
  node_swap.input_dtype = {kFloat16};
  node_swap.output_dtype = {kFloat16};
  PerfOutputInfo swap_res;
  EXPECT_EQ(GetDmaPerf(tensor, node_swap, swap_res, 2, true), af::SUCCESS);
}

TEST_F(ApiPerfUtilsDmaExtraCoverageTest, MergeTensorContinuousDimsOnLoadNode) {
  af::AscGraph graph("issue347_merge_dims");
  ASSERT_EQ(GraphConstructUtils::CreateSimpleLoadStoreOp(graph), af::SUCCESS);
  auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);

  auto &attr = load->outputs[0].attr;
  attr.repeats = {CreateExpr(2), CreateExpr(4), CreateExpr(8)};
  attr.strides = {CreateExpr(32), CreateExpr(8), CreateExpr(1)};
  attr.vectorized_axis = {0, 1, 2};
  attr.axis = {0, 1, 2};

  TensorShapeInfo tensor;
  tensor.data_type = kFloat16;
  tensor.data_type_size = 2U;
  tensor.repeats = attr.repeats;
  tensor.strides = attr.strides;
  tensor.gm_strides = {CreateExpr(32), CreateExpr(8), CreateExpr(1)};
  tensor.origin_repeats = tensor.repeats;

  EXPECT_EQ(MergeTensorContinuousDims(load, GetNodeOutTensorName(load, 0), tensor), af::SUCCESS);
  EXPECT_FALSE(tensor.dims.empty());
}

TEST_F(ApiPerfUtilsDmaExtraCoverageTest, ReorderGmStrideByTransposeMatchAndSubset) {
  af::AscGraph graph("issue347_reorder");
  ASSERT_EQ(GraphConstructUtils::CreateSimpleLoadStoreOp(graph), af::SUCCESS);
  auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);

  TensorShapeInfo matched;
  matched.repeats = {CreateExpr(2), CreateExpr(4), CreateExpr(8)};
  matched.gm_strides = {CreateExpr(32), CreateExpr(8), CreateExpr(1)};
  load->outputs[0].attr.vectorized_axis = {0, 1, 2};
  load->outputs[0].attr.axis = {0, 1, 2};
  load->outputs[0].attr.repeats = matched.repeats;
  EXPECT_EQ(ReorderGmStrideByTranspose(load, matched), af::SUCCESS);
  EXPECT_EQ(matched.repeats.size(), 3U);

  TensorShapeInfo subset;
  subset.repeats = {CreateExpr(2), CreateExpr(4), CreateExpr(8), CreateExpr(16)};
  subset.gm_strides = {CreateExpr(512), CreateExpr(128), CreateExpr(16), CreateExpr(1)};
  load->outputs[0].attr.vectorized_axis = {0, 1, 3};
  load->outputs[0].attr.axis = {4, 3, 2, 1, 0};
  load->outputs[0].attr.repeats = {CreateExpr(2), CreateExpr(4), CreateExpr(8), CreateExpr(16), CreateExpr(32)};
  EXPECT_EQ(ReorderGmStrideByTranspose(load, subset), af::SUCCESS);
  EXPECT_LT(subset.repeats.size(), 5U);
}

}  // namespace
}  // namespace att
