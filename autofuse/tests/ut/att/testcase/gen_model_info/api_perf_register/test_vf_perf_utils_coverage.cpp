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
#include "common_utils.h"
#include "gen_model_info/api_perf_register/utils/vf_perf_utils.h"

namespace att {
namespace {

class VfPerfUtilsCoverageTest : public testing::Test {};

TEST_F(VfPerfUtilsCoverageTest, UnknownMicroApiLeavesLatencyThroughputUnchanged) {
  Expr latency = CreateExpr(3);
  Expr throughput = CreateExpr(5);
  ASSERT_EQ(VfPerfUtils::GetVfInstructPerf("Issue347UnknownMicroApi", "float16", latency, throughput), af::SUCCESS);
  EXPECT_EQ(Str(latency), "3");
  EXPECT_EQ(Str(throughput), "5");
}

TEST_F(VfPerfUtilsCoverageTest, AddVfInstructPerfKeepsValuesWhenInstructionMissing) {
  Expr latency = CreateExpr(1);
  Expr throughput = CreateExpr(2);
  ASSERT_EQ(VfPerfUtils::AddVfInstructPerf("Issue347UnknownMicroApi", "float16", latency, throughput, CreateExpr(4)),
            af::SUCCESS);
  EXPECT_EQ(Str(latency), "1");
  EXPECT_EQ(Str(throughput), "2");
}

TEST_F(VfPerfUtilsCoverageTest, DtypeMappingReturnsZeroWhenNoTableEntry) {
  Expr latency = CreateExpr(9);
  Expr throughput = CreateExpr(8);
  ASSERT_EQ(VfPerfUtils::GetVfInstructDtypeMappingPerf("Issue347UnknownMap", "float16", "float32", latency, throughput),
            af::SUCCESS);
  EXPECT_EQ(Str(latency), "0");
  EXPECT_EQ(Str(throughput), "0");

  latency = CreateExpr(4);
  throughput = CreateExpr(6);
  ASSERT_EQ(VfPerfUtils::AddVfInstructDtypeMappingPerf("Issue347UnknownMap", "float16", "float32", latency, throughput,
                                                       CreateExpr(1)),
            af::SUCCESS);
  EXPECT_EQ(Str(latency), "4");
  EXPECT_EQ(Str(throughput), "6");
}

TEST_F(VfPerfUtilsCoverageTest, GetVFHeadCostReturnsValidExpression) {
  const Expr head = VfPerfUtils::GetVFHeadCost();
  EXPECT_TRUE(head.IsValid());
}

TEST_F(VfPerfUtilsCoverageTest, GetVectorFunctionPerfHandlesEmptyNodes) {
  std::vector<NodePerfInfo> nodes;
  ascir_param::VectorFuncNodeParams params;
  params.is_double_loop = false;
  std::map<Expr, TernaryOp, ExprCmp> ternary_ops;
  Expr res = CreateExpr(0);
  ASSERT_EQ(VfPerfUtils::GetVectorFunctionPerf(nodes, params, ternary_ops, res), af::SUCCESS);
  EXPECT_TRUE(res.IsValid());
}

}  // namespace
}  // namespace att
