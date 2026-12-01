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
#include "api_perf_register/ascendc_api_perf.h"
#include "base/att_const_values.h"
#include "common_utils.h"
#include "gen_model_info/api_perf_register/utils/api_perf_utils.h"

namespace att {
af::Status LoadPerf(const NodeDetail &node_info, PerfOutputInfo &perf);
af::Status StorePerf(const NodeDetail &node_info, PerfOutputInfo &perf);

namespace {

class AscendCLoadStoreCasesCoverageTest : public testing::Test {};

void ExpectBothLoad(const NodeDetail &node, PerfOutputInfo &via_v1) {
  auto perf = GetAscendCPerfFunc(kLoad);
  ASSERT_NE(perf, nullptr);
  PerfOutputInfo via_registry;
  EXPECT_EQ(perf(node, via_registry), af::SUCCESS);
  EXPECT_EQ(LoadPerf(node, via_v1), af::SUCCESS);
  EXPECT_NE(via_v1.pipe_res.find(PipeType::AIV_MTE2), via_v1.pipe_res.end());
}

void ExpectBothStore(const NodeDetail &node, PerfOutputInfo &via_v1) {
  auto perf = GetAscendCPerfFunc(kStore);
  ASSERT_NE(perf, nullptr);
  PerfOutputInfo via_registry;
  EXPECT_EQ(perf(node, via_registry), af::SUCCESS);
  EXPECT_EQ(StorePerf(node, via_v1), af::SUCCESS);
  EXPECT_NE(via_v1.pipe_res.find(PipeType::AIV_MTE3), via_v1.pipe_res.end());
}

TEST_F(AscendCLoadStoreCasesCoverageTest, LoadLargeDatasizeUsesCaseOne) {
  // data_size = dim_product * (32 / 16) for float16; 100*128*2 = 25600 >= 25000
  auto node = GenNodeDetail(kFloat16, kFloat16, {CreateExpr(100), CreateExpr(128)});
  node.name = "Issue347LoadLarge";
  node.optype = kLoad;
  node.gm_stride = CreateExpr(0);
  node.ub_stride = CreateExpr(0);
  node.block_count_idx = 0;
  PerfOutputInfo perf_res;
  ExpectBothLoad(node, perf_res);
}

TEST_F(AscendCLoadStoreCasesCoverageTest, LoadSmallBlockWithUbStrideUsesCaseThree) {
  auto node = GenNodeDetail(kFloat16, kFloat16, {CreateExpr(4)});
  node.name = "Issue347LoadSmallBlk";
  node.optype = kLoad;
  node.ub_stride = CreateExpr(2);
  node.gm_stride = CreateExpr(0);
  node.block_count_idx = 0;
  ASSERT_TRUE(HasSmallBlockLenWithUbStride(node));
  PerfOutputInfo perf_res;
  ExpectBothLoad(node, perf_res);
}

TEST_F(AscendCLoadStoreCasesCoverageTest, LoadSymbolicDimsUsesDefaultCase) {
  auto node = GenNodeDetail(kFloat16, kFloat16, {CreateExpr("issue347_d0"), CreateExpr("issue347_d1")});
  node.name = "Issue347LoadSymbolic";
  node.optype = kLoad;
  node.gm_stride = CreateExpr(0);
  node.ub_stride = CreateExpr(0);
  PerfOutputInfo perf_res;
  ExpectBothLoad(node, perf_res);
  EXPECT_FALSE(perf_res.ternary_ops.empty());
}

TEST_F(AscendCLoadStoreCasesCoverageTest, StoreAlignedAndMisalignedCases) {
  // float16 blkelem=16: last dim multiple of 16 => aligned (case one)
  auto aligned = GenNodeDetail(kFloat16, kFloat16, {CreateExpr(8), CreateExpr(32)});
  aligned.name = "Issue347StoreAligned";
  aligned.optype = kStore;
  aligned.gm_stride = CreateExpr(0);
  aligned.block_count_idx = 0;
  PerfOutputInfo aligned_res;
  ExpectBothStore(aligned, aligned_res);

  // last dim > 512 and not multiple of 16 => large misaligned
  auto large_mis = GenNodeDetail(kFloat16, kFloat16, {CreateExpr(2), CreateExpr(520)});
  large_mis.name = "Issue347StoreLargeMis";
  large_mis.optype = kStore;
  large_mis.gm_stride = CreateExpr(0);
  PerfOutputInfo large_res;
  ExpectBothStore(large_mis, large_res);

  // 16 < last dim < 512 and not multiple of 16 => middle misaligned
  auto middle_mis = GenNodeDetail(kFloat16, kFloat16, {CreateExpr(2), CreateExpr(20)});
  middle_mis.name = "Issue347StoreMiddleMis";
  middle_mis.optype = kStore;
  middle_mis.gm_stride = CreateExpr(0);
  PerfOutputInfo middle_res;
  ExpectBothStore(middle_mis, middle_res);

  // last dim < 16 and not multiple of 16 => small misaligned
  auto small_mis = GenNodeDetail(kFloat16, kFloat16, {CreateExpr(2), CreateExpr(7)});
  small_mis.name = "Issue347StoreSmallMis";
  small_mis.optype = kStore;
  small_mis.gm_stride = CreateExpr(0);
  PerfOutputInfo small_res;
  ExpectBothStore(small_mis, small_res);

  // symbolic last dim => default ternary path
  auto symbolic = GenNodeDetail(kFloat16, kFloat16, {CreateExpr(2), CreateExpr("issue347_blk")});
  symbolic.name = "Issue347StoreSymbolic";
  symbolic.optype = kStore;
  symbolic.gm_stride = CreateExpr(0);
  PerfOutputInfo symbolic_res;
  ExpectBothStore(symbolic, symbolic_res);
  EXPECT_FALSE(symbolic_res.ternary_ops.empty());
}

}  // namespace
}  // namespace att
