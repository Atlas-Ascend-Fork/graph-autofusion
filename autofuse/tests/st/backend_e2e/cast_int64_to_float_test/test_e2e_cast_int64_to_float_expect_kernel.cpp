/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include "tikicpulib.h"
#include <random>
#include <chrono>

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void cast_int64_to_float_test(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                                               GM_ADDR gm_tiling_data);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, AutofuseTilingData *tiling, uint64_t *workspaceSize,
                                  uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2E_BackendCastInt64ToFloat_Code : public testing::Test, public testing::WithParamInterface<std::vector<int>> {};

namespace {
const int64_t kCastInt64ToFloatPatterns[] = {0LL,
                                             1LL,
                                             -1LL,
                                             2147483647LL,
                                             -2147483648LL,
                                             16777217LL,
                                             -16777217LL,
                                             16777219LL,
                                             4294967296LL,
                                             9007199254740993LL,
                                             4611686018427387904LL,
                                             9223372036854775807LL,
                                             (-9223372036854775807LL - 1),
                                             123456789012345LL,
                                             -3000000000LL,
                                             2147483648LL};
constexpr int kCastInt64ToFloatPatternNum = sizeof(kCastInt64ToFloatPatterns) / sizeof(kCastInt64ToFloatPatterns[0]);
}  // namespace

// int64 -> float32 为单条向量转换指令（CAST_RINT），不使用中间缓冲。
// 输入覆盖正数、负数、int32 边界以及 float32 精度边界（2^24 以上整数无法精确表示，取整到最近偶数）。
// 期望与 torch 一致：static_cast<float>(int64)，例如 2^24+1 -> 2^24，int64 极值 -> ±2^63。
TEST_P(E2E_BackendCastInt64ToFloat_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint64_t block_dim = 1;

  int test_size = test_shape[0] * test_shape[1];

  AutofuseTilingData tiling_data;
  uint64_t ws_size = 0;
  ASSERT_EQ(AutofuseTiling(test_shape[0], test_shape[1], &tiling_data, &ws_size, &block_dim, 1, 192 * 1024), 0)
      << "AutofuseTiling failed, shape=[" << test_shape[0] << ", " << test_shape[1] << "]";

  int64_t *x = (int64_t *)AscendC::GmAlloc(test_size * sizeof(int64_t));
  float *y = (float *)AscendC::GmAlloc(test_size * sizeof(float));
  float *expect = (float *)AscendC::GmAlloc(test_size * sizeof(float));

  // Prepare test and expect data
  for (int i = 0; i < test_size; i++) {
    x[i] = kCastInt64ToFloatPatterns[i % kCastInt64ToFloatPatternNum];
    expect[i] = static_cast<float>(x[i]);
  }

  // Launch
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(cast_int64_to_float_test, tiling_data.block_dim, (uint8_t *)x, (uint8_t *)y, nullptr,
              (uint8_t *)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    if (y[i] != expect[i]) {
      diff_count++;
    }
  }

  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(x);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_BackendCastInt64ToFloat_Code,
                         ::testing::Values(std::vector<int>{32, 7},                                // 尾块场景
                                           std::vector<int>{32, 150}, std::vector<int>{8, 272}));  // 多块场景
