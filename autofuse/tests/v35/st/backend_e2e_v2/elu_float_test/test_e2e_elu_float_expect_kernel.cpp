/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <cmath>
#include <random>
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void elu_float_test(GM_ADDR x1, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, uint32_t s2, AutofuseTilingData *tiling,
                                  uint32_t *workspaceSize, uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2EBackendEluFloatCode : public testing::Test, public testing::WithParamInterface<std::vector<int>> {};

// 独立 oracle：alpha = scale = input_scale = 1 时 y = x > 0 ? x : expm1(x)，double 域计算后舍入到 float
static float EluReference(float x) {
  const double xd = static_cast<double>(x);
  return static_cast<float>(xd > 0.0 ? xd : std::expm1(xd));
}

static void PrepareData(float *input, float *expect, int test_size) {
  std::mt19937 generator(1);
  std::uniform_real_distribution<float> distribution(-3.0f, 3.0f);
  for (int i = 0; i < test_size; i++) {
    input[i] = distribution(generator);
  }
  // 覆盖 ±0、多项式/exp-1 分段阈值附近、近零小量和大负数等分支边界
  const std::vector<float> precision_inputs = {
      0.0f,   -0.0f, 0.1f,   -0.1f, 0.0999f, -0.0999f, 0.1001f, -0.1001f, 1e-4f,
      -1e-4f, 1e-2f, -1e-2f, 1.0f,  -1.0f,   5.0f,     -5.0f,   -20.0f,   -100.0f,
  };
  for (size_t i = 0; i < precision_inputs.size(); ++i) {
    input[i] = precision_inputs[i];
  }
  for (int i = 0; i < test_size; i++) {
    expect[i] = EluReference(input[i]);
  }
}

static uint32_t CountDifferences(const float *actual, const float *expect, int test_size) {
  const float ATOL = 1e-5f;
  const float RTOL = 1e-4f;
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    if (std::fabs(actual[i] - expect[i]) > ATOL + RTOL * std::fabs(expect[i])) {
      diff_count++;
    }
  }
  return diff_count;
}

TEST_P(E2EBackendEluFloatCode, CalculateCorrect) {
  auto test_shape = GetParam();
  uint64_t block_dim = 48;
  int test_size = test_shape[0] * test_shape[1] * test_shape[2];

  AutofuseTilingData tiling_data;
  float *input1 = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *y = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *expect = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  PrepareData(input1, expect, test_size);

  // Launch
  uint32_t ws_size = 0;
  AutofuseTiling(test_shape[0], test_shape[1], test_shape[2], &tiling_data, &ws_size, &block_dim, 48, 192 * 1024);
  printf("tiling key: %d, core_num: %d\n", tiling_data.tiling_key, tiling_data.block_dim);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(elu_float_test, tiling_data.block_dim, (uint8_t *)input1, (uint8_t *)y, nullptr, (uint8_t *)&tiling_data);

  uint32_t diff_count = CountDifferences(y, expect, test_size);
  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(input1);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2EBackendEluFloatCode,
                         ::testing::Values(std::vector<int>{32, 16, 16}, std::vector<int>{32, 18, 15}));
