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
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void load_compare_scalar_where_float_store_test(GM_ADDR data0, GM_ADDR data1,
                                                                                 GM_ADDR data2, GM_ADDR output,
                                                                                 GM_ADDR workspace,
                                                                                 GM_ADDR gm_tiling_data);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, AutofuseTilingData *tiling, uint64_t *workspaceSize,
                                  uint64_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2E_CompareScalarWhereBitMask_Code : public testing::Test,
                                           public testing::WithParamInterface<std::vector<int>> {};

// kernel: output = where(data0 > 0.5, data1, data2)
TEST_P(E2E_CompareScalarWhereBitMask_Code, CalculateCorrect) {
  auto test_shape = GetParam();

  uint64_t block_dim = 48;
  int test_size = test_shape[0] * test_shape[1];

  AutofuseTilingData tiling_data;
  // 末尾多分配32B：kernel按32B对齐搬运，可能读到有效数据之后
  float *x = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *a = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *b = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *y = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *expect = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);

  // x取0、0.25、0.5、0.75、1.0，覆盖阈值两侧以及恰好等于阈值（大于不成立，取data2）
  for (int i = 0; i < test_size; i++) {
    x[i] = 0.25F * static_cast<float>(i % 5);
    a[i] = 100.0F + i;
    b[i] = -100.0F - i;
    expect[i] = x[i] > 0.5F ? a[i] : b[i];
  }

  uint64_t ws_size = 0;
  AutofuseTiling(test_shape[0], test_shape[1], &tiling_data, &ws_size, &block_dim, 48, 192 * 1024);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(load_compare_scalar_where_float_store_test, tiling_data.block_dim, (uint8_t *)x, (uint8_t *)a,
              (uint8_t *)b, (uint8_t *)y, nullptr, (uint8_t *)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int i = 0; i < test_size; i++) {
    if (y[i] != expect[i]) {
      diff_count++;
    }
  }
  EXPECT_EQ(diff_count, 0) << " of " << test_size;

  AscendC::GmFree(x);
  AscendC::GmFree(a);
  AscendC::GmFree(b);
  AscendC::GmFree(y);
  AscendC::GmFree(expect);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_CompareScalarWhereBitMask_Code,
                         ::testing::Values(std::vector<int>{64, 64}, std::vector<int>{7, 16}));
