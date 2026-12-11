/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void ne_scalar_where_float_padded_test(GM_ADDR data0, GM_ADDR data1, GM_ADDR data2,
                                                                        GM_ADDR output, GM_ADDR workspace,
                                                                        GM_ADDR gm_tiling_data);
extern "C" int64_t AutofuseTiling(AutofuseTilingData *tiling, uint64_t *workspaceSize, uint64_t *blockDim,
                                  uint32_t aiv_num, uint32_t ub_size);

class E2E_NeScalarWhereFloatPadded_Code : public testing::Test {};

// 静态形状16行、每行10个float。kernel: output = where(data0 != 0.5, data1, data2)
TEST_F(E2E_NeScalarWhereFloatPadded_Code, CalculateCorrect) {
  const int64_t row = 16;
  const int64_t col = 10;
  const int64_t test_size = row * col;

  AutofuseTilingData tiling_data;
  uint64_t ws_size = 0;
  uint64_t block_dim = 48;
  // 末尾多分配32B：kernel按32B对齐搬运，可能读到有效数据之后
  float *x = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *a = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *b = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *y = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);
  float *expect = (float *)AscendC::GmAlloc(test_size * sizeof(float) + 32);

  // x依次取NaN、0.5、2.0：NE比较对NaN为真，所以NaN和2.0取data1，等于阈值的0.5取data2
  for (int64_t i = 0; i < test_size; i++) {
    const int64_t kind = i % 3;
    x[i] = kind == 0 ? std::nanf("") : (kind == 1 ? 0.5F : 2.0F);
    a[i] = 100.0F + i;
    b[i] = -100.0F - i;
    expect[i] = kind == 1 ? b[i] : a[i];
  }

  AutofuseTiling(&tiling_data, &ws_size, &block_dim, 48, 192 * 1024);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(ne_scalar_where_float_padded_test, tiling_data.block_dim, (uint8_t *)x, (uint8_t *)a, (uint8_t *)b,
              (uint8_t *)y, nullptr, (uint8_t *)&tiling_data);

  // Count difference
  uint32_t diff_count = 0;
  for (int64_t i = 0; i < test_size; i++) {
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
