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
#include <vector>
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void load_native_layernorm_reduce_fallback(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                                                            GM_ADDR tiling);
extern "C" void GetTilingNative(AutofuseTilingData &tiling_data);

namespace {
constexpr uint32_t kReduceTail = 16384U;
constexpr uint32_t kBlockDim = 48U;

void RunFallbackKernel(uint32_t rows) {
  const size_t input_size = static_cast<size_t>(rows) * kReduceTail;
  float *x = static_cast<float *>(AscendC::GmAlloc(input_size * sizeof(float) + 32));
  float *y = static_cast<float *>(AscendC::GmAlloc(rows * sizeof(float) + 32));
  std::vector<float> expect(rows, 0.0F);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t col = 0; col < kReduceTail; ++col) {
      const float value = static_cast<float>(static_cast<int32_t>((row * 13U + col * 7U) % 19U) - 9);
      x[row * kReduceTail + col] = value;
      expect[row] += value;
    }
  }

  AutofuseTilingData tiling_data;
  tiling_data.block_dim = kBlockDim;
  tiling_data.s0 = rows;
  tiling_data.tiling_key = 0;
  GetTilingNative(tiling_data);
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(load_native_layernorm_reduce_fallback, tiling_data.block_dim, (uint8_t *)x, (uint8_t *)y, nullptr,
              (uint8_t *)&tiling_data);
  for (uint32_t row = 0; row < rows; ++row) {
    EXPECT_FLOAT_EQ(y[row], expect[row]) << "row=" << row;
  }
  AscendC::GmFree(x);
  AscendC::GmFree(y);
}
}  // namespace

TEST(E2E_LoadNativeLayerNormReduceFallback_Code, MultiRoundReduceLargeTail) {
  RunFallbackKernel(kBlockDim * 4U * 2U);
}
