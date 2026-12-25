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
#include "tikicpulib.h"

#include "autofuse_tiling_data.h"
extern "C" __global__ __aicore__ void load_sum_reduce_store_test(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                                                 GM_ADDR tiling);
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, AutofuseTilingData *tiling, uint64_t *workspaceSize,
                                  uint32_t *blockDim, uint32_t aiv_num, uint32_t ub_size);

class E2E_BackendLoadSumMultiroundStore_Code : public testing::Test {};

namespace {
constexpr int kRows = 4;
constexpr int kCols = 131072;  // R 轴远超单个 UB 块，强制多轮累加
}  // namespace

TEST_F(E2E_BackendLoadSumMultiroundStore_Code, CalculateCorrect) {
  uint32_t block_dim = 48;
  AutofuseTilingData tiling_data{};
  auto *input = static_cast<float *>(AscendC::GmAlloc(kRows * kCols * sizeof(float)));
  auto *output = static_cast<float *>(AscendC::GmAlloc(kRows * sizeof(float)));
  for (int i = 0; i < kRows * kCols; i++) {
    input[i] = 1.0f;
  }
  for (int i = 0; i < kRows; i++) {
    output[i] = 0.0f;
  }

  uint64_t workspace_size = 0;
  ASSERT_EQ(AutofuseTiling(kRows, kCols, &tiling_data, &workspace_size, &block_dim, 48, 192 * 1024), 0);
  printf("tiling key: %d, core_num: %d, ws_size: %lu\n", tiling_data.graph0_tiling_key, tiling_data.block_dim,
         workspace_size);
  auto *workspace = static_cast<uint8_t *>(workspace_size == 0 ? nullptr : AscendC::GmAlloc(workspace_size));
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(load_sum_reduce_store_test, tiling_data.block_dim, reinterpret_cast<uint8_t *>(input),
              reinterpret_cast<uint8_t *>(output), workspace, reinterpret_cast<uint8_t *>(&tiling_data));

  printf("outputs:");
  for (int i = 0; i < kRows; i++) {
    printf(" %g", output[i]);
  }
  printf("\n");
  uint32_t diff_count = 0;
  for (int i = 0; i < kRows; i++) {
    if (std::fabs(output[i] - static_cast<float>(kCols)) > 1e-6) {
      diff_count++;
    }
  }
  EXPECT_EQ(diff_count, 0U);

  if (workspace != nullptr) {
    AscendC::GmFree(workspace);
  }
  AscendC::GmFree(input);
  AscendC::GmFree(output);
}
