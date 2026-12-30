/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "autofuse_tiling_data.h"
#include "tikicpulib.h"

#ifdef REDUCE_ANY_FULL_PARALLEL
extern "C" int64_t AutofuseTiling(AutofuseTilingData *tiling, uint64_t *workspaceSize, uint32_t *blockDim,
                                  uint32_t aiv_num, uint32_t ub_size);
#else
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, AutofuseTilingData *tiling, uint64_t *workspaceSize,
                                  uint32_t *blockDim, uint32_t aiv_num, uint32_t ub_size);
#endif
extern "C" __global__ __aicore__ void KERNEL_NAME(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class E2EBackendReduceAnyDtypeStoreCode : public testing::Test {};

#ifndef REDUCE_TEST_ROWS
#define REDUCE_TEST_ROWS 2
#endif
#ifndef REDUCE_TEST_COLS
#define REDUCE_TEST_COLS 16
#endif
#ifndef REDUCE_TEST_RAW_VALUES
#define REDUCE_TEST_RAW_VALUES 0
#endif

static void InitReduceAnyInput(ELEMENT_TYPE *input, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      const int i = row * cols + col;
      if constexpr (REDUCE_TEST_RAW_VALUES) {
        if (row == 0 || col == 0) {
          input[i] = static_cast<ELEMENT_TYPE>(0);
        } else if (col == 1) {
          input[i] = static_cast<ELEMENT_TYPE>(2);
        } else if (col == cols - 1) {
          input[i] = static_cast<ELEMENT_TYPE>(255);
        } else {
          input[i] = static_cast<ELEMENT_TYPE>(1);
        }
      } else {
        input[i] = static_cast<ELEMENT_TYPE>((row == 0 || col == 0) ? 0 : 1);
      }
    }
  }
}

TEST_F(E2EBackendReduceAnyDtypeStoreCode, CalculateCorrect) {
#ifdef REDUCE_ANY_FULL_PARALLEL
  constexpr int kRows = 48;
#else
  constexpr int kRows = REDUCE_TEST_ROWS;
#endif
  constexpr int kCols = REDUCE_TEST_COLS;
  constexpr int kInputSize = kRows * kCols;
  uint32_t block_dim = 48;
  AutofuseTilingData tiling_data;
  auto *input = static_cast<ELEMENT_TYPE *>(AscendC::GmAlloc(kInputSize * sizeof(ELEMENT_TYPE)));
  auto *output = static_cast<ELEMENT_TYPE *>(AscendC::GmAlloc(kRows * sizeof(ELEMENT_TYPE)));
  InitReduceAnyInput(input, kRows, kCols);
  for (int i = 0; i < kRows; i++) {
    output[i] = static_cast<ELEMENT_TYPE>(1);
  }

  uint64_t workspace_size = 0;
#ifdef REDUCE_ANY_FULL_PARALLEL
  ASSERT_EQ(AutofuseTiling(&tiling_data, &workspace_size, &block_dim, 48, 192 * 1024), 0);
#else
  ASSERT_EQ(AutofuseTiling(kRows, kCols, &tiling_data, &workspace_size, &block_dim, 48, 192 * 1024), 0);
#endif
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(KERNEL_NAME, tiling_data.block_dim, reinterpret_cast<uint8_t *>(input),
              reinterpret_cast<uint8_t *>(output), nullptr, reinterpret_cast<uint8_t *>(&tiling_data));

  uint32_t diff_count = 0;
  for (int i = 0; i < kRows; i++) {
    const ELEMENT_TYPE expected = static_cast<ELEMENT_TYPE>(i == 0 ? 0 : 1);
    if (output[i] != expected) {
      diff_count++;
    }
  }
  EXPECT_EQ(diff_count, 0U);
  AscendC::GmFree(input);
  AscendC::GmFree(output);
}
