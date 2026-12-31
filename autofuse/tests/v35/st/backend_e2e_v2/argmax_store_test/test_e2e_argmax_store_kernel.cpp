/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <vector>

#include "autofuse_tiling_data.h"
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void argmax_store_test(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
#if defined(ARGMAX_SINGLE_ROW) || defined(ARGMAX_ARA)
#ifdef ARGMAX_ARA
extern "C" int64_t AutofuseTiling(AutofuseTilingData *tiling, uint64_t *workspace_size, uint32_t *block_dim,
                                  uint32_t aiv_num, uint32_t ub_size);
#else
extern "C" int64_t AutofuseTiling(uint32_t s1, AutofuseTilingData *tiling, uint64_t *workspace_size,
                                  uint32_t *block_dim, uint32_t aiv_num, uint32_t ub_size);
#endif
#else
extern "C" int64_t AutofuseTiling(uint32_t s0, uint32_t s1, AutofuseTilingData *tiling, uint64_t *workspace_size,
                                  uint32_t *block_dim, uint32_t aiv_num, uint32_t ub_size);
#endif

namespace {
#ifdef ARGMAX_ARA
constexpr uint32_t kDim0 = 4;
constexpr uint32_t kDim1 = 8;
constexpr uint32_t kDim2 = 2048;
constexpr uint32_t kReduce = 32;
constexpr uint32_t kDim4 = 16;
constexpr uint64_t kInputElements = static_cast<uint64_t>(kDim0) * kDim1 * kDim2 * kReduce * kDim4;
constexpr uint64_t kOutputElements = static_cast<uint64_t>(kDim0) * kDim1 * kDim2 * kDim4;

void InitAraInput(float *values, bool all_nan, std::vector<int64_t> &expected) {
  // Adjacent candidates along the reduction axis are kDim4 elements apart.
  for (uint64_t output_index = 0; output_index < kOutputElements; ++output_index) {
    const uint64_t base = (output_index / kDim4) * kReduce * kDim4 + output_index % kDim4;
    const uint32_t winner = (output_index * 13 + output_index / kDim4) % kReduce;
    for (uint32_t d3 = 0; d3 < kReduce; ++d3) {
      float current = d3 == winner || d3 == kReduce - 1 ? 100.0F : -static_cast<float>(d3);
      if (all_nan || (output_index % 7 == 0 && (d3 == winner || d3 == kReduce - 1))) {
        current = std::numeric_limits<float>::quiet_NaN();
      }
      values[base + d3 * kDim4] = current;
      const float best = values[base + expected[output_index] * kDim4];
      if (!std::isnan(best) && (std::isnan(current) || current > best)) {
        expected[output_index] = d3;
      }
    }
  }
}
#else
#ifdef ARGMAX_SINGLE_ROW
constexpr uint32_t kRows = 1;
#else
constexpr uint32_t kRows = 8;
#endif
constexpr uint32_t kColumns = 4096;
constexpr uint64_t kInputElements = kRows * kColumns;
constexpr uint64_t kOutputElements = kRows;
#endif

void RunArgmax(bool all_nan) {
  AutofuseTilingData tiling{};
  uint64_t workspace_size = 0;
  uint32_t block_dim = 0;
#ifdef ARGMAX_ARA
  ASSERT_EQ(AutofuseTiling(&tiling, &workspace_size, &block_dim, 48, 192 * 1024), 0);
#elif defined(ARGMAX_SINGLE_ROW)
  ASSERT_EQ(AutofuseTiling(kColumns, &tiling, &workspace_size, &block_dim, 48, 192 * 1024), 0);
#else
  ASSERT_EQ(AutofuseTiling(kRows, kColumns, &tiling, &workspace_size, &block_dim, 48, 192 * 1024), 0);
#endif
  ASSERT_GT(block_dim, 1U);

  const auto free_gm = [](void *ptr) { AscendC::GmFree(ptr); };
  std::unique_ptr<void, decltype(free_gm)> input(AscendC::GmAlloc(kInputElements * sizeof(float)), free_gm);
  std::unique_ptr<void, decltype(free_gm)> output(AscendC::GmAlloc(kOutputElements * sizeof(int64_t)), free_gm);
  ASSERT_TRUE(input && output);
  std::unique_ptr<void, decltype(free_gm)> workspace(nullptr, free_gm);
#ifdef ARGMAX_ARA
  // Neither Common nor AllLoad needs an intermediate GM tensor for this shape.
  ASSERT_EQ(workspace_size, 0U);
#else
  // RCore passes partial reductions between phases. Poison unwritten data to detect incorrect Phase2 strides.
  ASSERT_GT(workspace_size, 0U);
  workspace.reset(AscendC::GmAlloc(workspace_size));
  ASSERT_NE(workspace, nullptr);
  std::fill_n(static_cast<uint8_t *>(workspace.get()), workspace_size, 0xFF);
#endif
  auto *indices = static_cast<int64_t *>(output.get());
  auto *values = static_cast<float *>(input.get());
#ifdef ARGMAX_ARA
  std::vector<int64_t> expected(kOutputElements, 0);
  InitAraInput(values, all_nan, expected);
#else
  std::vector<int64_t> expected(kOutputElements, all_nan ? 0 : kColumns - 1);
  for (uint32_t i = 0; i < kInputElements; ++i) {
    values[i] = all_nan ? std::numeric_limits<float>::quiet_NaN() : static_cast<float>(i % kColumns);
  }
#endif
  std::fill_n(indices, kOutputElements, -1);

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(argmax_store_test, block_dim, static_cast<uint8_t *>(input.get()), static_cast<uint8_t *>(output.get()),
              static_cast<uint8_t *>(workspace.get()), reinterpret_cast<uint8_t *>(&tiling));

  for (uint64_t i = 0; i < kOutputElements; ++i) {
    EXPECT_EQ(indices[i], expected[i]) << "output " << i;
  }
}
}  // namespace

#ifdef ARGMAX_ARA
TEST(E2EBackendArgmaxStoreCode, AllNan) {
#else
TEST(E2EBackendArgmaxStoreCode, AllNanRCore) {
#endif
  RunArgmax(true);
}

#ifdef ARGMAX_ARA
TEST(E2EBackendArgmaxStoreCode, Finite) {
#else
TEST(E2EBackendArgmaxStoreCode, FiniteRCore) {
#endif
  RunArgmax(false);
}
