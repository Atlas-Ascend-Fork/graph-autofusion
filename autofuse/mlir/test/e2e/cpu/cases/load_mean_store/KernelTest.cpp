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
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "autofuse_tiling_data.h"
#include "test/e2e/cpu/cases/load_mean_store/LoadMeanStoreCase.h"
#include "tikicpulib.h"

namespace {
using mlir::afir::load_mean_store::GetShapeConfig;
using mlir::afir::load_mean_store::kInputShapes;
using mlir::afir::load_mean_store::kOutputShapes;

// 参考值用 `double` 累加再除，与被测 kernel 的 f32 累加次序无关。两边都对的时候差的只是
// f32 的舍入；而本用例要区分的三类错（漏除、重复除、分母错）都是量级上的差别，不是
// 舍入量级的差别，所以这个容差既足够松、又足够区分。
//
// 为什么不用 `EXPECT_FLOAT_EQ`（和那边的求和用例一样）：求和那边输入取的是小整数，每个
// 部分和都在 f32 里精确可表示；均值多了一次除法，`1/37` 这类分母本身就不精确，再乘回去
// 必然与 `double` 参考差几个 ulp。写死 `FLOAT_EQ` 会在 R 不是 2 的幂的那几格假报。
constexpr double kRelativeTolerance = 1e-5;

void ExpectClose(float actual, double expected, const std::string &where) {
  const double tolerance = kRelativeTolerance * std::max(1.0, std::abs(expected));
  EXPECT_NEAR(static_cast<double>(actual), expected, tolerance) << where;
}

void InitializeInput(float *input0, uint32_t input_element_count, [[maybe_unused]] uint32_t reduced_length) {
  // 小整数让每个部分和在 f32 里精确可表示，于是误差全部来自那一次除法。
  // 取值跨正负，均值接近 0 而和不接近 0：漏除一次会让结果偏大 R 倍，重复除会让它塌向 0，
  // 两种都远在容差之外。
  for (uint32_t index = 0; index < input_element_count; ++index) {
    input0[index] = static_cast<float>(index % 7U) - 3.0F;
  }
#ifdef AF_MEAN_RCORE_TEST
  // Keep the mean away from zero so repeated normalization cannot hide inside
  // the absolute tolerance. A large final element detects a lost R tail.
  for (uint32_t index = 0; index < input_element_count; ++index) {
    input0[index] += 4.0F + static_cast<float>(index / reduced_length);
    if (index % reduced_length == reduced_length - 1U) {
      input0[index] += static_cast<float>(reduced_length) * 0.25F;
    }
  }
#endif
}

void CheckMean(const float *input0, const float *output, uint32_t input_element_count, uint32_t output_element_count,
               uint32_t rows, uint32_t columns, bool reduces_leading_axis) {
  ASSERT_EQ(rows * columns, input_element_count);

  // 分母恒为完整归约域的元素数：AR 下是列数、RA 下是行数。它与 tile 怎么切、切出几轮、
  // 尾块多长都无关——这正是本组用例要钉的东西。
  if (reduces_leading_axis) {
    // RA：`[R, A]`，沿列求均值。
    ASSERT_EQ(output_element_count, columns);
    for (uint32_t column = 0; column < columns; ++column) {
      double total = 0.0;
      for (uint32_t row = 0; row < rows; ++row) {
        total += static_cast<double>(input0[row * columns + column]);
      }
      ExpectClose(output[column], total / static_cast<double>(rows), "column=" + std::to_string(column));
    }
  } else {
    // AR：`[A, R]`，沿行求均值。
    ASSERT_EQ(output_element_count, rows);
    for (uint32_t row = 0; row < rows; ++row) {
      double total = 0.0;
      for (uint32_t column = 0; column < columns; ++column) {
        total += static_cast<double>(input0[row * columns + column]);
      }
      ExpectClose(output[row], total / static_cast<double>(columns), "row=" + std::to_string(row));
    }
  }
}
}  // namespace

extern "C" __global__ __aicore__ void AF_MLIR_E2E_CPU_KERNEL_SYMBOL(GM_ADDR input0, GM_ADDR output, GM_ADDR workspace,
                                                                    AutofuseTilingData tilingData);
extern "C" int64_t AutofuseE2eInitTiling(AutofuseTilingData *tiling, uint64_t *workspaceSize, uint32_t *blockDim);

TEST(MlirE2eCpu, LoadMeanStoreCalculatesCorrectResult) {
  const auto &input_config = GetShapeConfig(kInputShapes, 0);
  const uint32_t input_element_count = input_config.element_count;
  const uint32_t output_element_count = GetShapeConfig(kOutputShapes, 0).element_count;
  const std::vector<int64_t> input_shape(input_config.shape);
  const std::vector<int64_t> output_shape(GetShapeConfig(kOutputShapes, 0).shape);
  ASSERT_EQ(input_shape.size(), 2U) << "load_mean_store 只注册二维形状";
  const bool reduces_leading_axis = output_shape[0] == 1;

  const uint32_t rows = static_cast<uint32_t>(input_shape[0]);
  const uint32_t columns = static_cast<uint32_t>(input_shape[1]);

  const auto gm_free = [](void *ptr) { AscendC::GmFree(ptr); };
  const std::unique_ptr<float, decltype(gm_free)> input0(
      static_cast<float *>(AscendC::GmAlloc(input_element_count * sizeof(float))), gm_free);
  const std::unique_ptr<float, decltype(gm_free)> output(
      static_cast<float *>(AscendC::GmAlloc(output_element_count * sizeof(float))), gm_free);
  ASSERT_TRUE(input0 && output) << "input/output allocation failed";
  InitializeInput(input0.get(), input_element_count, columns);
  std::fill_n(output.get(), output_element_count, 0.0F);

  AutofuseTilingData tilingData{};
  uint64_t workspaceSize = 0;
  uint32_t blockDim = 0;
  ASSERT_EQ(AutofuseE2eInitTiling(&tilingData, &workspaceSize, &blockDim), 0) << "ATT tiling failed";
#if defined(AF_REDUCE_PARTITION) || defined(AF_MEAN_RCORE_TEST)
  ASSERT_GT(workspaceSize, 0U) << "partitioned reduction must use GM workspace";
#endif
#ifdef AF_MEAN_RCORE_TEST
  const auto &second = tilingData.graph0_result1_g1_tiling_data;
  ASSERT_GT(second.Rm_org_size, 1U) << "must execute a merge of multiple partials";
  ASSERT_EQ(second.A_org_size, output_element_count);
#endif
  std::unique_ptr<void, decltype(gm_free)> workspace(nullptr, gm_free);
  if (workspaceSize > 0U) {
    workspace.reset(AscendC::GmAlloc(workspaceSize));
    ASSERT_NE(workspace.get(), nullptr) << "workspace allocation failed";
  }

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(AF_MLIR_E2E_CPU_KERNEL_SYMBOL, blockDim, reinterpret_cast<uint8_t *>(input0.get()),
              reinterpret_cast<uint8_t *>(output.get()), reinterpret_cast<uint8_t *>(workspace.get()), tilingData);

  CheckMean(input0.get(), output.get(), input_element_count, output_element_count, rows, columns, reduces_leading_axis);
}
