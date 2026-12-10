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
#include <limits>
#include "tikicpulib.h"
#include "test_api_utils.h"
#include "api_regbase/erfc.h"

namespace ge {
namespace {
void CheckErfcUlp(const float *inputs, const float *output, uint32_t count) {
  double maxUlp = 0.0;
  double sumSquares = 0.0;
  for (uint32_t index = 0; index < count; ++index) {
    if (index >= 3 && index <= 7) {
      continue;
    }
    double reference = std::erfc(static_cast<double>(inputs[index]));
    float rounded = static_cast<float>(reference);
    double spacing = std::nextafter(rounded, std::numeric_limits<float>::infinity()) - rounded;
    double error = std::abs(output[index] - reference) / spacing;
    maxUlp = std::max(maxUlp, error);
    sumSquares += error * error;
  }
  EXPECT_LE(maxUlp, 2.5);
  EXPECT_LE(std::sqrt(sumSquares / (count - 5)), 0.65);
}
}  // namespace

TEST(TestApiErfc, Fp32RandFuzz0452) {
  constexpr float input = 0x1.807922p-1f;
  constexpr uint32_t sampleCount = 4096;
  constexpr uint32_t count = sampleCount + 8;
  auto inputs = static_cast<float *>(AscendC::GmAlloc(count * sizeof(float)));
  auto output = static_cast<float *>(AscendC::GmAlloc(count * sizeof(float)));
  inputs[0] = input;
  inputs[1] = 3.66f;
  inputs[2] = -input;
  inputs[3] = -0.0f;
  inputs[4] = 0.0f;
  inputs[5] = std::numeric_limits<float>::infinity();
  inputs[6] = -inputs[5];
  inputs[7] = std::numeric_limits<float>::quiet_NaN();
  for (uint32_t index = 0; index < sampleCount; ++index) {
    inputs[index + 8] = 6.0f * index / sampleCount;
  }
  auto kernel = [inputs, output]() {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> srcBuf, dstBuf, tmpBuf;
    pipe.InitBuffer(srcBuf, count * sizeof(float));
    pipe.InitBuffer(dstBuf, count * sizeof(float));
    pipe.InitBuffer(tmpBuf, 7 * 256);
    auto src = srcBuf.Get<float>();
    auto dst = dstBuf.Get<float>();
    GmToUb(src, inputs, count);
    ErfcExtend(dst, src, tmpBuf.Get<uint8_t>(), count);
    UbToGm(output, dst, count);
  };
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  EXPECT_EQ(output[0], static_cast<float>(std::erfc(static_cast<double>(input))));
  EXPECT_EQ(output[0] * 0.9765344262f, 0.2814866304398f);
  EXPECT_EQ(output[3], 1.0f);
  EXPECT_EQ(output[4], 1.0f);
  EXPECT_EQ(output[5], 0.0f);
  EXPECT_EQ(output[6], 2.0f);
  EXPECT_TRUE(std::isnan(output[7]));
  CheckErfcUlp(inputs, output, count);
  AscendC::GmFree(inputs);
  AscendC::GmFree(output);
}
}  // namespace ge
