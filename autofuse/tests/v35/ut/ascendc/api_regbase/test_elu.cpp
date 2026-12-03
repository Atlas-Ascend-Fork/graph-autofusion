/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <cmath>
#include <type_traits>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_api_utils.h"
#include "api_regbase/elu.h"

using namespace AscendC;

namespace af {
namespace {

// 有限值：覆盖 ±0、多项式/exp-1 分段阈值两侧、近零小量、较大负数
constexpr std::array<float, 24> ELU_INPUTS = {
    0.0f, -0.0f, 0.1f, -0.1f, 0.0999f, -0.0999f, 0.1001f, -0.1001f, 0.05f,  -0.05f,  0.5f, -0.5f,
    1.0f, -1.0f, 5.0f, -5.0f, 20.0f,   -20.0f,   1e-4f,   -1e-4f,   100.0f, -100.0f, 2.5f, -2.5f,
};
// 特殊值：NaN / ±Inf，仅 float/half 使用（bf16 的 Reg::Cast f32->bf16 在仿真器上会饱和 inf/nan，
// 与 Sigmoid 仅保留 Special_Float 用例的处理一致；图路径下 bf16 也会先转 f32 再进入 EluExtend）
constexpr std::array<float, 5> ELU_SPECIAL_INPUTS = {INFINITY, -INFINITY, NAN, NAN, 1.0f};

struct EluAttr {
  float alpha;
  float scale;
  float input_scale;
};

template <typename T>
struct EluExtendInputParam {
  T *dst{};
  T *src{};
  T *expect{};
  uint32_t size{};
  EluAttr attr{};
};

template <typename T>
constexpr double GetTolerance() {
  if constexpr (std::is_same_v<T, float>) {
    return 1e-5;
  } else if constexpr (std::is_same_v<T, half>) {
    return 1e-3;
  } else {
    return 1e-2;
  }
}

template <typename T>
bool IsClose(T actual, T expect) {
  const double actualValue = static_cast<double>(actual);
  const double expectValue = static_cast<double>(expect);
  if (std::isnan(expectValue)) {
    return std::isnan(actualValue);
  }
  if (std::isinf(expectValue)) {
    return std::isinf(actualValue) && std::signbit(actualValue) == std::signbit(expectValue);
  }
  if (expectValue == 0.0) {
    return actualValue == 0.0 && std::signbit(actualValue) == std::signbit(expectValue);
  }
  const double tolerance = GetTolerance<T>();
  return std::abs(actualValue - expectValue) <= tolerance + tolerance * std::abs(expectValue);
}

template <typename T>
void InvokeEluExtend(EluExtendInputParam<T> &param) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> srcBuf, dstBuf;
  pipe.InitBuffer(srcBuf, sizeof(T) * param.size);
  pipe.InitBuffer(dstBuf, sizeof(T) * AlignUp(param.size, ONE_BLK_SIZE / sizeof(T)));

  LocalTensor<T> src = srcBuf.Get<T>();
  LocalTensor<T> dst = dstBuf.Get<T>();
  GmToUb(src, param.src, param.size);
  EluExtend(dst, src, param.attr.alpha, param.attr.scale, param.attr.input_scale, param.size);
  UbToGm(param.dst, dst, param.size);
}

// 独立 oracle：y = scale * (x > 0 ? x : alpha * expm1(input_scale * x))，double 域计算后舍入到 T
template <typename T>
T EluReference(T x, const EluAttr &attr) {
  const double xd = static_cast<double>(static_cast<float>(x));
  const double value =
      xd > 0.0 ? xd : static_cast<double>(attr.alpha) * std::expm1(static_cast<double>(attr.input_scale) * xd);
  return static_cast<T>(static_cast<double>(attr.scale) * value);
}

template <typename T, size_t N>
void CreateEluInput(EluExtendInputParam<T> &param, const std::array<float, N> &inputs) {
  param.dst = static_cast<T *>(GmAlloc(sizeof(T) * param.size));
  param.src = static_cast<T *>(GmAlloc(sizeof(T) * param.size));
  param.expect = static_cast<T *>(GmAlloc(sizeof(T) * param.size));
  for (uint32_t i = 0; i < param.size; ++i) {
    param.src[i] = static_cast<T>(inputs[i % inputs.size()]);
    param.expect[i] = EluReference<T>(param.src[i], param.attr);
  }
}

template <typename T>
void FreeEluInput(EluExtendInputParam<T> &param) {
  GmFree(param.dst);
  GmFree(param.src);
  GmFree(param.expect);
}

template <typename T, size_t N>
void RunEluExtendTest(EluAttr attr, uint32_t size, const std::array<float, N> &inputs) {
  EluExtendInputParam<T> param{};
  param.size = size;
  param.attr = attr;
  CreateEluInput(param, inputs);

  auto kernel = [&param] { InvokeEluExtend(param); };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);

  uint32_t mismatchCount = 0;
  for (uint32_t i = 0; i < param.size; ++i) {
    if (!IsClose(param.dst[i], param.expect[i])) {
      ++mismatchCount;
      printf("diff at index %u: src=%f, actual=%f, expect=%f\n", i, static_cast<float>(param.src[i]),
             static_cast<float>(param.dst[i]), static_cast<float>(param.expect[i]));
    }
  }
  EXPECT_EQ(mismatchCount, 0U) << " of " << size;
  FreeEluInput(param);
}

template <typename T>
void RunEluExtendSizes(EluAttr attr) {
  RunEluExtendTest<T>(attr, (ONE_BLK_SIZE - sizeof(T)) / sizeof(T), ELU_INPUTS);
  RunEluExtendTest<T>(attr, ONE_REPEAT_BYTE_SIZE / sizeof(T), ELU_INPUTS);
  RunEluExtendTest<T>(attr, (ONE_REPEAT_BYTE_SIZE + ONE_BLK_SIZE - sizeof(T)) / sizeof(T), ELU_INPUTS);
  RunEluExtendTest<T>(attr, (MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / 2 / sizeof(T), ELU_INPUTS);
}

}  // namespace

class TestApiEluExtendUT : public testing::Test {};

TEST_F(TestApiEluExtendUT, EluExtend_Float_DefaultAttr_Success) {
  RunEluExtendSizes<float>({1.0f, 1.0f, 1.0f});
}

TEST_F(TestApiEluExtendUT, EluExtend_Half_DefaultAttr_Success) {
  RunEluExtendSizes<half>({1.0f, 1.0f, 1.0f});
}

TEST_F(TestApiEluExtendUT, EluExtend_Bfloat16_DefaultAttr_Success) {
  RunEluExtendSizes<bfloat16_t>({1.0f, 1.0f, 1.0f});
}

TEST_F(TestApiEluExtendUT, EluExtend_Float_NonTrivialAttr_Success) {
  RunEluExtendSizes<float>({0.5f, 1.5f, 2.0f});
}

TEST_F(TestApiEluExtendUT, EluExtend_Half_NonTrivialAttr_Success) {
  RunEluExtendSizes<half>({0.5f, 1.5f, 2.0f});
}

TEST_F(TestApiEluExtendUT, EluExtend_Bfloat16_NonTrivialAttr_Success) {
  RunEluExtendSizes<bfloat16_t>({0.5f, 1.5f, 2.0f});
}

TEST_F(TestApiEluExtendUT, EluExtend_Float_Special_Success) {
  RunEluExtendTest<float>({1.0f, 1.0f, 1.0f}, ONE_REPEAT_BYTE_SIZE / sizeof(float), ELU_SPECIAL_INPUTS);
}

TEST_F(TestApiEluExtendUT, EluExtend_Half_Special_Success) {
  RunEluExtendTest<half>({1.0f, 1.0f, 1.0f}, ONE_REPEAT_BYTE_SIZE / sizeof(half), ELU_SPECIAL_INPUTS);
}

}  // namespace af
