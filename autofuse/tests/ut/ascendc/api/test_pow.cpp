/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * test_compare.cpp
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include "gtest/gtest.h"
#include "test_api_utils.h"
#include "tikicpulib.h"
#include "utils.h"
// 保持在utils.h之后
// 保持在duplicate.h之后
#include "pow.h"

using namespace AscendC;

namespace af {
template <typename T>
struct PowCase1InputParam {
  T *y{};
  T *exp{};
  T *src0{};
  T *src1{};
  uint32_t size{0};
  BinaryRepeatParams a;
};
template <typename T>
struct PowCase3InputParam {
  T *y{};
  T *exp{};
  T src0;
  T *src1{};
  uint32_t size{0};
  BinaryRepeatParams a;
};
template <typename T>
struct PowCase2InputParam {
  T *y{};
  T *exp{};
  T *src0{};
  T src1;
  uint32_t size{0};
  BinaryRepeatParams a;
};

class TestApiPowUT : public testing::Test {
 protected:
  // =======================================Case3========================================
  template <typename T>
  static uint32_t ValidCase3(PowCase3InputParam<T> &param) {
    uint32_t diff_count = 0;
    for (uint32_t i = 0; i < param.size; i++) {
      if (param.y[i] != param.exp[i]) {
        diff_count++;
      }
    }
    return diff_count;
  }

  template <typename T>
  static void CreateCase3Input(PowCase3InputParam<T> &param) {
    // 构造测试输入和预期结果
    param.y = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.exp = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.src1 = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));

    int input_range = 3;
    std::mt19937 eng(1);                                  // Seed the generator
    std::uniform_int_distribution distr(0, input_range);  // Define the range

    auto src0 = distr(eng);  // Use the secure random number generator
    param.src0 = src0;
    for (int i = 0; i < param.size; i++) {
      auto src1 = distr(eng);  // Use the secure random number generator
      param.src1[i] = src1;
      param.exp[i] = pow(src0, src1);
    }
  }

  template <typename T>
  static void InvoPowCase3Kernel(PowCase3InputParam<T> &param) {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> src2buf, ybuf, tmp;
    tpipe.InitBuffer(src2buf, sizeof(T) * param.size);
    tpipe.InitBuffer(ybuf, sizeof(T) * param.size);
    tpipe.InitBuffer(tmp, TMP_UB_SIZE);

    LocalTensor<T> l_src2 = src2buf.Get<T>();
    LocalTensor<T> l_y = ybuf.Get<T>();
    LocalTensor<uint8_t> l_tmp = tmp.Get<uint8_t>();

    GmToUb(l_src2, param.src1, param.size);
    Pow(l_y, param.src0, l_src2, l_tmp, param.size);
    UbToGm(param.y, l_y, param.size);
  }

  template <typename T>
  static void PowCase3Test(uint32_t size) {
    PowCase3InputParam<T> param{};
    param.size = size;

    CreateCase3Input(param);

    // 构造Api调用函数
    auto kernel = [&param] { InvoPowCase3Kernel(param); };

    // 调用kernel
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    // 验证结果
    uint32_t diff_count = ValidCase3(param);
    EXPECT_EQ(diff_count, 0);
    AscendC::GmFree(param.y);
    AscendC::GmFree(param.exp);
    AscendC::GmFree(param.src1);
  }
  // =======================================Case2========================================
  template <typename T>
  static uint32_t ValidCase2(PowCase2InputParam<T> &param) {
    uint32_t diff_count = 0;
    for (uint32_t i = 0; i < param.size; i++) {
      if (param.y[i] != param.exp[i]) {
        diff_count++;
      }
    }
    return diff_count;
  }

  template <typename T>
  static void CreateCase2Input(PowCase2InputParam<T> &param) {
    // 构造测试输入和预期结果
    param.y = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.exp = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.src0 = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));

    int input_range = 3;
    std::mt19937 eng(1);                                  // Seed the generator
    std::uniform_int_distribution distr(0, input_range);  // Define the range

    auto src1 = distr(eng);  // Use the secure random number generator
    param.src1 = src1;
    for (int i = 0; i < param.size; i++) {
      auto src0 = distr(eng);  // Use the secure random number generator
      param.src0[i] = src0;
      param.exp[i] = pow(src0, src1);
    }
  }

  template <typename T>
  static void InvoPowCase2Kernel(PowCase2InputParam<T> &param, bool compare_power = false) {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> src1buf, ybuf, tmp;
    tpipe.InitBuffer(src1buf, sizeof(T) * param.size);
    tpipe.InitBuffer(ybuf, sizeof(T) * param.size);
    tpipe.InitBuffer(tmp, TMP_UB_SIZE);

    LocalTensor<T> l_src1 = src1buf.Get<T>();
    LocalTensor<T> l_y = ybuf.Get<T>();
    LocalTensor<uint8_t> l_tmp = tmp.Get<uint8_t>();

    GmToUb(l_src1, param.src0, param.size);
    if (compare_power) {
      Power(l_y, l_src1, param.src1, l_tmp, param.size);
      UbToGm(param.exp, l_y, param.size);
    }
    Pow(l_y, l_src1, param.src1, l_tmp, param.size);
    UbToGm(param.y, l_y, param.size);
  }

  template <typename T>
  static void PowCase2Test(uint32_t size) {
    PowCase2InputParam<T> param{};
    param.size = size;

    CreateCase2Input(param);

    // 构造Api调用函数
    auto kernel = [&param] { InvoPowCase2Kernel(param); };

    // 调用kernel
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    // 验证结果
    uint32_t diff_count = ValidCase2(param);
    EXPECT_EQ(diff_count, 0);
    AscendC::GmFree(param.y);
    AscendC::GmFree(param.exp);
    AscendC::GmFree(param.src0);
  }
  // =======================================Case1========================================
  template <typename T>
  static uint32_t ValidCase1(PowCase1InputParam<T> &param) {
    uint32_t diff_count = 0;
    for (uint32_t i = 0; i < param.size; i++) {
      if (param.y[i] != param.exp[i]) {
        diff_count++;
      }
    }
    return diff_count;
  }

  template <typename T>
  static void CreateCase1Input(PowCase1InputParam<T> &param) {
    // 构造测试输入和预期结果
    param.y = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.exp = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.src0 = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));
    param.src1 = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * param.size));

    int input_range = 3;
    std::mt19937 eng(1);                                  // Seed the generator
    std::uniform_int_distribution distr(0, input_range);  // Define the range

    for (int i = 0; i < param.size; i++) {
      auto src1 = distr(eng);  // Use the secure random number generator
      auto src2 = distr(eng);  // Use the secure random number generator
      param.src0[i] = src1;
      param.src1[i] = src2;
      param.exp[i] = pow(src1, src2);
    }
  }

  template <typename T>
  static void InvoPowCase1Kernel(PowCase1InputParam<T> &param) {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> src1buf, src2buf, ybuf, tmp;
    tpipe.InitBuffer(src1buf, sizeof(T) * param.size);
    tpipe.InitBuffer(src2buf, sizeof(T) * param.size);
    tpipe.InitBuffer(ybuf, sizeof(T) * param.size);
    tpipe.InitBuffer(tmp, TMP_UB_SIZE);

    LocalTensor<T> l_src1 = src1buf.Get<T>();
    LocalTensor<T> l_src2 = src2buf.Get<T>();
    LocalTensor<T> l_y = ybuf.Get<T>();
    LocalTensor<uint8_t> l_tmp = tmp.Get<uint8_t>();

    GmToUb(l_src1, param.src0, param.size);
    GmToUb(l_src2, param.src1, param.size);
    Pow(l_y, l_src1, l_src2, l_tmp, param.size);
    UbToGm(param.y, l_y, param.size);
  }

  template <typename T>
  static void PowCase1Test(uint32_t size) {
    PowCase1InputParam<T> param{};
    param.size = size;

    CreateCase1Input(param);

    // 构造Api调用函数
    auto kernel = [&param] { InvoPowCase1Kernel(param); };

    // 调用kernel
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    // 验证结果
    uint32_t diff_count = ValidCase1(param);
    EXPECT_EQ(diff_count, 0);
    AscendC::GmFree(param.y);
    AscendC::GmFree(param.exp);
    AscendC::GmFree(param.src0);
    AscendC::GmFree(param.src1);
  }
};

TEST_F(TestApiPowUT, PowNanOnlyInLastLane) {
  PowCase2InputParam<float> param{};
  param.size = 2056U;
  param.src1 = 5.0f;
  param.src0 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * param.size));
  param.y = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * param.size));
  std::fill_n(param.src0, param.size, 2.0f);
  for (bool has_nan : {false, true}) {
    if (has_nan) {
      param.src0[param.size - 1] = std::numeric_limits<float>::quiet_NaN();
    }
    auto kernel = [&param] { InvoPowCase2Kernel(param); };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);
    for (uint32_t i = 0; i < param.size - 1; ++i) {
      EXPECT_FLOAT_EQ(param.y[i], 32.0f);
    }
    if (has_nan) {
      EXPECT_TRUE(std::isnan(param.y[param.size - 1]));
    } else {
      EXPECT_FLOAT_EQ(param.y[param.size - 1], 32.0f);
    }
  }
  AscendC::GmFree(param.src0);
  AscendC::GmFree(param.y);
}

TEST_F(TestApiPowUT, PowScalarExponent) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float bases[] = {nan, -2.0f, 0.0f, -nan, 3.0f, 1.0f, -0.0f, inf, -inf, 10.0f};
  PowCase2InputParam<float> param{};
  param.size = 2056U;
  param.src0 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * param.size));
  param.exp = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * param.size));
  param.y = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * param.size));
  for (uint32_t i = 0; i < param.size; ++i) {
    param.src0[i] = bases[i % std::size(bases)];
  }
  for (float exponent : {0.0f, -0.0f, 5.0f, -3.0f, 0.5f, 1e-9f, std::numeric_limits<float>::denorm_min(),
                         std::numeric_limits<float>::max(), inf, -inf, nan}) {
    param.src1 = exponent;
    auto kernel = [&param] { InvoPowCase2Kernel(param, true); };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);
    for (uint32_t i = 0; i < param.size; ++i) {
      const float x = param.src0[i];
      if (std::isnan(x) || (std::isnan(exponent) && x != 1.0f) ||
          (x < 0 && std::isfinite(x) && std::isfinite(exponent) && std::trunc(exponent) != exponent)) {
        if (exponent == 0.0f) {
          EXPECT_EQ(param.y[i], 1.0f);
        } else {
          EXPECT_TRUE(std::isnan(param.y[i])) << "exponent=" << exponent << ", index=" << i;
        }
      } else {
        EXPECT_EQ(std::memcmp(param.y + i, param.exp + i, sizeof(float)), 0) << "x=" << x << ", y=" << exponent;
      }
    }
  }
  AscendC::GmFree(param.exp);
  AscendC::GmFree(param.y);
  AscendC::GmFree(param.src0);
}

TEST_F(TestApiPowUT, PowNanBaseTensorExponent) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float exponents[] = {0.0f,  -0.0f, 5.0f, -2.0f, 0.5f,
                             1e-9f, inf,   -inf, nan,   std::numeric_limits<float>::denorm_min()};
  PowCase1InputParam<float> p{};
  p.size = 2056U;
  p.src0 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * p.size));
  p.src1 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * p.size));
  p.y = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * p.size));
  for (uint32_t i = 0; i < p.size; ++i) {
    p.src0[i] = nan;
    p.src1[i] = exponents[i % std::size(exponents)];
  }
  for (bool scalar : {false, true}) {
    PowCase3InputParam<float> q{};
    q.size = p.size;
    q.y = p.y;
    q.src0 = nan;
    q.src1 = p.src1;
    auto kernel = [&] {
      if (scalar) {
        InvoPowCase3Kernel(q);
      } else {
        InvoPowCase1Kernel(p);
      }
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);
    for (uint32_t i = 0; i < p.size; ++i) {
      if (p.src1[i] == 0.0f) {
        EXPECT_EQ(p.y[i], 1.0f);
      } else {
        EXPECT_TRUE(std::isnan(p.y[i])) << "scalar=" << scalar << ", exponent=" << p.src1[i];
      }
    }
  }
  AscendC::GmFree(p.src0);
  AscendC::GmFree(p.src1);
  AscendC::GmFree(p.y);
}

TEST_F(TestApiPowUT, PowMixedSpecialValues) {
  constexpr uint32_t size = 144U;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float bases[] = {nan, nan, -2, -2, 1, 2, 0, -2, -2, -2, -inf, inf};
  const float exponents[] = {-0.0f, 5, 1e-9f, -1.5f, nan, nan, nan, nan, 3, inf, nan, nan};
  const float expected[] = {1, nan, nan, nan, 1, nan, nan, nan, -8, inf, nan, nan};
  PowCase1InputParam<float> p{};
  p.size = size;
  p.src0 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size));
  p.src1 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size));
  p.y = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size));
  for (uint32_t i = 0; i < size; ++i) {
    p.src0[i] = bases[i % std::size(bases)];
    p.src1[i] = exponents[i % std::size(exponents)];
  }
  auto kernel = [&] { InvoPowCase1Kernel(p); };
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  for (uint32_t i = 0; i < size; ++i) {
    const float value = expected[i % std::size(expected)];
    if (std::isnan(value)) {
      EXPECT_TRUE(std::isnan(p.y[i])) << i;
    } else {
      EXPECT_FLOAT_EQ(p.y[i], value) << i;
    }
  }
  AscendC::GmFree(p.src0);
  AscendC::GmFree(p.src1);
  AscendC::GmFree(p.y);
}

TEST_F(TestApiPowUT, PowHalfSpecialValues) {
  constexpr uint32_t size = 144U;
  auto out = static_cast<uint16_t *>(AscendC::GmAlloc(sizeof(uint16_t) * size));
  for (int mode = 0; mode < 4; ++mode) {
    auto kernel = [=] {
      TPipe pipe;
      TBuf<TPosition::VECCALC> input, exponent, output, tmp;
      pipe.InitBuffer(input, size * sizeof(half));
      pipe.InitBuffer(exponent, size * sizeof(half));
      pipe.InitBuffer(output, size * sizeof(half));
      pipe.InitBuffer(tmp, 1408U);
      auto x = input.Get<half>();
      auto y = exponent.Get<half>();
      auto dst = output.Get<half>();
      auto scratch = tmp.Get<uint8_t>();
      for (uint32_t i = 0; i < size; ++i) {
        x.SetValue(i, static_cast<half>(i % 3 == 0 ? 1 : -2));
        y.ReinterpretCast<uint16_t>().SetValue(i, i % 3 == 1 ? 0x3800 : 0x7e00);  // 0.5 or NaN
      }
      const half nan = y.GetValue(0);
      if (mode == 0) {
        Pow(dst, x, y, scratch, size);
      } else if (mode == 1) {
        Pow(dst, x, nan, scratch, size);
      } else if (mode == 2) {
        Pow(dst, static_cast<half>(-2), y, scratch, size);
      } else {
        Pow(dst, static_cast<half>(-2), nan, scratch, size);
      }
      auto raw = dst.ReinterpretCast<uint16_t>();
      UbToGm(out, raw, size);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);
    for (uint32_t i = 0; i < size; ++i) {
      if (mode < 2 && i % 3 == 0) {
        EXPECT_EQ(out[i], 0x3c00U);
      } else {
        EXPECT_GT(out[i] & 0x7fffU, 0x7c00U) << "mode=" << mode << ", i=" << i;
      }
    }
  }
  AscendC::GmFree(out);
}

TEST_F(TestApiPowUT, PowHalfNanBase) {
  constexpr uint32_t size = 80U;
  auto out = static_cast<uint16_t *>(AscendC::GmAlloc(sizeof(uint16_t) * size));
  for (int mode = 0; mode < 4; ++mode) {
    auto kernel = [=] {
      TPipe pipe;
      TBuf<TPosition::VECCALC> input, exponent, output, tmp;
      pipe.InitBuffer(input, size * sizeof(half));
      pipe.InitBuffer(exponent, size * sizeof(half));
      pipe.InitBuffer(output, size * sizeof(half));
      pipe.InitBuffer(tmp, TMP_UB_SIZE);
      auto x = input.Get<half>();
      auto y = exponent.Get<half>();
      auto dst = output.Get<half>();
      auto scratch = tmp.Get<uint8_t>();
      const uint16_t bits[] = {0, 0x8000, 0x4500, 0x7c00, 0x7e00, 1};
      for (uint32_t i = 0; i < size; ++i) {
        x.ReinterpretCast<uint16_t>().SetValue(i, 0x7e00);
        y.ReinterpretCast<uint16_t>().SetValue(i, bits[i % std::size(bits)]);
      }
      const half nan = x.GetValue(0);
      const half five = static_cast<half>(5);
      if (mode == 0) {
        Pow(dst, x, y, scratch, size);
      } else if (mode == 1) {
        Pow(dst, x, five, scratch, size);
      } else if (mode == 2) {
        Pow(dst, nan, y, scratch, size);
      } else {
        Pow(dst, nan, five, scratch, size);
      }
      auto raw = dst.ReinterpretCast<uint16_t>();
      UbToGm(out, raw, size);
    };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);
    for (uint32_t i = 0; i < size; ++i) {
      if (mode % 2 == 0 && i % 6 < 2) {
        EXPECT_EQ(out[i], 0x3c00U);
      } else {
        EXPECT_GT(out[i] & 0x7fffU, 0x7c00U) << "mode=" << mode << ", i=" << i;
      }
    }
  }
  AscendC::GmFree(out);
}

TEST_F(TestApiPowUT, PowCase1) {
  PowCase1Test<int32_t>(64);
  PowCase1Test<int32_t>(72);
  PowCase1Test<int32_t>(256);
  PowCase1Test<int32_t>(264);
  PowCase1Test<int32_t>(2056);
}
TEST_F(TestApiPowUT, PowCase2) {
  PowCase1Test<int32_t>(64);
  PowCase1Test<int32_t>(72);
  PowCase1Test<int32_t>(256);
  PowCase1Test<int32_t>(264);
  PowCase1Test<int32_t>(2056);
}
TEST_F(TestApiPowUT, PowCase3) {
  PowCase1Test<int32_t>(64);
  PowCase1Test<int32_t>(72);
  PowCase1Test<int32_t>(256);
  PowCase1Test<int32_t>(264);
  PowCase1Test<int32_t>(2056);
}

}  // namespace af
