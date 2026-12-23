/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <random>
#include <algorithm>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "test_api_utils.h"
#include "api_regbase/cast.h"

using namespace AscendC;

template <typename InT, typename OutT, uint8_t dim>
struct TensorCastInputParam {
  OutT *y{};
  OutT *exp{};
  InT *src0{};
  uint32_t output_dims[2];
  uint32_t output_stride[2];
  uint32_t input_stride[2];
  uint32_t size{0};
};

class TestApiCast : public testing::Test {
 protected:
  template <typename InT, typename OutT, uint8_t dim>
  static void InvokeKernelWithTwoTensorInput(TensorCastInputParam<InT, OutT, dim> &param) {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> x1buf, ybuf;
    tpipe.InitBuffer(x1buf, sizeof(InT) * param.size);
    tpipe.InitBuffer(ybuf, sizeof(OutT) * param.size);
    LocalTensor<InT> l_x1 = x1buf.Get<InT>();
    LocalTensor<OutT> l_y = ybuf.Get<OutT>();

    GmToUb(l_x1, param.src0, param.size);
    CastExtend<InT, OutT, dim>(l_y, l_x1, param.output_dims, param.output_stride, param.input_stride);
    UbToGm(param.y, l_y, param.size);
  }

  template <typename InT, typename OutT, uint8_t dim>
  static void CreateTensorInput(TensorCastInputParam<InT, OutT, dim> &param) {
    // 构造测试输入和预期结果
    param.y = static_cast<OutT *>(AscendC::GmAlloc(sizeof(OutT) * param.size));
    param.exp = static_cast<OutT *>(AscendC::GmAlloc(sizeof(OutT) * param.size));
    param.src0 = static_cast<InT *>(AscendC::GmAlloc(sizeof(InT) * param.size));
    int input_range = 10;

    std::mt19937 eng(1);
    std::uniform_int_distribution distr(0, input_range);  // Define the range

    for (int i = 0; i < param.size; i++) {
      InT input = distr(eng);
      param.src0[i] = input;
      param.exp[i] = static_cast<OutT>(param.src0[i]);
    }
  }

  template <typename InT, typename OutT, uint8_t dim>
  static uint32_t Valid(OutT *y, OutT *exp, size_t comp_size, const uint32_t (&output_dims)[dim]) {
    uint32_t diff_count = 0;
    printf("dim1 = %d, dim2 = %d\n", output_dims[0], output_dims[1]);
    for (uint32_t i = 0; i < output_dims[0]; i++) {
      for (uint32_t j = 0; j < output_dims[1]; j++) {
        if (y[i * output_dims[1] + j] != exp[i * output_dims[1] + j]) {
          diff_count++;
        }
      }
    }
    return diff_count;
  }

  template <typename InT, typename OutT, uint8_t dim>
  static void CastTest(const uint32_t (&output_dims)[dim], const uint32_t (&output_stride)[dim],
                       const uint32_t (&input_stride)[dim]) {
    TensorCastInputParam<InT, OutT, dim> param{};
    static_assert(dim == 2, "dim must be 2, if dim < 2, set stride as {0, 1}");
    param.size = output_dims[0] * output_dims[1];
    for (int i = 0; i < 2; ++i) {
      param.output_dims[i] = output_dims[i];
    }
    CreateTensorInput(param);

    // 构造Api调用函数
    auto kernel = [&param] { InvokeKernelWithTwoTensorInput(param); };

    // 调用kernel
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    // 验证结果
    uint32_t diff_count = Valid<InT, OutT, dim>(param.y, param.exp, param.size, output_dims);
    EXPECT_EQ(diff_count, 0);
    AscendC::GmFree(param.y);
    AscendC::GmFree(param.exp);
    AscendC::GmFree(param.src0);
  }

  // 使用自定义输入值，覆盖随机小值无法触发的位宽错配场景（高位非零、低位为零被判成0）
  template <typename InT, typename OutT, uint8_t dim>
  static void CastTestWithValues(const InT *values, uint32_t value_count, const uint32_t (&output_dims)[dim],
                                 const uint32_t (&output_stride)[dim], const uint32_t (&input_stride)[dim]) {
    TensorCastInputParam<InT, OutT, dim> param{};
    static_assert(dim == 2, "dim must be 2, if dim < 2, set stride as {0, 1}");
    param.size = value_count;
    for (int i = 0; i < 2; ++i) {
      param.output_dims[i] = output_dims[i];
      param.output_stride[i] = output_stride[i];
      param.input_stride[i] = input_stride[i];
    }

    param.y = static_cast<OutT *>(AscendC::GmAlloc(sizeof(OutT) * param.size));
    param.exp = static_cast<OutT *>(AscendC::GmAlloc(sizeof(OutT) * param.size));
    param.src0 = static_cast<InT *>(AscendC::GmAlloc(sizeof(InT) * param.size));
    for (uint32_t i = 0; i < param.size; i++) {
      param.src0[i] = values[i];
      param.exp[i] = static_cast<OutT>(param.src0[i]);
    }

    // 构造Api调用函数
    auto kernel = [&param] { InvokeKernelWithTwoTensorInput(param); };

    // 调用kernel
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    // 验证结果
    uint32_t diff_count = Valid<InT, OutT, dim>(param.y, param.exp, param.size, output_dims);
    EXPECT_EQ(diff_count, 0);
    AscendC::GmFree(param.y);
    AscendC::GmFree(param.exp);
    AscendC::GmFree(param.src0);
  }

  // 期望值显式传入：超范围浮点、NaN、±inf 在 x86 上是 UB，static_cast 生成的期望与设备行为不一致
  template <typename InT, typename OutT, uint8_t dim>
  static void CastTestWithExpected(const InT *values, const OutT *expected, uint32_t value_count,
                                   const uint32_t (&output_dims)[dim], const uint32_t (&output_stride)[dim],
                                   const uint32_t (&input_stride)[dim]) {
    TensorCastInputParam<InT, OutT, dim> param{};
    static_assert(dim == 2, "dim must be 2, if dim < 2, set stride as {0, 1}");
    param.size = value_count;
    for (int i = 0; i < 2; ++i) {
      param.output_dims[i] = output_dims[i];
      param.output_stride[i] = output_stride[i];
      param.input_stride[i] = input_stride[i];
    }

    param.y = static_cast<OutT *>(AscendC::GmAlloc(sizeof(OutT) * param.size));
    param.exp = static_cast<OutT *>(AscendC::GmAlloc(sizeof(OutT) * param.size));
    param.src0 = static_cast<InT *>(AscendC::GmAlloc(sizeof(InT) * param.size));
    for (uint32_t i = 0; i < param.size; i++) {
      param.src0[i] = values[i];
      param.exp[i] = expected[i];
    }

    // 构造Api调用函数
    auto kernel = [&param] { InvokeKernelWithTwoTensorInput(param); };

    // 调用kernel
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    // 验证结果
    uint32_t diff_count = Valid<InT, OutT, dim>(param.y, param.exp, param.size, output_dims);
    EXPECT_EQ(diff_count, 0);
    AscendC::GmFree(param.y);
    AscendC::GmFree(param.exp);
    AscendC::GmFree(param.src0);
  }
};

TEST_F(TestApiCast, CastLayoutShortRows) {
  const auto contiguous = GetCastLayout<2>({65535, 2}, {2, 1}, {2, 1});
  EXPECT_EQ(contiguous.count, 131070U);
  EXPECT_EQ(contiguous.loopNum, 1U);
  for (const auto &layout :
       {GetCastLayout<2>({65535, 2}, {16, 1}, {16, 1}), GetCastLayout<2>({65535, 2}, {2, 1}, {16, 1}),
        GetCastLayout<2>({65535, 2}, {16, 1}, {2, 1})}) {
    EXPECT_EQ(layout.count, 2U);
    EXPECT_EQ(layout.loopNum, 65535U);
  }
}

template <typename InT, typename OutT>
static void CheckCastRowGaps(uint32_t rows, uint32_t columns, uint32_t inputStride, uint32_t outputStride) {
  ASSERT_NE(outputStride, 0U);
  const uint32_t size = (rows + 1) * outputStride;
  auto *source = static_cast<InT *>(GmAlloc(rows * inputStride * sizeof(InT)));
  auto *result = static_cast<OutT *>(GmAlloc(size * sizeof(OutT)));
  for (uint32_t index = 0; index < rows * inputStride; ++index) {
    source[index] = static_cast<InT>(static_cast<float>(index % 1021) * 0.125f);
  }
  auto kernel = [=] {
    TPipe pipe;
    TBuf<TPosition::VECCALC> inputBuffer, outputBuffer;
    pipe.InitBuffer(inputBuffer, rows * inputStride * sizeof(InT));
    pipe.InitBuffer(outputBuffer, size * sizeof(OutT));
    auto input = inputBuffer.Get<InT>();
    auto output = outputBuffer.Get<OutT>();
    GmToUb(input, source, rows * inputStride);
    Duplicate(output, static_cast<OutT>(-1), size);
    CastExtend<InT, OutT, 2>(output, input, {rows, columns}, {outputStride, 1}, {inputStride, 1});
    UbToGm(result, output, size);
  };
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  for (uint32_t row = 0; row <= rows; ++row) {
    for (uint32_t column = 0; column < outputStride; ++column) {
      const uint32_t index = row * outputStride + column;
      const float expected =
          row < rows && column < columns ? static_cast<float>(source[row * inputStride + column]) : -1.0f;
      EXPECT_EQ(static_cast<float>(result[index]), expected) << index;
    }
  }
  GmFree(source);
  GmFree(result);
}

TEST_F(TestApiCast, CastPreservesRowGaps) {
  constexpr uint32_t lanes = GetVecLen() / sizeof(float);
  CheckCastRowGaps<half, float>(3, 2, 16, 16);
  CheckCastRowGaps<half, float>(lanes, 3, 16, 16);
  CheckCastRowGaps<float, half>(lanes + 1, 2, 8, 16);
  CheckCastRowGaps<half, float>(lanes, 3, 16, 8);
  CheckCastRowGaps<float, half>(2 * lanes - 1, 5, 16, 32);
  CheckCastRowGaps<half, float>(lanes + 1, 1, 32, 16);
  CheckCastRowGaps<half, float>(2 * lanes - 1, lanes / 8, 16, 8);
}

TEST_F(TestApiCast, CastInplaceNarrowStridedRows) {
  constexpr uint32_t rows = 4;
  constexpr uint32_t width = GetVecLen() / sizeof(float) + 1;
  constexpr uint32_t inputStride = width + 7;
  constexpr uint32_t outputStride = width + 15;
  auto *source = static_cast<float *>(GmAlloc(rows * inputStride * sizeof(float)));
  auto *result = static_cast<half *>(GmAlloc(rows * outputStride * sizeof(half)));
  for (uint32_t index = 0; index < rows * inputStride; ++index) {
    source[index] = static_cast<float>(index + 1);
  }
  auto kernel = [=] {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, rows * inputStride * sizeof(float));
    auto input = buffer.Get<float>();
    auto output = buffer.Get<half>();
    GmToUb(input, source, rows * inputStride);
    CastExtend<float, half, 2>(output, input, {rows, width}, {outputStride, 1}, {inputStride, 1});
    UbToGm(result, output, rows * outputStride);
  };
  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t column = 0; column < width; ++column) {
      EXPECT_EQ(static_cast<float>(result[row * outputStride + column]), source[row * inputStride + column]);
    }
  }
  GmFree(source);
  GmFree(result);
}

TEST_F(TestApiCast, CastStridedRows) {
  constexpr uint32_t width = GetVecLen() / sizeof(float);
  for (const auto &layout : {CastLayout{2, 127, 16, 16}, CastLayout{2, 127, 8, 16}, CastLayout{1, 128, 8, 16},
                             CastLayout{width, 4, width, width + 16}, CastLayout{width + 1, 4, width + 8, width + 16},
                             CastLayout{2 * width, 4, 2 * width, 2 * width + 16},
                             CastLayout{2 * width + 3, 3, 2 * width + 8, 2 * width + 16},
                             CastLayout{3 * width + 1, 2, 3 * width + 8, 3 * width + 16}}) {
    TensorCastInputParam<half, float, 2> param{};
    param.size = layout.loopNum * std::max(layout.inputStride, layout.outputStride);
    param.output_dims[0] = layout.loopNum;
    param.output_dims[1] = layout.count;
    param.input_stride[0] = layout.inputStride;
    param.output_stride[0] = layout.outputStride;
    param.input_stride[1] = param.output_stride[1] = 1;
    CreateTensorInput(param);
    auto kernel = [&param] { InvokeKernelWithTwoTensorInput(param); };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);
    for (uint32_t row = 0; row < layout.loopNum; ++row) {
      for (uint32_t column = 0; column < layout.count; ++column) {
        EXPECT_EQ(param.y[row * layout.outputStride + column], param.exp[row * layout.inputStride + column]);
      }
    }
    AscendC::GmFree(param.y);
    AscendC::GmFree(param.exp);
    AscendC::GmFree(param.src0);
  }
}

TEST_F(TestApiCast, CastLayoutOneDimAndEmpty) {
  const auto oneDim = GetCastLayout<1>({65}, {1}, {1});
  EXPECT_EQ(oneDim.count, 65U);
  EXPECT_EQ(oneDim.loopNum, 1U);
  EXPECT_EQ(GetCastLayout<2>({0, 2}, {16, 1}, {2, 1}).loopNum, 0U);
  EXPECT_EQ(GetCastLayout<2>({4, 0}, {0, 1}, {0, 1}).count, 0U);
}

TEST_F(TestApiCast, CastContiguousShortRows) {
  int32_t signedValues[256];
  int64_t wideValues[256];
  for (int32_t index = 0; index < 256; ++index) {
    signedValues[index] = index - 128;
    wideValues[index] = index + 256;
  }
  for (uint32_t rows : {127U, 128U}) {
    CastTestWithValues<int32_t, float, 2>(signedValues, 256, {rows, 2}, {2, 1}, {2, 1});
    CastTestWithValues<int32_t, uint32_t, 2>(signedValues, 256, {rows, 2}, {2, 1}, {2, 1});
    CastTestWithValues<int64_t, uint8_t, 2>(wideValues, 256, {rows, 2}, {2, 1}, {2, 1});
  }
}

TEST_F(TestApiCast, Cast_Test_Float_Int32) {
  CastTest<float, int32_t, 2>({1, 32}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_BFloat16_Float) {
  CastTest<bfloat16_t, float, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_BFloat16) {
  CastTest<float, bfloat16_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int64_BFloat16) {
  CastTest<int64_t, bfloat16_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint8_Float16) {
  CastTest<uint8_t, half, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int8_Float) {
  CastTest<int8_t, float, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Int8) {
  CastTest<float, int8_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int8_Int16) {
  CastTest<int8_t, int16_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int16_Int8) {
  CastTest<int16_t, int8_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int16_Uint8) {
  CastTest<int16_t, uint8_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int16_Uint8_TruncValues) {
  const int16_t values[] = {-3, -1, 0, 127, 128, 255, 256, 10000};
  const uint8_t expected[] = {253, 255, 0, 127, 128, 255, 0, 16};
  constexpr uint32_t output_dims[] = {1, 8};
  constexpr uint32_t strides[] = {0, 1};
  CastTestWithExpected<int16_t, uint8_t, 2>(values, expected, 8, output_dims, strides, strides);
}

TEST_F(TestApiCast, Cast_Test_Int8_Bool) {
  CastTest<int8_t, bool, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int16_Bool) {
  CastTest<int16_t, bool, 2>({1, 128}, {0, 1}, {0, 1});
}

// int64转bool必须按8字节元素粒度判空：低位为零、高位非零的值若被按小位宽reinterpret会误判为0
TEST_F(TestApiCast, Cast_Test_Int64_Bool_HighBits) {
  const int64_t patterns[] = {0,
                              1,
                              -1,
                              static_cast<int64_t>(1) << 8,
                              static_cast<int64_t>(1) << 16,
                              static_cast<int64_t>(1) << 32,
                              static_cast<int64_t>(1) << 40,
                              static_cast<int64_t>(0x7FFFFFFFFFFFFFFFLL)};
  int64_t inputs[32];
  for (uint32_t i = 0; i < 32; i++) {
    inputs[i] = patterns[i % 8];
  }
  CastTestWithValues<int64_t, bool, 2>(inputs, 32U, {1, 32}, {0, 1}, {0, 1});
}

// int32转bool同理按4字节元素粒度判空
TEST_F(TestApiCast, Cast_Test_Int32_Bool_HighBits) {
  const int32_t patterns[] = {0, 1, -1, 1 << 8, 1 << 16, 1 << 24, 0x7FFFFFFF, -256};
  int32_t inputs[32];
  for (uint32_t i = 0; i < 32; i++) {
    inputs[i] = patterns[i % 8];
  }
  CastTestWithValues<int32_t, bool, 2>(inputs, 32U, {1, 32}, {0, 1}, {0, 1});
}

// count非寄存器容量整数倍，验证部分掩码下store只写出count个有效bool、垃圾lane不外泄
TEST_F(TestApiCast, Cast_Test_Int64_Bool_TailCount) {
  const int64_t patterns[] = {0,
                              1,
                              -1,
                              static_cast<int64_t>(1) << 8,
                              static_cast<int64_t>(1) << 16,
                              static_cast<int64_t>(1) << 32,
                              static_cast<int64_t>(1) << 40,
                              static_cast<int64_t>(0x7FFFFFFFFFFFFFFFLL)};
  int64_t inputs[30];
  for (uint32_t i = 0; i < 30; i++) {
    inputs[i] = patterns[i % 8];
  }
  CastTestWithValues<int64_t, bool, 2>(inputs, 30U, {1, 30}, {0, 1}, {0, 1});
}

// count跨多个repeat(每迭代32个int64)：store掩码若复用被UpdateMask递减过的计数器，会在若干迭代后归零导致后半段输出恒0
TEST_F(TestApiCast, Cast_Test_Int64_Bool_MultiRepeat) {
  const int64_t patterns[] = {0,
                              1,
                              -1,
                              static_cast<int64_t>(1) << 8,
                              static_cast<int64_t>(1) << 16,
                              static_cast<int64_t>(1) << 32,
                              static_cast<int64_t>(1) << 40,
                              static_cast<int64_t>(0x7FFFFFFFFFFFFFFFLL)};
  int64_t inputs[128];
  for (uint32_t i = 0; i < 128; i++) {
    inputs[i] = patterns[i % 8];
  }
  CastTestWithValues<int64_t, bool, 2>(inputs, 128U, {1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int8_Int32) {
  CastTest<int8_t, int32_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int16_Int32) {
  CastTest<int16_t, int32_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int8_Int64) {
  CastTest<int8_t, int64_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int16_Int64) {
  CastTest<int16_t, int64_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int8_Int64_SignExtend) {
  const int8_t patterns[] = {0, 1, -1, 127, -128, 100, -100, 42};
  int8_t inputs[64];
  for (uint32_t i = 0; i < 64; i++) {
    inputs[i] = patterns[i % 8];
  }
  CastTestWithValues<int8_t, int64_t, 2>(inputs, 64U, {1, 64}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint8_Bool) {
  CastTest<uint8_t, bool, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint16_Bool) {
  CastTest<uint16_t, bool, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint32_Bool) {
  CastTest<uint32_t, bool, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint64_Bool) {
  CastTest<uint64_t, bool, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint64_Bool_HighBits) {
  const uint64_t patterns[] = {0,
                               1,
                               0xFFFFFFFFFFFFFFFFull,
                               0x100ull,
                               0x100000000ull,
                               0xFFFFFFFF00000000ull,
                               0x1000000000000ull,
                               0x7FFFFFFFFFFFFFFFull};
  uint64_t inputs[32];
  for (uint32_t i = 0; i < 32; i++) {
    inputs[i] = patterns[i % 8];
  }
  CastTestWithValues<uint64_t, bool, 2>(inputs, 32U, {1, 32}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int32_Uint8) {
  CastTest<int32_t, uint8_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int32_Int8) {
  CastTest<int32_t, int8_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int64_Int16) {
  CastTest<int64_t, int16_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int64_Int8) {
  CastTest<int64_t, int8_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int32_Uint8_TruncValues) {
  const int32_t patterns[] = {0, 1, 300, -1, 44, 0x7FFFFFFF, -2147483648, 256};
  int32_t inputs[64];
  for (uint32_t i = 0; i < 64; i++) {
    inputs[i] = patterns[i % 8];
  }
  CastTestWithValues<int32_t, uint8_t, 2>(inputs, 64U, {1, 64}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Int64_Int16_TruncValues) {
  const int64_t patterns[] = {
      0,         1,   -1, 0x123456789ABCDEFLL, 0x7FFFFFFFFFFFFFFFLL, static_cast<int64_t>(0x8000000000000000ull),
      0x12345LL, -300};
  int64_t inputs[64];
  for (uint32_t i = 0; i < 64; i++) {
    inputs[i] = patterns[i % 8];
  }
  CastTestWithValues<int64_t, int16_t, 2>(inputs, 64U, {1, 64}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint16_Float) {
  CastTest<uint16_t, float, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint32_Float) {
  CastTest<uint32_t, float, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint64_Float) {
  CastTest<uint64_t, float, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Uint64_Float_Boundaries) {
  const uint64_t patterns[] = {
      0, 1, 1ull << 24, 1ull << 32, 1ull << 53, 1ull << 62, 0x7FFFFFFFFFFFFFFFull, 1ull << 63, 0xFFFFFFFFFFFFFFFFull};
  uint64_t inputs[64];
  for (uint32_t i = 0; i < 64; i++) {
    inputs[i] = patterns[i % 9];
  }
  CastTestWithValues<uint64_t, float, 2>(inputs, 64U, {1, 64}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Uint8) {
  CastTest<float, uint8_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Uint16) {
  CastTest<float, uint16_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Uint32) {
  CastTest<float, uint32_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Uint64) {
  CastTest<float, uint64_t, 2>({1, 128}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Uint8_ExtremeValues) {
  const float values[] = {0.0f, 0.5f, -0.5f, 1.5f, 254.7f, 255.7f, -1.0f, 1e10f};
  const uint8_t expected[] = {0, 0, 0, 1, 254, 255, 255, 255};
  CastTestWithExpected<float, uint8_t, 2>(values, expected, 8U, {1, 8}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Uint16_ExtremeValues) {
  const float values[] = {0.0f, 0.5f, -0.5f, 65534.9f, 65535.9f, -1.0f, 1e10f};
  const uint16_t expected[] = {0, 0, 0, 65534, 65535, 65535, 65535};
  CastTestWithExpected<float, uint16_t, 2>(values, expected, 7U, {1, 7}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Uint32_ExtremeValues) {
  const float values[] = {0.0f, 0.5f, -0.5f, 4294967040.0f, -1.0f, 1e10f, 2e19f, INFINITY, -INFINITY, NAN};
  const uint32_t expected[] = {0, 0, 0, 4294967040u, 0xFFFFFFFFu, 1410065408u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u};
  CastTestWithExpected<float, uint32_t, 2>(values, expected, 10U, {1, 10}, {0, 1}, {0, 1});
}

TEST_F(TestApiCast, Cast_Test_Float_Uint64_ExtremeValues) {
  const float values[] = {0.0f, 0.5f, -0.5f, -1.0f, 1e10f, 2e19f, INFINITY, -INFINITY, NAN};
  const uint64_t expected[] = {0,
                               0,
                               0,
                               0xFFFFFFFFFFFFFFFFull,
                               10000000000ull,
                               9223372036854775807ull,
                               9223372036854775807ull,
                               9223372036854775808ull,
                               0};
  CastTestWithExpected<float, uint64_t, 2>(values, expected, 9U, {1, 9}, {0, 1}, {0, 1});
}

// int64 -> float 应使用 CAST_RINT，与单算子及主机侧 static_cast<float> 的舍入结果保持一致。
TEST_F(TestApiCast, Cast_Test_Int64_Float_RoundToNearest) {
  const int64_t inputs[] = {
      0, 1, -1, 16777219, -16777219, 2056980606567505081LL, -2056980606567505081LL, 9007199254740993LL};
  CastTestWithValues<int64_t, float, 2>(inputs, 8U, {1, 8}, {0, 1}, {0, 1});
}
