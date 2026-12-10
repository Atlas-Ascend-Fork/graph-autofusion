/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_ERFC_H__
#define __ASCENDC_API_REGBASE_ERFC_H__

using namespace AscendC;

namespace Erfc {

using FloatReg = Reg::RegTensor<float>;

constexpr Reg::CastTrait CAST_B16_TO_F32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::UNKNOWN};
constexpr Reg::CastTrait CAST_F32_TO_B16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

__simd_callee__ inline void ErfcPolyStep(FloatReg &result, FloatReg &arg, float coefficient, Reg::MaskReg &mask) {
  FloatReg addend;
  Reg::Duplicate(addend, coefficient, mask);
  Reg::FusedMulDstAdd(result, arg, addend, mask);
}

__simd_callee__ inline void ErfcComputeReg(FloatReg &result, FloatReg &src, Reg::MaskReg &mask) {
  FloatReg magnitude, numerator, denominator, mapped, poly, quotient, remainder, denominatorLow;
  FloatReg negSquare, residual, exponential, reflected;
  Reg::MaskReg select;
  Reg::Abs(magnitude, src, mask);
  Reg::Mins(magnitude, magnitude, 11.0f, mask);
  Reg::Adds(numerator, magnitude, -1.0f, mask);
  Reg::Adds(denominator, magnitude, 1.0f, mask);
  Reg::Div(mapped, numerator, denominator, mask);
  Reg::Duplicate(poly, 9.763298124e-05f, mask);
  ErfcPolyStep(poly, mapped, 0.000426247684f, mask);
  ErfcPolyStep(poly, mapped, 0.0005581626469f, mask);
  ErfcPolyStep(poly, mapped, -0.0003673546263f, mask);
  ErfcPolyStep(poly, mapped, -0.002328670493f, mask);
  ErfcPolyStep(poly, mapped, -0.00374869701f, mask);
  ErfcPolyStep(poly, mapped, -0.001234727093f, mask);
  ErfcPolyStep(poly, mapped, 0.009564645337f, mask);
  ErfcPolyStep(poly, mapped, 0.02539801212f, mask);
  ErfcPolyStep(poly, mapped, 0.01390699167f, mask);
  ErfcPolyStep(poly, mapped, -0.09555658547f, mask);
  ErfcPolyStep(poly, mapped, -0.2376808532f, mask);
  ErfcPolyStep(poly, mapped, -0.1448328462f, mask);
  Reg::Adds(quotient, poly, 1.0f, mask);
  Reg::Div(quotient, quotient, denominator, mask);
  Reg::Adds(denominatorLow, denominator, -1.0f, mask);
  Reg::Sub(denominatorLow, magnitude, denominatorLow, mask);
  Reg::Neg(numerator, quotient, mask);
  Reg::Duplicate(remainder, 1.0f, mask);
  Reg::MulAddDst(remainder, numerator, denominator, mask);
  Reg::Add(remainder, remainder, poly, mask);
  Reg::MulAddDst(remainder, numerator, denominatorLow, mask);
  Reg::Div(remainder, remainder, denominator, mask);
  Reg::Mul(residual, magnitude, magnitude, mask);
  Reg::Neg(negSquare, residual, mask);
  Reg::Neg(numerator, magnitude, mask);
  Reg::MulAddDst(residual, numerator, magnitude, mask);
  Reg::Exp(exponential, negSquare, mask);
  Reg::MulAddDst(remainder, quotient, residual, mask);
  Reg::Mul(result, exponential, remainder, mask);
  Reg::MulAddDst(result, exponential, quotient, mask);
  Reg::Neg(reflected, result, mask);
  Reg::Adds(reflected, reflected, 2.0f, mask);
  Reg::Compares<float, CMPMODE::LT>(select, src, 0.0f, mask);
  Reg::Select(result, reflected, result, select);
  Reg::Compares<float, CMPMODE::EQ>(select, src, 0.0f, mask);
  Reg::Duplicate(reflected, 1.0f, mask);
  Reg::Select(result, reflected, result, select);
  Reg::Compare<float, CMPMODE::NE>(select, src, src, mask);
  Reg::Select(result, src, result, select);
}

template <typename T>
__simd_vf__ inline void ErfcCoreImpl(__ubuf__ T *dst, __ubuf__ T *src, uint32_t count) {
  constexpr uint32_t lanes = GetVecLen() / sizeof(float);
  uint32_t remaining = count;
  for (uint32_t repeat = 0; repeat < CeilDivision(count, lanes); ++repeat) {
    Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
    FloatReg value, result;
    if constexpr (std::is_same_v<T, float>) {
      Reg::LoadAlign(value, src + repeat * lanes);
    } else {
      Reg::RegTensor<T> input;
      Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(input, src + repeat * lanes);
      Reg::Cast<float, T, CAST_B16_TO_F32>(value, input, mask);
    }
    ErfcComputeReg(result, value, mask);
    if constexpr (std::is_same_v<T, float>) {
      Reg::StoreAlign(dst + repeat * lanes, result, mask);
    } else {
      Reg::RegTensor<T> output;
      Reg::Cast<T, float, CAST_F32_TO_B16>(output, result, mask);
      Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dst + repeat * lanes, output, mask);
    }
  }
}
}  // namespace Erfc

template <typename T>
__aicore__ inline void ErfcExtend(const LocalTensor<T> &dst, const LocalTensor<T> &src, const LocalTensor<uint8_t> &,
                                  uint32_t count) {
  static_assert(SupportType<T, float, half, bfloat16_t>(), "ErfcExtend supports float, half and bfloat16_t");
  if ASCEND_IS_AIV {
    auto dstUb = (__ubuf__ T *)dst.GetPhyAddr();
    auto srcUb = (__ubuf__ T *)src.GetPhyAddr();
    Erfc::ErfcCoreImpl<T>(dstUb, srcUb, count);
  }
}

#endif
