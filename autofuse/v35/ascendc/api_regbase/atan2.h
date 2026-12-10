/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __ASCENDC_API_REGBASE_ATAN2_H__
#define __ASCENDC_API_REGBASE_ATAN2_H__

using namespace AscendC;

constexpr float ATAN2_PI = 3.14159265358979323846264338327950288;
constexpr float ATAN2_HALF_PI = 1.57079632679489661923132169163975144;
constexpr float ATAN2_NEG_HALF_PI = 0 - ATAN2_HALF_PI;
constexpr float ATAN2_NEG_PI = 0 - ATAN2_PI;

namespace Atan2FloatImpl {

constexpr float PI_BY_8 = 0.392699081698724155f;
constexpr float TAN_PI_BY_8 = 0.4142135623730950f;
constexpr float PI_BY_4 = 0.78539816339744831f;
constexpr float PI_3_BY_4 = 2.3561944901923448f;
constexpr Reg::CastTrait CAST_B16_TO_F32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::UNKNOWN};
constexpr Reg::CastTrait CAST_F32_TO_B16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_RINT};

__simd_callee__ inline void TaylorSeries(Reg::RegTensor<float> &result, Reg::RegTensor<float> &input,
                                         Reg::RegTensor<float> &add1, Reg::RegTensor<float> &add3,
                                         Reg::RegTensor<float> &add5, Reg::RegTensor<float> &add7,
                                         Reg::RegTensor<float> &add9, Reg::MaskReg &mask) {
  Reg::RegTensor<float> square;
  Reg::Mul(square, input, input, mask);
  Reg::Duplicate(result, -1.0f / 11.0f, mask);
  Reg::Axpy(result, square, 1.0f / 13.0f, mask);
  Reg::MulDstAdd(result, square, add9, mask);
  Reg::MulDstAdd(result, square, add7, mask);
  Reg::MulDstAdd(result, square, add5, mask);
  Reg::MulDstAdd(result, square, add3, mask);
  Reg::MulDstAdd(result, square, add1, mask);
  Reg::Mul(result, result, input, mask);
}

__simd_callee__ inline void AtanLT1(Reg::RegTensor<float> &result, Reg::RegTensor<float> &input,
                                    Reg::RegTensor<float> &add1, Reg::RegTensor<float> &add3,
                                    Reg::RegTensor<float> &add5, Reg::RegTensor<float> &add7,
                                    Reg::RegTensor<float> &add9, Reg::MaskReg &mask) {
  Reg::RegTensor<float> tmp0, tmp1;
  Reg::Muls(tmp0, input, TAN_PI_BY_8, mask);
  Reg::Adds(tmp0, tmp0, 1.0f, mask);
  Reg::Adds(tmp1, input, -TAN_PI_BY_8, mask);
  Reg::Div(tmp0, tmp1, tmp0, mask);
  Reg::Abs(tmp1, tmp0, mask);
  TaylorSeries(tmp0, tmp1, add1, add3, add5, add7, add9, mask);
  Reg::Adds(tmp0, tmp0, PI_BY_8, mask);
  TaylorSeries(tmp1, input, add1, add3, add5, add7, add9, mask);
  Reg::Min(result, tmp0, tmp1, mask);
}

__simd_callee__ inline void Atan(Reg::RegTensor<float> &result, Reg::RegTensor<float> &input,
                                 Reg::RegTensor<uint32_t> &signMask, Reg::RegTensor<uint32_t> &oneMask,
                                 Reg::RegTensor<float> &threshold, Reg::RegTensor<float> &add1,
                                 Reg::RegTensor<float> &add3, Reg::RegTensor<float> &add5, Reg::RegTensor<float> &add7,
                                 Reg::RegTensor<float> &add9, Reg::MaskReg &mask) {
  Reg::RegTensor<float> absValue, tmp0, tmp1, sign;
  Reg::And((Reg::RegTensor<uint32_t> &)sign, (Reg::RegTensor<uint32_t> &)input, signMask, mask);
  Reg::Or((Reg::RegTensor<uint32_t> &)sign, (Reg::RegTensor<uint32_t> &)sign, oneMask, mask);
  Reg::Abs(absValue, input, mask);
  Reg::Min(absValue, absValue, threshold, mask);
  Reg::Adds(tmp0, absValue, -1.0f, mask);
  Reg::Adds(tmp1, absValue, 1.0f, mask);
  Reg::Div(tmp0, tmp0, tmp1, mask);
  Reg::Abs(tmp1, tmp0, mask);
  AtanLT1(tmp0, tmp1, add1, add3, add5, add7, add9, mask);
  Reg::Adds(tmp0, tmp0, PI_BY_4, mask);
  AtanLT1(tmp1, absValue, add1, add3, add5, add7, add9, mask);
  Reg::Min(result, tmp0, tmp1, mask);
  Reg::Mul(result, result, sign, mask);
}

__simd_callee__ inline void PostProcessInf(Reg::RegTensor<float> &result, Reg::RegTensor<float> &y,
                                           Reg::RegTensor<float> &x, Reg::RegTensor<uint32_t> &signMask,
                                           Reg::RegTensor<float> &quarterPi, Reg::RegTensor<float> &negQuarterPi,
                                           Reg::RegTensor<float> &threeQuarterPi,
                                           Reg::RegTensor<float> &negThreeQuarterPi, Reg::MaskReg &yNegative,
                                           Reg::MaskReg &mask) {
  Reg::MaskReg yPositiveInf, yNegativeInf, xPositiveInf, xNegativeInf, selected;
  Reg::CompareScalar<float, CMPMODE::EQ>(yPositiveInf, y, __builtin_inff(), mask);
  Reg::CompareScalar<float, CMPMODE::EQ>(yNegativeInf, y, -__builtin_inff(), mask);
  Reg::CompareScalar<float, CMPMODE::EQ>(xPositiveInf, x, __builtin_inff(), mask);
  Reg::CompareScalar<float, CMPMODE::EQ>(xNegativeInf, x, -__builtin_inff(), mask);
  Reg::MaskAnd(selected, yNegative, xPositiveInf, mask);
  Reg::Select(result, (Reg::RegTensor<float> &)signMask, result, selected);
  Reg::MaskAnd(selected, yPositiveInf, xPositiveInf, mask);
  Reg::Select(result, quarterPi, result, selected);
  Reg::MaskAnd(selected, yNegativeInf, xPositiveInf, mask);
  Reg::Select(result, negQuarterPi, result, selected);
  Reg::MaskAnd(selected, yPositiveInf, xNegativeInf, mask);
  Reg::Select(result, threeQuarterPi, result, selected);
  Reg::MaskAnd(selected, yNegativeInf, xNegativeInf, mask);
  Reg::Select(result, negThreeQuarterPi, result, selected);
}

__simd_callee__ inline void PostProcess(Reg::RegTensor<float> &result, Reg::RegTensor<float> &y,
                                        Reg::RegTensor<float> &x, Reg::RegTensor<uint32_t> &signMask,
                                        Reg::RegTensor<uint32_t> &oneMask, Reg::RegTensor<float> &zero,
                                        Reg::RegTensor<float> &pi, Reg::RegTensor<float> &negPi,
                                        Reg::RegTensor<float> &halfPi, Reg::RegTensor<float> &negHalfPi,
                                        Reg::RegTensor<float> &quarterPi, Reg::RegTensor<float> &negQuarterPi,
                                        Reg::RegTensor<float> &threeQuarterPi, Reg::RegTensor<float> &negThreeQuarterPi,
                                        Reg::MaskReg &mask) {
  Reg::RegTensor<float> sign;
  Reg::MaskReg yZero, yNegative, yPositiveZero, yNegativeZero;
  Reg::MaskReg xZero, xNegative, xPositive, xNegativeZero, selected;
  Reg::CompareScalar<float, CMPMODE::EQ>(yZero, y, 0.0f, mask);
  Reg::And((Reg::RegTensor<uint32_t> &)sign, (Reg::RegTensor<uint32_t> &)y, signMask, mask);
  Reg::Or((Reg::RegTensor<uint32_t> &)sign, (Reg::RegTensor<uint32_t> &)sign, oneMask, mask);
  Reg::CompareScalar<float, CMPMODE::EQ>(yNegative, sign, -1.0f, mask);
  Reg::MaskAnd(yNegativeZero, yZero, yNegative, mask);
  Reg::MaskXor(yPositiveZero, yZero, yNegativeZero, mask);
  Reg::CompareScalar<float, CMPMODE::EQ>(xZero, x, 0.0f, mask);
  Reg::And((Reg::RegTensor<uint32_t> &)sign, (Reg::RegTensor<uint32_t> &)x, signMask, mask);
  Reg::Or((Reg::RegTensor<uint32_t> &)sign, (Reg::RegTensor<uint32_t> &)sign, oneMask, mask);
  Reg::CompareScalar<float, CMPMODE::EQ>(xNegative, sign, -1.0f, mask);
  Reg::MaskNot(xPositive, xNegative, mask);
  Reg::MaskAnd(xNegativeZero, xZero, xNegative, mask);

  Reg::MaskAnd(selected, yNegative, xNegativeZero, mask);
  Reg::Select(result, negHalfPi, result, selected);
  Reg::MaskNot(selected, yNegative, mask);
  Reg::MaskAnd(selected, selected, xNegativeZero, mask);
  Reg::Select(result, halfPi, result, selected);
  Reg::MaskAnd(selected, yNegativeZero, xNegative, mask);
  Reg::Select(result, negPi, result, selected);
  Reg::MaskAnd(selected, yNegativeZero, xPositive, mask);
  Reg::Select(result, (Reg::RegTensor<float> &)signMask, result, selected);
  Reg::MaskAnd(selected, yPositiveZero, xNegative, mask);
  Reg::Select(result, pi, result, selected);
  Reg::MaskAnd(selected, yPositiveZero, xPositive, mask);
  Reg::Select(result, zero, result, selected);

  PostProcessInf(result, y, x, signMask, quarterPi, negQuarterPi, threeQuarterPi, negThreeQuarterPi, yNegative, mask);
}

__simd_callee__ inline void InitPostProcessConstants(Reg::RegTensor<float> &zero, Reg::RegTensor<float> &pi,
                                                     Reg::RegTensor<float> &negPi, Reg::RegTensor<float> &halfPi,
                                                     Reg::RegTensor<float> &negHalfPi, Reg::RegTensor<float> &quarterPi,
                                                     Reg::RegTensor<float> &negQuarterPi,
                                                     Reg::RegTensor<float> &threeQuarterPi,
                                                     Reg::RegTensor<float> &negThreeQuarterPi) {
  Reg::Duplicate(zero, 0.0f);
  Reg::Duplicate(pi, ATAN2_PI);
  Reg::Duplicate(negPi, ATAN2_NEG_PI);
  Reg::Duplicate(halfPi, ATAN2_HALF_PI);
  Reg::Duplicate(negHalfPi, ATAN2_NEG_HALF_PI);
  Reg::Duplicate(quarterPi, PI_BY_4);
  Reg::Duplicate(negQuarterPi, -PI_BY_4);
  Reg::Duplicate(threeQuarterPi, PI_3_BY_4);
  Reg::Duplicate(negThreeQuarterPi, -PI_3_BY_4);
}

__simd_callee__ inline void AdjustQuadrant(Reg::RegTensor<float> &result, Reg::RegTensor<float> &y,
                                           Reg::RegTensor<float> &x, Reg::RegTensor<float> &pi,
                                           Reg::RegTensor<float> &negPi, Reg::RegTensor<float> &zero,
                                           Reg::MaskReg &mask) {
  Reg::MaskReg xNegative, yNonNegative, selected;
  Reg::RegTensor<float> adjust;
  Reg::CompareScalar<float, CMPMODE::LT>(xNegative, x, 0.0f, mask);
  Reg::CompareScalar<float, CMPMODE::GE>(yNonNegative, y, 0.0f, mask);
  Reg::MaskAnd(selected, yNonNegative, xNegative, mask);
  Reg::Select(adjust, pi, zero, selected);
  Reg::MaskNot(yNonNegative, yNonNegative, mask);
  Reg::MaskAnd(selected, yNonNegative, xNegative, mask);
  Reg::Select(adjust, negPi, adjust, selected);
  Reg::Add(result, result, adjust, mask);
}

template <typename T>
__simd_vf__ inline void Compute(__ubuf__ T *dst, __ubuf__ T *src0, __ubuf__ T *src1, uint32_t count,
                                uint16_t repeatTimes) {
  constexpr uint32_t vlSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));
  Reg::RegTensor<uint32_t> signMask, oneMask;
  Reg::RegTensor<float> threshold, add1, add3, add5, add7, add9;
  Reg::RegTensor<float> zero, pi, negPi, halfPi, negHalfPi, quarterPi, negQuarterPi, threeQuarterPi, negThreeQuarterPi;
  Reg::Duplicate(signMask, 0x80000000U);
  Reg::Duplicate(oneMask, 0x3f800000U);
  Reg::Duplicate(threshold, 10000000.0f);
  Reg::Duplicate(add1, 1.0f);
  Reg::Duplicate(add3, -1.0f / 3.0f);
  Reg::Duplicate(add5, 1.0f / 5.0f);
  Reg::Duplicate(add7, -1.0f / 7.0f);
  Reg::Duplicate(add9, 1.0f / 9.0f);
  InitPostProcessConstants(zero, pi, negPi, halfPi, negHalfPi, quarterPi, negQuarterPi, threeQuarterPi,
                           negThreeQuarterPi);
  for (uint16_t index = 0; index < repeatTimes; ++index) {
    Reg::MaskReg mask = Reg::UpdateMask<float>(count);
    Reg::RegTensor<float> x, y, ratio, result;
    if constexpr (std::is_same_v<T, float>) {
      Reg::LoadAlign(x, src0 + index * vlSize);
      Reg::LoadAlign(y, src1 + index * vlSize);
    } else {
      Reg::RegTensor<T> xInput, yInput;
      Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(xInput, src0 + index * vlSize);
      Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(yInput, src1 + index * vlSize);
      Reg::Cast<float, T, CAST_B16_TO_F32>(x, xInput, mask);
      Reg::Cast<float, T, CAST_B16_TO_F32>(y, yInput, mask);
    }
    Reg::Div(ratio, y, x, mask);
    Atan(result, ratio, signMask, oneMask, threshold, add1, add3, add5, add7, add9, mask);
    AdjustQuadrant(result, y, x, pi, negPi, zero, mask);
    PostProcess(result, y, x, signMask, oneMask, zero, pi, negPi, halfPi, negHalfPi, quarterPi, negQuarterPi,
                threeQuarterPi, negThreeQuarterPi, mask);
    if constexpr (std::is_same_v<T, float>) {
      Reg::StoreAlign(dst + index * vlSize, result, mask);
    } else {
      Reg::RegTensor<T> output;
      Reg::Cast<T, float, CAST_F32_TO_B16>(output, result, mask);
      Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dst + index * vlSize, output, mask);
    }
  }
}
}  // namespace Atan2FloatImpl

template <typename T>
__aicore__ inline void Atan2Extend(const LocalTensor<T> &dst, const LocalTensor<T> &src0, const LocalTensor<T> &src1,
                                   AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calc_cnt) {
  static_assert(AscendC::SupportType<T, half, float, bfloat16_t>(),
                "Atan2Extend only supports half, float and bfloat16_t on current device!");
  (void)tmp_buf;
  constexpr uint32_t vl_size = static_cast<uint32_t>(GetVecLen() / sizeof(float));
  uint16_t repeat_time = static_cast<uint16_t>(AscendC::CeilDivision(calc_cnt, vl_size));
  VF_CALL<Atan2FloatImpl::Compute<T>>((__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ T *)src0.GetPhyAddr(),
                                      (__ubuf__ T *)src1.GetPhyAddr(), calc_cnt, repeat_time);
}
#endif
