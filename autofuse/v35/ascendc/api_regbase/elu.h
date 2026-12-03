/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_ELU_H__
#define __ASCENDC_API_REGBASE_ELU_H__

namespace AscendC {
namespace EluAPI {

constexpr Reg::CastTrait CAST_B16_TO_F32 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};
constexpr Reg::CastTrait CAST_F32_TO_B16 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

// 参考单算子 ops-nn/activation/elu op_kernel/arch35/elu_dag.h：
//   y = scale * (x > 0 ? x : alpha * expm1(inputScale * x))
// expm1(z) 分段：|z| < ELU_EXPM1_THRESHOLD 走 Horner 多项式，否则走 exp(z) - 1。
// fp32 使用五阶多项式 z + z^2/2 + z^3/6 + z^4/24 + z^5/120，
// fp16/bf16 在 float 域使用四阶多项式 z + z^2/2 + z^3/6 + z^4/24。
constexpr float ELU_COEFF1 = 1.0f;
constexpr float ELU_COEFF2 = 1.0f / 2.0f;
constexpr float ELU_COEFF3 = 1.0f / 6.0f;
constexpr float ELU_COEFF4 = 1.0f / 24.0f;
constexpr float ELU_COEFF5 = 1.0f / 120.0f;
constexpr float ELU_EXPM1_THRESHOLD = 0.1f;
constexpr float ELU_NEG_ONE = -1.0f;
constexpr float ELU_ZERO = 0.0f;

// expm1(z) -> negReg, segmented like the single-op kernel: |z| < ELU_EXPM1_THRESHOLD takes the
// 5th-order Horner polynomial z + z^2/2 + z^3/6 + z^4/24 + z^5/120, otherwise exp(z) - 1.
__simd_callee__ inline void EluExpm1F32(Reg::RegTensor<float> &negReg, Reg::RegTensor<float> &polyReg,
                                        Reg::RegTensor<float> &expReg, Reg::RegTensor<float> &absZReg,
                                        Reg::RegTensor<float> &tmpReg, Reg::MaskReg &cmpExpm1, Reg::MaskReg &mask) {
  Reg::Muls(tmpReg, negReg, ELU_COEFF5, mask);
  Reg::Adds(tmpReg, tmpReg, ELU_COEFF4, mask);
  Reg::Mul(tmpReg, tmpReg, negReg, mask);
  Reg::Adds(tmpReg, tmpReg, ELU_COEFF3, mask);
  Reg::Mul(tmpReg, tmpReg, negReg, mask);
  Reg::Adds(tmpReg, tmpReg, ELU_COEFF2, mask);
  Reg::Mul(tmpReg, tmpReg, negReg, mask);
  Reg::Adds(tmpReg, tmpReg, ELU_COEFF1, mask);
  Reg::Mul(polyReg, tmpReg, negReg, mask);

  Reg::Exp(expReg, negReg, mask);
  Reg::Adds(expReg, expReg, ELU_NEG_ONE, mask);

  Reg::Abs(absZReg, negReg, mask);
  Reg::Compares<float, CMPMODE::LT>(cmpExpm1, absZReg, ELU_EXPM1_THRESHOLD, mask);
  Reg::Select(negReg, polyReg, expReg, cmpExpm1);
}

// expm1(z) -> negReg for half/bfloat16_t (computed in float): 4th-order polynomial z + z^2/2 + z^3/6 + z^4/24,
// otherwise exp(z) - 1.
__simd_callee__ inline void EluExpm1B16(Reg::RegTensor<float> &negReg, Reg::RegTensor<float> &polyReg,
                                        Reg::RegTensor<float> &expReg, Reg::RegTensor<float> &absZReg,
                                        Reg::RegTensor<float> &tmpReg, Reg::MaskReg &cmpExpm1, Reg::MaskReg &mask) {
  Reg::Muls(tmpReg, negReg, ELU_COEFF4, mask);
  Reg::Adds(tmpReg, tmpReg, ELU_COEFF3, mask);
  Reg::Mul(tmpReg, tmpReg, negReg, mask);
  Reg::Adds(tmpReg, tmpReg, ELU_COEFF2, mask);
  Reg::Mul(tmpReg, tmpReg, negReg, mask);
  Reg::Adds(tmpReg, tmpReg, ELU_COEFF1, mask);
  Reg::Mul(polyReg, tmpReg, negReg, mask);

  Reg::Exp(expReg, negReg, mask);
  Reg::Adds(expReg, expReg, ELU_NEG_ONE, mask);

  Reg::Abs(absZReg, negReg, mask);
  Reg::Compares<float, CMPMODE::LT>(cmpExpm1, absZReg, ELU_EXPM1_THRESHOLD, mask);
  Reg::Select(negReg, polyReg, expReg, cmpExpm1);
}

template <typename T>
__simd_vf__ inline void EluCompute(__ubuf__ T *dst, __ubuf__ T *src, const float alpha, const float scale,
                                   const float inputScale, uint32_t calCount, uint16_t repeatTimes) {
  constexpr uint32_t oneRepSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));

  Reg::RegTensor<T> inputReg;
  Reg::RegTensor<float> inputFloatReg;
  Reg::RegTensor<float> negReg;
  Reg::RegTensor<float> expReg;
  Reg::RegTensor<float> polyReg;
  Reg::RegTensor<float> absZReg;
  Reg::RegTensor<float> tmpReg;
  Reg::RegTensor<float> outputFloatReg;
  Reg::RegTensor<T> outputReg;
  Reg::MaskReg mask;
  Reg::MaskReg cmpMask;
  Reg::MaskReg cmpExpm1;

  if constexpr (SupportType<T, float>()) {
    for (uint16_t loopIdx = 0; loopIdx < repeatTimes; ++loopIdx) {
      mask = Reg::UpdateMask<float>(calCount);
      Reg::LoadAlign(inputReg, src + loopIdx * oneRepSize);
      Reg::Muls(negReg, inputReg, inputScale, mask);

      EluExpm1F32(negReg, polyReg, expReg, absZReg, tmpReg, cmpExpm1, mask);

      Reg::Muls(negReg, negReg, alpha, mask);

      Reg::Compares<float, CMPMODE::GT>(cmpMask, inputReg, ELU_ZERO, mask);
      Reg::Select(outputFloatReg, inputReg, negReg, cmpMask);
      Reg::Muls(outputFloatReg, outputFloatReg, scale, mask);

      Reg::StoreAlign(dst + loopIdx * oneRepSize, outputFloatReg, mask);
    }
  } else {
    for (uint16_t loopIdx = 0; loopIdx < repeatTimes; ++loopIdx) {
      mask = Reg::UpdateMask<float>(calCount);
      Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, src + loopIdx * oneRepSize);
      Reg::Cast<float, T, CAST_B16_TO_F32>(inputFloatReg, inputReg, mask);
      Reg::Muls(negReg, inputFloatReg, inputScale, mask);

      EluExpm1B16(negReg, polyReg, expReg, absZReg, tmpReg, cmpExpm1, mask);

      Reg::Muls(negReg, negReg, alpha, mask);

      Reg::Compares<float, CMPMODE::GT>(cmpMask, inputFloatReg, ELU_ZERO, mask);
      Reg::Select(outputFloatReg, inputFloatReg, negReg, cmpMask);
      Reg::Muls(outputFloatReg, outputFloatReg, scale, mask);
      Reg::Cast<T, float, CAST_F32_TO_B16>(outputReg, outputFloatReg, mask);

      Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dst + loopIdx * oneRepSize, outputReg, mask);
    }
  }
}

}  // namespace EluAPI
}  // namespace AscendC

/**
 * @brief EluExtend - compute the Exponential Linear Unit activation:
 *        y = scale * (x > 0 ? x : alpha * expm1(inputScale * x))
 *
 * Register-level SIMD following the single-op arch35 kernel (ops-nn/activation/elu
 * op_kernel/arch35/elu_dag.h). All intermediates stay in vector registers.
 * - float: compute in float directly
 * - half/bfloat16_t: cast to float, compute in float, cast back
 *
 * @tparam T data type, supports float, half, bfloat16_t
 * @param dst output tensor
 * @param src input tensor
 * @param alpha alpha attribute
 * @param scale scale attribute
 * @param inputScale input_scale attribute
 * @param calCount number of elements to compute
 */
template <typename T>
__aicore__ inline void EluExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src,
                                 const float alpha, const float scale, const float inputScale,
                                 const uint32_t calCount) {
  static_assert(AscendC::SupportType<T, half, float, bfloat16_t>(),
                "EluExtend only supports half, float and bfloat16_t on current device!");

  constexpr uint32_t oneRepSize = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(float));
  const uint16_t repeatTimes = AscendC::CeilDivision(calCount, oneRepSize);
  AscendC::EluAPI::EluCompute((__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ T *)src.GetPhyAddr(), alpha, scale, inputScale,
                              calCount, repeatTimes);
}

#endif  // __ASCENDC_API_REGBASE_ELU_H__
