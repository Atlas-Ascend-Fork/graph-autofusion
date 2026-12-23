/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_RANDOM_VECTOR_H__
#define __ASCENDC_API_REGBASE_RANDOM_VECTOR_H__

#include <cstdint>
#include <type_traits>

// api_regbase headers are embedded verbatim into generated kernels. Do not include
// random_utils.h here; codegen emits its content before this header.
using AscendC::Internal::RAND_CAST_F32_TO_B16;
using AscendC::Internal::RAND_CAST_F32_TO_HALF;
using AscendC::Internal::RAND_CAST_INT32_TO_INT16;
using AscendC::Internal::RAND_NORMAL_MIN_UNIFORM;
using AscendC::Internal::RAND_PHILOX_KEY_ADD0;
using AscendC::Internal::RAND_PHILOX_KEY_ADD1;
using AscendC::Internal::RAND_PHILOX_MUL0;
using AscendC::Internal::RAND_PHILOX_MUL1;
using AscendC::Internal::RAND_TWO_PI;

template <uint32_t kRoundCount>
__simd_callee__ inline void RandSeedOffsetPhiloxRound(
    Reg::RegTensor<uint32_t> &counter0, Reg::RegTensor<uint32_t> &counter1, Reg::RegTensor<uint32_t> &counter2,
    Reg::RegTensor<uint32_t> &counter3, Reg::RegTensor<uint32_t> &key0, Reg::RegTensor<uint32_t> &key1,
    Reg::RegTensor<uint32_t> &mul0, Reg::RegTensor<uint32_t> &mul1, Reg::RegTensor<uint32_t> &low0,
    Reg::RegTensor<uint32_t> &high0, Reg::RegTensor<uint32_t> &low1, Reg::RegTensor<uint32_t> &high1,
    Reg::MaskReg &activeMask) {
#pragma unroll
  for (uint32_t round = 0; round < kRoundCount; ++round) {
    Reg::Mull<uint32_t>(low0, high0, counter0, mul0, activeMask);
    Reg::Mull<uint32_t>(low1, high1, counter2, mul1, activeMask);
    Reg::Xor(high1, high1, counter1, activeMask);
    Reg::Xor(counter0, high1, key0, activeMask);
    Reg::Xor(high0, high0, counter3, activeMask);
    Reg::Xor(counter2, high0, key1, activeMask);
    counter1 = low1;
    counter3 = low0;
    Reg::Adds(key0, key0, RAND_PHILOX_KEY_ADD0, activeMask);
    Reg::Adds(key1, key1, RAND_PHILOX_KEY_ADD1, activeMask);
  }
}

template <typename T>
__simd_vf__ inline void RandDenseNormalB16Cast(__ubuf__ T *dstUb, __ubuf__ float *srcUb, const uint32_t size) {
  constexpr uint32_t kOneRepeatSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));
  const uint32_t repeatTimes = (size + kOneRepeatSize - 1U) / kOneRepeatSize;
  Reg::RegTensor<float> value;
  Reg::RegTensor<T> converted;
  uint32_t activeCount = size;
  for (uint16_t repeat = 0; repeat < static_cast<uint16_t>(repeatTimes); ++repeat) {
    activeCount = size - repeat * kOneRepeatSize;
    Reg::MaskReg activeMask = Reg::UpdateMask<float>(activeCount);
    Reg::LoadAlign(value, srcUb + repeat * kOneRepeatSize);
    if constexpr (std::is_same_v<T, half>) {
      Reg::Cast<T, float, RAND_CAST_F32_TO_HALF>(converted, value, activeMask);
    } else {
      Reg::Cast<T, float, RAND_CAST_F32_TO_B16>(converted, value, activeMask);
    }
    Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dstUb + repeat * kOneRepeatSize, converted, activeMask);
  }
}

template <typename T>
__aicore__ inline void RandDenseUniformB16Cast(__ubuf__ T *dstUb, __ubuf__ uint32_t *wordUb, const uint32_t size) {
  constexpr uint32_t kOneRepeatSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));
  const uint32_t repeatTimes = (size + kOneRepeatSize - 1U) / kOneRepeatSize;
  constexpr int16_t kMantissaMask = std::is_same_v<T, half> ? static_cast<int16_t>(0x3FF) : static_cast<int16_t>(0x7F);
  constexpr int16_t kExponentMask =
      std::is_same_v<T, half> ? static_cast<int16_t>(15U << 10U) : static_cast<int16_t>(127U << 7U);
  // U32Conversion truncates the low 16 bits; disable saturation for int32-to-int16 casts like ops-math.
  AscendC::SetCtrlSpr<60, 60>(0);
  __VEC_SCOPE__ {
    Reg::RegTensor<int32_t> word;
    Reg::RegTensor<int16_t> truncated, mantissa, bits, exponent;
    Reg::RegTensor<T> converted;
    Reg::MaskReg allMask = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
    Reg::Duplicate(mantissa, kMantissaMask, allMask);
    Reg::Duplicate(exponent, kExponentMask, allMask);
    uint32_t activeCount = size;
    for (uint16_t repeat = 0; repeat < static_cast<uint16_t>(repeatTimes); ++repeat) {
      activeCount = size - repeat * kOneRepeatSize;
      Reg::MaskReg activeMask = Reg::UpdateMask<float>(activeCount);
      Reg::LoadAlign(word, (__ubuf__ int32_t *)wordUb + repeat * kOneRepeatSize);
      Reg::Cast<int16_t, int32_t, RAND_CAST_INT32_TO_INT16>(truncated, word, activeMask);
      Reg::And<int16_t, Reg::MaskMergeMode::ZEROING>(bits, truncated, mantissa, activeMask);
      Reg::Or<int16_t, Reg::MaskMergeMode::ZEROING>(bits, bits, exponent, activeMask);
      converted = (Reg::RegTensor<T> &)bits;
      if constexpr (std::is_same_v<T, half>) {
        Reg::Adds<half, half, Reg::MaskMergeMode::ZEROING>(converted, converted, static_cast<half>(-1.0F), activeMask);
      } else {
        Reg::Adds<bfloat16_t, bfloat16_t, Reg::MaskMergeMode::ZEROING>(converted, converted,
                                                                       static_cast<bfloat16_t>(-1.0F), activeMask);
      }
      Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dstUb + repeat * kOneRepeatSize, converted, activeMask);
    }
  }
  AscendC::SetCtrlSpr<60, 60>(1);
}

template <typename T>
__simd_callee__ inline void RandSeedOffsetComputeRandnWordPair(Reg::RegTensor<uint32_t> &uniform,
                                                               Reg::RegTensor<uint32_t> &angle,
                                                               Reg::RegTensor<uint32_t> &mantissaMask,
                                                               Reg::RegTensor<uint32_t> &exponentMask,
                                                               Reg::MaskReg &activeMask, Reg::RegTensor<T> &result) {
  Reg::RegTensor<float> uniformX, uniformY, normalRadius, normalAngle, normalResult;

  Reg::And(uniform, uniform, mantissaMask, activeMask);
  Reg::And(angle, angle, mantissaMask, activeMask);
  Reg::Or(uniform, uniform, exponentMask, activeMask);
  Reg::Or(angle, angle, exponentMask, activeMask);
  uniformX = (Reg::RegTensor<float> &)uniform;
  uniformY = (Reg::RegTensor<float> &)angle;
  Reg::Adds(uniformX, uniformX, -1.0F, activeMask);
  Reg::Adds(uniformY, uniformY, -1.0F, activeMask);
  Reg::Maxs(uniformX, uniformX, RAND_NORMAL_MIN_UNIFORM, activeMask);
  Reg::Log(uniformX, uniformX, activeMask);
  Reg::Muls(normalRadius, uniformX, -2.0F, activeMask);
  Reg::Sqrt(normalRadius, normalRadius, activeMask);
  Reg::Muls(normalAngle, uniformY, RAND_TWO_PI, activeMask);
  AutofuseCos<float>(normalResult, normalAngle, activeMask);
  Reg::Mul(normalResult, normalRadius, normalResult, activeMask);
  if constexpr (std::is_same_v<T, float>) {
    result = normalResult;
  } else if constexpr (std::is_same_v<T, half>) {
    Reg::Cast<T, float, RAND_CAST_F32_TO_HALF>(result, normalResult, activeMask);
  } else {
    Reg::Cast<T, float, RAND_CAST_F32_TO_B16>(result, normalResult, activeMask);
  }
}

template <typename T, bool kIsInteger>
__simd_callee__ inline void RandSeedOffsetStoreDenseNormalPair(
    __ubuf__ T *dstUb, const uint32_t outputOffset, Reg::RegTensor<uint32_t> &uniform0,
    Reg::RegTensor<uint32_t> &angle0, Reg::RegTensor<uint32_t> &uniform1, Reg::RegTensor<uint32_t> &angle1,
    Reg::RegTensor<uint32_t> &mantissaMask, Reg::RegTensor<uint32_t> &exponentMask, Reg::MaskReg &computeMask,
    Reg::MaskReg &oddMask) {
  Reg::RegTensor<T> firstResult, secondResult;
  if constexpr (kIsInteger) {
    firstResult = (Reg::RegTensor<T> &)uniform0;
    secondResult = (Reg::RegTensor<T> &)uniform1;
  } else {
    RandSeedOffsetComputeRandnWordPair<T>(uniform0, angle0, mantissaMask, exponentMask, computeMask, firstResult);
    RandSeedOffsetComputeRandnWordPair<T>(uniform1, angle1, mantissaMask, exponentMask, computeMask, secondResult);
  }
  Reg::RegTensor<int32_t> evenIndexI, oddIndexI;
  Reg::Arange(evenIndexI, 0);
  Reg::Muls(evenIndexI, evenIndexI, 2, computeMask);
  Reg::Adds(oddIndexI, evenIndexI, 1, computeMask);
  Reg::Scatter<T>(dstUb + outputOffset, firstResult, (Reg::RegTensor<uint32_t> &)evenIndexI, computeMask);
  Reg::Scatter<T>(dstUb + outputOffset, secondResult, (Reg::RegTensor<uint32_t> &)oddIndexI, oddMask);
}

template <typename T>
__simd_vf__ inline void RandDenseNormalCompute(__ubuf__ T *dstUb, const uint32_t size, const uint32_t offsetBase,
                                               const int64_t seed) {
  constexpr uint32_t kOneRepeatSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));
  constexpr bool kIsInteger = std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>;
  const uint32_t counterCount = (size + 1U) / 2U;
  const uint32_t counterRepeats = (counterCount + kOneRepeatSize - 1U) / kOneRepeatSize;
  const uint32_t seedLow = static_cast<uint32_t>(static_cast<uint64_t>(seed));
  const uint32_t seedHigh = static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U);
  Reg::RegTensor<uint32_t> word0, word1, word2, word3;
  Reg::RegTensor<uint32_t> key0, key1, mul0, mul1, low0, high0, low1, high1;
  Reg::RegTensor<uint32_t> mantissaMask, exponentMask;
  Reg::Duplicate(mul0, RAND_PHILOX_MUL0);
  Reg::Duplicate(mul1, RAND_PHILOX_MUL1);
  Reg::Duplicate(mantissaMask, 0x7FFFFFU);
  Reg::Duplicate(exponentMask, 127U << 23U);
  for (uint16_t repeat = 0; repeat < static_cast<uint16_t>(counterRepeats); ++repeat) {
    const uint32_t counterBase = repeat * kOneRepeatSize;
    uint32_t activeCount = counterCount - counterBase;
    if (activeCount > kOneRepeatSize) {
      activeCount = kOneRepeatSize;
    }
    Reg::MaskReg activeMask = Reg::UpdateMask<uint32_t>(activeCount);
    uint32_t oddCount = size / 2U;
    oddCount = oddCount > counterBase ? oddCount - counterBase : 0U;
    if (oddCount > kOneRepeatSize) {
      oddCount = kOneRepeatSize;
    }
    Reg::MaskReg oddMask = Reg::UpdateMask<uint32_t>(oddCount);
    Reg::Arange((Reg::RegTensor<int32_t> &)word0, 0);
    Reg::Adds(word0, word0, offsetBase + counterBase, activeMask);
    Reg::Duplicate(word1, 0U);
    Reg::Duplicate(word2, 0U);
    Reg::Duplicate(word3, 0U);
    Reg::Duplicate(key0, seedLow);
    Reg::Duplicate(key1, seedHigh);
    RandSeedOffsetPhiloxRound<4U>(word0, word1, word2, word3, key0, key1, mul0, mul1, low0, high0, low1, high1,
                                  activeMask);
    RandSeedOffsetPhiloxRound<4U>(word0, word1, word2, word3, key0, key1, mul0, mul1, low0, high0, low1, high1,
                                  activeMask);
    RandSeedOffsetPhiloxRound<2U>(word0, word1, word2, word3, key0, key1, mul0, mul1, low0, high0, low1, high1,
                                  activeMask);
    RandSeedOffsetStoreDenseNormalPair<T, kIsInteger>(dstUb, 2U * counterBase, word0, word1, word2, word3, mantissaMask,
                                                      exponentMask, activeMask, oddMask);
  }
}

// Selects the counter word for each lane from the four Philox outputs, reusing the element index low bits.
__simd_callee__ inline void RandSeedOffsetSelectWord(Reg::RegTensor<uint32_t> &word, Reg::RegTensor<uint32_t> &counter0,
                                                     Reg::RegTensor<uint32_t> &counter1,
                                                     Reg::RegTensor<uint32_t> &counter2,
                                                     Reg::RegTensor<uint32_t> &counter3,
                                                     Reg::RegTensor<uint32_t> &element, Reg::RegTensor<uint32_t> &one,
                                                     Reg::RegTensor<uint32_t> &two, Reg::MaskReg &activeMask) {
  Reg::RegTensor<uint32_t> lowBit, highBit, lowWord, highWord;
  Reg::MaskReg lowMask, highMask;
  Reg::And(lowBit, element, one, activeMask);
  Reg::Compares<uint32_t, CMPMODE::NE>(lowMask, lowBit, 0U, activeMask);
  Reg::And(highBit, element, two, activeMask);
  Reg::Compares<uint32_t, CMPMODE::NE>(highMask, highBit, 0U, activeMask);
  Reg::Select(lowWord, counter1, counter0, lowMask);
  Reg::Select(highWord, counter3, counter2, lowMask);
  Reg::Select(word, highWord, lowWord, highMask);
}

// Converts one Philox word vector to either the float uniform form or the raw 32-bit integer form.
template <typename T>
__simd_callee__ inline void RandSeedOffsetStoreWord(__ubuf__ T *dstUb, const uint32_t indexBase,
                                                    Reg::RegTensor<uint32_t> &word,
                                                    Reg::RegTensor<uint32_t> &mantissaMask,
                                                    Reg::RegTensor<uint32_t> &exponentMask, Reg::MaskReg &activeMask) {
  if constexpr (std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>) {
    Reg::StoreAlign<T>(dstUb + indexBase, (Reg::RegTensor<T> &)word, activeMask);
  } else {
    Reg::And(word, word, mantissaMask, activeMask);
    Reg::Or(word, word, exponentMask, activeMask);
    Reg::RegTensor<float> uniform;
    uniform = (Reg::RegTensor<float> &)word;
    Reg::Adds(uniform, uniform, -1.0F, activeMask);
    Reg::StoreAlign<float>(dstUb + indexBase, uniform, activeMask);
  }
}

// Derives the per-lane Philox word for one repeat from the absolute element offsets. Shared by the uniform and
// the raw-word vector paths so both produce the identical dense stream for a given seed.
__simd_callee__ inline void RandSeedOffsetPhiloxWords(Reg::RegTensor<uint32_t> &word, __ubuf__ int32_t *offsetUb,
                                                      const uint32_t indexBase, const uint32_t seedLow,
                                                      const uint32_t seedHigh, Reg::RegTensor<uint32_t> &mul0,
                                                      Reg::RegTensor<uint32_t> &mul1, Reg::RegTensor<uint32_t> &one,
                                                      Reg::RegTensor<uint32_t> &two, Reg::MaskReg &activeMask) {
  Reg::RegTensor<int32_t> offset;
  Reg::RegTensor<uint32_t> counter0, counter1, counter2, counter3;
  Reg::RegTensor<uint32_t> key0, key1, low0, high0, low1, high1;
  Reg::RegTensor<uint32_t> element;
  Reg::LoadAlign(offset, offsetUb + indexBase);
  element = (Reg::RegTensor<uint32_t> &)offset;
  Reg::ShiftRights(counter0, element, static_cast<int16_t>(2), activeMask);
  Reg::Duplicate(counter1, 0U);
  Reg::Duplicate(counter2, 0U);
  Reg::Duplicate(counter3, 0U);
  Reg::Duplicate(key0, seedLow);
  Reg::Duplicate(key1, seedHigh);
  RandSeedOffsetPhiloxRound<4U>(counter0, counter1, counter2, counter3, key0, key1, mul0, mul1, low0, high0, low1,
                                high1, activeMask);
  RandSeedOffsetPhiloxRound<4U>(counter0, counter1, counter2, counter3, key0, key1, mul0, mul1, low0, high0, low1,
                                high1, activeMask);
  RandSeedOffsetPhiloxRound<2U>(counter0, counter1, counter2, counter3, key0, key1, mul0, mul1, low0, high0, low1,
                                high1, activeMask);
  RandSeedOffsetSelectWord(word, counter0, counter1, counter2, counter3, element, one, two, activeMask);
}

// Vectorized seeded Rand for 32-bit outputs. offset holds the absolute element index, so the counter and word
// are derived per lane exactly like RandSeedOffsetDenseScalarCompute; the scalar random stream stays unchanged.
// Randn stays on the SIMT path because its Box-Muller differs bit-wise from the vector version.
template <typename T>
__simd_vf__ inline void RandSeedOffsetVectorCompute(__ubuf__ T *dstUb, __ubuf__ int32_t *offsetUb, const int64_t seed,
                                                    const uint32_t size) {
  constexpr bool kIsInteger = std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>;
  static_assert(kIsInteger || std::is_same_v<T, float>, "RandSeedOffsetVectorCompute only supports 32-bit outputs");
  constexpr uint32_t kOneRepeatSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));
  const uint32_t repeatTimes = size / kOneRepeatSize;
  const uint32_t seedLow = static_cast<uint32_t>(static_cast<uint64_t>(seed));
  const uint32_t seedHigh = static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U);
  Reg::RegTensor<uint32_t> word, mantissaMask, exponentMask, one, two, mul0, mul1;
  Reg::Duplicate(mul0, RAND_PHILOX_MUL0);
  Reg::Duplicate(mul1, RAND_PHILOX_MUL1);
  Reg::Duplicate(one, 1U);
  Reg::Duplicate(two, 2U);
  if constexpr (!kIsInteger) {
    Reg::Duplicate(mantissaMask, 0x7FFFFFU);
    Reg::Duplicate(exponentMask, 127U << 23U);
  }
  uint32_t activeCount = kOneRepeatSize;
  Reg::MaskReg activeMask = Reg::UpdateMask<uint32_t>(activeCount);
  for (uint32_t repeat = 0; repeat < repeatTimes; ++repeat) {
    const uint32_t indexBase = repeat * kOneRepeatSize;
    RandSeedOffsetPhiloxWords(word, offsetUb, indexBase, seedLow, seedHigh, mul0, mul1, one, two, activeMask);
    RandSeedOffsetStoreWord<T>(dstUb, indexBase, word, mantissaMask, exponentMask, activeMask);
  }
}

// Word-generation half of the vectorized seeded Rand for 16-bit outputs: the per-lane counter/word derivation is
// identical to RandSeedOffsetVectorCompute, but the words land in a uint32 scratch buffer so the caller can reuse
// RandDenseUniformB16Cast. That keeps non-dense 16-bit Rand off the per-element SIMT path while producing the same
// words as RandConvertUniformWord would.
__simd_vf__ inline void RandSeedOffsetVectorWordCompute(__ubuf__ uint32_t *wordUb, __ubuf__ int32_t *offsetUb,
                                                        const int64_t seed, const uint32_t size) {
  constexpr uint32_t kOneRepeatSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));
  const uint32_t repeatTimes = size / kOneRepeatSize;
  const uint32_t seedLow = static_cast<uint32_t>(static_cast<uint64_t>(seed));
  const uint32_t seedHigh = static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U);
  Reg::RegTensor<uint32_t> word, one, two, mul0, mul1;
  Reg::Duplicate(mul0, RAND_PHILOX_MUL0);
  Reg::Duplicate(mul1, RAND_PHILOX_MUL1);
  Reg::Duplicate(one, 1U);
  Reg::Duplicate(two, 2U);
  uint32_t activeCount = kOneRepeatSize;
  Reg::MaskReg activeMask = Reg::UpdateMask<uint32_t>(activeCount);
  for (uint32_t repeat = 0; repeat < repeatTimes; ++repeat) {
    const uint32_t indexBase = repeat * kOneRepeatSize;
    RandSeedOffsetPhiloxWords(word, offsetUb, indexBase, seedLow, seedHigh, mul0, mul1, one, two, activeMask);
    Reg::StoreAlign<uint32_t>(wordUb + indexBase, word, activeMask);
  }
}

#endif  // __ASCENDC_API_REGBASE_RANDOM_VECTOR_H__
