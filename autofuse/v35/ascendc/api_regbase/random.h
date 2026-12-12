/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_RANDOM_H__
#define __ASCENDC_API_REGBASE_RANDOM_H__

#include <type_traits>

#include <limits>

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
using AscendC::Internal::RAND_PHILOX_ROUNDS;
using AscendC::Internal::RAND_PHILOX_SEGMENT_SIZE;
using AscendC::Internal::RAND_THREAD_NUM;
using AscendC::Internal::RAND_TWO_PI;
using AscendC::Internal::RandConvertFloat;
using AscendC::Internal::RandConvertUniform;
using AscendC::Internal::RandConvertUniformWord;
using AscendC::Internal::RandPhilox4x32;
using AscendC::Internal::RandPhiloxRound;
using AscendC::Internal::RandUniform;

template <typename T, bool kIsRandn>
__simt_callee__ __aicore__ inline void RandSeedOffsetDenseScalarCompute(const int64_t seed, const uint32_t element,
                                                                        __ubuf__ T *dst, const uint32_t index);

template <typename T, bool kSeedIsScalar, bool kIsRandn>
__simt_vf__ __aicore__ LAUNCH_BOUND(RAND_THREAD_NUM) inline void RandSeedOffsetSimtCompute(
    __ubuf__ T *dst, __ubuf__ int64_t *seed, __ubuf__ int32_t *offset, int64_t seedScalar, const int64_t total_num) {
  for (int64_t i = threadIdx.x; i < total_num; i += blockDim.x) {
    const int64_t seedVal = kSeedIsScalar ? seedScalar : seed[i];
    const uint32_t element = static_cast<uint32_t>(offset[i]);
    RandSeedOffsetDenseScalarCompute<T, kIsRandn>(seedVal, element, dst, static_cast<uint32_t>(i));
  }
}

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

// Dense streams derive the counter and word from the absolute element index instead of the per-element offset.
template <typename T, bool kIsRandn>
__simt_callee__ __aicore__ inline void RandSeedOffsetDenseScalarCompute(const int64_t seed, const uint32_t element,
                                                                        __ubuf__ T *dst, const uint32_t index) {
  constexpr uint32_t kElementsPerCounter = kIsRandn ? 2U : 4U;
  const uint32_t key[2] = {static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFU),
                           static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U)};
  const uint32_t counter[4] = {element / kElementsPerCounter, 0U, 0U, 0U};
  uint32_t results[4] = {0U, 0U, 0U, 0U};
  RandPhilox4x32(key, counter, results);
  if constexpr (std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>) {
    dst[index] = static_cast<T>(results[kIsRandn ? (element % 2U) * 2U : element % 4U]);
  } else if constexpr (kIsRandn) {
    const uint32_t uniformWord = (element % 2U) * 2U;
    const float uniform = RandUniform(results[uniformWord]);
    const float clamped_uniform = uniform < RAND_NORMAL_MIN_UNIFORM ? RAND_NORMAL_MIN_UNIFORM : uniform;
    const float uniform_x = AscendC::Simt::Sqrt(-2.0F * AscendC::Simt::Log(clamped_uniform));
    const float uniform_y = AscendC::Simt::Cos(RAND_TWO_PI * RandUniform(results[uniformWord + 1U]));
    dst[index] = RandConvertFloat<T>(uniform_x * uniform_y);
  } else {
    dst[index] = RandConvertUniformWord<T>(results[element % 4U]);
  }
}

template <typename T, bool kIsRandn>
__simt_vf__ __aicore__ LAUNCH_BOUND(RAND_THREAD_NUM) inline void RandSeedOffsetDenseSimtCompute(
    __ubuf__ T *dst, const int64_t seed, const uint32_t elementBase, const uint32_t size) {
  for (uint32_t index = threadIdx.x; index < size; index += blockDim.x) {
    RandSeedOffsetDenseScalarCompute<T, kIsRandn>(seed, elementBase + index, dst, index);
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

template <typename T, bool kSeedIsScalar, bool kIsRandn>
__aicore__ inline void RandSeedOffsetImpl(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<int64_t> &seed,
                                          const int64_t seedScalar, const AscendC::LocalTensor<int32_t> &offset,
                                          const AscendC::LocalTensor<uint8_t> &tmpBuf, const uint32_t size) {
  (void)tmpBuf;
  AscendC::Simt::VF_CALL<RandSeedOffsetSimtCompute<T, kSeedIsScalar, kIsRandn>>(
      AscendC::Simt::Dim3(RAND_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(),
      kSeedIsScalar ? (__ubuf__ int64_t *)nullptr : (__ubuf__ int64_t *)seed.GetPhyAddr(),
      (__ubuf__ int32_t *)offset.GetPhyAddr(), seedScalar, static_cast<int64_t>(size));
}

template <typename T, bool kIsRandn>
__simt_vf__ __aicore__ LAUNCH_BOUND(RAND_THREAD_NUM) inline void RandFixedSimtCompute(__ubuf__ T *dst,
                                                                                      const int64_t total_num) {
  for (int64_t i = threadIdx.x; i < total_num; i += blockDim.x) {
    const uint32_t key[2] = {0U, 0U};
    const uint32_t counter[4] = {static_cast<uint32_t>(i), 0U, 0U, 0U};
    uint32_t results[4] = {0U, 0U, 0U, 0U};
    RandPhilox4x32(key, counter, results);
    if constexpr (std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>) {
      dst[i] = static_cast<T>(results[0]);
    } else if constexpr (kIsRandn) {
      const float uniform = RandUniform(results[0]);
      const float clamped_uniform = uniform < RAND_NORMAL_MIN_UNIFORM ? RAND_NORMAL_MIN_UNIFORM : uniform;
      const float uniform_x = AscendC::Simt::Sqrt(-2.0F * AscendC::Simt::Log(clamped_uniform));
      const float uniform_y = AscendC::Simt::Cos(RAND_TWO_PI * RandUniform(results[1]));
      dst[i] = RandConvertFloat<T>(uniform_x * uniform_y);
    } else {
      dst[i] = RandConvertUniform<T>(RandUniform(results[0]));
    }
  }
}

/**
 * @brief Rand - unified random number generation using AscendC PhiloxRandom API
 * Uses fixed philoxKey = {0, 0} and philoxCounter = {0, 0, 0, 0} for continuous mode
 * Supports uint32_t, int32_t, half, bfloat16_t and float data types
 *
 * @tparam T data type, supports uint32_t, int32_t, half, bfloat16_t and float
 * @param dst output tensor
 * @param size number of elements to generate
 */
template <typename T>
inline __aicore__ void Rand(const AscendC::LocalTensor<T> &dst, const uint32_t size) {
  if constexpr (std::is_same_v<T, float>) {
    AscendC::PhiloxKey philoxKey = {0, 0};
    AscendC::PhiloxCounter philoxCounter = {0, 0, 0, 0};
    AscendC::PhiloxRandom<10>(dst, philoxKey, philoxCounter, size);
  } else if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
    AscendC::Simt::VF_CALL<RandFixedSimtCompute<T, false>>(AscendC::Simt::Dim3(RAND_THREAD_NUM),
                                                           (__ubuf__ T *)dst.GetPhyAddr(), static_cast<int64_t>(size));
  } else {
    AscendC::PhiloxKey philoxKey = {0, 0};
    AscendC::PhiloxCounter philoxCounter = {0, 0, 0, 0};
    AscendC::PhiloxRandom<10>(dst, philoxKey, philoxCounter, size);
  }
}

/**
 * @brief Randn - generate fixed-seed normal random numbers
 * Uses key={0, 0} and offset={i, 0, 0, 0}. uint32_t/int32_t emit raw Philox
 * words, while floating-point types use the SIMT normal path.
 */
template <typename T>
inline __aicore__ void Randn(const AscendC::LocalTensor<T> &dst, const uint32_t size) {
  if constexpr (!std::is_same_v<T, uint32_t> && !std::is_same_v<T, int32_t>) {
    AscendC::Simt::VF_CALL<RandFixedSimtCompute<T, true>>(AscendC::Simt::Dim3(RAND_THREAD_NUM),
                                                          (__ubuf__ T *)dst.GetPhyAddr(), static_cast<int64_t>(size));
    return;
  }
  Rand(dst, size);
}

template <typename T>
__aicore__ inline void RandSeedOffset(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<int64_t> &seed,
                                      const AscendC::LocalTensor<int32_t> &offset,
                                      const AscendC::LocalTensor<uint8_t> &tmpBuf, const uint32_t size) {
  RandSeedOffsetImpl<T, false, false>(dst, seed, 0, offset, tmpBuf, size);
}

template <typename T>
__aicore__ inline void RandSeedOffset(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                      const AscendC::LocalTensor<int32_t> &offset,
                                      const AscendC::LocalTensor<uint8_t> &tmpBuf, const uint32_t size) {
  AscendC::LocalTensor<int64_t> emptySeed;
  RandSeedOffsetImpl<T, true, false>(dst, emptySeed, seed, offset, tmpBuf, size);
}

template <typename T, uint32_t kSegmentSize = RAND_PHILOX_SEGMENT_SIZE>
__aicore__ inline void RandSeedOffsetDense(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                           const AscendC::LocalTensor<int32_t> &offset, const uint32_t size) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>,
                "RandSeedOffsetDense without tmp buffer only supports 32-bit output types");
  // 16 elements are 64B (32-bit) or 32B (16-bit), so every segment starts on a 32-byte UB boundary
  // required by Reg::StoreAlign; 4 also aligns the counter.
  static_assert(kSegmentSize > 0U && kSegmentSize % 16U == 0U && kSegmentSize <= std::numeric_limits<uint16_t>::max(),
                "RandSeedOffsetDense segment size must be a positive multiple of 16 within [1, 65535]");

  const AscendC::PhiloxKey philoxKey = {
      static_cast<uint32_t>(static_cast<uint64_t>(seed)),
      static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U),
  };
  ASCENDC_ASSERT((size > 0U), { KERNEL_LOG(KERNEL_ERROR, "RandSeedOffsetDense size must be positive, got %u", size); });
  // offset holds the absolute element index of the tile start; one counter feeds four uniforms.
  // codegen keeps the offset Arange in the root graph, so ArangeApiCall materializes it with scalar
  // SetValue and this GetValue stays on the S pipe; no explicit V_S is required here.
  const uint32_t elementBase = static_cast<uint32_t>(offset.GetValue(0));
  if (elementBase % 4U != 0U) {
    // Misaligned starts cannot reuse the official counter-aligned path without breaking vector store alignment.
    AscendC::Simt::VF_CALL<RandSeedOffsetDenseSimtCompute<T, false>>(
        AscendC::Simt::Dim3(RAND_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), seed, elementBase, size);
    return;
  }
  // PhiloxRandom caps count at uint16_t; split longer tiles into counter-aligned segments so the stream stays
  // identical to a single call (each element still derives counter from its absolute index).
  for (uint32_t seg = 0U; seg < size; seg += kSegmentSize) {
    const uint32_t segSize = (size - seg) < kSegmentSize ? (size - seg) : kSegmentSize;
    const AscendC::PhiloxCounter philoxCounter = {(elementBase + seg) / 4U, 0U, 0U, 0U};
    AscendC::PhiloxRandom<10>(dst[seg], philoxKey, philoxCounter, static_cast<uint16_t>(segSize));
  }
}

template <typename T, uint32_t kSegmentSize = RAND_PHILOX_SEGMENT_SIZE>
__aicore__ inline void RandSeedOffsetDense(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                           const AscendC::LocalTensor<int32_t> &offset,
                                           const AscendC::LocalTensor<uint8_t> &tmpBuf, const uint32_t size) {
  static_assert(std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>,
                "RandSeedOffsetDense with tmp buffer only supports 16-bit output types");
  // 16 elements are 64B (32-bit) or 32B (16-bit), so every segment starts on a 32-byte UB boundary
  // required by Reg::StoreAlign; 4 also aligns the counter.
  static_assert(kSegmentSize > 0U && kSegmentSize % 16U == 0U && kSegmentSize <= std::numeric_limits<uint16_t>::max(),
                "RandSeedOffsetDense segment size must be a positive multiple of 16 within [1, 65535]");

  const AscendC::PhiloxKey philoxKey = {
      static_cast<uint32_t>(static_cast<uint64_t>(seed)),
      static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U),
  };
  ASCENDC_ASSERT((size > 0U), { KERNEL_LOG(KERNEL_ERROR, "RandSeedOffsetDense size must be positive, got %u", size); });
  // offset holds the absolute element index of the tile start; one counter feeds four uniforms.
  const uint32_t elementBase = static_cast<uint32_t>(offset.GetValue(0));
  if (elementBase % 4U != 0U) {
    AscendC::Simt::VF_CALL<RandSeedOffsetDenseSimtCompute<T, false>>(
        AscendC::Simt::Dim3(RAND_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), seed, elementBase, size);
    return;
  }
  AscendC::LocalTensor<uint32_t> wordTensor = tmpBuf.template ReinterpretCast<uint32_t>();
  for (uint32_t seg = 0U; seg < size; seg += kSegmentSize) {
    const uint32_t segSize = (size - seg) < kSegmentSize ? (size - seg) : kSegmentSize;
    const AscendC::PhiloxCounter philoxCounter = {(elementBase + seg) / 4U, 0U, 0U, 0U};
    AscendC::PhiloxRandom<10>(wordTensor[seg], philoxKey, philoxCounter, static_cast<uint16_t>(segSize));
    // The 16-bit cast loop uses a uint16_t induction variable, so keep it within one segment as well.
    RandDenseUniformB16Cast<T>((__ubuf__ T *)dst[seg].GetPhyAddr(), (__ubuf__ uint32_t *)wordTensor[seg].GetPhyAddr(),
                               segSize);
  }
}

template <typename T, uint32_t kSegmentSize = RAND_PHILOX_SEGMENT_SIZE>
__aicore__ inline void RandnSeedOffsetDense(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                            const AscendC::LocalTensor<int32_t> &offset, const uint32_t size) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>,
                "RandnSeedOffsetDense without tmp buffer only supports 32-bit output types");
  // 16 elements are 64B (32-bit) or 32B (16-bit), so every segment starts on a 32-byte UB boundary
  // required by Reg::StoreAlign; 2 also aligns the counter.
  static_assert(kSegmentSize > 0U && kSegmentSize % 16U == 0U && kSegmentSize <= std::numeric_limits<uint16_t>::max(),
                "RandnSeedOffsetDense segment size must be a positive multiple of 16 within [1, 65535]");

  const AscendC::PhiloxKey philoxKey = {
      static_cast<uint32_t>(static_cast<uint64_t>(seed)),
      static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U),
  };
  ASCENDC_ASSERT((size > 0U),
                 { KERNEL_LOG(KERNEL_ERROR, "RandnSeedOffsetDense size must be positive, got %u", size); });
  // offset holds the absolute element index of the tile start; one counter feeds two normals.
  const uint32_t elementBase = static_cast<uint32_t>(offset.GetValue(0));
  if (elementBase % 2U != 0U) {
    AscendC::Simt::VF_CALL<RandSeedOffsetDenseSimtCompute<T, true>>(
        AscendC::Simt::Dim3(RAND_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), seed, elementBase, size);
    return;
  }
  // One counter feeds two normals; segment on RAND_PHILOX_SEGMENT_SIZE (a multiple of 2) so each segment keeps
  // the same counter derivation as the unsegmented call.
  for (uint32_t seg = 0U; seg < size; seg += kSegmentSize) {
    const uint32_t segSize = (size - seg) < kSegmentSize ? (size - seg) : kSegmentSize;
    asc_vf_call<RandDenseNormalCompute<T>>((__ubuf__ T *)dst[seg].GetPhyAddr(), segSize, (elementBase + seg) / 2U,
                                           seed);
  }
}

template <typename T, uint32_t kSegmentSize = RAND_PHILOX_SEGMENT_SIZE>
__aicore__ inline void RandnSeedOffsetDense(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                            const AscendC::LocalTensor<int32_t> &offset,
                                            const AscendC::LocalTensor<uint8_t> &tmpBuf, const uint32_t size) {
  static_assert(std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>,
                "RandnSeedOffsetDense with tmp buffer only supports 16-bit output types");
  // 16 elements are 64B (32-bit) or 32B (16-bit), so every segment starts on a 32-byte UB boundary
  // required by Reg::StoreAlign; 2 also aligns the counter.
  static_assert(kSegmentSize > 0U && kSegmentSize % 16U == 0U && kSegmentSize <= std::numeric_limits<uint16_t>::max(),
                "RandnSeedOffsetDense segment size must be a positive multiple of 16 within [1, 65535]");

  ASCENDC_ASSERT((size > 0U),
                 { KERNEL_LOG(KERNEL_ERROR, "RandnSeedOffsetDense size must be positive, got %u", size); });
  // offset holds the absolute element index of the tile start; one counter feeds two normals.
  const uint32_t elementBase = static_cast<uint32_t>(offset.GetValue(0));
  if (elementBase % 2U != 0U) {
    AscendC::Simt::VF_CALL<RandSeedOffsetDenseSimtCompute<T, true>>(
        AscendC::Simt::Dim3(RAND_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), seed, elementBase, size);
    return;
  }
  auto floatTensor = tmpBuf.template ReinterpretCast<float>();
  for (uint32_t seg = 0U; seg < size; seg += kSegmentSize) {
    const uint32_t segSize = (size - seg) < kSegmentSize ? (size - seg) : kSegmentSize;
    asc_vf_call<RandDenseNormalCompute<float>>((__ubuf__ float *)floatTensor[seg].GetPhyAddr(), segSize,
                                               (elementBase + seg) / 2U, seed);
    asc_vf_call<RandDenseNormalB16Cast<T>>((__ubuf__ T *)dst[seg].GetPhyAddr(),
                                           (__ubuf__ float *)floatTensor[seg].GetPhyAddr(), segSize);
  }
}

template <typename T>
__aicore__ inline void RandnSeedOffset(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<int64_t> &seed,
                                       const AscendC::LocalTensor<int32_t> &offset,
                                       const AscendC::LocalTensor<uint8_t> &tmpBuf, const uint32_t size) {
  RandSeedOffsetImpl<T, false, true>(dst, seed, 0, offset, tmpBuf, size);
}

template <typename T>
__aicore__ inline void RandnSeedOffset(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                       const AscendC::LocalTensor<int32_t> &offset,
                                       const AscendC::LocalTensor<uint8_t> &tmpBuf, const uint32_t size) {
  AscendC::LocalTensor<int64_t> emptySeed;
  RandSeedOffsetImpl<T, true, true>(dst, emptySeed, seed, offset, tmpBuf, size);
}

#endif  // __ASCENDC_API_REGBASE_RANDOM_H__
