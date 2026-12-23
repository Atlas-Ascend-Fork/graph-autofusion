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

#include <cstdint>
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

// Register-level implementations live in random_vector.h, which codegen emits before this header. These
// declarations keep the two headers order-independent: both are embedded verbatim into generated kernels.
template <typename T>
__simd_vf__ inline void RandSeedOffsetVectorCompute(__ubuf__ T *dstUb, __ubuf__ int32_t *offsetUb, const int64_t seed,
                                                    const uint32_t size);
__simd_vf__ inline void RandSeedOffsetVectorWordCompute(__ubuf__ uint32_t *wordUb, __ubuf__ int32_t *offsetUb,
                                                        const int64_t seed, const uint32_t size);
template <typename T>
__simd_vf__ inline void RandDenseNormalCompute(__ubuf__ T *dstUb, const uint32_t size, const uint32_t offsetBase,
                                               const int64_t seed);
template <typename T>
__simd_vf__ inline void RandDenseNormalB16Cast(__ubuf__ T *dstUb, __ubuf__ float *srcUb, const uint32_t size);
template <typename T>
__aicore__ inline void RandDenseUniformB16Cast(__ubuf__ T *dstUb, __ubuf__ uint32_t *wordUb, const uint32_t size);

template <typename T, bool kSeedIsScalar, bool kIsRandn>
__simt_vf__ __aicore__ LAUNCH_BOUND(RAND_THREAD_NUM) inline void RandSeedOffsetSimtCompute(
    __ubuf__ T *dst, __ubuf__ int64_t *seed, __ubuf__ int32_t *offset, int64_t seedScalar, const int64_t total_num) {
  for (int64_t i = threadIdx.x; i < total_num; i += blockDim.x) {
    const int64_t seedVal = kSeedIsScalar ? seedScalar : seed[i];
    const uint32_t element = static_cast<uint32_t>(offset[i]);
    RandSeedOffsetDenseScalarCompute<T, kIsRandn>(seedVal, element, dst, static_cast<uint32_t>(i));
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

__aicore__ inline void RandSeedOffsetDenseRowEnsureVtoS() {
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
  AscendC::PipeBarrier<PIPE_ALL>();
#else
  const int32_t event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));
  AscendC::SetFlag<AscendC::HardEvent::V_S>(event_id);
  AscendC::WaitFlag<AscendC::HardEvent::V_S>(event_id);
#endif
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(RAND_THREAD_NUM) inline void RandSeedOffsetDenseRowSimtFallback(
    __ubuf__ T *dst, __ubuf__ int32_t *offset, const int64_t seed, const uint32_t size) {
  for (uint32_t index = threadIdx.x; index < size; index += blockDim.x) {
    RandSeedOffsetDenseScalarCompute<T, false>(seed, static_cast<uint32_t>(offset[index]), dst, index);
  }
}

template <typename T>
__aicore__ inline void RandSeedOffsetDenseRowFallback(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                                      const AscendC::LocalTensor<int32_t> &offset,
                                                      const uint32_t size) {
  AscendC::Simt::VF_CALL<RandSeedOffsetDenseRowSimtFallback<T>>(AscendC::Simt::Dim3(RAND_THREAD_NUM),
                                                                (__ubuf__ T *)dst.GetPhyAddr(),
                                                                (__ubuf__ int32_t *)offset.GetPhyAddr(), seed, size);
}

template <typename T>
__aicore__ inline void RandSeedOffsetDenseRowFallbackByShape(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                                             const AscendC::LocalTensor<int32_t> &offset,
                                                             const uint32_t rowLen, const uint32_t rowCount) {
  const uint64_t totalCount = static_cast<uint64_t>(rowCount) * rowLen;
  ASCENDC_ASSERT((totalCount <= std::numeric_limits<uint32_t>::max()), {
    KERNEL_LOG(KERNEL_ERROR, "RandSeedOffsetDenseRow total count must fit in uint32_t, got %llu",
               static_cast<unsigned long long>(totalCount));
  });
  RandSeedOffsetDenseRowFallback<T>(dst, seed, offset, static_cast<uint32_t>(totalCount));
}

__aicore__ inline bool IsRandSeedOffsetDenseRowParamsValid(const uint32_t elementBase, const uint32_t rowLen,
                                                           const uint32_t rowCount, const uint32_t rowStride) {
  if (elementBase % 4U != 0U || rowLen == 0U || rowCount == 0U || rowLen > 0xFFFFU || rowCount > 0xFFFFU ||
      rowLen % 4U != 0U || rowStride % 4U != 0U || rowStride < rowLen) {
    return false;
  }
  const uint64_t maxElement =
      static_cast<uint64_t>(elementBase) + static_cast<uint64_t>(rowCount - 1U) * rowStride + rowLen - 1U;
  if (maxElement > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  const uint64_t maxCounter = static_cast<uint64_t>(elementBase / 4U) +
                              static_cast<uint64_t>(rowCount - 1U) * (rowStride / 4U) + (rowLen / 4U - 1U);
  if (maxCounter > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  // One-row / contiguous multi-row PhiloxRandom takes a uint16_t element count.
  if ((rowCount == 1U || rowStride == rowLen) && static_cast<uint64_t>(rowCount) * rowLen > 0xFFFFU) {
    return false;
  }
  return true;
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(RAND_THREAD_NUM) inline void RandSeedOffsetSimtTailCompute(
    __ubuf__ T *dst, __ubuf__ int32_t *offset, const int64_t seed, const uint32_t begin, const uint32_t size) {
  for (uint32_t index = begin + threadIdx.x; index < size; index += blockDim.x) {
    RandSeedOffsetDenseScalarCompute<T, false>(seed, static_cast<uint32_t>(offset[index]), dst, index);
  }
}

template <typename T, bool kSeedIsScalar, bool kIsRandn>
__aicore__ inline void RandSeedOffsetImpl(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<int64_t> &seed,
                                          const int64_t seedScalar, const AscendC::LocalTensor<int32_t> &offset,
                                          const AscendC::LocalTensor<uint8_t> &tmpBuf, const uint32_t size) {
  (void)tmpBuf;
  __ubuf__ T *dstUb = (__ubuf__ T *)dst.GetPhyAddr();
  __ubuf__ int32_t *offsetUb = (__ubuf__ int32_t *)offset.GetPhyAddr();
  if constexpr (kSeedIsScalar && !kIsRandn &&
                (std::is_same_v<T, float> || std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>)) {
    constexpr uint32_t kOneRepeatSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));
    constexpr uint64_t kVectorAlign = 32U;
    const bool isAligned = reinterpret_cast<uintptr_t>(dstUb) % kVectorAlign == 0U &&
                           reinterpret_cast<uintptr_t>(offsetUb) % kVectorAlign == 0U;
    if (size >= kOneRepeatSize && isAligned) {
      const uint32_t vectorCount = (size / kOneRepeatSize) * kOneRepeatSize;
      asc_vf_call<RandSeedOffsetVectorCompute<T>>(dstUb, offsetUb, seedScalar, size);
      if (vectorCount < size) {
        AscendC::Simt::VF_CALL<RandSeedOffsetSimtTailCompute<T>>(AscendC::Simt::Dim3(RAND_THREAD_NUM), dstUb, offsetUb,
                                                                 seedScalar, vectorCount, size);
      }
      return;
    }
  }
  if constexpr (kSeedIsScalar && !kIsRandn && (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>)) {
    // 16-bit outputs reuse the 32-bit word generator and the dense-path b16 cast, keeping the non-dense seeded
    // stream identical to RandConvertUniformWord on the SIMT path while avoiding the per-element scalar loop.
    constexpr uint32_t kOneRepeatSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));
    constexpr uint64_t kVectorAlign = 32U;
    __ubuf__ uint32_t *wordUb = (__ubuf__ uint32_t *)tmpBuf.GetPhyAddr();
    const bool isAligned = tmpBuf.GetSize() >= static_cast<uint64_t>(size) * sizeof(uint32_t) &&
                           reinterpret_cast<uintptr_t>(dstUb) % kVectorAlign == 0U &&
                           reinterpret_cast<uintptr_t>(wordUb) % kVectorAlign == 0U &&
                           reinterpret_cast<uintptr_t>(offsetUb) % kVectorAlign == 0U;
    if (size >= kOneRepeatSize && isAligned) {
      const uint32_t vectorCount = (size / kOneRepeatSize) * kOneRepeatSize;
      asc_vf_call<RandSeedOffsetVectorWordCompute>(wordUb, offsetUb, seedScalar, vectorCount);
      RandDenseUniformB16Cast<T>(dstUb, wordUb, vectorCount);
      if (vectorCount < size) {
        AscendC::Simt::VF_CALL<RandSeedOffsetSimtTailCompute<T>>(AscendC::Simt::Dim3(RAND_THREAD_NUM), dstUb, offsetUb,
                                                                 seedScalar, vectorCount, size);
      }
      return;
    }
  }
  AscendC::Simt::VF_CALL<RandSeedOffsetSimtCompute<T, kSeedIsScalar, kIsRandn>>(
      AscendC::Simt::Dim3(RAND_THREAD_NUM), dstUb,
      kSeedIsScalar ? (__ubuf__ int64_t *)nullptr : (__ubuf__ int64_t *)seed.GetPhyAddr(), offsetUb, seedScalar,
      static_cast<int64_t>(size));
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

template <typename T>
__aicore__ inline void RandSeedOffsetDenseRow(const AscendC::LocalTensor<T> &dst, const int64_t seed,
                                              const AscendC::LocalTensor<int32_t> &offset, const uint32_t rowLen,
                                              const uint32_t rowCount, const uint32_t rowStride) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>,
                "RandSeedOffsetDenseRow only supports 32-bit output types");
  if (rowLen == 0U || rowCount == 0U || offset.GetSize() == 0U) {
    return;
  }
  const int64_t rawBase = offset.GetValue(0);
  if (rawBase < 0 || static_cast<uint64_t>(rawBase) > std::numeric_limits<uint32_t>::max()) {
    RandSeedOffsetDenseRowFallbackByShape<T>(dst, seed, offset, rowLen, rowCount);
    return;
  }
  const uint32_t elementBase = static_cast<uint32_t>(rawBase);
  if (!IsRandSeedOffsetDenseRowParamsValid(elementBase, rowLen, rowCount, rowStride)) {
    RandSeedOffsetDenseRowFallbackByShape<T>(dst, seed, offset, rowLen, rowCount);
    return;
  }
  const AscendC::PhiloxKey philoxKey = {
      static_cast<uint32_t>(static_cast<uint64_t>(seed)),
      static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U),
  };
  const AscendC::PhiloxCounter philoxCounter = {elementBase / 4U, 0U, 0U, 0U};
  const AscendC::PhiloxRandomParams params = {rowStride, rowCount, rowLen};
  AscendC::PhiloxRandom<10>(dst, philoxKey, philoxCounter, params);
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
