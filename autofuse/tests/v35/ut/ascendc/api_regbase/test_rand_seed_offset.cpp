/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "test_api_utils.h"
#include "trigonometric_function_utils.h"
#include "tikicpulib.h"
#include "api_regbase/random_utils.h"
#include "api_regbase/random.h"

using namespace AscendC;

namespace {
constexpr uint32_t kMantissaMask = 0x7FFFFFU;
constexpr uint32_t kExponentMask = 127U << 23U;
constexpr float kMinUniform = 1e-7F;
constexpr float kTwoPi = 6.283185307179586F;

void PhiloxRound(uint32_t *counter, uint32_t *key) {
  const uint64_t res0 = static_cast<uint64_t>(0xD2511F53U) * counter[0];
  const uint64_t res1 = static_cast<uint64_t>(0xCD9E8D57U) * counter[2];
  const uint32_t res0Lo = static_cast<uint32_t>(res0);
  const uint32_t res0Hi = static_cast<uint32_t>(res0 >> 32U);
  const uint32_t res1Lo = static_cast<uint32_t>(res1);
  const uint32_t res1Hi = static_cast<uint32_t>(res1 >> 32U);
  counter[0] = res1Hi ^ counter[1] ^ key[0];
  counter[1] = res1Lo;
  counter[2] = res0Hi ^ counter[3] ^ key[1];
  counter[3] = res0Lo;
}

uint32_t GoldenPhiloxWord(int64_t seed, uint32_t offset, uint32_t word) {
  uint32_t key[2] = {static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFU),
                     static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U)};
  uint32_t counter[4] = {offset, 0U, 0U, 0U};
  for (uint32_t i = 0; i < 10U; ++i) {
    PhiloxRound(counter, key);
    key[0] += 0x9E3779B9U;
    key[1] += 0xBB67AE85U;
  }
  return counter[word];
}

template <typename T>
void CheckRandnStatistics(const std::vector<T> &result) {
  double sum = 0.0;
  for (const auto value : result) {
    sum += static_cast<double>(value);
  }
  const double mean = sum / static_cast<double>(result.size());
  double square_sum = 0.0;
  for (const auto value : result) {
    const double diff = static_cast<double>(value) - mean;
    square_sum += diff * diff;
  }
  const double variance = square_sum / static_cast<double>(result.size());
  EXPECT_NEAR(mean, 0.0, 0.2);
  EXPECT_NEAR(variance, 1.0, 0.2);
}

float GoldenRand(int64_t seed, uint32_t offset) {
  union FloatBits {
    uint32_t bits;
    float value;
  };
  FloatBits floatBits = {(GoldenPhiloxWord(seed, offset, 0U) & kMantissaMask) | kExponentMask};
  return floatBits.value - 1.0F;
}

float GoldenRandFromWord(const uint32_t word) {
  union FloatBits {
    uint32_t bits;
    float value;
  };
  FloatBits floatBits = {(word & kMantissaMask) | kExponentMask};
  return floatBits.value - 1.0F;
}

float GoldenRandn(int64_t seed, uint32_t offset) {
  const float uniformX = std::max(GoldenRand(seed, offset), kMinUniform);
  const float uniformY = GoldenRandFromWord(GoldenPhiloxWord(seed, offset, 1U));
  return std::sqrt(-2.0F * std::log(uniformX)) * std::cos(kTwoPi * uniformY);
}

uint32_t GoldenRandWord(int64_t seed, uint32_t element) {
  return GoldenPhiloxWord(seed, element / 4U, element % 4U);
}

template <typename T>
float GoldenRandElement(int64_t seed, uint32_t element) {
  const uint32_t word = GoldenRandWord(seed, element);
  if constexpr (std::is_same_v<T, half>) {
    union HalfBits {
      uint16_t bits;
      half value;
    };
    const HalfBits half_bits = {static_cast<uint16_t>((word & 0x3FFU) | (15U << 10U))};
    return static_cast<float>(half_bits.value - static_cast<half>(1.0F));
  } else if constexpr (std::is_same_v<T, bfloat16_t>) {
    union Bfloat16Bits {
      uint16_t bits;
      bfloat16_t value;
    };
    const Bfloat16Bits bfloat16_bits = {static_cast<uint16_t>((word & 0x7FU) | (127U << 7U))};
    return static_cast<float>(bfloat16_bits.value - static_cast<bfloat16_t>(1.0F));
  } else {
    return GoldenRandFromWord(word);
  }
}

float GoldenRandnElement(int64_t seed, uint32_t element) {
  const uint32_t counter = element / 2U;
  const uint32_t uniformWord = (element % 2U) * 2U;
  const float uniform = std::max(GoldenRandFromWord(GoldenPhiloxWord(seed, counter, uniformWord)), kMinUniform);
  const float angle = GoldenRandFromWord(GoldenPhiloxWord(seed, counter, uniformWord + 1U));
  return std::sqrt(-2.0F * std::log(uniform)) * std::cos(kTwoPi * angle);
}

float GoldenVectorRand(const uint32_t element_index) {
  const uint32_t block_index = element_index / 4U;
  const uint32_t word_index = element_index % 4U;
  return GoldenRandFromWord(GoldenPhiloxWord(0, block_index, word_index));
}

template <typename T>
std::vector<T> RunRandnSeedOffset(int64_t seed, const std::vector<int32_t> &offset) {
  T *allocatedResult = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * offset.size() + 32U));
  const uintptr_t alignedAddress = (reinterpret_cast<uintptr_t>(allocatedResult) + 31U) & ~static_cast<uintptr_t>(31U);
  T *resultPtr = reinterpret_cast<T *>(alignedAddress);
  const uint32_t size = static_cast<uint32_t>(offset.size());
  const uint32_t aligned_size = (size + 15U) / 16U * 16U;
  auto kernel = [&] {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> dstBuf;
    TBuf<TPosition::VECCALC> seedBuf;
    TBuf<TPosition::VECCALC> offsetBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    tpipe.InitBuffer(dstBuf, sizeof(T) * size);
    tpipe.InitBuffer(seedBuf, sizeof(int64_t) * aligned_size);
    tpipe.InitBuffer(offsetBuf, sizeof(int32_t) * size);
    tpipe.InitBuffer(tmpBuf, TMP_UB_SIZE);
    LocalTensor<T> dst = dstBuf.Get<T>();
    LocalTensor<int64_t> seedTensor = seedBuf.Get<int64_t>();
    LocalTensor<int32_t> offsetTensor = offsetBuf.Get<int32_t>();
    LocalTensor<uint8_t> tmp = tmpBuf.Get<uint8_t>();
    for (uint32_t i = 0U; i < size; ++i) {
      seedTensor.SetValue(i, seed);
      offsetTensor.SetValue(i, offset[i]);
    }
    RandnSeedOffset(dst, seedTensor, offsetTensor, tmp, size);
    UbToGm(resultPtr, dst, size);
  };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  std::vector<T> result(resultPtr, resultPtr + size);
  AscendC::GmFree(allocatedResult);
  return result;
}

template <typename T>
std::vector<T> RunRandSeedOffset(int64_t seed, const std::vector<int32_t> &offset) {
  T *allocatedResult = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * offset.size() + 32U));
  const uintptr_t alignedAddress = (reinterpret_cast<uintptr_t>(allocatedResult) + 31U) & ~static_cast<uintptr_t>(31U);
  T *resultPtr = reinterpret_cast<T *>(alignedAddress);
  const uint32_t size = static_cast<uint32_t>(offset.size());
  auto kernel = [&] {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> dstBuf;
    TBuf<TPosition::VECCALC> offsetBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    tpipe.InitBuffer(dstBuf, sizeof(T) * size);
    tpipe.InitBuffer(offsetBuf, sizeof(int32_t) * size);
    tpipe.InitBuffer(tmpBuf, TMP_UB_SIZE);
    LocalTensor<T> dst = dstBuf.Get<T>();
    LocalTensor<int32_t> offsetTensor = offsetBuf.Get<int32_t>();
    LocalTensor<uint8_t> tmp = tmpBuf.Get<uint8_t>();
    for (uint32_t i = 0U; i < size; ++i) {
      offsetTensor.SetValue(i, offset[i]);
    }
    RandSeedOffset(dst, seed, offsetTensor, tmp, size);
    UbToGm(resultPtr, dst, size);
  };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  std::vector<T> result(resultPtr, resultPtr + size);
  AscendC::GmFree(allocatedResult);
  return result;
}

template <typename T, bool kIsRandn, uint32_t kSegmentSize = RAND_PHILOX_SEGMENT_SIZE>
std::vector<T> RunRandSeedOffsetDense(const int64_t seed, const uint32_t offset_base, const uint32_t size) {
  T *allocatedResult = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * size + 32U));
  const uintptr_t alignedAddress = (reinterpret_cast<uintptr_t>(allocatedResult) + 31U) & ~static_cast<uintptr_t>(31U);
  T *resultPtr = reinterpret_cast<T *>(alignedAddress);
  auto kernel = [seed, offset_base, size, resultPtr] {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> dstBuf;
    TBuf<TPosition::VECCALC> offsetBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    tpipe.InitBuffer(dstBuf, sizeof(T) * size);
    tpipe.InitBuffer(offsetBuf, sizeof(int32_t));
    tpipe.InitBuffer(tmpBuf, sizeof(float) * size);
    LocalTensor<T> dst = dstBuf.Get<T>();
    LocalTensor<int32_t> offsetTensor = offsetBuf.Get<int32_t>();
    LocalTensor<uint8_t> tmp = tmpBuf.Get<uint8_t>();
    offsetTensor.SetValue(0, static_cast<int32_t>(offset_base));
    if constexpr (kIsRandn) {
      if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        RandnSeedOffsetDense<T, kSegmentSize>(dst, seed, offsetTensor, tmp, size);
      } else {
        RandnSeedOffsetDense<T, kSegmentSize>(dst, seed, offsetTensor, size);
      }
    } else {
      if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
        RandSeedOffsetDense<T, kSegmentSize>(dst, seed, offsetTensor, tmp, size);
      } else {
        RandSeedOffsetDense<T, kSegmentSize>(dst, seed, offsetTensor, size);
      }
    }
    UbToGm(resultPtr, dst, size);
  };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  std::vector<T> result(resultPtr, resultPtr + size);
  AscendC::GmFree(allocatedResult);
  return result;
}

template <typename T>
std::vector<T> RunRandnScalarSeedOffset(int64_t seed, const std::vector<int32_t> &offset) {
  T *allocatedResult = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * offset.size() + 32U));
  const uintptr_t alignedAddress = (reinterpret_cast<uintptr_t>(allocatedResult) + 31U) & ~static_cast<uintptr_t>(31U);
  T *resultPtr = reinterpret_cast<T *>(alignedAddress);
  const uint32_t size = static_cast<uint32_t>(offset.size());
  auto kernel = [&] {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> dstBuf;
    TBuf<TPosition::VECCALC> offsetBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    tpipe.InitBuffer(dstBuf, sizeof(T) * size);
    tpipe.InitBuffer(offsetBuf, sizeof(int32_t) * size);
    tpipe.InitBuffer(tmpBuf, TMP_UB_SIZE);
    LocalTensor<T> dst = dstBuf.Get<T>();
    LocalTensor<int32_t> offsetTensor = offsetBuf.Get<int32_t>();
    LocalTensor<uint8_t> tmp = tmpBuf.Get<uint8_t>();
    for (uint32_t i = 0U; i < size; ++i) {
      offsetTensor.SetValue(i, offset[i]);
    }
    RandnSeedOffset(dst, seed, offsetTensor, tmp, size);
    UbToGm(resultPtr, dst, size);
  };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  std::vector<T> result(resultPtr, resultPtr + size);
  AscendC::GmFree(allocatedResult);
  return result;
}

float GoldenBfloat16(const float value) {
  union FloatBits {
    uint32_t bits;
    float value;
  };
  constexpr uint32_t kBfloat16RoundBias = 0x7FFFU;
  FloatBits input = {};
  input.value = value;
  const uint32_t rounded = input.bits + kBfloat16RoundBias + ((input.bits >> 16U) & 1U);
  FloatBits output = {rounded & 0xFFFF0000U};
  return output.value;
}

template <typename T>
std::vector<T> RunRandLegacy(const uint32_t size) {
  T *allocatedResult = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * size + 32U));
  const uintptr_t alignedAddress = (reinterpret_cast<uintptr_t>(allocatedResult) + 31U) & ~static_cast<uintptr_t>(31U);
  T *resultPtr = reinterpret_cast<T *>(alignedAddress);
  auto kernel = [size, resultPtr] {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> dstBuf;
    tpipe.InitBuffer(dstBuf, sizeof(T) * size);
    LocalTensor<T> dst = dstBuf.Get<T>();
    Rand(dst, size);
    UbToGm(resultPtr, dst, size);
  };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  std::vector<T> result(resultPtr, resultPtr + size);
  AscendC::GmFree(allocatedResult);
  return result;
}

template <typename T>
std::vector<T> RunRandnLegacy(const uint32_t size) {
  T *allocatedResult = static_cast<T *>(AscendC::GmAlloc(sizeof(T) * size + 32U));
  const uintptr_t alignedAddress = (reinterpret_cast<uintptr_t>(allocatedResult) + 31U) & ~static_cast<uintptr_t>(31U);
  T *resultPtr = reinterpret_cast<T *>(alignedAddress);
  auto kernel = [size, resultPtr] {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> dstBuf;
    tpipe.InitBuffer(dstBuf, sizeof(T) * size);
    LocalTensor<T> dst = dstBuf.Get<T>();
    Randn(dst, size);
    UbToGm(resultPtr, dst, size);
  };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  std::vector<T> result(resultPtr, resultPtr + size);
  AscendC::GmFree(allocatedResult);
  return result;
}

template <typename T>
float GoldenRandConverted(const uint32_t offset) {
  const float value = GoldenRand(0, offset);
  if constexpr (std::is_same_v<T, bfloat16_t>) {
    const float converted = GoldenBfloat16(value);
    return converted >= 1.0F ? 0.99609375F : converted;
  } else {
    const float converted = static_cast<float>(static_cast<T>(value));
    return converted >= 1.0F ? 0.99951171875F : converted;
  }
}

template <typename T>
float GoldenRandnConverted(const uint32_t offset) {
  const float value = GoldenRandn(0, offset);
  if constexpr (std::is_same_v<T, bfloat16_t>) {
    return GoldenBfloat16(value);
  } else {
    return static_cast<float>(static_cast<T>(value));
  }
}
}  // namespace

TEST(TestApiRandSeedOffset, RandMatchesHostGolden) {
  const int64_t seed = 42;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 17, 128, 4096, 129800};
  const uint32_t size = static_cast<uint32_t>(offset.size());
  float *allocatedResult = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size + 32U));
  const uintptr_t alignedAddress = (reinterpret_cast<uintptr_t>(allocatedResult) + 31U) & ~static_cast<uintptr_t>(31U);
  float *resultPtr = reinterpret_cast<float *>(alignedAddress);
  auto kernel = [&] {
    TPipe tpipe;
    TBuf<TPosition::VECCALC> dstBuf;
    TBuf<TPosition::VECCALC> offsetBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    tpipe.InitBuffer(dstBuf, sizeof(float) * size);
    tpipe.InitBuffer(offsetBuf, sizeof(int32_t) * size);
    tpipe.InitBuffer(tmpBuf, TMP_UB_SIZE);
    LocalTensor<float> dst = dstBuf.Get<float>();
    LocalTensor<int32_t> offsetTensor = offsetBuf.Get<int32_t>();
    LocalTensor<uint8_t> tmp = tmpBuf.Get<uint8_t>();
    for (uint32_t i = 0U; i < size; ++i) {
      offsetTensor.SetValue(i, offset[i]);
    }
    RandSeedOffset(dst, seed, offsetTensor, tmp, size);
    UbToGm(resultPtr, dst, size);
  };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  std::vector<float> result(resultPtr, resultPtr + size);
  AscendC::GmFree(allocatedResult);
  for (uint32_t i = 0U; i < size; ++i) {
    const uint32_t word = GoldenRandWord(seed, static_cast<uint32_t>(offset[i]));
    const float expect = GoldenRandFromWord(word);
    EXPECT_FLOAT_EQ(result[i], expect);
  }
}

TEST(TestApiRandSeedOffset, RandOutputsPhiloxWord) {
  const int64_t seed = -123456789123456789LL;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 7, 33};
  const auto result = RunRandSeedOffset<uint32_t>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    EXPECT_EQ(result[i], GoldenRandWord(seed, static_cast<uint32_t>(offset[i])));
  }
}

TEST(TestApiRandSeedOffset, RandExtremeSeedAndOffsetMatchHostGolden) {
  const std::vector<int64_t> seeds = {0, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};
  const std::vector<int32_t> offsets = {0, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()};
  for (const int64_t seed : seeds) {
    const auto result = RunRandSeedOffset<float>(seed, offsets);
    for (size_t i = 0U; i < offsets.size(); ++i) {
      EXPECT_FLOAT_EQ(result[i], GoldenRandElement<float>(seed, static_cast<uint32_t>(offsets[i])));
    }
  }
}

TEST(TestApiRandSeedOffset, RandInt32MatchesHostGolden) {
  const int64_t seed = -123456789123456789LL;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 7, 33};
  const auto result = RunRandSeedOffset<int32_t>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    EXPECT_EQ(result[i], static_cast<int32_t>(GoldenRandWord(seed, static_cast<uint32_t>(offset[i]))));
  }
}

TEST(TestApiRandSeedOffset, RandAcrossVectorRepeatBoundariesMatchesHostGolden) {
  const int64_t seed = -987654321987654321LL;
  std::vector<int32_t> offset(129);
  for (size_t i = 0U; i < offset.size(); ++i) {
    offset[i] = static_cast<int32_t>(i);
  }
  const auto uint32Result = RunRandSeedOffset<uint32_t>(seed, offset);
  const auto floatResult = RunRandSeedOffset<float>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    const uint32_t word = GoldenRandWord(seed, static_cast<uint32_t>(offset[i]));
    EXPECT_EQ(uint32Result[i], word);
    EXPECT_FLOAT_EQ(floatResult[i], GoldenRandFromWord(word));
  }
}

TEST(TestApiRandSeedOffset, RandAcrossFullVectorBlockMatchesHostGolden) {
  const int64_t seed = -987654321987654321LL;
  constexpr uint32_t kSize = 257U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(index);
  }
  const auto uint32Result = RunRandSeedOffset<uint32_t>(seed, offset);
  const auto floatResult = RunRandSeedOffset<float>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const uint32_t word = GoldenRandWord(seed, static_cast<uint32_t>(offset[index]));
    EXPECT_EQ(uint32Result[index], word);
    EXPECT_FLOAT_EQ(floatResult[index], GoldenRandFromWord(word));
  }
}

TEST(TestApiRandSeedOffset, RandAcrossVectorGroupsMatchesHostGolden) {
  const int64_t seed = -987654321987654321LL;
  constexpr uint32_t kSize = 2048U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(index);
  }
  const auto result = RunRandSeedOffset<float>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const uint32_t word = GoldenRandWord(seed, static_cast<uint32_t>(offset[index]));
    EXPECT_FLOAT_EQ(result[index], GoldenRandFromWord(word));
  }
}

TEST(TestApiRandSeedOffset, RandVectorTailMatchesHostGolden) {
  constexpr int64_t kSeed = -123456789123456789LL;
  constexpr uint32_t kSize = 1055U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(1000U + 7U * index);
  }

  const auto uint32Result = RunRandSeedOffset<uint32_t>(kSeed, offset);
  const auto floatResult = RunRandSeedOffset<float>(kSeed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const uint32_t word = GoldenRandWord(kSeed, static_cast<uint32_t>(offset[index]));
    EXPECT_EQ(uint32Result[index], word);
    EXPECT_FLOAT_EQ(floatResult[index], GoldenRandFromWord(word));
  }
}

TEST(TestApiRandSeedOffset, RandDenseOffsetMatchesHostGolden) {
  constexpr int64_t kSeed = -987654321987654321LL;
  constexpr uint32_t kOffsetBase = 128U;
  for (const uint32_t size : {129U, 257U, 2048U}) {
    const auto uint32Result = RunRandSeedOffsetDense<uint32_t, false>(kSeed, kOffsetBase, size);
    const auto floatResult = RunRandSeedOffsetDense<float, false>(kSeed, kOffsetBase, size);
    for (uint32_t index = 0U; index < size; ++index) {
      const uint32_t element = kOffsetBase + index;
      const uint32_t word = GoldenPhiloxWord(kSeed, element / 4U, element % 4U);
      EXPECT_EQ(uint32Result[index], word);
      EXPECT_FLOAT_EQ(floatResult[index], GoldenRandFromWord(word));
    }
  }
}

TEST(TestApiRandSeedOffset, RandDenseOffsetInt32MatchesHostGolden) {
  constexpr int64_t kSeed = -123456789123456789LL;
  constexpr uint32_t kOffsetBase = 4096U;
  constexpr uint32_t kSize = 257U;
  const auto result = RunRandSeedOffsetDense<int32_t, false>(kSeed, kOffsetBase, kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const uint32_t element = kOffsetBase + index;
    EXPECT_EQ(result[index], static_cast<int32_t>(GoldenPhiloxWord(kSeed, element / 4U, element % 4U)));
  }
}

TEST(TestApiRandSeedOffset, RandDenseOffsetHalfMatchesHostGolden) {
  constexpr int64_t kSeed = -987654321987654321LL;
  for (const uint32_t offsetBase : {128U, 129U}) {
    constexpr uint32_t kSize = 257U;
    const auto result = RunRandSeedOffsetDense<half, false>(kSeed, offsetBase, kSize);
    for (uint32_t index = 0U; index < kSize; ++index) {
      const uint32_t element = offsetBase + index;
      EXPECT_FLOAT_EQ(static_cast<float>(result[index]), GoldenRandElement<half>(kSeed, element)) << "index=" << index;
    }
  }
}

TEST(TestApiRandSeedOffset, RandDenseOffsetBfloat16MatchesHostGolden) {
  constexpr int64_t kSeed = -987654321987654321LL;
  for (const uint32_t offsetBase : {128U, 129U}) {
    constexpr uint32_t kSize = 257U;
    const auto result = RunRandSeedOffsetDense<bfloat16_t, false>(kSeed, offsetBase, kSize);
    for (uint32_t index = 0U; index < kSize; ++index) {
      const uint32_t element = offsetBase + index;
      EXPECT_FLOAT_EQ(static_cast<float>(result[index]), GoldenRandElement<bfloat16_t>(kSeed, element))
          << "index=" << index;
    }
  }
}

TEST(TestApiRandSeedOffset, RandnDenseOffsetFloatMatchesHostGolden) {
  constexpr int64_t kSeed = -987654321987654321LL;
  constexpr uint32_t kOffsetBase = 128U;
  for (const uint32_t size : {129U, 257U, 2048U}) {
    const auto result = RunRandSeedOffsetDense<float, true>(kSeed, kOffsetBase, size);
    for (uint32_t index = 0U; index < size; ++index) {
      const uint32_t element = kOffsetBase + index;
      const uint32_t counter = element / 2U;
      const uint32_t uniformWord = (element % 2U) * 2U;
      const float uniform = std::max(GoldenRandFromWord(GoldenPhiloxWord(kSeed, counter, uniformWord)), kMinUniform);
      const float angle = GoldenRandFromWord(GoldenPhiloxWord(kSeed, counter, uniformWord + 1U));
      const float expected = std::sqrt(-2.0F * std::log(uniform)) * std::cos(kTwoPi * angle);
      EXPECT_FLOAT_EQ(result[index], expected);
    }
  }
}

TEST(TestApiRandSeedOffset, RandnDenseOffsetHalfMatchesHostGolden) {
  constexpr int64_t kSeed = -987654321987654321LL;
  for (const uint32_t offsetBase : {128U, 129U}) {
    constexpr uint32_t kSize = 257U;
    const auto result = RunRandSeedOffsetDense<half, true>(kSeed, offsetBase, kSize);
    for (uint32_t index = 0U; index < kSize; ++index) {
      const uint32_t element = offsetBase + index;
      const float expect = static_cast<float>(static_cast<half>(GoldenRandnElement(kSeed, element)));
      EXPECT_FLOAT_EQ(static_cast<float>(result[index]), expect) << "index=" << index;
    }
  }
}

TEST(TestApiRandSeedOffset, RandnDenseOffsetBfloat16MatchesHostGolden) {
  constexpr int64_t kSeed = -987654321987654321LL;
  for (const uint32_t offsetBase : {128U, 129U}) {
    constexpr uint32_t kSize = 257U;
    const auto result = RunRandSeedOffsetDense<bfloat16_t, true>(kSeed, offsetBase, kSize);
    for (uint32_t index = 0U; index < kSize; ++index) {
      const uint32_t element = offsetBase + index;
      const float expect = GoldenBfloat16(GoldenRandnElement(kSeed, element));
      EXPECT_FLOAT_EQ(static_cast<float>(result[index]), expect) << "index=" << index;
    }
  }
}

TEST(TestApiRandSeedOffset, RandDenseOffsetUnalignedStartMatchesHostGolden) {
  constexpr int64_t kSeed = 20261209LL;
  constexpr uint32_t kSize = 70U;
  for (const uint32_t offsetBase : {1U, 2U, 3U, 5U, 130U}) {
    const auto uint32Result = RunRandSeedOffsetDense<uint32_t, false>(kSeed, offsetBase, kSize);
    const auto floatResult = RunRandSeedOffsetDense<float, false>(kSeed, offsetBase, kSize);
    for (uint32_t index = 0U; index < kSize; ++index) {
      const uint32_t element = offsetBase + index;
      const uint32_t word = GoldenPhiloxWord(kSeed, element / 4U, element % 4U);
      EXPECT_EQ(uint32Result[index], word);
      EXPECT_FLOAT_EQ(floatResult[index], GoldenRandFromWord(word));
    }
  }
}

TEST(TestApiRandSeedOffset, RandnDenseOffsetUnalignedStartMatchesHostGolden) {
  constexpr int64_t kSeed = 20261209LL;
  constexpr uint32_t kSize = 70U;
  for (const uint32_t offsetBase : {1U, 3U, 5U, 129U}) {
    const auto result = RunRandSeedOffsetDense<float, true>(kSeed, offsetBase, kSize);
    for (uint32_t index = 0U; index < kSize; ++index) {
      const uint32_t element = offsetBase + index;
      const uint32_t counter = element / 2U;
      const uint32_t uniformWord = (element % 2U) * 2U;
      const float uniform = std::max(GoldenRandFromWord(GoldenPhiloxWord(kSeed, counter, uniformWord)), kMinUniform);
      const float angle = GoldenRandFromWord(GoldenPhiloxWord(kSeed, counter, uniformWord + 1U));
      EXPECT_FLOAT_EQ(result[index], std::sqrt(-2.0F * std::log(uniform)) * std::cos(kTwoPi * angle));
    }
  }
}

TEST(TestApiRandSeedOffset, RandNonContiguousOffsetMatchesHostGolden) {
  const int64_t seed = 13579;
  constexpr uint32_t kSize = 130U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(100U + 3U * index);
  }
  const auto uint32Result = RunRandSeedOffset<uint32_t>(seed, offset);
  const auto floatResult = RunRandSeedOffset<float>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const uint32_t word = GoldenRandWord(seed, static_cast<uint32_t>(offset[index]));
    EXPECT_EQ(uint32Result[index], word);
    EXPECT_FLOAT_EQ(floatResult[index], GoldenRandFromWord(word));
  }
}

TEST(TestApiRandSeedOffset, RandHalfMatchesHostGolden) {
  const int64_t seed = 42;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 17, 128};
  const auto result = RunRandSeedOffset<half>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    const float expect = GoldenRandElement<half>(seed, static_cast<uint32_t>(offset[i]));
    EXPECT_FLOAT_EQ(static_cast<float>(result[i]), expect);
  }
}

TEST(TestApiRandSeedOffset, RandBfloat16MatchesHostGolden) {
  const int64_t seed = 42;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 17, 128};
  const auto result = RunRandSeedOffset<bfloat16_t>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    const float expect = GoldenRandElement<bfloat16_t>(seed, static_cast<uint32_t>(offset[i]));
    EXPECT_FLOAT_EQ(static_cast<float>(result[i]), expect);
  }
}

TEST(TestApiRandSeedOffset, RandBfloat16VectorClampsValueThatRoundsToOne) {
  const int64_t seed = 42;
  constexpr uint32_t kSize = 540U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(index);
  }

  const auto result = RunRandSeedOffset<bfloat16_t>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const float expected = GoldenRandElement<bfloat16_t>(seed, static_cast<uint32_t>(offset[index]));
    EXPECT_FLOAT_EQ(static_cast<float>(result[index]), expected);
  }
}

TEST(TestApiRandSeedOffset, RandConvertUniformClampsValuesThatRoundToOne) {
  constexpr uint32_t kSize = 4U;
  half *allocatedHalf = static_cast<half *>(AscendC::GmAlloc(sizeof(half) * kSize + 32U));
  bfloat16_t *allocatedBfloat16 = static_cast<bfloat16_t *>(AscendC::GmAlloc(sizeof(bfloat16_t) * kSize + 32U));
  const uintptr_t halfAddress = (reinterpret_cast<uintptr_t>(allocatedHalf) + 31U) & ~static_cast<uintptr_t>(31U);
  const uintptr_t bfloat16Address =
      (reinterpret_cast<uintptr_t>(allocatedBfloat16) + 31U) & ~static_cast<uintptr_t>(31U);
  half *halfPtr = reinterpret_cast<half *>(halfAddress);
  bfloat16_t *bfloat16Ptr = reinterpret_cast<bfloat16_t *>(bfloat16Address);
  auto kernel = [halfPtr, bfloat16Ptr] {
    const float inputs[kSize] = {0.5F, 0.999F, 1.0F, 1.5F};
    for (uint32_t index = 0U; index < kSize; ++index) {
      halfPtr[index] = AscendC::Internal::RandConvertUniform<half>(inputs[index]);
      bfloat16Ptr[index] = AscendC::Internal::RandConvertUniform<bfloat16_t>(inputs[index]);
    }
  };
  SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(kernel, 1);
  EXPECT_FLOAT_EQ(static_cast<float>(halfPtr[0]), 0.5F);
  EXPECT_LT(static_cast<float>(halfPtr[1]), 1.0F);
  EXPECT_FLOAT_EQ(static_cast<float>(halfPtr[2]), 0.99951171875F);
  EXPECT_FLOAT_EQ(static_cast<float>(halfPtr[3]), 0.99951171875F);
  EXPECT_FLOAT_EQ(static_cast<float>(bfloat16Ptr[0]), 0.5F);
  EXPECT_LT(static_cast<float>(bfloat16Ptr[1]), 1.0F);
  EXPECT_FLOAT_EQ(static_cast<float>(bfloat16Ptr[2]), 0.99609375F);
  EXPECT_FLOAT_EQ(static_cast<float>(bfloat16Ptr[3]), 0.99609375F);
  AscendC::GmFree(allocatedHalf);
  AscendC::GmFree(allocatedBfloat16);
}

TEST(TestApiRandSeedOffset, RandHalfVectorClampsValueThatRoundsToOne) {
  const int64_t seed = 42;
  constexpr uint32_t kSize = 2731U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(index);
  }

  const auto result = RunRandSeedOffset<half>(seed, offset);
  const auto expect = [](const uint32_t index) { return GoldenRandElement<half>(42, index); };
  for (const uint32_t index : {0U, 64U, 2712U, 2730U}) {
    EXPECT_FLOAT_EQ(static_cast<float>(result[index]), expect(index)) << "index=" << index;
  }
}

TEST(TestApiRandSeedOffset, RandLegacyHalfAndBfloat16MatchFixedKeyGolden) {
  constexpr uint32_t kSize = 65U;
  const auto halfResult = RunRandLegacy<half>(kSize);
  const auto bfloat16Result = RunRandLegacy<bfloat16_t>(kSize);
  for (uint32_t i = 0U; i < kSize; ++i) {
    EXPECT_FLOAT_EQ(static_cast<float>(halfResult[i]), (GoldenRandConverted<half>(i)));
    EXPECT_FLOAT_EQ(static_cast<float>(bfloat16Result[i]), (GoldenRandConverted<bfloat16_t>(i)));
  }
}

TEST(TestApiRandSeedOffset, RandLegacyFloatMatchesVectorGolden) {
  constexpr uint32_t kSize = 16U;
  const auto result = RunRandLegacy<float>(kSize);
  for (uint32_t i = 0U; i < kSize; ++i) {
    EXPECT_FLOAT_EQ(result[i], GoldenVectorRand(i));
  }
}

TEST(TestApiRandSeedOffset, RandLegacyUint32AndInt32MatchFixedKeyGolden) {
  constexpr uint32_t kSize = 65U;
  const auto uint32Result = RunRandLegacy<uint32_t>(kSize);
  const auto int32Result = RunRandLegacy<int32_t>(kSize);
  for (uint32_t i = 0U; i < kSize; ++i) {
    const uint32_t expected = GoldenPhiloxWord(0, i / 4U, i % 4U);
    EXPECT_EQ(uint32Result[i], expected);
    EXPECT_EQ(static_cast<uint32_t>(int32Result[i]), expected);
  }
}

TEST(TestApiRandSeedOffset, RandnLegacyHalfAndBfloat16MatchFixedKeyGolden) {
  constexpr uint32_t kSize = 65U;
  const auto halfResult = RunRandnLegacy<half>(kSize);
  const auto bfloat16Result = RunRandnLegacy<bfloat16_t>(kSize);
  for (uint32_t i = 0U; i < kSize; ++i) {
    EXPECT_FLOAT_EQ(static_cast<float>(halfResult[i]), (GoldenRandnConverted<half>(i)));
    EXPECT_FLOAT_EQ(static_cast<float>(bfloat16Result[i]), (GoldenRandnConverted<bfloat16_t>(i)));
  }
}

TEST(TestApiRandSeedOffset, RandnLegacyUint32AndInt32MatchFixedKeyGolden) {
  constexpr uint32_t kSize = 65U;
  const auto uint32Result = RunRandnLegacy<uint32_t>(kSize);
  const auto int32Result = RunRandnLegacy<int32_t>(kSize);
  for (uint32_t i = 0U; i < kSize; ++i) {
    const uint32_t expected = GoldenPhiloxWord(0, i / 4U, i % 4U);
    EXPECT_EQ(uint32Result[i], expected);
    EXPECT_EQ(static_cast<uint32_t>(int32Result[i]), expected);
  }
}

TEST(TestApiRandSeedOffset, LegacyFloatAndHalfKeepDistributionSemantics) {
  constexpr uint32_t kSize = 4096U;
  CheckRandnStatistics(RunRandnLegacy<float>(kSize));
  CheckRandnStatistics(RunRandnLegacy<half>(kSize));
  CheckRandnStatistics(RunRandnLegacy<bfloat16_t>(kSize));
}

TEST(TestApiRandSeedOffset, RandnOutputsPhiloxWord) {
  const int64_t seed = -123456789123456789LL;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 7, 33};
  const auto result = RunRandnScalarSeedOffset<uint32_t>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    const uint32_t element = static_cast<uint32_t>(offset[i]);
    EXPECT_EQ(result[i], GoldenPhiloxWord(seed, element / 2U, (element % 2U) * 2U));
  }
}

TEST(TestApiRandSeedOffset, RandnExtremeSeedAndOffsetMatchHostGolden) {
  const std::vector<int64_t> seeds = {0, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};
  const std::vector<int32_t> offsets = {0, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()};
  for (const int64_t seed : seeds) {
    const auto result = RunRandnScalarSeedOffset<float>(seed, offsets);
    for (size_t i = 0U; i < offsets.size(); ++i) {
      EXPECT_FLOAT_EQ(result[i], GoldenRandnElement(seed, static_cast<uint32_t>(offsets[i])));
    }
  }
}

TEST(TestApiRandSeedOffset, RandBoundarySizesMatchHostGolden) {
  const int64_t seed = 987654321;
  const std::vector<int32_t> offsets = {0, 1, 2, 3, 15, 17, 31, 33, 63, 65};
  const auto result = RunRandSeedOffset<float>(seed, offsets);
  for (size_t i = 0U; i < offsets.size(); ++i) {
    EXPECT_FLOAT_EQ(result[i], GoldenRandElement<float>(seed, static_cast<uint32_t>(offsets[i])));
  }
}

TEST(TestApiRandSeedOffset, RandnBoundarySizesMatchHostGolden) {
  const int64_t seed = 987654321;
  const std::vector<int32_t> offsets = {0, 1, 2, 3, 15, 17, 31, 33, 63, 65};
  const auto result = RunRandnScalarSeedOffset<float>(seed, offsets);
  for (size_t i = 0U; i < offsets.size(); ++i) {
    EXPECT_FLOAT_EQ(result[i], GoldenRandnElement(seed, static_cast<uint32_t>(offsets[i])));
  }
}

TEST(TestApiRandSeedOffset, RandnAcrossFullVectorBlockMatchesHostGolden) {
  const int64_t seed = 987654321;
  constexpr uint32_t kSize = 129U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(index);
  }
  const auto int32Result = RunRandnScalarSeedOffset<int32_t>(seed, offset);
  const auto floatResult = RunRandnScalarSeedOffset<float>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const uint32_t element = static_cast<uint32_t>(offset[index]);
    const uint32_t word = GoldenPhiloxWord(seed, element / 2U, (element % 2U) * 2U);
    EXPECT_EQ(int32Result[index], static_cast<int32_t>(word));
    EXPECT_FLOAT_EQ(floatResult[index], GoldenRandnElement(seed, element));
  }
}

TEST(TestApiRandSeedOffset, RandnAcrossVectorGroupsMatchesHostGolden) {
  const int64_t seed = 987654321;
  constexpr uint32_t kSize = 1024U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(index);
  }
  const auto result = RunRandnScalarSeedOffset<float>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    EXPECT_FLOAT_EQ(result[index], GoldenRandnElement(seed, static_cast<uint32_t>(offset[index])));
  }
}

TEST(TestApiRandSeedOffset, RandnNonContiguousOffsetMatchesHostGolden) {
  const int64_t seed = 24680;
  constexpr uint32_t kSize = 130U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(-1000U + 5U * index);
  }
  const auto int32Result = RunRandnScalarSeedOffset<int32_t>(seed, offset);
  const auto floatResult = RunRandnScalarSeedOffset<float>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const uint32_t element = static_cast<uint32_t>(offset[index]);
    const uint32_t word = GoldenPhiloxWord(seed, element / 2U, (element % 2U) * 2U);
    EXPECT_EQ(int32Result[index], static_cast<int32_t>(word));
    EXPECT_NEAR(floatResult[index], GoldenRandnElement(seed, element), 1e-5F);
  }
}

TEST(TestApiRandSeedOffset, RandnInt32MatchesHostGolden) {
  const int64_t seed = -123456789123456789LL;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 7, 33};
  const auto result = RunRandnScalarSeedOffset<int32_t>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    const uint32_t element = static_cast<uint32_t>(offset[i]);
    EXPECT_EQ(result[i], static_cast<int32_t>(GoldenPhiloxWord(seed, element / 2U, (element % 2U) * 2U)));
  }
}

TEST(TestApiRandSeedOffset, RandnFloatMatchesHostGolden) {
  const int64_t seed = -123456789123456789LL;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 17, 128};
  const auto result = RunRandnScalarSeedOffset<float>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    EXPECT_FLOAT_EQ(result[i], GoldenRandnElement(seed, static_cast<uint32_t>(offset[i])));
  }
}

TEST(TestApiRandSeedOffset, RandnHalfMatchesHostGolden) {
  const int64_t seed = -123456789123456789LL;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 17, 128};
  const auto result = RunRandnScalarSeedOffset<half>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    const float value = GoldenRandnElement(seed, static_cast<uint32_t>(offset[i]));
    const float expect = static_cast<half>(value);
    EXPECT_FLOAT_EQ(static_cast<float>(result[i]), expect);
  }
}

TEST(TestApiRandSeedOffset, RandnBfloat16MatchesHostGolden) {
  const int64_t seed = -123456789123456789LL;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 17, 128};
  const auto result = RunRandnScalarSeedOffset<bfloat16_t>(seed, offset);
  for (size_t i = 0U; i < offset.size(); ++i) {
    const float value = GoldenRandnElement(seed, static_cast<uint32_t>(offset[i]));
    const float expect = GoldenBfloat16(value);
    EXPECT_FLOAT_EQ(static_cast<float>(result[i]), expect);
  }
}

TEST(TestApiRandSeedOffset, RandnHalfVectorMatchesHostGolden) {
  const int64_t seed = 987654321;
  constexpr uint32_t kSize = 130U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(index);
  }
  const auto result = RunRandnScalarSeedOffset<half>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const float expect =
        static_cast<float>(static_cast<half>(GoldenRandnElement(seed, static_cast<uint32_t>(offset[index]))));
    EXPECT_FLOAT_EQ(static_cast<float>(result[index]), expect) << "index=" << index;
  }
}

TEST(TestApiRandSeedOffset, RandnBfloat16VectorMatchesHostGolden) {
  const int64_t seed = 987654321;
  constexpr uint32_t kSize = 130U;
  std::vector<int32_t> offset(kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    offset[index] = static_cast<int32_t>(index);
  }
  const auto result = RunRandnScalarSeedOffset<bfloat16_t>(seed, offset);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const float expect = GoldenBfloat16(GoldenRandnElement(seed, static_cast<uint32_t>(offset[index])));
    EXPECT_FLOAT_EQ(static_cast<float>(result[index]), expect) << "index=" << index;
  }
}

TEST(TestApiRandSeedOffset, RandnFloatHasNormalDistributionStatistics) {
  const int64_t seed = 20261117;
  std::vector<int32_t> offset(4096);
  for (size_t i = 0U; i < offset.size(); ++i) {
    offset[i] = static_cast<int32_t>(i);
  }
  CheckRandnStatistics(RunRandnSeedOffset<float>(seed, offset));
  CheckRandnStatistics(RunRandnSeedOffset<half>(seed, offset));
  CheckRandnStatistics(RunRandnSeedOffset<bfloat16_t>(seed, offset));
}

TEST(TestApiRandSeedOffset, TensorSeedEqualsScalarSeed) {
  const int64_t seed = 987654321;
  const std::vector<int32_t> offset = {0, 1, 2, 3, 17, 128};
  const auto tensorSeedResult = RunRandnSeedOffset<uint32_t>(seed, offset);
  const auto scalarSeedResult = RunRandnScalarSeedOffset<uint32_t>(seed, offset);
  EXPECT_EQ(tensorSeedResult, scalarSeedResult);
}

TEST(TestApiRandSeedOffset, SameSeedAndOffsetIsDeterministic) {
  const int64_t seed = 7;
  const std::vector<int32_t> offset = {1, 2, 3, 4};
  const auto first = RunRandnSeedOffset<uint32_t>(seed, offset);
  const auto second = RunRandnSeedOffset<uint32_t>(seed, offset);
  EXPECT_EQ(first, second);
  const auto otherSeed = RunRandnSeedOffset<uint32_t>(seed + 1, offset);
  EXPECT_NE(first, otherSeed);
}

TEST(TestApiRandSeedOffset, DifferentOffsetsGenerateDifferentOutputs) {
  const int64_t seed = 7;
  const std::vector<int32_t> offset = {0, 1, 2, 3};
  const auto first = RunRandnSeedOffset<uint32_t>(seed, offset);
  const auto second = RunRandnSeedOffset<uint32_t>(seed + 1, offset);
  const std::vector<int32_t> otherOffset = {4, 5, 6, 7};
  const auto otherOffsetResult = RunRandnSeedOffset<uint32_t>(seed, otherOffset);
  EXPECT_NE(first, otherOffsetResult);
  for (size_t i = 0U; i < offset.size(); ++i) {
    EXPECT_NE(first[i], second[i]);
    EXPECT_NE(first[i], otherOffsetResult[i]);
  }
}

// Segments must start on the 32-byte UB boundary Reg::StoreAlign requires for both 32-bit (4B) and 16-bit (2B)
// output, so the production segment size has to be a multiple of 16 elements.
TEST(TestApiRandSeedOffset, DensePhiloxSegmentSizeKeepsStoreAligned) {
  EXPECT_EQ(RAND_PHILOX_SEGMENT_SIZE % 16U, 0U);
  EXPECT_LE(RAND_PHILOX_SEGMENT_SIZE, static_cast<uint32_t>(std::numeric_limits<uint16_t>::max()));
  EXPECT_GE(RAND_PHILOX_SEGMENT_SIZE, 16U);
}

// The device dense path splits tiles longer than one Philox call (uint16_t count) into segments. A small
// injected segment size keeps the UT inside the UB budget while still crossing several segment boundaries; the
// stream must stay identical to the unsegmented per-element derivation.
TEST(TestApiRandSeedOffset, RandDenseOffsetAcrossPhiloxSegmentMatchesHostGolden) {
  constexpr int64_t kSeed = -246801357924680135LL;
  constexpr uint32_t kOffsetBase = 64U;
  constexpr uint32_t kSegment = 64U;
  for (const uint32_t size : {kSegment - 4U, kSegment, kSegment + 1U, 3U * kSegment + 4U}) {
    const auto uint32Result = RunRandSeedOffsetDense<uint32_t, false, kSegment>(kSeed, kOffsetBase, size);
    const auto floatResult = RunRandSeedOffsetDense<float, false, kSegment>(kSeed, kOffsetBase, size);
    for (uint32_t index = 0U; index < size; ++index) {
      const uint32_t element = kOffsetBase + index;
      const uint32_t word = GoldenPhiloxWord(kSeed, element / 4U, element % 4U);
      ASSERT_EQ(uint32Result[index], word) << "size=" << size << " index=" << index;
      ASSERT_FLOAT_EQ(floatResult[index], GoldenRandFromWord(word)) << "size=" << size << " index=" << index;
    }
  }
}

TEST(TestApiRandSeedOffset, RandDenseOffsetHalfAcrossPhiloxSegmentMatchesHostGolden) {
  constexpr int64_t kSeed = 246801357924680135LL;
  constexpr uint32_t kOffsetBase = 0U;
  constexpr uint32_t kSegment = 64U;
  constexpr uint32_t kSize = 3U * kSegment + 5U;
  const auto result = RunRandSeedOffsetDense<half, false, kSegment>(kSeed, kOffsetBase, kSize);
  for (uint32_t index = 0U; index < kSize; ++index) {
    const float expect = GoldenRandElement<half>(kSeed, index);
    ASSERT_FLOAT_EQ(static_cast<float>(result[index]), expect) << "index=" << index;
  }
}

TEST(TestApiRandSeedOffset, RandnDenseOffsetAcrossPhiloxSegmentMatchesHostGolden) {
  constexpr int64_t kSeed = 112233445566LL;
  constexpr uint32_t kOffsetBase = 32U;
  constexpr uint32_t kSegment = 64U;
  for (const uint32_t size : {kSegment - 2U, kSegment, kSegment + 1U, 3U * kSegment + 4U}) {
    const auto result = RunRandSeedOffsetDense<float, true, kSegment>(kSeed, kOffsetBase, size);
    for (uint32_t index = 0U; index < size; ++index) {
      const uint32_t element = kOffsetBase + index;
      const uint32_t counter = element / 2U;
      const uint32_t uniformWord = (element % 2U) * 2U;
      const float uniform = std::max(GoldenRandFromWord(GoldenPhiloxWord(kSeed, counter, uniformWord)), kMinUniform);
      const float angle = GoldenRandFromWord(GoldenPhiloxWord(kSeed, counter, uniformWord + 1U));
      ASSERT_FLOAT_EQ(result[index], std::sqrt(-2.0F * std::log(uniform)) * std::cos(kTwoPi * angle))
          << "size=" << size << " index=" << index;
    }
  }
}
