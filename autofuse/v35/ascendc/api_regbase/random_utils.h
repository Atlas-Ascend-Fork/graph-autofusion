/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __ASCENDC_API_REGBASE_RANDOM_UTILS_H__
#define __ASCENDC_API_REGBASE_RANDOM_UTILS_H__

#include <type_traits>

namespace AscendC {
namespace Internal {

constexpr uint32_t RAND_THREAD_NUM = 1024U;
// PhiloxRandom takes a uint16_t count, so a single dense call can cover at most 65535 elements.
// Dense Rand/Randn segment longer tiles on this stride. It is a multiple of 16 so every segment
// starts on a 32-byte UB boundary for both 32-bit and 16-bit outputs (Reg::StoreAlign), and it is a
// multiple of 4 so the counter/word derivation stays aligned with an unsegmented call.
constexpr uint32_t RAND_PHILOX_SEGMENT_SIZE = 65520U;
constexpr uint32_t RAND_PHILOX_MUL0 = 0xD2511F53U;
constexpr uint32_t RAND_PHILOX_MUL1 = 0xCD9E8D57U;
constexpr uint32_t RAND_PHILOX_KEY_ADD0 = 0x9E3779B9U;
constexpr uint32_t RAND_PHILOX_KEY_ADD1 = 0xBB67AE85U;
constexpr uint32_t RAND_PHILOX_ROUNDS = 10U;
constexpr float RAND_NORMAL_MIN_UNIFORM = 1e-7F;
constexpr float RAND_TWO_PI = 6.283185307179586F;
constexpr Reg::CastTrait RAND_CAST_F32_TO_B16 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

constexpr Reg::CastTrait RAND_CAST_F32_TO_HALF = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE,
};

constexpr Reg::CastTrait RAND_CAST_INT32_TO_INT16 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE,
};

template <typename T>
__simt_callee__ __aicore__ inline T RandConvertFloat(const float value) {
  return static_cast<T>(value);
}

template <>
__simt_callee__ __aicore__ inline bfloat16_t RandConvertFloat<bfloat16_t>(const float value) {
  union FloatBits {
    uint32_t bits;
    float value;
  };
  constexpr uint32_t kBfloat16RoundBias = 0x7FFFU;
  FloatBits floatBits = {};
  floatBits.value = value;
  const uint32_t rounded = floatBits.bits + kBfloat16RoundBias + ((floatBits.bits >> 16U) & 1U);
  union Bfloat16Bits {
    uint16_t bits;
    bfloat16_t value;
  };
  const Bfloat16Bits bfloat16_bits = {static_cast<uint16_t>(rounded >> 16U)};
  return bfloat16_bits.value;
}

template <typename T>
__simt_callee__ __aicore__ inline T RandConvertUniform(const float value) {
  T result = RandConvertFloat<T>(value);
  if constexpr (std::is_same_v<T, bfloat16_t>) {
    if (static_cast<float>(result) >= 1.0F) {
      result = static_cast<T>(0.99609375F);
    }
  } else if constexpr (std::is_same_v<T, half>) {
    if (static_cast<float>(result) >= 1.0F) {
      result = static_cast<T>(0.99951171875F);
    }
  }
  return result;
}

__simt_callee__ __aicore__ inline float RandUniform(const uint32_t value) {
  union FloatBits {
    uint32_t bits;
    float value;
  };
  constexpr uint32_t kMantissaMask = 0x7FFFFFU;
  constexpr uint32_t kExponentMask = 127U << 23U;
  const FloatBits float_bits = {(value & kMantissaMask) | kExponentMask};
  return float_bits.value - 1.0F;
}

// Official U32Conversion for 16-bit uniform outputs: truncate the Philox word to
// 16 bits, keep the b16 mantissa and replace the exponent, then subtract one in
// the target dtype. This matches ops-math and differs from casting the f32 uniform.
template <typename T>
__simt_callee__ __aicore__ inline T RandConvertUniformWord(const uint32_t value) {
  if constexpr (std::is_same_v<T, half>) {
    union HalfBits {
      uint16_t bits;
      half value;
    };
    constexpr uint16_t kMantissaMask = 0x3FFU;
    constexpr uint16_t kExponentMask = 15U << 10U;
    const HalfBits half_bits = {static_cast<uint16_t>((value & kMantissaMask) | kExponentMask)};
    return half_bits.value - static_cast<half>(1.0F);
  } else if constexpr (std::is_same_v<T, bfloat16_t>) {
    union Bfloat16Bits {
      uint16_t bits;
      bfloat16_t value;
    };
    constexpr uint16_t kMantissaMask = 0x7FU;
    constexpr uint16_t kExponentMask = 127U << 7U;
    const Bfloat16Bits bfloat16_bits = {static_cast<uint16_t>((value & kMantissaMask) | kExponentMask)};
    return bfloat16_bits.value - static_cast<bfloat16_t>(1.0F);
  } else {
    return RandConvertUniform<T>(RandUniform(value));
  }
}

__simt_callee__ __aicore__ inline void RandPhiloxRound(uint32_t *counter, const uint32_t *key) {
  const uint64_t res0 = static_cast<uint64_t>(RAND_PHILOX_MUL0) * static_cast<uint64_t>(counter[0]);
  const uint64_t res1 = static_cast<uint64_t>(RAND_PHILOX_MUL1) * static_cast<uint64_t>(counter[2]);
  const uint32_t res0Lo = static_cast<uint32_t>(res0 & 0xFFFFFFFFU);
  const uint32_t res0Hi = static_cast<uint32_t>(res0 >> 32U);
  const uint32_t res1Lo = static_cast<uint32_t>(res1 & 0xFFFFFFFFU);
  const uint32_t res1Hi = static_cast<uint32_t>(res1 >> 32U);
  counter[0] = res1Hi ^ counter[1] ^ key[0];
  counter[1] = res1Lo;
  counter[2] = res0Hi ^ counter[3] ^ key[1];
  counter[3] = res0Lo;
}

__simt_callee__ __aicore__ inline void RandPhilox4x32(const uint32_t *key, const uint32_t *counter, uint32_t *results) {
  uint32_t keyTmp[2] = {key[0], key[1]};
  uint32_t counterTmp[4] = {counter[0], counter[1], counter[2], counter[3]};
#pragma unroll
  for (uint32_t i = 0; i < RAND_PHILOX_ROUNDS; i++) {
    RandPhiloxRound(counterTmp, keyTmp);
    keyTmp[0] += RAND_PHILOX_KEY_ADD0;
    keyTmp[1] += RAND_PHILOX_KEY_ADD1;
  }
#pragma unroll
  for (uint32_t i = 0; i < 4U; i++) {
    results[i] = counterTmp[i];
  }
}

}  // namespace Internal
}  // namespace AscendC

#endif  // __ASCENDC_API_REGBASE_RANDOM_UTILS_H__
