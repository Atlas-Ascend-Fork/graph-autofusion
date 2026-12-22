/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_POW_H__
#define __ASCENDC_API_POW_H__

template <typename T>
inline __aicore__ T PowQuietNan() {
  if constexpr (std::is_same_v<T, float>) {
    return AscendC::GetScalarBitcodeValue<uint32_t, float>(0x7fc00000U);
  } else {
    return AscendC::GetScalarBitcodeValue<uint16_t, half>(0x7e00U);
  }
}

template <typename T>
inline __aicore__ auto PowMagnitudeBits(T value) {
  if constexpr (std::is_same_v<T, float>) {
    return AscendC::GetScalarBitcodeValue<float, uint32_t>(value) & 0x7fffffffU;
  } else {
    return AscendC::GetScalarBitcodeValue<half, uint16_t>(value) & 0x7fffU;
  }
}

template <typename T>
inline __aicore__ uint32_t PowChunkSize(uint32_t left) {
  constexpr uint32_t repeat = KernelUtils::RptSize<T>();
  return left >= 2048U ? 2048U : (left < repeat ? left : left / repeat * repeat);
}

// n is a whole number of repeats or a single masked tail.
template <typename T>
inline __aicore__ void PowCompareScalar(const AscendC::LocalTensor<uint8_t> &mask, const AscendC::LocalTensor<T> &x,
                                        T scalar, CMPMODE mode, uint32_t n) {
  constexpr uint32_t repeat = KernelUtils::RptSize<T>();
  AscendC::CompareScalar(mask, x, scalar, mode, n < repeat ? n : repeat, n < repeat ? 1 : n / repeat, {1, 1, 1, 8});
}

template <typename T>
inline __aicore__ void PowEqual(const AscendC::LocalTensor<uint8_t> &mask, const AscendC::LocalTensor<T> &x,
                                const AscendC::LocalTensor<T> &y, uint32_t n) {
  constexpr uint32_t repeat = KernelUtils::RptSize<T>();
  AscendC::Compare(mask, x, y, CMPMODE::EQ, n < repeat ? n : repeat, n < repeat ? 1 : n / repeat, {1, 1, 1, 1, 8, 8});
}

// After removing the sign bit, only NaN encodings exceed positive infinity.
template <typename T>
inline __aicore__ bool PowIsNan(const T &x) {
  if constexpr (std::is_same_v<T, float>) {
    return PowMagnitudeBits(x) > 0x7f800000U;
  } else if constexpr (std::is_same_v<T, half>) {
    return PowMagnitudeBits(x) > 0x7c00U;
  } else {
    return false;
  }
}

// x == x is false only for NaN. Ignore padding bits in the last word.
template <typename T>
inline __aicore__ bool PowHasNanBase(const AscendC::LocalTensor<T> &x, AscendC::LocalTensor<uint8_t> &tmp_buf,
                                     uint32_t count) {
  const auto words = tmp_buf.template ReinterpretCast<uint32_t>();
  for (uint32_t offset = 0; offset < count;) {
    const uint32_t n = PowChunkSize<T>(count - offset);
    AscendC::PipeBarrier<PIPE_V>();
    PowEqual(tmp_buf, x[offset], x[offset], n);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    bool has_nan = false;
    for (uint32_t i = 0; i < n; i += 32U) {
      const uint32_t valid = n - i < 32U ? (1U << (n - i)) - 1U : 0xffffffffU;
      if ((words.GetValue(i / 32U) & valid) != valid) {
        has_nan = true;
        break;
      }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    if (has_nan) {
      return true;
    }
    offset += n;
  }
  return false;
}

template <typename T>
inline __aicore__ T PowNegativeInfinity() {
  if constexpr (std::is_same_v<T, float>) {
    return AscendC::GetScalarBitcodeValue<uint32_t, float>(0xff800000U);
  } else {
    return AscendC::GetScalarBitcodeValue<uint16_t, half>(0xfc00U);
  }
}

// Only finite exponents below 2^23 can have a fractional part in FP32.
template <typename T>
inline __aicore__ bool PowFractional(T y) {
  const float value = static_cast<float>(y);
  return PowMagnitudeBits(value) < 0x4b000000U && !IsIntegerWithinUint32Magnitude(value);
}

// CalcPowTmpSize reserves Power's constants, seven FP32 blocks and a 2048-bit mask.
constexpr uint32_t kPowMaskBytes = 256U;
constexpr uint32_t kPowMinBytes = kPowMaskBytes + 256U + 7U * 32U * sizeof(float);
constexpr uint32_t kPowTile = 128U;

// Build the mask before Power can overwrite either input. Keep Power's result for
// x == 1, y == 0, and ordinary real powers. Never use NE to detect NaN.
template <typename T>
inline __aicore__ void PowKeepMask(AscendC::LocalTensor<uint8_t> &buf, const AscendC::LocalTensor<T> &x,
                                   const AscendC::LocalTensor<T> &y, uint32_t n) {
  auto a = buf[ONE_BLK_SIZE];
  auto b = buf[2 * ONE_BLK_SIZE];
  auto keep = buf.template ReinterpretCast<uint16_t>();
  auto lhs = a.template ReinterpretCast<uint16_t>();
  auto rhs = b.template ReinterpretCast<uint16_t>();
  const uint32_t words = (n + 15U) / 16U;
  auto rounded = buf[3 * ONE_BLK_SIZE].template ReinterpretCast<float>();
  AscendC::LocalTensor<float> exponent;
  if constexpr (std::is_same_v<T, half>) {
    exponent = buf[3 * ONE_BLK_SIZE + kPowTile * sizeof(float)].template ReinterpretCast<float>();
    AscendC::Cast(exponent, y, AscendC::RoundMode::CAST_NONE, n);
    AscendC::PipeBarrier<PIPE_V>();
  } else {
    exponent = y;
  }
  AscendC::Cast(rounded, exponent, AscendC::RoundMode::CAST_RINT, n);
  AscendC::PipeBarrier<PIPE_V>();
  // A rounded exponent must compare exactly equal, even for values close to zero.
  PowEqual(buf, exponent, rounded, n);
  PowEqual(a, x, x, n);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(keep, keep, lhs, words);
  AscendC::PipeBarrier<PIPE_V>();

  // Negative finite bases require an integral exponent. Preserve +/- infinity semantics.
  PowCompareScalar(a, x, static_cast<T>(0), CMPMODE::GE, n);
  PowCompareScalar(b, x, PowNegativeInfinity<T>(), CMPMODE::EQ, n);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Or(lhs, lhs, rhs, words);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Or(keep, keep, lhs, words);
  PowEqual(b, y, y, n);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(keep, keep, rhs, words);
  PowCompareScalar(a, x, static_cast<T>(1), CMPMODE::EQ, n);
  AscendC::PipeBarrier<PIPE_V>();
  PowCompareScalar(b, y, static_cast<T>(0), CMPMODE::EQ, n);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Or(lhs, lhs, rhs, words);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Or(keep, keep, lhs, words);
}

template <typename T, typename X>
inline __aicore__ void PowTensorExponent(const AscendC::LocalTensor<T> &dst, const X &x,
                                         const AscendC::LocalTensor<T> &y, AscendC::LocalTensor<uint8_t> &buf,
                                         uint32_t count) {
  // Three mask blocks, up to two FP32 vectors and one broadcast half vector fit in 1408 bytes.
  if (buf.GetSize() < kPowMinBytes) {
    ASSERT(false);
    return;
  }
  auto work = buf[ONE_BLK_SIZE];
  work.SetSize(buf.GetSize() - ONE_BLK_SIZE);
  for (uint32_t offset = 0; offset < count;) {
    const uint32_t n = count - offset < kPowTile ? PowChunkSize<float>(count - offset) : kPowTile;
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (std::is_same_v<X, T>) {
      constexpr uint32_t vectors = std::is_same_v<T, half> ? 2U : 1U;
      constexpr uint32_t base_offset = 3 * ONE_BLK_SIZE + kPowTile * sizeof(float) * vectors;
      auto base = buf[base_offset].template ReinterpretCast<T>();
      AscendC::Duplicate(base, x, n);
      AscendC::PipeBarrier<PIPE_V>();
      PowKeepMask(buf, base, y[offset], n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Power(dst[offset], x, y[offset], work, n);
    } else {
      PowKeepMask(buf, x[offset], y[offset], n);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Power(dst[offset], x[offset], y[offset], work, n);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(dst[offset], buf, dst[offset], PowQuietNan<T>(), SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
    offset += n;
  }
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                           const AscendC::LocalTensor<T> &src2, AscendC::LocalTensor<uint8_t> &tmp_buf,
                           const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    PowTensorExponent(dst, src1, src2, tmp_buf, calCount);
    return;
  }
  Power(dst, src1, src2, tmp_buf, calCount);
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1, const T &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    const bool nan = PowIsNan(src2);
    const bool fractional = PowFractional(src2);
    if (PowMagnitudeBits(src2) == 0U || (!nan && !fractional && !PowHasNanBase(src1, tmp_buf, calCount))) {
      Power(dst, src1, src2, tmp_buf, calCount);
      return;
    }
    if (tmp_buf.GetSize() < kPowMinBytes) {
      ASSERT(false);
      return;
    }
    auto work = tmp_buf[kPowMaskBytes];
    work.SetSize(tmp_buf.GetSize() - kPowMaskBytes);
    for (uint32_t offset = 0; offset < calCount;) {
      const uint32_t n = PowChunkSize<T>(calCount - offset);
      AscendC::PipeBarrier<PIPE_V>();
      if (nan) {
        PowCompareScalar(tmp_buf, src1[offset], static_cast<T>(1), CMPMODE::EQ, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(dst[offset], static_cast<T>(1), n);
      } else {
        if (fractional) {
          PowCompareScalar(tmp_buf, src1[offset], static_cast<T>(0), CMPMODE::GE, n);
          PowCompareScalar(work, src1[offset], PowNegativeInfinity<T>(), CMPMODE::EQ, n);
          AscendC::PipeBarrier<PIPE_V>();
          auto bits = tmp_buf.template ReinterpretCast<uint16_t>();
          AscendC::Or(bits, bits, work.template ReinterpretCast<uint16_t>(), (n + 15U) / 16U);
        } else {
          PowEqual(tmp_buf, src1[offset], src1[offset], n);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Power(dst[offset], src1[offset], src2, work, n);
      }
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Select(dst[offset], tmp_buf, dst[offset], PowQuietNan<T>(), SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
      offset += n;
    }
    return;
  }
  Power(dst, src1, src2, tmp_buf, calCount);
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const T &src1, const AscendC::LocalTensor<T> &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    if (PowIsNan(src1)) {
      for (uint32_t offset = 0; offset < calCount;) {
        const uint32_t n = PowChunkSize<T>(calCount - offset);
        AscendC::PipeBarrier<PIPE_V>();
        PowCompareScalar(tmp_buf, src2[offset], static_cast<T>(0), CMPMODE::EQ, n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(dst[offset], static_cast<T>(1), n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(dst[offset], tmp_buf, dst[offset], PowQuietNan<T>(), SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
        offset += n;
      }
      return;
    }
    PowTensorExponent(dst, src1, src2, tmp_buf, calCount);
    return;
  }
  Power(dst, src1, src2, tmp_buf, calCount);
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const T &src1, const T &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    const float base = static_cast<float>(src1);
    if (PowIsNan(src2) || (base < 0 && base != PowNegativeInfinity<float>() && PowFractional(src2))) {
      AscendC::Duplicate(dst, base == 1.0f ? static_cast<T>(1) : PowQuietNan<T>(), dst.GetSize());
      return;
    }
    if (PowIsNan(src1)) {
      AscendC::Duplicate(dst, PowMagnitudeBits(src2) == 0U ? static_cast<T>(1) : PowQuietNan<T>(), dst.GetSize());
      return;
    }
  }
  auto block_cnt = KernelUtils::BlkSize<T>();
  // 将src1扩充为一个blockSize的tensor
  LocalTensor<T> src1_buf = tmp_buf.template ReinterpretCast<T>();
  src1_buf.SetSize(block_cnt);
  LocalTensor<T> dst_buf = tmp_buf[ONE_BLK_SIZE].template ReinterpretCast<T>();
  dst_buf.SetSize(block_cnt);

  LocalTensor<uint8_t> left_tmp_buf = tmp_buf[2 * ONE_BLK_SIZE].template ReinterpretCast<uint8_t>();
  left_tmp_buf.SetSize(tmp_buf.GetSize() - 2 * ONE_BLK_SIZE);
  Duplicate(src1_buf, src1, block_cnt);
  // 调用Power基础API：tensor(block size) + scalar
  Power(dst_buf, src1_buf, src2, left_tmp_buf, block_cnt);
  // 取block tensor中的一个scalar元素，扩充为dst size长度的tensor
  Duplicate(dst, dst_buf.GetValue(0), dst.GetSize());
}
#endif  // __ASCENDC_API_POW_H__
