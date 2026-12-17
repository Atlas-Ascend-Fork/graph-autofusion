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

template <typename T>
inline __aicore__ void PowZeroMask(const AscendC::LocalTensor<uint8_t> &mask, const AscendC::LocalTensor<T> &y,
                                   uint32_t n) {
  constexpr uint32_t repeat = KernelUtils::RptSize<T>();
  AscendC::CompareScalar(mask, y, static_cast<T>(0), CMPMODE::EQ, n < repeat ? n : repeat, n < repeat ? 1 : n / repeat,
                         {1, 1, 1, 8});
}

// After removing the sign bit, only NaN encodings exceed positive infinity.
template <typename T>
inline __aicore__ bool PowHasNanBase(const T &x) {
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
  constexpr uint32_t repeat = KernelUtils::RptSize<T>();
  const auto words = tmp_buf.template ReinterpretCast<uint32_t>();
  for (uint32_t offset = 0; offset < count;) {
    const uint32_t n = PowChunkSize<T>(count - offset);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(tmp_buf, x[offset], x[offset], CMPMODE::EQ, n < repeat ? n : repeat, n < repeat ? 1 : n / repeat,
                     {1, 1, 1, 1, 8, 8});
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

// Save the mask before Power writes dst. Only NaN bases with nonzero exponents need correction.
template <typename T, typename Y>
inline __aicore__ void PowWithNanBase(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &x, const Y &y,
                                      AscendC::LocalTensor<uint8_t> &tmp_buf, uint32_t count) {
  constexpr uint32_t mask_bytes = 256U;
  constexpr uint32_t repeat = KernelUtils::RptSize<T>();
  // Leave space for Power's 256-byte constants and at least one 32-element tile.
  constexpr uint32_t min_work_bytes = 256U + 7U * 32U * sizeof(float);
  if (tmp_buf.GetSize() < mask_bytes + min_work_bytes) {
    ASSERT(false);
    return;
  }
  auto keep = tmp_buf;
  keep.SetSize(mask_bytes);
  auto work = tmp_buf[mask_bytes];
  work.SetSize(tmp_buf.GetSize() - mask_bytes);
  for (uint32_t offset = 0; offset < count;) {
    const uint32_t n = PowChunkSize<T>(count - offset);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(keep, x[offset], x[offset], CMPMODE::EQ, n < repeat ? n : repeat, n < repeat ? 1 : n / repeat,
                     {1, 1, 1, 1, 8, 8});
    if constexpr (std::is_same_v<T, Y>) {
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Power(dst[offset], x[offset], y, work, n);
    } else {
      PowZeroMask(work, y[offset], n);
      AscendC::PipeBarrier<PIPE_V>();
      auto bits = keep.template ReinterpretCast<uint16_t>();
      AscendC::Or(bits, bits, work.template ReinterpretCast<uint16_t>(), (n + 15U) / 16U);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Power(dst[offset], x[offset], y[offset], work, n);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(dst[offset], keep, dst[offset], PowQuietNan<T>(), SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
    offset += n;
  }
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                           const AscendC::LocalTensor<T> &src2, AscendC::LocalTensor<uint8_t> &tmp_buf,
                           const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    if (PowHasNanBase(src1, tmp_buf, calCount)) {
      PowWithNanBase(dst, src1, src2, tmp_buf, calCount);
      return;
    }
  }
  Power(dst, src1, src2, tmp_buf, calCount);
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1, const T &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    // Power already returns one for both signs of zero, including NaN^0.
    if (PowMagnitudeBits(src2) != 0U && PowHasNanBase(src1, tmp_buf, calCount)) {
      PowWithNanBase(dst, src1, src2, tmp_buf, calCount);
      return;
    }
  }
  Power(dst, src1, src2, tmp_buf, calCount);
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const T &src1, const AscendC::LocalTensor<T> &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    if (PowHasNanBase(src1)) {
      for (uint32_t offset = 0; offset < calCount;) {
        const uint32_t n = PowChunkSize<T>(calCount - offset);
        AscendC::PipeBarrier<PIPE_V>();
        PowZeroMask(tmp_buf, src2[offset], n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(dst[offset], static_cast<T>(1), n);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(dst[offset], tmp_buf, dst[offset], PowQuietNan<T>(), SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
        offset += n;
      }
      return;
    }
  }
  Power(dst, src1, src2, tmp_buf, calCount);
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const T &src1, const T &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    if (PowHasNanBase(src1)) {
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
