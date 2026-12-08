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
inline __aicore__ bool PowIntegerExponent(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &base,
                                          const T &exponent, AscendC::LocalTensor<T> &base_buf, const uint32_t calCount,
                                          const bool copy_base) {
  if constexpr (!std::is_same_v<T, float> && !std::is_same_v<T, half>) {
    return false;
  } else {
    const float exponent_value = static_cast<float>(exponent);
    if (!IsIntegerWithinUint32Magnitude(exponent_value)) {
      return false;
    }

    const bool is_negative = exponent_value < 0.0f;
    const uint32_t absolute_exponent = static_cast<uint32_t>(is_negative ? -exponent_value : exponent_value);
    if (copy_base) {
      DataCopy(base_buf, base, KernelUtils::BlkAlign<T>(calCount));
    }
    Duplicate(dst, static_cast<T>(1.0), calCount);
    uint32_t remaining_exponent = absolute_exponent;
    while (remaining_exponent > 0) {
      if ((remaining_exponent & 0x1U) != 0) {
        Mul(dst, dst, base_buf, calCount);
      }
      remaining_exponent >>= 1;
      if (remaining_exponent > 0) {
        Mul(base_buf, base_buf, base_buf, calCount);
      }
    }
    if (is_negative) {
      Reciprocal(dst, dst, calCount);
    }
    return true;
  }
}

inline __aicore__ float PowScalarRint(const float value) {
  const float magic = 8388608.0f;
  if (value >= 0.0f) {
    return (value + magic) - magic;
  }
  return -(((-value) + magic) - magic);
}

template <typename T>
inline __aicore__ uint32_t PowAlignedCount(const uint32_t calCount) {
  const uint32_t rpt_elem_cnt = ONE_REPEAT_BYTE_SIZE / sizeof(T);
  return calCount / rpt_elem_cnt * rpt_elem_cnt;
}

template <typename T>
inline __aicore__ void PowFixupTailTensorExponent(const AscendC::LocalTensor<T> &dst,
                                                  const AscendC::LocalTensor<T> &base,
                                                  const AscendC::LocalTensor<T> &exponent, const uint32_t aligned,
                                                  const uint32_t calCount) {
  const T nan_value = AscendC::NumericLimits<T>::QuietNaN();
  const float neg_inf = AscendC::NumericLimits<float>::NegativeInfinity();
  for (uint32_t i = aligned; i < calCount; ++i) {
    const T y = exponent.GetValue(i);
    if (y != y) {
      dst.SetValue(i, nan_value);
      continue;
    }
    const T x = base.GetValue(i);
    if (x == static_cast<T>(1.0)) {
      dst.SetValue(i, static_cast<T>(1.0));
      continue;
    }
    const float yf = static_cast<float>(y);
    const float frac = yf - PowScalarRint(yf);
    const float xf = static_cast<float>(x);
    if (xf < 0.0f && xf != neg_inf && frac >= 0.00000001f) {
      dst.SetValue(i, nan_value);
    }
  }
}

template <typename T>
inline __aicore__ void PowFixupTailScalarExponent(const AscendC::LocalTensor<T> &dst,
                                                  const AscendC::LocalTensor<T> &base, const T &exponent,
                                                  const uint32_t aligned, const uint32_t calCount) {
  const T nan_value = AscendC::NumericLimits<T>::QuietNaN();
  const float neg_inf = AscendC::NumericLimits<float>::NegativeInfinity();
  const float ef = static_cast<float>(exponent);
  const bool non_integer = (ef == ef) && (ef != AscendC::NumericLimits<float>::Infinity()) && (ef != neg_inf) &&
                           (ef - PowScalarRint(ef) != 0.0f);
  for (uint32_t i = aligned; i < calCount; ++i) {
    const T x = base.GetValue(i);
    if (exponent != exponent) {
      dst.SetValue(i, (x == static_cast<T>(1.0)) ? static_cast<T>(1.0) : nan_value);
      continue;
    }
    const float xf = static_cast<float>(x);
    if (non_integer && xf < 0.0f && xf != neg_inf) {
      dst.SetValue(i, nan_value);
    }
  }
}

template <typename T>
inline __aicore__ void PowFixupTailScalarBase(const AscendC::LocalTensor<T> &dst, const T &base,
                                              const AscendC::LocalTensor<T> &exponent, const uint32_t aligned,
                                              const uint32_t calCount) {
  const T nan_value = AscendC::NumericLimits<T>::QuietNaN();
  const float neg_inf = AscendC::NumericLimits<float>::NegativeInfinity();
  const float bf = static_cast<float>(base);
  const bool negative_base = (bf < 0.0f) && (bf != neg_inf);
  for (uint32_t i = aligned; i < calCount; ++i) {
    const T y = exponent.GetValue(i);
    if (y != y) {
      dst.SetValue(i, nan_value);
      continue;
    }
    if (negative_base) {
      const float yf = static_cast<float>(y);
      const float frac = yf - PowScalarRint(yf);
      if (frac >= 0.00000001f) {
        dst.SetValue(i, nan_value);
      }
    }
  }
}

template <typename T>
inline __aicore__ void PowFixNanSemantics(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &base,
                                          const AscendC::LocalTensor<T> &exponent,
                                          AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    const T nan_value = AscendC::NumericLimits<T>::QuietNaN();
    const uint32_t aligned = PowAlignedCount<T>(calCount);
    if (aligned == 0U) {
      PowFixupTailTensorExponent(dst, base, exponent, 0U, calCount);
      return;
    }
    LocalTensor<float> w0 = tmp_buf.ReinterpretCast<float>();
    LocalTensor<float> w1 = tmp_buf[aligned * sizeof(float)].ReinterpretCast<float>();
    LocalTensor<uint8_t> mask = tmp_buf[2 * aligned * sizeof(float)].ReinterpretCast<uint8_t>();
    w0.SetSize(aligned);
    w1.SetSize(aligned);
    mask.SetSize(aligned / 8U);
    AscendC::PipeBarrier<PIPE_V>();

    Compare(mask, exponent, exponent, CMPMODE::EQ, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    Select(dst, mask, dst, nan_value, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
    AscendC::PipeBarrier<PIPE_V>();

    CompareScalar(mask, base, static_cast<T>(1.0), CMPMODE::NE, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    Select(dst, mask, dst, static_cast<T>(1.0), SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
    AscendC::PipeBarrier<PIPE_V>();

    if constexpr (std::is_same_v<T, float>) {
      Cast(w1, exponent, RoundMode::CAST_RINT, aligned);
      AscendC::PipeBarrier<PIPE_V>();
      Sub(w0, exponent, w1, aligned);
    } else {
      Cast(w0, exponent, RoundMode::CAST_NONE, aligned);
      AscendC::PipeBarrier<PIPE_V>();
      Cast(w1, w0, RoundMode::CAST_RINT, aligned);
      AscendC::PipeBarrier<PIPE_V>();
      Sub(w0, w0, w1, aligned);
    }
    AscendC::PipeBarrier<PIPE_V>();
    Abs(w0, w0, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    CompareScalar(mask, w0, 0.00000001f, CMPMODE::GT, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    Select(w0, mask, w0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    CompareScalar(mask, base, static_cast<T>(0), CMPMODE::LT, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    Select(w0, mask, w0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    CompareScalar(mask, base, AscendC::NumericLimits<T>::NegativeInfinity(), CMPMODE::NE, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    Select(w0, mask, w0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    CompareScalar(mask, w0, 0.0f, CMPMODE::LE, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    Select(dst, mask, dst, nan_value, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    PowFixupTailTensorExponent(dst, base, exponent, aligned, calCount);
  }
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                           const AscendC::LocalTensor<T> &src2, AscendC::LocalTensor<uint8_t> &tmp_buf,
                           const uint32_t calCount) {
  Power(dst, src1, src2, tmp_buf, calCount);
  PowFixNanSemantics(dst, src1, src2, tmp_buf, calCount);
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1, const T &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  LocalTensor<T> base_buf = tmp_buf.template ReinterpretCast<T>();
  base_buf.SetSize(KernelUtils::BlkAlign<T>(calCount));
  if (PowIntegerExponent(dst, src1, src2, base_buf, calCount, true)) {
    return;
  }
  Power(dst, src1, src2, tmp_buf, calCount);
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    const T nan_value = AscendC::NumericLimits<T>::QuietNaN();
    const uint32_t aligned = PowAlignedCount<T>(calCount);
    if (aligned == 0U) {
      PowFixupTailScalarExponent(dst, src1, src2, 0U, calCount);
      return;
    }
    LocalTensor<T> w0 = tmp_buf.template ReinterpretCast<T>();
    LocalTensor<uint8_t> mask = tmp_buf[aligned * sizeof(T)].ReinterpretCast<uint8_t>();
    w0.SetSize(aligned);
    mask.SetSize(aligned / 8U);
    AscendC::PipeBarrier<PIPE_V>();
    if (src2 != src2) {
      CompareScalar(mask, src1, static_cast<T>(1.0), CMPMODE::EQ, aligned);
      AscendC::PipeBarrier<PIPE_V>();
      Select(dst, mask, dst, nan_value, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
      AscendC::PipeBarrier<PIPE_V>();
    } else {
      const float ef = static_cast<float>(src2);
      const float neg_inf = AscendC::NumericLimits<float>::NegativeInfinity();
      const bool non_integer =
          (ef != AscendC::NumericLimits<float>::Infinity()) && (ef != neg_inf) && (ef - PowScalarRint(ef) != 0.0f);
      if (non_integer) {
        CompareScalar(mask, src1, static_cast<T>(0), CMPMODE::LT, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        Select(w0, mask, src1, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        CompareScalar(mask, src1, AscendC::NumericLimits<T>::NegativeInfinity(), CMPMODE::NE, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        Select(w0, mask, w0, static_cast<T>(0), SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        CompareScalar(mask, w0, static_cast<T>(0), CMPMODE::GE, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        Select(dst, mask, dst, nan_value, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
        AscendC::PipeBarrier<PIPE_V>();
      }
    }
    PowFixupTailScalarExponent(dst, src1, src2, aligned, calCount);
  }
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const T &src1, const AscendC::LocalTensor<T> &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  Power(dst, src1, src2, tmp_buf, calCount);
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    if (src1 == static_cast<T>(1.0)) {
      return;
    }
    const T nan_value = AscendC::NumericLimits<T>::QuietNaN();
    const uint32_t aligned = PowAlignedCount<T>(calCount);
    if (aligned == 0U) {
      PowFixupTailScalarBase(dst, src1, src2, 0U, calCount);
      return;
    }
    LocalTensor<float> w0 = tmp_buf.ReinterpretCast<float>();
    LocalTensor<float> w1 = tmp_buf[aligned * sizeof(float)].ReinterpretCast<float>();
    LocalTensor<uint8_t> mask = tmp_buf[2 * aligned * sizeof(float)].ReinterpretCast<uint8_t>();
    w0.SetSize(aligned);
    w1.SetSize(aligned);
    mask.SetSize(aligned / 8U);
    AscendC::PipeBarrier<PIPE_V>();

    Compare(mask, src2, src2, CMPMODE::EQ, aligned);
    AscendC::PipeBarrier<PIPE_V>();
    Select(dst, mask, dst, nan_value, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
    AscendC::PipeBarrier<PIPE_V>();

    const float bf = static_cast<float>(src1);
    const float neg_inf = AscendC::NumericLimits<float>::NegativeInfinity();
    if (bf < 0.0f && bf != neg_inf) {
      if constexpr (std::is_same_v<T, float>) {
        Cast(w1, src2, RoundMode::CAST_RINT, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        Sub(w0, src2, w1, aligned);
      } else {
        Cast(w0, src2, RoundMode::CAST_NONE, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        Cast(w1, w0, RoundMode::CAST_RINT, aligned);
        AscendC::PipeBarrier<PIPE_V>();
        Sub(w0, w0, w1, aligned);
      }
      AscendC::PipeBarrier<PIPE_V>();
      Abs(w0, w0, aligned);
      AscendC::PipeBarrier<PIPE_V>();
      CompareScalar(mask, w0, 0.00000001f, CMPMODE::GT, aligned);
      AscendC::PipeBarrier<PIPE_V>();
      Select(w0, mask, w0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
      AscendC::PipeBarrier<PIPE_V>();
      CompareScalar(mask, w0, 0.0f, CMPMODE::LE, aligned);
      AscendC::PipeBarrier<PIPE_V>();
      Select(dst, mask, dst, nan_value, SELMODE::VSEL_TENSOR_SCALAR_MODE, aligned);
      AscendC::PipeBarrier<PIPE_V>();
    }
    PowFixupTailScalarBase(dst, src1, src2, aligned, calCount);
  }
}

template <typename T>
inline __aicore__ void Pow(const AscendC::LocalTensor<T> &dst, const T &src1, const T &src2,
                           AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
    if (src1 != src1 || src2 != src2) {
      const bool is_one = src1 == static_cast<T>(1.0);
      const bool is_zero = src2 == static_cast<T>(0.0);
      const T fixed_value = (is_one || is_zero) ? static_cast<T>(1.0) : AscendC::NumericLimits<T>::QuietNaN();
      Duplicate(dst, fixed_value, dst.GetSize());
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
  Duplicate(src1_buf, src1, block_cnt);
  // 调用Power基础API：tensor(block size) + scalar
  if (!PowIntegerExponent(dst_buf, src1_buf, src2, src1_buf, block_cnt, false)) {
    Power(dst_buf, src1_buf, src2, left_tmp_buf, block_cnt);
  }
  // 取block tensor中的一个scalar元素，扩充为dst size长度的tensor
  Duplicate(dst, dst_buf.GetValue(0), dst.GetSize());
}
#endif  // __ASCENDC_API_POW_H__
