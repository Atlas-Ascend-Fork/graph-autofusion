/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CAST_H
#define CAST_H
using namespace AscendC;

template <typename InT, typename OutT>
__simd_callee__ inline constexpr AscendC::RoundMode GetCastRoundMode() {
  bool getRint = SupportType<Tuple<OutT, InT>, Tuple<half, int16_t>, Tuple<bfloat16_t, float>>();
  bool getTrunc = SupportType<Tuple<OutT, InT>, Tuple<int32_t, bfloat16_t>, Tuple<float, int32_t>, Tuple<half, int32_t>,
                              Tuple<float, float>, Tuple<int4x2_t, half>>();

  if (getRint) {
    return AscendC::RoundMode::CAST_RINT;
  }
  if (getTrunc) {
    return AscendC::RoundMode::CAST_TRUNC;
  }
  if constexpr (AscendC::IsSameType<InT, float>::value) {
    if constexpr (AscendC::IsSameType<OutT, half>::value) {
      return AscendC::RoundMode::CAST_RINT;
    }
    if constexpr (AscendC::SupportType<OutT, int64_t, int32_t, int16_t, uint8_t, uint16_t, uint32_t, uint64_t>()) {
      return AscendC::RoundMode::CAST_TRUNC;
    }
  }
  if constexpr (AscendC::IsSameType<InT, half>::value &&
                AscendC::SupportType<OutT, int32_t, int16_t, int8_t, uint8_t>()) {
    return AscendC::RoundMode::CAST_TRUNC;
  }
  if constexpr (AscendC::IsSameType<InT, int64_t>::value && AscendC::SupportType<OutT, float>()) {
    return AscendC::RoundMode::CAST_RINT;
  }
  return AscendC::RoundMode::CAST_RINT;
}

template <typename InT, typename OutT>
__simd_callee__ inline void GenLoadInstr(AscendC::Reg::RegTensor<InT> &srcVreg, __ubuf__ InT *srcAddr) {
  if constexpr (SupportType<InT, int4x2_t>() && sizeof(OutT) == 2) {
    AscendC::Reg::UnPack<uint16_t, uint8_t>((AscendC::Reg::RegTensor<uint16_t> &)srcVreg,
                                            (AscendC::Reg::RegTensor<uint8_t> &)srcVreg);
    AscendC::Reg::UnPack<uint32_t, uint16_t>((AscendC::Reg::RegTensor<uint32_t> &)srcVreg,
                                             (AscendC::Reg::RegTensor<uint16_t> &)srcVreg);
  } else if constexpr (sizeof(InT) == 1 && sizeof(OutT) == 2) {
    AscendC::Reg::DataCopy<InT, AscendC::Reg::LoadDist::DIST_UNPACK_B8>(srcVreg, srcAddr);
  } else if constexpr (sizeof(InT) == 2 && sizeof(OutT) == 4) {
    AscendC::Reg::DataCopy<InT, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(srcVreg, srcAddr);
  } else if constexpr (sizeof(InT) == 1 && sizeof(OutT) == 4) {
    AscendC::Reg::DataCopy<InT, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(srcVreg, srcAddr);
  } else {
    AscendC::Reg::DataCopy(srcVreg, srcAddr);
  }
}

template <typename InT, typename OutT>
__simd_callee__ inline void GenStoreInstr(__ubuf__ OutT *dstAddr, AscendC::Reg::RegTensor<OutT> &dstVreg,
                                          AscendC::Reg::MaskReg &maskReg) {
  if constexpr (SupportType<OutT, int4x2_t>() && sizeof(InT) == 2) {
    AscendC::Reg::Pack<uint16_t, uint32_t>((AscendC::Reg::RegTensor<uint16_t> &)dstVreg,
                                           (AscendC::Reg::RegTensor<uint32_t> &)dstVreg);
    AscendC::Reg::Pack<uint8_t, uint16_t>((AscendC::Reg::RegTensor<uint8_t> &)dstVreg,
                                          (AscendC::Reg::RegTensor<uint16_t> &)dstVreg);
  } else if constexpr (sizeof(OutT) == 1 && sizeof(InT) == 2) {
    AscendC::Reg::DataCopy<OutT, AscendC::Reg::StoreDist::DIST_PACK_B16>(dstAddr, dstVreg, maskReg);
  } else if constexpr (sizeof(OutT) == 2 && sizeof(InT) == 4) {
    AscendC::Reg::DataCopy<OutT, AscendC::Reg::StoreDist::DIST_PACK_B32>(dstAddr, dstVreg, maskReg);
  } else if constexpr (sizeof(OutT) == 1 && sizeof(InT) == 4) {
    AscendC::Reg::DataCopy<OutT, AscendC::Reg::StoreDist::DIST_PACK4_B32>(dstAddr, dstVreg, maskReg);
  } else {
    AscendC::Reg::DataCopy(dstAddr, dstVreg, maskReg);
  }
}

template <AscendC::RoundMode roundMode>
__simd_callee__ inline void CastFloatToInt32WithSaturation(AscendC::Reg::RegTensor<int32_t> &dstVreg,
                                                           AscendC::Reg::RegTensor<float> &srcVreg,
                                                           AscendC::Reg::MaskReg &exMaskReg) {
  static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                        AscendC::Reg::MaskMergeMode::ZEROING, roundMode};
  // CAST_TRUNC does not saturate finite float32 overflow. Apply deterministic saturation explicitly.
  AscendC::Reg::MaskReg upperOverflowMask, lowerOverflowMask, nanMask;
  AscendC::Reg::RegTensor<int32_t> upperLimitReg, lowerLimitReg, zeroReg;
  AscendC::Reg::Compares<float, AscendC::CMPMODE::GE>(upperOverflowMask, srcVreg, 2147483648.0f, exMaskReg);
  AscendC::Reg::Compares<float, AscendC::CMPMODE::LT>(lowerOverflowMask, srcVreg, -2147483648.0f, exMaskReg);
  AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(nanMask, srcVreg, srcVreg, exMaskReg);
  AscendC::Reg::Cast<int32_t, float, castTrait>(dstVreg, srcVreg, exMaskReg);
  AscendC::Reg::Duplicate(upperLimitReg, static_cast<int32_t>(2147483647), exMaskReg);
  AscendC::Reg::Duplicate(lowerLimitReg, static_cast<int32_t>(-2147483647 - 1), exMaskReg);
  AscendC::Reg::Duplicate(zeroReg, static_cast<int32_t>(0), exMaskReg);
  AscendC::Reg::Select(dstVreg, upperLimitReg, dstVreg, upperOverflowMask);
  AscendC::Reg::Select(dstVreg, lowerLimitReg, dstVreg, lowerOverflowMask);
  AscendC::Reg::Select(dstVreg, zeroReg, dstVreg, nanMask);
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastRegisters(AscendC::Reg::RegTensor<OutT> &dstVreg, AscendC::Reg::RegTensor<InT> &srcVreg,
                                          AscendC::Reg::MaskReg &exMaskReg) {
  static constexpr AscendC::Reg::CastTrait castTrait0 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                         AscendC::Reg::MaskMergeMode::ZEROING, roundMode};
  static constexpr AscendC::Reg::CastTrait castTrait1 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                         AscendC::Reg::MaskMergeMode::ZEROING,
                                                         AscendC::RoundMode::UNKNOWN};

  if constexpr (std::is_same_v<InT, int32_t> && std::is_same_v<OutT, half>) {
    AscendC::Reg::Cast<float, InT, castTrait0>((AscendC::Reg::RegTensor<float> &)dstVreg, srcVreg, exMaskReg);
    AscendC::Reg::Cast<OutT, float, castTrait0>(dstVreg, (AscendC::Reg::RegTensor<float> &)dstVreg, exMaskReg);
  } else if constexpr (std::is_same_v<InT, float> && std::is_same_v<OutT, float>) {
    AscendC::Reg::Truncate<InT, roundMode>(dstVreg, srcVreg, exMaskReg);
  } else if constexpr (std::is_same_v<InT, float> && std::is_same_v<OutT, int32_t>) {
    CastFloatToInt32WithSaturation<roundMode>(dstVreg, srcVreg, exMaskReg);
  } else if constexpr (std::is_same_v<InT, bfloat16_t> && std::is_same_v<OutT, float>) {
    AscendC::Reg::Cast<OutT, InT, castTrait1>(dstVreg, srcVreg, exMaskReg);
  } else {
    AscendC::Reg::Cast<OutT, InT, castTrait0>(dstVreg, srcVreg, exMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendCommon(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                             uint32_t repeatTimes, uint32_t innerLoopStride) {
  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::MaskReg stMaskReg, exMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < repeatTimes; i++) {
    if constexpr (sizeof(InT) < sizeof(OutT)) {
      stMaskReg = AscendC::Reg::UpdateMask<OutT>(sreg);
    } else {
      stMaskReg = AscendC::Reg::UpdateMask<InT>(sreg);
    }
    if constexpr ((SupportType<OutT, int4x2_t>() && sizeof(InT) == 2)) {
      AscendC::Reg::MaskPack(stMaskReg, stMaskReg);
    }
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
    CastRegisters<InT, OutT, roundMode>(dstVreg, srcVreg, exMaskReg);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendB4(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                         [[maybe_unused]] uint32_t repeatTimes,
                                         [[maybe_unused]] uint32_t innerLoopStride) {
  // int4 成对打包存放（每个 int4x2_t 含 2 个 int4），不能按元素直接 Cast，寄存器级序列与官方 arch35 regbase 一致：
  // half -> int4x2_t 参照 rms_norm_quant_v2：Cast<int4x2_t, half> 的输出为每个 32bit 槽 1 个 int4x2_t，单次最多处理
  //   GetVecLen()/sizeof(int32_t) 个 half，再按 PACK4_B32 压缩成字节存储。Store 掩码必须使用编译期 H 模式
  //   （真机验证：Cast 与 PACK4_B32 Store 同时使用运行时掩码时结果错误），尾块多写的字节落在 int4 缓冲 32B 对齐的
  //   padding 内（32 * repeats <= Align(ceil(count / 2), 32)）。
  // int4x2_t -> half 参照 vf_antiquant_w4：按 UNPACK4_B8 加载（64B -> 128 个 int4）后直接 Cast 为紧凑 half。
  static constexpr AscendC::Reg::CastTrait cast_trait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                         AscendC::Reg::MaskMergeMode::ZEROING, roundMode};
  if constexpr (std::is_same_v<OutT, int4x2_t>) {
    constexpr uint32_t stride = static_cast<uint32_t>(GetVecLen() / sizeof(int32_t));
    const uint32_t repeats = static_cast<uint32_t>((count + stride - 1) / stride);
    AscendC::Reg::MaskReg stMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::H>();
    AscendC::Reg::RegTensor<InT> srcVreg;
    AscendC::Reg::RegTensor<OutT> dstVreg;
    for (uint32_t i = 0; i < repeats; i++) {
      const int64_t remain = count - static_cast<int64_t>(stride) * i;
      uint32_t elems = static_cast<uint32_t>(remain < stride ? remain : stride);
      AscendC::Reg::MaskReg preg = AscendC::Reg::UpdateMask<InT>(elems);
      GenLoadInstr<InT, OutT>(srcVreg, srcUb + stride * i);
      AscendC::Reg::Cast<OutT, InT, cast_trait>(dstVreg, srcVreg, preg);
      AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
          (__ubuf__ uint8_t *)(dstUb + stride * i / 2), (AscendC::Reg::RegTensor<uint8_t> &)dstVreg, stMask);
    }
  } else {
    constexpr uint32_t stride = static_cast<uint32_t>(GetVecLen() / sizeof(OutT));
    const uint32_t repeats = static_cast<uint32_t>((count + stride - 1) / stride);
    AscendC::Reg::RegTensor<InT> srcVreg;
    AscendC::Reg::RegTensor<OutT> dstVreg;
    for (uint32_t i = 0; i < repeats; i++) {
      const int64_t remain = count - static_cast<int64_t>(stride) * i;
      uint32_t elems = static_cast<uint32_t>(remain < stride ? remain : stride);
      AscendC::Reg::MaskReg preg = AscendC::Reg::UpdateMask<OutT>(elems);
      AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(
          (AscendC::Reg::RegTensor<uint8_t> &)srcVreg, (__ubuf__ uint8_t *)(srcUb + stride * i / 2));
      AscendC::Reg::Cast<OutT, InT, cast_trait>(dstVreg, srcVreg, preg);
      GenStoreInstr<InT, OutT>(dstUb + stride * i, dstVreg, preg);
    }
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendB8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                         uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait cast_trait_in = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
      GetCastRoundMode<InT, half>()};
  static constexpr AscendC::Reg::CastTrait cast_trait_out = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
      GetCastRoundMode<half, OutT>()};
  if constexpr (SupportType<OutT, int4x2_t>()) {
    // uint8 -> int4x2_t：先转 half，再复用 half -> int4x2_t 的寄存器级序列（同 CastExtendB4）：单次最多处理
    // GetVecLen()/sizeof(int32_t) 个元素，Store 使用编译期 H 模式掩码，尾块多写字节落在 32B 对齐 padding 内。
    constexpr uint32_t stride = static_cast<uint32_t>(GetVecLen() / sizeof(int32_t));
    const uint32_t repeats = static_cast<uint32_t>((count + stride - 1) / stride);
    AscendC::Reg::MaskReg stMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::H>();
    AscendC::Reg::RegTensor<InT> srcVreg;
    AscendC::Reg::RegTensor<half> tmpVreg;
    AscendC::Reg::RegTensor<OutT> dstVreg;
    for (uint32_t i = 0; i < repeats; i++) {
      const int64_t remain = count - static_cast<int64_t>(stride) * i;
      uint32_t elems = static_cast<uint32_t>(remain < stride ? remain : stride);
      AscendC::Reg::MaskReg preg = AscendC::Reg::UpdateMask<half>(elems);
      GenLoadInstr<InT, half>(srcVreg, srcUb + stride * i);
      AscendC::Reg::Cast<half, InT, cast_trait_in>(tmpVreg, srcVreg, preg);
      AscendC::Reg::Cast<OutT, half, cast_trait_out>(dstVreg, tmpVreg, preg);
      AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
          (__ubuf__ uint8_t *)(dstUb + stride * i / 2), (AscendC::Reg::RegTensor<uint8_t> &)dstVreg, stMask);
    }
    return;
  }

  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::RegTensor<half> tmpVreg;
  AscendC::Reg::MaskReg ldMaskReg, stMaskReg, exMaskReg, dumpMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

  if constexpr (sizeof(OutT) == sizeof(float)) {
    sreg = sreg * 2;
  }

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<half>(sreg);
    GenLoadInstr<InT, half>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Cast<half, InT, cast_trait_in>(tmpVreg, srcVreg, exMaskReg);
    if constexpr (sizeof(half) < sizeof(OutT)) {
      AscendC::Reg::UnPack<uint32_t, uint16_t>((AscendC::Reg::RegTensor<uint32_t> &)tmpVreg,
                                               (AscendC::Reg::RegTensor<uint16_t> &)tmpVreg);
    }
    AscendC::Reg::Cast<OutT, half, cast_trait_out>(dstVreg, tmpVreg, exMaskReg);
    // int4x2_t 目标已在函数开头提前返回，此处 OutT 不再是打包类型
    GenStoreInstr<half, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendInt8ToFloat(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                  uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                        AscendC::Reg::MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::UNKNOWN};

  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::RegTensor<half> tmpVreg;
  AscendC::Reg::MaskReg stMaskReg, exMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<OutT>(sreg);
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Cast<half, InT, castTrait>(tmpVreg, srcVreg, exMaskReg);
    AscendC::Reg::Cast<OutT, half, castTrait>(dstVreg, tmpVreg, exMaskReg);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendFloatToInt8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                  uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait castTraitFloatToHalf = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
      AscendC::RoundMode::CAST_TRUNC};

  static constexpr AscendC::Reg::CastTrait castTraitHalfToInt8 = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
      AscendC::RoundMode::CAST_TRUNC};

  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::RegTensor<half> tmpVreg;
  AscendC::Reg::MaskReg stMaskReg, exMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<InT>(sreg);
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Cast<half, InT, castTraitFloatToHalf>(tmpVreg, srcVreg, exMaskReg);
    AscendC::Reg::Cast<OutT, half, castTraitHalfToInt8>(dstVreg, tmpVreg, exMaskReg);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendInt8ToInt16(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                  uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                        AscendC::Reg::MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::UNKNOWN};

  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::MaskReg stMaskReg, exMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<OutT>(sreg);
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Cast<OutT, InT, castTrait>(dstVreg, srcVreg, exMaskReg);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendInt16ToInt8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                  uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait castTraitHalfToInt8 = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
      AscendC::RoundMode::CAST_TRUNC};

  static constexpr AscendC::Reg::CastTrait castTraitInt16ToHalf = {
      AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
      AscendC::RoundMode::CAST_RINT};

  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::RegTensor<half> tmpVreg;
  AscendC::Reg::MaskReg stMaskReg, exMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<InT>(sreg);
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Cast<half, InT, castTraitInt16ToHalf>(tmpVreg, srcVreg, exMaskReg);
    AscendC::Reg::Cast<OutT, half, castTraitHalfToInt8>(dstVreg, tmpVreg, exMaskReg);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendInt16ToUint8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                   uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                        AscendC::Reg::MaskMergeMode::ZEROING,
                                                        AscendC::RoundMode::UNKNOWN};

  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::MaskReg stMaskReg, exMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<InT>(sreg);
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Cast<OutT, InT, castTrait>(dstVreg, srcVreg, exMaskReg);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendFloatBool(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                uint32_t repeatTimes, uint32_t innerLoopStride) {
  uint32_t sreg = static_cast<uint32_t>(count);
  int16_t shift = 31;
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<uint32_t> negVreg, u32Vreg, unsignVreg, notVreg;
  AscendC::Reg::MaskReg stMaskReg, exMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::Duplicate(unsignVreg, 0x7FFFFFFF, exMaskReg);

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<float>(sreg);
    AscendC::Reg::DataCopy(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::And(u32Vreg, (AscendC::Reg::RegTensor<uint32_t> &)srcVreg, unsignVreg, exMaskReg);
    AscendC::Reg::Not(notVreg, u32Vreg, exMaskReg);
    AscendC::Reg::Adds(negVreg, notVreg, 1u, exMaskReg);
    AscendC::Reg::Or(u32Vreg, negVreg, u32Vreg, exMaskReg);
    AscendC::Reg::ShiftRights(u32Vreg, u32Vreg, shift, exMaskReg);
    AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
        (__ubuf__ uint8_t *)(dstUb + innerLoopStride * i), (AscendC::Reg::RegTensor<uint8_t> &)u32Vreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendInt64Bool(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                uint32_t repeatTimes, uint32_t innerLoopStride) {
  AscendC::Reg::RegTensor<InT> oneReg, zeroReg;
  AscendC::Reg::MaskReg b64MaskReg, b32MaskReg, allMaskReg, cmpMaskReg;
  AscendC::Reg::RegTensor<InT> srcReg, tmpReg;
  AscendC::Reg::RegTensor<uint32_t> dstReg;
  allMaskReg = AscendC::Reg::CreateMask<int64_t, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::Duplicate(oneReg, 0x1, allMaskReg);
  AscendC::Reg::Duplicate(zeroReg, 0x0, allMaskReg);

  for (uint32_t i = 0; i < repeatTimes; i++) {
    uint32_t blockCount = static_cast<uint32_t>(count) - i * innerLoopStride;
    blockCount = blockCount < innerLoopStride ? blockCount : innerLoopStride;
    uint32_t b64Sreg = blockCount;
    uint32_t b32Sreg = blockCount;
    b64MaskReg = AscendC::Reg::UpdateMask<int64_t>(b64Sreg);
    b32MaskReg = AscendC::Reg::UpdateMask<int32_t>(b32Sreg);
    AscendC::Reg::DataCopy(srcReg, srcUb + innerLoopStride * i);
    AscendC::Reg::Compares<InT, AscendC::CMPMODE::EQ>(cmpMaskReg, srcReg, static_cast<InT>(0), b64MaskReg);
    AscendC::Reg::Select(tmpReg, zeroReg, oneReg, cmpMaskReg);
    AscendC::Reg::Pack((AscendC::Reg::RegTensor<uint32_t> &)dstReg, (AscendC::Reg::RegTensor<InT> &)tmpReg);
    AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
        (__ubuf__ uint8_t *)(dstUb + innerLoopStride * i), (AscendC::Reg::RegTensor<uint8_t> &)dstReg, b32MaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendInt32Bool(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                uint32_t repeatTimes, uint32_t innerLoopStride) {
  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> oneReg, zeroReg;
  AscendC::Reg::MaskReg stMaskReg, allMaskReg, cmpMaskReg;
  AscendC::Reg::RegTensor<InT> srcReg;
  AscendC::Reg::RegTensor<InT> dstReg;
  allMaskReg = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::Duplicate(oneReg, 0x1, allMaskReg);
  AscendC::Reg::Duplicate(zeroReg, 0x0, allMaskReg);

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<int32_t>(sreg);
    AscendC::Reg::DataCopy(srcReg, srcUb + innerLoopStride * i);
    AscendC::Reg::Compares<InT, AscendC::CMPMODE::EQ>(cmpMaskReg, srcReg, static_cast<InT>(0), stMaskReg);
    AscendC::Reg::Select(dstReg, zeroReg, oneReg, cmpMaskReg);
    AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
        (__ubuf__ uint8_t *)(dstUb + innerLoopStride * i), (AscendC::Reg::RegTensor<uint8_t> &)dstReg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendSmallIntBool(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                   uint32_t repeatTimes, uint32_t innerLoopStride) {
  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> oneReg, zeroReg, srcReg, dstReg;
  AscendC::Reg::MaskReg stMaskReg, allMaskReg, cmpMaskReg;
  allMaskReg = AscendC::Reg::CreateMask<InT, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::Duplicate(oneReg, 0x1, allMaskReg);
  AscendC::Reg::Duplicate(zeroReg, 0x0, allMaskReg);

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<InT>(sreg);
    AscendC::Reg::DataCopy(srcReg, srcUb + innerLoopStride * i);
    AscendC::Reg::Compares<InT, AscendC::CMPMODE::EQ>(cmpMaskReg, srcReg, static_cast<InT>(0), stMaskReg);
    AscendC::Reg::Select(dstReg, zeroReg, oneReg, cmpMaskReg);
    if constexpr (sizeof(InT) == 2) {
      AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::StoreDist::DIST_PACK_B16>(
          (__ubuf__ uint8_t *)(dstUb + innerLoopStride * i), (AscendC::Reg::RegTensor<uint8_t> &)dstReg, stMaskReg);
    } else {
      AscendC::Reg::DataCopy((__ubuf__ uint8_t *)(dstUb + innerLoopStride * i),
                             (AscendC::Reg::RegTensor<uint8_t> &)dstReg, stMaskReg);
    }
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendB64(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                          uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait cast_trait_b64 = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING, roundMode};

  uint32_t b64_sreg = GetVecLen() / sizeof(int64_t);
  uint32_t b32_sreg = GetVecLen() / sizeof(int64_t);
  uint32_t tailnum = count % innerLoopStride;
  uint32_t tailCtrl = (tailnum >= 0) ? 1 : 0;
  tailnum = (tailnum == 0) ? innerLoopStride : tailnum;

  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg, tmpoutVreg;
  AscendC::Reg::MaskReg maskReg, b64MaskReg, b32MaskReg, tailMaskReg;
  AscendC::Reg::MaskReg fullMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

  b64MaskReg = AscendC::Reg::UpdateMask<int64_t>(b64_sreg);
  b32MaskReg = AscendC::Reg::UpdateMask<int32_t>(b32_sreg);

  AscendC::Reg::MaskReg fullMask2 = AscendC::Reg::CreateMask<uint64_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < (repeatTimes - 1); i++) {
    if constexpr (sizeof(InT) < sizeof(OutT)) {
      AscendC::Reg::DataCopy<InT, AscendC::Reg::LoadDist::DIST_UNPACK_B32>(srcVreg, srcUb + innerLoopStride * i);
      AscendC::Reg::Cast<OutT, InT, cast_trait_b64>(dstVreg, srcVreg, fullMask);
      AscendC::Reg::DataCopy(dstUb + innerLoopStride * i, dstVreg, b64MaskReg);
    } else {
      AscendC::Reg::DataCopy((AscendC::Reg::RegTensor<int64_t> &)srcVreg,
                             (__ubuf__ int64_t *&)srcUb + innerLoopStride * i);
      AscendC::Reg::Cast<OutT, InT, cast_trait_b64>(tmpoutVreg, srcVreg, fullMask2);
      AscendC::Reg::Pack((AscendC::Reg::RegTensor<uint32_t> &)dstVreg, (AscendC::Reg::RegTensor<InT> &)tmpoutVreg);
      AscendC::Reg::DataCopy((__ubuf__ OutT *&)dstUb + innerLoopStride * i, (AscendC::Reg::RegTensor<OutT> &)dstVreg,
                             b32MaskReg);
    }
  }

  tailMaskReg = AscendC::Reg::UpdateMask<OutT>(tailnum);
  for (uint32_t i = 0; i < tailCtrl; i++) {
    if constexpr (sizeof(InT) < sizeof(OutT)) {
      AscendC::Reg::DataCopy<InT, AscendC::Reg::LoadDist::DIST_UNPACK_B32>(
          srcVreg, srcUb + innerLoopStride * (repeatTimes - 1) + innerLoopStride * i);
      AscendC::Reg::Cast<OutT, InT, cast_trait_b64>(dstVreg, srcVreg, fullMask);
      AscendC::Reg::DataCopy(dstUb + innerLoopStride * (repeatTimes - 1) + innerLoopStride * i, dstVreg, tailMaskReg);
    } else {
      AscendC::Reg::DataCopy((AscendC::Reg::RegTensor<int64_t> &)srcVreg,
                             (__ubuf__ int64_t *&)srcUb + innerLoopStride * i + innerLoopStride * (repeatTimes - 1));
      AscendC::Reg::Cast<OutT, InT, cast_trait_b64>(tmpoutVreg, srcVreg, fullMask2);
      AscendC::Reg::Pack((AscendC::Reg::RegTensor<uint32_t> &)dstVreg, (AscendC::Reg::RegTensor<InT> &)tmpoutVreg);
      AscendC::Reg::DataCopy((__ubuf__ OutT *&)dstUb + innerLoopStride * (repeatTimes - 1) + innerLoopStride * i,
                             (AscendC::Reg::RegTensor<OutT> &)dstVreg, tailMaskReg);
    }
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendB64Transfer(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                  uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait cast_trait_in = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
      GetCastRoundMode<InT, float>()};
  static constexpr AscendC::Reg::CastTrait cast_trait_out = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
      GetCastRoundMode<float, OutT>()};
  uint32_t sreg = static_cast<uint32_t>(count);
  uint32_t b64Sreg = static_cast<uint32_t>(count * 2);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::RegTensor<float> midVreg;
  AscendC::Reg::RegTensor<uint32_t> zeroVreg, tmpVreg;
  AscendC::Reg::MaskReg b64MaskReg, b32MaskReg, maskReg;
  constexpr uint8_t elePerBlkInT = GetDataBlockSizeInBytes() / sizeof(InT);
  constexpr uint8_t elePerBlkOutT = GetDataBlockSizeInBytes() / sizeof(OutT);
  AscendC::Reg::MaskReg fullPreg = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::Duplicate(zeroVreg, 0, fullPreg);

  for (uint32_t i = 0; i < repeatTimes; i++) {
    b32MaskReg = AscendC::Reg::UpdateMask<uint32_t>(sreg);
    b64MaskReg = AscendC::Reg::UpdateMask<uint32_t>(b64Sreg);
    if constexpr (sizeof(InT) < sizeof(float)) {
      AscendC::Reg::MaskPack(maskReg, b32MaskReg);
      GenLoadInstr<InT, float>(srcVreg, srcUb + innerLoopStride * i);
      AscendC::Reg::Cast<float, InT, cast_trait_in>(midVreg, srcVreg, b64MaskReg);

      AscendC::Reg::Interleave((AscendC::Reg::RegTensor<uint32_t> &)midVreg, tmpVreg,
                               (AscendC::Reg::RegTensor<uint32_t> &)midVreg, zeroVreg);
      AscendC::Reg::Cast<OutT, float, cast_trait_out>(dstVreg, midVreg, b64MaskReg);
      AscendC::Reg::DataCopy((__ubuf__ uint32_t *&)dstUb + innerLoopStride * i * 2,
                             (AscendC::Reg::RegTensor<uint32_t> &)dstVreg, b64MaskReg);
    } else {
      AscendC::Reg::DataCopy((AscendC::Reg::RegTensor<uint32_t> &)srcVreg,
                             (__ubuf__ uint32_t *&)srcUb + innerLoopStride * i * 2);
      AscendC::Reg::Cast<float, InT, cast_trait_in>(midVreg, srcVreg, b64MaskReg);
      AscendC::Reg::DeInterleave((AscendC::Reg::RegTensor<uint32_t> &)midVreg, tmpVreg,
                                 (AscendC::Reg::RegTensor<uint32_t> &)midVreg, zeroVreg);

      AscendC::Reg::MaskPack(maskReg, b64MaskReg);
      AscendC::Reg::Cast<OutT, float, cast_trait_out>(dstVreg, midVreg, b64MaskReg);
      GenStoreInstr<float, OutT>(dstUb + innerLoopStride * i, dstVreg, maskReg);
    }
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendInT(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                          uint32_t repeatTimes, uint32_t innerLoopStride, uint32_t mainBlockCount,
                                          uint32_t tailCount, uint32_t offset, uint32_t singleMainBlockCtrl) {
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::MaskReg mainBlockMask, tailBlockMask;
  mainBlockMask = AscendC::Reg::UpdateMask<InT>(mainBlockCount);
  tailBlockMask = AscendC::Reg::UpdateMask<InT>(tailCount);
  for (uint32_t i = 0; i < repeatTimes; i++) {
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, (AscendC::Reg::RegTensor<OutT> &)srcVreg, mainBlockMask);
    // unroll
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i + offset);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i + offset, (AscendC::Reg::RegTensor<OutT> &)srcVreg,
                             mainBlockMask);
  }
  for (uint16_t j = 0; j < singleMainBlockCtrl; ++j) {
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * repeatTimes * 2);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * repeatTimes * 2, (AscendC::Reg::RegTensor<OutT> &)srcVreg,
                             mainBlockMask);
  }
  GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * repeatTimes * 2 + singleMainBlockCtrl * innerLoopStride);
  GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * repeatTimes * 2 + singleMainBlockCtrl * innerLoopStride,
                           (AscendC::Reg::RegTensor<OutT> &)srcVreg, tailBlockMask);
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendS64U8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                            uint32_t repeatTimesUnRoll, uint32_t innerLoopStride, uint32_t tailCount,
                                            uint32_t repeatTimes, uint32_t tailBlockCtrl) {
  static constexpr AscendC::Reg::CastTrait cast_trait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                         AscendC::Reg::MaskMergeMode::ZEROING,
                                                         AscendC::RoundMode::CAST_TRUNC};

  uint32_t sreg = 32;

  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::RegTensor<uint32_t> tmp32Vreg;
  AscendC::Reg::RegTensor<uint16_t> tmp16Vreg;

  AscendC::Reg::MaskReg stMaskReg, tailMaskReg;

  stMaskReg = AscendC::Reg::UpdateMask<OutT>(sreg);

  for (uint32_t i = 0; i < repeatTimes; i++) {
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Pack<uint32_t, int64_t, AscendC::Reg::HighLowPart::LOWEST>(tmp32Vreg, srcVreg);
    AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(tmp16Vreg, tmp32Vreg);
    AscendC::Reg::Pack<uint8_t, uint16_t, AscendC::Reg::HighLowPart::LOWEST>(dstVreg, tmp16Vreg);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }

  for (uint32_t i = 0; i < tailBlockCtrl; i++) {
    tailMaskReg = AscendC::Reg::UpdateMask<OutT>(tailCount);
    GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * repeatTimes + innerLoopStride * i);
    AscendC::Reg::Pack<uint32_t, int64_t, AscendC::Reg::HighLowPart::LOWEST>(tmp32Vreg, srcVreg);
    AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(tmp16Vreg, tmp32Vreg);
    AscendC::Reg::Pack<uint8_t, uint16_t, AscendC::Reg::HighLowPart::LOWEST>(dstVreg, tmp16Vreg);
    GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * repeatTimes + innerLoopStride * i, dstVreg, tailMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendIntNarrow(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                uint32_t repeatTimes, uint32_t innerLoopStride) {
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<uint16_t> tmp16Vreg;
  AscendC::Reg::MaskReg stMaskReg;

  for (uint32_t i = 0; i < repeatTimes; i++) {
    uint32_t blockCount = static_cast<uint32_t>(count) - i * innerLoopStride;
    blockCount = blockCount < innerLoopStride ? blockCount : innerLoopStride;
    stMaskReg = AscendC::Reg::UpdateMask<OutT>(blockCount);
    AscendC::Reg::DataCopy(srcVreg, srcUb + innerLoopStride * i);
    if constexpr (sizeof(InT) == sizeof(int64_t)) {
      AscendC::Reg::RegTensor<uint32_t> tmp32Vreg;
      AscendC::Reg::Pack<uint32_t, InT, AscendC::Reg::HighLowPart::LOWEST>(tmp32Vreg, srcVreg);
      AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(tmp16Vreg, tmp32Vreg);
    } else {
      AscendC::Reg::Pack<uint16_t, InT, AscendC::Reg::HighLowPart::LOWEST>(tmp16Vreg, srcVreg);
    }
    if constexpr (sizeof(OutT) == sizeof(int8_t)) {
      AscendC::Reg::RegTensor<uint8_t> dstVreg;
      AscendC::Reg::Pack<uint8_t, uint16_t, AscendC::Reg::HighLowPart::LOWEST>(dstVreg, tmp16Vreg);
      AscendC::Reg::DataCopy(dstUb + innerLoopStride * i, (AscendC::Reg::RegTensor<OutT> &)dstVreg, stMaskReg);
    } else {
      AscendC::Reg::DataCopy(dstUb + innerLoopStride * i, (AscendC::Reg::RegTensor<OutT> &)tmp16Vreg, stMaskReg);
    }
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendIntNTo64(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                               uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                        AscendC::Reg::MaskMergeMode::ZEROING, roundMode};
  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<int32_t> midVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::MaskReg stMaskReg;
  AscendC::Reg::MaskReg exMaskReg = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<int64_t>(sreg);
    // Load with the int32 layout required by the intermediate cast.
    GenLoadInstr<InT, int32_t>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Cast<int32_t, InT, castTrait>(midVreg, srcVreg, exMaskReg);
    // Signed UnPack expands the lower half of midVreg into int64 elements.
    AscendC::Reg::UnPack<int64_t, int32_t>(dstVreg, midVreg);
    AscendC::Reg::DataCopy(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendFloatToUint(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                  uint32_t repeatTimes, uint32_t innerLoopStride) {
  // Fixed SAT matches the b64Cast branch's effective f32->int64 saturation after the dispatch clears
  // CTRL[60]. The NO_SAT narrowing keeps in-range uint32 values intact across the 64-to-32 cut.
  static constexpr AscendC::Reg::CastTrait floatToInt64Trait = {
      AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
      AscendC::RoundMode::CAST_TRUNC};
  static constexpr AscendC::Reg::CastTrait narrowTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::UNKNOWN};
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::MaskReg exMaskReg, stMaskReg;
  exMaskReg = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

  for (uint32_t i = 0; i < repeatTimes; i++) {
    uint32_t blockCount = static_cast<uint32_t>(count) - i * innerLoopStride;
    blockCount = blockCount < innerLoopStride ? blockCount : innerLoopStride;
    if constexpr (sizeof(OutT) == sizeof(uint64_t)) {
      stMaskReg = AscendC::Reg::UpdateMask<OutT>(blockCount);
    } else {
      stMaskReg = AscendC::Reg::UpdateMask<InT>(blockCount);
    }
    if constexpr (sizeof(OutT) <= sizeof(uint16_t)) {
      AscendC::Reg::RegTensor<int32_t> midVreg;
      AscendC::Reg::DataCopy(srcVreg, srcUb + innerLoopStride * i);
      CastFloatToInt32WithSaturation<roundMode>(midVreg, srcVreg, exMaskReg);
      AscendC::Reg::Cast<OutT, int32_t, narrowTrait>(dstVreg, midVreg, exMaskReg);
      GenStoreInstr<InT, OutT>(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
    } else {
      AscendC::Reg::DataCopy<InT, AscendC::Reg::LoadDist::DIST_UNPACK_B32>(srcVreg, srcUb + innerLoopStride * i);
      if constexpr (sizeof(OutT) == sizeof(uint32_t)) {
        AscendC::Reg::RegTensor<int64_t> midVreg;
        AscendC::Reg::Cast<int64_t, InT, floatToInt64Trait>(midVreg, srcVreg, exMaskReg);
        AscendC::Reg::Pack<OutT, int64_t>(dstVreg, midVreg);
      } else {
        AscendC::Reg::Cast<int64_t, InT, floatToInt64Trait>((AscendC::Reg::RegTensor<int64_t> &)dstVreg, srcVreg,
                                                            exMaskReg);
      }
      AscendC::Reg::DataCopy(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
    }
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendUintToFloat(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                  uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                        AscendC::Reg::MaskMergeMode::ZEROING, roundMode};
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::MaskReg stMaskReg, exMaskReg;
  if constexpr (sizeof(InT) == sizeof(uint16_t)) {
    exMaskReg = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
  } else {
    exMaskReg = AscendC::Reg::CreateMask<int64_t, AscendC::Reg::MaskPattern::ALL>();
  }

  for (uint32_t i = 0; i < repeatTimes; i++) {
    uint32_t blockCount = static_cast<uint32_t>(count) - i * innerLoopStride;
    blockCount = blockCount < innerLoopStride ? blockCount : innerLoopStride;
    stMaskReg = AscendC::Reg::UpdateMask<OutT>(blockCount);
    if constexpr (sizeof(InT) == sizeof(uint16_t)) {
      GenLoadInstr<InT, OutT>(srcVreg, srcUb + innerLoopStride * i);
      AscendC::Reg::Cast<OutT, int32_t, castTrait>(dstVreg, (AscendC::Reg::RegTensor<int32_t> &)srcVreg, exMaskReg);
    } else {
      AscendC::Reg::RegTensor<OutT> tmpVreg;
      AscendC::Reg::DataCopy<InT, AscendC::Reg::LoadDist::DIST_UNPACK_B32>(srcVreg, srcUb + innerLoopStride * i);
      AscendC::Reg::Cast<OutT, int64_t, castTrait>(tmpVreg, (AscendC::Reg::RegTensor<int64_t> &)srcVreg, exMaskReg);
      AscendC::Reg::Pack<uint32_t, int64_t>((AscendC::Reg::RegTensor<uint32_t> &)dstVreg,
                                            (AscendC::Reg::RegTensor<int64_t> &)tmpVreg);
    }
    AscendC::Reg::DataCopy(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendUint64ToFloat(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                    uint32_t repeatTimes, uint32_t innerLoopStride) {
  static constexpr AscendC::Reg::CastTrait castTrait = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                        AscendC::Reg::MaskMergeMode::ZEROING, roundMode};
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<OutT> tmpVreg, dstVreg, correctionVreg, zeroVreg, offsetVreg;
  AscendC::Reg::MaskReg stMaskReg, negativeMaskReg;
  AscendC::Reg::MaskReg b64MaskReg = AscendC::Reg::CreateMask<int64_t, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::MaskReg b32MaskReg = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::Duplicate(zeroVreg, 0.0f, b32MaskReg);
  AscendC::Reg::Duplicate(offsetVreg, 18446744073709551616.0f, b32MaskReg);

  for (uint32_t i = 0; i < repeatTimes; i++) {
    uint32_t blockCount = static_cast<uint32_t>(count) - i * innerLoopStride;
    blockCount = blockCount < innerLoopStride ? blockCount : innerLoopStride;
    stMaskReg = AscendC::Reg::UpdateMask<OutT>(blockCount);
    AscendC::Reg::DataCopy(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::Cast<OutT, int64_t, castTrait>(tmpVreg, (AscendC::Reg::RegTensor<int64_t> &)srcVreg, b64MaskReg);
    AscendC::Reg::Pack<uint32_t, int64_t>((AscendC::Reg::RegTensor<uint32_t> &)dstVreg,
                                          (AscendC::Reg::RegTensor<int64_t> &)tmpVreg);
    // Rebuild the predicate after packing, so its lanes match the compact float layout.
    AscendC::Reg::Compares<OutT, AscendC::CMPMODE::LT>(negativeMaskReg, dstVreg, 0.0f, stMaskReg);
    AscendC::Reg::Select(correctionVreg, offsetVreg, zeroVreg, negativeMaskReg);
    AscendC::Reg::Add(dstVreg, dstVreg, correctionVreg, stMaskReg);
    AscendC::Reg::DataCopy(dstUb + innerLoopStride * i, dstVreg, stMaskReg);
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_callee__ inline void CastExtendU8S64(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                            uint32_t repeatTimes, uint32_t innerLoopStride) {
  uint32_t sreg = static_cast<uint32_t>(count);
  AscendC::Reg::RegTensor<InT> srcVreg;
  AscendC::Reg::RegTensor<uint64_t> tmpU64Vreg;
  AscendC::Reg::RegTensor<OutT> dstVreg;
  AscendC::Reg::MaskReg stMaskReg;

  for (uint32_t i = 0; i < repeatTimes; i++) {
    stMaskReg = AscendC::Reg::UpdateMask<int64_t>(sreg);
    AscendC::Reg::DataCopy<uint8_t, AscendC::Reg::LoadDist::DIST_UNPACK4_B8>(srcVreg, srcUb + innerLoopStride * i);
    AscendC::Reg::UnPack<uint64_t, uint32_t>(tmpU64Vreg, (AscendC::Reg::RegTensor<uint32_t> &)srcVreg);
    AscendC::Reg::DataCopy(dstUb + innerLoopStride * i, (AscendC::Reg::RegTensor<int64_t> &)tmpU64Vreg, stMaskReg);
  }
}

template <auto func, typename InT, typename OutT>
__simd_callee__ inline void CastRows(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                     uint32_t repeatTimes, uint32_t innerLoopStride, uint32_t loopNum,
                                     uint32_t outputStride, uint32_t inputStride) {
  for (uint32_t i = 0; i < loopNum; i++) {
    if constexpr (std::is_same_v<InT, int4x2_t>) {
      func(dstUb + i * outputStride, srcUb + i * inputStride / 2, count, repeatTimes, innerLoopStride);
    } else if constexpr (std::is_same_v<OutT, int4x2_t>) {
      func(dstUb + i * outputStride / 2, srcUb + i * inputStride, count, repeatTimes, innerLoopStride);
    } else {
      func(dstUb + i * outputStride, srcUb + i * inputStride, count, repeatTimes, innerLoopStride);
    }
  }
}

struct CastLayout {
  uint32_t count;
  uint32_t loopNum;
  uint32_t outputStride;
  uint32_t inputStride;
};

template <uint8_t dim>
__aicore__ inline CastLayout GetCastLayout(const uint32_t (&dims)[dim], const uint32_t (&outputStride)[dim],
                                           const uint32_t (&inputStride)[dim]) {
  static_assert(dim == 1 || dim == 2, "CastExtend dim must be 1 or 2");
  if constexpr (dim == 1) {
    return {dims[0], 1, 0, 0};
  } else {
    if (outputStride[0] == dims[1] && inputStride[0] == dims[1]) {
      return {dims[0] * dims[1], 1, 0, 0};
    }
    return {dims[1], dims[0], outputStride[0], inputStride[0]};
  }
}

template <auto func, bool acrossRows, typename InT, typename OutT>
__simd_vf__ inline void CastExtendImplVF(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, uint32_t count,
                                         uint32_t repeatTimes, uint32_t innerLoopStride, uint32_t loopNum,
                                         uint32_t outputStride, uint32_t inputStride) {
  if constexpr (!acrossRows) {
    CastRows<func>(dstUb, srcUb, count, repeatTimes, innerLoopStride, loopNum, outputStride, inputStride);
  } else {
    const uint32_t dstStep = std::is_same_v<OutT, int4x2_t> ? innerLoopStride / 2 : innerLoopStride;
    const uint32_t srcStep = std::is_same_v<InT, int4x2_t> ? innerLoopStride / 2 : innerLoopStride;
    const uint32_t lastBlock = repeatTimes - 1;
    for (uint32_t block = 0; block < lastBlock; ++block) {
      CastRows<func>(dstUb + block * dstStep, srcUb + block * srcStep, innerLoopStride, 1, innerLoopStride, loopNum,
                     outputStride, inputStride);
    }
    const uint32_t lastWidth = count - lastBlock * innerLoopStride;
    CastRows<func>(dstUb + lastBlock * dstStep, srcUb + lastBlock * srcStep, lastWidth, 1, innerLoopStride, loopNum,
                   outputStride, inputStride);
  }
}

template <typename T>
__aicore__ inline uintptr_t CastSpanBytes(uint32_t rows, uint32_t stride, uint32_t count) {
  const uintptr_t elements = static_cast<uintptr_t>(rows - 1) * stride + count;
  if constexpr (std::is_same_v<T, int4x2_t>) {
    return (elements + 1) / 2;
  }
  return elements * sizeof(T);
}

template <typename InT, typename OutT>
__aicore__ inline bool CastBuffersDisjoint(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout) {
  const uintptr_t src = reinterpret_cast<uintptr_t>(srcUb);
  const uintptr_t dst = reinterpret_cast<uintptr_t>(dstUb);
  return src < dst ? dst - src >= CastSpanBytes<InT>(layout.loopNum, layout.inputStride, layout.count)
                   : src - dst >= CastSpanBytes<OutT>(layout.loopNum, layout.outputStride, layout.count);
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_vf__ inline void CastPackedRowsVF(__ubuf__ OutT *dst, __ubuf__ InT *src, uint32_t columns, uint32_t outputStride,
                                         uint32_t inputStride, uint32_t batches, uint32_t tailRows) {
  constexpr uint32_t inputLanes = GetVecLen() / sizeof(InT);
  constexpr uint32_t outputLanes = GetVecLen() / sizeof(OutT);
  constexpr bool widening = sizeof(InT) < sizeof(OutT);
  AscendC::Reg::RegTensor<int16_t> lane, column, index;
  AscendC::Reg::RegTensor<InT> values;
  AscendC::Reg::RegTensor<OutT> result;
  AscendC::Reg::RegTensor<std::conditional_t<widening, InT, OutT>> packed;
  auto full = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::MaskReg storeMask;
  AscendC::Reg::Arange(lane, 0);
  AscendC::Reg::Duplicate(column, static_cast<int16_t>((widening ? inputStride : outputStride) - 1), full);
  AscendC::Reg::And(column, lane, column, full);
  AscendC::Reg::CompareScalar<int16_t, CMPMODE::LT>(storeMask, column,
                                                    static_cast<int16_t>(widening ? columns * 2 : columns), full);
  if constexpr (widening) {
    AscendC::Reg::ShiftRights(index, column, static_cast<int16_t>(1), full);
    AscendC::Reg::Sub(index, lane, index, full);
  } else {
    AscendC::Reg::Add(index, lane, column, full);
  }
  for (uint32_t batch = 0; batch < batches; ++batch) {
    if constexpr (widening) {
      AscendC::Reg::DataCopy(packed, src + batch * inputLanes);
      AscendC::Reg::Gather(values, packed, (AscendC::Reg::RegTensor<uint16_t> &)index);
      CastRegisters<InT, OutT, roundMode>(result, values, storeMask);
      AscendC::Reg::DataCopy(dst + batch * outputLanes, result, storeMask);
    } else {
      AscendC::Reg::DataCopy(values, src + batch * inputLanes);
      CastRegisters<InT, OutT, roundMode>(result, values, full);
      AscendC::Reg::Gather(packed, result, (AscendC::Reg::RegTensor<uint16_t> &)index);
      AscendC::Reg::DataCopy(dst + batch * outputLanes, packed, storeMask);
    }
  }
  constexpr auto func = CastExtendCommon<InT, OutT, roundMode>;
  CastRows<func>(dst + batches * outputLanes, src + batches * inputLanes, columns, 1, GetVecLen() / sizeof(uint32_t),
                 tailRows, outputStride, inputStride);
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__simd_vf__ inline void CastColumnsVF(__ubuf__ OutT *dst, __ubuf__ InT *src, uint32_t rows, uint32_t columns,
                                      uint32_t outputStride, uint32_t inputStride, uint32_t batches) {
  constexpr uint32_t lanes = GetVecLen() / sizeof(uint32_t);
  using SrcIndex = std::conditional_t<sizeof(InT) == 2, uint16_t, uint32_t>;
  using DstIndex = std::conditional_t<sizeof(OutT) == 2, uint16_t, uint32_t>;
  AscendC::Reg::RegTensor<int32_t> row, srcIndex, dstIndex;
  AscendC::Reg::RegTensor<InT> values;
  AscendC::Reg::RegTensor<OutT> result;
  auto full = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
  AscendC::Reg::Arange(row, 0);
  AscendC::Reg::Muls(srcIndex, row, static_cast<int32_t>(inputStride), full);
  AscendC::Reg::Muls(dstIndex, row, static_cast<int32_t>(outputStride), full);
  for (uint32_t batch = 0; batch < batches; ++batch) {
    auto mask = AscendC::Reg::UpdateMask<uint32_t>(rows);
    for (uint32_t column = 0; column < columns; ++column) {
      AscendC::Reg::Gather(values, src + batch * lanes * inputStride + column,
                           (AscendC::Reg::RegTensor<SrcIndex> &)srcIndex, mask);
      CastRegisters<InT, OutT, roundMode>(result, values, mask);
      AscendC::Reg::Scatter(dst + batch * lanes * outputStride + column, result,
                            (AscendC::Reg::RegTensor<DstIndex> &)dstIndex, mask);
    }
  }
}

template <typename InT, typename OutT, AscendC::RoundMode roundMode>
__aicore__ inline void CastStridedRows(__ubuf__ OutT *dst, __ubuf__ InT *src, const CastLayout &layout) {
  if constexpr (sizeof(InT) != sizeof(OutT)) {
    const uint32_t rowBytes = layout.inputStride * sizeof(InT);
    if (rowBytes == layout.outputStride * sizeof(OutT) && rowBytes <= GetVecLen() / 2 &&
        (rowBytes & (rowBytes - 1)) == 0) {
      const uint32_t rowsPerBatch = GetVecLen() / rowBytes;
      const uint32_t batches = (layout.loopNum - 1) / rowsPerBatch;
      CastPackedRowsVF<InT, OutT, roundMode>(dst, src, layout.count, layout.outputStride, layout.inputStride, batches,
                                             layout.loopNum - batches * rowsPerBatch);
      return;
    }
  }
  constexpr uint32_t lanes = GetVecLen() / sizeof(uint32_t);
  const uint32_t batches = (layout.loopNum + lanes - 1) / lanes;
  CastColumnsVF<InT, OutT, roundMode>(dst, src, layout.loopNum, layout.count, layout.outputStride, layout.inputStride,
                                      batches);
}

template <auto func, typename InT, typename OutT>
__aicore__ inline void CastExtendImpl(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout,
                                      uint32_t repeatTimes, uint32_t innerLoopStride) {
  bool acrossRows = layout.loopNum > 1 && layout.count / innerLoopStride <= layout.loopNum;
  if (acrossRows && repeatTimes > 1) {
    acrossRows = CastBuffersDisjoint(dstUb, srcUb, layout);
  }
  if (acrossRows) {
    CastExtendImplVF<func, true>(dstUb, srcUb, layout.count, repeatTimes, innerLoopStride, layout.loopNum,
                                 layout.outputStride, layout.inputStride);
  } else {
    CastExtendImplVF<func, false>(dstUb, srcUb, layout.count, repeatTimes, innerLoopStride, layout.loopNum,
                                  layout.outputStride, layout.inputStride);
  }
}

template <auto func, typename InT, typename OutT>
__simd_vf__ inline void CastExtendImplOptimizeVF(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                 uint32_t repeatTimes, uint32_t innerLoopStride,
                                                 uint32_t mainBlockCount, uint32_t tailCount, uint32_t offset,
                                                 uint32_t singleMainBlockCtrl, uint32_t loopNum, uint32_t outputStride,
                                                 uint32_t inputStride) {
  for (uint32_t i = 0; i < loopNum; i++) {
    if constexpr (std::is_same_v<InT, int4x2_t>) {
      func(dstUb + i * outputStride, srcUb + i * inputStride / 2, count, repeatTimes, innerLoopStride, mainBlockCount,
           tailCount, offset, singleMainBlockCtrl);
    } else if constexpr (std::is_same_v<OutT, int4x2_t>) {
      func(dstUb + i * outputStride / 2, srcUb + i * inputStride, count, repeatTimes, innerLoopStride, mainBlockCount,
           tailCount, offset, singleMainBlockCtrl);
    } else {
      func(dstUb + i * outputStride, srcUb + i * inputStride, count, repeatTimes, innerLoopStride, mainBlockCount,
           tailCount, offset, singleMainBlockCtrl);
    }
  }
}

template <auto func, typename InT, typename OutT>
__aicore__ inline void CastExtendImplOptimize(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout,
                                              uint32_t innerLoopStride) {
  const uint32_t count = layout.count;
  const uint32_t mainBlockCount = innerLoopStride;
  uint32_t tailCount = count % innerLoopStride;
  uint32_t repeatTime = count / innerLoopStride;
  if (tailCount == 0 && repeatTime > 0) {
    repeatTime--;
    tailCount += innerLoopStride;
  }
  uint32_t repeatTimesUnRoll = repeatTime / 2;
  uint32_t singleMainBlockCtrl = repeatTime % 2;
  uint32_t offset = repeatTimesUnRoll * innerLoopStride;
  CastExtendImplOptimizeVF<func, InT, OutT>(dstUb, srcUb, count, repeatTimesUnRoll, innerLoopStride, mainBlockCount,
                                            tailCount, offset, singleMainBlockCtrl, layout.loopNum, layout.outputStride,
                                            layout.inputStride);
}

template <auto func, typename InT, typename OutT>
__simd_vf__ inline void CastExtendImplOptimizeS64U8VF(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const int64_t count,
                                                      uint32_t repeatTimesUnRoll, uint32_t innerLoopStride,
                                                      uint32_t tailCount, uint32_t repeatTimes, uint32_t tailBlockCtrl,
                                                      uint32_t loopNum, uint32_t outputStride, uint32_t inputStride) {
  for (uint32_t i = 0; i < loopNum; i++) {
    func(dstUb + i * outputStride, srcUb + i * inputStride, count, repeatTimesUnRoll, innerLoopStride, tailCount,
         repeatTimes, tailBlockCtrl);
  }
}

template <auto func, typename InT, typename OutT>
__aicore__ inline void CastExtendImplOptimizeS64U8(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout,
                                                   uint32_t innerLoopStride) {
  const uint32_t tailCount = layout.count % innerLoopStride;
  const uint32_t repeatTimes = layout.count / innerLoopStride;
  CastExtendImplOptimizeS64U8VF<func, InT, OutT>(dstUb, srcUb, layout.count, repeatTimes, innerLoopStride, tailCount,
                                                 repeatTimes, tailCount != 0, layout.loopNum, layout.outputStride,
                                                 layout.inputStride);
}

template <typename InT, typename OutT, uint8_t dim, AscendC::RoundMode roundMode>
__aicore__ inline void CastExtendDefault(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout,
                                         uint32_t repeatTimes, uint32_t innerLoopStride) {
  const uint32_t count = layout.count;
#if defined(__NPU_ARCH__) && \
    ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
  AscendC::SetCtrlSpr<60, 60>(0);
#endif
  constexpr auto func = CastExtendCommon<InT, OutT, roundMode>;
  if constexpr (dim == 2 && (sizeof(InT) == 2 || sizeof(InT) == 4) && (sizeof(OutT) == 2 || sizeof(OutT) == 4) &&
                (sizeof(InT) == 4 || sizeof(OutT) == 4)) {
    constexpr uint32_t lanes = GetVecLen() / sizeof(uint32_t);
    constexpr uint32_t maxStride = UINT16_MAX / (lanes - 1);
    if (layout.loopNum >= lanes && count <= lanes / 8 && layout.inputStride >= count && layout.outputStride >= count &&
        layout.inputStride <= maxStride && layout.outputStride <= maxStride &&
        CastBuffersDisjoint(dstUb, srcUb, layout)) {
      CastStridedRows<InT, OutT, roundMode>(dstUb, srcUb, layout);
      return;
    }
  }
  CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
}

template <typename InT, typename OutT, uint8_t dim, AscendC::RoundMode roundMode>
__aicore__ inline void CastExtendUnsigned(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout,
                                          uint32_t repeatTimes, uint32_t innerLoopStride) {
  if constexpr (SupportType<Tuple<OutT, InT>, Tuple<uint8_t, float>, Tuple<uint16_t, float>, Tuple<uint32_t, float>,
                            Tuple<uint64_t, float>>()) {
    // Same single-instruction switch as the default branch; no runtime CTRL probing.
#if defined(__NPU_ARCH__) && \
    ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
    AscendC::SetCtrlSpr<60, 60>(0);
#endif
    constexpr auto func = CastExtendFloatToUint<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<float, uint16_t>, Tuple<float, uint32_t>>()) {
    constexpr auto func = CastExtendUintToFloat<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<float, uint64_t>>()) {
    constexpr auto func = CastExtendUint64ToFloat<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int64_t, uint8_t>>()) {
    constexpr auto func = CastExtendU8S64<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else {
    CastExtendDefault<InT, OutT, dim, roundMode>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  }
}

template <typename InT, typename OutT, uint8_t dim, AscendC::RoundMode roundMode>
__aicore__ inline void CastExtendInteger(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout,
                                         uint32_t repeatTimes, uint32_t innerLoopStride) {
  constexpr bool s64U8Cast = SupportType<Tuple<OutT, InT>, Tuple<uint8_t, int64_t>>();
  if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int8_t, int32_t>, Tuple<int16_t, int64_t>,
                            Tuple<int8_t, int64_t>>()) {
    constexpr auto func = CastExtendIntNarrow<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (s64U8Cast) {
    constexpr auto func = CastExtendS64U8<InT, OutT, roundMode>;
    CastExtendImplOptimizeS64U8<func>(dstUb, srcUb, layout, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<float, int8_t>>()) {
    constexpr auto func = CastExtendInt8ToFloat<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int8_t, float>>()) {
    constexpr auto func = CastExtendFloatToInt8<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int16_t, int8_t>>()) {
    constexpr auto func = CastExtendInt8ToInt16<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int8_t, int16_t>>()) {
    constexpr auto func = CastExtendInt16ToInt8<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<uint8_t, int16_t>>()) {
#if defined(__NPU_ARCH__) && \
    ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
    AscendC::SetCtrlSpr<60, 60>(0);
#endif
    constexpr auto func = CastExtendInt16ToUint8<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (SupportType<Tuple<OutT, InT>, Tuple<int64_t, int8_t>, Tuple<int64_t, int16_t>>()) {
    constexpr auto func = CastExtendIntNTo64<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else {
    CastExtendUnsigned<InT, OutT, dim, roundMode>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  }
}

template <typename InT, typename OutT, uint8_t dim, AscendC::RoundMode roundMode>
__aicore__ inline void CastExtendByWidth(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout,
                                         uint32_t repeatTimes, uint32_t innerLoopStride) {
  constexpr bool b4Cast = SupportType<Tuple<OutT, InT>, Tuple<half, int4x2_t>, Tuple<int4x2_t, half>>();
  constexpr bool b8Cast =
      AscendC::IsSameType<InT, uint8_t>::value && AscendC::SupportType<OutT, float, int32_t, int16_t, int4x2_t>();

  constexpr bool b64Cast = SupportType<Tuple<OutT, InT>, Tuple<float, int64_t>, Tuple<int64_t, float>,
                                       Tuple<int32_t, int64_t>, Tuple<int64_t, int32_t>>();

  constexpr bool b64CastWithTransfer =
      SupportType<Tuple<OutT, InT>, Tuple<half, int64_t>, Tuple<int64_t, half>, Tuple<bfloat16_t, int64_t>>();

  constexpr bool castWithSameBit =
      SupportType<Tuple<OutT, InT>, Tuple<uint8_t, int8_t>, Tuple<int8_t, uint8_t>, Tuple<uint16_t, int16_t>,
                  Tuple<int16_t, uint16_t>, Tuple<uint32_t, int32_t>, Tuple<int32_t, uint32_t>,
                  Tuple<uint64_t, int64_t>, Tuple<int64_t, uint64_t>>();

  if constexpr (b4Cast) {
    constexpr auto func = CastExtendB4<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (b8Cast) {
    if constexpr (AscendC::IsSameType<InT, uint8_t>::value && (AscendC::SupportType<OutT, int4x2_t>())) {
      innerLoopStride = static_cast<uint32_t>(GetVecLen() / sizeof(half));
      repeatTimes = static_cast<uint32_t>((layout.count + innerLoopStride - 1) / innerLoopStride);
    }
    constexpr auto func = CastExtendB8<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (b64CastWithTransfer) {
    constexpr auto func = CastExtendB64Transfer<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (b64Cast) {
    constexpr auto func = CastExtendB64<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (castWithSameBit) {
    constexpr auto func = CastExtendInT<InT, OutT, roundMode>;
    CastExtendImplOptimize<func>(dstUb, srcUb, layout, innerLoopStride);
  } else {
    CastExtendInteger<InT, OutT, dim, roundMode>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  }
}

template <typename InT, typename OutT, uint8_t dim, AscendC::RoundMode roundMode>
__aicore__ inline void CastExtendDispatch(__ubuf__ OutT *dstUb, __ubuf__ InT *srcUb, const CastLayout &layout,
                                          uint32_t repeatTimes, uint32_t innerLoopStride) {
  constexpr bool floatBoolCast = SupportType<Tuple<OutT, InT>, Tuple<bool, float>>();
  constexpr bool int64BoolCast = SupportType<Tuple<OutT, InT>, Tuple<bool, int64_t>, Tuple<bool, uint64_t>>();
  constexpr bool int32BoolCast = SupportType<Tuple<OutT, InT>, Tuple<bool, int32_t>, Tuple<bool, uint32_t>>();
  constexpr bool smallIntBoolCast = SupportType<Tuple<OutT, InT>, Tuple<bool, int16_t>, Tuple<bool, uint16_t>,
                                                Tuple<bool, int8_t>, Tuple<bool, uint8_t>>();

  if constexpr (floatBoolCast) {
    constexpr auto func = CastExtendFloatBool<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (int64BoolCast) {
    constexpr auto func = CastExtendInt64Bool<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (int32BoolCast) {
    constexpr auto func = CastExtendInt32Bool<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else if constexpr (smallIntBoolCast) {
    constexpr auto func = CastExtendSmallIntBool<InT, OutT, roundMode>;
    CastExtendImpl<func>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  } else {
    CastExtendByWidth<InT, OutT, dim, roundMode>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);
  }
}

template <typename InT, typename OutT, uint8_t dim, AscendC::RoundMode round_mode = AscendC::RoundMode::UNKNOWN>
__aicore__ inline void CastExtend(const AscendC::LocalTensor<OutT> &dst, const AscendC::LocalTensor<InT> &src,
                                  const uint32_t (&output_dims)[dim], const uint32_t (&output_stride)[dim],
                                  const uint32_t (&input_stride)[dim]) {
  const auto layout = GetCastLayout<dim>(output_dims, output_stride, input_stride);
  if (layout.count == 0 || layout.loopNum == 0) {
    return;
  }
  constexpr AscendC::RoundMode roundMode =
      (round_mode == AscendC::RoundMode::UNKNOWN) ? GetCastRoundMode<InT, OutT>() : round_mode;
  __ubuf__ InT *srcUb = (__ubuf__ InT *)src.GetPhyAddr();
  __ubuf__ OutT *dstUb = (__ubuf__ OutT *)dst.GetPhyAddr();

  const uint32_t count = layout.count;
  constexpr uint32_t repeatStrideSrc = static_cast<uint32_t>(GetVecLen() / sizeof(InT));
  constexpr uint32_t repeatStrideDst = static_cast<uint32_t>(GetVecLen() / sizeof(OutT));
  uint32_t innerLoopStride = repeatStrideSrc > repeatStrideDst ? repeatStrideDst : repeatStrideSrc;
  if constexpr (SupportType<Tuple<OutT, InT>, Tuple<float, uint32_t>, Tuple<uint32_t, float>>()) {
    innerLoopStride = static_cast<uint32_t>(GetVecLen() / sizeof(int64_t));
  }
  uint32_t repeatTimes = static_cast<uint32_t>((count + innerLoopStride - 1) / innerLoopStride);

  int64_t ctrl60_value = AscendC::GetCtrlSpr<60, 60>();
  int64_t ctrl48_value = AscendC::GetCtrlSpr<48, 48>();
  int64_t ctrl59_value = AscendC::GetCtrlSpr<59, 59>();

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
  AscendC::SetCtrlSpr<60, 60>(1);
  AscendC::SetCtrlSpr<48, 48>(0);
  AscendC::SetCtrlSpr<59, 59>(0);
#endif

  CastExtendDispatch<InT, OutT, dim, roundMode>(dstUb, srcUb, layout, repeatTimes, innerLoopStride);

  AscendC::SetCtrlSpr<60, 60>(ctrl60_value);
  AscendC::SetCtrlSpr<48, 48>(ctrl48_value);
  AscendC::SetCtrlSpr<59, 59>(ctrl59_value);
}

template <typename InT, typename OutT, uint8_t dim>
__aicore__ inline void Ceil2IntExtend(const AscendC::LocalTensor<OutT> &dst, const AscendC::LocalTensor<InT> &src,
                                      const uint32_t (&output_dims)[dim], const uint32_t (&output_stride)[dim],
                                      const uint32_t (&input_stride)[dim]) {
  CastExtend<InT, OutT, dim, AscendC::RoundMode::CAST_CEIL>(dst, src, output_dims, output_stride, input_stride);
}
#endif
