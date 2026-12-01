/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_FMOD_H__
#define __ASCENDC_API_REGBASE_FMOD_H__

constexpr uint32_t FMOD_THREAD_NUM = 1024;

namespace AscendC {
namespace FmodAPI {

constexpr float NEG_ONE = -1.0f;
// fp32 符号位掩码：符号提取/回填（结果符号跟随 x，含 −0 与 NaN 语义）
constexpr uint32_t B32_SIGN = 0x80000000u;
// fp32 最大有限值（FLT_MAX）：|y| 钳位上界
constexpr float FLOAT_MAX = 3.402823466e+38f;

constexpr Reg::CastTrait CAST_F16_TO_F32 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};
constexpr Reg::CastTrait CAST_F32_TO_F16 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

// SIMD 主路径：q = |x|/|y| → t = trunc(q) → r = |x| − t*|y|（FMA 单次舍入）→ 掩码加双向
// 修正 → 符号按 x 回填。先取绝对值使 q ≥ 0（floor 与 trunc 等价、修正方向固定为 ±|y|），
// 符号统一在末尾按 x 回填。
//
// 特殊值与 fmodf 一致：
//   x=±0, y≠0 → ±0；|x|<|y| → x；y=±0 → NaN（inf*0 自然产生）；x=±Inf → NaN（inf−inf*y）；
//   y=±Inf 且 x 有限 → x（|y| 钳位 FLT_MAX 使 t=0 时 0*|y|≠NaN，主路径直接给出 |x|）；任一 NaN → NaN。
//
// 精度边界：|x/y| < 2^25 时与 fmodf 逐位一致（FMA 单次舍入下 t 正确即逐位精确，Div 就近
// 舍入导致的 t±1 由双向修正覆盖）；2^25 ≤ |x/y| < FLT_MAX 时 t 偏差 k>1 仅修正 ±1，
// 结果偏差 (k−1)*|y|；|x/y| ≥ FLT_MAX（Div 上溢 q=+Inf → r=−Inf）结果为 −Inf*sign(x)。
// 上述偏差值域及非规格化输入场景请改用 FmodSimtExtend（fmodf 位分解，全值域精确）。
template <typename T>
__simd_vf__ inline void FmodCompute(__ubuf__ T *dst, __ubuf__ T *src1, __ubuf__ T *src2, uint32_t calCount,
                                    uint16_t repeatTimes) {
  constexpr uint32_t oneRepSize = static_cast<uint32_t>(GetVecLen() / sizeof(float));

  Reg::RegTensor<T> src1Reg, src2Reg, dstReg;
  Reg::RegTensor<float> xReg, yReg, axReg, ayReg, ayClampReg, qReg, tReg, rReg, corrReg;
  Reg::RegTensor<uint32_t> signBitReg, xSignReg;
  Reg::MaskReg mask, negMask, geMask;

  Reg::Duplicate(signBitReg, B32_SIGN);

  for (uint16_t i = 0; i < repeatTimes; ++i) {
    mask = Reg::UpdateMask<float>(calCount);

    if constexpr (sizeof(T) == sizeof(half)) {
      Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(src1Reg, src1 + i * oneRepSize);
      Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(src2Reg, src2 + i * oneRepSize);
      Reg::Cast<float, half, CAST_F16_TO_F32>(xReg, src1Reg, mask);
      Reg::Cast<float, half, CAST_F16_TO_F32>(yReg, src2Reg, mask);
    } else {
      Reg::LoadAlign(xReg, src1 + i * oneRepSize);
      Reg::LoadAlign(yReg, src2 + i * oneRepSize);
    }

    // q = |x|/|y| ≥ 0（Inf/NaN 按浮点规则传播）。
    Reg::Abs(axReg, xReg, mask);
    Reg::Abs(ayReg, yReg, mask);
    Reg::Div(qReg, axReg, ayReg, mask);

    // |y| 钳位至 FLT_MAX：仅改变 y=±Inf 分支（此时 q=+0、t=0），使 FMA 中的 t*(−|y|)
    // 由 0*(−Inf)=NaN 变为 0*(−FLT_MAX)=−0，主路径自然给出 r=|x|，即 fmod(x, ±Inf)=x，
    // 无需“q==0 比较 + 选择回填”；有限 |y|（含 FLT_MAX 本身）钳位后不变。q=+0 的其余
    // 来源（x=±0、商下溢）主路径本就正确。修正 2 的比较仍用未钳位 |y|：y=±Inf 时
    // r=|x|<Inf 必不触发，且规避 |x|=FLT_MAX、|y|=Inf 时按钳位值比较的误触发。
    Reg::Mins(ayClampReg, ayReg, FLOAT_MAX, mask);

    // t = trunc(q)：q ≥ 0 时 floor 与 trunc 等价。
    Reg::Truncate<float, RoundMode::CAST_FLOOR, Reg::MaskMergeMode::ZEROING>(tReg, qReg, mask);

    // r = |x| − t*|y|：FusedMulDstAdd（vmadd）语义为 dst = src0*dst + src1（dst 为乘数，
    // 参见 log1p.h Horner 用法），故 dst 初值取 −|y|：r = t*(−|y|) + |x|，FMA 单次舍入，
    // 是较大商仍逐位精确的关键（Mul+Sub 两次舍入会在近整除区间丢失余数有效位）。
    // 初值由 Muls 直接写入 dst（省去中间寄存器与一次拷贝）。
    Reg::Muls(rReg, ayClampReg, NEG_ONE, mask);
    Reg::FusedMulDstAdd(rReg, tReg, axReg, mask);

    // 双向修正（两条件互斥；掩码外保持原值）：
    //   修正 1：Div 就近舍入跨过整数边界使 t 偏大 1 → r ∈ (−|y|, 0)，MERGING +|y|；
    //   修正 2：q ≥ 2^24 偶舍入使 t 偏小 1 → r ∈ [|y|, 2|y|)，Sub 仅支持 ZEROING，
    //           故以 Sub+Select 等效实现条件减 |y|。
    // 修正后 r ∈ [0, |y|) ∪ {+0} ∪ {NaN}，符号位天然为 0（NaN 符号位无意义）。
    Reg::CompareScalar<float, CMPMODE::LT>(negMask, rReg, 0.0f, mask);
    Reg::Add<float, Reg::MaskMergeMode::MERGING>(rReg, rReg, ayClampReg, negMask);
    Reg::Compare<float, CMPMODE::GE>(geMask, rReg, ayReg, mask);
    Reg::Sub<float>(corrReg, rReg, ayClampReg, mask);
    Reg::Select(rReg, corrReg, rReg, geMask);

    // 符号回填：r 符号位已清（见上），直接并入 x 符号位（含 −0）；NaN 符号位无意义。
    // 注：浮点输入的非规格化区间若硬件 FTZ，负极小和可能 flushing 为 −0（corr1 的
    // LT 比较对 −0 为假），此时仅零的符号可能偏差，量级仍为 0。
    Reg::And(xSignReg, (Reg::RegTensor<uint32_t> &)xReg, signBitReg, mask);
    Reg::Or((Reg::RegTensor<uint32_t> &)rReg, (Reg::RegTensor<uint32_t> &)rReg, xSignReg, mask);

    if constexpr (sizeof(T) == sizeof(half)) {
      Reg::Cast<half, float, CAST_F32_TO_F16>(dstReg, rReg, mask);
      Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst + i * oneRepSize, dstReg, mask);
    } else {
      Reg::StoreAlign(dst + i * oneRepSize, rReg, mask);
    }
  }
}

}  // namespace FmodAPI
}  // namespace AscendC

// fmod 为截断语义余数，fmodf 为位分解精确算法（大商场景仍精确），对齐单算子参考实现
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(FMOD_THREAD_NUM) inline void FmodSimtCompute(__ubuf__ T *dst, __ubuf__ T *src1,
                                                                                 __ubuf__ T *src2,
                                                                                 const int64_t total_num) {
  for (int64_t i = threadIdx.x; i < total_num; i += blockDim.x) {
    dst[i] = fmodf(src1[i], src2[i]);
  }
}

// SIMD 主入口：float 直通，half 入口 UNPACK→FP32 计算→RINT 出口（结果 |r| < |y| 必在
// 原 dtype 值域内，NO_SAT 安全）。框架侧 BF16/INT16 已转 FP32、INT8/UINT8 已转 FP16 后进入。
template <typename T>
__aicore__ inline void FmodExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                                  const AscendC::LocalTensor<T> &src2, const LocalTensor<uint8_t> &tmp_buf,
                                  const uint32_t size) {
  static_assert(AscendC::SupportType<T, half, float>(), "FmodExtend only supports half and float on current device!");
  (void)tmp_buf;

  constexpr uint32_t oneRepSize = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(float));
  const uint16_t repeatTimes = AscendC::CeilDivision(size, oneRepSize);
  // 计数补齐到 32B 块粒度（half 16 元素、float 8 元素）。仿真实验（位级比对 GM 残留字节）
  // 证实：vsts 对部分掩码本身按位正常；真正的尾块丢失发生在 MTE 搬运——DataCopy 仅按
  // 32B 整块落地，尾部不足整块的字节不写 GM/UB，需由拷贝调用方补齐计数或改用
  // DataCopyPad。此处补齐属防御性措施（真硬件 vsts 块粒度未上板验证）：补齐后写入上界
  // 恰为 align32(size*sizeof(T))，与 TPipe 缓冲 32B 对齐分配一致，不会越界；
  // [size, 对齐上界) 的填充值框架不读取。
  constexpr uint32_t storeBlock = static_cast<uint32_t>(32 / sizeof(T));
  const uint32_t calCount = (size + storeBlock - 1) & ~(storeBlock - 1);
  AscendC::FmodAPI::FmodCompute((__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ T *)src1.GetPhyAddr(),
                                (__ubuf__ T *)src2.GetPhyAddr(), calCount, repeatTimes);
}

// SIMT 兜底入口：与 fmodf 全值域逐位一致（大商场景仍精确），吞吐显著低于 SIMD 路径。
// 注意：VF_CALL 为异步发射，返回后若立即发起 UB→GM 搬运，需先 SetFlag/WaitFlag
// <HardEvent::V_MTE3> 等待 SIMT VF 完成（由调用方框架负责）。
template <typename T>
__aicore__ inline void FmodSimtExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                                      const AscendC::LocalTensor<T> &src2, const LocalTensor<uint8_t> &tmp_buf,
                                      const uint32_t size) {
  (void)tmp_buf;
  AscendC::Simt::VF_CALL<FmodSimtCompute<T>>(AscendC::Simt::Dim3(FMOD_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(),
                                             (__ubuf__ T *)src1.GetPhyAddr(), (__ubuf__ T *)src2.GetPhyAddr(), size);
}

#endif  // __ASCENDC_API_REGBASE_FMOD_H__
