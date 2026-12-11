/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_RANDINT_H__
#define __ASCENDC_API_REGBASE_RANDINT_H__

// RandInt: 逐元素均匀整数随机数 y[i] = low[i] + Philox64(seed[i], counter[i]) % (high[i] - low[i])
//   x1 seed：int64，运行时标量广播（也可为编译期常量）
//   x2 counter：int32，逐元素位置流（Arange 产出）
//   x3 low / x4 high：int64，编译期标量广播
// key 取 seed 低/高 32 位，counter 低 32 位取 x2[i] 升位，其余为 0；
// 取 Philox4x32-10 输出前两个 uint32 拼 uint64 后对 (high - low) 取模。
constexpr uint32_t RANDINT_THREAD_NUM = 512;
constexpr uint32_t RANDINT_PHILOX_MUL0 = 0xD2511F53u;
constexpr uint32_t RANDINT_PHILOX_MUL1 = 0xCD9E8D57u;
constexpr uint32_t RANDINT_PHILOX_KEY_ADD0 = 0x9E3779B9u;
constexpr uint32_t RANDINT_PHILOX_KEY_ADD1 = 0xBB67AE85u;
constexpr uint32_t RANDINT_PHILOX_ROUNDS = 10;
constexpr uint32_t RANDINT_PHILOX_COUNTER_NUM = 4;  // Philox4x32 counter/输出元素数（4 × 32bit）

__simt_callee__ __aicore__ inline void RandIntPhiloxRound(uint32_t *counter, const uint32_t *key) {
#if defined(ASCENDC_CPU_DEBUG)
  // CPU/ICPU 仿真无 __mul_i32toi64 内建/intrinsic 头：普通 64 位乘 + 移位（与设备数学等价）
  const uint64_t res0 = static_cast<uint64_t>(RANDINT_PHILOX_MUL0) * static_cast<uint64_t>(counter[0]);
  const uint64_t res1 = static_cast<uint64_t>(RANDINT_PHILOX_MUL1) * static_cast<uint64_t>(counter[2]);
  const uint32_t res0Lo = static_cast<uint32_t>(res0 & 0xFFFFFFFFu);
  const uint32_t res0Hi = static_cast<uint32_t>(res0 >> 32U);
  const uint32_t res1Lo = static_cast<uint32_t>(res1 & 0xFFFFFFFFu);
  const uint32_t res1Hi = static_cast<uint32_t>(res1 >> 32U);
#else
  // 设备：32x32->64 乘法 intrinsic + uint2 直接取高低 32 位（对齐单算子 stateless_random），
  // 比普通 uint64 乘 + 移位在 AI Core 上少若干指令，降低 per-Philox 成本
  uint64_t res0 = __mul_i32toi64(RANDINT_PHILOX_MUL0, counter[0]);
  uint64_t res1 = __mul_i32toi64(RANDINT_PHILOX_MUL1, counter[2]);
  const uint2 &res0Pair = reinterpret_cast<const uint2 &>(res0);
  const uint2 &res1Pair = reinterpret_cast<const uint2 &>(res1);
  const uint32_t res0Lo = res0Pair.x;
  const uint32_t res0Hi = res0Pair.y;
  const uint32_t res1Lo = res1Pair.x;
  const uint32_t res1Hi = res1Pair.y;
#endif
  counter[0] = res1Hi ^ counter[1] ^ key[0];
  counter[1] = res1Lo;
  counter[2] = res0Hi ^ counter[3] ^ key[1];
  counter[3] = res0Lo;
}

// 10 轮迭代使用临时变量，不修改传入的 key/counter
__simt_callee__ __aicore__ inline void RandIntPhilox4x32(const uint32_t *key, const uint32_t *counter,
                                                         uint32_t *results) {
  uint32_t keyTmp[2] = {key[0], key[1]};
  uint32_t counterTmp[RANDINT_PHILOX_COUNTER_NUM] = {counter[0], counter[1], counter[2], counter[3]};
#pragma unroll
  for (uint32_t i = 0; i < RANDINT_PHILOX_ROUNDS; i++) {
    RandIntPhiloxRound(counterTmp, keyTmp);
    keyTmp[0] += RANDINT_PHILOX_KEY_ADD0;
    keyTmp[1] += RANDINT_PHILOX_KEY_ADD1;
  }
#pragma unroll
  for (uint32_t i = 0; i < RANDINT_PHILOX_COUNTER_NUM; i++) {
    results[i] = counterTmp[i];
  }
}

// 恒定 range（low/high 均为标量）：按"全局 block"跨线程步进，一个 block 只算一次 Philox，
// 内层 #pragma unroll 用常量下标 j 读 results[j]（留在寄存器，不落 local memory），
// 且不逐元素读 counter 张量。kSmall 决定 4 路(32 位取模) / 2 路(64 位取模)。
template <typename T, uint32_t kUnroll, bool kSmall>
__simt_callee__ __aicore__ inline void RandIntReuseConst(__ubuf__ T *dst, __ubuf__ int32_t *counter,
                                                         const uint32_t *key, int64_t lowScalar, uint64_t range,
                                                         const uint64_t g0, const uint64_t gEnd, const uint64_t tid,
                                                         const uint64_t stride) {
  for (uint64_t gb = g0 / kUnroll + tid; gb * kUnroll < gEnd; gb += stride) {
    uint32_t results[RANDINT_PHILOX_COUNTER_NUM] = {0, 0, 0, 0};
    const uint32_t counterTmp[RANDINT_PHILOX_COUNTER_NUM] = {static_cast<uint32_t>(gb), 0, 0, 0};
    RandIntPhilox4x32(key, counterTmp, results);
#pragma unroll
    for (uint32_t j = 0; j < kUnroll; ++j) {
      const uint64_t g = gb * kUnroll + j;
      if (g < g0 || g >= gEnd) {
        continue;
      }
      uint64_t offset;
      if constexpr (kSmall) {
        offset = static_cast<uint64_t>(results[j] % static_cast<uint32_t>(range));
      } else {
        const uint64_t randU64 =
            (static_cast<uint64_t>(results[j * 2U]) << 32U) | static_cast<uint64_t>(results[j * 2U + 1U]);
        offset = randU64 % range;
      }
      dst[static_cast<int64_t>(g - g0)] = static_cast<T>(lowScalar + static_cast<int64_t>(offset));
    }
  }
}

// seed 标量、low/high 张量（通用兜底）：range 逐元素，2 路复用 + 逐元素 32/64 位取模
template <typename T, bool kLowIsScalar, bool kHighIsScalar>
__simt_callee__ __aicore__ inline void RandIntReuseTensor(__ubuf__ T *dst, __ubuf__ int32_t *counter,
                                                          __ubuf__ int64_t *low, __ubuf__ int64_t *high,
                                                          const uint32_t *key, int64_t lowScalar, int64_t highScalar,
                                                          const uint64_t g0, const uint64_t gEnd, const uint64_t tid,
                                                          const uint64_t stride) {
  constexpr uint32_t kUnroll = 2U;
  for (uint64_t gb = g0 / kUnroll + tid; gb * kUnroll < gEnd; gb += stride) {
    uint32_t results[RANDINT_PHILOX_COUNTER_NUM] = {0, 0, 0, 0};
    const uint32_t counterTmp[RANDINT_PHILOX_COUNTER_NUM] = {static_cast<uint32_t>(gb), 0, 0, 0};
    RandIntPhilox4x32(key, counterTmp, results);
#pragma unroll
    for (uint32_t j = 0; j < kUnroll; ++j) {
      const uint64_t g = gb * kUnroll + j;
      if (g < g0 || g >= gEnd) {
        continue;
      }
      const int64_t i = static_cast<int64_t>(g - g0);
      const uint64_t randU64 =
          (static_cast<uint64_t>(results[j * 2U]) << 32U) | static_cast<uint64_t>(results[j * 2U + 1U]);
      const int64_t lowVal = kLowIsScalar ? lowScalar : low[i];
      const int64_t highVal = kHighIsScalar ? highScalar : high[i];
      const uint64_t range = static_cast<uint64_t>(highVal) - static_cast<uint64_t>(lowVal);
      const uint64_t offset = (range <= 0xFFFFFFFFull)
                                  ? static_cast<uint64_t>(static_cast<uint32_t>(randU64) % static_cast<uint32_t>(range))
                                  : (randU64 % range);
      dst[i] = static_cast<T>(lowVal + static_cast<int64_t>(offset));
    }
  }
}

// seed 为张量：key 逐元素不同，无法复用，逐元素展开
template <typename T, bool kLowIsScalar, bool kHighIsScalar>
__simt_callee__ __aicore__ inline void RandIntPerElement(__ubuf__ T *dst, __ubuf__ int64_t *seed,
                                                         __ubuf__ int32_t *counter, __ubuf__ int64_t *low,
                                                         __ubuf__ int64_t *high, int64_t lowScalar, int64_t highScalar,
                                                         const int64_t tid, const int64_t stride,
                                                         const int64_t total_num) {
  for (int64_t i = tid; i < total_num; i += stride) {
    const int64_t seedVal = seed[i];
    const int64_t lowVal = kLowIsScalar ? lowScalar : low[i];
    const int64_t highVal = kHighIsScalar ? highScalar : high[i];
    const uint32_t key[2U] = {static_cast<uint32_t>(static_cast<uint64_t>(seedVal) & 0xFFFFFFFFu),
                              static_cast<uint32_t>(static_cast<uint64_t>(seedVal) >> 32U)};
    const uint32_t counterTmp[RANDINT_PHILOX_COUNTER_NUM] = {static_cast<uint32_t>(counter[i]), 0, 0, 0};
    uint32_t results[RANDINT_PHILOX_COUNTER_NUM] = {0, 0, 0, 0};
    RandIntPhilox4x32(key, counterTmp, results);
    const uint64_t randU64 = (static_cast<uint64_t>(results[0]) << 32U) | static_cast<uint64_t>(results[1]);
    const uint64_t range = static_cast<uint64_t>(highVal) - static_cast<uint64_t>(lowVal);
    dst[i] = static_cast<T>(lowVal + static_cast<int64_t>(randU64 % range));
  }
}

// 主入口：只做分派（seed 标量 + 恒定/张量 range × 大小 range；seed 张量兜底）。
template <typename T, bool kSeedIsScalar, bool kLowIsScalar, bool kHighIsScalar>
__simt_vf__ __aicore__ LAUNCH_BOUND(RANDINT_THREAD_NUM) inline void RandIntSimtCompute(
    __ubuf__ T *dst, __ubuf__ int64_t *seed, __ubuf__ int32_t *counter, __ubuf__ int64_t *low, __ubuf__ int64_t *high,
    int64_t seedScalar, int64_t lowScalar, int64_t highScalar, const int64_t total_num) {
  if constexpr (kSeedIsScalar) {
    (void)seed;
    const uint32_t scalarKey[2U] = {static_cast<uint32_t>(static_cast<uint64_t>(seedScalar) & 0xFFFFFFFFu),
                                    static_cast<uint32_t>(static_cast<uint64_t>(seedScalar) >> 32U)};
    if (total_num > 0) {
      const uint64_t g0 = static_cast<uint32_t>(counter[0]);
      const uint64_t gEnd = g0 + static_cast<uint64_t>(total_num);
      const uint64_t tid = static_cast<uint64_t>(threadIdx.x);
      const uint64_t stride = static_cast<uint64_t>(blockDim.x);
      if constexpr (kLowIsScalar && kHighIsScalar) {
        (void)low;
        (void)high;
        const uint64_t range = static_cast<uint64_t>(highScalar) - static_cast<uint64_t>(lowScalar);
        if (range <= 0xFFFFFFFFull) {
          RandIntReuseConst<T, 4U, true>(dst, counter, scalarKey, lowScalar, range, g0, gEnd, tid, stride);
        } else {
          RandIntReuseConst<T, 2U, false>(dst, counter, scalarKey, lowScalar, range, g0, gEnd, tid, stride);
        }
      } else {
        RandIntReuseTensor<T, kLowIsScalar, kHighIsScalar>(dst, counter, low, high, scalarKey, lowScalar, highScalar,
                                                           g0, gEnd, tid, stride);
      }
    }
  } else {
    RandIntPerElement<T, kLowIsScalar, kHighIsScalar>(dst, seed, counter, low, high, lowScalar, highScalar,
                                                      static_cast<int64_t>(threadIdx.x),
                                                      static_cast<int64_t>(blockDim.x), total_num);
  }
}

template <typename T>
__aicore__ inline void RandInt(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &seed,
                               const AscendC::LocalTensor<int32_t> &counter, const AscendC::LocalTensor<T> &low,
                               const AscendC::LocalTensor<T> &high, const AscendC::LocalTensor<uint8_t> &tmp_buf,
                               const uint32_t size) {
  AscendC::Simt::VF_CALL<RandIntSimtCompute<T, false, false, false>>(
      AscendC::Simt::Dim3(RANDINT_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ int64_t *)seed.GetPhyAddr(),
      (__ubuf__ int32_t *)counter.GetPhyAddr(), (__ubuf__ int64_t *)low.GetPhyAddr(),
      (__ubuf__ int64_t *)high.GetPhyAddr(), 0, 0, 0, size);
}

template <typename T>
__aicore__ inline void RandInt(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &seed,
                               const AscendC::LocalTensor<int32_t> &counter, const T &low, const T &high,
                               const AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t size) {
  AscendC::Simt::VF_CALL<RandIntSimtCompute<T, false, true, true>>(
      AscendC::Simt::Dim3(RANDINT_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ int64_t *)seed.GetPhyAddr(),
      (__ubuf__ int32_t *)counter.GetPhyAddr(), (__ubuf__ int64_t *)nullptr, (__ubuf__ int64_t *)nullptr, 0,
      static_cast<int64_t>(low), static_cast<int64_t>(high), size);
}

template <typename T>
__aicore__ inline void RandInt(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &seed,
                               const AscendC::LocalTensor<int32_t> &counter, const AscendC::LocalTensor<T> &low,
                               const T &high, const AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t size) {
  AscendC::Simt::VF_CALL<RandIntSimtCompute<T, false, false, true>>(
      AscendC::Simt::Dim3(RANDINT_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ int64_t *)seed.GetPhyAddr(),
      (__ubuf__ int32_t *)counter.GetPhyAddr(), (__ubuf__ int64_t *)low.GetPhyAddr(), (__ubuf__ int64_t *)nullptr, 0, 0,
      static_cast<int64_t>(high), size);
}

template <typename T>
__aicore__ inline void RandInt(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &seed,
                               const AscendC::LocalTensor<int32_t> &counter, const T &low,
                               const AscendC::LocalTensor<T> &high, const AscendC::LocalTensor<uint8_t> &tmp_buf,
                               const uint32_t size) {
  AscendC::Simt::VF_CALL<RandIntSimtCompute<T, false, true, false>>(
      AscendC::Simt::Dim3(RANDINT_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ int64_t *)seed.GetPhyAddr(),
      (__ubuf__ int32_t *)counter.GetPhyAddr(), (__ubuf__ int64_t *)nullptr, (__ubuf__ int64_t *)high.GetPhyAddr(), 0,
      static_cast<int64_t>(low), 0, size);
}

template <typename T>
__aicore__ inline void RandInt(const AscendC::LocalTensor<T> &dst, const T &seed,
                               const AscendC::LocalTensor<int32_t> &counter, const AscendC::LocalTensor<T> &low,
                               const AscendC::LocalTensor<T> &high, const AscendC::LocalTensor<uint8_t> &tmp_buf,
                               const uint32_t size) {
  AscendC::Simt::VF_CALL<RandIntSimtCompute<T, true, false, false>>(
      AscendC::Simt::Dim3(RANDINT_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ int64_t *)nullptr,
      (__ubuf__ int32_t *)counter.GetPhyAddr(), (__ubuf__ int64_t *)low.GetPhyAddr(),
      (__ubuf__ int64_t *)high.GetPhyAddr(), static_cast<int64_t>(seed), 0, 0, size);
}

template <typename T>
__aicore__ inline void RandInt(const AscendC::LocalTensor<T> &dst, const T &seed,
                               const AscendC::LocalTensor<int32_t> &counter, const T &low, const T &high,
                               const AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t size) {
  AscendC::Simt::VF_CALL<RandIntSimtCompute<T, true, true, true>>(
      AscendC::Simt::Dim3(RANDINT_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ int64_t *)nullptr,
      (__ubuf__ int32_t *)counter.GetPhyAddr(), (__ubuf__ int64_t *)nullptr, (__ubuf__ int64_t *)nullptr,
      static_cast<int64_t>(seed), static_cast<int64_t>(low), static_cast<int64_t>(high), size);
}

template <typename T>
__aicore__ inline void RandInt(const AscendC::LocalTensor<T> &dst, const T &seed,
                               const AscendC::LocalTensor<int32_t> &counter, const AscendC::LocalTensor<T> &low,
                               const T &high, const AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t size) {
  AscendC::Simt::VF_CALL<RandIntSimtCompute<T, true, false, true>>(
      AscendC::Simt::Dim3(RANDINT_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ int64_t *)nullptr,
      (__ubuf__ int32_t *)counter.GetPhyAddr(), (__ubuf__ int64_t *)low.GetPhyAddr(), (__ubuf__ int64_t *)nullptr,
      static_cast<int64_t>(seed), 0, static_cast<int64_t>(high), size);
}

template <typename T>
__aicore__ inline void RandInt(const AscendC::LocalTensor<T> &dst, const T &seed,
                               const AscendC::LocalTensor<int32_t> &counter, const T &low,
                               const AscendC::LocalTensor<T> &high, const AscendC::LocalTensor<uint8_t> &tmp_buf,
                               const uint32_t size) {
  AscendC::Simt::VF_CALL<RandIntSimtCompute<T, true, true, false>>(
      AscendC::Simt::Dim3(RANDINT_THREAD_NUM), (__ubuf__ T *)dst.GetPhyAddr(), (__ubuf__ int64_t *)nullptr,
      (__ubuf__ int32_t *)counter.GetPhyAddr(), (__ubuf__ int64_t *)nullptr, (__ubuf__ int64_t *)high.GetPhyAddr(),
      static_cast<int64_t>(seed), static_cast<int64_t>(low), 0, size);
}

#endif  // __ASCENDC_API_REGBASE_RANDINT_H__
