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
#include <gtest/gtest.h>
#include <limits>
#include <type_traits>

#include "autofuse_tiling_data.h"
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void rand_seed_store_test(GM_ADDR x1, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" int64_t AutofuseTiling(uint32_t s0, AutofuseTilingData *tiling, uint64_t *workspaceSize, uint32_t *blockDim,
                                  uint32_t aiv_num, uint32_t ub_size);

#if defined(RAND_E2E_DTYPE_U32)
using OutputDtype = uint32_t;
#elif defined(RAND_E2E_DTYPE_I32)
using OutputDtype = int32_t;
#elif defined(RAND_E2E_DTYPE_FP16)
using OutputDtype = half;
#elif defined(RAND_E2E_DTYPE_BF16)
using OutputDtype = bfloat16_t;
#else
using OutputDtype = float;
#endif

namespace {
constexpr uint32_t kMantissaMask = 0x7FFFFFU;
constexpr uint32_t kExponentMask = 127U << 23U;

void PhiloxRound(uint32_t *counter, uint32_t *key) {
  const uint64_t res0 = static_cast<uint64_t>(0xD2511F53U) * counter[0];
  const uint64_t res1 = static_cast<uint64_t>(0xCD9E8D57U) * counter[2];
  counter[0] = static_cast<uint32_t>(res1 >> 32U) ^ counter[1] ^ key[0];
  counter[1] = static_cast<uint32_t>(res1);
  counter[2] = static_cast<uint32_t>(res0 >> 32U) ^ counter[3] ^ key[1];
  counter[3] = static_cast<uint32_t>(res0);
}

uint32_t GoldenPhiloxWord(int64_t seed, uint32_t offset, uint32_t wordIndex) {
  uint32_t key[2] = {static_cast<uint32_t>(static_cast<uint64_t>(seed)),
                     static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32U)};
  uint32_t counter[4] = {offset, 0U, 0U, 0U};
  for (uint32_t i = 0U; i < 10U; ++i) {
    PhiloxRound(counter, key);
    key[0] += 0x9E3779B9U;
    key[1] += 0xBB67AE85U;
  }
  return counter[wordIndex];
}

float GoldenRandFromWord(const uint32_t word) {
  union FloatBits {
    uint32_t bits;
    float value;
  };
  const FloatBits float_bits = {(word & kMantissaMask) | kExponentMask};
  return float_bits.value - 1.0F;
}

template <typename T>
float GoldenRandConverted(const int64_t seed, const uint32_t index) {
  const uint32_t word = GoldenPhiloxWord(seed, index / 4U, index % 4U);
  if constexpr (std::is_same_v<T, float>) {
    return GoldenRandFromWord(word);
  } else if constexpr (std::is_same_v<T, half>) {
    union HalfBits {
      uint16_t bits;
      half value;
    };
    const HalfBits half_bits = {static_cast<uint16_t>((word & 0x3FFU) | (15U << 10U))};
    return static_cast<float>(half_bits.value - static_cast<half>(1.0F));
  } else {
    union Bfloat16Bits {
      uint16_t bits;
      bfloat16_t value;
    };
    const Bfloat16Bits bfloat16_bits = {static_cast<uint16_t>((word & 0x7FU) | (127U << 7U))};
    return static_cast<float>(bfloat16_bits.value - static_cast<bfloat16_t>(1.0F));
  }
}
}  // namespace

class E2EBackendRandSeedStoreCode : public testing::Test, public testing::WithParamInterface<int> {};

namespace {
#if defined(RAND_STRIDED_OFFSET_ST)
// step=2 的 Arange 无法证明 offset[i] == base + i，dense 准入会拒绝，运行时走非 dense 路径。
constexpr uint32_t kOffsetStep = 2U;
#else
constexpr uint32_t kOffsetStep = 1U;
#endif

// 跑一遍 kernel 并把每个元素与“按绝对下标推导”的 golden 比对。tile 划分完全由调用方给出的
// tiling_data 决定, 这样既覆盖 AutofuseTiling 选出的划分, 也能覆盖手工构造的非默认划分。
// offset[i] = i * kOffsetStep: 非 dense 路径必须逐元素读取 offset, 不能套用 base + i。
void RunRandSeedStoreAndCheck(int test_size, AutofuseTilingData &tiling_data) {
  const int64_t seed = std::numeric_limits<int64_t>::min();
  int64_t *seed_buffer = static_cast<int64_t *>(AscendC::GmAlloc(test_size * sizeof(int64_t) + 32));
  auto *y = static_cast<OutputDtype *>(AscendC::GmAlloc(test_size * sizeof(OutputDtype) + 32));
  for (int i = 0; i < test_size; ++i) {
    seed_buffer[i] = seed;
  }

  AscendC::SetKernelMode(KernelMode::AIV_MODE);
  ICPU_RUN_KF(rand_seed_store_test, tiling_data.block_dim, reinterpret_cast<uint8_t *>(seed_buffer),
              reinterpret_cast<uint8_t *>(y), nullptr, reinterpret_cast<uint8_t *>(&tiling_data));

  uint32_t mismatch_count = 0;
  for (int i = 0; i < test_size; ++i) {
    const uint32_t element = static_cast<uint32_t>(i) * kOffsetStep;
    if constexpr (std::is_same_v<OutputDtype, uint32_t> || std::is_same_v<OutputDtype, int32_t>) {
      const uint32_t word = GoldenPhiloxWord(seed, element / 4U, element % 4U);
      mismatch_count += (static_cast<uint32_t>(y[i]) != word) ? 1U : 0U;
    } else {
      const float value = static_cast<float>(y[i]);
      const float expect = GoldenRandConverted<OutputDtype>(seed, element);
      mismatch_count += (value < 0.0F || value >= 1.0F || value != expect) ? 1U : 0U;
    }
  }
  EXPECT_EQ(mismatch_count, 0U);

  AscendC::GmFree(seed_buffer);
  AscendC::GmFree(y);
}
}  // namespace

TEST_P(E2EBackendRandSeedStoreCode, CalculateCorrect) {
  const int test_size = GetParam();
  uint32_t block_dim = 48;
  AutofuseTilingData tiling_data;
  uint64_t workspace_size = 0;
  AutofuseTiling(test_size, &tiling_data, &workspace_size, &block_dim, 48, 192 * 1024);
  RunRandSeedStoreAndCheck(test_size, tiling_data);
}

// 多 tile 且 tile 起点既有 4 对齐也有非对齐: dense 设备端以 offset[0] 作为 tile 绝对起点,
// 起点 %4 != 0 时必须整 tile 退回 SIMT 逐元素计算。golden 按绝对下标推导, 若某个 tile 的
// offset[0] 被物化成 0 (即用了 tile 相对下标), 第二个 tile 起整段不匹配。
// 之所以先把 z0t_size 改小到 6255 (非 4 倍数), 是因为 AutofuseTiling 选出的 6256 恰好是 4 的倍数,
// 只能覆盖对齐起点; 改小后不影响 queue/UB 需求, 但让 t*6255 交替落在对齐与非对齐位置。
TEST_F(E2EBackendRandSeedStoreCode, MultiTileUnalignedStartKeepsAbsoluteRandomStream) {
#if defined(RAND_E2E_DTYPE_FP16) || defined(RAND_E2E_DTYPE_BF16)
  GTEST_SKIP() << "16-bit output cannot be tiled into multiple tiles on the 192KB UB test platform";
#else
  constexpr int kTestSize = 600000;
  constexpr uint32_t kUnalignedInnerTile = 6255U;
  uint32_t block_dim = 48;
  AutofuseTilingData tiling_data;
  uint64_t workspace_size = 0;
  AutofuseTiling(kTestSize, &tiling_data, &workspace_size, &block_dim, 48, 192 * 1024);
  ASSERT_GT(tiling_data.z0Tb_size, 1U) << "expected the reference tiling to split into multiple tiles";
  tiling_data.z0t_size = kUnalignedInnerTile;
  RunRandSeedStoreAndCheck(kTestSize, tiling_data);
#endif
}

// 1024 以内是单 tile 边界；65536 超过单次 Philox 调用上限 (uint16_t)，用于确认大张量仍命中 dense 分段路径；
// 600000 让 tiling 进一步把单核 tile 拆成 z0Tb_size > 1，用于校验每个 tile 的 offset[0] 是 tile 绝对起点。
// 16 位输出在当前 192KB UB 下 tiling 无法把 tile 拆到多 tile（超过约 34304 个元素会取不到 tiling case），
// 因此 16 位只覆盖到大张量可运行的 16384。
#if defined(RAND_E2E_DTYPE_FP16) || defined(RAND_E2E_DTYPE_BF16)
INSTANTIATE_TEST_SUITE_P(CalculateWithBoundarySize, E2EBackendRandSeedStoreCode,
                         ::testing::Values(1, 3, 15, 17, 33, 65, 32, 64, 128, 256, 257, 1024, 16384));
#else
INSTANTIATE_TEST_SUITE_P(CalculateWithBoundarySize, E2EBackendRandSeedStoreCode,
                         ::testing::Values(1, 3, 15, 17, 33, 65, 32, 64, 128, 256, 257, 1024, 65536, 600000));
#endif
