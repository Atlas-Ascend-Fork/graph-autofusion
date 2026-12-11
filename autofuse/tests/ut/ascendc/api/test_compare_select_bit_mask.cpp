/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>

#include "gtest/gtest.h"
#include "test_api_utils.h"
#include "tikicpulib.h"
#include "utils.h"  // noqa
#include "compare.h"
#include "duplicate.h"
#include "where.h"

using namespace AscendC;
namespace af {
namespace {
constexpr uint32_t kTmpUbSize = 8192U;

struct BitMaskParam {
  uint32_t rows;
  uint32_t last_axis;
  uint32_t row_stride;  // 数据行步长（元素个数），大于last_axis时行尾存在填充
  float scalar;
  bool two_axis{false};  // true时按两根向量轴接口调用，否则按连续接口调用
  uint32_t tmp_bytes{kTmpUbSize};
};

// NE模式下NaN与任意值比较为真，与CompareScalarExtend的字节掩码语义一致
bool CompareHost(float x, float scalar, CMPMODE mode) {
  bool result = false;
  switch (mode) {
    case CMPMODE::GT:
      result = x > scalar;
      break;
    case CMPMODE::GE:
      result = x >= scalar;
      break;
    case CMPMODE::LT:
      result = x < scalar;
      break;
    case CMPMODE::LE:
      result = x <= scalar;
      break;
    case CMPMODE::EQ:
      result = x == scalar;
      break;
    case CMPMODE::NE:
      result = x != scalar || std::isnan(x) || std::isnan(scalar);
      break;
    default:
      break;
  }
  return result;
}

void FillBitMaskInputs(const BitMaskParam &param, const CMPMODE mode, float *x1, float *x2, float *x3, float *exp) {
  for (uint32_t r = 0; r < param.rows; r++) {
    for (uint32_t c = 0; c < param.last_axis; c++) {
      const uint32_t idx = r * param.row_stride + c;
      x1[idx] = static_cast<float>(static_cast<int32_t>((r * 31U + c * 7U) % 17U)) - 8.0F;
      x2[idx] = static_cast<float>(idx) + 0.5F;
      x3[idx] = -static_cast<float>(idx);
      if (idx == 3U) {
        x1[idx] = std::nanf("");
      }
      if (idx == 5U) {
        x1[idx] = param.scalar;
      }
      exp[idx] = CompareHost(x1[idx], param.scalar, mode) ? x2[idx] : x3[idx];
    }
  }
}

void RunBitMaskKernel(const BitMaskParam &param, const CMPMODE mode, float *x1, float *x2, float *x3, float *y) {
  const uint32_t size = param.rows * param.row_stride;
  TPipe tpipe;
  TBuf<TPosition::VECCALC> x1buf, x2buf, x3buf, ybuf, maskbuf, tmp;
  // 尾部按32B对齐处理，会读写cal_cnt之后同一UB分块内的元素，缓冲区大小需按32B对齐
  tpipe.InitBuffer(x1buf, KernelUtils::BlkAlign<uint8_t>(sizeof(float) * size));
  tpipe.InitBuffer(x2buf, KernelUtils::BlkAlign<uint8_t>(sizeof(float) * size));
  tpipe.InitBuffer(x3buf, KernelUtils::BlkAlign<uint8_t>(sizeof(float) * size));
  tpipe.InitBuffer(ybuf, KernelUtils::BlkAlign<uint8_t>(sizeof(float) * size));
  tpipe.InitBuffer(maskbuf, KernelUtils::BlkAlign<uint8_t>(size));
  tpipe.InitBuffer(tmp, param.tmp_bytes);

  LocalTensor<float> l_x1 = x1buf.Get<float>();
  LocalTensor<float> l_x2 = x2buf.Get<float>();
  LocalTensor<float> l_x3 = x3buf.Get<float>();
  LocalTensor<float> l_y = ybuf.Get<float>();
  LocalTensor<uint8_t> l_mask = maskbuf.Get<uint8_t>();
  LocalTensor<uint8_t> l_tmp = tmp.Get<uint8_t>();
  GmToUb(l_x1, x1, size);
  GmToUb(l_x2, x2, size);
  GmToUb(l_x3, x3, size);

  if (!param.two_axis) {
    CompareScalarBitMask(l_mask, l_x1, param.scalar, mode, size, l_tmp);
    WhereBitMask(l_y, l_mask, l_x2, l_x3, size);
  } else {
    CompareScalarBitMask(l_mask, l_x1, param.scalar, mode, param.rows, param.last_axis, param.row_stride, l_tmp);
    WhereBitMask(l_y, l_mask, l_x2, l_x3, param.rows, param.last_axis, param.row_stride, param.row_stride,
                 param.row_stride);
  }
  UbToGm(y, l_y, size);
}

uint32_t CountBitMaskDiff(const BitMaskParam &param, const float *y, const float *exp) {
  uint32_t diff_count = 0;
  for (uint32_t r = 0; r < param.rows; r++) {
    for (uint32_t c = 0; c < param.last_axis; c++) {
      const uint32_t idx = r * param.row_stride + c;
      if (y[idx] != exp[idx]) {
        diff_count++;
      }
    }
  }
  return diff_count;
}

class TestApiCompareSelectBitMaskUT : public testing::Test {
 protected:
  static void RunBitMaskTest(const BitMaskParam &param, const CMPMODE mode) {
    // kernel在fork出的子进程中执行，输入输出必须放在GmAlloc分配的内存中
    const uint32_t size = param.rows * param.row_stride;
    auto *x1 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size));
    auto *x2 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size));
    auto *x3 = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size));
    auto *y = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size));
    auto *exp = static_cast<float *>(AscendC::GmAlloc(sizeof(float) * size));
    FillBitMaskInputs(param, mode, x1, x2, x3, exp);

    auto kernel = [&]() { RunBitMaskKernel(param, mode, x1, x2, x3, y); };
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1);

    EXPECT_EQ(CountBitMaskDiff(param, y, exp), 0U);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(x3);
    AscendC::GmFree(y);
    AscendC::GmFree(exp);
  }
};

TEST_F(TestApiCompareSelectBitMaskUT, CompareScalarBitMaskFlatShouldMatchHost) {
  const std::vector<CMPMODE> modes = {CMPMODE::GT, CMPMODE::GE, CMPMODE::LT, CMPMODE::LE, CMPMODE::EQ, CMPMODE::NE};
  for (const auto &mode : modes) {
    RunBitMaskTest({20U, 64U, 64U, 0.0F, false}, mode);
  }
}

TEST_F(TestApiCompareSelectBitMaskUT, CompareScalarBitMaskFlatTailShouldMatchHost) {
  // 已完成的repeat数不是4的倍数时，尾部掩码放在首个对齐的空槽上
  RunBitMaskTest({16U, 63U, 63U, 1.0F, false}, CMPMODE::NE);
  RunBitMaskTest({300U, 8U, 8U, -3.0F, false}, CMPMODE::GT);
  RunBitMaskTest({17U, 60U, 60U, 0.0F, false}, CMPMODE::LE);
  // NE的临时缓冲只能容纳8个repeat的掩码，20个repeat分3次调用，验证调用边界的掩码地址对齐
  RunBitMaskTest({20U, 64U, 64U, 1.0F, false, 64U}, CMPMODE::NE);
}

TEST_F(TestApiCompareSelectBitMaskUT, CompareScalarBitMaskNeWithNanScalarShouldSelectTrueBranch) {
  // NE模式下NaN与任意值比较为真，标量本身是NaN时所有元素都取真值分支
  BitMaskParam param = {4U, 64U, 64U, std::nanf(""), false};
  RunBitMaskTest(param, CMPMODE::NE);
}

TEST_F(TestApiCompareSelectBitMaskUT, CompareScalarBitMaskTailAxisShouldMatchHost) {
  const std::vector<CMPMODE> modes = {CMPMODE::GT, CMPMODE::NE, CMPMODE::EQ};
  for (const auto &mode : modes) {
    RunBitMaskTest({80U, 16U, 16U, 1.0F, true}, mode);
  }
}

TEST_F(TestApiCompareSelectBitMaskUT, CompareScalarBitMaskTailAxisPaddedRowShouldMatchHost) {
  RunBitMaskTest({12U, 100U, 104U, 2.0F, true}, CMPMODE::NE);
  RunBitMaskTest({7U, 16U, 32U, -1.0F, true}, CMPMODE::LE);
  // 行数不是4的倍数时每个分片的掩码槽数向上对齐；行数超过单次调用上限时分多次调用
  RunBitMaskTest({98U, 16U, 16U, 1.0F, true}, CMPMODE::GT);
  RunBitMaskTest({261U, 16U, 16U, 1.0F, true}, CMPMODE::EQ);
  RunBitMaskTest({13U, 100U, 104U, 2.0F, true}, CMPMODE::NE);
  RunBitMaskTest({300U, 16U, 16U, 2.0F, true}, CMPMODE::NE);
}
}  // namespace
}  // namespace af
