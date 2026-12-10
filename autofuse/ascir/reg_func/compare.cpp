/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "default_reg_func.h"

namespace af {
namespace ascir {

Expression GetCompareNormalNoLoopTmpSize(const AscNode &node, const std::vector<uint32_t> &axis_ids) {
  auto node_inputs = node.inputs;
  uint8_t typeSize = node_inputs[0].attr.dtype == ge::DataType::DT_FLOAT16 ? 2 : 4;
  EXPECT_SYMBOL_NE(Symbol(typeSize), Symbol(0));
  // 对齐 compare_v2.h CompareNormalNoLoop 的 tmp 布局：select_out 是 half 张量，从 compare_out 末尾 32B
  // 对齐处起始；每个 select repeat 写 8 个 block(256B)，字节数是 SetSize 元素数(128 * repeat)的 2 倍。
  Expression compare_out_size = Symbol(256 / 8 / typeSize) * node_inputs[0].attr.repeats[axis_ids[0]];
  Expression select_out_size =
      Symbol(256) * ((node_inputs[0].attr.repeats[axis_ids[0]] * Symbol(2) + Symbol(typeSize - 1)) / Symbol(typeSize));
  return sym::Align(compare_out_size, 32) + select_out_size;  // 32字节对齐
}

// 单个向量化轴（无外层循环）时，设备端各类型实现所需的最小临时空间，单位字节。
// 元素很少时按元素个数算出的 tmp 会低于它：int64 的 EQ/NE 减法方案会按 0 步长循环（设备侧死循环），
// 通用类型路径的中间缓冲按固定大小规划，空间不足时会写到 tmp 之外。
uint32_t GetCompareSingleAxisMinTmpBytes(ge::DataType dtype) {
  constexpr uint32_t kRepeatBytes = 256U;       // ONE_REPEAT_BYTE_SIZE
  constexpr uint32_t kMaxCompareBytes = 2048U;  // 通用比较路径一次最多处理的字节数
  if (dtype == ge::DataType::DT_INT64) {
    // ONE_BLK_SIZE + ONE_REPEAT_BYTE_SIZE + (sizeof(int32_t) + sizeof(float)) * ONE_REPEAT_BYTE_SIZE
    return 32U + kRepeatBytes + 8U * kRepeatBytes;
  }
  if (dtype == ge::DataType::DT_FLOAT16) {
    // ONE_BLK_SIZE + 一次最多处理的元素数 / 8 + 一次最多处理的元素数 * sizeof(half)
    return 32U + kMaxCompareBytes / 2U / 8U + kMaxCompareBytes;
  }
  // ONE_BLK_SIZE + 一次最多处理的元素数 / 8 + 一次最多处理的元素数 * sizeof(half)
  return 32U + kMaxCompareBytes / 4U / 8U + kMaxCompareBytes / 2U;
}

// vectorized_axis 最后一个元素（最内轴）在 axis 中的下标。
static uint32_t GetCompareVecLastAxisPos(const AscNode &node) {
  auto node_inputs = node.inputs;
  return static_cast<uint32_t>(std::find(node_inputs[0].attr.axis.begin(), node_inputs[0].attr.axis.end(),
                                         node_inputs[0].attr.vectorized_axis.back()) -
                               node_inputs[0].attr.axis.begin());
}

// 单个向量化轴（无外层循环）时的 tmp 估算：dtype 字节数 × 元素数，int64 需要 5 倍，且不小于设备端最小空间。
static std::vector<std::unique_ptr<TmpBufDesc>> GetCompareSingleAxisTmpSize(const AscNode &node,
                                                                            const std::vector<uint32_t> &axis_ids) {
  auto node_inputs = node.inputs;
  GELOGD("[GetInputSize] axis id is: %u", axis_ids[0]);
  GELOGD("[GetInputSize] inputs[0].repeat is: %s", node_inputs[0].attr.repeats[axis_ids[0]].Str().get());
  GELOGD("[GetInputSize] inputs[0].vectorized_strides is: %s", node_inputs[0].attr.vectorized_strides[0].Str().get());
  Expression input_size = node_inputs[0].attr.repeats[axis_ids[0]] * node_inputs[0].attr.vectorized_strides[0];
  Expression total_size = Symbol(ge::GetSizeByDataType(node_inputs[0].attr.dtype)) * input_size;
  if (node_inputs[0].attr.dtype == ge::DataType::DT_INT64) {
    total_size = total_size * Symbol(5);  // Five times the temp buf is required.
  }
  return GetTmpBuffer(sym::Max(total_size, Symbol(GetCompareSingleAxisMinTmpBytes(node_inputs[0].attr.dtype))));
}

// CompareNormal 的 tmp 估算（float16/float 的全部模式与 int32 的 EQ）：按行数和 last_axis 两种布局取较大值。
static std::vector<std::unique_ptr<TmpBufDesc>> GetCompareNormalLayoutTmpSize(const AscNode &node,
                                                                              const Expression &vec_rows) {
  auto node_inputs = node.inputs;
  // CompareNormal 的 tmp 只会按其中一种布局使用：
  //  a) 行数 vec_rows 较多：compare_out(bit 掩码, 每行 256/8/typeSize B, 32B 对齐) + select_out(half, 每行 256B)
  //  b) last_axis 较大、行数较少：compare_out(BlkAlign(last_axis)/8, 32B 对齐) + select_out(half, last_axis*2B)
  // 取两者较大值即可覆盖所有设备分支，避免 288*last_axis 的过度预估（5155 时 ~1.4MB -> ~11KB）。
  const uint8_t typeSize = node_inputs[0].attr.dtype == ge::DataType::DT_FLOAT16 ? 2 : 4;
  Expression last_axis = node_inputs[0].attr.repeats[GetCompareVecLastAxisPos(node)];
  Expression tmp_by_rows = sym::Align(Symbol(256 / 8 / typeSize) * vec_rows, 32) + Symbol(256) * vec_rows;
  Expression tmp_by_last_axis = sym::Align(sym::Align(last_axis, 32) / Symbol(8), 32) + Symbol(2) * last_axis;
  GELOGD("[GetInputSize] compare_normal tmp by rows: %s, by last_axis: %s", tmp_by_rows.Str().get(),
         tmp_by_last_axis.Str().get());
  return GetTmpBuffer(sym::Max(tmp_by_rows, tmp_by_last_axis));
}

// int32 NE 的 tmp 估算：按 repeat 与 stride 估算后，与 CompareNormalNoLoop 的布局取较大值。
static std::vector<std::unique_ptr<TmpBufDesc>> GetCompareInt32NeTmpSize(const AscNode &node,
                                                                         const std::vector<uint32_t> &axis_ids) {
  auto node_inputs = node.inputs;
  GELOGD("[GetInputSize] axis id is: %u, %u", axis_ids[0], axis_ids[1]);
  GELOGD("[GetInputSize] inputs[0].repeat is: %s, %s", node_inputs[0].attr.repeats[axis_ids[0]].Str().get(),
         node_inputs[0].attr.repeats[axis_ids[1]].Str().get());
  GELOGD("[GetInputSize] inputs[0].vectorized_strides is: %s, %s",
         node_inputs[0].attr.vectorized_strides[0].Str().get(), node_inputs[0].attr.vectorized_strides[1].Str().get());
  Expression input_size =
      Symbol(256) * node_inputs[0].attr.repeats[axis_ids[1]] * node_inputs[0].attr.vectorized_strides[1];
  Expression total_size =
      input_size + Symbol(32) * node_inputs[0].attr.repeats[axis_ids[1]] * node_inputs[0].attr.vectorized_strides[1];
  return GetTmpBuffer(sym::Max(total_size, GetCompareNormalNoLoopTmpSize(node, axis_ids)));
}

// int32 GT/GE/LE/LT 的 tmp 估算。
static std::vector<std::unique_ptr<TmpBufDesc>> GetCompareInt32OrderingTmpSize(const AscNode &node,
                                                                               const std::vector<uint32_t> &axis_ids) {
  auto node_inputs = node.inputs;
  GELOGD("[GetInputSize] axis id is: %u", axis_ids[1]);
  GELOGD("[GetInputSize] inputs[1].repeat is: %s", node_inputs[0].attr.repeats[axis_ids[0]].Str().get());
  GELOGD("[GetInputSize] inputs[1].vectorized_strides is: %s", node_inputs[0].attr.vectorized_strides[1].Str().get());
  Expression input_size = node_inputs[0].attr.repeats[axis_ids[0]] * node_inputs[0].attr.vectorized_strides[1];
  Expression total_size = input_size * Symbol(256);
  return GetTmpBuffer(total_size);
}

// int64 比较的 tmp 估算：EQ/NE 与 GT/GE/LE/LT 在设备端是两种实现，所需空间不同。
static std::vector<std::unique_ptr<TmpBufDesc>> GetCompareInt64TmpSize(const AscNode &node, const std::string &mode,
                                                                       const Expression &vec_rows) {
  auto node_inputs = node.inputs;
  if (mode == "EQ" || mode == "NE") {
    // CompareExtendInt64EqNe: ONE_REPEAT_BYTE_SIZE + 2 * ONE_REPEAT_BYTE_SIZE * rows
    Expression total_size = vec_rows * Symbol(256) * Symbol(2) + Symbol(256);
    return GetTmpBuffer(total_size);
  } else {
    // 找到last axis, 并32字节对齐
    Expression last_axis_size = sym::Align(node_inputs[0].attr.repeats[GetCompareVecLastAxisPos(node)], 32);
    GELOGD("[GetInputSize] last axis size is: %s", last_axis_size.Str().get());
    // CompareExtendInt64Ordering: 40 * rows * Align(last_axis, 32)
    Expression total_size = vec_rows * last_axis_size * Symbol(8) * Symbol(5);
    GELOGD("[GetInputSize] int64 compare tmp size is: %s", total_size.Str().get());
    return GetTmpBuffer(total_size);
  }
}

// 两个及以上向量化轴时的 tmp 估算，按 dtype 与比较模式分发到设备端的对应实现。
static std::vector<std::unique_ptr<TmpBufDesc>> GetCompareMultiAxisTmpSize(const AscNode &node, const std::string &mode,
                                                                           const std::vector<uint32_t> &axis_ids,
                                                                           const Expression &vec_rows) {
  auto node_inputs = node.inputs;
  // float16/float 的所有比较模式与 int32 的 EQ 在设备端都走 compare_v2.h 的 CompareNormal；
  // 其余 int32 模式(NE/GT/GE/LE/LT)走 CompareExtendInt32 的不同实现。
  const bool use_compare_normal = node_inputs[0].attr.dtype == ge::DataType::DT_FLOAT16 ||
                                  node_inputs[0].attr.dtype == ge::DataType::DT_FLOAT ||
                                  (node_inputs[0].attr.dtype == ge::DataType::DT_INT32 && mode == "EQ");
  if (use_compare_normal) {
    return GetCompareNormalLayoutTmpSize(node, vec_rows);
  } else if (node_inputs[0].attr.dtype == ge::DataType::DT_INT32 && mode == "NE") {
    return GetCompareInt32NeTmpSize(node, axis_ids);
  } else if (node_inputs[0].attr.dtype == ge::DataType::DT_INT32) {
    return GetCompareInt32OrderingTmpSize(node, axis_ids);
  } else if (node_inputs[0].attr.dtype == ge::DataType::DT_INT64) {
    return GetCompareInt64TmpSize(node, mode, vec_rows);
  } else {
    return CalcDefaultTmpSize(node);
  }
}

std::vector<std::unique_ptr<TmpBufDesc>> GetCompareNormalTmpSize(const AscNode &node, const std::string &mode) {
  auto node_inputs = node.inputs;
  std::vector<uint32_t> axis_ids = {UINT32_MAX, UINT32_MAX};
  for (auto vec_axis : node_inputs[0].attr.vectorized_axis) {
    auto pos = std::find(node_inputs[0].attr.axis.begin(), node_inputs[0].attr.axis.end(), vec_axis);
    GE_ASSERT_TRUE(pos != node_inputs[0].attr.axis.end(), "Incorrect axis ID in vectorized_axis");
    uint32_t axis_id = static_cast<uint32_t>(pos - node_inputs[0].attr.axis.begin());
    if (axis_id < axis_ids[1]) {
      if (axis_id < axis_ids[0]) {
        axis_ids[1] = axis_ids[0];
        axis_ids[0] = axis_id;
      } else {
        axis_ids[1] = axis_id;
      }
    }
  }
  if (axis_ids[1] == UINT32_MAX) {
    return GetCompareSingleAxisTmpSize(node, axis_ids);
  }
  // int64 比较的 tmp 需求 = 单行字节数 × 一次调用处理的行数。行数取“除最内向量化轴外其余向量化轴的
  // repeats 乘积”。这里不能用 vectorized_strides 相乘：退化轴(repeat==1/stride==0)会把整项打成 0，
  // tiling 就会给该算子分配 0 字节 tmp，device 侧按 repeat_times 切分时直接越过 UB。
  Expression vec_rows = sym::kSymbolOne;
  for (size_t i = 0UL; i + 1UL < node_inputs[0].attr.vectorized_axis.size(); ++i) {
    auto axis_pos = std::find(node_inputs[0].attr.axis.begin(), node_inputs[0].attr.axis.end(),
                              node_inputs[0].attr.vectorized_axis[i]);
    GE_ASSERT_TRUE(axis_pos != node_inputs[0].attr.axis.end(), "Incorrect vectorized axis ID [%ld]",
                   static_cast<int64_t>(node_inputs[0].attr.vectorized_axis[i]));
    const size_t axis_index = static_cast<size_t>(std::distance(node_inputs[0].attr.axis.begin(), axis_pos));
    vec_rows = sym::Mul(vec_rows, node_inputs[0].attr.repeats[axis_index]);
  }
  GELOGD("[GetInputSize] repeats per call (rows) is: %s", vec_rows.Str().get());
  return GetCompareMultiAxisTmpSize(node, mode, axis_ids, vec_rows);
}

std::vector<std::unique_ptr<TmpBufDesc>> CalcGeTmpSize(const AscNode &node) {
  return GetCompareNormalTmpSize(node, "GE");
}

std::vector<std::unique_ptr<TmpBufDesc>> CalcEqTmpSize(const AscNode &node) {
  return GetCompareNormalTmpSize(node, "EQ");
}

std::vector<std::unique_ptr<TmpBufDesc>> CalcNeTmpSize(const AscNode &node) {
  return GetCompareNormalTmpSize(node, "NE");
}

std::vector<std::unique_ptr<TmpBufDesc>> CalcGtTmpSize(const AscNode &node) {
  return GetCompareNormalTmpSize(node, "GT");
}

std::vector<std::unique_ptr<TmpBufDesc>> CalcLeTmpSize(const AscNode &node) {
  return GetCompareNormalTmpSize(node, "LE");
}

std::vector<std::unique_ptr<TmpBufDesc>> CalcLtTmpSize(const AscNode &node) {
  return GetCompareNormalTmpSize(node, "LT");
}

}  // namespace ascir
}  // namespace af
