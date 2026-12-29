/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_INDIRECT_LOAD_SIMD_METADATA_H
#define AUTOFUSE_COMMON_INDIRECT_LOAD_SIMD_METADATA_H

#include <cstdint>
#include "ascir.h"

namespace ascgen_utils::indirect_load {
// 调度期预测：通用对齐发生在调度之后，FinalizeLoweringMetadata 序列化时
// vectorized_strides 仍为图原生稠密视图（pre-check 漏判 out_padded[0]），而codegen期
// 尾轴已被对齐 pad->dense facade 强制降级 strided。本函数按 dtype 对齐
// 32B 块有余“静态预测对齐后的padded视图，供调度评分提前感知降级（与lowring/codegen
// 两期检查同向保守）。动态shape或尾轴宽度为1，维持既有评分。
bool PredictSimdAlignmentPadding(const af::AscNodePtr &node);

enum class SimdFallback : int64_t {
  kRegisterGather = 0,
  kGatherApi = 1,
  kStrided = 2,
};

struct SimdLoweringMetadata {
  SimdFallback fallback = SimdFallback::kRegisterGather;
  bool try_embedding = false;
};

bool ShouldApplyInputInnerVectorization(const af::AscNodePtr &node);

// SIMD input 区域节点携带的 per-IndirectLoad 输入内轴提示：调度期优先于全局 primary 模板轴，
// 用于区分双 gather 中各路 input 边界的向量化内轴归属；单 gather 场景提示值与全局值一致。
af::Status SetSimdInputInnerAxis(const af::AscNodePtr &node, af::AxisId axis);
af::AxisId GetSimdInputInnerAxis(const af::AscNodePtr &node);
// [per-IL index 内轴提示] 与 input 内轴 hint 同构：多 gather 组内各成员的 index 链形态
// 可不同（成员 A 有 Broadcast → index_inner_axis 有效；成员 B 计算链 → kIdNone），
// 调度器优先读节点 hint，无 hint 回退 primary 全局轴。
af::Status SetSimdIndexInnerAxis(const af::AscNodePtr &node, af::AxisId axis);
af::AxisId GetSimdIndexInnerAxis(const af::AscNodePtr &node);
}  // namespace ascgen_utils::indirect_load

#endif  // AUTOFUSE_COMMON_INDIRECT_LOAD_SIMD_METADATA_H
