/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_INDIRECT_LOAD_LOWERING_METADATA_H
#define AUTOFUSE_COMMON_INDIRECT_LOAD_LOWERING_METADATA_H

#include <cstddef>
#include <cstdint>
#include "indirect_load_layout.h"
#include "indirect_load_simd_metadata.h"
#include "indirect_load_simt_metadata.h"
#include "indirect_load_template_attrs.h"

namespace ascgen_utils::indirect_load {
constexpr char kLoweringMetadataAttr[] = "af.internal.indirect_load.lowering_metadata";

struct IndirectLoadLoweringMetadata {
  uint32_t version = 1U;
  int64_t axis = -1L;
  af::AxisId outer_axis = af::kIdNone;
  TemplateLogicalView logical_view;
  IndirectLoadAccessInfo access_info;
  SimdLoweringMetadata simd;
  SimtLoweringMetadata simt;
};

af::Status SetLoweringMetadata(const af::AscNodePtr &node, const IndirectLoadLoweringMetadata &metadata);
af::Status GetLoweringMetadata(const af::AscNodePtr &node, IndirectLoadLoweringMetadata &metadata);
bool HasLoweringMetadata(const af::AscNodePtr &node);

af::Status FinalizeLoweringMetadata(const af::AscNodePtr &node, bool &is_supported);

// SIMD 模板仅 strided 降级时消费 API 级 offsets tmp，dense 形态走寄存器寻址。
// 供 CalcTmpBufSize 决定是否分配；信息缺失保守保留（漏判踩断言，误判白分配）。
inline bool SimdOffsetsTmpRequired(const af::AscNode &node) {
  const auto op_desc = node.GetOpDesc();
  if (op_desc == nullptr) {
    return true;
  }
  auto node_inputs = node.inputs;
  if (static_cast<size_t>(node_inputs.Size()) <= kIndexTensorIndex) {
    return true;
  }
  auto node_outputs = node.outputs;
  if (node_outputs().empty()) {
    return true;
  }
  // metadata 缺失/非法：两期结论可能漂移，保守保留。
  const auto metadata = op_desc->TryGetExtAttr(kLoweringMetadataAttr, IndirectLoadLoweringMetadata{});
  if (metadata.version != 1U || metadata.axis < 0L || metadata.outer_axis == af::kIdNone ||
      metadata.simd.fallback == SimdFallback::kStrided) {
    return true;
  }
  // 防御 metadata 过期：当前视图非 dense 即保留。
  const auto logical_view = op_desc->TryGetExtAttr(kTemplateLogicalViewAttr, TemplateLogicalView{});
  if (logical_view.input.kind != IndirectLoadLayoutKind::kDense ||
      logical_view.index.kind != IndirectLoadLayoutKind::kDense) {
    return true;
  }
  // 与 GenerateSimd 兜底降级同判据：输出与索引两视图都判。
  const auto &output_attr = node_outputs[0].attr;
  if (MayHaveVectorizedPadding(output_attr.axis, output_attr.repeats, output_attr.vectorized_axis,
                               output_attr.vectorized_strides)) {
    return true;
  }
  const auto &index_attr = node_inputs[kIndexTensorIndex].attr;
  return MayHaveVectorizedPadding(index_attr.axis, index_attr.repeats, index_attr.vectorized_axis,
                                  index_attr.vectorized_strides);
}

// SIMT 轴局部取表缓存的 UB 字节数（不适用返回 0）：取表的不同取值个数可静态确定且不超过 4KB。
uint32_t CalcSimtGatherCacheBytes(const af::AscNodePtr &node);
}  // namespace ascgen_utils::indirect_load

#endif  // AUTOFUSE_COMMON_INDIRECT_LOAD_LOWERING_METADATA_H
