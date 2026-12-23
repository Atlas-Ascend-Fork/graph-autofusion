/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_RAND_OFFSET_ATTRS_H_
#define AUTOFUSE_COMMON_RAND_OFFSET_ATTRS_H_

#include <cstdint>
#include <string>
#include <vector>

#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"

namespace af {
// Node-level metadata for a non-foldable permuted Rand offset chain:
// offset[k] = sum(axis_coeffs[i] * index(offset_axes[i])).
// The fold pass records the logical axes and their element coefficients so codegen can recognize a row-dense
// layout (rows separated by a constant stride) without folding the permuted index into a contiguous Arange.
constexpr char kRandOffsetDenseRowAxesAttr[] = "af.internal.rand_offset_dense_row.axes";
constexpr char kRandOffsetDenseRowCoeffsAttr[] = "af.internal.rand_offset_dense_row.coeffs";

inline bool GetRandOffsetDenseRowAttrs(const af::AscNode &node, std::vector<af::AxisId> &axes,
                                       std::vector<int64_t> &coeffs) {
  const auto *desc = node.GetOpDescBarePtr();
  if (desc == nullptr) {
    return false;
  }
  axes = desc->TryGetExtAttr(kRandOffsetDenseRowAxesAttr, std::vector<af::AxisId>{});
  coeffs = desc->TryGetExtAttr(kRandOffsetDenseRowCoeffsAttr, std::vector<int64_t>{});
  return !axes.empty() && axes.size() == coeffs.size();
}
}  // namespace af

#endif  // AUTOFUSE_COMMON_RAND_OFFSET_ATTRS_H_
