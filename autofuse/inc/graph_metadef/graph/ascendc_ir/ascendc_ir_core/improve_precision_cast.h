/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRAPH_ASCENDC_IR_IMPROVE_PRECISION_CAST_H
#define GRAPH_ASCENDC_IR_IMPROVE_PRECISION_CAST_H

#include <memory>

#include "ascendc_ir.h"

namespace af {

// 精度提升流程（GE 前端的 PrecisionImprover、AF 的 ImprovePrecision）插入的 Cast 的标记。
// 标记写在节点的 IR 属性里，随 AscGraph 的序列化保留，供下游 pass 区分精度提升流程插入的 Cast 和模型自带的 Cast。
inline constexpr char kImprovePrecisionCastIrAttr[] = "af_improve_precision_cast";

inline void MarkImprovePrecisionCast(const AscNodePtr &node) {
  if (node == nullptr) {
    return;
  }
  if (node->attr.ir_attr == nullptr) {
    node->attr.ir_attr = std::make_unique<AscIrAttrDefBase>();
  }
  const AttrValue::INT marker = 1;
  (void)node->attr.ir_attr->SetAttrValue(kImprovePrecisionCastIrAttr, marker);
}

inline bool IsImprovePrecisionCast(const AscNodePtr &node) {
  return (node != nullptr) && (node->attr.ir_attr != nullptr) &&
         node->attr.ir_attr->HasAttr(kImprovePrecisionCastIrAttr);
}
}  // namespace af

#endif  // GRAPH_ASCENDC_IR_IMPROVE_PRECISION_CAST_H
