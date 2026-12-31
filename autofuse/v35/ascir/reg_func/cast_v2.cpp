/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include "reg_func/default_reg_func.h"
#include "default_reg_func_v2.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"

namespace af {
namespace ascir {
// 常量标量直接 Cast 到 int4 时，int4x2_t 无法从标量构造，需先把标量 Duplicate 成输入 dtype 的广播再 CastExtend。
std::vector<std::unique_ptr<TmpBufDesc>> CalcCastTmpSizeV2(const AscNode &node) {
  auto node_inputs = node.inputs;
  auto node_outputs = node.outputs;
  GE_ASSERT_TRUE(node_inputs.Size() > 0U, "Node %s[%s] inputs size is 0.", node.GetTypePtr(), node.GetNamePtr());
  if (node_outputs[0].attr.dtype != ge::DT_INT4 || !AscTensorUtils::IsConstTensor(node_inputs[0])) {
    return {};
  }
  Expression output_size = sym::kSymbolOne;
  for (const auto &repeat : node_outputs[0].attr.repeats) {
    output_size = sym::Mul(output_size, repeat);
  }
  const Expression total_size = sym::Align(Symbol(GetSizeByDataType(node_inputs[0].attr.dtype)) * output_size, 32);
  GELOGD("Node %s[%s] const scalar to int4 cast tmp size: %s bytes.", node.GetTypePtr(), node.GetNamePtr(),
         total_size.Str().get());
  return GetTmpBuffer(total_size);
}
}  // namespace ascir
}  // namespace af
