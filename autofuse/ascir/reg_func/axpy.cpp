/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ascendc_ir.h"
#include "default_reg_func.h"

namespace af {
namespace ascir {
std::vector<std::unique_ptr<TmpBufDesc>> CalcAxpyTmpSize(const AscNode &node) {
  std::vector<std::unique_ptr<TmpBufDesc>> tmpBufDescs;
  auto node_outputs = node.outputs;
  auto node_inputs = node.inputs;
  if (node_inputs[0].attr.dtype == ge::DT_FLOAT16) {
    // 在axis中找到vectorized_axis第一个元素在axis的位置
    uint32_t vec_first_axis_pos_in_axis = std::find(node_inputs[0].attr.axis.begin(), node_inputs[0].attr.axis.end(),
                                                    node_inputs[0].attr.vectorized_axis.front()) -
                                          node_inputs[0].attr.axis.begin();
    Expression input_size =
        node_inputs[0].attr.repeats[vec_first_axis_pos_in_axis] * node_inputs[0].attr.vectorized_strides[0];
    GELOGD("node_inputs[0].attr.repeats[vec_first_axis_pos_in_axis] is: %s",
           node_inputs[0].attr.repeats[vec_first_axis_pos_in_axis].Str().get());
    GELOGD("node_inputs[0].attr.vectorized_strides[0] is: %s", node_inputs[0].attr.vectorized_strides[0].Str().get());
    GELOGD("input_size is: %s", input_size.Str().get());
    Expression total_size = sym::Align(input_size * Symbol(8), 32);  // 输入元素个数 * float类型占4个字节 * 两个inputs
    TmpBufDesc desc = {total_size, -1};
    tmpBufDescs.emplace_back(std::make_unique<TmpBufDesc>(desc));
  } else {
    const auto data_type_size = static_cast<uint32_t>(GetSizeByDataType(node_inputs[0].attr.dtype));
    const Expression input_size = GetInputSize(node_inputs);
    Expression TmpSize = sym::Align(input_size * Symbol(data_type_size), 32);
    GELOGD("Axpy non-half tmp: element size is: %u bytes, input_size is: %s, tmp size is: %s bytes", data_type_size,
           input_size.Str().get(), TmpSize.Str().get());
    TmpBufDesc desc = {TmpSize, -1};
    tmpBufDescs.emplace_back(std::make_unique<TmpBufDesc>(desc));
  }
  return tmpBufDescs;
}
}  // namespace ascir
}  // namespace af
