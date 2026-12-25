/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "base/arch_param.h"
#include "default_reg_func_v2.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace af {
namespace ascir {

constexpr uint32_t kAlignWidth = 32U;
constexpr uint32_t kSoftmaxFloatLanes = att::arch_param::kV2ArchHardwareConfig.vector_len_size / sizeof(float);

std::vector<std::unique_ptr<TmpBufDesc>> CalcSoftmaxTmpSizeV2(const AscNode &node) {
  std::vector<std::unique_ptr<TmpBufDesc>> tmp_buf_desc;
  const auto owner_graph = node.GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_graph);
  const auto *attr = owner_graph->GetOrCreateAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(attr);
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;
  if (node_outputs[0].attr.vectorized_strides.empty()) {
    return tmp_buf_desc;
  }

  const auto dtype_size = ge::GetSizeByDataType(node_inputs[0].attr.dtype);
  GE_ASSERT_TRUE(dtype_size > 0, "Softmax node %s[%s] invalid dtype size:%d, expect > 0, dtype:%d", node.GetTypePtr(),
                 node.GetNamePtr(), dtype_size, static_cast<int32_t>(node_inputs[0].attr.dtype));
  const uint32_t align_size = kAlignWidth / static_cast<uint32_t>(dtype_size);

  Expression a_exp = Symbol(1);
  Expression r_exp = Symbol(1);
  const size_t num_axes = node_outputs[0].attr.vectorized_strides.size();
  GE_ASSERT_EQ(node_outputs[0].attr.vectorized_axis.size(), num_axes);
  for (size_t i = 0; i < num_axes; i++) {
    const auto vectorized_axis_id = static_cast<size_t>(node_outputs[0].attr.vectorized_axis[i]);
    GE_ASSERT_TRUE(vectorized_axis_id < attr->axis.size());
    GE_ASSERT_NOTNULL(attr->axis[vectorized_axis_id]);
    Expression axis_size = attr->axis[vectorized_axis_id]->size;
    if (i == num_axes - 1) {
      r_exp = axis_size;
    } else {
      a_exp = sym::Mul(a_exp, axis_size);
    }
  }

  // CalcReduceTmpStride 的折叠点小于 ceil(R / VL_FP32)，按 32 B 对齐后取其上界。
  // SoftmaxARFullLoad 的 exp 和 reduce 缓冲均为 FP32，输入类型只影响行对齐。
  const auto reduce_stride = sym::Align(sym::Div(r_exp, Symbol(kSoftmaxFloatLanes)), kAlignWidth / sizeof(float));
  const auto row_size = sym::Add(sym::Align(r_exp, align_size), reduce_stride);
  const auto tmp_size = sym::Mul(sym::Mul(a_exp, row_size), Symbol(sizeof(float)));
  GELOGD("Softmax node %s[%s] temp buffer size: %s bytes", node.GetTypePtr(), node.GetNamePtr(), tmp_size.Str().get());
  TmpBufDesc desc = {tmp_size, -1};
  tmp_buf_desc.emplace_back(std::make_unique<TmpBufDesc>(desc));
  return tmp_buf_desc;
}

}  // namespace ascir
}  // namespace af
