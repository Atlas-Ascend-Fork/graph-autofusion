/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __AUTOFUSE_ARANGE_API_CALL_H__
#define __AUTOFUSE_ARANGE_API_CALL_H__
#include <string>
#include <utility>
#include <vector>

#include "codegen_kernel.h"

namespace codegen {
class ArangeApiCall final : public ApiCall {
 public:
  using ApiCall::Generate;
  explicit ArangeApiCall(const std::string &api_name) : ApiCall(api_name) {}
  ~ArangeApiCall() final = default;

  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const override;

 protected:
  Status ParseAttr(const ascir::NodeView &node) override;

 private:
  // 从尾向前解析向量化布局, 得到物化用的连续后缀(slice)、物理步长(phys_stride)、
  // 是否需要按实际大小取循环上界(has_fixed_axis)以及广播轴展开帧(broadcast_frames)。
  // dense_first_element 为真时放宽后缀连续性约束, 并通过 relaxed_suffix 上报是否发生过放宽。
  Status ParseVectorizedLayout(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &output,
                               const bool dense_first_element, Tensor &slice, af::Expression &stride,
                               bool &has_fixed_axis, af::Expression &phys_stride,
                               std::vector<std::pair<std::string, std::string>> &broadcast_frames,
                               bool &relaxed_suffix) const;

  af::Expression base_;
  af::Expression step_;
};
}  // namespace codegen
#endif  // __AUTOFUSE_ARANGE_API_CALL_H__
