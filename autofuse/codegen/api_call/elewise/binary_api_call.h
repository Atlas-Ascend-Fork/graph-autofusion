/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __AUTOFUSE_CLIP_BY_VALUE_API_CALL_H__
#define __AUTOFUSE_CLIP_BY_VALUE_API_CALL_H__
#include "codegen_kernel.h"

namespace codegen {
class BinaryApiCall final : public ApiCall {
 public:
  using ApiCall::Generate;
  explicit BinaryApiCall(const std::string &api_name) : ApiCall(api_name) {}
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const override;
  Status Init(const ascir::NodeView &node) override;
  ~BinaryApiCall() final = default;

 private:
  Status BrcInlineGenerate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                           const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                           const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const;

  static std::string GetAscendApiName(const std::string &api_name);

 private:
  bool generalized_brc_inline_scene = false;
  std::vector<uint8_t> input_idx_2_brc_inline;
  // 标量版接口（如 Adds）是否支持节点的 dtype，由算子实现按芯片登记；不支持时改走张量版接口
  bool scalar_api_dtype_supported_ = true;
};
}  // namespace codegen
#endif  // __AUTOFUSE_CLIP_BY_VALUE_API_CALL_H__
