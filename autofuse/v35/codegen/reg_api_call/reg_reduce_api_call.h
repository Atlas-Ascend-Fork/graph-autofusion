/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __AUTOFUSE_REG_REDUCE_API_CALL_H__
#define __AUTOFUSE_REG_REDUCE_API_CALL_H__
#include "codegen_kernel.h"

namespace codegen {
class RegReduceApiCall : public ApiCall {
 public:
  using ApiCall::Generate;
  explicit RegReduceApiCall(const std::string &api_name) : ApiCall(api_name) {}
  ~RegReduceApiCall() final = default;
  // [embedding-bag 规约直出] IL 段已写出紧凑规约结果时，Reduce 退化为整段搬运的参数构造。
  bool IsEmbeddingBagReduceCopy() const;
  Status BuildEmbeddingBagCopyApiParam(const TPipe &tpipe, const Tensor &x, const Tensor &y,
                                       std::shared_ptr<CodegenApiParam> &api_param) const;

  Status BuildApiParam(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                       const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                       const std::vector<std::reference_wrapper<const Tensor>> &outputs) const override;
  Status GenDimensionParam(const CodegenApiParam &api_param, const Tiler &tiler, std::stringstream &ss) const override;
  bool MutatesInputInPlace() const override {
    return mutates_input_in_place_;
  }
  Status CallParseAttr(const ascir::NodeView &node) {
    return ParseAttr(node);
  }

 protected:
  Status ParseAttr(const ascir::NodeView &node) override;

 private:
  std::string is_reuse_source_ = "false";
  bool mutates_input_in_place_ = false;
};
}  // namespace codegen
#endif  // __AUTOFUSE_REG_REDUCE_API_CALL_H__
