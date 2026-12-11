/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __AUTOFUSE_COMPARE_API_CALL_H__
#define __AUTOFUSE_COMPARE_API_CALL_H__
#include "api_call/utils/api_call_utils.h"
#include "codegen_kernel.h"

namespace codegen {
class CompareApiCall final : public ApiCall {
 public:
  using ApiCall::Generate;
  explicit CompareApiCall(const std::string &api_name) : ApiCall(api_name) {}
  ~CompareApiCall() final = default;
  Status ParseAttr(const ascir::NodeView &node) override;
  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const override;

 private:
  Status GenerateX2ScalarCase(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &x1,
                              const Tensor &x2, const Tensor &y, const std::string &dtype_name,
                              const std::string &x2_scalar, int64_t id, std::stringstream &ss) const;
  void GenerateX2ScalarCompareExtend(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                     const Tensor &x1, const Tensor &y, const std::string &x2_name,
                                     const std::string &dtype_name, const std::string &actual_size,
                                     const std::string &x2_scalar, const ApiLoopParams &param, const bool use_bit_mask,
                                     int64_t id, std::stringstream &ss) const;
  Status GenerateX2TensorCase(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &x1,
                              const Tensor &x2, const Tensor &y, const std::string &dtype_name, int64_t id,
                              std::stringstream &ss) const;
  void GenerateX2TensorCompareExtend(const TPipe &tpipe, const ApiLoopParams &param, const Tensor &x1, const Tensor &x2,
                                     const Tensor &y, const std::string &dtype_name, int64_t id,
                                     std::stringstream &ss) const;

  bool use_bit_mask_{false};
};
}  // namespace codegen
#endif  // __AUTOFUSE_COMPARE_API_CALL_H__
