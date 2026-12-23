/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __AUTOFUSE_RAND_SEED_OFFSET_API_CALL_H__
#define __AUTOFUSE_RAND_SEED_OFFSET_API_CALL_H__

#include "codegen_kernel.h"

namespace codegen {

// 仅当 Arange 的全部消费者都是 Rand/Randn 的 offset 输入, 且这些 Rand/Randn 的 seeded dense
// 路径确实会被选中时才返回 true。dense 设备端只读取 offset.GetValue(0) (tile 起始元素),
// ArangeApiCall 可据此只物化首元素, 避免逐元素 SetValue 的 O(tile) 标量开销。
// 判定与 GenerateSeededRandApiCall 的 is_dense_rand 严格同源, 保证回退 SIMT 时仍物化全量。
bool IsDenseRandOffsetProducer(const ascir::NodeView &arange_node, const TPipe &tpipe, const Tensor &offset);

struct DenseRowRandMeta {
  std::string row_len_expr;
  std::string row_count_expr;
  uint32_t row_stride{0};
  struct GroupStep {
    std::string size_expr;
    std::string stride_expr;
  };
  std::vector<GroupStep> group_steps;
};

class RandSeedOffsetApiCall final : public ApiCall {
 public:
  using ApiCall::Generate;

  explicit RandSeedOffsetApiCall(const std::string &api_name) : ApiCall(api_name) {}
  ~RandSeedOffsetApiCall() final = default;

  Status Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                  const std::vector<std::reference_wrapper<const Tensor>> &outputs, std::string &result) const override;

 private:
  Status GenerateLegacyRandApiCall(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                   const Tensor &output, std::stringstream &ss) const;
  Status GenerateSeededRandApiCall(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                   const Tensor &seed, const Tensor &offset, const Tensor &y,
                                   std::stringstream &ss) const;
  void GenerateSeedOffsetRandApiCall(const std::string &api_name, const bool needs_tmp_buf,
                                     const std::string &output_param, const std::string &seed_param,
                                     const std::string &offset_param, const std::string &tmp_buf_name,
                                     const std::string &actual_size, std::stringstream &ss) const;
  Status EmitDenseRowRandCall(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &offset,
                              const Tensor &y, const std::string &seed_param, const DenseRowRandMeta &meta,
                              std::stringstream &ss) const;
};

}  // namespace codegen

#endif  // __AUTOFUSE_RAND_SEED_OFFSET_API_CALL_H__
