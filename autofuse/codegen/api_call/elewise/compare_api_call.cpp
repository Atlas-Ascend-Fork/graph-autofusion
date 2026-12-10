/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "compare_api_call.h"

#include <sstream>
#include "common/checker.h"
#include "api_call/utils/api_call_factory.h"
#include "api_call/utils/api_call_utils.h"
#include "attr_utils.h"
#include "optimize/graph_pass/compare_select_bit_mask_pass.h"

namespace codegen {
using namespace std;

static void CreateComputeNodeOuterForIfRequired(size_t outer_repeats_size, ApiLoopParams param,
                                                const std::stringstream &ss1, std::stringstream &ss) {
  if (outer_repeats_size <= 1UL) {
    ss << ss1.str();
  } else {
    CreateComputeNodeOuterFor({param.outer_repeats.begin(), param.outer_repeats.begin() + outer_repeats_size - 1}, ss1,
                              ss, 0);
  }
  return;
}

Status CompareApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_ASSERT_SUCCESS(ApiCall::ParseAttr(node));
  (void)af::AttrUtils::GetBool(node->GetOpDesc(), optimize::kCompareOutBitMaskAttr, use_bit_mask_);
  return af::SUCCESS;
}

Status CompareApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                std::string &result) const {
  auto x1 = inputs[0].get();
  auto x2 = inputs[1].get();
  auto y = outputs[0].get();
  stringstream ss;

  // 获取tmp_buf复用TBuf的id
  int64_t life_time_axis_id = -1L;
  int64_t id = -1L;
  auto it = this->tmp_buf_id.find(life_time_axis_id);
  GE_ASSERT_TRUE(it != this->tmp_buf_id.end(), "CompareApiCall cannot find tmp buffer id to use.");
  id = it->second;

  (void)RegisterBasicDumpParam(this->api_name_, inputs, outputs, {}, tpipe.tmp_buf.name + "_" + std::to_string(id));

  // 如果第2个输入是ub_scalar场景, 初始化x2为ub_scalar对应的变量
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(x2.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(x2.dtype));
  std::string x2_scalar = x2.Str();
  if (x2.is_ub_scalar && x2.need_gen_get_value_of_ub_scalar) {
    x2_scalar = "(" + dtype_name + ")" + x2.ub_scalar_name;
  }

  if (x2.IsAnyScalar()) {
    GE_CHK_STATUS_RET(GenerateX2ScalarCase(tpipe, current_axis, x1, x2, y, dtype_name, x2_scalar, id, ss),
                      "CompareApiCall generate x2 scalar case failed.");
  } else {
    GE_CHK_STATUS_RET(GenerateX2TensorCase(tpipe, current_axis, x1, x2, y, dtype_name, id, ss),
                      "CompareApiCall generate x2 tensor case failed.");
  }

  result = ss.str();
  return af::SUCCESS;
}

Status CompareApiCall::GenerateX2ScalarCase(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                            const Tensor &x1, const Tensor &x2, const Tensor &y,
                                            const std::string &dtype_name, const std::string &x2_scalar, int64_t id,
                                            std::stringstream &ss) const {
  const std::string actual_size =
      IsCVFusionStage(this->api_call_context) ? GenBlockAlignNExpr(x1, x1.actual_size.Str()) : x1.actual_size.Str();
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  ub_inputs.push_back(x1);
  bool use_bit_mask = use_bit_mask_ && !IsCVFusionStage(this->api_call_context);
  if (use_bit_mask) {
    const BitMaskLayout layout = GetBitMaskLayoutForCompare(tpipe, this->node, x1, y);
    if (layout == BitMaskLayout::kFlat) {
      ss << "CompareScalarBitMask(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1
         << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], " << x2_scalar << ", "
         << "CMPMODE::" << this->api_name_ << ", " << actual_size << ", " << tpipe.tmp_buf << "_" << std::to_string(id)
         << ");" << std::endl;
      return af::SUCCESS;
    }
    use_bit_mask = layout == BitMaskLayout::kTwoAxis;
  }
  ub_outputs.push_back(y);
  VectorizedAxisLoopMergeStatus merge_info;
  ApiLoopParams param;
  bool status = GenerateVectorizedAxisMergeStatus(ub_inputs, ub_outputs, merge_info, tpipe);
  GE_ASSERT_TRUE(status, "GenerateVectorizedAxisMergeStatus failed");
  SaveApiLoopAxisParams(merge_info, param);
  std::string scalar_local_blk_tensor_name_x2 = x2.IsConstScalar() ? "local_blk_tensor_of_" + x2.name : x2.name;
  size_t outer_repeats_size = param.outer_repeats.size();
  const bool int64_ordering_compare =
      x1.dtype == ge::DT_INT64 && (this->api_name_ == "GT" || this->api_name_ == "GE" || this->api_name_ == "LE");
  if (outer_repeats_size == 0U && !int64_ordering_compare) {
    ss << "CompareScalarExtend" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1
       << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], " << x2_scalar << ", "
       << "CMPMODE::" << this->api_name_ << ", " << actual_size << ", " << tpipe.tmp_buf << "_" << std::to_string(id)
       << ");" << std::endl;
  } else {
    GenerateX2ScalarCompareExtend(tpipe, current_axis, x1, y, scalar_local_blk_tensor_name_x2, dtype_name, actual_size,
                                  x2_scalar, param, use_bit_mask, id, ss);
  }

  return af::SUCCESS;
}

void CompareApiCall::GenerateX2ScalarCompareExtend(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                                   const Tensor &x1, const Tensor &y, const std::string &x2_name,
                                                   const std::string &dtype_name, const std::string &actual_size,
                                                   const std::string &x2_scalar, const ApiLoopParams &param,
                                                   const bool use_bit_mask, int64_t id, std::stringstream &ss) const {
  std::stringstream ss1;
  std::string input0_inner_offset = tpipe.tiler.TensorVectorizedOffset(current_axis, x1);
  std::string output_inner_offset = tpipe.tiler.TensorVectorizedOffset(current_axis, y);
  std::string repeat_times = "1";
  std::string input_last_dim_stride = "0";
  std::string output_last_dim_stride = "0";
  std::string cal_size = actual_size;
  size_t outer_repeats_size = param.outer_repeats.size();
  if (outer_repeats_size != 0U) {
    size_t input0_strides_size = param.inputs_strides[0].size();
    std::vector<ascir::SizeExpr> inner0_input_strides(param.inputs_strides[0].begin(),
                                                      param.inputs_strides[0].begin() + input0_strides_size - 1);
    input0_inner_offset = input0_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner0_input_strides);

    size_t output_strides_size = param.outputs_strides[0].size();
    std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                      param.outputs_strides[0].begin() + output_strides_size - 1);
    output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);

    repeat_times = param.outer_repeats[outer_repeats_size - 1];
    input_last_dim_stride = tpipe.tiler.Size(param.input_second_to_last_stride);
    output_last_dim_stride = tpipe.tiler.Size(param.output_second_to_last_stride);
    cal_size = IsCVFusionStage(this->api_call_context) ? GenBlockAlignNExpr(x1, tpipe.tiler.ActualSize(param.cal_count))
                                                       : tpipe.tiler.ActualSize(param.cal_count);
  }

  if (use_bit_mask) {
    ss1 << "CompareScalarBitMask(" << y << "[" << output_inner_offset << "], " << x1 << "[" << input0_inner_offset
        << "], " << x2_scalar << ", "
        << "CMPMODE::" << this->api_name_ << ", " << repeat_times << ", " << cal_size << ", " << input_last_dim_stride
        << ", " << tpipe.tmp_buf << "_" << std::to_string(id) << ");" << std::endl;
  } else {
    std::string dtype_size = "4";
    ss1 << "CompareExtend<" << dtype_name << ", CMPMODE::" << this->api_name_ << ">(" << y << "[" << output_inner_offset
        << "], " << x1 << "[" << input0_inner_offset << "], " << x2_name << "[0], " << repeat_times << ", " << cal_size
        << ", " << input_last_dim_stride << ", " << output_last_dim_stride << ", " << tpipe.tmp_buf << "_"
        << std::to_string(id) << ", ONE_BLK_SIZE);" << std::endl;
  }
  CreateComputeNodeOuterForIfRequired(outer_repeats_size, param, ss1, ss);
}

Status CompareApiCall::GenerateX2TensorCase(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                            const Tensor &x1, const Tensor &x2, const Tensor &y,
                                            const std::string &dtype_name, int64_t id, std::stringstream &ss) const {
  const std::string actual_size =
      IsCVFusionStage(this->api_call_context) ? GenBlockAlignNExpr(x1, x1.actual_size.Str()) : x1.actual_size.Str();
  std::vector<Tensor> ub_inputs;
  std::vector<Tensor> ub_outputs;
  ub_inputs.push_back(x1);
  ub_inputs.push_back(x2);
  ub_outputs.push_back(y);
  VectorizedAxisLoopMergeStatus merge_info;
  ApiLoopParams param;
  bool status = GenerateVectorizedAxisMergeStatus(ub_inputs, ub_outputs, merge_info, tpipe);
  GE_ASSERT_TRUE(status, "GenerateVectorizedAxisMergeStatus failed");
  SaveApiLoopAxisParams(merge_info, param);
  size_t outer_repeats_size = param.outer_repeats.size();
  if (outer_repeats_size == 0U) {
    ss << "CompareExtend" << "(" << y << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, y) << "], " << x1
       << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, x1) << "], " << x2 << "["
       << tpipe.tiler.TensorVectorizedOffset(current_axis, x2) << "], "
       << "CMPMODE::" << this->api_name_ << ", " << actual_size << ", " << tpipe.tmp_buf << "_" << std::to_string(id)
       << ");" << std::endl;
  } else {
    GenerateX2TensorCompareExtend(tpipe, param, x1, x2, y, dtype_name, id, ss);
  }

  return af::SUCCESS;
}

void CompareApiCall::GenerateX2TensorCompareExtend(const TPipe &tpipe, const ApiLoopParams &param, const Tensor &x1,
                                                   const Tensor &x2, const Tensor &y, const std::string &dtype_name,
                                                   int64_t id, std::stringstream &ss) const {
  size_t outer_repeats_size = param.outer_repeats.size();
  size_t input0_strides_size = param.inputs_strides[0].size();
  std::vector<ascir::SizeExpr> inner0_input_strides(param.inputs_strides[0].begin(),
                                                    param.inputs_strides[0].begin() + input0_strides_size - 1);
  std::string input0_inner_offset = input0_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner0_input_strides);

  size_t input1_strides_size = param.inputs_strides[1].size();
  std::vector<ascir::SizeExpr> inner1_input_strides(param.inputs_strides[1].begin(),
                                                    param.inputs_strides[1].begin() + input1_strides_size - 1);
  std::string input1_inner_offset = input1_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner1_input_strides);

  size_t output_strides_size = param.outputs_strides[0].size();
  std::vector<ascir::SizeExpr> inner_output_strides(param.outputs_strides[0].begin(),
                                                    param.outputs_strides[0].begin() + output_strides_size - 1);
  std::string output_inner_offset = output_strides_size == 1 ? "0" : CalcInnerOffset(tpipe, inner_output_strides);

  std::string dtype_size = "4";
  std::stringstream ss1;
  // Use this tensor's storage requirement, before the queue/buffer takes the
  // maximum size of all tensors sharing its allocation.
  ss1 << "CompareExtend<" << dtype_name << ", CMPMODE::" << this->api_name_ << ">(" << y << "[" << output_inner_offset
      << "], " << x1 << "[" << input0_inner_offset << "], " << x2 << "[" << input1_inner_offset << "], "
      << param.outer_repeats[outer_repeats_size - 1] << ", "
      << (IsCVFusionStage(this->api_call_context) ? GenBlockAlignNExpr(x1, tpipe.tiler.ActualSize(param.cal_count))
                                                  : tpipe.tiler.ActualSize(param.cal_count))
      << ", " << tpipe.tiler.Size(param.input_second_to_last_stride) << ", "
      << tpipe.tiler.Size(param.output_second_to_last_stride) << ", " << tpipe.tmp_buf << "_" << std::to_string(id)
      << ", " << x2.size.Str() << " * sizeof(" << dtype_name << "));" << std::endl;
  CreateComputeNodeOuterForIfRequired(outer_repeats_size, param, ss1, ss);
}

static ApiCallRegister<CompareApiCall> register_compare_api_call("CompareApiCall");

}  // namespace codegen
