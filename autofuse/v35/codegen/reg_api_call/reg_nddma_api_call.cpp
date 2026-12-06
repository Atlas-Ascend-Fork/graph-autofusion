/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <sstream>
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/checker.h"
#include "api_call/utils/api_call_factory.h"
#include "reg_api_call_utils.h"
#include "reg_nddma_api_call.h"
#include "codegen/expression_convert_struct.h"

using namespace af::ops;
using namespace af::ascir_op;

namespace {
constexpr uint64_t kNddmaMaxLen = 5UL;
}

namespace codegen {
namespace {
bool IsZeroStride(const Tensor &tensor, size_t index) {
  return index < tensor.axis_strides.size() && tensor.axis_strides[index] == Zero;
}

void AppendCvNddmaCall(std::stringstream &ss, const std::string &api_name, const Tensor &gm, const Tensor &ub,
                       const std::string &gm_offset) {
  ss << api_name << "(" << ub << ", " << gm << "[" << gm_offset << "], " << "output_dims_" << ub.id << ", "
     << "output_stride_" << ub.id << ", " << "input_stride_" << ub.id << ");" << std::endl;
}

Status GenerateCvUbFuseNddma(const std::string &api_name, const Tensor &gm, const Tensor &ub, std::stringstream &ss) {
  GE_ASSERT_TRUE(gm.axis_strides.size() >= 2U, "Nddma src axis-strides less than 2 is invalid in CV-Fusion case");
  auto last_index = gm.axis_strides.size() - 1U;
  auto second_to_last_index = gm.axis_strides.size() - 2U;
  std::string dtype_name;
  GE_CHK_STATUS_RET(Tensor::DtypeName(ub.dtype, dtype_name), "Codegen get data type:%d failed",
                    static_cast<int32_t>(ub.dtype));
  const std::string output_stride = "KernelUtils::BlkAlign<" + dtype_name + ">(curAivN)";
  ss << "const int64_t output_dims_" << ub.id << "[2] = {curAivM, curAivN};" << std::endl;
  std::string gm_offset;
  if (IsZeroStride(gm, second_to_last_index) && IsZeroStride(gm, last_index)) {
    ss << "const int64_t input_stride_" << ub.id << "[2] = {0, 0};" << std::endl;
    ss << "const int64_t output_stride_" << ub.id << "[2] = {" << output_stride << ", 1};" << std::endl;
    gm_offset = "batch_num";
  } else if (IsZeroStride(gm, second_to_last_index) && !IsZeroStride(gm, last_index)) {
    ss << "const int64_t input_stride_" << ub.id << "[2] = {0, 1};" << std::endl;
    ss << "const int64_t output_stride_" << ub.id << "[2] = {" << output_stride << ", 1};" << std::endl;
    gm_offset = "offset % shapeN + batch_num * shapeN";
  } else if (!IsZeroStride(gm, second_to_last_index) && IsZeroStride(gm, last_index)) {
    ss << "const int64_t input_stride_" << ub.id << "[2] = {1, 0};" << std::endl;
    ss << "const int64_t output_stride_" << ub.id << "[2] = {" << output_stride << ", 1};" << std::endl;
    gm_offset = "offset / shapeN";
  } else {
    ss << "const int64_t input_stride_" << ub.id << "[2] = {shapeN, 1};" << std::endl;
    ss << "const int64_t output_stride_" << ub.id << "[2] = {" << output_stride << ", 1};" << std::endl;
    gm_offset = "offset";
  }
  AppendCvNddmaCall(ss, api_name, gm, ub, gm_offset);
  return af::SUCCESS;
}

// Only the standard single-tail BroadcastExtend path addresses an interior TileInner axis with Size. Keep the
// original padding mode for other broadcast layouts, where a full-tile NDDMA row pitch is not guaranteed to match.
bool BroadcastReadsFullRows(const af::AscNodePtr &node, const TPipe &tpipe, const Tensor &ub,
                            const DataCopyParams &param) {
  if (node == nullptr || node->GetOutDataNodesSize() != 1U || param.repeats.size() != 2U ||
      ub.vectorized_axis.size() < 3U) {
    return false;
  }
  const auto consumer = std::dynamic_pointer_cast<af::AscNode>(*node->GetOutDataNodes().begin());
  if (consumer == nullptr || consumer->GetType() != "Broadcast") {
    return false;
  }
  const auto *dst = tpipe.GetTensor(consumer->outputs[0].attr.mem.tensor_id);
  if (dst == nullptr || dst->vectorized_axis != ub.vectorized_axis || tpipe.cv_output_broadcast ||
      tpipe.common_m_row_broadcast.AppliesTo(dst->id)) {
    return false;
  }
  for (size_t pos = 0UL; pos + 1U < ub.vectorized_axis.size(); ++pos) {
    const auto &src_size = ub.axis_size[ub.vectorized_axis_pos[pos]];
    const auto &dst_size = dst->axis_size[dst->vectorized_axis_pos[pos]];
    if (af::SymbolicUtils::StaticCheckEq(src_size, dst_size) != af::TriBool::kTrue) {
      return false;
    }
  }
  const auto row_axis = ub.vectorized_axis.size() - 2U;
  const auto &row_width = ub.axis_size[ub.vectorized_axis_pos[row_axis]];
  const auto &src_tail = ub.axis_size[ub.vectorized_axis_pos.back()];
  const auto &dst_tail = dst->axis_size[dst->vectorized_axis_pos.back()];
  return af::SymbolicUtils::StaticCheckEq(src_tail, One) == af::TriBool::kTrue &&
         af::SymbolicUtils::StaticCheckEq(dst_tail, One) == af::TriBool::kFalse &&
         af::SymbolicUtils::StaticCheckEq(ub.vectorized_strides.back(), Zero) == af::TriBool::kTrue &&
         tpipe.tiler.GetAxis(ub.vectorized_axis[row_axis]).type == ascir::Axis::Type::kAxisTypeTileInner &&
         param.ub_strides.front() == row_width && param.repeats.back() == row_width;
}

// Elementwise consumers (VectorFunc and the elementwise Reg API calls) address every operand with the
// full-tile UB stride. A compact NDDMA whose stride shrinks with a tail block is misaddressed by them,
// so it has to keep the full-tile stride as well, like the DataCopyPad tail guard.
bool HasOnlyElementwiseConsumers(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOutDataNodesSize() == 0U) {
    return false;
  }
  for (const auto &out_node : node->GetOutDataNodes()) {
    const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
    if (consumer == nullptr || consumer->attr.api.compute_type != af::ComputeType::kComputeElewise) {
      return false;
    }
  }
  return true;
}

bool CompactStrideShrinksInTail(const TPipe &tpipe, const DataCopyParams &param) {
  for (const auto &stride : param.ub_strides) {
    if (tpipe.tiler.ActualSize(stride) != tpipe.tiler.Size(stride)) {
      return true;
    }
  }
  return false;
}

// Resolves the padding mode once for both emission paths: the single call (<= 5 dims) and the looped one.
// PaddingMode::Normal only widens the UB stride to the full tile size; the moved element count keeps using
// the actual size of a tail block. Consumers other than the two checked above keep the padding mode that
// GetPaddingMode selects for them.
std::string GetNddmaPaddingMode(const af::AscNodePtr &node, const TPipe &tpipe, const Tensor &ub,
                                const DataCopyParams &param) {
  if (BroadcastReadsFullRows(node, tpipe, ub, param)) {
    return "AscendC::PaddingMode::Normal";
  }
  const auto padding_mode = GetPaddingMode(ub, param, false);
  if (padding_mode == "AscendC::PaddingMode::Compact" && HasOnlyElementwiseConsumers(node) &&
      !tpipe.cv_output_broadcast && !tpipe.common_m_row_broadcast.AppliesTo(ub.id) &&
      CompactStrideShrinksInTail(tpipe, param)) {
    return "AscendC::PaddingMode::Normal";
  }
  return padding_mode;
}

Status GenerateDefaultNddma(const af::AscNodePtr &node, const TPipe &tpipe,
                            const std::vector<ascir::AxisId> &current_axis, const std::string &api_name,
                            const Tensor &gm, const Tensor &ub, const af::Expression &offset, std::stringstream &ss) {
  DataCopyParams param;
  GE_ASSERT_TRUE(CalculateDmaParams(tpipe, ub, ub, param, true), "CalculateDmaParams failed");
  const std::string gm_offset =
      ub.is_ub_scalar ? "0" : tpipe.tiler.Offset(current_axis, ub.axis, ub.axis_strides);  // 每次从gm搬到ub的偏移量
  const auto padding_mode = GetNddmaPaddingMode(node, tpipe, ub, param);
  if (param.repeats.size() <= kNddmaMaxLen) {
    NddmaParams nddma_param;
    SetNddmaParams(tpipe, param, nddma_param, ub.id, padding_mode, ss);
    ss << api_name << "(" << ub << ", " << gm << "[" << gm_offset << " + " << tpipe.tiler.Size(offset) << "], "
       << "output_dims_" << ub.id << ", " << "output_stride_" << ub.id << ", " << "input_stride_" << ub.id << ");"
       << std::endl;
  } else {
    CreateNddmaCall(tpipe, gm, ub, gm_offset, param, offset, padding_mode, ss);
  }
  return af::SUCCESS;
}
}  // namespace

Status NddmaApiCall::ParseAttr(const ascir::NodeView &node) {
  (void)node->attr.ir_attr->GetAttrValue("offset", offset_);
  return af::SUCCESS;
}

Status NddmaApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                              const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                              const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                              std::string &result) const {
  std::stringstream ss;
  const auto &gm = inputs[0].get();
  const auto &ub = outputs[0].get();
  (void)RegisterBasicDumpParam(this->api_name_, inputs, outputs);
  if (tpipe.cv_fusion_type == ascir::CubeTemplateType::kUBFuse) {
    GE_ASSERT_SUCCESS(GenerateCvUbFuseNddma(api_name_, gm, ub, ss));
  } else {
    GE_ASSERT_SUCCESS(GenerateDefaultNddma(node, tpipe, current_axis, api_name_, gm, ub, offset_, ss));
  }
  result = ss.str();
  return af::SUCCESS;
}

static ApiCallRegister<NddmaApiCall> register_nddma_api_call("NddmaApiCall");
}  // namespace codegen
