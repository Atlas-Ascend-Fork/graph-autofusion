/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "reg_gather_api_call.h"
#include "ascir_node_param/ascir_node_param.h"
#include "api_call/gather/gather_api_call_base.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "api_call/utils/api_call_factory.h"
#include "api_call/utils/api_call_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "api_call/gather/gather_api_call.h"
#include "codegen/expression_convert_struct.h"

namespace codegen {
using namespace std;
using namespace af::ops;
using namespace af::ascir_op;
using namespace ascgen_utils;
using namespace gather_base;
Status GatherRegApiCall::GetGatherCase(const Tensor &x1, std::string &result) const {
  std::stringstream ss;
  const string single_axis = "0";
  const string begin_axis = "1";
  const string end_axis = "2";
  const string mid_axis = "3";

  const int64_t x1_axis_size = static_cast<int64_t>(x1.axis.size());
  if (x1_axis_size == 1 && this->axis == 0) {
    result = single_axis;
    return af::SUCCESS;
  } else if (x1_axis_size > 1 && this->axis == 0) {
    result = begin_axis;
    return af::SUCCESS;
  } else if (x1_axis_size > 1 && this->axis == x1_axis_size - 1) {
    result = end_axis;
    return af::SUCCESS;
  } else if (x1_axis_size > 1 && this->axis != x1_axis_size - 1 && this->axis > 0) {  // 对中间轴gahter
    result = mid_axis;
    return af::SUCCESS;
  }
  GELOGE(af::FAILED, "gather axis(%" PRId64 ") is larger than x1 axis size(%" PRId64 ") or below 0", this->axis,
         x1_axis_size);
  return af::FAILED;
}

std::string GenerateNonLastAxisGatherSimt(const std::vector<ascir::AxisId> &current_axis,
                                          const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                          const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                          int64_t gather_axis, const TPipe &tpipe) {
  stringstream ss;
  const auto &x1 = inputs[0].get();  // param_gm
  const auto &x2 = inputs[1].get();  // indices_gm
  const auto &y = outputs[0].get();  // dst_ub
  if (y.vectorized_axis.size() > 1) {
    auto axis0 = tpipe.tiler.GetAxis(y.vectorized_axis[0]);
    auto axis1 = tpipe.tiler.GetAxis(y.vectorized_axis[1]);
    std::vector<ascir::AxisId> param_outer_axes;
    std::vector<ascir::AxisId> param_inner_axes;
    CollectParamOuterAndInnerAxes(x1.axis, gather_axis, param_outer_axes, param_inner_axes);
    std::string outer_axis_offset = CalGatherOuterAxisOffset(current_axis, param_inner_axes, axis0.id, tpipe);
    ss << "for (" << axis0.AsArg() << " = 0; " << axis0 << " < " << axis0.actual_size << "; " << axis0 << "++) {"
       << std::endl;
    ss << CalGatherOuterAxesIndex(outer_axis_offset, param_outer_axes, x2.axis, tpipe);

    ss << "auto indices_index = " << outer_axis_offset << " % " << CalGatherIndicesAxesSize(x2.axis, tpipe) << ";"
       << std::endl;
    std::string indices_value = x2.Str() + ".GetValue(indices_index)";
    ss << "auto param_offset = " << CalGatherParamOffset(x1.axis, indices_value, gather_axis, axis1, tpipe);

    ss << "DataCopyPadExtend(" << y << "[" << axis0 << " * " << tpipe.tiler.Size(y.vectorized_strides[0]) << "], " << x1
       << "[param_offset], 1, " << axis1.actual_size << ", 0, 0);" << std::endl;
    ss << "}" << std::endl;
  } else {
    auto axis0 = tpipe.tiler.GetAxis(y.vectorized_axis[0]);
    std::vector<ascir::AxisId> param_outer_axes;
    std::vector<ascir::AxisId> param_inner_axes;
    CollectParamOuterAndInnerAxes(x1.axis, gather_axis, param_outer_axes, param_inner_axes);
    std::string outer_axis_offset = CalGatherOuterAxisOffset(current_axis, param_inner_axes, af::kIdNone, tpipe);
    auto outer_axis = tpipe.tiler.GetAxis(axis0.split_pair_other_id);
    auto gather_dim_size = tpipe.tiler.Size(x1.axis_size[gather_axis]);
    auto inner_size = CalGatherInnerSize(x1.axis, gather_axis, tpipe);
    auto outer_size = CalGatherOuterSize(x1.axis, gather_axis, tpipe);
    auto gather_size = CalGatherSize(x2.axis, tpipe);
    ss << "auto y_index_base =  " << outer_axis_offset << " * " << inner_size << " + " << outer_axis << " * "
       << tpipe.tiler.Size(axis0.size) << ";" << std::endl;
    ss << "GatherSimtNonTailExtend(" << y << "[0], " << x1 << ", " << x2 << ", y_index_base, " << gather_size << ", "
       << outer_size << ", " << inner_size << ", " << gather_dim_size << ", " << axis0.actual_size << ");" << std::endl;
  }
  return ss.str();
}

Status GatherRegApiCall::GenerateComputeTypeGather(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                                   const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                                   const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                                   const int64_t tmp_buf_id, std::string &result) const {
  std::stringstream ss;
  const auto &x1 = inputs[0].get();  // param_gm
  const auto &x2 = inputs[1].get();  // indices_gm
  const auto &y = outputs[0].get();  // dst_ub
  DataCopyParams param_x1;
  DataCopyParams param_x2;
  DataCopyParams param;
  std::string x1_offset = tpipe.tiler.Offset(current_axis, x1.axis, x1.axis_strides);
  std::string dst_offset = tpipe.tiler.Offset(current_axis, y.axis, y.axis_strides);
  size_t pos = dst_offset.rfind('+');
  std::string x2_offset = (pos != std::string::npos) ? dst_offset.substr(pos + 1) : dst_offset;
  x2_offset.erase(0, x2_offset.find_first_not_of(" "));
  const int64_t x1_axis_size = static_cast<int64_t>(x1.axis.size());
  if (this->axis + 1 > x1_axis_size) {
    GELOGE(af::FAILED, "gather axis(%" PRId64 ") is larger than x1 axis size(%" PRId64 ")", this->axis, x1_axis_size);
    return af::FAILED;
  }
  if (this->axis + 1 != x1_axis_size) {
    ss << GenerateNonLastAxisGatherSimt(current_axis, inputs, outputs, this->axis, tpipe);
  } else {
    GE_ASSERT_TRUE(tmp_buf_id != -1, "GatherRegApiCall cannot find tmp buffer id to use.");
    // y.actual_size 为向量化视图的物理跨度（含行 padding）：SIMT 路径当前仅支持紧凑视图，
    // padded 两轴布局由向量路径 GatherApiCall 展开 inner/row_stride 承载（见
    // gather_api_call.cpp 的 GetGatherCallLayout）；SIMT 侧出现 padded 视图前需同步展开。
    if (x1_axis_size == 1) {
      ss << this->api_name_ << "(" << y << ", " << x1 << ", " << x2 << "[" << dst_offset << "], "
         << tpipe.tiler.Size(x1.axis_size[0], true) << ", " << y.actual_size << ", " << tpipe.tmp_buf << "_"
         << std::to_string(tmp_buf_id) << ");" << std::endl;
    } else {
      string first_merge_axis = "0";
      string block_inner_axis;
      for (size_t i = 0; i < current_axis.size(); i++) {
        if (tpipe.tiler.GetAxis(current_axis[i]).type == Axis::Type::kAxisTypeBlockInner) {
          block_inner_axis = tpipe.tiler.GetAxis(current_axis[i]).Str();
        }
      }
      if (block_inner_axis.length() > 1) {
        first_merge_axis = block_inner_axis.substr(0, block_inner_axis.length() - 1);  // 获取合轴之后的首轴未切分的轴
      }
      std::string param_last_axis_size = tpipe.tiler.Size(x1.axis_size[x1_axis_size - 1], true);
      x1_offset = first_merge_axis + " * " + param_last_axis_size;
      ss << this->api_name_ << "(" << y << ", " << x1 << "[" << x1_offset << "], " << x2 << "[" << x2_offset << "], "
         << param_last_axis_size << ", " << y.actual_size << ", " << tpipe.tmp_buf << "_" << std::to_string(tmp_buf_id)
         << ");" << std::endl;
    }
  }
  result = ss.str();
  return af::SUCCESS;
}

namespace {
// Size of one vectorized axis: the actual tile inner extent, or the size of the iterated axis.
void AppendGatherAxisSize(std::stringstream &ss, const TPipe &tpipe, const Tensor &y, int i) {
  auto vectorized_axis = tpipe.tiler.GetAxis(y.vectorized_axis[i]);
  vectorized_axis.type == Axis::Type::kAxisTypeTileInner
      ? ss << vectorized_axis.actual_size
      : ss << tpipe.tiler.Size(y.axis_size[y.vectorized_axis_pos[i]]);
}

// Template arguments and the three tensors of the GatherExtend call.
void AppendGatherTemplate(std::stringstream &ss, const Tensor &x1, const Tensor &x2, const Tensor &y,
                          const std::string &api_name, bool negative_index_support, const std::string &case_) {
  string dtypename = "";
  y.DtypeName(y.dtype, dtypename);
  ss << api_name << "<" << dtypename << ", ";
  x2.DtypeName(x2.dtype, dtypename);
  ss << dtypename << ", " << case_ << ", " << y.vectorized_axis.size() << ", " << negative_index_support << ">(";
  ss << y << ", " << x1 << ", " << x2 << ", ";
}

// Output elements of one tile, which is the product of the vectorized axes.
void AppendGatherTileSize(std::stringstream &ss, const TPipe &tpipe, const Tensor &y) {
  for (int i = y.vectorized_axis.size() - 1; i >= 0; i--) {
    AppendGatherAxisSize(ss, tpipe, y, i);
    if (i != 0) {
      ss << "*";
    }
  }
}

// Number of indices, the length of the gather axis and the product of the dimensions after it.
void AppendGatherShapeArgs(std::stringstream &ss, const TPipe &tpipe, const Tensor &x1, const Tensor &x2,
                           int64_t axis) {
  for (int i = x2.axis_size.size() - 1; i >= 0; i--) {
    ss << tpipe.tiler.Size(x2.axis_size[i]) << " * ";
  }
  ss << "1, ";
  ss << tpipe.tiler.Size(x1.axis_size[axis]) << ", ";
  for (int i = x1.axis_size.size() - 1; i > axis; i--) {
    ss << tpipe.tiler.Size(x1.axis_size[i]) << " * ";
  }
  ss << "1, ";
}

// Temporary buffer, number of params elements, params rank, and the size, stride and axis stride of
// every vectorized axis.
void AppendGatherBufferAndAxisArgs(std::stringstream &ss, const TPipe &tpipe, const Tensor &x1, const Tensor &y,
                                   int64_t tmp_buf_id) {
  af::Expression param_size = af::Symbol(1);
  ss << tpipe.tmp_buf << "_" << std::to_string(tmp_buf_id) << ", " << "t->" << "b" << std::to_string(tmp_buf_id)
     << "_size, ";
  for (size_t i = 0; i < x1.axis_size.size(); i++) {
    ss << tpipe.tiler.Size(x1.axis_size[i]) << " * ";
    param_size = af::sym::Mul(param_size, x1.axis_size[i]);
  }
  ss << "1, ";
  ss << x1.axis_size.size() << ", ";
  for (int i = y.vectorized_axis.size() - 1; i >= 0; i--) {
    AppendGatherAxisSize(ss, tpipe, y, i);
    ss << ", " << tpipe.tiler.Size(y.vectorized_strides[i]) << ", "
       << tpipe.tiler.Size(y.axis_strides[y.vectorized_axis_pos[i]]);
    if (i != 0) {
      ss << ",";
    }
  }
}

// Factors of Tiler::Offset for the output axes that the loops iterate.
std::vector<ge::Expression> GatherOffsetStrides(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                                const Tensor &y) {
  std::vector<ge::Expression> strides;
  for (size_t i = 0; i < y.axis.size(); ++i) {
    for (const auto id : current_axis) {
      if (tpipe.tiler.IsFrom(id, y.axis[i])) {
        strides.push_back(y.axis_strides[i]);
        break;
      }
    }
  }
  return strides;
}
}  // namespace

Status GatherRegApiCall::RecordGatherNodeParams(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                                const Tensor &x1, const Tensor &x2, const Tensor &y,
                                                int64_t tmp_buf_id) const {
  const auto params = ascir_param::GetOrCreateAscirNodeParams(this->node);
  GE_ASSERT_NOTNULL(params);
  params->api_name = this->node->GetType();
  params->status = ascir_param::ParamBuildStatus::kBuilt;
  auto &gather = params->specific_params.emplace<ascir_param::GatherNodeParams>();
  if (y.vectorized_axis.empty()) {
    return af::SUCCESS;
  }
  gather.negative_index_support = negative_index_support;
  gather.inner_stride = y.axis_strides[y.vectorized_axis_pos.back()];
  gather.tmp_buffer_id = tmp_buf_id;
  gather.axis = axis;
  gather.params_shape = x1.axis_size;
  gather.indices_shape = x2.axis_size;
  // Preserve the factors of Tiler::Offset, not the generated loop counter names.
  gather.offset_strides = GatherOffsetStrides(tpipe, current_axis, y);
  return af::SUCCESS;
}

Status GatherRegApiCall::GenerateComputeTypeLoad(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                                 const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                                 const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                                 const int64_t tmp_buf_id, std::string &result) const {
  std::stringstream ss;
  const auto &x1 = inputs[0].get();  // param_gm
  const auto &x2 = inputs[1].get();  // indices_gm
  const auto &y = outputs[0].get();  // dst_ub
  std::string case_;
  if (GetGatherCase(x1, case_) == af::FAILED) {
    GELOGE(af::FAILED, "gather_dim status is not handled and needs to be implemented");
    return af::FAILED;
  }
  AppendGatherTemplate(ss, x1, x2, y, this->api_name_, this->negative_index_support, case_);
  AppendGatherTileSize(ss, tpipe, y);
  ss << ", " << tpipe.tiler.Offset(current_axis, y.axis, y.axis_strides) << ", ";
  AppendGatherShapeArgs(ss, tpipe, x1, x2, this->axis);
  GE_ASSERT_TRUE(tmp_buf_id != -1, "GatherRegApiCall cannot find tmp buffer id to use.");
  AppendGatherBufferAndAxisArgs(ss, tpipe, x1, y, tmp_buf_id);
  ss << ");" << std::endl;
  ss << "AscendC::PipeBarrier<PIPE_ALL>();"
     << std::
            endl;  // Gather以load形式存在，可能会存在同步遗漏的情况（比如直接接concat），在这里手动加一个。可能是由于SIMT影响，仅增加PIPE_V不行。
  if (this->node != nullptr) {
    GE_ASSERT_SUCCESS(RecordGatherNodeParams(tpipe, current_axis, x1, x2, y, tmp_buf_id));
  }
  // GatherExtend selects VReg/DataCopy/SIMT using runtime tile sizes and buffer capacity.
  GE_ASSERT_SUCCESS(SetSemanticFeature(ascgen_utils::template_semantic::kAdaptive));
  result = ss.str();
  return af::SUCCESS;
}

Status GatherRegApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                  const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                  const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                  std::string &result) const {
  // 获取tmp_buf复用TBuf的id
  int64_t life_time_axis_id = -1L;
  int64_t id = -1L;
  auto it = this->tmp_buf_id.find(life_time_axis_id);
  if (it != this->tmp_buf_id.end()) {
    id = it->second;
  }
  (void)RegisterBasicDumpParam(this->api_name_, inputs, outputs);
  if (this->compute_type == af::ComputeType::kComputeGather) {
    return GenerateComputeTypeGather(tpipe, current_axis, inputs, outputs, id, result);
  } else if (this->compute_type == af::ComputeType::kComputeLoad) {
    return GenerateComputeTypeLoad(tpipe, current_axis, inputs, outputs, id, result);
  }
  GELOGE(af::FAILED, "gather's compute_type(%d) must be kComputeLoad or kComputeGather", this->compute_type);
  return af::FAILED;
}

Status GatherRegApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("axis", this->axis),
                          "Failed to get Gather axis attr, node = %s", node->GetNamePtr());
  if (node->attr.api.compute_type == af::ComputeType::kComputeLoad) {
    GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("negative_index_support", this->negative_index_support),
                            "Failed to get Gather negative_index_support attr, node = %s", node->GetNamePtr());
    GELOGI("name:%s, axis:%lld, negative_index_support:%d", node->GetNamePtr(), this->axis,
           this->negative_index_support);
  } else {
    GELOGI("name:%s, axis:%lld", node->GetNamePtr(), this->axis);
  }
  this->compute_type = node->attr.api.compute_type;
  return af::SUCCESS;
}

static ApiCallRegister<GatherRegApiCall> register_gather_api_call("GatherRegApiCall");

}  // namespace codegen
