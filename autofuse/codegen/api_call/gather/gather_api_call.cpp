/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gather_api_call.h"
#include "gather_api_call_base.h"

#include <sstream>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/checker.h"
#include "../utils/api_call_factory.h"
#include "../utils/api_call_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "codegen/expression_convert_struct.h"

namespace codegen {
using namespace std;
using namespace af::ops;
using namespace af::ascir_op;
using namespace ascgen_utils;
using namespace gather_base;

std::string GenerateNonLastAxisGather(const std::vector<ascir::AxisId> &current_axis,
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

    ss << "auto indices_index = " << outer_axis_offset << " % " << CalGatherIndicesAxesSize(x2.axis, tpipe) << ";"
       << std::endl;
    std::string indices_value = x2.Str() + ".GetValue(indices_index)";
    ss << "auto param_offset = " << CalGatherParamOffset(x1.axis, indices_value, gather_axis, axis0, tpipe);

    ss << "DataCopyPadExtend(" << y << "[0], " << x1 << "[param_offset], 1, " << axis0.actual_size << ", 0, 0);"
       << std::endl;
  }
  return ss.str();
}

namespace {
struct GatherCallLayout {
  std::string vectorized_axis_size;
  std::string inner_axis_size;
  std::string row_stride;
};

// 0/1 轴视图的紧凑性判定：只要求 strides 至多 1 个且（若提供）为单位步长，不要求与轴数等长——
// 容忍"轴有而 strides 未设"与"0 轴 + 单位 strides"的历史状态，actual_size 即连续元素数
// （含未设置 vectorized 的 0 轴场景）。size=1 的退化轴按调度约定 stride 记 0，视图只有 1 个
// 元素，同属紧凑布局，不得按非单位步长拒绝（末轴单下标 gather 即此形态）。
bool IsCompactVectorizedView(const Tensor &y) {
  if (y.vectorized_strides.size() > 1UL) {
    return false;
  }
  if (y.vectorized_strides.empty() ||
      af::SymbolicUtils::StaticCheckEq(y.vectorized_strides[0], af::sym::kSymbolOne) == af::TriBool::kTrue) {
    return true;
  }
  return y.vectorized_axis.size() == 1UL && af::SymbolicUtils::StaticCheckEq(y.axis_size[y.vectorized_axis_pos[0]],
                                                                             af::sym::kSymbolOne) == af::TriBool::kTrue;
}

// 行均匀性静态校验（2 轴视图恒成立）：非最内轴 stride 必须可静态证明等于
// row_stride * Π(更内非最内轴 size)，否则拒绝发射而非猜测行布局。
// suffix 为"轴 j+1..N-2 的 size 之积"：从最内非最内轴（N-2，其 stride 即 row_stride，
// 无需校验）向外逐轴折叠——先校验轴 j 的 stride，再把 n_j 折入 suffix 供更外轴校验。
Status CheckUniformRowStrides(const Tensor &y, const af::Expression &row_stride) {
  const size_t axis_num = y.vectorized_axis.size();
  af::Expression suffix = y.axis_size[y.vectorized_axis_pos[axis_num - 2UL]];
  size_t j = axis_num - 2UL;
  while (j > 0UL) {
    --j;
    GE_ASSERT_TRUE(af::SymbolicUtils::StaticCheckEq(y.vectorized_strides[j], af::sym::Mul(row_stride, suffix)) ==
                       af::TriBool::kTrue,
                   "GatherApiCall only supports uniform-row layout for multi-axis vectorized views, stride(%s).",
                   y.vectorized_strides[j].Str().get());
    suffix = af::sym::Mul(suffix, y.axis_size[y.vectorized_axis_pos[j]]);
  }
  return af::SUCCESS;
}

// 布局解析失败必须以 Status 失败向上传播：历史上此处返回值类型为 GatherCallLayout，
// GE_ASSERT_TRUE 失败时经 ErrorResult::operator T() 静默返回全空结构体，发射侧拿到空
// vectorized_axis_size 后生成 "GatherExtend(..., 512, , tmp_buf_0)" 形态的非法 C++，
// 错误被推迟到设备侧编译期（E40021）才暴露（A3/910C TF gather 34 用例全失败）。
Status GetGatherCallLayout(const Tensor &y, const TPipe &tpipe, GatherCallLayout &layout) {
  layout.vectorized_axis_size = y.actual_size.Str();
  const size_t axis_num = y.vectorized_axis.size();
  // pos 由 Tensor::Init 按 vectorized_axis 逐轴派生，长度恒等；显式校验保留（无害）。
  if (axis_num != y.vectorized_axis_pos.size()) {
    GELOGE(af::FAILED,
           "GatherApiCall vectorized view of output tensor[%s] is inconsistent, axis_num(%zu), pos_num(%zu).",
           y.name.c_str(), axis_num, y.vectorized_axis_pos.size());
    return af::FAILED;
  }
  if (axis_num <= 1UL) {
    GE_ASSERT_TRUE(
        IsCompactVectorizedView(y),
        "GatherApiCall only supports compact unit-stride layout for non-2-axis vectorized views, axis_num(%zu).",
        axis_num);
    return af::SUCCESS;
  }
  // >=2 轴行折叠按 stride 寻址，要求 strides 逐轴提供（>=3 轴旧代码产不出合法结果，收紧无风险）。
  if (y.vectorized_strides.size() != axis_num) {
    GELOGE(af::FAILED,
           "GatherApiCall vectorized view of output tensor[%s] is inconsistent, axis_num(%zu), stride_num(%zu).",
           y.name.c_str(), axis_num, y.vectorized_strides.size());
    return af::FAILED;
  }
  // ≥2 轴视图按"均匀行"折叠：最内轴（最后一个 vectorized 轴）承载 inner_size，其余轴全部
  // 折叠为行。行均匀的充要条件：最内轴单位步长，且每个非最内轴的 stride 等于行步进乘以
  // 更内非最内轴 size 之积（此时行 r 的起始偏移恰为 row_stride * r）。
  const auto inner_pos = y.vectorized_axis_pos[axis_num - 1UL];
  const auto &row_stride = y.vectorized_strides[axis_num - 2UL];
  // 紧凑（无行 padding）：行步进等于最内轴 size，actual_size 即逻辑元素数。
  const bool compact = af::SymbolicUtils::StaticCheckEq(row_stride, y.axis_size[inner_pos]) == af::TriBool::kTrue;
  if (compact) {
    return af::SUCCESS;
  }
  // padded 布局要求最内轴单位步长，否则 GatherRows 的逐行连续写与 ZeroGatherPadding 布局不成立。
  GE_ASSERT_TRUE(
      af::SymbolicUtils::StaticCheckEq(y.vectorized_strides[axis_num - 1UL], af::sym::kSymbolOne) == af::TriBool::kTrue,
      "GatherApiCall padded layout requires unit-stride inner axis, inner stride(%s).",
      y.vectorized_strides[axis_num - 1UL].Str().get());
  GE_CHK_STATUS_RET(CheckUniformRowStrides(y, row_stride),
                    "GatherApiCall failed to check uniform-row layout of output tensor[%s].", y.name.c_str());
  // padded：向量化长度按逻辑元素数（行数 × inner）传参，行间 padding 由 inner/row_stride 承载。
  // 行数 = 除最内轴外全部视图轴 size 之积。
  const auto inner_size = tpipe.tiler.Size(y.axis_size[inner_pos]);
  std::string rows_size;
  for (size_t j = 0UL; j + 1UL < axis_num; ++j) {
    const auto row_axis_size = tpipe.tiler.Size(y.axis_size[y.vectorized_axis_pos[j]]);
    GE_CHK_BOOL_RET_STATUS(!row_axis_size.empty(), af::FAILED,
                           "GatherApiCall failed to resolve row axis size of output tensor[%s].", y.name.c_str());
    rows_size += (rows_size.empty() ? "" : " * ") + row_axis_size;
  }
  layout.row_stride = tpipe.tiler.Size(row_stride);
  GE_CHK_BOOL_RET_STATUS(!inner_size.empty() && !rows_size.empty() && !layout.row_stride.empty(), af::FAILED,
                         "GatherApiCall failed to resolve padded layout sizes of output tensor[%s].", y.name.c_str());
  layout.vectorized_axis_size = "(" + rows_size + " * " + inner_size + ")";
  layout.inner_axis_size = inner_size;
  return af::SUCCESS;
}

void AppendPaddedArgs(std::stringstream &ss, const GatherCallLayout &layout) {
  if (!layout.inner_axis_size.empty()) {
    ss << ", " << layout.inner_axis_size << ", " << layout.row_stride;
  }
}

void GenerateLastAxisGather(const std::string &api_name, const TPipe &tpipe,
                            const std::vector<ascir::AxisId> &current_axis, const Tensor &x1, const Tensor &x2,
                            const Tensor &y, const std::string &dst_offset, const std::string &x2_offset, int64_t id,
                            const GatherCallLayout &layout, std::stringstream &ss) {
  if (x1.axis_size.size() == 1) {
    ss << api_name << "(" << y << ", " << x1 << ", " << x2 << "[" << dst_offset << "], "
       << tpipe.tiler.Size(x1.axis_size[0], true) << ", " << layout.vectorized_axis_size << ", " << tpipe.tmp_buf << "_"
       << std::to_string(id);
    AppendPaddedArgs(ss, layout);
    ss << ");" << std::endl;
    return;
  }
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
  std::string param_last_axis_size = tpipe.tiler.Size(x1.axis_size[x1.axis_size.size() - 1], true);
  std::string x1_offset = first_merge_axis + " * " + param_last_axis_size;
  ss << api_name << "(" << y << ", " << x1 << "[" << x1_offset << "], " << x2 << "[" << x2_offset << "], "
     << param_last_axis_size << ", " << layout.vectorized_axis_size << ", " << tpipe.tmp_buf << "_"
     << std::to_string(id);
  AppendPaddedArgs(ss, layout);
  ss << ");" << std::endl;
}
}  // namespace

Status GatherApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                               const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                               std::string &result) const {
  std::stringstream ss;
  const auto &x1 = inputs[0].get();  // param_gm
  const auto &x2 = inputs[1].get();  // indices_gm
  const auto &y = outputs[0].get();  // dst_ub
  (void)RegisterBasicDumpParam(this->api_name_, inputs, outputs);
  DataCopyParams param_x1;
  DataCopyParams param_x2;
  DataCopyParams param;

  // 获取tmp_buf复用TBuf的id
  int64_t life_time_axis_id = -1L;
  int64_t id = -1L;
  auto it = this->tmp_buf_id.find(life_time_axis_id);
  if (it != this->tmp_buf_id.end()) {
    id = it->second;
  }

  std::string x1_offset = tpipe.tiler.Offset(current_axis, x1.axis, x1.axis_strides);
  std::string dst_offset = tpipe.tiler.Offset(current_axis, y.axis, y.axis_strides);
  size_t pos = dst_offset.rfind('+');
  std::string x2_offset = (pos != std::string::npos) ? dst_offset.substr(pos + 1) : dst_offset;
  x2_offset.erase(0, x2_offset.find_first_not_of(" "));
  if (this->axis + 1 > static_cast<int64_t>(x1.axis_size.size())) {
    GELOGE(af::FAILED, "gather axis(%lld) is larger than x1 axis size(%zu)", static_cast<long long>(this->axis),
           x1.axis_size.size());
    return af::FAILED;
  }
  if (this->axis + 1 != static_cast<int64_t>(x1.axis_size.size())) {
    ss << GenerateNonLastAxisGather(current_axis, inputs, outputs, this->axis, tpipe);
  } else {
    GE_ASSERT_TRUE(id != -1L, "GatherApiCall cannot find tmp buffer id to use.");
    GatherCallLayout layout;
    GE_CHK_STATUS_RET(GetGatherCallLayout(y, tpipe, layout),
                      "GatherApiCall[%s] failed to resolve gather call layout of output tensor[%s].",
                      this->node_name.c_str(), y.name.c_str());
    GenerateLastAxisGather(this->api_name_, tpipe, current_axis, x1, x2, y, dst_offset, x2_offset, id, layout, ss);
  }
  result = ss.str();
  return af::SUCCESS;
}

Status GatherApiCall::ParseAttr(const ascir::NodeView &node) {
  GE_CHK_GRAPH_STATUS_RET(node->attr.ir_attr->GetAttrValue("axis", this->axis),
                          "Failed to get Gather axis attr, node = %s", node->GetNamePtr());
  GELOGI("name:%s, axis:%lld", node->GetNamePtr(), this->axis);
  return af::SUCCESS;
}

static ApiCallRegister<GatherApiCall> register_gather_api_call("GatherApiCall");

}  // namespace codegen
