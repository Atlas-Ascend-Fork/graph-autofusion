/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "rand_seed_offset_api_call.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <set>
#include <sstream>

#include "graph/symbolizer/symbolic_utils.h"

#include "api_call/utils/api_call_factory.h"
#include "ascir_ops.h"
#include "codegen/expression_convert_struct.h"
#include "common/checker.h"
#include "common/ge_common/debug/log.h"
#include "common/rand_offset_attrs.h"
#include "common_utils.h"
#include "optimize/static_ub_template_filter.h"

namespace codegen {
using namespace std;
using namespace af::ops;
using namespace af::ascir_op;

namespace {
bool IsScalarSeed(const Tensor &tensor) {
  int64_t seed_size = 0;
  return (tensor.is_ub_scalar && tensor.need_gen_get_value_of_ub_scalar) ||
         (tensor.is_constant && tensor.GetTensorSize().GetConstValue(seed_size) && seed_size == 1);
}

Status GenRandSeedParam(const Tensor &tensor, const TPipe &tpipe, const vector<ascir::AxisId> &current_axis,
                        string &param) {
  const bool is_scalar_scene = IsScalarSeed(tensor);
  if (is_scalar_scene) {
    param = tensor.need_gen_get_value_of_ub_scalar ? "(int64_t)" + tensor.ub_scalar_name : tensor.Str();
    return af::SUCCESS;
  }
  param = tensor.Str() + "[" + tpipe.tiler.TensorVectorizedOffset(current_axis, tensor) + "]";
  return af::SUCCESS;
}

bool UsesLegacySimt(const string &op_type, const ge::DataType output_dtype) {
  if (op_type == "Randn") {
    return output_dtype != ge::DT_UINT32 && output_dtype != ge::DT_INT32;
  }
  return output_dtype == ge::DT_FLOAT16 || output_dtype == ge::DT_BF16;
}

const char *ChooseSemanticFeature(const bool is_dense_rand, const bool is_dense_row_rand, const bool is_vector_rand) {
  // Dense and dense-row emit a fixed vector API family; the device-side dense-row parameter fallback is an
  // internal safety path of that API, not a codegen choice between SIMD and SIMT APIs. The non-dense scalar-seed
  // path picks vectorized or SIMT execution at runtime from tile size and UB alignment, so it stays Adaptive.
  if (is_dense_rand || is_dense_row_rand) {
    return ascgen_utils::template_semantic::kSimd;
  }
  return is_vector_rand ? ascgen_utils::template_semantic::kAdaptive : ascgen_utils::template_semantic::kSimt;
}

bool IsPerTileSizeSupported(const Tensor &output, const std::string &node_name) {
  // This is the tensor extent known at codegen time, not the scheduled tile: the scheduled tile comes from
  // tiling and the static UB filter already drops tiling cases that do not fit UB. Now that the device dense
  // path segments tiles on RAND_PHILOX_SEGMENT_SIZE, the Philox uint16 count on a single call is no longer a
  // bound on this extent, so the only requirements are a non-empty output and a resolvable UB size.
  int64_t tensor_size = 0;
  if (output.GetTensorSize().GetConstValue(tensor_size) && tensor_size <= 0) {
    GELOGI("[RandSeedOffsetDense] node[%s] reject empty tensor size[%ld], actual_size[%s].", node_name.c_str(),
           tensor_size, output.actual_size.Str().c_str());
    return false;
  }

  const auto ub_limit = optimize::GetUbLimit();
  if (!ub_limit.has_ub_limit || ub_limit.ub_size <= 0) {
    // Without a UB bound the platform is unknown and the tiling contract cannot be relied on.
    GELOGI("[RandSeedOffsetDense] node[%s] reject tensor size[%s]: unavailable UB size.", node_name.c_str(),
           af::SymbolicUtils::ToString(output.GetTensorSize()).c_str());
    return false;
  }

  GELOGI("[RandSeedOffsetDense] node[%s] accept tensor size[%s], UB size[%ld], actual_size[%s].", node_name.c_str(),
         af::SymbolicUtils::ToString(output.GetTensorSize()).c_str(), ub_limit.ub_size,
         output.actual_size.Str().c_str());
  return true;
}

bool IsDenseRandDtypeSupported(const ge::DataType output_dtype, const std::string &node_name) {
  if (output_dtype == ge::DT_FLOAT || output_dtype == ge::DT_UINT32 || output_dtype == ge::DT_INT32 ||
      output_dtype == ge::DT_FLOAT16 || output_dtype == ge::DT_BF16) {
    return true;
  }
  GELOGI("[RandSeedOffsetDense] node[%s] reject dtype[%d].", node_name.c_str(), static_cast<int32_t>(output_dtype));
  return false;
}

bool IsContiguousArange(const af::AscNodePtr &offset_node, const std::string &node_name) {
  const string offset_type = offset_node->GetType();
  if (offset_type != "VectorFunc" && offset_type != "Arange") {
    GELOGI("[RandSeedOffsetDense] node[%s] reject offset type[%s].", node_name.c_str(), offset_type.c_str());
    return false;
  }
  if (offset_type != "Arange") {
    GELOGI("[RandSeedOffsetDense] node[%s] reject VectorFunc offset: only Arange(base=0, step=1) proves start+i.",
           node_name.c_str());
    return false;
  }

  af::Expression base;
  af::Expression step;
  if (offset_node->attr.ir_attr == nullptr ||
      offset_node->attr.ir_attr->GetAttrValue("step", step) != af::GRAPH_SUCCESS) {
    GELOGE(af::FAILED, "[RandSeedOffsetDense] node[%s] failed to get Arange step attr.", node_name.c_str());
    return false;
  }
  if (offset_node->attr.ir_attr->GetAttrValue("base", base) != af::GRAPH_SUCCESS) {
    GELOGE(af::FAILED, "[RandSeedOffsetDense] node[%s] failed to get Arange base attr.", node_name.c_str());
    return false;
  }
  if (af::SymbolicUtils::StaticCheckEq(step, af::sym::kSymbolOne) != af::TriBool::kTrue ||
      af::SymbolicUtils::StaticCheckEq(base, af::sym::kSymbolZero) != af::TriBool::kTrue) {
    GELOGI("[RandSeedOffsetDense] node[%s] reject non-contiguous Arange base[%s] step[%s].", node_name.c_str(),
           af::SymbolicUtils::ToString(base).c_str(), af::SymbolicUtils::ToString(step).c_str());
    return false;
  }
  return true;
}

bool IsUnitVectorizedStride(const Tensor &offset, const std::string &node_name) {
  const af::Expression unit_stride = af::sym::kSymbolOne;
  const af::Expression &offset_stride =
      offset.vectorized_strides.empty() ? unit_stride : offset.vectorized_strides.back();
  if (af::SymbolicUtils::StaticCheckEq(offset_stride, af::sym::kSymbolOne) == af::TriBool::kTrue) {
    return true;
  }
  GELOGI("[RandSeedOffsetDense] node[%s] reject vectorized stride[%s].", node_name.c_str(),
         af::SymbolicUtils::ToString(offset_stride).c_str());
  return false;
}

std::optional<int64_t> GetDenseRandOffsetSize(const ascir::NodeView &node, const ge::DataType output_dtype,
                                              const Tensor &offset, const Tensor &output) {
  const string node_name = node->GetNamePtr();
  if (!IsDenseRandDtypeSupported(output_dtype, node_name)) {
    return std::nullopt;
  }

  const auto offset_node = std::dynamic_pointer_cast<af::AscNode>(node->GetInDataNodes().at(1));
  GE_ASSERT_NOTNULL(offset_node);
  if (!IsContiguousArange(offset_node, node_name) || !IsUnitVectorizedStride(offset, node_name)) {
    return std::nullopt;
  }
  int64_t output_size = 0;
  (void)output.GetTensorSize().GetConstValue(output_size);
  if (!IsPerTileSizeSupported(output, node_name)) {
    return std::nullopt;
  }
  GELOGI("[RandSeedOffsetDense] node[%s] accept size[%ld].", node_name.c_str(), output_size);
  return output_size;
}

// The single source of truth for "does this Rand/Randn node take the seeded dense path".
// Both the Arange producer (deciding whether it may materialize only the first offset element) and the
// Rand/Randn consumer (deciding which device API to emit) must call this, so the two decisions can never
// diverge into "producer truncated the offset while the consumer fell back to per-element SIMT read".
bool IsSeededDenseRand(const ascir::NodeView &rand_node, const TPipe &tpipe, const Tensor &offset) {
  if (rand_node == nullptr || (rand_node->GetType() != "Rand" && rand_node->GetType() != "Randn")) {
    return false;
  }
  if (rand_node->GetInDataNodes().size() != 2UL || rand_node->inputs().size() != 2UL ||
      rand_node->inputs()[0] == nullptr || rand_node->outputs().empty()) {
    return false;
  }
  if (rand_node->inputs()[1] == nullptr) {
    return false;
  }
  const auto offset_id = rand_node->inputs()[1]->attr.mem.tensor_id;
  // The caller and the consumer must look at the same offset tensor; a mismatched view would let the
  // producer truncate one layout while the consumer reads another.
  if (offset.id != offset_id) {
    GELOGI("[RandSeedOffsetDense] node[%s] reject offset tensor id[%ld] mismatching input id[%ld].",
           rand_node->GetNamePtr(), static_cast<long>(offset.id), static_cast<long>(offset_id));
    return false;
  }
  const auto seed_id = rand_node->inputs()[0]->attr.mem.tensor_id;
  const auto output_id = rand_node->outputs()[0]->attr.mem.tensor_id;
  if (!tpipe.HasTensor(seed_id) || !tpipe.HasTensor(output_id)) {
    return false;
  }
  const auto seed = tpipe.GetTensor(seed_id);
  const auto output = tpipe.GetTensor(output_id);
  if (seed == nullptr || output == nullptr || !IsScalarSeed(*seed)) {
    return false;
  }
  return GetDenseRandOffsetSize(rand_node, output->dtype, offset, *output).has_value();
}

bool IsRowDenseSupportedDtype(const ge::DataType dtype) {
  return dtype == ge::DT_FLOAT || dtype == ge::DT_UINT32 || dtype == ge::DT_INT32;
}

bool IsSymEq(const af::Expression &lhs, const af::Expression &rhs) {
  return af::SymbolicUtils::StaticCheckEq(lhs, rhs) == af::TriBool::kTrue;
}

bool AxisSupportsActualSize(const TPipe &tpipe, const ascir::AxisId axis_id) {
  const auto iter = tpipe.tiler.axis_map.find(axis_id);
  if (iter == tpipe.tiler.axis_map.end()) {
    return false;
  }
  const auto &axis = iter->second;
  const bool is_reduce_block = axis.type == ascir::Axis::Type::kAxisTypeBlockOuter && axis.from.size() > 1U;
  return axis.type == ascir::Axis::Type::kAxisTypeOriginal || axis.type == ascir::Axis::Type::kAxisTypeMerged ||
         is_reduce_block || axis.IsInner();
}

bool AxisCanBeDenseRowBoundary(const Axis &axis) {
  const bool is_reduce_block = axis.type == af::Axis::Type::kAxisTypeBlockOuter && axis.from.size() > 1U;
  return axis.type == af::Axis::Type::kAxisTypeOriginal || axis.type == af::Axis::Type::kAxisTypeMerged ||
         is_reduce_block || axis.IsInner();
}

bool IsContiguousVectorizedLayout(const Tensor &tensor, const std::string &node_name) {
  const auto &axes = tensor.vectorized_axis;
  const auto &strides = tensor.vectorized_strides;
  if (axes.size() < 2U || strides.size() != axes.size() || tensor.axis.size() != tensor.axis_size.size()) {
    return false;
  }
  auto find_axis_size = [&tensor](const ascir::AxisId axis_id, af::Expression &size) {
    const auto iter = std::find(tensor.axis.begin(), tensor.axis.end(), axis_id);
    if (iter == tensor.axis.end()) {
      return false;
    }
    const auto pos = static_cast<size_t>(iter - tensor.axis.begin());
    if (pos >= tensor.axis_size.size()) {
      return false;
    }
    size = tensor.axis_size[pos];
    return true;
  };
  af::Expression inner_size;
  if (!find_axis_size(axes.back(), inner_size) ||
      af::SymbolicUtils::StaticCheckEq(strides.back(), af::sym::kSymbolOne) != af::TriBool::kTrue) {
    GELOGI("[RandSeedOffsetDenseRow] node[%s] reject non-unit inner stride[%s].", node_name.c_str(),
           af::SymbolicUtils::ToString(strides.back()).c_str());
    return false;
  }
  for (size_t i = axes.size() - 1U; i > 0UL; --i) {
    af::Expression axis_size;
    if (!find_axis_size(axes[i], axis_size) ||
        af::SymbolicUtils::StaticCheckEq(strides[i - 1UL], af::sym::Mul(axis_size, strides[i])) != af::TriBool::kTrue) {
      GELOGI("[RandSeedOffsetDenseRow] node[%s] reject non-contiguous vectorized layout at axis[%ld].",
             node_name.c_str(), static_cast<long>(axes[i - 1UL]));
      return false;
    }
  }
  return true;
}

enum class AxisCoverage { kNone, kExact, kDerived };

AxisCoverage GetCurrentAxisCoverage(const Tiler &tiler, const std::vector<ascir::AxisId> &current_axis,
                                    const ascir::AxisId axis_id) {
  // 先判 exact，再判 derived，避免 current_axis 同时含派生轴与本源轴时受遍历顺序影响。
  if (std::find(current_axis.begin(), current_axis.end(), axis_id) != current_axis.end()) {
    return AxisCoverage::kExact;
  }
  for (const auto current : current_axis) {
    if (tiler.axis_map.find(current) != tiler.axis_map.end() && tiler.IsFrom(current, axis_id)) {
      return AxisCoverage::kDerived;
    }
  }
  return AxisCoverage::kNone;
}

// 把调度后的向量化轴映射回原始轴，要求唯一命中，否则 row-dense 语义不可靠。
af::AxisId ResolveRowDenseOriginAxis(const Tiler &tiler, const std::vector<af::AxisId> &row_axes,
                                     const ascir::AxisId vectorized_axis) {
  af::AxisId resolved = af::kIdNone;
  for (const auto &origin : row_axes) {
    if (origin == vectorized_axis || tiler.IsFrom(vectorized_axis, origin)) {
      if (resolved != af::kIdNone) {
        return af::kIdNone;
      }
      resolved = origin;
    }
  }
  return resolved;
}

bool GetRowDenseCoeff(const std::vector<af::AxisId> &row_axes, const std::vector<int64_t> &row_coeffs,
                      const af::AxisId origin, uint32_t &coeff) {
  const auto iter = std::find(row_axes.begin(), row_axes.end(), origin);
  if (iter == row_axes.end()) {
    return false;
  }
  const int64_t raw = row_coeffs[static_cast<size_t>(iter - row_axes.begin())];
  if (raw < 0 || static_cast<uint64_t>(raw) > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  coeff = static_cast<uint32_t>(raw);
  return true;
}

bool HasSameVectorizedLayout(const Tensor &lhs, const Tensor &rhs) {
  if (lhs.vectorized_axis != rhs.vectorized_axis || lhs.axis != rhs.axis ||
      lhs.axis_size.size() != rhs.axis_size.size() || lhs.vectorized_strides.size() != rhs.vectorized_strides.size() ||
      lhs.vectorized_axis.size() != rhs.vectorized_axis.size()) {
    return false;
  }
  for (size_t i = 0UL; i < lhs.vectorized_strides.size(); ++i) {
    if (!IsSymEq(lhs.vectorized_strides[i], rhs.vectorized_strides[i])) {
      return false;
    }
  }
  for (size_t i = 0UL; i < lhs.axis_size.size(); ++i) {
    if (!IsSymEq(lhs.axis_size[i], rhs.axis_size[i])) {
      return false;
    }
  }
  return true;
}

bool ValidateDenseRowRandInputs(const TPipe &tpipe, const ascir::NodeView &node, const Tensor &seed,
                                const Tensor &offset, const Tensor &y) {
  if (node == nullptr || node->GetType() != "Rand" || !IsRowDenseSupportedDtype(y.dtype) ||
      offset.dtype != ge::DT_INT32 || !IsScalarSeed(seed) || node->inputs().size() != 2UL ||
      node->outputs().size() != 1U || node->inputs()[0] == nullptr || node->inputs()[1] == nullptr) {
    return false;
  }
  const auto seed_id = node->inputs()[0]->attr.mem.tensor_id;
  const auto offset_id = node->inputs()[1]->attr.mem.tensor_id;
  const auto output_id = node->outputs()[0]->attr.mem.tensor_id;
  if (seed.id != seed_id || offset.id != offset_id || y.id != output_id || !tpipe.HasTensor(seed_id) ||
      !tpipe.HasTensor(offset_id) || !tpipe.HasTensor(output_id)) {
    return false;
  }
  return true;
}

bool BuildDenseRowOriginMapping(const TPipe &tpipe, const std::vector<af::AxisId> &row_axes, const Tensor &y,
                                std::vector<af::AxisId> &origins) {
  const auto &vectorized_axis = y.vectorized_axis;
  origins.clear();
  origins.reserve(vectorized_axis.size());
  std::set<af::AxisId> mapped_origins;
  for (const auto vec_axis : vectorized_axis) {
    const af::AxisId origin = ResolveRowDenseOriginAxis(tpipe.tiler, row_axes, vec_axis);
    if (origin == af::kIdNone || !mapped_origins.insert(origin).second ||
        tpipe.tiler.axis_map.find(vec_axis) == tpipe.tiler.axis_map.end()) {
      return false;
    }
    origins.push_back(origin);
  }
  return true;
}

bool BuildDenseRowBoundaryMeta(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                               const std::vector<af::AxisId> &row_axes, const std::vector<int64_t> &row_coeffs,
                               const std::vector<af::AxisId> &origins, const Tensor &y, DenseRowRandMeta &meta) {
  const auto &vectorized_axis = y.vectorized_axis;
  const size_t col_pos = vectorized_axis.size() - 1U;
  const size_t row_pos = vectorized_axis.size() - 2U;
  const af::AxisId col_origin = origins[col_pos];
  const af::AxisId row_origin = origins[row_pos];
  const auto &col_axis = tpipe.tiler.axis_map.at(vectorized_axis[col_pos]);
  const auto &row_axis = tpipe.tiler.axis_map.at(vectorized_axis[row_pos]);
  if (!AxisCanBeDenseRowBoundary(col_axis) || !AxisCanBeDenseRowBoundary(row_axis) ||
      GetCurrentAxisCoverage(tpipe.tiler, current_axis, col_axis.id) != AxisCoverage::kNone ||
      GetCurrentAxisCoverage(tpipe.tiler, current_axis, row_axis.id) != AxisCoverage::kNone) {
    return false;
  }
  uint32_t col_coeff = 0;
  uint32_t row_coeff = 0;
  if (!GetRowDenseCoeff(row_axes, row_coeffs, col_origin, col_coeff) || col_coeff != 1U ||
      !GetRowDenseCoeff(row_axes, row_coeffs, row_origin, row_coeff) || row_coeff == 0U || row_coeff % 4U != 0U) {
    return false;
  }
  int64_t col_size = 0;
  if (col_axis.size.IsConstExpr() && col_axis.size.GetConstValue(col_size) && col_size > 0 &&
      static_cast<uint64_t>(row_coeff) < static_cast<uint64_t>(col_size)) {
    return false;
  }
  meta.row_len_expr = col_axis.actual_size.Str();
  meta.row_count_expr = row_axis.actual_size.Str();
  meta.row_stride = row_coeff;
  return true;
}

bool BuildDenseRowGroupSteps(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis, const Tensor &y,
                             DenseRowRandMeta &meta) {
  const auto &vectorized_axis = y.vectorized_axis;
  meta.group_steps.clear();
  for (size_t i = 0UL; i + 2UL < vectorized_axis.size(); ++i) {
    const af::AxisId group_vectorized = vectorized_axis[i];
    const auto &group_axis = tpipe.tiler.axis_map.at(group_vectorized);
    if (!AxisSupportsActualSize(tpipe, group_axis.id)) {
      return false;
    }
    const auto coverage = GetCurrentAxisCoverage(tpipe.tiler, current_axis, group_axis.id);
    if (coverage == AxisCoverage::kDerived) {
      return false;
    }
    if (coverage == AxisCoverage::kExact) {
      continue;
    }
    DenseRowRandMeta::GroupStep step;
    step.size_expr = group_axis.actual_size.Str();
    step.stride_expr = tpipe.tiler.Size(y.vectorized_strides[i]);
    meta.group_steps.push_back(std::move(step));
  }
  return true;
}

bool BuildDenseRowRandMeta(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                           const ascir::NodeView &node, const Tensor &seed, const Tensor &offset, const Tensor &y,
                           DenseRowRandMeta &meta) {
  if (!ValidateDenseRowRandInputs(tpipe, node, seed, offset, y) || !IsPerTileSizeSupported(y, node->GetNamePtr())) {
    return false;
  }
  const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
  std::vector<af::AxisId> row_axes;
  std::vector<int64_t> row_coeffs;
  if (asc_node == nullptr || !af::GetRandOffsetDenseRowAttrs(*asc_node, row_axes, row_coeffs) || row_axes.size() < 2U) {
    return false;
  }
  if (!IsContiguousVectorizedLayout(y, node->GetNamePtr()) || !HasSameVectorizedLayout(y, offset)) {
    return false;
  }
  std::vector<af::AxisId> origins;
  if (!BuildDenseRowOriginMapping(tpipe, row_axes, y, origins) ||
      !BuildDenseRowBoundaryMeta(tpipe, current_axis, row_axes, row_coeffs, origins, y, meta)) {
    return false;
  }
  return BuildDenseRowGroupSteps(tpipe, current_axis, y, meta);
}

}  // namespace

bool IsDenseRandOffsetProducer(const ascir::NodeView &arange_node, const TPipe &tpipe, const Tensor &offset) {
  bool has_offset_consumer = false;
  for (const auto &out_anchor : arange_node->GetAllOutDataAnchors()) {
    if (out_anchor == nullptr) {
      continue;
    }
    for (const auto &in_anchor : out_anchor->GetPeerInDataAnchors()) {
      if (in_anchor == nullptr) {
        continue;
      }
      const auto rand_node = std::dynamic_pointer_cast<af::AscNode>(in_anchor->GetOwnerNode());
      // offset 以外的任意消费者都需要完整序列, 不能截断。
      if (in_anchor->GetIdx() != 1 || rand_node == nullptr ||
          (rand_node->GetType() != "Rand" && rand_node->GetType() != "Randn")) {
        return false;
      }
      has_offset_consumer = true;
      // Reuse the consumer's own dense decision; truncating the offset is only safe when every
      // consumer takes the dense path, since the dense device API reads only offset.GetValue(0).
      if (!IsSeededDenseRand(rand_node, tpipe, offset)) {
        return false;
      }
    }
  }
  return has_offset_consumer;
}

Status RandSeedOffsetApiCall::GenerateLegacyRandApiCall(const TPipe &tpipe,
                                                        const std::vector<ascir::AxisId> &current_axis,
                                                        const Tensor &output, std::stringstream &ss) const {
  const std::string legacy_api_name = type == "Randn" ? "Randn" : "Rand";
  if (UsesLegacySimt(type, output.dtype)) {
    GE_ASSERT_SUCCESS(SetSemanticFeature(ascgen_utils::template_semantic::kSimt));
  }
  ss << legacy_api_name << "(" << output << "[" << tpipe.tiler.TensorVectorizedOffset(current_axis, output) << "], "
     << output.actual_size << ");" << std::endl;
  return af::SUCCESS;
}

void RandSeedOffsetApiCall::GenerateSeedOffsetRandApiCall(const std::string &api_name, const bool needs_tmp_buf,
                                                          const std::string &output_param,
                                                          const std::string &seed_param,
                                                          const std::string &offset_param,
                                                          const std::string &tmp_buf_name,
                                                          const std::string &actual_size, std::stringstream &ss) const {
  ss << api_name << "(" << output_param << ", " << seed_param << ", " << offset_param;
  if (needs_tmp_buf) {
    ss << ", " << tmp_buf_name;
  }
  ss << ", " << actual_size << ");" << std::endl;
}

Status RandSeedOffsetApiCall::EmitDenseRowRandCall(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                                   const Tensor &offset, const Tensor &y, const std::string &seed_param,
                                                   const DenseRowRandMeta &meta, std::stringstream &ss) const {
  ss << "RandSeedOffsetDenseRowEnsureVtoS();" << std::endl;
  std::string dst_offset = tpipe.tiler.TensorVectorizedOffset(current_axis, y);
  std::string offset_offset = tpipe.tiler.TensorVectorizedOffset(current_axis, offset);
  std::string indent;
  for (size_t i = 0UL; i < meta.group_steps.size(); ++i) {
    const auto &group = meta.group_steps[i];
    const std::string var = "rand_g" + std::to_string(i);
    ss << indent << "for (int64_t " << var << " = 0; " << var << " < " << group.size_expr << "; ++" << var << ") {"
       << std::endl;
    const std::string term = group.stride_expr == "1" ? var : var + " * " + group.stride_expr;
    dst_offset = dst_offset == "0" ? term : dst_offset + " + " + term;
    offset_offset = offset_offset == "0" ? term : offset_offset + " + " + term;
    indent += "  ";
  }
  ss << indent << "RandSeedOffsetDenseRow(" << y.Str() << "[" << dst_offset << "], " << seed_param << ", "
     << offset.Str() << "[" << offset_offset << "], static_cast<uint32_t>(" << meta.row_len_expr
     << "), static_cast<uint32_t>(" << meta.row_count_expr << "), " << meta.row_stride << "U);" << std::endl;
  for (size_t i = 0UL; i < meta.group_steps.size(); ++i) {
    indent.resize(indent.size() >= 2UL ? indent.size() - 2UL : 0UL);
    ss << indent << "}" << std::endl;
  }
  return af::SUCCESS;
}

Status RandSeedOffsetApiCall::GenerateSeededRandApiCall(const TPipe &tpipe,
                                                        const std::vector<ascir::AxisId> &current_axis,
                                                        const Tensor &seed, const Tensor &offset, const Tensor &y,
                                                        std::stringstream &ss) const {
  constexpr int64_t kTmpBufLifeTime = -1L;
  int64_t tmp_buf_index = -1L;
  const auto tmp_buf_iter = tmp_buf_id.find(kTmpBufLifeTime);
  if (tmp_buf_iter != tmp_buf_id.end()) {
    tmp_buf_index = tmp_buf_iter->second;
  }

  const bool is_dense_rand = IsSeededDenseRand(node, tpipe, offset);
  DenseRowRandMeta dense_row_meta;
  const bool is_dense_row_rand =
      !is_dense_rand && BuildDenseRowRandMeta(tpipe, current_axis, node, seed, offset, y, dense_row_meta);
  // Non-dense Rand with a scalar seed picks between the vectorized seeded path and the per-element SIMT loop at
  // runtime from tile size and UB alignment. 32-bit outputs emit words in place; 16-bit outputs reuse the same
  // word generator plus the dense b16 cast through the scratch buffer. Randn keeps the per-element SIMT math, and
  // tensor seeds stay on SIMT as well.
  const bool is_vector_rand = !is_dense_rand && !is_dense_row_rand && type == "Rand" && IsScalarSeed(seed) &&
                              (y.dtype == ge::DT_FLOAT || y.dtype == ge::DT_UINT32 || y.dtype == ge::DT_INT32 ||
                               y.dtype == ge::DT_FLOAT16 || y.dtype == ge::DT_BF16);
  // 16-bit dense outputs still need a float32 scratch buffer; 32-bit dense outputs compute in place.
  const bool needs_tmp_buf =
      (!is_dense_rand && !is_dense_row_rand) || y.dtype == ge::DT_FLOAT16 || y.dtype == ge::DT_BF16;
  const std::string tmp_buf_name = needs_tmp_buf ? tpipe.tmp_buf.name + "_" + std::to_string(tmp_buf_index) : "";
  if (needs_tmp_buf) {
    GE_ASSERT_TRUE(tmp_buf_iter != tmp_buf_id.end(), "RandSeedOffsetApiCall cannot find tmp buffer id to use.");
  }
  const std::vector<std::reference_wrapper<const Tensor>> inputs = {seed, offset};
  const std::vector<std::reference_wrapper<const Tensor>> outputs = {y};
  (void)RegisterBasicDumpParam(api_name_, inputs, outputs, CombinedExprFactory::SymbolVar(y.actual_size.Str()),
                               tmp_buf_name);
  GE_ASSERT_SUCCESS(SetSemanticFeature(ChooseSemanticFeature(is_dense_rand, is_dense_row_rand, is_vector_rand)));

  string seed_param;
  GE_CHK_STATUS_RET(GenRandSeedParam(seed, tpipe, current_axis, seed_param));
  if (is_dense_row_rand) {
    return EmitDenseRowRandCall(tpipe, current_axis, offset, y, seed_param, dense_row_meta, ss);
  }
  const string api_name = is_dense_rand ? (type == "Randn" ? "RandnSeedOffsetDense" : "RandSeedOffsetDense")
                                        : (type == "Randn" ? "RandnSeedOffset" : "RandSeedOffset");
  const string output_param = y.Str() + "[" + tpipe.tiler.TensorVectorizedOffset(current_axis, y) + "]";
  const string offset_param = offset.Str() + "[" + tpipe.tiler.TensorVectorizedOffset(current_axis, offset) + "]";
  GenerateSeedOffsetRandApiCall(api_name, needs_tmp_buf, output_param, seed_param, offset_param, tmp_buf_name,
                                y.actual_size.Str(), ss);
  return af::SUCCESS;
}

Status RandSeedOffsetApiCall::Generate(const TPipe &tpipe, const std::vector<ascir::AxisId> &current_axis,
                                       const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                                       const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                                       std::string &result) const {
  GE_CHK_BOOL_RET_STATUS(outputs.size() == 1U, af::FAILED,
                         "RandSeedOffsetApiCall expects exactly 1 output, but got %zu outputs", outputs.size());
  const auto &y = outputs[0].get();

  stringstream ss;
  if (inputs.empty()) {
    (void)RegisterBasicDumpParam(api_name_, inputs, outputs);
    GE_CHK_STATUS_RET(GenerateLegacyRandApiCall(tpipe, current_axis, y, ss));
    result = ss.str();
    return af::SUCCESS;
  }

  GE_CHK_BOOL_RET_STATUS(inputs.size() == 2U, af::FAILED,
                         "RandSeedOffsetApiCall expects no inputs or seed/offset inputs, but got %zu inputs",
                         inputs.size());
  GE_CHK_STATUS_RET(GenerateSeededRandApiCall(tpipe, current_axis, inputs[0], inputs[1], y, ss));
  result = ss.str();
  return af::SUCCESS;
}

static ApiCallRegister<RandSeedOffsetApiCall> register_rand_seed_offset_api_call("RandSeedOffsetApiCall");

}  // namespace codegen
