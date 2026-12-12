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

#include <optional>
#include <sstream>

#include "graph/symbolizer/symbolic_utils.h"

#include "api_call/utils/api_call_factory.h"
#include "ascir_ops.h"
#include "codegen/expression_convert_struct.h"
#include "common/checker.h"
#include "common/ge_common/debug/log.h"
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
  // 16-bit dense outputs still need a float32 scratch buffer; 32-bit dense outputs compute in place.
  const bool needs_tmp_buf = !is_dense_rand || y.dtype == ge::DT_FLOAT16 || y.dtype == ge::DT_BF16;
  const std::string tmp_buf_name = needs_tmp_buf ? tpipe.tmp_buf.name + "_" + std::to_string(tmp_buf_index) : "";
  if (needs_tmp_buf) {
    GE_ASSERT_TRUE(tmp_buf_iter != tmp_buf_id.end(), "RandSeedOffsetApiCall cannot find tmp buffer id to use.");
  }
  const std::vector<std::reference_wrapper<const Tensor>> inputs = {seed, offset};
  const std::vector<std::reference_wrapper<const Tensor>> outputs = {y};
  (void)RegisterBasicDumpParam(api_name_, inputs, outputs, CombinedExprFactory::SymbolVar(y.actual_size.Str()),
                               tmp_buf_name);
  GE_ASSERT_SUCCESS(SetSemanticFeature(is_dense_rand ? ascgen_utils::template_semantic::kSimd
                                                     : ascgen_utils::template_semantic::kSimt));

  string seed_param;
  GE_CHK_STATUS_RET(GenRandSeedParam(seed, tpipe, current_axis, seed_param));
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
