/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "specific_params_builder.h"

#include <array>

#include "ascir_node_param/ascir_node_param.h"
#include "ascir_node_param/ascir_param_builder.h"
#include "base/att_const_values.h"
#include "common/checker.h"
#include "arg_reduce_utils.h"
#include "indirect_load/indirect_load_simd_metadata.h"
#include "indirect_load/indirect_load_simt_resource_model.h"

namespace att {
namespace {
void LogIndirectLoadSkOperationCounts(const ascir_param::IndirectLoadCall &call, size_t axis, size_t rank,
                                      int64_t input_bytes) {
  if (call.template_id != ascir::TemplateId::kIndirectLoadSK || call.index.sizes.size() != rank ||
      call.input.strides.size() != rank || !IsValid(call.output_offset)) {
    return;
  }
  const auto one = CreateExpr(1U);
  Expr input_slice = one + (call.input.sizes[axis] - one) * call.input.strides[axis];
  Expr output_slice = call.index.sizes[axis];
  for (size_t dim = axis + 1; dim < rank; ++dim) {
    input_slice = input_slice + (call.index.sizes[dim] - one) * call.input.strides[dim];
    output_slice = output_slice * call.index.sizes[dim];
  }
  const auto rows = af::sym::Ceiling((call.output_offset + call.full_size) / output_slice) -
                    af::sym::Floor(call.output_offset / output_slice);
  const auto copy_bytes = rows * input_slice * CreateExpr(input_bytes);
  GELOGI("[IndirectLoadPerf] SK full_tile_copy_descriptors[%s] full_tile_copy_bytes[%s]", Str(rows).c_str(),
         Str(copy_bytes).c_str());
}

void LogIndirectLoadOperationCounts(const ascir_param::IndirectLoadCall &call) {
  using ascgen_utils::indirect_load::SimdFallback;
  using ascgen_utils::indirect_load::SimtAddressPolicy;
  using ascgen_utils::indirect_load::SimtOffsetWidth;
  const size_t axis = static_cast<size_t>(call.axis);
  const size_t rank = call.input.sizes.size();
  const auto input_bytes = af::GetSizeByDataType(call.input_dtype);
  if (input_bytes <= 0) {
    return;
  }
  if (call.size_kind == ascir_param::IndirectLoadCall::SizeKind::kGroupedElements ||
      call.size_kind == ascir_param::IndirectLoadCall::SizeKind::kUnknown || !IsValid(call.full_size) || axis >= rank) {
    return;
  }
  if (call.template_id == ascir::TemplateId::kIndirectLoadSK) {
    LogIndirectLoadSkOperationCounts(call, axis, rank, input_bytes);
  } else if (call.template_id == ascir::TemplateId::kIndirectLoadSimd && axis + 1 == rank && !call.simd.try_embedding &&
             call.simd.fallback != SimdFallback::kStrided) {
    if (input_bytes > 0) {
      const auto lanes = arch_param::kV2ArchHardwareConfig.vector_len_size / input_bytes;
      const auto repeats = af::sym::Ceiling(call.full_size / CreateExpr(lanes));
      GELOGI("[IndirectLoadPerf] SIMD direct full_tile_repeats[%s]", Str(repeats).c_str());
    }
  } else if (call.template_id == ascir::TemplateId::kIndirectLoadSimt && !call.uses_dual_offset &&
             call.simt.policy != SimtAddressPolicy::kEmbedding) {
    const auto thread_cap = call.max_thread_tier != 0U
                                ? call.max_thread_tier
                                : (call.simt.offset_width == SimtOffsetWidth::kUint32 ? 2048U : 1024U);
    const auto batches = af::sym::Ceiling(call.full_size / CreateExpr(thread_cap));
    GELOGI("[IndirectLoadPerf] SIMT full_tile_thread_batches[%s]", Str(batches).c_str());
  }
}

// This diagnostic lets calibration compare ATT's symbolic operands with the generated device call.
void LogIndirectLoadWork(const NodeInfo &node) {
  if (!IsLogEnable(GE_MODULE_NAME, DLOG_INFO)) {
    return;
  }
  using Mode = ascir_param::CacheExecutionMode;
  const auto &params = node.indirect_load_node_params;
  for (const auto &call : params.calls) {
    auto full_tile_calls = CreateExpr(1U);
    for (const auto &loop : call.execution.loops) {
      full_tile_calls = full_tile_calls * loop.extent;
    }
    GELOGI(
        "[IndirectLoadPerf] node[%s] template[%d] stage[%u] guard[%d] size_kind[%d] full_size[%s] "
        "unguarded_full_tile_calls[%s] simd_fallback[%ld] simt_policy[%ld] offset_width[%ld] "
        "offset_guard[%d] prepass[%d] writes_ub[%d] fused_members[%zu] gm_stores[%u] pointwise[%u] "
        "implementation[%ld] neg_index[%d] tile_group_elements[%ld]",
        node.name.c_str(), static_cast<int>(call.template_id), call.execution.stage,
        static_cast<int>(call.execution.mode), static_cast<int>(call.size_kind), Str(call.full_size).c_str(),
        call.execution.mode == Mode::kUnknown ? "unknown" : Str(full_tile_calls).c_str(),
        static_cast<long>(call.simd.fallback), static_cast<long>(call.simt.policy),
        static_cast<long>(call.simt.offset_width), call.uses_dual_offset, call.has_index_prepass, call.writes_ub,
        call.fused_members.size(), call.simt_gm_store_count, call.simt_pointwise_chain_count,
        static_cast<long>(call.implementation), call.negative_index_support,
        static_cast<long>(call.tile_group_elements));
    LogIndirectLoadOperationCounts(call);
  }
  if (!params.owner.empty()) {
    GELOGI("[IndirectLoadPerf] node[%s] called by [%s]", node.name.c_str(), params.owner.c_str());
  }
}

af::Status FillReduceParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *reduce = ascir_param::GetSpecificParams<ascir_param::ReduceNodeParams>(params);
  GE_ASSERT_NOTNULL(reduce, "Reduce specific params are null, node[%s].", node_info.name.c_str());
  node_info.reduce_specific_params = *reduce;
  return af::SUCCESS;
}

af::Status FillVectorFuncParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *vector_func_params = ascir_param::GetSpecificParams<ascir_param::VectorFuncNodeParams>(params);
  GE_ASSERT_NOTNULL(vector_func_params, "VectorFunc specific params are null, node[%s].", node_info.name.c_str());
  node_info.vector_func_params = *vector_func_params;
  return af::SUCCESS;
}

af::Status FillCastParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *cast_params = ascir_param::GetSpecificParams<ascir_param::CastNodeParams>(params);
  GE_ASSERT_NOTNULL(cast_params, "Cast specific params are null, node[%s].", node_info.name.c_str());
  node_info.cast_node_params = *cast_params;
  return af::SUCCESS;
}

af::Status FillBroadcastParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *broadcast_params = ascir_param::GetSpecificParams<ascir_param::BroadcastNodeParams>(params);
  GE_ASSERT_NOTNULL(broadcast_params, "Broadcast specific params is null, node[%s].", node_info.name.c_str());
  node_info.broadcast_node_params = *broadcast_params;
  return af::SUCCESS;
}

af::Status FillCompareParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *compare_params = ascir_param::GetSpecificParams<ascir_param::CompareNodeParams>(params);
  GE_ASSERT_NOTNULL(compare_params, "Compare specific params are null, node[%s].", node_info.name.c_str());
  node_info.compare_node_params = *compare_params;
  return af::SUCCESS;
}

af::Status FillWhereParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *where_params = ascir_param::GetSpecificParams<ascir_param::WhereNodeParams>(params);
  GE_ASSERT_NOTNULL(where_params, "Where specific params are null, node[%s].", node_info.name.c_str());
  node_info.where_node_params = *where_params;
  return af::SUCCESS;
}

af::Status FillUnaryBitWidthChangeParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *unary_params = ascir_param::GetSpecificParams<ascir_param::UnaryBitWidthChangeNodeParams>(params);
  GE_ASSERT_NOTNULL(unary_params, "Unary bitwidth change specific params are null, node[%s].", node_info.name.c_str());
  node_info.unary_bitwidth_change_node_params = *unary_params;
  return af::SUCCESS;
}

af::Status FillTransposeParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *transpose_params = ascir_param::GetSpecificParams<ascir_param::TransposeNodeParams>(params);
  GE_ASSERT_NOTNULL(transpose_params, "Transpose specific params are null, node[%s].", node_info.name.c_str());
  node_info.transpose_node_params = *transpose_params;
  return af::SUCCESS;
}

af::Status FillArgReduceParams(const ascir_param::AscirNodeParams &params, NodeInfo &node_info) {
  const auto *argmax = ascir_param::GetSpecificParams<ascir_param::ArgReduceNodeParams>(params);
  GE_ASSERT_NOTNULL(argmax, "Arg-reduce specific params are null, node[%s].", node_info.name.c_str());
  node_info.argmax_node_params = *argmax;
  return af::SUCCESS;
}

bool IsVectorFuncNodeType(const std::string &node_type) {
  return node_type == kVectorFunc;
}

bool IsCastNodeType(const std::string &node_type) {
  return node_type == kCast || node_type == kCeil2Int;
}

bool IsBroadcastNodeType(const std::string &node_type) {
  return node_type == kBroadcast;
}

bool IsCompareNodeType(const std::string &node_type) {
  return node_type == kGe || node_type == kEq || node_type == kNe || node_type == kGt || node_type == kLe ||
         node_type == kLt;
}

bool IsWhereNodeType(const std::string &node_type) {
  return node_type == kWhere || node_type == kSelect;
}

bool IsUnaryBitWidthChangeNodeType(const std::string &node_type) {
  return node_type == kIsnan || node_type == kIsFinite || node_type == kIsInf;
}

bool IsTransposeNodeType(const std::string &node_type) {
  return node_type == kTranspose;
}

using FillParamsFunc = af::Status (*)(const ascir_param::AscirNodeParams &params, NodeInfo &node_info);

struct SpecificParamsFiller {
  bool (*matches)(const std::string &node_type);
  FillParamsFunc fill;
};

constexpr std::array<SpecificParamsFiller, 10U> kSpecificParamsFillers = {{
    {[](const std::string &type) { return type == kGather; },
     [](const ascir_param::AscirNodeParams &params, NodeInfo &info) {
       const auto *gather = ascir_param::GetSpecificParams<ascir_param::GatherNodeParams>(params);
       if (gather != nullptr) {
         info.gather_node_params = *gather;
       }
       return af::SUCCESS;
     }},
    {ascgen_utils::IsArgReduceType, FillArgReduceParams},
    {ascir_param::IsReduceParamSupported, FillReduceParams},
    {IsVectorFuncNodeType, FillVectorFuncParams},
    {IsCastNodeType, FillCastParams},
    {IsBroadcastNodeType, FillBroadcastParams},
    {IsCompareNodeType, FillCompareParams},
    {IsWhereNodeType, FillWhereParams},
    {IsUnaryBitWidthChangeNodeType, FillUnaryBitWidthChangeParams},
    {IsTransposeNodeType, FillTransposeParams},
}};

}  // namespace

af::Status FillSpecificParams(const af::AscNodePtr &ge_node, NodeInfo &node_info) {
  if (node_info.node_type == kIndirectLoad) {
    if (const auto indirect_load = ascir_param::GetIndirectLoadNodeParams(ge_node); indirect_load != nullptr) {
      node_info.indirect_load_node_params = *indirect_load;
      LogIndirectLoadWork(node_info);
    }
  }
  const auto params = ascir_param::GetAscirNodeParams(ge_node);
  if (params == nullptr) {
    return af::SUCCESS;
  }
  node_info.cache_executions = params->cache_executions;
  if (params->status == ascir_param::ParamBuildStatus::kSkipped) {
    return af::SUCCESS;
  }
  GE_ASSERT_TRUE(params->status == ascir_param::ParamBuildStatus::kBuilt, "Build ascir node params failed, node[%s].",
                 node_info.name.c_str());
  for (const auto &filler : kSpecificParamsFillers) {
    if (filler.matches(node_info.node_type)) {
      return filler.fill(*params, node_info);
    }
  }
  return af::SUCCESS;
}
}  // namespace att
