/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen_tiling.h"
#include <limits>
#include "codegen_tiling_data.h"
#include "codegen_tiling_utils.h"
#include "codegen_tiling_cube_wrapper.h"

#include <algorithm>
#include <cstring>

#include "acl/acl_rt.h"

#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "common_utils.h"
#include "gen_tiling_impl.h"
#include "common/ge_common/debug/log.h"
#include "graph/ge_context.h"
#include "common/platform_context.h"
#include "graph/utils/type_utils.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace codegen {
using namespace af::ascir_op;
using namespace ascir;
using namespace af::ops;
using namespace ascgen_utils;

namespace {
constexpr int64_t kAscendcOpParaSize = 2 * 1024 * 1024;
constexpr int64_t kCvNRowTileAlignment = 32;
constexpr int64_t kCvNRowTilePadding = kCvNRowTileAlignment - 1;

int64_t GetStaticCvBroadcastN(const ascir::FusedScheduledResult &result) {
  const auto shape = GetCvBroadcastOutputShape(result);
  int64_t width = 0;
  return shape.size() == 2UL && shape[1].GetConstValue(width) && width > 0 ? width : 0;
}

std::string GetFullSocVersionForCubeTiling(const std::string &fallback_soc_version) {
  const char *soc_version = aclrtGetSocName();
  if (soc_version != nullptr && soc_version[0] != '\0') {
    return std::string(soc_version);
  }
  GELOGW("Failed to get full SoC_version for cube tiling, fallback to %s", fallback_soc_version.c_str());
  return fallback_soc_version;
}

std::string GetDeviceIdForCubeTiling() {
  return std::to_string(af::GetContext().DeviceId());
}

std::string TensorShapeToStr(const std::vector<ge::Expression> &shape) {
  std::string result = "{";
  for (size_t i = 0U; i < shape.size(); ++i) {
    const std::string dim = shape[i].Str().get();
    if (i != 0U) {
      result += ", ";
    }
    result += dim.find("Rational") == std::string::npos ? dim : af::SymbolicUtils::AsNumerDenomToString(shape[i]);
  }
  return result + "}";
}

void AppendCvUbFusionStageSizeName(const ascir::FusedScheduledResult &fused_schedule_result, std::stringstream &ss) {
  if (!ascgen_utils::IsCubeUBFusedScheduled(fused_schedule_result) ||
      fused_schedule_result.node_idx_to_scheduled_results.empty() ||
      fused_schedule_result.node_idx_to_scheduled_results[0].empty() ||
      fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.empty() ||
      fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.empty()) {
    return;
  }
  auto graph = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  ss << std::endl;
  ss << "extern \"C\" const char* GetCVUBFusionStageSizeName() {" << std::endl;
  std::string stage_axis_name;
  for (auto axis : graph.GetAllAxis()) {
    if (axis->type == ascir::Axis::Type::kAxisTypeTileInner) {
      stage_axis_name = axis->name;
    }
  }
  if (!stage_axis_name.empty()) {
    ss << "#define STAGE_SIZE_NAME " << stage_axis_name << "_size\n";
    ss << "  return \"" << stage_axis_name << "_size\";\n";
    GELOGD("gen GetCVUBFusionStageSizeName axis name:%s", stage_axis_name.c_str());
  } else {
    ss << "  return \"\";\n";
  }
  ss << "}" << std::endl;
}

void AppendCvUbStageSizeCase(const af::AscGraph &graph, const std::string &field, uint32_t case_id,
                             std::stringstream &ss) {
  std::string full_m;
  af::AxisId batched_n_axis = af::kIdNone;
  for (const auto &node : graph.GetAllNodes()) {
    if (!ascir::GetCvBroadcastBatchAxes(*node).empty()) {
      batched_n_axis = ascir::GetCvBroadcastAxis(*node);
    }
    if (ascir::IsCvMBroadcast(*node)) {
      full_m = ascir::GetCvBroadcastShape(*node)[0].Str().get();
      break;
    }
  }
  std::string stage_size;
  for (const auto &axis : graph.GetAllAxis()) {
    if (axis->type == ascir::Axis::kAxisTypeTileInner &&
        (batched_n_axis == af::kIdNone || ascir::IsCvAxisDerivedFrom(graph, axis->id, batched_n_axis))) {
      stage_size = GenCvStageSizeExpr(axis->size, field);
    }
  }
  ss << "    case " << case_id << "U: return ";
  if (stage_size.empty()) {
    ss << "0U;\n";
  } else if (!full_m.empty()) {
    ss << "([](uint64_t elements) { return elements <= UINT32_MAX ? static_cast<uint32_t>(elements) : 0U; })("
       << "static_cast<uint64_t>(" << full_m << ") * " << stage_size << ");\n";
  } else {
    ss << stage_size << ";\n";
  }
}

void AppendCvUbGroupStageSizeCases(const ascir::ScheduleGroup &group, const std::string &field, uint32_t &case_id,
                                   std::stringstream &ss) {
  for (const auto &graph : group.impl_graphs) {
    if (ascgen_utils::IsCubeType(graph)) {
      continue;
    }
    AppendCvUbStageSizeCase(graph, field, case_id++, ss);
  }
}

}  // namespace

void TilingLib::AppendCvUbStageSizeSelection(const ascir::FusedScheduledResult &fused_schedule_result,
                                             const ascir::FusedScheduledResult &elemwise_schedule_result,
                                             std::stringstream &ss) {
  if (!ascgen_utils::IsCubeUBFusedScheduled(fused_schedule_result)) {
    return;
  }
  ss << "static inline uint32_t GetCvUbStageSize(const AutofuseTilingData &data, uint32_t selected_case) {\n";
  ss << "  (void)data;\n";
  ss << "  switch (selected_case) {\n";
  uint32_t case_id = 0U;
  for (size_t node_id = 0U; node_id < fused_schedule_result.node_idx_to_scheduled_results.size(); ++node_id) {
    const auto &results = fused_schedule_result.node_idx_to_scheduled_results[node_id];
    for (size_t result_id = 0U; result_id < results.size(); ++result_id) {
      if (results[result_id].cube_type != ascir::CubeTemplateType::kUBFuse) {
        continue;
      }
      const auto &groups = results[result_id].schedule_groups;
      for (size_t group_id = 0U; group_id < groups.size(); ++group_id) {
        const std::string field = ascgen_utils::IsSingleGroup(elemwise_schedule_result)
                                      ? "data"
                                      : "data.graph" + std::to_string(node_id) + "_result" + std::to_string(result_id) +
                                            "_g" + std::to_string(group_id) + "_tiling_data";
        AppendCvUbGroupStageSizeCases(groups[group_id], field, case_id, ss);
      }
    }
  }
  ss << "    default: return 0U;\n  }\n}\n";
}

std::string DtypeToStr(ge::DataType dtype) {
  const std::map<ge::DataType, const ge::char_t *> kTypeName = {
      {ge::DT_FLOAT, "float32"}, {ge::DT_FLOAT16, "float16"}, {ge::DT_BF16, "bfloat16"}, {ge::DT_INT8, "int8"},
      {ge::DT_UINT8, "uint8"},   {ge::DT_INT16, "int16"},     {ge::DT_UINT16, "uint16"}, {ge::DT_INT32, "int32"},
      {ge::DT_UINT32, "uint32"}, {ge::DT_INT64, "int64"},     {ge::DT_UINT64, "uint64"}, {ge::DT_DOUBLE, "double"}};
  const auto &type_name_iter = kTypeName.find(dtype);
  if (type_name_iter == kTypeName.end()) {
    return "unknown";
  }
  return type_name_iter->second;
}

std::string TilingLib::GenCVTilingFunc(const std::vector<bool> &broadcast_policies, bool batch_n_rows, bool bmm_n_rows,
                                       int64_t full_n) const {
  std::string find_cv_tiling_func = R"(
static int32_t g_basen_basem_align = 0;

int32_t get_g_basen_basem_align() {
  return g_basen_basem_align;
}

void set_g_basen_basem_align(int32_t value) {
  g_basen_basem_align = value;
}

extern "C" int64_t GenCVFusionTilingKey(char* config_file, int aiv_num, int ub_size) {
  uint64_t workspace_size;
  uint32_t block_dim;
  ResLimit limit;
  limit.aiv_num = aiv_num;
  if (ub_size <= 256 || basen_basem_align <= 0 || cube_output_type_size <= 0) {return -1;}
  const uint64_t cube_reserve = static_cast<uint64_t>(basen_basem_align) * cube_output_type_size;
  if (cube_reserve >= static_cast<uint64_t>(ub_size - 256)) {return -1;}
  limit.ub_size = ub_size - 256;
  set_g_basen_basem_align(basen_basem_align);
  OP_LOGI(OP_NAME, "basen_basem_align=%d, basen_align=%d, set_g_basen_basem_align=%d",
          basen_basem_align, basen_align, get_g_basen_basem_align());
  auto ret = AutofuseTilingWithConfig(config_file, &TilingDataValue, &workspace_size, &block_dim, &limit, 0);
  if (ret == -1) {
    limit.ub_size = ub_size - 256 - cube_reserve;
    set_g_basen_basem_align(basen_align);
    OP_LOGI(OP_NAME, "set_g_basen_basem_align=%d, ub_size=%u", get_g_basen_basem_align(), ub_size);
    ret = AutofuseTilingWithConfig(config_file, &TilingDataValue, &workspace_size, &block_dim, &limit, 1);
    if (ret == -1) {
      return -1;
    } else {
      return 1; // ub非全载模板返回1
    }
  }
  // need compute tile inner / basen * basem
  return 0; // ub全载模板返回0
}
)";
  if (!broadcast_policies.empty()) {
    // Static GE compile and const serialization must run the same feasibility
    // check with the same Cube reservation and actual candidate buffer policy.
    find_cv_tiling_func.erase(find_cv_tiling_func.find("extern \"C\" int64_t GenCVFusionTilingKey"));
    std::stringstream ss;
    ss << find_cv_tiling_func;
    ss << R"(
static int64_t SelectCvBroadcastTiling(char *config_file, int aiv_num, int ub_size,
                                      AutofuseTilingData &data, uint64_t &workspace_size, uint32_t &block_dim,
                                      bool &non_db, uint32_t &selected_rows) {
  if (ub_size <= 256 || basen_basem_align <= 0 || cube_output_type_size <= 0) {return -1;}
  const uint64_t cube_reserve = static_cast<uint64_t>(basen_basem_align) * cube_output_type_size;
  if (cube_reserve >= static_cast<uint64_t>(ub_size - 256)) {return -1;}
  ResLimit limit;
  limit.aiv_num = aiv_num;
)";
    if (batch_n_rows) {
      if (bmm_n_rows) {
        ss << "  const auto row_capacity = static_cast<uint32_t>(std::max(1, (basen_basem_align / basen_align) / "
              "2));\n";
      } else {
        ss << "  const auto row_capacity = static_cast<uint32_t>(basen_basem_align / basen_align);\n";
      }
      ss << "  limit.ub_size = (ub_size - 256 - cube_reserve) / row_capacity;\n";
    } else {
      ss << "  const uint32_t row_capacity = 1U;\n";
      ss << "  limit.ub_size = ub_size - 256 - cube_reserve;\n";
    }
    ss << "  const bool non_db_cases[] = {";
    for (size_t i = 0UL; i < broadcast_policies.size(); ++i) {
      ss << (i == 0UL ? "" : ", ") << (broadcast_policies[i] ? "true" : "false");
    }
    ss << "};\n";
    ss << "  for (uint32_t selected_case = 0; selected_case < " << broadcast_policies.size()
       << "U; ++selected_case) {\n";
    ss << "#ifdef CV_NATIVE_ITERBATCH_FUSION\n"
          "    if (!non_db_cases[selected_case]) {continue;}\n"
          "#endif\n";
    if (batch_n_rows) {
      ss << "    set_g_basen_basem_align(32);\n";
    } else {
      ss << "    set_g_basen_basem_align(non_db_cases[selected_case] ? basen_basem_align : basen_align);\n";
    }
    ss << R"(    if (AutofuseTilingWithConfig(config_file, &data, &workspace_size, &block_dim, &limit, selected_case) == 0) {
)";
    if (batch_n_rows) {
      ss << "      const auto width = GetCvUbStageSize(data, selected_case);\n"
         << "      if (width == 0U || width % 32U != 0U || width > INT32_MAX / row_capacity) {continue;}\n";
    }
    ss << "      selected_rows = row_capacity;\n";
    if (batch_n_rows && full_n > 0 && full_n <= (std::numeric_limits<int32_t>::max() - kCvNRowTilePadding)) {
      const auto aligned_full_n = ((full_n + kCvNRowTilePadding) / kCvNRowTileAlignment) * kCvNRowTileAlignment;
      ss << "      if (width < " << full_n << "ULL) {\n";
      ss << "        set_g_basen_basem_align(" << aligned_full_n << ");\n";
      ss << R"(        const auto original_data = data;
        const auto original_workspace = workspace_size;
        const auto original_block_dim = block_dim;
        const auto original_budget = limit.ub_size;
        // Ask for a full row at the current capacity before reducing rows.
        // Narrow N from the first cost-based choice does not prove it cannot fit.
        for (uint32_t rows = row_capacity; rows > 0U; rows /= 2U) {
          auto candidate = original_data;
          uint64_t candidate_workspace = original_workspace;
          uint32_t candidate_block_dim = original_block_dim;
          limit.ub_size = (ub_size - 256 - cube_reserve) / rows;
          if (AutofuseTilingWithConfig(config_file, &candidate, &candidate_workspace,
                                       &candidate_block_dim, &limit, selected_case) == 0) {
            const auto candidate_width = GetCvUbStageSize(candidate, selected_case);
)";
      ss << "            if (candidate_width >= " << full_n
         << "ULL && candidate_width % 32U == 0U && candidate_width <= INT32_MAX / rows) {\n";
      ss << R"(              data = candidate;
              workspace_size = candidate_workspace;
              block_dim = candidate_block_dim;
              selected_rows = rows;
              non_db = non_db_cases[selected_case];
              return selected_case;
            }
          }
        }
        // A full row is not feasible. Restore the original selected tiling and
        // its final-selection snapshot rather than adopting a narrow row batch.
        set_g_basen_basem_align(32);
        limit.ub_size = original_budget;
        data = original_data;
        workspace_size = original_workspace;
        block_dim = original_block_dim;
        if (AutofuseTilingWithConfig(config_file, &data, &workspace_size,
                                     &block_dim, &limit, selected_case) != 0) {continue;}
      }
)";
    }
    ss << R"(      non_db = non_db_cases[selected_case];
      return selected_case;
    }
  }
  return -1;
}
extern "C" int64_t GenCVFusionTilingKey(char *config_file, int aiv_num, int ub_size) {
  uint64_t workspace_size = 0U;
  uint32_t block_dim = 0U;
  bool non_db = false;
  uint32_t selected_rows = 0U;
  const auto selected = SelectCvBroadcastTiling(config_file, aiv_num, ub_size, TilingDataValue,
                                                workspace_size, block_dim, non_db, selected_rows);
  return selected < 0 ? -1 : (non_db ? 0 : 1);
}
)";
    return ss.str();
  }
  return find_cv_tiling_func;
}

std::string TilingLib::GenTilingDataBlockDimAndWss() const {
  return GenTilingDataBlockDimAndWss(false);
}

std::string TilingLib::GenTilingDataBlockDimAndWss(bool exclude_system_workspace, bool cv_broadcast,
                                                   bool cv_common) const {
  if (cv_broadcast) {
    return R"(
extern "C" int GenTilingDataValueBlockDimAndWss(char *config_file, uint32_t aiv_num, uint32_t ub_size,
                                             uint64_t *workspace_size, uint32_t *block_dim) {
  bool non_db = false;
  uint32_t selected_rows = 0U;
  if (SelectCvBroadcastTiling(config_file, aiv_num, ub_size, TilingDataValue,
                              *workspace_size, *block_dim, non_db, selected_rows) < 0) {
    return -1;
  }
  return GetWorkspaceSize(TilingDataValue, *workspace_size) ? 0 : -1;
}
)";
  }
  if (cv_common) {
    return R"(
extern "C" int GenTilingDataValueBlockDimAndWss(char *config_file, uint32_t aiv_num, uint32_t ub_size,
                                             uint64_t *workspace_size, uint32_t *block_dim) {
  if (!SelectCvStaticTiling(config_file, aiv_num, ub_size, TilingDataValue, *workspace_size, *block_dim)) {
    return -1;
  }
  return GetWorkspaceSize(TilingDataValue, *workspace_size) ? 0 : -1;
}
)";
  }
  std::string get_block_dim_and_wss = R"(
extern "C" int GenTilingDataValueBlockDimAndWss(char* config_file, uint32_t aiv_num, uint32_t ub_size, uint64_t* workspace_size, uint32_t* block_dim) {
    ResLimit limit;
    limit.aiv_num = aiv_num;
    limit.ub_size = ub_size - 256;
    auto ret = AutofuseTilingWithConfig(config_file, &TilingDataValue, workspace_size, block_dim, &limit);
    if (ret == -1) {
        OP_LOGI(OP_NAME, "get_block_dim_and_wss return -1");
        return -1;
    } else {
)";
  if (exclude_system_workspace) {
    // AscendC passes user workspace after its system-reserved region.
    get_block_dim_and_wss += "        return GetWorkspaceSize(TilingDataValue, *workspace_size) ? 0 : -1;\n";
  } else {
    get_block_dim_and_wss += "        return 0;\n";
  }
  get_block_dim_and_wss += R"(    }
}
)";
  return get_block_dim_and_wss;
}

Status TilingLib::ExtractMatMulCubeInfoFromImplGraph(const af::AscGraph &impl_graph, MatMulCubeInfo &cube_info) const {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (node->attr.api.compute_type != af::ComputeType::kComputeCube) {
      continue;
    }
    ascgen_utils::MatMulAttr mm_attr_data;
    GE_CHK_STATUS_RET(ascgen_utils::ParseMatmulAttr(node, mm_attr_data), "ParseMatmulAttr failed for node[%s]",
                      node->GetName().c_str());

    cube_info.transpose_x1 = (mm_attr_data.transpose_x1 != 0) || (mm_attr_data.adj_x1 != 0);
    cube_info.transpose_x2 = (mm_attr_data.transpose_x2 != 0) || (mm_attr_data.adj_x2 != 0);
    cube_info.offset_x = mm_attr_data.offset_x;
    cube_info.is_batch = mm_attr_data.is_batch;
    cube_info.has_bias = mm_attr_data.is_bias;
    cube_info.has_offset_w = mm_attr_data.is_offset_w;
    cube_info.has_relu = (mm_attr_data.has_relu != 0);
    cube_info.enable_hf32 = mm_attr_data.enable_hf32;
    cube_info.matmul_node = node;

    GE_CHK_STATUS_RET(ascgen_utils::GetCubeOutputTypeSize(node, cube_info.type_size),
                      "GetCubeOutputTypeSize failed for node[%s]", node->GetName().c_str());

    GE_CHK_STATUS_RET(ascgen_utils::GetCubeInputNum(node, cube_info.input_num), "GetCubeInputNum failed for node[%s]",
                      node->GetName().c_str());

    return af::SUCCESS;
  }

  return af::FAILED;
}

Status TilingLib::ExtractMatMulCubeInfoFromFusedResult(const ascir::FusedScheduledResult &fused_schedule_result,
                                                       MatMulCubeInfo &cube_info) const {
  auto extract_from_impl_graphs = [this, &cube_info](const auto &schedule_groups) {
    for (const auto &schedule_group : schedule_groups) {
      for (const auto &impl_graph : schedule_group.impl_graphs) {
        if (ExtractMatMulCubeInfoFromImplGraph(impl_graph, cube_info) == af::SUCCESS) {
          return true;
        }
      }
    }
    return false;
  };

  auto process_scheduled_results = [&extract_from_impl_graphs](const auto &scheduled_results) {
    for (const auto &scheduled_result : scheduled_results) {
      if (scheduled_result.cube_type != ascir::CubeTemplateType::kDefault) {
        if (extract_from_impl_graphs(scheduled_result.schedule_groups)) {
          return true;
        }
      }
    }
    return false;
  };

  for (const auto &scheduled_results : fused_schedule_result.node_idx_to_scheduled_results) {
    if (process_scheduled_results(scheduled_results)) {
      return af::SUCCESS;
    }
  }

  return af::FAILED;
}

Status TilingLib::GetInputTensorInfoFromLoadNode(const ge::NodePtr &load_node, TensorInfo &tensor_info) const {
  GE_ASSERT_NOTNULL(load_node);
  const auto load_node_desc = load_node->GetOpDesc();
  GE_ASSERT_NOTNULL(load_node_desc);
  const auto load_tensor_desc = load_node_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(load_tensor_desc);

  tensor_info.name = load_node->GetName();
  tensor_info.dtype = DtypeToStr(load_tensor_desc->GetDataType());
  tensor_info.format = ge::TypeUtils::FormatToSerialString(load_tensor_desc->GetFormat());

  auto tensor_attr = load_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
  GE_ASSERT_NOTNULL(tensor_attr);

  for (const auto &repeat : tensor_attr->repeats) {
    tensor_info.shape.push_back(repeat);
  }

  // Prefix folding must not turn a strided high-rank view into a dense native descriptor.
  if (tensor_attr->repeats.size() > 6UL) {
    GE_ASSERT_EQ(tensor_attr->strides.size(), tensor_attr->repeats.size());
    af::Expression dense_stride = af::Symbol(1);
    for (size_t i = tensor_attr->repeats.size(); i > 0UL; --i) {
      const auto index = i - 1UL;
      if (af::SymbolicUtils::StaticCheckEq(tensor_attr->repeats[index], af::Symbol(1)) != af::TriBool::kTrue &&
          af::SymbolicUtils::StaticCheckEq(tensor_attr->strides[index], dense_stride) != af::TriBool::kTrue) {
        GELOGW("High-rank BMM prefix folding requires dense matrix input %s.", tensor_info.name.c_str());
        return af::FAILED;
      }
      dense_stride = dense_stride * tensor_attr->repeats[index];
    }
  }
  tensor_info.ori_shape = tensor_info.shape;
  tensor_info.param_name = tensor_info.name;

  return af::SUCCESS;
}

Status TilingLib::ExtractInputsFromMatMulNode(const ge::AscNodePtr &matmul_node,
                                              std::vector<TensorInfo> &inputs) const {
  GE_ASSERT_NOTNULL(matmul_node);
  GE_ASSERT_NOTNULL(matmul_node->GetOpDesc());
  uint32_t input_num = matmul_node->GetOpDesc()->GetInputsSize();

  for (uint32_t i = 0U; i < input_num; ++i) {
    auto in_input_anchor = matmul_node->GetInDataAnchor(i);
    GE_ASSERT_NOTNULL(in_input_anchor);

    auto peer_out_anchor = in_input_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(peer_out_anchor);
    auto load_node = peer_out_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(load_node);

    TensorInfo tensor_info;
    GE_CHK_STATUS(GetInputTensorInfoFromLoadNode(load_node, tensor_info), "Get matmul input info failed.");
    const auto bmm_input_view = i == 1U ? GetBmmInputView(matmul_node) : nullptr;
    if (bmm_input_view != nullptr) {
      tensor_info.strides = bmm_input_view->outputs[0].attr.strides;
      // A unit N axis may have zero stride after loop normalization.
      tensor_info.strides.back() = af::sym::kSymbolOne;
    }
    inputs.push_back(tensor_info);
  }

  return inputs.empty() ? af::FAILED : af::SUCCESS;
}

Status TilingLib::ExtractOutputsFromMatMulNode(const ge::AscNodePtr &matmul_node,
                                               std::vector<TensorInfo> &outputs) const {
  const auto mm_node_desc = matmul_node->GetOpDesc();
  GE_ASSERT_NOTNULL(mm_node_desc);
  const auto mm_tensor_desc = mm_node_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(mm_tensor_desc);

  TensorInfo output_info;
  output_info.name = mm_tensor_desc->GetName() + "_output";
  output_info.dtype = DtypeToStr(mm_tensor_desc->GetDataType());
  output_info.format = ge::TypeUtils::FormatToSerialString(mm_tensor_desc->GetFormat());

  auto tensor_attr = mm_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
  GE_ASSERT_NOTNULL(tensor_attr);
  for (const auto &repeat : tensor_attr->repeats) {
    output_info.shape.push_back(repeat);
  }

  output_info.ori_shape = output_info.shape;
  output_info.param_name = output_info.name;
  outputs.push_back(output_info);

  return af::SUCCESS;
}

std::string TilingLib::GenerateTensorInfoCode(const TensorInfo &tensor, const std::string &var_name) const {
  std::stringstream ss;
  ss << "TensorInfo " << var_name << ";\n";
  ss << "  " << var_name << ".name = \"" << tensor.name << "\";\n";
  ss << "  " << var_name << ".dtype = \"" << tensor.dtype << "\";\n";
  ss << "  " << var_name << ".format = \"" << tensor.format << "\";\n";
  ss << "  " << var_name << ".shape = " << TensorShapeToStr(tensor.shape) << ";\n";
  ss << "  " << var_name << ".ori_shape = " << TensorShapeToStr(tensor.ori_shape) << ";\n";
  if (!tensor.strides.empty()) {
    ss << "  " << var_name << ".strides = " << TensorShapeToStr(tensor.strides) << ";\n";
  }
  ss << "  " << var_name << ".param_name = \"" << tensor.param_name << "\";\n";
  return ss.str();
}

std::string TilingLib::GenerateAttrInfoCode(const AttrInfo &attr, const std::string &var_name) const {
  std::stringstream ss;
  ss << "AttrInfo " << var_name << ";\n";
  ss << "  " << var_name << ".name = \"" << attr.name << "\";\n";
  ss << "  " << var_name << ".dtype = \"" << attr.dtype << "\";\n";

  if (attr.dtype == "bool") {
    ss << "  " << var_name << ".value_bool = " << (attr.value_bool ? "true" : "false") << ";\n";
  } else if (attr.dtype == "int") {
    ss << "  " << var_name << ".value_int = " << attr.value_int << ";\n";
  } else if (attr.dtype == "string") {
    ss << "  " << var_name << ".value_str = \"" << attr.value_str << "\";\n";
  } else if (attr.dtype == "float") {
    ss << "  " << var_name << ".value_float = " << attr.value_float << ";\n";
  }

  return ss.str();
}

void TilingLib::PrepareMatMulAttrs(const MatMulCubeInfo &cube_info, std::vector<AttrInfo> &attrs) const {
  AttrInfo attr1;
  attr1.name = cube_info.is_batch ? "adj_x1" : "transpose_x1";
  attr1.dtype = "bool";
  attr1.value_bool = cube_info.transpose_x1;
  attrs.push_back(attr1);

  AttrInfo attr2;
  attr2.name = cube_info.is_batch ? "adj_x2" : "transpose_x2";
  attr2.dtype = "bool";
  attr2.value_bool = cube_info.transpose_x2;
  attrs.push_back(attr2);

  AttrInfo attr3;
  attr3.name = "offset_x";
  attr3.dtype = "int";
  attr3.value_int = cube_info.offset_x;
  attrs.push_back(attr3);

  AttrInfo attr4;
  if (cube_info.is_batch) {
    attr4.name = "enable_hf32";
    attr4.dtype = "bool";
    attr4.value_bool = cube_info.enable_hf32 ? 1 : 0;
  } else {
    attr4.name = "opImplMode";
    attr4.dtype = "int";
    attr4.value_int = cube_info.enable_hf32;
  }
  attrs.push_back(attr4);

  AttrInfo attr5;
  attr5.name = "ascendc_op_para_size";
  attr5.dtype = "int";
  attr5.value_int = kAscendcOpParaSize;
  attrs.push_back(attr5);

  AttrInfo attr6;
  attr6.name = "autofuse_has_bias";
  attr6.dtype = "bool";
  attr6.value_bool = cube_info.has_bias;
  attrs.push_back(attr6);

  AttrInfo attr7;
  attr7.name = "autofuse_has_offset_w";
  attr7.dtype = "bool";
  attr7.value_bool = cube_info.has_offset_w;
  attrs.push_back(attr7);
}

void TilingLib::GenerateTensorListCode(std::stringstream &code_ss, const std::vector<TensorInfo> &inputs,
                                       const std::vector<TensorInfo> &outputs) const {
  code_ss << "// Inputs\n";
  code_ss << "std::vector<TensorInfo> inputs;\n";
  for (size_t i = 0U; i < inputs.size(); ++i) {
    std::string var_name = "input_" + std::to_string(i);
    code_ss << GenerateTensorInfoCode(inputs[i], var_name);
    code_ss << "  inputs.push_back(" << var_name << ");\n";
  }
  code_ss << "\n";

  code_ss << "// Outputs\n";
  code_ss << "std::vector<TensorInfo> outputs;\n";
  for (size_t i = 0U; i < outputs.size(); ++i) {
    std::string var_name = "output_" + std::to_string(i);
    code_ss << GenerateTensorInfoCode(outputs[i], var_name);
    code_ss << "  outputs.push_back(" << var_name << ");\n";
  }
  code_ss << "\n";
}

namespace {
void AppendNativeCvBudgetRetiling(std::stringstream &code_ss, bool is_batch, const std::string &aic_only_key_expr) {
  // Reuse the exact device Fixpipe eligibility expression. A common schedule
  // can select an AIC-only native ReLU branch after its tiling key is known.
  code_ss << "const bool native_aic_only = [](int64_t key) { return " << aic_only_key_expr
          << "; }(result.tiling_key);\n";
  code_ss << R"(
// First select a native branch with the independent resource limits. Only
// actual mixed execution requires complete C:V groups.
const uint32_t requested_native_aic = cv_aic_num;
const uint32_t requested_native_aiv = cv_aiv_num;
if (!native_aic_only && !is_cv_safety_aiv_only_mode(result.tiling_key)) {
  if (!NormalizeCvCoreLimit(cv_aic_num, cv_aiv_num, requested_native_aic, requested_native_aiv, true)) {
    return false;
  }
  if (cv_aic_num != requested_native_aic || cv_aiv_num != requested_native_aiv) {
    compile_info.aicore_num = cv_aic_num;
    compile_info.aiv_num = cv_aiv_num;
)";
  code_ss << "    result = wrapper.DoMatMulTiling(compile_info, inputs, outputs, attrs, "
          << (is_batch ? "true" : "false") << ");\n";
  code_ss << R"(    if (!result.success || result.tiling_data.empty()) { return false; }
    // A reselected AIV-only native kernel may use fewer blocks than its
    // epilogue; restore the independent vector budget without changing its tiling.
    if (is_cv_safety_aiv_only_mode(result.tiling_key)) {
      cv_aic_num = requested_native_aic;
      cv_aiv_num = requested_native_aiv;
      compile_info.aicore_num = requested_native_aic;
      compile_info.aiv_num = requested_native_aiv;
    }
  }
}
)";
}
}  // namespace

void TilingLib::GenerateTilingCallCode(std::stringstream &code_ss, bool is_batch, bool requires_mixed,
                                       const std::string &aic_only_key_expr) const {
  code_ss << "// Call DoMatMulTiling\n";
  code_ss << "CubeKernelTilingWrapper wrapper;\n";
  code_ss << "TilingResult result = wrapper.DoMatMulTiling(compile_info, inputs, outputs, attrs, "
          << (is_batch ? "true" : "false") << ");\n";
  code_ss << "if (!result.success || result.tiling_data.empty()) {\n";
  code_ss << "  OP_LOGE(OP_NAME, \"Cube tiling failed: %s\", result.error_msg.c_str());\n";
  code_ss << "  return false;\n";
  code_ss << "}\n";
  if (requires_mixed) {
    AppendNativeCvBudgetRetiling(code_ss, is_batch, aic_only_key_expr);
  }
  code_ss << "ws_size = result.workspace_size;\n";
  code_ss << "#ifdef CV_BMM_INPUT_VIEW\n";
  code_ss << "tiling_data->cv_tiling_data.materialize_b = result.materialize_b;\n";
  code_ss << "tiling_data->cv_tiling_data.b_workspace_offset = result.b_workspace_offset;\n";
  code_ss << "#ifdef CV_DYNAMIC_BMM_INPUT_VIEW\n";
  code_ss << "const auto b_input_shape = inputs[1].shape;\n";
  code_ss << "for (size_t i = 0U; i < 3U; ++i) {\n";
  code_ss << "  tiling_data->cv_tiling_data.b_input_shape[i] = static_cast<uint64_t>(b_input_shape[i]);\n";
  code_ss << "}\n";
  code_ss << "#endif\n";
  code_ss << "#endif\n";

  // 保存字节流到全局变量（用于静态shape常量生成）
  code_ss << "// Save tiling bytes for const generation in static shape\n";
  code_ss << "g_matmul_tiling_bytes = result.tiling_data;\n";
  code_ss << "std::memset(&tiling_data->matmul_tiling_data, 0, sizeof(tiling_data->matmul_tiling_data));\n";
  code_ss << "size_t copy_size = std::min(result.tiling_data.size(), sizeof(tiling_data->matmul_tiling_data));\n";
  code_ss << "std::memcpy(&tiling_data->matmul_tiling_data, result.tiling_data.data(), copy_size);\n";

  code_ss << "cube_block_dim = result.cube_used_core_num;\n";
  code_ss << "basem = result.cube_base_m;\n";
  code_ss << "basen = result.cube_base_n;\n";
  code_ss << "tiling_key = result.tiling_key;\n";
  code_ss << "OP_LOGI(OP_NAME, \"tiling_key=%ld, ws_size=%ld, cube_block_dim=%d, basem=%d, basen=%d\", tiling_key, "
             "ws_size, cube_block_dim, basem, basen);\n";
}

std::string TilingLib::GenerateMatMulTilingCode(const CompileInfo &compile_info, const std::vector<TensorInfo> &inputs,
                                                const std::vector<TensorInfo> &outputs,
                                                const std::vector<AttrInfo> &attrs, bool is_batch, bool requires_mixed,
                                                const std::string &aic_only_key_expr) const {
  std::stringstream code_ss;

  // 注意：全局变量g_matmul_tiling_bytes已在CallCubeTiling函数外部单独定义
  // 此处不重复定义

  code_ss << "// CompileInfo\n";
  code_ss << "CompileInfo compile_info;\n";
  code_ss << "compile_info.soc_version = \"" << compile_info.soc_version << "\";\n";
  code_ss << "compile_info.core_type = \"" << compile_info.core_type << "\";\n";
  auto device_id_iter = compile_info.extra_info.find("device_id");
  if (device_id_iter != compile_info.extra_info.end()) {
    code_ss << "compile_info.device_id = \"" << device_id_iter->second << "\";\n";
  }
  code_ss << "uint32_t platform_aic = 0U;\nuint32_t platform_aiv = 0U;\n";
  code_ss << "if (!GetCubePlatformCoreLimits(compile_info, platform_aic, platform_aiv) ||\n"
             "    !NormalizeCvCoreLimit(cv_aic_num, cv_aiv_num, platform_aic, platform_aiv)) {\n"
             "  return false;\n}\n";
  code_ss << "compile_info.aicore_num = cv_aic_num;\n";
  code_ss << "compile_info.aiv_num = cv_aiv_num;\n";
  code_ss << "compile_info.op_kernel_lib = \"" << compile_info.op_kernel_lib << "\";\n";
  code_ss << "compile_info.op_impl_mode = \"" << compile_info.op_impl_mode << "\";\n\n";

  GenerateTensorListCode(code_ss, inputs, outputs);

  code_ss << "// Attributes\n";
  code_ss << "std::vector<AttrInfo> attrs;\n";
  for (size_t i = 0U; i < attrs.size(); ++i) {
    std::string var_name = "attr_" + std::to_string(i);
    code_ss << GenerateAttrInfoCode(attrs[i], var_name);
    code_ss << "  attrs.push_back(" << var_name << ");\n";
  }
  code_ss << "\n";

  GenerateTilingCallCode(code_ss, is_batch, requires_mixed, aic_only_key_expr);
  return code_ss.str();
}

std::string TilingLib::ProcessCubeKernelTilingFromFusedResult(const ascir::FusedScheduledResult &fused_schedule_result,
                                                              bool enable_input_view) const {
  MatMulCubeInfo cube_info;
  GE_ASSERT_SUCCESS(ExtractMatMulCubeInfoFromFusedResult(fused_schedule_result, cube_info),
                    "[Extract][MatMulCubeInfo]Failed to extract MatMul cube info from FusedScheduledResult");

  std::vector<TensorInfo> inputs;
  GE_ASSERT_SUCCESS(ExtractInputsFromMatMulNode(cube_info.matmul_node, inputs),
                    "[Extract][Inputs]Failed to extract inputs from MatMul node[%s]",
                    cube_info.matmul_node->GetName().c_str());

  // Lowering pads a shared N-vector bias to the output rank for loop alignment.
  // Native BMM interprets a ranked bias as per-batch; restore the vector metadata.
  if (cube_info.is_batch && cube_info.has_bias && inputs.size() > 2U) {
    auto &bias = inputs[2U];
    if (bias.shape.size() > 1U && std::all_of(bias.shape.begin(), bias.shape.end() - 1, [](const af::Expression &dim) {
          int64_t value = 0;
          return dim.GetConstValue(value) && value == 1;
        })) {
      bias.shape = {bias.shape.back()};
      bias.ori_shape = bias.shape;
    }
  }

  // Only Inductor graphs that retain the original B view carry native strides.
  if (!enable_input_view || FindBmmInputView(fused_schedule_result) == nullptr) {
    for (auto &input : inputs) {
      input.strides.clear();
    }
  }

  std::vector<TensorInfo> outputs;
  GE_ASSERT_SUCCESS(ExtractOutputsFromMatMulNode(cube_info.matmul_node, outputs),
                    "[Extract][Outputs]Failed to extract outputs from MatMul node[%s]",
                    cube_info.matmul_node->GetName().c_str());

  CompileInfo compile_info;
  ge::PlatformInfo platform_info;
  GE_ASSERT_SUCCESS(ge::PlatformContext::GetInstance().GetPlatformInfo(platform_info),
                    "Failed to get platform info for cube tiling.");
  compile_info.soc_version = GetFullSocVersionForCubeTiling(platform_info.soc_ver);
  compile_info.core_type = "AiCore";
  compile_info.extra_info["device_id"] = GetDeviceIdForCubeTiling();
  compile_info.aicore_num = 0;
  compile_info.aiv_num = 0;
  compile_info.op_kernel_lib = "";
  compile_info.op_impl_mode = "";

  std::vector<AttrInfo> attrs;
  PrepareMatMulAttrs(cube_info, attrs);

  const auto aic_only_key_expr = enable_input_view && FindInductorFixpipeReluCube(fused_schedule_result).impl != nullptr
                                     ? GenCvFixpipeReluKeyExpr(fused_schedule_result)
                                     : "false";
  return GenerateMatMulTilingCode(compile_info, inputs, outputs, attrs, cube_info.is_batch,
                                  GetKernelTaskType(fused_schedule_result, enable_input_view) != kKernelTaskTypeAICOnly,
                                  aic_only_key_expr);
}

std::map<std::string, std::string> TilingLib::GenerateCVFusionStatic(
    const ::ascir::FusedScheduledResult &fused_schedule_result,
    const ascir::FusedScheduledResult &elemwise_schedule_result, const std::map<std::string, std::string> &shape_info,
    const std::string &pgo_dir, const std::string &core_num, uint32_t aicore_num) const {
  std::stringstream ss;
  AppendCvUbStageSizeSelection(fused_schedule_result, elemwise_schedule_result, ss);
  const bool is_conv = ascgen_utils::IsConv2DFusedScheduled(fused_schedule_result);
  if (!is_conv) {
    MatMulCubeInfo cube_info;
    GE_ASSERT_SUCCESS(ExtractMatMulCubeInfoFromFusedResult(fused_schedule_result, cube_info));
    AppendCvSafetyMixModeHelperDefs(ss, cube_info.is_batch);
  }
  AppendCvCoreLimitHelperDefs(ss, fused_schedule_result);
  ss << TilingFuncDef(fused_schedule_result, elemwise_schedule_result, shape_info, pgo_dir, core_num, aicore_num)
     << std::endl;
  ss << TilingData("Autofuse").GenerateConst(elemwise_schedule_result, false) << std::endl;

  const bool cv_broadcast = ascir::HasCvBroadcast(fused_schedule_result);
  ss << GenCVTilingFunc(cv_broadcast ? GetCvUbBufferPolicies(fused_schedule_result) : std::vector<bool>{},
                        UseCvNRowBatch(fused_schedule_result), HasOnlyBmmNBroadcast(fused_schedule_result),
                        GetStaticCvBroadcastN(fused_schedule_result));
  AppendCvUbFusionStageSizeName(elemwise_schedule_result, ss);
  const bool cv_common = !is_conv && ascgen_utils::IsCubeCommonFusedScheduled(elemwise_schedule_result);
  ss << GenTilingDataBlockDimAndWss(!is_conv, cv_broadcast, cv_common);
  if (!ascgen_utils::IsConv2DFusedScheduled(fused_schedule_result)) {
    MatMulCubeInfo cube_info;
    GE_ASSERT_SUCCESS(ExtractMatMulCubeInfoFromFusedResult(fused_schedule_result, cube_info),
                      "Failed to extract MatMul cube info for static CV kernel mode.");
    ss << R"(
extern "C" bool IsCVSafetyAivOnly(int64_t tiling_key) {
  return is_cv_safety_aiv_only_mode(tiling_key);
}

extern "C" bool IsCVSafetyBlockIdxScheduled(int64_t tiling_key) {
  return is_cv_safety_blockidx_scheduled_mode(tiling_key);
}
)";
  }
  return {{kTilingDefAndConstIdentify, ss.str()}};
}

std::map<std::string, std::string> TilingLib::GenerateCVFusionDynamic(
    const ascir::FusedScheduledResult &fused_schedule_result,
    const ascir::FusedScheduledResult &elemwise_schedule_result, const std::map<std::string, std::string> &shape_info,
    const std::string &pgo_dir, const std::string &core_num, uint32_t aicore_num) const {
  std::stringstream ss;
  std::stringstream call_cube_tiling;
  std::stringstream shape_symbol;
  for (auto vars : GetFrontendShapeVars(fused_schedule_result)) {
    if (!(vars.IsConstExpr())) {
      std::string var_define = std::string(vars.Str().get());
      auto it = shape_info.find(var_define);
      if (it != shape_info.end()) {
        shape_symbol << "int64_t " << var_define << ", ";
      }
    }
  }
  shape_symbol << "uint32_t &cv_aic_num, uint32_t &cv_aiv_num, int64_t &ws_size, uint32_t &cube_block_dim, int64_t "
                  "&tiling_key, uint32_t &basem, uint32_t &basen, "
                  "CVAutofuseTilingData *tiling_data";
  call_cube_tiling << "using namespace ge::autofuse;" << std::endl;
  AppendCvBaseAlignHelperDefs(call_cube_tiling);
  MatMulCubeInfo cube_info;
  GE_ASSERT_SUCCESS(ExtractMatMulCubeInfoFromFusedResult(fused_schedule_result, cube_info),
                    "[Extract][MatMulCubeInfo]Failed to extract MatMul cube info from FusedScheduledResult");
  AppendCvSafetyMixModeHelperDefs(call_cube_tiling, cube_info.is_batch);
  AppendCvCoreLimitHelperDefs(call_cube_tiling, fused_schedule_result);
  AppendCvUbSupportedKeyHelperDef(call_cube_tiling,
                                  (!cube_info.is_batch && cube_info.type_size == sizeof(float)) ? "true" : "false",
                                  false, cube_info.is_batch && ascir::HasCvBroadcast(fused_schedule_result));

  // 在CallCubeTiling函数之前定义全局变量（用于静态shape常量生成）
  call_cube_tiling << "// Global variable to store tiling bytes for const generation in static shape\n";
  call_cube_tiling << "std::vector<uint8_t> g_matmul_tiling_bytes;\n\n";

  call_cube_tiling << "extern \"C\" bool CallCubeTiling(" << shape_symbol.str() << ") {" << std::endl;
  call_cube_tiling << "static std::mutex cube_tiling_mutex;\nstd::lock_guard<std::mutex> lock(cube_tiling_mutex);\n";
  call_cube_tiling << ProcessCubeKernelTilingFromFusedResult(fused_schedule_result) << std::endl;
  call_cube_tiling << "return true;" << std::endl;
  call_cube_tiling << "}" << std::endl;
  ss << call_cube_tiling.str();

  AppendCvUbFusionStageSizeName(elemwise_schedule_result, ss);
  AppendCvUbStageSizeSelection(fused_schedule_result, elemwise_schedule_result, ss);
  ss << TilingFuncDef(fused_schedule_result, elemwise_schedule_result, shape_info, pgo_dir, core_num, aicore_num)
     << std::endl;

  std::map<std::string, std::string> result;
  result[kTilingDefAndConstIdentify] = ss.str();
  result[kCubeKernelTilingWrapperHpp] = kCubeKernelTilingWrapperHppValue;
  result[kCubeKernelTilingWrapperCpp] = kCubeKernelTilingWrapperInclude;
  result[kCubeKernelTilingWrapperCpp] += kCubeKernelTilingWrapperCppValue;
  return result;
}

}  // namespace codegen
