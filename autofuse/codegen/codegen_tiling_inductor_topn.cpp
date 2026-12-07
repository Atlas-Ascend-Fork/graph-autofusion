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
#include "codegen_tiling_data.h"

#include <map>

#include "common_utils.h"

namespace codegen {
using namespace ascgen_utils;

namespace {
size_t CountObservationSlots(const ascir::FusedScheduledResult &fused_schedule_result) {
  size_t slot_count = 0UL;
  for (const auto &scheduled_results : fused_schedule_result.node_idx_to_scheduled_results) {
    for (const auto &scheduled_result : scheduled_results) {
      slot_count += scheduled_result.schedule_groups.size();
    }
  }
  return slot_count;
}

bool HasFinalTilingObservation(const ascir::FusedScheduledResult &fused_schedule_result) {
  return CountObservationSlots(fused_schedule_result) > 0UL;
}

void AppendTopnEntryInitialization(std::stringstream &ss) {
  ss << "  tiling_datas.clear();" << std::endl;
  ss << "  workspaces.clear();" << std::endl;
  ss << "  block_dims.clear();" << std::endl;
  ss << "  if (topn <= 0) {" << std::endl;
  ss << "    OP_LOGE(OP_NAME, \"GenerateTopnSolutions failed: invalid topn=%ld, expected topn > 0.\", "
        "static_cast<long>(topn));"
     << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
}
}  // namespace

void TilingLib::GenInductorTopnSources(const ascir::FusedScheduledResult &fused_schedule_result, std::stringstream &ss,
                                       std::map<std::string, std::string> &tiling_file_name_to_content) const {
  const bool use_att_codegen = UseAttCodegen(fused_schedule_result) && HasFinalTilingObservation(fused_schedule_result);
  ss << GenCandidateSolutionProtocolForInductor("AutofuseTilingData", use_att_codegen) << std::endl;
  ss << GenTemplateSemanticInfosForInductor(fused_schedule_result) << std::endl;
  ss << (enable_autofuse_pgo_ ? GenMeasuredTopnSelectorHelpersForInductor() : GenTopnSelectorHelpersForInductor())
     << std::endl;
  if (!enable_autofuse_pgo_) {
    ss << GenInductorConfigParserForInductor() << std::endl;
  }
  ss << GenGetTilingKeyCount(fused_schedule_result) << std::endl;
  if (!ascgen_utils::IsSingleGroup(fused_schedule_result)) {
    ss << GenUpdateCurPerfAndBlockByGroupHelper() << std::endl;
  }
  if (enable_autofuse_pgo_) {
    ss << GenFindBestTilingKeyFunc(fused_schedule_result, "AutofuseTilingData") << std::endl;
    ss << GenTopnPgoContextAbi() << std::endl;
  } else {
    ss << GenEvaluateModeledPerfForInductor("AutofuseTilingData", fused_schedule_result) << std::endl;
  }
  ss << GenGetTopnSolutionsFuncForInductor(fused_schedule_result, "AutofuseTilingData", enable_autofuse_pgo_)
     << std::endl;
  ss << GenGetTilingDataReprFuncForInductor(fused_schedule_result, "AutofuseTilingData") << std::endl;
  if (enable_autofuse_pgo_) {
    ss << GenModeledFallbackTopnForInductor(fused_schedule_result, "AutofuseTilingData") << std::endl;
    tiling_file_name_to_content[kPgoRunnerIdentify] = GenInductorPgoRunner(fused_schedule_result);
  }
}

std::string TilingLib::GenModeledFallbackTopnForInductor(const ascir::FusedScheduledResult &fused_schedule_result,
                                                         const std::string &tiling) const {
  std::stringstream ss;
  ss << "namespace inductor_pgo_fallback {" << std::endl;
  ss << GenCandidateSolutionProtocolForInductor(
            tiling, UseAttCodegen(fused_schedule_result) && HasFinalTilingObservation(fused_schedule_result))
     << std::endl;
  ss << GenTopnSelectorHelpersForInductor() << std::endl;
  ss << GenInductorConfigParserForInductor() << std::endl;
  if (!ascgen_utils::IsSingleGroup(fused_schedule_result)) {
    ss << GenUpdateCurPerfAndBlockByGroupHelper() << std::endl;
  }
  ss << GenEvaluateModeledPerfForInductor(tiling, fused_schedule_result) << std::endl;
  ss << GenGetTopnSolutionsFuncForInductor(fused_schedule_result, tiling, false,
                                           "static int64_t GenerateModeledFallbackTopnSolutions")
     << std::endl;
  ss << "}  // namespace inductor_pgo_fallback" << std::endl;
  return ss.str();
}

std::string TilingLib::GenTopnPgoContextAbi() const {
  return R"(
extern "C" int64_t SetTopnPgoContext(PgoTensorArgs *tensor_args, void *stream,
                                      ProfilingCallback single_callback,
                                      ProfilingBatchCallback batch_callback,
                                      std::vector<AutofuseTilingDataPerf> *measured_candidates) {
  auto &config = PgoConfig::Instance();
  if (tensor_args == nullptr || stream == nullptr || single_callback == nullptr || batch_callback == nullptr ||
      measured_candidates == nullptr ||
      config.tensor_args != nullptr || config.stream != nullptr || config.single_callback != nullptr ||
      config.batch_callback != nullptr || config.measured_candidates != nullptr) {
    return -1;
  }
  config.tensor_args = tensor_args;
  config.stream = stream;
  PgoConfig::Instance().single_callback = single_callback;
  PgoConfig::Instance().batch_callback = batch_callback;
  PgoConfig::Instance().measured_candidates = measured_candidates;
  return 0;
}

extern "C" void ClearTopnPgoContext() {
  auto &config = PgoConfig::Instance();
  config.batch_callback = nullptr;
  config.single_callback = nullptr;
  config.stream = nullptr;
  config.tensor_args = nullptr;
  config.measured_candidates = nullptr;
}
)";
}

af::Status TilingLib::GenReprScheduleGroupFields(std::stringstream &ss, const ascir::ScheduleGroup &sg,
                                                 const std::string &field_prefix, const std::string &emit_fn,
                                                 const std::string &indent, bool emit_first_arg) const {
  std::unordered_set<std::string> seen_vars;
  std::set<int64_t> q_ids;
  std::set<int64_t> b_ids;
  std::string first_arg = emit_first_arg ? ", first); first = false;" : ");";
  for (size_t gi = 0; gi < sg.impl_graphs.size(); ++gi) {
    const auto &graph = sg.impl_graphs[gi];
    for (auto size : graph.GetAllSizeVar()) {
      if (!size->expr.IsConstExpr()) {
        std::string var_name = std::string(size->expr.Str().get());
        if (seen_vars.find(var_name) == seen_vars.end()) {
          ss << indent << emit_fn << "(\"" << var_name << "\", " << field_prefix << "get_" << var_name << "()"
             << first_arg << std::endl;
          seen_vars.insert(var_name);
        }
      }
    }
    codegen::TilingData::GetTqueAndTbufId(graph, q_ids, b_ids);
    codegen::TilingData::GetTmpBufName(graph, b_ids);
    GE_ASSERT_SUCCESS(GenReprApiTilingFields(ss, graph, gi, field_prefix, emit_first_arg));
  }
  for (auto q_id : q_ids) {
    if (q_id >= 0) {
      ss << indent << emit_fn << "(\"q" << q_id << "_size\", " << field_prefix << "get_q" << q_id << "_size()"
         << first_arg << std::endl;
    }
  }
  for (auto b_id : b_ids) {
    if (b_id >= 0) {
      ss << indent << emit_fn << "(\"b" << b_id << "_size\", " << field_prefix << "get_b" << b_id << "_size()"
         << first_arg << std::endl;
    }
  }
  return af::SUCCESS;
}

af::Status TilingLib::GenReprApiTilingFields(std::stringstream &ss, const ascir::ImplGraph &graph,
                                             size_t tiling_case_id, const std::string &field_prefix,
                                             bool top_level) const {
  const std::string indent = top_level ? "  " : "    ";
  const std::string first_flag = top_level ? "first" : "sub_first";
  // 与 AddApiTilingData 保持一致：重名字段只发一次 repr，避免生成重复的 designated initializer。
  // 与其相同，跳过仅对"同身份"（原始节点名 + tiling 类型 + tiling 值指纹）的等价重复安全；
  // 异源节点共享字段属运行期数据错误，显性失败而非静默跳过。
  std::map<std::string, std::string> emitted_api_fields;  // field -> 节点身份
  for (const auto &node : graph.GetAllNodes()) {
    std::string device_type_name;
    std::string api_field_name;
    if (af::SUCCESS == GetApiTilingTypeName(node, device_type_name) &&
        af::SUCCESS == GetApiTilingFieldName(node, api_field_name)) {
      api_field_name = api_field_name + "_" + std::to_string(tiling_case_id);
      const std::string node_identity =
          node->GetName() + "|" + device_type_name + "|" + ascgen_utils::GenApiTilingValueFingerprint(node);
      const auto emitted_iter = emitted_api_fields.find(api_field_name);
      if (emitted_iter != emitted_api_fields.end()) {
        GE_ASSERT_TRUE(emitted_iter->second == node_identity,
                       "Duplicate repr api tiling field [%s] from node [%s] type [%s] conflicts with identity [%s].",
                       api_field_name.c_str(), node->GetNamePtr(), device_type_name.c_str(),
                       emitted_iter->second.c_str());
        continue;
      }
      emitted_api_fields[api_field_name] = node_identity;
      ss << indent << "{" << std::endl;
      ss << indent << "  if (!" << first_flag << ") { repr << \",\"; }" << std::endl;
      ss << indent << "  repr << std::endl << \"" << indent << "." << api_field_name << " = {\";" << std::endl;
      std::vector<std::string> api_fields;
      codegen::TilingData::GetApiTilingDataName(node, api_fields);
      bool api_first = true;
      for (const auto &af : api_fields) {
        ss << indent << "  if (!" << (api_first ? "true" : "false") << ") { repr << \",\"; }" << std::endl;
        ss << indent << "  repr << std::endl << \"" << indent << "  ." << af << " = \" << " << field_prefix
           << api_field_name << "." << af << ";" << std::endl;
        api_first = false;
      }
      ss << indent << "  repr << std::endl << \"" << indent << "}\";" << std::endl;
      ss << indent << "  " << first_flag << " = false;" << std::endl;
      ss << indent << "}" << std::endl;
    }
  }
  return af::SUCCESS;
}

std::string TilingLib::GenGetTilingDataReprFuncForInductor(const ascir::FusedScheduledResult &fused_schedule_result,
                                                           const std::string &tiling) const {
  std::stringstream ss;
  // Final ATT record emission is deferred until the shared formatter and SHA-256
  // implementation are available. Keep this ABI helper pure until then.
  ss << "// GetTilingDataRepr returns a valid C++ designated initializer string for " << tiling << "." << std::endl;
  ss << "#if defined(__clang__)" << std::endl;
  ss << "#pragma GCC diagnostic push" << std::endl;
  ss << "#pragma GCC diagnostic ignored \"-Wreturn-type-c-linkage\"" << std::endl;
  ss << "#endif" << std::endl;
  ss << "extern \"C\" std::string GetTilingDataRepr(const " << tiling << " *tiling_data)" << std::endl;
  ss << "{" << std::endl;
  ss << "  if (tiling_data == nullptr) {" << std::endl;
  ss << "    return std::string();" << std::endl;
  ss << "  }" << std::endl;
  ss << "  std::stringstream repr;" << std::endl;
  ss << "  repr << \"" << tiling << "{\" << std::endl;" << std::endl;
  ss << "  auto emit_field = [&](const char *name, const auto &val, bool first) {" << std::endl;
  ss << "    if (!first) { repr << \",\"; }" << std::endl;
  ss << "    repr << std::endl << \"  .\" << name << \" = \" << val;" << std::endl;
  ss << "  };" << std::endl;
  ss << "  bool first = true;" << std::endl;
  ss << "  emit_field(\"block_dim\", tiling_data->get_block_dim(), first); first = false;" << std::endl;
  // designated initializer 必须按声明顺序：block_dim 后紧跟 tiling_key / graphN_tiling_key。
  if (ascgen_utils::IsSingleGroup(fused_schedule_result)) {
    ss << "  emit_field(\"tiling_key\", tiling_data->get_tiling_key(), first); first = false;" << std::endl;
  } else {
    for (size_t i = 0; i < fused_schedule_result.node_idx_to_scheduled_results.size(); ++i) {
      ss << "  emit_field(\"graph" << i << "_tiling_key\", tiling_data->get_graph" << i
         << "_tiling_key(), first); first = false;" << std::endl;
    }
  }
  ss << "  emit_field(\"ub_size\", tiling_data->get_ub_size(), first); first = false;" << std::endl;

  std::vector<ascir::TensorId> workspace_ids =
      ascgen_utils::GetWorkspaceTensorIdListInOneScheduleResult(fused_schedule_result);
  std::sort(workspace_ids.begin(), workspace_ids.end());
  for (auto workspace_id : workspace_ids) {
    ss << "  emit_field(\"workspace" << workspace_id << "\", tiling_data->get_workspace" << workspace_id
       << "(), first); first = false;" << std::endl;
  }

  if (ascgen_utils::IsSingleGroup(fused_schedule_result)) {
    GE_ASSERT_SUCCESS(GenReprSingleGroup(ss, fused_schedule_result));
  } else {
    GE_ASSERT_SUCCESS(GenReprMultiGroup(ss, fused_schedule_result));
  }

  ss << "  repr << std::endl << \"}\";" << std::endl;
  ss << "  return repr.str();" << std::endl;
  ss << "}" << std::endl;
  ss << "#if defined(__clang__)" << std::endl;
  ss << "#pragma GCC diagnostic pop" << std::endl;
  ss << "#endif" << std::endl;
  return ss.str();
}

af::Status TilingLib::GenReprSingleGroup(std::stringstream &ss,
                                         const ascir::FusedScheduledResult &fused_schedule_result) const {
  auto &sg = fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0];
  GE_ASSERT_SUCCESS(GenReprScheduleGroupFields(ss, sg, "tiling_data->", "emit_field", "  ", true));
  return af::SUCCESS;
}

af::Status TilingLib::GenReprMultiGroup(std::stringstream &ss,
                                        const ascir::FusedScheduledResult &fused_schedule_result) const {
  for (size_t i = 0; i < fused_schedule_result.node_idx_to_scheduled_results.size(); ++i) {
    const auto &scheduled_results = fused_schedule_result.node_idx_to_scheduled_results[i];
    for (size_t j = 0; j < scheduled_results.size(); ++j) {
      const auto &schedule_groups = scheduled_results[j].schedule_groups;
      for (size_t k = 0; k < schedule_groups.size(); ++k) {
        std::string sub_name =
            "graph" + std::to_string(i) + "_result" + std::to_string(j) + "_g" + std::to_string(k) + "_tiling_data";
        ss << "  {" << std::endl;
        ss << "    if (!first) { repr << \",\"; }" << std::endl;
        ss << "    repr << std::endl << \"  ." << sub_name << " = {\";" << std::endl;
        ss << "    bool sub_first = true;" << std::endl;
        ss << "    auto emit_sub = [&](const char *name, const auto &val) {" << std::endl;
        ss << "      if (!sub_first) { repr << \",\"; }" << std::endl;
        ss << "      repr << std::endl << \"    .\" << name << \" = \" << val;" << std::endl;
        ss << "      sub_first = false;" << std::endl;
        ss << "    };" << std::endl;
        ss << "    emit_sub(\"block_dim\", tiling_data->" << sub_name << ".get_block_dim());" << std::endl;
        ss << "    emit_sub(\"tiling_key\", tiling_data->" << sub_name << ".get_tiling_key());" << std::endl;
        ss << "    emit_sub(\"ub_size\", tiling_data->" << sub_name << ".get_ub_size());" << std::endl;
        std::string field_prefix = "tiling_data->" + sub_name + ".";
        GE_ASSERT_SUCCESS(GenReprScheduleGroupFields(ss, schedule_groups[k], field_prefix, "emit_sub", "    ", false));
        ss << "    repr << std::endl << \"  }\";" << std::endl;
        ss << "    first = false;" << std::endl;
        ss << "  }" << std::endl;
      }
    }
  }
  return af::SUCCESS;
}

std::string TilingLib::GenUpdateCurPerfAndBlockByGroupHelper() const {
  return ascgen_utils::GenUpdateCurPerfAndBlockByGroupHelper(false, true);
}

std::string TilingLib::GenEvaluateModeledPerfForInductor(
    const std::string &tiling, const ::ascir::FusedScheduledResult &fused_schedule_result) const {
  std::stringstream ss;
  bool is_single_group = ascgen_utils::IsSingleGroup(fused_schedule_result);
  ss << "static double EvaluateModeledPerf(const " << tiling << " &tiling_data) {" << std::endl;
  if (IsEmptyTensorSence(fused_schedule_result)) {
    ss << "  (void)tiling_data;" << std::endl;
    ss << "  return DBL_MAX;" << std::endl;
  } else if (is_single_group) {
    ss << "  " << tiling << " tmp = tiling_data;" << std::endl;
    ss << "  return optiling::GetPerf(tmp);" << std::endl;
  } else {
    GenMultiGroupPerfAggregation(ss, fused_schedule_result);
  }
  ss << "}" << std::endl;
  return ss.str();
}

void TilingLib::GenMultiGroupPerfAggregation(std::stringstream &ss,
                                             const ::ascir::FusedScheduledResult &fused_schedule_result) const {
  const auto &node_results = fused_schedule_result.node_idx_to_scheduled_results;
  ss << "  double cur_perf = 0.0;" << std::endl;
  ss << "  double cur_tmp_perf = 0.0;" << std::endl;
  ss << "  uint32_t cur_block = 0;" << std::endl;
  ss << "  uint32_t limited_block = tiling_data.get_block_dim();" << std::endl;
  bool first_result = true;
  bool all_results_empty = true;
  for (size_t asc_graph_id = 0; asc_graph_id < node_results.size(); ++asc_graph_id) {
    const auto &scheduled_results = node_results[asc_graph_id];
    for (size_t result_id = 0; result_id < scheduled_results.size(); ++result_id) {
      all_results_empty = false;
      if (first_result) {
        ss << "  if (tiling_data.get_graph" << asc_graph_id << "_tiling_key() == " << result_id << ") {" << std::endl;
        first_result = false;
      } else {
        ss << "  } else if (tiling_data.get_graph" << asc_graph_id << "_tiling_key() == " << result_id << ") {"
           << std::endl;
      }
      GenGroupPerfForScheduleResult(ss, asc_graph_id, result_id, scheduled_results[result_id]);
    }
    if ((!all_results_empty) && (asc_graph_id == node_results.size() - 1)) {
      ss << "  }" << std::endl;
    }
  }
  ss << "  return cur_perf;" << std::endl;
}

void TilingLib::GenGroupPerfForScheduleResult(std::stringstream &ss, size_t asc_graph_id, size_t result_id,
                                              const ::ascir::ScheduledResult &sched_result) const {
  const auto &schedule_groups = sched_result.schedule_groups;
  bool enable_group_parallel = sched_result.enable_group_parallel && schedule_groups.size() > 1;
  if (schedule_groups.size() == 1 || !enable_group_parallel) {
    bool first_group = true;
    for (size_t group_id = 0; group_id < schedule_groups.size(); ++group_id) {
      std::string ns = "AscGraph" + std::to_string(asc_graph_id) + "ScheduleResult" + std::to_string(result_id) + "G" +
                       std::to_string(group_id);
      std::string item = "graph" + std::to_string(asc_graph_id) + "_result" + std::to_string(result_id) + "_g" +
                         std::to_string(group_id) + "_tiling_data";
      ss << "    { auto _tmp = tiling_data." << item << "; ";
      if (first_group) {
        ss << "cur_perf = " << ns << "::GetPerf(_tmp); }" << std::endl;
        first_group = false;
      } else {
        ss << "cur_perf += " << ns << "::GetPerf(_tmp); }" << std::endl;
      }
    }
  } else {
    bool first_group = true;
    for (size_t group_id = 0; group_id < schedule_groups.size(); ++group_id) {
      std::string ns = "AscGraph" + std::to_string(asc_graph_id) + "ScheduleResult" + std::to_string(result_id) + "G" +
                       std::to_string(group_id);
      std::string item = "graph" + std::to_string(asc_graph_id) + "_result" + std::to_string(result_id) + "_g" +
                         std::to_string(group_id) + "_tiling_data";
      if (first_group) {
        ss << "    { auto _tmp = tiling_data." << item << "; "
           << "cur_tmp_perf = " << ns << "::GetPerf(_tmp); }" << std::endl;
        ss << "    cur_block = tiling_data." << item << ".get_block_dim();" << std::endl;
        first_group = false;
      } else {
        ss << "    { auto _tmp = tiling_data." << item << "; "
           << "(void)UpdateCurPerfAndBlockByGroup({tiling_data." << item << ".get_block_dim(), " << ns
           << "::GetPerf(_tmp)}, limited_block, cur_block, cur_perf, "
           << "cur_tmp_perf); }" << std::endl;
      }
    }
    ss << "    cur_perf += cur_tmp_perf;" << std::endl;
  }
}

std::string TilingLib::GenGetTopnSolutionsFuncForInductor(const ascir::FusedScheduledResult &fused_schedule_result,
                                                          const std::string &tiling, bool use_measured_perf,
                                                          const std::string &entry_declaration) const {
  std::stringstream ss;
  codegen::PgoShapeStringStream pgo_shape_dim;
  int symbol_value_count = 0;
  for (auto vars : GetFrontendShapeVars(fused_schedule_result)) {
    if (!(vars.IsConstExpr())) {
      std::string var_define = std::string(vars.Str().get());
      pgo_shape_dim.shape_dim_def << "int64_t " << var_define << ", ";
      pgo_shape_dim.shape_dim_use << var_define << ", ";
      TilingSetShapeDim(pgo_shape_dim.tiling_set_shape_dim, var_define, fused_schedule_result);
      symbol_value_count++;
    }
  }

  GenTopnGetTilingFunc(ss, fused_schedule_result, tiling, symbol_value_count, use_measured_perf);
  const std::string resolved_entry_declaration =
      entry_declaration.empty()
          ? "extern \"C\" int64_t " +
                std::string(use_measured_perf ? "GenerateMeasuredTopnSolutions" : "GenerateTopnSolutions")
          : entry_declaration;
  GenGenerateTopnSolutionsEntry(ss, fused_schedule_result, tiling, pgo_shape_dim, resolved_entry_declaration);
  if (use_measured_perf) {
    GenInductorPgoProxyEntry(ss, tiling);
  }
  return ss.str();
}

void TilingLib::GenTopnInitSearchTiling(std::stringstream &ss, const ascir::FusedScheduledResult &fused_schedule_result,
                                        const std::string &tiling, int symbol_value_count,
                                        bool use_measured_perf) const {
  // [P1-2] torch（inductor）topn 搜索与线上 AutofuseTiling 同口径：先扣 fused policy UB 预留；
  // 需扣减时 effective_res_limit 去掉 const，无融合组时产物不变。
  const std::string policy_reserve_deduct = GenInductorPolicyReserveDeduct(fused_schedule_result, "  ");
  ss << (policy_reserve_deduct.empty() ? "  const ResLimit effective_res_limit = GetResLimit(request.res_limit);"
                                       : "  ResLimit effective_res_limit = GetResLimit(request.res_limit);")
     << std::endl;
  ss << policy_reserve_deduct;
  ss << "  const ResLimit *limit = &effective_res_limit;" << std::endl;
  ss << "  if (request.symbol_values.size() != " << symbol_value_count << "ULL) {" << std::endl;
  ss << "    response.error_message = \"symbol_values size mismatch\";" << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << std::endl;
  ss << "  const uint32_t available_aiv_num = std::min(limit->aiv_num, g_no_limit_res.aiv_num);" << std::endl;
  if (use_measured_perf) {
    ss << "  const uint32_t measured_aiv_num = available_aiv_num;" << std::endl;
  }
  ss << "  " << tiling << " search_tiling = {};" << std::endl;
  ss << "  search_tiling.set_block_dim(available_aiv_num);" << std::endl;
  ss << "  search_tiling.set_ub_size(limit->ub_size - 256);" << std::endl;
  {
    int idx = 0;
    for (auto vars : GetFrontendShapeVars(fused_schedule_result)) {
      if (!(vars.IsConstExpr())) {
        std::string var_define = std::string(vars.Str().get());
        ss << "  const int64_t " << var_define << " = request.symbol_values[" << idx << "];" << std::endl;
        TilingSetShapeDim(ss, var_define, fused_schedule_result, "search_tiling.");
        idx++;
      }
    }
  }
  ss << std::endl;
}

void TilingLib::GenTopnGetTilingFunc(std::stringstream &ss, const ascir::FusedScheduledResult &fused_schedule_result,
                                     const std::string &tiling, int symbol_value_count, bool use_measured_perf) const {
  const bool use_att_codegen = UseAttCodegen(fused_schedule_result) && HasFinalTilingObservation(fused_schedule_result);
  const size_t observation_slot_count = CountObservationSlots(fused_schedule_result);
  ss << "static int64_t GetTopnCandidateSolutions(const GetTilingRequest &request, GetTilingResponse &response) {"
     << std::endl;
  ss << "  response.candidate_solutions.clear();" << std::endl;
  ss << "  response.error_message.clear();" << std::endl;
  ss << "  OP_LOGI(OP_NAME, \"GetTopnCandidateSolutions enter: topn=%ld, symbol_values.size=%zu, input_configs=%s\", "
     << "static_cast<long>(request.topn), request.symbol_values.size(), "
     << "request.input_configs == nullptr ? \"null\" : \"present\");" << std::endl;
  ss << "  if (request.topn <= 0) {" << std::endl;
  GenTopnSetFailureMessage(ss, "    ", "invalid topn");
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
  if (use_att_codegen) {
    ss << "  FinalTilingObservationContext final_tiling_observation;" << std::endl;
    ss << "  FinalTilingObservationCallGuard final_tiling_observation_guard(final_tiling_observation, "
          "ShouldEmitFinalTiling(), "
       << observation_slot_count << "U);" << std::endl;
  }

  GenTopnInitSearchTiling(ss, fused_schedule_result, tiling, symbol_value_count, use_measured_perf);
  GenTopnDefaultTiling(ss, tiling, use_att_codegen);

  if (use_measured_perf) {
    ss << "  (void)request.input_configs;" << std::endl;
  } else {
    ss << "  const bool internal_no_config_path = (request.input_configs == nullptr);" << std::endl;
    ss << "  const bool explicit_no_config_path = request.input_configs != nullptr && "
          "request.input_configs->size() == 1 && request.input_configs->front().empty();"
       << std::endl;
    ss << "  const bool original_config_path = internal_no_config_path || explicit_no_config_path;" << std::endl;
    ss << "  std::vector<SearchConfig> configs;" << std::endl;
    ss << "  std::vector<const SearchConfig *> config_ptrs;" << std::endl;
    ss << "  if (original_config_path) {" << std::endl;
    ss << "    config_ptrs.push_back(nullptr);" << std::endl;
    ss << "  } else {" << std::endl;
    ss << "    configs = ParseSearchConfigs(*request.input_configs);" << std::endl;
    ss << "    if (configs.empty()) {" << std::endl;
    GenTopnSetFailureMessage(ss, "      ", "invalid input configs");
    ss << "      return -1;" << std::endl;
    ss << "    }" << std::endl;
    ss << "    config_ptrs.reserve(configs.size());" << std::endl;
    ss << "    for (const auto &cfg : configs) { config_ptrs.push_back(&cfg); }" << std::endl;
    ss << "  }" << std::endl;
  }
  ss << std::endl;

  GenTopnSearchAndFinalChecks(ss, tiling, fused_schedule_result, use_measured_perf);
  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
}

void TilingLib::GenTopnSearchTilingSetup(std::stringstream &ss, const std::string &tiling,
                                         const ascir::FusedScheduledResult &fused_schedule_result) const {
  ss << "  for (const auto *cfg : config_ptrs) {" << std::endl;
  ss << "    if (cfg == nullptr) {" << std::endl;
  ss << "      OP_LOGD(OP_NAME, \"config: original tiling config\");" << std::endl;
  ss << "    } else {" << std::endl;
  ss << "      OP_LOGD(OP_NAME, \"config: ub_thresh=%.3f(enabled=%d), corenum_thresh=%.3f(enabled=%d), "
     << "multicore_ub_tradeoff=%d\", cfg->ub_threshold, cfg->ub_threshold_enabled, "
     << "cfg->corenum_threshold, cfg->corenum_threshold_enabled, cfg->enable_multicore_ub_tradeoff);" << std::endl;
  ss << "    }" << std::endl;
  ss << "    std::vector<AutofuseTilingDataPerf> raw_candidates;" << std::endl;
  ss << "    " << tiling << " cur_search_tiling = search_tiling;" << std::endl;
  ss << "    double best_perf = DBL_MAX;" << std::endl;
  ss << "    bool helper_ret = false;" << std::endl;
  const bool is_single_group = ascgen_utils::IsSingleGroup(fused_schedule_result);
  if (is_single_group) {
    ss << "    std::unordered_map<int64_t, uint64_t> workspace_map;" << std::endl;
  }
  GenTopnSearchTilingKeyCall(ss, fused_schedule_result, "cfg");
  ss << "    if (!helper_ret) {" << std::endl;
  ss << "      ++failed_config_count;" << std::endl;
  ss << "      response.error_message = \"PGOSearchTilingKey failed for topn config\";" << std::endl;
  ss << "      OP_LOGW(OP_NAME, \"PGOSearchTilingKey failed for topn config, failed=%zu/%zu.\", "
     << "failed_config_count, config_ptrs.size());" << std::endl;
  ss << "      continue;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    OP_LOGD(OP_NAME, \"PGOSearchTilingKey returned %zu raw_candidates, best_modeled_cost=%.6f cycles\", "
     << "raw_candidates.size(), best_perf);" << std::endl;
  ss << "    if (raw_candidates.empty()) {" << std::endl;
  ss << "      response.error_message = \"PGOSearchTilingKey returned no raw candidate\";" << std::endl;
  ss << "      OP_LOGW(OP_NAME, \"PGOSearchTilingKey returned no raw candidate for topn config.\");" << std::endl;
  ss << "      continue;" << std::endl;
  ss << "    }" << std::endl;
}

void TilingLib::GenTopnCollectCandidates(std::stringstream &ss, const std::string &tiling, bool use_att_codegen) const {
  (void)tiling;
  ss << "    for (auto &raw_candidate : raw_candidates) {" << std::endl;
  ss << "      if (raw_candidate.tiling_data.get_block_dim() == 0U) { continue; }" << std::endl;
  ss << "      CandidateSolution solution;" << std::endl;
  ss << "      solution.tiling_data = raw_candidate.tiling_data;" << std::endl;
  ss << "      solution.canonical_repr = GetTilingDataRepr(&raw_candidate.tiling_data);" << std::endl;
  ss << "      if (solution.canonical_repr.empty()) { continue; }" << std::endl;
  ss << "      double final_modeled_perf = EvaluateModeledPerf(raw_candidate.tiling_data);" << std::endl;
  ss << "      if (!std::isfinite(final_modeled_perf)) { final_modeled_perf = DBL_MAX; }" << std::endl;
  ss << "      solution.modeled_perf = final_modeled_perf;" << std::endl;
  ss << "      solution.is_default = !default_repr.empty() && (solution.canonical_repr == default_repr);" << std::endl;
  ss << "      if (solution.is_default) { found_default_candidate = true; }" << std::endl;
  ss << "      OP_LOGD(OP_NAME, \"candidate: repr=%s modeled_perf=%.6f cycles is_default=%d\", "
     << "solution.canonical_repr.c_str(), solution.modeled_perf, solution.is_default);" << std::endl;
  ss << "      response.candidate_solutions.push_back(solution);" << std::endl;
  GenMoveTopnSelectionSnapshots(ss, "      ", use_att_codegen, "raw_candidate.final_tiling_selections");
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (!default_repr.empty() && !found_default_candidate &&"
        " default_tiling.get_block_dim() != 0U) {"
     << std::endl;
  ss << "    CandidateSolution default_solution;" << std::endl;
  ss << "    default_solution.tiling_data = default_tiling;" << std::endl;
  ss << "    default_solution.canonical_repr = default_repr;" << std::endl;
  ss << "    default_solution.modeled_perf = DBL_MAX;" << std::endl;
  ss << "    default_solution.is_default = true;" << std::endl;
  ss << "    found_default_candidate = true;" << std::endl;
  ss << "    response.candidate_solutions.push_back(default_solution);" << std::endl;
  GenMoveTopnSelectionSnapshots(ss, "    ", use_att_codegen, "default_selections");
  ss << "  }" << std::endl;
  ss << std::endl;
}

void TilingLib::GenMoveTopnSelectionSnapshots(std::stringstream &ss, const std::string &indent, bool use_att_codegen,
                                              const std::string &selection_snapshots) const {
  if (!use_att_codegen) {
    return;
  }
  ss << indent << "response.candidate_solutions.back().final_tiling_selections = std::move(" << selection_snapshots
     << ");" << std::endl;
}

void TilingLib::GenGroupTemplateSemanticInfo(std::stringstream &ss, const std::string &group_prefix,
                                             const std::string &tiling_data, size_t group, size_t slot) const {
  const std::string prefix = "optiling::" + (group_prefix.empty() ? "" : group_prefix + "::");
  ss << "    {" << std::endl;
  ss << "      if (topn_output >= 0) {" << std::endl;
  ss << "        " << prefix << "EmitFinalTilingByCase(" << tiling_data << ", " << tiling_data
     << ".get_block_dim(), \"topn\", \"topn\", " << group << "U, -1, topn_output);" << std::endl;
  ss << "      }" << std::endl;
  ss << "      const auto *snapshot = selection_snapshots.size() > " << slot << "U ? &selection_snapshots[" << slot
     << "U] : nullptr;" << std::endl;
  ss << "      FinalTilingGroupSelection selection;" << std::endl;
  ss << "      if (snapshot != nullptr && " << prefix << "GetFinalTilingSelectionFromSnapshot(" << tiling_data
     << ", *snapshot, selection)) {" << std::endl;
  ss << "        TemplateSemanticInfo info;" << std::endl;
  ss << "        info.graph = snapshot->graph; info.result = snapshot->result; info.group = snapshot->group;"
     << std::endl;
  ss << "        info.tiling_key = snapshot->tiling_key;" << std::endl;
  ss << "        info.semantic_names = {selection.semantic_name};" << std::endl;
  ss << "        info.semantic_name = selection.semantic_name; info.template_name = selection.template_name;"
     << std::endl;
  ss << "        semantic_infos.push_back(info);" << std::endl;
  ss << "      } else {" << std::endl;
  ss << "        const auto infos = " << prefix << "GetTemplateSemanticInfos(" << tiling_data << ");" << std::endl;
  ss << "        semantic_infos.insert(semantic_infos.end(), infos.begin(), infos.end());" << std::endl;
  ss << "      }" << std::endl;
  ss << "    }" << std::endl;
}

std::string TilingLib::GenTemplateSemanticInfosForInductor(
    const ascir::FusedScheduledResult &fused_schedule_result) const {
  if (!UseAttCodegen(fused_schedule_result) || !HasFinalTilingObservation(fused_schedule_result)) {
    return std::string();
  }
  const bool is_single_group = ascgen_utils::IsSingleGroup(fused_schedule_result);
  std::stringstream ss;
  ss << "namespace optiling {" << std::endl;
  ss << "std::vector<TemplateSemanticInfo> GetTemplateSemanticInfos("
        "AutofuseTilingData &tiling_data, const std::vector<FinalTilingSelectionSnapshot> &selection_snapshots, "
        "int64_t topn_output = -1) {"
     << std::endl;
  ss << "  if (!IsFinalTilingObservationEnabled()) { return {}; }" << std::endl;
  ss << "  try {" << std::endl;
  ss << "  std::vector<TemplateSemanticInfo> semantic_infos;" << std::endl;
  size_t slot = 0UL;
  for (size_t graph = 0UL; graph < fused_schedule_result.node_idx_to_scheduled_results.size(); ++graph) {
    const auto &results = fused_schedule_result.node_idx_to_scheduled_results[graph];
    for (size_t result = 0UL; result < results.size(); ++result) {
      if (!is_single_group) {
        ss << "  if (tiling_data.get_graph" << graph << "_tiling_key() == " << result << "U) {" << std::endl;
      }
      for (size_t group = 0UL; group < results[result].schedule_groups.size(); ++group) {
        const std::string prefix = "AscGraph" + std::to_string(graph) + "ScheduleResult" + std::to_string(result) +
                                   "G" + std::to_string(group);
        const std::string data = is_single_group
                                     ? "tiling_data"
                                     : "tiling_data.graph" + std::to_string(graph) + "_result" +
                                           std::to_string(result) + "_g" + std::to_string(group) + "_tiling_data";
        GenGroupTemplateSemanticInfo(ss, is_single_group ? "" : prefix, data, group, slot++);
      }
      if (!is_single_group) {
        ss << "  }" << std::endl;
      }
    }
  }
  ss << "  return semantic_infos;" << std::endl;
  ss << "  } catch (...) { DisableFinalTilingObservation(); return {}; }" << std::endl;
  ss << "}" << std::endl;
  if (!is_single_group) {
    ss << "std::vector<TemplateSemanticInfo> GetTemplateSemanticInfos(AutofuseTilingData &tiling_data) {" << std::endl;
    ss << "  return GetTemplateSemanticInfos(tiling_data, {});" << std::endl;
    ss << "}" << std::endl;
  }
  ss << "}  // namespace optiling" << std::endl;
  return ss.str();
}

namespace {
void GenTopnCollectMeasuredCandidatesForList(std::stringstream &ss, const std::string &indent,
                                             const std::string &candidate_list, const std::string &snapshot_move_code) {
  ss << indent << "for (auto &raw_candidate : " << candidate_list << ") {" << std::endl;
  ss << indent
     << "  if (!std::isfinite(raw_candidate.best_perf) || raw_candidate.best_perf <= 0.0 || "
        "raw_candidate.best_perf >= DBL_MAX) { continue; }"
     << std::endl;
  ss << indent << "  if (raw_candidate.tiling_data.get_block_dim() == 0U) { continue; }" << std::endl;
  ss << indent << "  CandidateSolution solution;" << std::endl;
  ss << indent << "  solution.tiling_data = raw_candidate.tiling_data;" << std::endl;
  ss << indent << "  solution.canonical_repr = GetTilingDataRepr(&raw_candidate.tiling_data);" << std::endl;
  ss << indent << "  if (solution.canonical_repr.empty()) { continue; }" << std::endl;
  ss << indent << "  solution.modeled_perf = raw_candidate.best_perf;" << std::endl;
  ss << indent << "  solution.is_default = !default_repr.empty() && (solution.canonical_repr == default_repr);"
     << std::endl;
  ss << indent << "  if (solution.is_default) { found_default_candidate = true; }" << std::endl;
  ss << indent << "  response.candidate_solutions.push_back(solution);" << std::endl;
  if (!snapshot_move_code.empty()) {
    ss << indent << "  " << snapshot_move_code << std::endl;
  }
  ss << indent << "}" << std::endl;
}
}  // namespace

void TilingLib::GenTopnMeasuredCoreSearch(std::stringstream &ss, const std::string &tiling) const {
  ss << "  PgoConfigRuntimeGuard pgo_config_guard;" << std::endl;
  ss << "  std::vector<AutofuseTilingDataPerf> measured_tiling_datas;" << std::endl;
  ss << "  PgoConfig::Instance().need_change_solver_run = true;" << std::endl;
  ss << "  while (PgoConfig::Instance().pgo_threshold_index < PgoConfig::Instance().pgo_threshold_list_size) {"
     << std::endl;
  ss << "    " << tiling << " cur_search_tiling = search_tiling;" << std::endl;
  ss << "    if (!optiling::PGOByCoreNumSearchTilingKey(measured_tiling_datas, &cur_search_tiling, "
        "measured_aiv_num)) {"
     << std::endl;
  GenTopnSetFailureMessage(ss, "      ", "PGOByCoreNumSearchTilingKey failed");
  ss << "      return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    ++PgoConfig::Instance().pgo_threshold_index;" << std::endl;
  ss << "  }" << std::endl;
}

void TilingLib::GenTopnMeasuredBatchProfiling(std::stringstream &ss, bool use_att_codegen) const {
  ss << "  constexpr int64_t kPgoProfileUnsupported = -13;" << std::endl;
  ss << "  uint64_t workspace_size = 0U;" << std::endl;
  ss << "  for (const auto &candidate : measured_tiling_datas) {" << std::endl;
  ss << "    uint64_t candidate_workspace_size = 0U;" << std::endl;
  ss << "    if (!GetWorkspaceSize(candidate.tiling_data, candidate_workspace_size)) {" << std::endl;
  ss << "      response.error_message = \"GetWorkspaceSize failed for measured topn candidate\";" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    workspace_size = std::max(workspace_size, candidate_workspace_size);" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (measured_tiling_datas.empty()) {" << std::endl;
  GenTopnSetFailureMessage(ss, "    ", "PGOByCoreNumSearchTilingKey returned no candidate");
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  auto measured_candidates = NormalizePgoMeasuredCandidates(std::move(measured_tiling_datas));" << std::endl;
  ss << "  const auto callback_ret = PgoConfig::Instance().batch_callback(PgoConfig::Instance().tensor_args, "
        "PgoConfig::Instance().stream, workspace_size, &measured_candidates);"
     << std::endl;
  ss << "  if (callback_ret == kPgoProfileUnsupported) {" << std::endl;
  ss << "    return callback_ret;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (callback_ret != 0) {" << std::endl;
  GenTopnSetFailureMessage(ss, "    ", "batch profiling callback failed");
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
  const std::string snapshot_move_code = use_att_codegen
                                             ? "response.candidate_solutions.back().final_tiling_selections = "
                                               "std::move(raw_candidate.final_tiling_selections);"
                                             : "";
  GenTopnCollectMeasuredCandidatesForList(ss, "  ", "measured_candidates", snapshot_move_code);
}

void TilingLib::GenTopnAppendMeasuredDefault(std::stringstream &ss, bool use_att_codegen) const {
  ss << "  if (!default_repr.empty() && !found_default_candidate && default_tiling.get_block_dim() != 0U) {"
     << std::endl;
  ss << "    if (PgoConfig::Instance().single_callback == nullptr) {" << std::endl;
  ss << "      response.error_message = \"single profiling callback is not set\";" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    double default_perf = DBL_MAX;" << std::endl;
  ss << "    uint64_t default_workspace = 0U;" << std::endl;
  ss << "    if (!GetWorkspaceSize(default_tiling, default_workspace)) {" << std::endl;
  ss << "      response.error_message = \"GetWorkspaceSize failed for default topn candidate\";" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    const auto callback_ret = PgoConfig::Instance().single_callback(PgoConfig::Instance().tensor_args, "
        "PgoConfig::Instance().stream, default_workspace, &default_tiling, &default_perf);"
     << std::endl;
  ss << "    if (callback_ret != 0 || !std::isfinite(default_perf) || default_perf <= 0.0 || "
        "default_perf >= DBL_MAX) {"
     << std::endl;
  ss << "      response.error_message = \"default topn candidate profiling failed\";" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    response.candidate_solutions.push_back({default_tiling, default_perf, true, default_repr});" << std::endl;
  GenMoveTopnSelectionSnapshots(ss, "    ", use_att_codegen, "default_selections");
  ss << "    found_default_candidate = true;" << std::endl;
  ss << "  }" << std::endl;
  ss << std::endl;
}

void TilingLib::GenTopnSearchTilingKeyCall(std::stringstream &ss,
                                           const ascir::FusedScheduledResult &fused_schedule_result,
                                           const std::string &search_cfg) const {
  ss << "    helper_ret = optiling::PGOSearchTilingKey(raw_candidates, cur_search_tiling, -1, &cur_search_tiling, ";
  ss << "nullptr, ";
  const bool is_single_group = ascgen_utils::IsSingleGroup(fused_schedule_result);
  if (is_single_group) {
    ss << "nullptr, ";
    ss << "0, best_perf, workspace_map, {}, " << search_cfg << ");" << std::endl;
  } else {
    ss << "nullptr, ";
    ss << "0, best_perf, " << search_cfg << ");" << std::endl;
  }
}

void TilingLib::GenTopnSetFailureMessage(std::stringstream &ss, const std::string &indent,
                                         const std::string &reason) const {
  ss << indent << "response.error_message = \"" << reason << "\";" << std::endl;
}

void TilingLib::GenTopnDefaultTiling(std::stringstream &ss, const std::string &tiling, bool use_att_codegen) const {
  ss << "  std::string default_repr;" << std::endl;
  if (use_att_codegen) {
    ss << "  std::vector<FinalTilingSelectionSnapshot> default_selections;" << std::endl;
  }
  ss << "  bool found_default_candidate = false;" << std::endl;
  ss << "  " << tiling << " default_tiling = search_tiling;" << std::endl;
  ss << "  if (" << (use_att_codegen ? "GetTilingCore" : "GetTiling") << "(default_tiling, -1)) {" << std::endl;
  ss << "    default_repr = GetTilingDataRepr(&default_tiling);" << std::endl;
  if (use_att_codegen) {
    ss << "    default_selections = GetFinalTilingSelectionSnapshots();" << std::endl;
  }
  ss << "  } else {" << std::endl;
  ss << "    OP_LOGW(OP_NAME, \"GetTiling failed for default topn config.\");" << std::endl;
  ss << "  }" << std::endl;
}

void TilingLib::GenTopnSearchAndFinalChecks(std::stringstream &ss, const std::string &tiling,
                                            const ascir::FusedScheduledResult &fused_schedule_result,
                                            bool use_measured_perf) const {
  const bool use_att_codegen = UseAttCodegen(fused_schedule_result) && HasFinalTilingObservation(fused_schedule_result);
  if (use_measured_perf) {
    ss << "  if (PgoConfig::Instance().tensor_args == nullptr || PgoConfig::Instance().stream == nullptr || "
          "PgoConfig::Instance().single_callback == nullptr || PgoConfig::Instance().batch_callback == nullptr) {"
       << std::endl;
    ss << "    response.error_message = \"PGO runtime context is not set\";" << std::endl;
    ss << "    return -1;" << std::endl;
    ss << "  }" << std::endl;
    GenTopnMeasuredCoreSearch(ss, tiling);
    GenTopnMeasuredBatchProfiling(ss, use_att_codegen);
    GenTopnAppendMeasuredDefault(ss, use_att_codegen);
  } else {
    ss << "  PgoConfig::Instance().ResetRuntimeOverrides();" << std::endl;
    ss << "  size_t failed_config_count = 0U;" << std::endl;
    GenTopnSearchTilingSetup(ss, tiling, fused_schedule_result);
    GenTopnCollectCandidates(ss, tiling, use_att_codegen);
  }
  ss << "  if (!default_repr.empty() && !found_default_candidate) {" << std::endl;
  ss << "    if (response.error_message.empty()) {" << std::endl;
  GenTopnSetFailureMessage(ss, "      ", "default topn candidate not found");
  ss << "    }" << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  OP_LOGI(OP_NAME, \"GetTopnCandidateSolutions collected %zu candidates\", "
        "response.candidate_solutions.size());"
     << std::endl;
  ss << "  if (response.candidate_solutions.empty()) {" << std::endl;
  ss << "    if (response.error_message.empty()) {" << std::endl;
  GenTopnSetFailureMessage(ss, "      ", "no topn candidate solution found");
  ss << "    }" << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
}

void TilingLib::GenGenerateTopnSolutionsEntry(std::stringstream &ss,
                                              const ascir::FusedScheduledResult &fused_schedule_result,
                                              const std::string &tiling,
                                              const codegen::PgoShapeStringStream &pgo_shape_dim,
                                              const std::string &entry_declaration) const {
  const bool use_att_codegen = UseAttCodegen(fused_schedule_result) && HasFinalTilingObservation(fused_schedule_result);
  ss << entry_declaration << "(";
  ss << pgo_shape_dim.shape_dim_def.str();
  ss << "const std::vector<std::map<std::string, std::string>> &input_configs, int64_t topn, ";
  ss << "std::vector<" << tiling << "> &tiling_datas, std::vector<int64_t> &workspaces, ";
  ss << "std::vector<int64_t> &block_dims, ResLimit *res_limit = nullptr)" << std::endl;
  ss << "{" << std::endl;
  AppendTopnEntryInitialization(ss);
  ss << "  OP_LOGI(OP_NAME, \"GenerateTopnSolutions enter: topn=%ld, input_configs.size=%zu operator=%s\", "
     << "static_cast<long>(topn), input_configs.size(), OP_NAME);" << std::endl;
  ss << "  GetTilingRequest request;" << std::endl;
  (void)fused_schedule_result;  // symbol_values already captured in pgo_shape_dim
  ss << "  request.symbol_values = {" << pgo_shape_dim.shape_dim_use.str() << "};" << std::endl;
  ss << "  if (input_configs.empty()) {" << std::endl;
  ss << "    request.input_configs = nullptr;" << std::endl;
  ss << "  } else {" << std::endl;
  ss << "    request.input_configs = &input_configs;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  request.res_limit = res_limit;" << std::endl;
  ss << "  request.topn = topn;" << std::endl;
  ss << "  GetTilingResponse response;" << std::endl;
  ss << "  if (GetTopnCandidateSolutions(request, response) != 0) {" << std::endl;
  ss << "    if (response.error_message.empty()) { response.error_message = \"unknown topn candidate generation "
        "failure\"; }"
     << std::endl;
  ss << "    OP_LOGE(OP_NAME, \"GenerateTopnSolutions failed: %s\", response.error_message.c_str());" << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  SelectTopnCandidateSolutions(response.candidate_solutions, topn);" << std::endl;
  ss << "  if (response.candidate_solutions.empty()) {" << std::endl;
  ss << "    OP_LOGE(OP_NAME, \"GenerateTopnSolutions failed: no candidate after topn selection.\");" << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
  ss << "  OP_LOGI(OP_NAME, \"SelectTopn: %zu solutions after dedup+sort+truncate (topn=%ld)\", "
     << "response.candidate_solutions.size(), static_cast<long>(topn));" << std::endl;
  ss << "  std::vector<" << tiling << "> export_tilings;" << std::endl;
  ss << "  std::vector<int64_t> export_workspaces;" << std::endl;
  ss << "  std::vector<int64_t> export_block_dims;" << std::endl;
  ss << "  for (const auto &sol : response.candidate_solutions) {" << std::endl;
  ss << "    uint64_t workspace_size = 0U;" << std::endl;
  ss << "    if (!GetWorkspaceSize(sol.tiling_data, workspace_size)) {" << std::endl;
  ss << "      OP_LOGE(OP_NAME, \"GenerateTopnSolutions failed: could not obtain workspace size.\");" << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    if (workspace_size > static_cast<uint64_t>(INT64_MAX)) {" << std::endl;
  ss << "      OP_LOGE(OP_NAME, \"GenerateTopnSolutions failed: workspace size %llu bytes exceeds maximum %llu "
        "bytes.\", "
        "static_cast<unsigned long long>(workspace_size), static_cast<unsigned long long>(INT64_MAX));"
     << std::endl;
  ss << "      return -1;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    export_tilings.push_back(sol.tiling_data);" << std::endl;
  ss << "    export_workspaces.push_back(static_cast<int64_t>(workspace_size));" << std::endl;
  ss << "    export_block_dims.push_back(static_cast<int64_t>(sol.tiling_data.get_block_dim()));" << std::endl;
  ss << "    OP_LOGD(OP_NAME, \"output[%zu]: modeled_perf=%.6f cycles is_default=%d block_dim=%ld "
        "repr_len=%zu\", "
     << "export_tilings.size() - 1, sol.modeled_perf, sol.is_default, "
     << "static_cast<long>(sol.tiling_data.get_block_dim()), sol.canonical_repr.size());" << std::endl;
  ss << "    const std::string &repr = sol.canonical_repr;" << std::endl;
  ss << "    const size_t chunk = 800;" << std::endl;
  ss << "    for (size_t off = 0; off < repr.size(); off += chunk) {" << std::endl;
  ss << "      OP_LOGD(OP_NAME, \"  output[%zu] repr[%zu..%zu]: %.*s\", "
     << "export_tilings.size() - 1, off, std::min(off + chunk, repr.size()), "
     << "static_cast<int>(std::min(chunk, repr.size() - off)), repr.c_str() + off);" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  tiling_datas.swap(export_tilings);" << std::endl;
  ss << "  workspaces.swap(export_workspaces);" << std::endl;
  ss << "  block_dims.swap(export_block_dims);" << std::endl;
  GenTopnTemplateSemanticLogs(ss, use_att_codegen, CountObservationSlots(fused_schedule_result));
  ss << "  return 0;" << std::endl;
  ss << "}" << std::endl;
}

void TilingLib::GenTopnTemplateSemanticLogs(std::stringstream &ss, bool use_att_codegen,
                                            size_t observation_slot_count) const {
  if (!use_att_codegen) {
    return;
  }
  ss << "  if (ShouldEmitFinalTiling()) {" << std::endl;
  ss << "  try {" << std::endl;
  ss << "    FinalTilingObservationContext final_tiling_observation;" << std::endl;
  ss << "    FinalTilingObservationCallGuard final_tiling_observation_guard(final_tiling_observation, true, "
     << observation_slot_count << "U);" << std::endl;
  ss << "    for (size_t output_index = 0U; output_index < response.candidate_solutions.size(); ++output_index) {"
     << std::endl;
  ss << "      auto &solution = response.candidate_solutions[output_index];" << std::endl;
  ss << "      RestoreFinalTilingSelectionSnapshots(solution.final_tiling_selections);" << std::endl;
  ss << "      const auto semantic_infos = optiling::GetTemplateSemanticInfos("
        "solution.tiling_data, solution.final_tiling_selections, static_cast<int64_t>(output_index));"
     << std::endl;
  ss << "      if (semantic_infos.empty()) {" << std::endl;
  ss << "        TemplateSemanticRecord unavailable_record;" << std::endl;
  ss << "        unavailable_record.stage = \"topn_output\";" << std::endl;
  ss << "        unavailable_record.has_output = true;" << std::endl;
  ss << "        unavailable_record.output_index = output_index;" << std::endl;
  ss << "        unavailable_record.semantic_name = \"Unknown\";" << std::endl;
  ss << "        unavailable_record.name_status = \"unavailable\";" << std::endl;
  ss << "        EmitTemplateSemanticRecord(unavailable_record);" << std::endl;
  ss << "        continue;" << std::endl;
  ss << "      }" << std::endl;
  ss << "      for (const auto &info : semantic_infos) {" << std::endl;
  ss << "        std::vector<std::string> semantic_names = info.semantic_names;" << std::endl;
  ss << "        if (semantic_names.empty()) { semantic_names.push_back(info.semantic_name); }" << std::endl;
  ss << "        const std::string name_status = !info.name_status.empty()" << std::endl;
  ss << "                                       ? info.name_status" << std::endl;
  ss << "                                       : (semantic_names.size() > 1U ? \"ambiguous\"" << std::endl;
  ss << "                                          : (semantic_names.front().empty() ? \"unavailable\" : \"\"));"
     << std::endl;
  ss << "        for (size_t semantic_index = 0UL; semantic_index < semantic_names.size(); ++semantic_index) {"
     << std::endl;
  ss << "          TemplateSemanticRecord record;" << std::endl;
  ss << "          record.stage = \"topn_output\";" << std::endl;
  ss << "          record.has_output = true;" << std::endl;
  ss << "          record.output_index = output_index;" << std::endl;
  ss << "          record.has_group = true;" << std::endl;
  ss << "          record.group = info.group;" << std::endl;
  ss << "          record.semantic_index = semantic_index;" << std::endl;
  ss << "          record.semantic_name_count = semantic_names.size();" << std::endl;
  ss << "          record.semantic_name = semantic_names[semantic_index];" << std::endl;
  ss << "          record.name_status = name_status;" << std::endl;
  ss << "          record.has_identity = true;" << std::endl;
  ss << "          record.graph = info.graph;" << std::endl;
  ss << "          record.result = info.result;" << std::endl;
  ss << "          record.tiling_key = info.tiling_key;" << std::endl;
  ss << "          record.template_name = info.template_name;" << std::endl;
  ss << "          EmitTemplateSemanticRecord(record);" << std::endl;
  ss << "        }" << std::endl;
  ss << "      }" << std::endl;
  ss << "    }" << std::endl;
  ss << "  } catch (...) {" << std::endl;
  ss << "    OP_LOGW(OP_NAME, \"TopN tiling log failed.\");" << std::endl;
  ss << "  }" << std::endl;
  ss << "}" << std::endl;
}

std::string TilingLib::GenCandidateSolutionProtocolForInductor(const std::string &tiling,
                                                               bool emit_semantic_infos) const {
  std::stringstream ss;
  ss << "// Candidate solution protocol for Inductor topn selection." << std::endl;
  ss << "struct CandidateSolution {" << std::endl;
  ss << "  " << tiling << " tiling_data;" << std::endl;
  ss << "  double modeled_perf = 0.0;" << std::endl;
  ss << "  bool is_default = false;" << std::endl;
  ss << "  std::string canonical_repr;" << std::endl;
  if (emit_semantic_infos) {
    ss << "  std::vector<FinalTilingSelectionSnapshot> final_tiling_selections{};" << std::endl;
  }
  ss << "};" << std::endl;
  ss << std::endl;
  ss << "struct GetTilingRequest {" << std::endl;
  ss << "  std::vector<int64_t> symbol_values;" << std::endl;
  ss << "  const std::vector<std::map<std::string, std::string>> *input_configs = nullptr;" << std::endl;
  ss << "  ResLimit *res_limit = nullptr;" << std::endl;
  ss << "  int64_t topn = 1;" << std::endl;
  ss << "};" << std::endl;
  ss << std::endl;
  ss << "struct GetTilingResponse {" << std::endl;
  ss << "  std::vector<CandidateSolution> candidate_solutions;" << std::endl;
  ss << "  std::string error_message;" << std::endl;
  ss << "};" << std::endl;
  ss << std::endl;
  return ss.str();
}

void TilingLib::GenDeduplicateCandidateSolutionsPrefix(std::stringstream &ss) const {
  ss << "inline void DeduplicateCandidateSolutions(std::vector<CandidateSolution> &solutions) {" << std::endl;
  ss << "  std::unordered_map<std::string, size_t> repr_to_index;" << std::endl;
  ss << "  std::vector<CandidateSolution> deduplicated;" << std::endl;
  ss << "  deduplicated.reserve(solutions.size());" << std::endl;
  ss << "  for (auto &solution : solutions) {" << std::endl;
  ss << "    if (solution.canonical_repr.empty()) { continue; }" << std::endl;
  ss << "    const auto iter = repr_to_index.find(solution.canonical_repr);" << std::endl;
  ss << "    if (iter == repr_to_index.end()) {" << std::endl;
  ss << "      repr_to_index.emplace(solution.canonical_repr, deduplicated.size());" << std::endl;
  ss << "      deduplicated.push_back(std::move(solution));" << std::endl;
  ss << "      continue;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    auto &kept = deduplicated[iter->second];" << std::endl;
}

void TilingLib::GenDeduplicateCandidateSolutions(std::stringstream &ss) const {
  GenDeduplicateCandidateSolutionsPrefix(ss);
  ss << "    if (!(std::fabs(kept.modeled_perf - solution.modeled_perf) < 1e-8)) {" << std::endl;
  ss << "      OP_LOGW(OP_NAME, \"same repr with different modeled_perf, keep first: kept=%.6f cycles, "
        "current=%.6f cycles, "
        "repr=%s\", "
     << "kept.modeled_perf, solution.modeled_perf, solution.canonical_repr.c_str());" << std::endl;
  ss << "      continue;" << std::endl;
  ss << "    }" << std::endl;
  ss << "    if (!kept.is_default && solution.is_default) {" << std::endl;
  ss << "      kept = std::move(solution);" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  solutions.swap(deduplicated);" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
}

void TilingLib::GenDeduplicateMeasuredCandidateSolutions(std::stringstream &ss) const {
  GenDeduplicateCandidateSolutionsPrefix(ss);
  ss << "    if (kept.modeled_perf > solution.modeled_perf) { kept = std::move(solution); }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  solutions.swap(deduplicated);" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
}

std::string TilingLib::GenTopnSelectorHelpersForInductor() const {
  std::stringstream ss;
  ss << "// Topn selector helpers: default-first, modeled_perf ascending, canonical_repr tiebreak." << std::endl;
  ss << "inline bool CompareCandidateSolution(const CandidateSolution &lhs, const CandidateSolution &rhs) {"
     << std::endl;
  ss << "  if (lhs.is_default != rhs.is_default) { return lhs.is_default; }" << std::endl;
  ss << "  if (lhs.modeled_perf < rhs.modeled_perf || rhs.modeled_perf < lhs.modeled_perf) { return lhs.modeled_perf < "
        "rhs.modeled_perf; }"
     << std::endl;
  ss << "  return lhs.canonical_repr < rhs.canonical_repr;" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
  GenDeduplicateCandidateSolutions(ss);
  ss << "inline void SelectTopnCandidateSolutions(std::vector<CandidateSolution> &solutions, int64_t topn) {"
     << std::endl;
  ss << "  const size_t before_dedup = solutions.size();" << std::endl;
  ss << "  DeduplicateCandidateSolutions(solutions);" << std::endl;
  ss << "  OP_LOGI(OP_NAME, \"DeduplicateCandidateSolutions: %zu -> %zu\", before_dedup, solutions.size());"
     << std::endl;
  ss << "  std::sort(solutions.begin(), solutions.end(), CompareCandidateSolution);" << std::endl;
  ss << "  for (size_t i = 0; i < solutions.size(); ++i) {" << std::endl;
  ss << "    OP_LOGD(OP_NAME, \"sorted[%zu]: modeled_perf=%.6f cycles is_default=%d repr_len=%zu\", "
     << "i, solutions[i].modeled_perf, solutions[i].is_default, solutions[i].canonical_repr.size());" << std::endl;
  ss << "    const std::string &repr = solutions[i].canonical_repr;" << std::endl;
  ss << "    const size_t chunk = 800;" << std::endl;
  ss << "    for (size_t off = 0; off < repr.size(); off += chunk) {" << std::endl;
  ss << "      OP_LOGD(OP_NAME, \"  repr[%zu..%zu]: %.*s\", off, std::min(off + chunk, repr.size()), "
     << "static_cast<int>(std::min(chunk, repr.size() - off)), repr.c_str() + off);" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (topn > 0 && static_cast<int64_t>(solutions.size()) > topn) {" << std::endl;
  ss << "    OP_LOGI(OP_NAME, \"truncate %zu -> %ld\", solutions.size(), static_cast<long>(topn));" << std::endl;
  ss << "    solutions.resize(static_cast<size_t>(topn));" << std::endl;
  ss << "  }" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
  return ss.str();
}

namespace {
void GenMeasuredCandidateDefaultFilter(std::stringstream &ss) {
  ss << R"(
inline void FilterMeasuredCandidatesByDefault(std::vector<CandidateSolution> &solutions) {
  const auto default_solution = std::find_if(solutions.begin(), solutions.end(),
      [](const CandidateSolution &solution) { return solution.is_default; });
  if (default_solution == solutions.end()) { return; }
  const double default_perf = default_solution->modeled_perf;
  solutions.erase(std::remove_if(solutions.begin(), solutions.end(), [default_perf](const CandidateSolution &solution) {
    return !solution.is_default && !(solution.modeled_perf < default_perf);
  }), solutions.end());
}
)" << std::endl;
}
}  // namespace

std::string TilingLib::GenMeasuredTopnSelectorHelpersForInductor() const {
  std::stringstream ss;
  ss << "// Topn selector helpers: measured best first, default fallback second." << std::endl;
  ss << "inline bool CompareCandidateSolution(const CandidateSolution &lhs, const CandidateSolution &rhs) {"
     << std::endl;
  ss << "  if (lhs.modeled_perf < rhs.modeled_perf || rhs.modeled_perf < lhs.modeled_perf) { "
        "return lhs.modeled_perf < rhs.modeled_perf; }"
     << std::endl;
  ss << "  return lhs.canonical_repr < rhs.canonical_repr;" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
  GenDeduplicateMeasuredCandidateSolutions(ss);
  GenMeasuredCandidateDefaultFilter(ss);
  ss << "inline void SelectTopnCandidateSolutions(std::vector<CandidateSolution> &solutions, int64_t topn) {"
     << std::endl;
  ss << "  DeduplicateCandidateSolutions(solutions);" << std::endl;
  ss << "  std::sort(solutions.begin(), solutions.end(), CompareCandidateSolution);" << std::endl;
  ss << "  FilterMeasuredCandidatesByDefault(solutions);" << std::endl;
  ss << "  auto *measured_candidates = PgoConfig::Instance().measured_candidates;" << std::endl;
  ss << "  if (measured_candidates != nullptr) {" << std::endl;
  ss << "    measured_candidates->clear();" << std::endl;
  ss << "    measured_candidates->reserve(solutions.size());" << std::endl;
  ss << "    for (const auto &solution : solutions) {" << std::endl;
  ss << "      measured_candidates->push_back({solution.tiling_data, solution.modeled_perf, {}});" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (topn > 1 && solutions.size() > 1U) {" << std::endl;
  ss << "    const auto default_solution = std::find_if(solutions.begin(), solutions.end()," << std::endl;
  ss << "        [](const CandidateSolution &solution) { return solution.is_default; });" << std::endl;
  ss << "    if (default_solution != solutions.end() && default_solution != solutions.begin()) {" << std::endl;
  ss << "      std::rotate(solutions.begin() + 1, default_solution, default_solution + 1);" << std::endl;
  ss << "    }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  if (topn > 0 && static_cast<int64_t>(solutions.size()) > topn) {" << std::endl;
  ss << "    solutions.resize(static_cast<size_t>(topn));" << std::endl;
  ss << "  }" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
  return ss.str();
}

std::string TilingLib::GenInductorConfigParserForInductor() const {
  std::stringstream ss;
  ss << "// Parse Inductor request configs from interface input." << std::endl;
  ss << "constexpr double kMinUbThreshold = 0.001;" << std::endl;
  ss << "inline bool ParseSearchConfig(const std::map<std::string, std::string> &raw, SearchConfig &out) {"
     << std::endl;
  ss << "  out = SearchConfig();" << std::endl;
  ss << "  auto ub_it = raw.find(\"ub_threshold\");" << std::endl;
  ss << "  if (ub_it != raw.end()) {" << std::endl;
  ss << "    out.ub_threshold_enabled = true;" << std::endl;
  ss << "    try { out.ub_threshold = std::stod(ub_it->second); } catch (...) { return false; }" << std::endl;
  ss << "    if (std::fabs(out.ub_threshold) < 1e-8) { out.ub_threshold = kMinUbThreshold; }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  auto cn_it = raw.find(\"corenum_threshold\");" << std::endl;
  ss << "  if (cn_it != raw.end()) {" << std::endl;
  ss << "    out.corenum_threshold_enabled = true;" << std::endl;
  ss << "    try { out.corenum_threshold = std::stod(cn_it->second); } catch (...) { return false; }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  auto mc_it = raw.find(\"enable_multicore_ub_tradeoff\");" << std::endl;
  ss << "  if (mc_it != raw.end()) {" << std::endl;
  ss << "    if (mc_it->second == \"true\") { out.enable_multicore_ub_tradeoff = true; }" << std::endl;
  ss << "    else if (mc_it->second == \"false\") { out.enable_multicore_ub_tradeoff = false; }" << std::endl;
  ss << "    else { return false; }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  for (const auto &kv : raw) {" << std::endl;
  ss << "    if (kv.first != \"ub_threshold\" && kv.first != \"corenum_threshold\"" << std::endl;
  ss << "        && kv.first != \"enable_multicore_ub_tradeoff\") { return false; }" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return true;" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
  ss << "inline std::vector<SearchConfig> ParseSearchConfigs(" << std::endl;
  ss << "    const std::vector<std::map<std::string, std::string>> &raws) {" << std::endl;
  ss << "  std::vector<SearchConfig> result;" << std::endl;
  ss << "  for (const auto &raw : raws) {" << std::endl;
  ss << "    SearchConfig cfg;" << std::endl;
  ss << "    if (!ParseSearchConfig(raw, cfg)) { return {};" << std::endl;
  ss << "    }" << std::endl;
  ss << "    result.push_back(cfg);" << std::endl;
  ss << "  }" << std::endl;
  ss << "  return result;" << std::endl;
  ss << "}" << std::endl;
  ss << std::endl;
  return ss.str();
}

}  // namespace codegen
