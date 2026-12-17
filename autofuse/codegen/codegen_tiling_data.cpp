/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen_tiling_data.h"
#include "codegen_kernel.h"
#include "codegen_tiling_utils.h"
#include "codegen_bmm_broadcast_tiling.h"
#include <map>
#include <sstream>
#include <iomanip>

#include "common_utils.h"
#include "common/ge_common/debug/log.h"

using namespace ascgen_utils;

namespace {
constexpr uint64_t kMatMulReluOpType = 5U;  // Matches Blaze::Gemm::OP_TYPE_RELU.

bool ShouldProcessDynamicCubeResult(const ascir::FusedScheduledResult &result, bool is_inductor) {
  return is_inductor && ascgen_utils::IsCubeFusedScheduled(result) && !ascgen_utils::IsJustCubeFixpip(result);
}

void AppendCVAutofuseCommonTilingFields(std::stringstream &ss) {
  ss << "    union {\n";
  ss << "        CVAutofuseExternTilingData extern_tiling_data;\n";
  ss << "        struct {\n";
  ss << "            AutofuseTilingData tiling_data;\n";
  ss << "            uint64_t cube_tiling_key;\n";
  ss << "            CVTilingData cv_tiling_data;\n";
  ss << "        };\n";
  ss << "    };\n";
  ss << "    uint32_t stage_size_name;\n";
  ss << "    uint32_t cube_ub_stage_size;\n";
  ss << "    uint32_t cube_m_stage_size;\n";
}

// 生成 GenConstTilingData 入口签名、workspace/block_dim 声明以及 ResLimit 初始化代码。
void AppendConstGenEntryCode(std::stringstream &const_gen_ss, bool cv_inductor, bool ge_cv_broadcast) {
  if (cv_inductor) {
    const_gen_ss << "extern \"C\" const char* GenConstTilingDataWithCoreLimits(char* config_file, int aic_num, "
                    "int aiv_num, int ub_size) {\n";
  } else {
    const_gen_ss << "extern \"C\" const char* GenConstTilingData(char* config_file, int aiv_num, int ub_size) {"
                 << std::endl;
  }
  const_gen_ss << "  uint64_t workspace_size;" << std::endl;
  const_gen_ss << "  uint32_t block_dim;" << std::endl;
  if (!ge_cv_broadcast) {
    const_gen_ss << "  ResLimit limit;" << std::endl;
    const_gen_ss << "  limit.aiv_num = aiv_num;" << std::endl;
    if (cv_inductor) {
      const_gen_ss << "  limit.aic_num = aic_num;\n  limit.ub_size = ub_size;\n";
    } else {
      const_gen_ss << "  limit.ub_size = ub_size - 256;" << std::endl;
    }
  }
}
}  // namespace

codegen::TilingData::TilingData(const std::string &kernel, const std::string &name_class)
    : class_name(name_class), kernel_name(kernel) {}

std::string codegen::TilingData::macros_and_includes = {
    // 不却分是否const
    "#include <stdint.h>\n"
    "#include <vector>\n"
    "#include \"kernel_tiling/kernel_tiling.h\"\n"
    "#define BEGIN_TILING_DATA_DEF_T(name) struct name {\n"
    "#define TILING_DATA_FIELD_DEF_T(type, name) \\\n"
    "  type name; \\\n"
    "  inline void set_##name(type value) { name = value; } \\\n"
    "  inline type get_##name() const { return name; } \\\n"
    "  inline type* get_addr_##name() {return &name;}\n"
    "#define END_TILING_DATA_DEF_T };\n"
    "#define TILING_DATA_FIELD_DEF_T_STRUCT(struct_type, filed_name) \\\n"
    "  struct_type filed_name;\n"};

std::string codegen::TilingData::GenGenTilingDataFieldConstDefFunc() const {
  std::stringstream ss;
  // 支持 uint16_t 类型
  ss << "std::string GenTilingDataFieldConstDefFunc(const std::string &f_name, uint16_t value) {" << std::endl;
  ss << "  std::stringstream ss_mid;" << std::endl;
  ss << "  ss_mid << \"const uint16_t \";" << std::endl;
  ss << "  ss_mid << f_name << \" = \" << std::to_string(value) << \";\" << std::endl;" << std::endl;
  ss << "  return ss_mid.str();" << std::endl;
  ss << "}" << std::endl;

  // 支持 uint32_t 类型
  ss << "std::string GenTilingDataFieldConstDefFunc(const std::string &f_name, uint32_t value) {" << std::endl;
  ss << "  std::stringstream ss_mid;" << std::endl;
  ss << "  ss_mid << \"const uint32_t \";" << std::endl;
  ss << "  ss_mid << f_name << \" = \" << std::to_string(value) << \";\" << std::endl;" << std::endl;
  ss << "  return ss_mid.str();" << std::endl;
  ss << "}" << std::endl;

  // 支持 int64_t 类型
  ss << "std::string GenTilingDataFieldConstDefFunc(const std::string &f_name, int64_t value) {" << std::endl;
  ss << "  std::stringstream ss_mid;" << std::endl;
  ss << "  ss_mid << \"const int64_t \";" << std::endl;
  ss << "  ss_mid << f_name << \" = \" << std::to_string(value) << \";\" << std::endl;" << std::endl;
  ss << "  return ss_mid.str();" << std::endl;
  ss << "}" << std::endl;

  // 支持 uint64_t 类型
  ss << "std::string GenTilingDataFieldConstDefFunc(const std::string &f_name, uint64_t value) {" << std::endl;
  ss << "  std::stringstream ss_mid;" << std::endl;
  ss << "  ss_mid << \"const uint64_t \";" << std::endl;
  ss << "  ss_mid << f_name << \" = \" << std::to_string(value) << \";\" << std::endl;" << std::endl;
  ss << "  return ss_mid.str();" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string codegen::TilingData::GenGenTilingDataFieldConstValueFunc() const {
  std::stringstream ss;
  ss << "std::string GenTilingDataFieldConstValueFunc(uint32_t value) {" << std::endl;
  ss << "  std::stringstream ss_mid;" << std::endl;
  ss << "  ss_mid << std::to_string(value) << std::endl;" << std::endl;
  ss << "  return ss_mid.str();" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string codegen::TilingData::GenConstCommonTilingField(const std::vector<std::string> &tiling_key_fileds,
                                                           const std::vector<ascir::TensorId> &workspace_tensor_id) {
  // const模式
  std::vector<std::string> common_tiling_fileds = {"block_dim"};
  common_tiling_fileds.insert(common_tiling_fileds.end(), tiling_key_fileds.begin(), tiling_key_fileds.end());
  common_tiling_fileds.push_back("ub_size");
  for (auto tId : workspace_tensor_id) {
    common_tiling_fileds.push_back("workspace" + std::to_string(tId));
  }
  std::stringstream ss;
  uint32_t idx = 0U;
  for (auto &field : common_tiling_fileds) {
    std::string field_func_str = GetNameOfGenTilingDataFieldConstDefFunc(field);
    std::string field_func_str_simple = GetNameOfGenTilingDataFieldConstDefFuncSimple(field);
    std::string field_def = field_func_str + "_def";
    pre_var_ss << "  std::string " << field_def << " = " << field_func_str_simple << ";" << std::endl;
    ss << "  " << field_def;
    // 最后一个不加换行，在外面加换行
    if (idx < (common_tiling_fileds.size() - 1U)) {
      ss << std::endl;
    }
    field_var_defs_.push_back(field_def);
    idx++;
  }
  return ss.str();
}

std::string codegen::TilingData::GetCommonTilingField(bool is_group,
                                                      const ascir::FusedScheduledResult &fused_schedule_result) {
  if (!is_group) {
    // 前端 ABI 动态符号集合需在 ProcessSingleGroup/ProcessMultiGroup 的字段定义之前就绪。
    ascgen_utils::CollectDynamicSizeVarNames(fused_schedule_result, dynamic_size_var_names_);
  }
  std::stringstream ss;
  std::vector<ascir::TensorId> workspace_tensor_id = GetWorkspaceTensorIdListInOneScheduleResult(fused_schedule_result);
  // block_dim 与 tiling_key 相邻：二者在根和每个 group 结构体里都紧跟声明。
  std::vector<std::string> tiling_key_fileds;
  if (is_group || ((fused_schedule_result.node_idx_to_scheduled_results.size() == 1) &&
                   (fused_schedule_result.node_idx_to_scheduled_results[0].size() == 1) &&
                   (fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size() == 1))) {
    tiling_key_fileds.push_back("tiling_key");
  } else {
    for (size_t i = 0U; i < fused_schedule_result.node_idx_to_scheduled_results.size(); i++) {
      tiling_key_fileds.push_back("graph" + std::to_string(i) + "_tiling_key");
    }
  }
  if (!const_mode_) {
    // 非const模式
    bool first = true;
    auto add_field = [&ss, &first](const std::string &field_def) {
      if (!first) {
        ss << std::endl;
      }
      ss << "  " << field_def;
      first = false;
    };
    add_field("TILING_DATA_FIELD_DEF_T(uint16_t, block_dim);");
    for (const auto &field : tiling_key_fileds) {
      add_field("TILING_DATA_FIELD_DEF_T(uint16_t, " + field + ");");
    }
    add_field("TILING_DATA_FIELD_DEF_T(uint32_t, ub_size);");
    for (auto tId : workspace_tensor_id) {
      add_field("TILING_DATA_FIELD_DEF_T(uint64_t, workspace" + std::to_string(tId) + ");");
    }
    // 空 fused_schedule_result 时沿用历史的尾随换行（调用方会再补一个换行）。
    if (tiling_key_fileds.empty()) {
      ss << std::endl;
    }
    return ss.str();
  }

  // const模式
  return GenConstCommonTilingField(tiling_key_fileds, workspace_tensor_id);
}

std::string codegen::TilingData::pgo_perf_struct = {
    "struct AutofuseTilingDataPerf {\n"
    "  AutofuseTilingData tiling_data;\n"
    "  double best_perf;\n"
    "  std::vector<FinalTilingSelectionSnapshot> final_tiling_selections;\n"
    "};\n"};

af::Status codegen::TilingData::ProcessCubeFusionResult(ascir::FusedScheduledResult &schedule_result) {
  if (!ascgen_utils::IsFrontendStaticSchedResult(schedule_result) &&
      ascgen_utils::IsCubeUBFusedScheduled(schedule_result) &&
      ascgen_utils::IsCubeCommonFusedScheduled(schedule_result)) {
    GE_ASSERT_SUCCESS(ascgen_utils::ProcessCubeFusionResultDynamic(schedule_result));
  } else if (ascgen_utils::IsCubeUBFusedScheduled(schedule_result)) {
    GE_ASSERT_SUCCESS(ascgen_utils::CreateCVFusionResult(schedule_result));
  } else if (ascgen_utils::IsCubeCommonFusedScheduled(schedule_result)) {
    GE_ASSERT_SUCCESS(ascgen_utils::CreateCVFusionCommonResult(schedule_result));
  }
  return af::SUCCESS;
}

namespace {
void AppendCvStageSizeAccessorForResult(const ascir::FusedScheduledResult &fused_schedule_result,
                                        const ascir::FusedScheduledResult &elemwise_schedule_result, bool is_inductor,
                                        std::stringstream &ss) {
  if (ascgen_utils::IsCubeFusedScheduled(fused_schedule_result) &&
      !elemwise_schedule_result.node_idx_to_scheduled_results.empty() &&
      !elemwise_schedule_result.node_idx_to_scheduled_results[0].empty() &&
      !elemwise_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.empty() &&
      !elemwise_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.empty()) {
    const auto &graph = elemwise_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
    codegen::AppendCvStageSizeAccessor(graph, is_inductor, ss);
  }
}

std::string AppendInductorCvTilingPreamble(const ascir::FusedScheduledResult &fused_schedule_result,
                                           const ascir::FusedScheduledResult &elemwise_schedule_result,
                                           std::stringstream &ss) {
  std::string axis_name;
  if ((elemwise_schedule_result.node_idx_to_scheduled_results.size() > 0U) &&
      (elemwise_schedule_result.node_idx_to_scheduled_results[0].size() > 0U) &&
      (elemwise_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size() > 0U) &&
      (elemwise_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size() > 0U)) {
    auto graph = elemwise_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
    for (auto axis : graph.GetAllAxis()) {
      if (axis->type == ascir::Axis::Type::kAxisTypeTileInner) {
        axis_name = axis->name;
        GELOGD("gen GetCVUBFusionStageSizeName axis name:%s", axis->name.c_str());
        break;
      }
    }
  }

  if (codegen::FindBmmInputView(fused_schedule_result) != nullptr) {
    ss << "#define CV_BMM_INPUT_VIEW 1\n";
    if (!ascgen_utils::IsFrontendStaticSchedResult(fused_schedule_result)) {
      ss << "#define CV_DYNAMIC_BMM_INPUT_VIEW 1\n";
    }
  }
  return axis_name;
}
}  // namespace

std::string codegen::TilingData::Generate(const ascir::FusedScheduledResult &fused_schedule_result, bool is_inductor) {
  std::stringstream ss;
  std::stringstream ss1;  // ss1 是最外层的tilingData结构体定义
  std::stringstream ss2;  // ss1 是最内层的子tilingData结构体定义

  ss << "#ifndef __" << this->kernel_name << "_Tiling_Data_H__" << std::endl;
  ss << "#define __" << this->kernel_name << "_Tiling_Data_H__" << std::endl;
  ss << macros_and_includes << std::endl;

  auto generate_footer = [this, &ss, &ss1, &ss2]() {
    ss1 << this->ClassEnd() << std::endl << std::endl;
    ss << ss2.str() << ss1.str();
    std::string input_type = this->kernel_name + this->class_name;
    if (input_type != "AutofuseTilingData") {
      ss << "using AutofuseTilingData = " << input_type << ";" << std::endl;
    }
    ss << ascgen_utils::GenFinalTilingSelectionSnapshotSnippet();
    ss << pgo_perf_struct;
    ss << "#endif" << std::endl;
  };
  if (ascgen_utils::IsJustCubeFixpip(fused_schedule_result) && !is_inductor) {
    GE_ASSERT(fused_schedule_result.node_idx_to_scheduled_results.size() == 1U,
              "Cube Fixpip results count=%zu, expect 1.", fused_schedule_result.node_idx_to_scheduled_results.size());
    GE_ASSERT(fused_schedule_result.node_idx_to_scheduled_results[0].size() == 1U,
              "Cube Fixpip scheduled_results count=%zu, expect 1.",
              fused_schedule_result.node_idx_to_scheduled_results[0].size());
    GE_ASSERT(fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size() == 1U,
              "Cube Fixpip schedule groups count=%zu, expect 1.",
              fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size());
    ss1 << this->ClassBegin(this->kernel_name, this->class_name) << std::endl;
    ss1 << GetCommonTilingField(false, fused_schedule_result) << std::endl;
    GE_ASSERT_SUCCESS(
        this->ProcessSingleGroup(fused_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0], ss1));
    GELOGI("TilingCaseId:ProcessSingleGroup");
    generate_footer();
    return ss.str();
  }
  ascir::FusedScheduledResult elemwise_schedule_result = fused_schedule_result;
  if (ShouldProcessDynamicCubeResult(fused_schedule_result, is_inductor)) {
    GE_ASSERT_SUCCESS(ascgen_utils::ProcessCubeFusionResultDynamic(elemwise_schedule_result));
  } else {
    GE_ASSERT_SUCCESS(ProcessCubeFusionResult(elemwise_schedule_result));
  }
  CommonOutputReusePlan::PreserveShapeVars(fused_schedule_result, elemwise_schedule_result);

  ss1 << this->ClassBegin(this->kernel_name, this->class_name) << std::endl;
  ss1 << GetCommonTilingField(false, elemwise_schedule_result) << std::endl;

  if ((elemwise_schedule_result.node_idx_to_scheduled_results.size() == 1U) &&
      (elemwise_schedule_result.node_idx_to_scheduled_results[0].size() == 1U) &&
      (elemwise_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups.size() == 1U)) {
    GE_ASSERT_SUCCESS(
        this->ProcessSingleGroup(elemwise_schedule_result.node_idx_to_scheduled_results[0][0].schedule_groups[0], ss1));
    GELOGI("TilingCaseId:ProcessSingleGroup");
  } else {
    for (size_t i = 0U; i < elemwise_schedule_result.node_idx_to_scheduled_results.size(); i++) {
      auto scheduled_results = elemwise_schedule_result.node_idx_to_scheduled_results[i];
      for (size_t j = 0U; j < scheduled_results.size(); j++) {
        GE_ASSERT_SUCCESS(this->ProcessMultiGroup(j, i, scheduled_results[j].schedule_groups, ss1, ss2));
        GELOGD("TilingCaseId:ProcessMultiGroup");
      }
    }
  }
  AppendCvStageSizeAccessorForResult(fused_schedule_result, elemwise_schedule_result, is_inductor, ss);
  generate_footer();
  if (ascgen_utils::IsCubeFusedScheduled(fused_schedule_result) && is_inductor) {
    bool is_batch = false;
    bool is_conv = false;
    std::string input_type;
    std::string output_type;
    ascgen_utils::MatMulAttr matmul_attr;
    GE_ASSERT_SUCCESS(
        ascgen_utils::GetCubeInfo(fused_schedule_result, is_batch, is_conv, input_type, output_type, matmul_attr),
        "Failed to get cube info from FusedScheduledResult");
    const auto axis_name = AppendInductorCvTilingPreamble(fused_schedule_result, elemwise_schedule_result, ss);
    if (is_batch) {
      ss << codegen::kCvBatchBroadcastTilingDef;
    }
    ss << "#ifndef DYNAMIC_MM_TILING_DATA\n"
       << "#define DYNAMIC_MM_TILING_DATA\n"
       << "#include \"arch35/mat_mul_tiling_data.h\"\n"
       << "#define CV_TILING_MAX_SIZE(lhs, rhs) ((lhs) > (rhs) ? (lhs) : (rhs))\n"
       << "#define MATMUL_TILING_DATA_STORAGE_SIZE \\\n"
       << "    CV_TILING_MAX_SIZE(sizeof(MatMulV3TilingDataCopy), \\\n"
       << "    CV_TILING_MAX_SIZE(sizeof(BatchMatMulV3TilingData), \\\n"
       << "    CV_TILING_MAX_SIZE(sizeof(BatchMatMulV3BasicTilingData), \\\n"
       << "    CV_TILING_MAX_SIZE(sizeof(BatchMatMulV3IterBatchBasicTilingData), \\\n"
       << "    CV_TILING_MAX_SIZE(sizeof(BatchMatMulV3MergeBatchBasicTilingData), \\\n"
       << "    CV_TILING_MAX_SIZE(sizeof(BatchMatMulToMulBasicTilingData), "
          "sizeof(MatMulV3KEqZeroBasicTilingData)))))))\n"
       << "struct CVTilingData {\n"
       << "    uint8_t fusion_mode; // 0:ub; 1:safety; 2:relu fixpipe\n"
       << "    uint8_t ub_mode; // 0:no db; 1:db\n"
       << "    uint8_t cv_aic_num;\n"
       << "    uint8_t cv_aiv_num;\n"
       << "    uint64_t cv_vec_wss;\n"
       << "    uint8_t mix_mode;\n"
       << "#ifdef CV_BMM_INPUT_VIEW\n"
       << "    bool materialize_b;\n"
       << "    uint64_t b_workspace_offset; // Relative to native Cube workspace, after vector workspace.\n"
       << "#ifdef CV_DYNAMIC_BMM_INPUT_VIEW\n"
       << "    uint64_t b_input_shape[3];\n"
       << "#endif\n"
       << "#endif\n"
       << "};\n"
       << "#define CV_TILING_ALIGN_UP(value, align) ((((value) + (align) - 1) / (align)) * (align))\n"
       << "template <typename MatmulTilingT>\n"
       << "struct CVAutofuseUbTilingDataT {\n"
       << "    static constexpr size_t kMatmulTilingBytes = CV_TILING_ALIGN_UP(sizeof(MatmulTilingT), 8);\n"
       << "    uint32_t stage_size_name;\n"
       << "    uint32_t cube_ub_stage_size;\n"
       << "    uint32_t cube_m_stage_size;\n"
       << "    alignas(8) uint8_t matmul_tiling_data[kMatmulTilingBytes];\n"
       << "};\n"
       << "template <typename MatmulTilingT>\n"
       << "struct CVAutofuseTilingDataT {\n"
       << "    static constexpr size_t kMatmulTilingBytes = CV_TILING_ALIGN_UP(sizeof(MatmulTilingT), 8);\n"
       << "    AutofuseTilingData tiling_data;\n"
       << "    uint64_t cube_tiling_key;\n"
       << "    CVTilingData cv_tiling_data;\n"
       << "    uint32_t stage_size_name;\n"
       << "    uint32_t cube_ub_stage_size;\n"
       << "    uint32_t cube_m_stage_size;\n"
       << "    alignas(8) uint8_t matmul_tiling_data[kMatmulTilingBytes];\n"
       << "};\n"
       << "struct CVAutofuseExternTilingData {\n"
       << "    AutofuseTilingData tiling_data;\n"
       << "    uint64_t cube_tiling_key;\n"
       << "    CVTilingData cv_tiling_data;\n"
       << "};\n"
       << "struct CVAutofuseUbTilingData {\n";

    ss << "    uint32_t stage_size_name;\n";
    ss << "    uint32_t cube_ub_stage_size;\n";
    ss << "    uint32_t cube_m_stage_size;\n";
    ss << "    alignas(8) uint8_t matmul_tiling_data[MATMUL_TILING_DATA_STORAGE_SIZE];\n";

    ss << "};\n"
       << "struct CVAutofuseTilingData {\n";

    AppendCVAutofuseCommonTilingFields(ss);
    ss << "    alignas(8) uint8_t matmul_tiling_data[MATMUL_TILING_DATA_STORAGE_SIZE];\n";

    ss << "};\n"
       << "#define INDUCTOR_CV_FUSION\n"
       << "#define INDUCTOR_TILING_DATA\n"
       << "#define STAGE_SIZE_NAME " << axis_name << "_size\n"
       << "#define DTYPE_X1 " << input_type << "\n"
       << "#define DTYPE_X2 " << input_type << "\n"
       << "#define DTYPE_Y " << output_type << "\n"
       << "#define DTYPE_BIAS " << output_type << "\n"
       << "#define OP_TYPE_RELU_VALUE "
       << ((matmul_attr.has_relu != 0 && FindInductorFixpipeReluCube(fused_schedule_result).impl != nullptr)
               ? kMatMulReluOpType
               : 0U)
       << "\n";
    if (!is_conv) {
      AppendCvPlatformSelectionDefs(ss, fused_schedule_result, matmul_attr);
    }
    if (const_mode_) {
      ss << "template <typename T>\n"
         << "T convert_from_bytes(const uint8_t *bytes) {\n"
         << "  T value;\n"
         << "  __builtin_memcpy(&value, bytes, sizeof(T));\n"
         << "  return value;\n"
         << "}\n";
      ss << "#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \\\n"
         << "const tiling_struct tiling_data = convert_from_bytes<tiling_struct>(kConstMatmulTilingBytes); \n"
         << "#define GET_TILING_DATA_WITH_STRUCT_PTR(tiling_struct, tiling_data, tiling_arg) \\\n"
         << "const tiling_struct tiling_data = convert_from_bytes<tiling_struct>(kConstMatmulTilingBytes); \n";
      ss << "#define INDUCTOR_CONST_TILING_DATA\n";
      ss << "constexpr CVAutofuseTilingData kConstTilingData = {};\n";
    } else {
      ss << "#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \\\n"
         << "const tiling_struct &tiling_data = *reinterpret_cast<const tiling_struct "
            "*>(&((tiling_arg).matmul_tiling_data)); \n"
         << "#define GET_TILING_DATA_WITH_STRUCT_PTR(tiling_struct, tiling_data, tiling_arg) \\\n"
         << "const tiling_struct &tiling_data = *reinterpret_cast<const tiling_struct "
            "*>(&((tiling_arg).matmul_tiling_data)); \n";
    }
    ss << "#endif\n";
  }
  return ss.str();
}

std::string codegen::TilingData::ClassBegin(const std::string &begin_kernel_name,
                                            const std::string &begin_class_name) const {
  std::stringstream ss;
  ss << "BEGIN_TILING_DATA_DEF_T(" << begin_kernel_name << begin_class_name << ")";
  return ss.str();
}

std::string codegen::TilingData::DataFieldDefine(ascir::SizeVar &size) const {
  const std::string name = std::string(size.expr.Str().get());
  // 是否动态以前端 ABI 符号集合（GetFrontendShapeVars + !IsConstExpr）为准，不再按命名推断。
  const bool is_dynamic = dynamic_size_var_names_.count(name) != 0U;
  const char *field_type = is_dynamic ? "int64_t" : "uint32_t";
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF_T(" << field_type << ", " << name << ");";
  return ss.str();
}

std::string codegen::TilingData::DataFieldConstDefine(ascir::SizeVar &size) {
  std::stringstream ss;

  std::string field = std::string(size.expr.Str().get());
  std::string field_func_str = GetNameOfGenTilingDataFieldConstDefFunc(field);
  std::string field_func_str_simple = GetNameOfGenTilingDataFieldConstDefFuncSimple(field);
  std::string field_def = field_func_str + "_def";
  pre_var_ss << "  std::string " << field_def << " = " << field_func_str_simple << ";" << std::endl;
  ss << field_def;
  field_var_defs_.push_back(field_def);

  return ss.str();
}

std::string codegen::TilingData::StructDataFiledDefine(const std::string &type_name,
                                                       const std::string &filed_name) const {
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF_T_STRUCT(" << type_name << ", " << filed_name << ");";
  return ss.str();
}

std::string codegen::TilingData::ClassEnd() const {
  std::stringstream ss;
  ss << "END_TILING_DATA_DEF_T;";
  return ss.str();
}

std::string codegen::TilingData::ClassRegister() {
  std::stringstream ss;
  ss << "REGISTER_TILING_DATA_CLASS(" << this->kernel_name << ", " << this->class_name << ")";
  return ss.str();
}

af::Status codegen::TilingData::GetApiTilingDataName(const ascir::NodeView &node,
                                                     std::vector<std::string> &api_tiling_data_names) {
  // transpose api tiling data包含的字段：
  // param0, param1, param2, ... param17
  const std::vector<std::string> transpose_params = {"param0",  "param1",  "param2",  "param3",  "param4",  "param5",
                                                     "param6",  "param7",  "param8",  "param9",  "param10", "param11",
                                                     "param12", "param13", "param14", "param15", "param16", "param17"};
  const std::vector<std::string> pad_params = {"srcHeight",
                                               "srcWidth",
                                               "srcOriWidth",
                                               "widthWithoutLastBlock",
                                               "blocksPerRow",
                                               "heightTiling",
                                               "heightFractal",
                                               "heightFractalTail",
                                               "mainLoopOffset",
                                               "tailBlockOffset",
                                               "tmpBuffer1BlockNum",
                                               "tmpBuffer1RowNum",
                                               "tmpBuffer2Offset",
                                               "widthTiling",
                                               "widthFractal",
                                               "widthFractalTail",
                                               "widthFractalTailAlingned",
                                               "brcbTiling",
                                               "brcbFractal",
                                               "brcbFractalTail",
                                               "maxRepeatTimes",
                                               "brcbTilingRepeatTimes",
                                               "brcbTilingRepeatTimesTail",
                                               "brcbFractalTailRepeatTimes",
                                               "brcbFractalTailRepeatTimesTail",
                                               "reserved"};
  std::map<std::string, std::vector<std::string>> node_with_api_tiling = {{"Transpose", transpose_params},
                                                                          {"Pad", pad_params}};
  auto it = node_with_api_tiling.find(node->GetType());
  if (it == node_with_api_tiling.end()) {
    GELOGE(af::FAILED, "not supported const api tilingdata node type:%s.", node->GetType().c_str());
    return af::FAILED;
  }

  api_tiling_data_names.assign(it->second.begin(), it->second.end());
  return af::SUCCESS;
}

std::string codegen::TilingData::ConstApiTilingDataFiledDefine(std::string &type_name, std::string &field_name,
                                                               const ascir::NodeView &node) {
  std::vector<std::string> node_with_api_tiling;
  if (GetApiTilingDataName(node, node_with_api_tiling) != af::SUCCESS) {
    return "";
  }

  std::stringstream ss;
  bool is_first = true;
  for (auto &param : node_with_api_tiling) {
    std::string param_func_str = GetNameOfGenTilingDataFieldConstDefFunc(param);
    std::string param_func_str_simple = GetNameOfGenTilingDataFieldConstValueFuncSimple(param);
    std::string param_def = param_func_str + "_field_def";
    pre_var_ss << "  std::string " << param_def << " = " << param_func_str_simple << ";" << std::endl;
    field_var_defs_.push_back(param_def);

    if (is_first) {
      ss << "const " << type_name << " " << field_name << " = {" << param_def;
      is_first = false;
    } else {
      ss << ", " << param_def;
    }
  }

  ss << "};" << std::endl;
  return ss.str();
}

af::Status codegen::TilingData::AddApiTilingData(const af::AscGraph &graph, std::stringstream &ss,
                                                 uint32_t tiling_case_id) {
  // 兜底：同一 impl graph 内若存在重名节点（例如多个消费者各自插入的同名 Pad），
  // 由节点名派生的 api tiling 字段会重复声明，导致 host tiling 代码编译失败。
  // 注意：const 模式下除 struct 成员外，还会为每个字段生成一份
  // "GenTilingDataValue_<field>_<param>_field_def" 全局变量，
  // 因此必须在调用 ConstApiTilingDataFiledDefine 之前整体跳过。
  // 跳过仅对"同身份"的等价重复安全：身份 = 原始节点名 + tiling 类型 + tiling 值指纹
  // （输入/输出的 dtype、repeats、轴序）。指纹相同则 tiling 值必然相同（值由 shape/dtype 决定，
  // 与名字无关），共享字段安全；att 层 node_name_to_api_code 按节点名只保留一份 invoke。
  // 而节点名重复（AddNode 不查重）或 GenValidName 归一化撞名（如 a/b 与 a_b）时，
  // 名字不足以证明值相同，共享字段属运行期数据错误，必须显性失败而非静默跳过。
  std::map<std::string, std::string> emitted_api_fields;  // field -> 节点身份
  for (const auto &emitted_field : const_tiling_data_field) {
    emitted_api_fields[emitted_field] = "";
  }
  for (const auto &node : graph.GetAllNodes()) {
    std::string device_type_name;
    std::string host_type_name;
    std::string field_name;
    if (af::SUCCESS == GetApiTilingTypeName(node, device_type_name) &&
        (af::SUCCESS == GetApiTilingFieldName(node, field_name))) {
      host_type_name = "optiling::" + device_type_name;
      field_name = field_name + "_" + std::to_string(tiling_case_id);
      const std::string node_identity =
          node->GetName() + "|" + device_type_name + "|" + ascgen_utils::GenApiTilingValueFingerprint(node);
      const auto emitted_iter = emitted_api_fields.find(field_name);
      if (emitted_iter != emitted_api_fields.end()) {
        GE_ASSERT_TRUE(emitted_iter->second == node_identity,
                       "Duplicate api tiling field [%s] from node [%s] type [%s] conflicts with identity [%s].",
                       field_name.c_str(), node->GetNamePtr(), device_type_name.c_str(), emitted_iter->second.c_str());
        GELOGW("Duplicate api tiling field [%s] from node [%s], skip emitting it again.", field_name.c_str(),
               node->GetNamePtr());
        continue;
      }
      emitted_api_fields[field_name] = node_identity;
      const_tiling_data_field.push_back(field_name);

      if (const_mode_) {
        std::string host_api_tiling_data_def = this->ConstApiTilingDataFiledDefine(device_type_name, field_name, node);
        ss << "  " << host_api_tiling_data_def << std::endl;
      } else {
        std::string dev_api_tiling_data_def = this->StructDataFiledDefine(device_type_name, field_name);
        ss << "  " << dev_api_tiling_data_def << std::endl;
      }
      ConstTilingDataFieldPopBack();
    }
  }
  return af::SUCCESS;
}

void codegen::TilingData::GetTqueAndTbufId(const af::AscGraph &graph, std::set<int64_t> &q_ids,
                                           std::set<int64_t> &b_ids) {
  for (auto node : graph.GetAllNodes()) {
    for (auto out : node->outputs()) {
      int64_t q_id = out->attr.que.id;
      int64_t b_id = out->attr.buf.id;
      if (q_ids.find(q_id) == q_ids.end()) {
        q_ids.insert(q_id);
      }
      if (b_ids.find(b_id) == b_ids.end()) {
        b_ids.insert(b_id);
      }
    }
  }
}

void codegen::TilingData::GetTmpBufName(const af::AscGraph &graph, std::set<int64_t> &b_ids) {
  for (auto node : graph.GetAllNodes()) {
    for (auto &tmp_buffer : node->attr.tmp_buffers) {
      GELOGD("Get tmp buffer [%ld, %s] for node %s.", tmp_buffer.buf_desc.life_time_axis_id,
             tmp_buffer.buf_desc.size.Str().get(), node->GetNamePtr());
      if (tmp_buffer.id == -1L) {
        continue;
      }
      b_ids.insert(tmp_buffer.id);
    }
  }
}

void codegen::TilingData::GenTqueTbufTmpBufFunc(const std::set<int64_t> &q_ids, const std::set<int64_t> &b_ids,
                                                std::stringstream &ss) {
  for (const auto &q_id : q_ids) {
    if (q_id < 0) {
      continue;
    }
    std::string field_def =
        const_mode_ ? this->TqueOrTbufDataFieldConstDefine(q_id, "q") : this->TqueOrTbufDataFieldDefine(q_id, "q");
    ss << "  " << field_def << std::endl;
  }
  for (const auto &b_id : b_ids) {
    if (b_id < 0) {
      continue;
    }
    std::string field_def =
        const_mode_ ? this->TqueOrTbufDataFieldConstDefine(b_id, "b") : this->TqueOrTbufDataFieldDefine(b_id, "b");
    ss << "  " << field_def << std::endl;
  }
}

af::Status codegen::TilingData::ProcessSingleGroup(const ascir::ScheduleGroup &schedule_group, std::stringstream &ss) {
  std::unordered_set<std::string> size_var_names;
  std::set<int64_t> q_ids;
  std::set<int64_t> b_ids;
  for (size_t i = 0U; i < schedule_group.impl_graphs.size(); i++) {
    auto &graph = schedule_group.impl_graphs[i];
    for (auto size : graph.GetAllSizeVar()) {
      if (size->expr.IsConstExpr()) {
        continue;
      }
      if (size_var_names.find(std::string(size->expr.Str().get())) == size_var_names.end()) {
        std::string field_def = const_mode_ ? this->DataFieldConstDefine(*size) : this->DataFieldDefine(*size);
        ss << "  " << field_def << std::endl;
        size_var_names.emplace(std::string(size->expr.Str().get()));
      }
    }
    GetTqueAndTbufId(graph, q_ids, b_ids);
    GetTmpBufName(graph, b_ids);
    GE_ASSERT_SUCCESS(AddApiTilingData(graph, ss, i));
    GELOGD("TilingCaseId:ProcessSingleGroup, tilingcaseNum:%zu", schedule_group.impl_graphs.size());
  }
  for (const auto &var : schedule_group.runtime_shape_vars) {
    if (size_var_names.emplace(std::string(var.Str().get())).second) {
      ascir::SizeVar size(var);
      ss << "  " << (const_mode_ ? DataFieldConstDefine(size) : DataFieldDefine(size)) << std::endl;
    }
  }
  GenTqueTbufTmpBufFunc(q_ids, b_ids, ss);
  return af::SUCCESS;
}

af::Status codegen::TilingData::ProcessMultiGroup(uint64_t pos, const int graph_id,
                                                  const std::vector<ascir::ScheduleGroup> &schedule_groups,
                                                  std::stringstream &ss1, std::stringstream &ss2) {
  for (uint64_t i = 0; i < schedule_groups.size(); i++) {
    std::stringstream struct_name;
    struct_name << "AscGraph" << std::to_string(graph_id) << "Schedule";
    std::stringstream struct_name_tail;
    struct_name_tail << "Result" << std::to_string(pos) << "G" << std::to_string(i);
    struct_name << struct_name_tail.str();
    std::string filed_name =
        "graph" + std::to_string(graph_id) + "_" + CamelToLowerSneak(struct_name_tail.str() + this->class_name);
    ss1 << "  " << this->StructDataFiledDefine(struct_name.str() + this->class_name, filed_name) << std::endl;
    const_tiling_data_field.push_back(filed_name);
    std::unordered_set<std::string> size_var_names;
    ss2 << this->ClassBegin(struct_name.str(), this->class_name) << std::endl;
    ss2 << GetCommonTilingField(true, ascir::FusedScheduledResult()) << std::endl;

    std::set<int64_t> q_ids;
    std::set<int64_t> b_ids;
    for (uint32_t j = 0; j < schedule_groups[i].impl_graphs.size(); j++) {
      auto &graph = schedule_groups[i].impl_graphs[j];
      for (auto size : graph.GetAllSizeVar()) {
        if (size->expr.IsConstExpr()) {
          continue;
        }
        if (size_var_names.find(std::string(size->expr.Str().get())) == size_var_names.end()) {
          std::string field_def = const_mode_ ? this->DataFieldConstDefine(*size) : this->DataFieldDefine(*size);
          ss2 << "  " << field_def << std::endl;
          size_var_names.emplace(std::string(size->expr.Str().get()));
        }
      }
      GetTqueAndTbufId(graph, q_ids, b_ids);
      GetTmpBufName(graph, b_ids);
      GE_ASSERT_SUCCESS(AddApiTilingData(graph, ss2, j));
      GELOGD("TilingCaseId:ProcessMultiGroup, i_%zu, i_num:%zu, j_%u, j_num:%zu", i, schedule_groups.size(), j,
             schedule_groups[i].impl_graphs.size());
    }
    for (const auto &var : schedule_groups[i].runtime_shape_vars) {
      if (size_var_names.emplace(std::string(var.Str().get())).second) {
        ascir::SizeVar size(var);
        ss2 << "  " << (const_mode_ ? DataFieldConstDefine(size) : DataFieldDefine(size)) << std::endl;
      }
    }
    GenTqueTbufTmpBufFunc(q_ids, b_ids, ss2);
    ss2 << this->ClassEnd() << std::endl;
    ConstTilingDataFieldPopBack();
    ss2 << std::endl;
  }
  return af::SUCCESS;
}

std::string codegen::TilingData::GenStringReplaceFunc() const {
  std::stringstream ss;
  ss << "void replaceSubstring(std::string& ori_str, ";
  ss << "const std::string& old_sub_str, ";
  ss << "const std::string& new_sub_str) {" << std::endl;
  ss << "  size_t pos = ori_str.find(old_sub_str);" << std::endl;
  ss << "  if (pos != std::string::npos) {" << std::endl;
  ss << "    ori_str.replace(pos, old_sub_str.length(), new_sub_str);" << std::endl;
  ss << "  }" << std::endl;
  ss << "}" << std::endl;

  return ss.str();
}

std::string codegen::TilingData::GenConstGenResultReplace() const {
  std::stringstream ss;

  for (const auto &field_var : field_var_defs_) {
    ss << "  replaceSubstring(tiling_data_const_gen_result, \"" << field_var << "\"," << field_var << ");" << std::endl;
  }

  return ss.str();
}

void codegen::TilingData::ConstTilingDataFieldPopBack() {
  if (const_tiling_data_field.size() > 0) {
    const_tiling_data_field.pop_back();
  } else {
    // todo: tilingData的生成过程中遇错终止, 此处是内部逻辑错误，先打印一条Error日志
    GELOGE(af::FAILED, "The const_tiling_data_field is empty.");
  }
}

std::string codegen::TilingData::GenCVConstTilingData(const std::string &tiling_data_struct_name,
                                                      bool is_inductor_scene) {
  std::stringstream ss;

  if (is_inductor_scene) {
    // Inductor场景：调用AutofuseTiling获取CVAutofuseTilingData
    ss << "  // Call AutofuseTiling to get CV tiling data" << std::endl;
    ss << "  int64_t result = AutofuseTiling(&" << tiling_data_struct_name << ", &workspace_size, &block_dim, &limit);"
       << std::endl;
    ss << "  if (result != 0) {" << std::endl;
    ss << "    OP_LOGE(OP_NAME, \"AutofuseTiling failed: %ld\", result);" << std::endl;
    ss << "    return \"\";" << std::endl;
    ss << "  }" << std::endl;
    ss << std::endl;

    ss << "  // matmul_tiling_data: serialize to byte array" << std::endl;
    ss << "  std::vector<uint8_t> g_matmul_tiling_bytes;" << std::endl;
    ss << "  g_matmul_tiling_bytes.resize(sizeof(" << tiling_data_struct_name << ".matmul_tiling_data));" << std::endl;
    ss << "  std::memcpy(g_matmul_tiling_bytes.data(), &" << tiling_data_struct_name << ".matmul_tiling_data, sizeof("
       << tiling_data_struct_name << ".matmul_tiling_data));" << std::endl;
  } else {
    // 非Inductor场景：原有逻辑，调用AutofuseTilingWithConfig
    ss << "  set_g_basen_basem_align(basen_basem_align);" << std::endl;
    ss << "  OP_LOGI(OP_NAME, \"basen_basem_align=%d, basen_align=%d, set_g_basen_basem_align=%d\", ";
    ss << "basen_basem_align, basen_align, get_g_basen_basem_align());" << std::endl;
    ss << "  auto ret = AutofuseTilingWithConfig(config_file, &" << tiling_data_struct_name;
    ss << ", &workspace_size, &block_dim, ";
    ss << "&limit, 0);" << std::endl;
    ss << "  if (ret == -1) {" << std::endl;
    ss << "    uint32_t basen_basem_align_tmp = (uint32_t)basen_basem_align;" << std::endl;
    ss << "    // ub_size must be greater than basen_basem_align_tmp" << std::endl;
    ss << "    limit.ub_size = limit.ub_size - basen_basem_align_tmp * cube_output_type_size;" << std::endl;
    ss << "    set_g_basen_basem_align(basen_align);" << std::endl;
    ss << "    OP_LOGI(OP_NAME, \"set_g_basen_basem_align=%d, ub_size=%u\", get_g_basen_basem_align(), ub_size);"
       << std::endl;
    ss << "    ret = AutofuseTilingWithConfig(config_file, &" << tiling_data_struct_name;
    ss << ", &workspace_size, &block_dim, ";
    ss << "&limit, 1);" << std::endl;
    ss << "    if (ret == -1) {" << std::endl;
    ss << "      OP_LOGE(OP_NAME, \"AutofuseTilingWithConfig fallback failed: %ld\", ret);" << std::endl;
    ss << "      return \"\";" << std::endl;
    ss << "    }" << std::endl;
    ss << "  }" << std::endl;
  }

  return ss.str();
}

// GenCVConstReplace: 执行CV字段的替换（必须在raw string赋值之后调用）
std::string codegen::TilingData::GenCVConstReplace(const std::string &tiling_data_struct_name) {
  std::stringstream ss;

  // matmul_tiling_data bytes are also used by GET_TILING_DATA_WITH_STRUCT.
  ss << "  // Replace kConstTilingData with complete CV const values" << std::endl;
  ss << "  std::stringstream matmul_bytes_ss;" << std::endl;
  ss << "  for (size_t i = 0; i < g_matmul_tiling_bytes.size(); ++i) {" << std::endl;
  ss << "    if (i > 0) matmul_bytes_ss << \", \";" << std::endl;
  ss << "    matmul_bytes_ss << \"0x\" << std::hex << std::setw(2) << std::setfill('0') << "
        "(int)g_matmul_tiling_bytes[i];"
     << std::endl;
  ss << "  }" << std::endl;
  ss << "  std::string matmul_bytes = matmul_bytes_ss.str();" << std::endl;
  ss << "  std::string matmul_global = \"static constexpr unsigned char kConstMatmulTilingBytes[\" + "
        "std::to_string(g_matmul_tiling_bytes.size()) + \"] = {\" + matmul_bytes + \"};\\n\";"
     << std::endl;
  ss << "  std::stringstream k_const_tiling_data_ss;" << std::endl;
  ss << "  k_const_tiling_data_ss << \"constexpr CVAutofuseTilingData kConstTilingData = "
        "{{CVAutofuseExternTilingData{{}, \";"
     << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint64_t)" << tiling_data_struct_name
     << ".cube_tiling_key) << \", {\";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".cv_tiling_data.fusion_mode) << \", \";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".cv_tiling_data.ub_mode) << \", \";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".cv_tiling_data.cv_aic_num) << \", \";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".cv_tiling_data.cv_aiv_num) << \", \";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".cv_tiling_data.cv_vec_wss) << \", \";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".cv_tiling_data.mix_mode);" << std::endl;
  ss << "#ifdef CV_BMM_INPUT_VIEW\n";
  ss << "  k_const_tiling_data_ss << \", \" << (" << tiling_data_struct_name
     << ".cv_tiling_data.materialize_b ? \"true\" : \"false\");" << std::endl;
  ss << "  k_const_tiling_data_ss << \", \" << std::to_string(" << tiling_data_struct_name
     << ".cv_tiling_data.b_workspace_offset);" << std::endl;
  ss << "#endif\n";
  ss << "  k_const_tiling_data_ss << \"}}}, \";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".stage_size_name) << \", \";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".cube_ub_stage_size) << \", \";" << std::endl;
  ss << "  k_const_tiling_data_ss << std::to_string((uint32_t)" << tiling_data_struct_name
     << ".cube_m_stage_size) << \", {\";" << std::endl;
  ss << "  k_const_tiling_data_ss << matmul_bytes << \"}};\";" << std::endl;
  ss << "  replaceSubstring(tiling_data_const_gen_result, " << std::endl;
  ss << "    \"constexpr CVAutofuseTilingData kConstTilingData = {};\", " << std::endl;
  ss << "    k_const_tiling_data_ss.str());" << std::endl;
  ss << "  replaceSubstring(tiling_data_const_gen_result, " << std::endl;
  ss << "    \"#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg)\", " << std::endl;
  ss << "    matmul_global + \"#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg)\");"
     << std::endl;

  return ss.str();
}

// 按场景生成 tiling 调用主体代码：CV 广播、Cube 融合、普通场景三分支。
void codegen::TilingData::AppendConstGenSceneBody(std::stringstream &global_pre_def_ss, std::stringstream &const_gen_ss,
                                                  const ascir::FusedScheduledResult &fused_schedule_result,
                                                  bool is_inductor_scene, bool ge_cv_broadcast,
                                                  const std::string &tiling_data_struct_name) {
  if (ge_cv_broadcast) {
    global_pre_def_ss
        << "static int64_t SelectCvBroadcastTiling(char *, int, int, AutofuseTilingData &, uint64_t &, uint32_t &, "
           "bool &, uint32_t &);\n";
    const_gen_ss << "  bool non_db = false;\n"
                 << "  uint32_t selected_rows = 0U;\n"
                 << "  const auto selected_case = SelectCvBroadcastTiling(config_file, aiv_num, ub_size, "
                 << tiling_data_struct_name << ", workspace_size, block_dim, non_db, selected_rows);\n"
                 << "  if (selected_case < 0) {return \"\";}\n";
  } else if (IsCubeFusedScheduled(fused_schedule_result)) {
    const_gen_ss << GenCVConstTilingData(tiling_data_struct_name, is_inductor_scene);
  } else {
    // A dynamic-shape graph takes its frontend shape vars as leading uint32 parameters of
    // AutofuseTilingWithConfig; the const tiling has no runtime sizes, so zeros keep the entry
    // consistent with the signature (the runtime tiling carries the real sizes).
    const_gen_ss << "  auto ret = AutofuseTilingWithConfig(config_file, ";
    for (const auto &var : GetFrontendShapeVars(fused_schedule_result)) {
      if (!var.IsConstExpr()) {
        const_gen_ss << "0U, ";
      }
    }
    const_gen_ss << "&" << tiling_data_struct_name;
    if (is_inductor_scene) {
      const_gen_ss << ", &workspace_size, &block_dim, nullptr);" << std::endl;
    } else {
      const_gen_ss << ", &workspace_size, &block_dim, &limit);" << std::endl;
    }
    const_gen_ss << "  if (ret != 0) {" << std::endl;
    const_gen_ss << "    OP_LOGE(OP_NAME, \"AutofuseTilingWithConfig failed: %ld\", ret);" << std::endl;
    const_gen_ss << "    return \"\";" << std::endl;
    const_gen_ss << "  }" << std::endl;
  }
}

// 常量模式下生成前置函数并产出 tiling data 字符串，CV+inductor 场景前后维护 tiling_data 字段栈。
std::string codegen::TilingData::GenerateConstFieldData(const ascir::FusedScheduledResult &fused_schedule_result,
                                                        bool is_inductor_scene) {
  pre_func_ss << GenGenTilingDataFieldConstDefFunc() << std::endl;
  pre_func_ss << GenGenTilingDataFieldConstValueFunc() << std::endl;

  // CV+inductor: AutofuseTilingData fields are inside tiling_data member of CVAutofuseTilingData
  // Push "tiling_data" so field paths become TilingDataValue.tiling_data.xxx
  if (IsCubeFusedScheduled(fused_schedule_result) && is_inductor_scene) {
    const_tiling_data_field.push_back("tiling_data");
  }

  std::string g_str = Generate(fused_schedule_result, is_inductor_scene);

  // Pop "tiling_data" after Generate
  if (IsCubeFusedScheduled(fused_schedule_result) && is_inductor_scene) {
    ConstTilingDataFieldPopBack();
  }
  return g_str;
}

// GenerateConst生成的信息放在tiling func .cpp中
std::string codegen::TilingData::GenerateConst(const ascir::FusedScheduledResult &fused_schedule_result,
                                               bool is_inductor_scene) {
  if (!IsStaticSchedResult(fused_schedule_result)) {
    return "";
  }

  const_mode_ = true;
  // 生成GenConstTilingData, GenConstTilingData实现对tilingfunc的调用得到的tilingData为初值，初始化生成的常量TilingData
  std::stringstream ss;
  std::stringstream global_pre_def_ss;
  std::stringstream const_gen_ss;

  global_pre_def_ss << "std::string tiling_data_const_gen_result;" << std::endl;
  std::string tiling_data_struct_name = "TilingDataValue";
  const_tiling_data_field.push_back(tiling_data_struct_name);

  // 根据场景定义正确的变量类型：CV fusion场景使用CVAutofuseTilingData，普通场景使用AutofuseTilingData
  if (IsCubeFusedScheduled(fused_schedule_result) && is_inductor_scene) {
    global_pre_def_ss << "CVAutofuseTilingData " << tiling_data_struct_name << ";" << std::endl << std::endl;
  } else {
    global_pre_def_ss << "AutofuseTilingData " << tiling_data_struct_name << ";" << std::endl << std::endl;
  }

  global_pre_def_ss << GenStringReplaceFunc() << std::endl;  // 生成一个字符串替换接口

  const bool cv_inductor = IsCubeFusedScheduled(fused_schedule_result) && is_inductor_scene;
  const bool ge_cv_broadcast = !is_inductor_scene && ascir::HasCvBroadcast(fused_schedule_result);
  AppendConstGenEntryCode(const_gen_ss, cv_inductor, ge_cv_broadcast);
  AppendConstGenSceneBody(global_pre_def_ss, const_gen_ss, fused_schedule_result, is_inductor_scene, ge_cv_broadcast,
                          tiling_data_struct_name);

  std::string g_str = GenerateConstFieldData(fused_schedule_result, is_inductor_scene);

  global_pre_def_ss << pre_func_ss.str() << std::endl;  // 一些前置函数定义放在前面,

  const_gen_ss << pre_var_ss.str() << std::endl;  // 前置函数的调用，生成"const声明"放在这里
  const_gen_ss << "  tiling_data_const_gen_result = R\"(" << g_str << ")\";" << std::endl;

  const_gen_ss << GenConstGenResultReplace() << std::endl;
  if (ge_cv_broadcast) {
    const_gen_ss << "  tiling_data_const_gen_result += \"\\n#define CV_UB_CASE_ID \" + "
                    "std::to_string(selected_case) + \"\\n\";\n";
    if (UseCvNRowBatch(fused_schedule_result)) {
      const_gen_ss << "  tiling_data_const_gen_result += \"\\n#define CV_N_ROW_CAPACITY \" + "
                      "std::to_string(selected_rows) + \"\\n\";\n";
    }
  }

  // CV-specific const tiling data replacement
  if (IsCubeFusedScheduled(fused_schedule_result) && is_inductor_scene) {
    const_gen_ss << GenCVConstReplace(tiling_data_struct_name) << std::endl;
  }
  const_gen_ss << "  return tiling_data_const_gen_result.c_str();" << std::endl;
  const_gen_ss << "}" << std::endl;
  if (cv_inductor) {
    const_gen_ss << "extern \"C\" const char* GenConstTilingData(char* config_file, int aiv_num, int ub_size) {\n"
                    "  return GenConstTilingDataWithCoreLimits(config_file, 0, aiv_num, ub_size);\n}\n";
  }
  ConstTilingDataFieldPopBack();

  ss << global_pre_def_ss.str();
  ss << const_gen_ss.str() << std::endl;

  const_mode_ = false;
  return ss.str();
}

std::string codegen::TilingData::GenTingDataField(std::string field_name) const {
  if (!const_mode_) {
    return "";
  }

  std::stringstream ss;
  for (const auto &field : const_tiling_data_field) {
    ss << field << ".";
  }
  ss << field_name;

  return ss.str();
}

std::string codegen::TilingData::GetNameOfGenTilingDataFieldConstDefFunc(const std::string field_name) const {
  if (!const_mode_) {
    return "";
  }

  std::stringstream ss;
  ss << "Gen";
  for (const auto &field : const_tiling_data_field) {
    ss << field << "_";
  }
  ss << field_name << "_field_DeclareFunc";

  return ss.str();
}

std::string codegen::TilingData::GetNameOfGenTilingDataFieldConstDefFuncSimple(const std::string field_name) const {
  if (!const_mode_) {
    return "";
  }

  std::string complete_fields = GenTingDataField(field_name);
  std::stringstream ss;
  ss << "GenTilingDataFieldConstDefFunc(\"" << field_name << "\", " << complete_fields << ")";
  return ss.str();
}

std::string codegen::TilingData::GetNameOfGenTilingDataFieldConstValueFuncSimple(const std::string field_name) const {
  if (!const_mode_) {
    return "";
  }

  std::string complete_fields = GenTingDataField(field_name);
  std::stringstream ss;
  ss << "GenTilingDataFieldConstValueFunc(" << complete_fields << ")";
  return ss.str();
}

std::string codegen::TilingData::DataFieldConstDefine(const std::string &buf_name) {
  std::stringstream ss;
  std::string field = buf_name + "_size";
  std::string field_func_str = GetNameOfGenTilingDataFieldConstDefFunc(field);
  std::string field_func_str_simple = GetNameOfGenTilingDataFieldConstDefFuncSimple(field);
  std::string field_def = field_func_str + "_def";
  pre_var_ss << "  std::string " << field_def << " = " << field_func_str_simple << ";" << std::endl;
  ss << field_def;
  field_var_defs_.push_back(field_def);

  return ss.str();
}

std::string codegen::TilingData::TqueOrTbufDataFieldDefine(int64_t index, const std::string &que_or_buf) const {
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF_T(uint32_t, " << que_or_buf << std::to_string(index) << "_size);";
  return ss.str();
}

std::string codegen::TilingData::TqueOrTbufDataFieldConstDefine(int64_t index, const std::string &que_or_buf) {
  return DataFieldConstDefine(que_or_buf + std::to_string(index));
}

std::string codegen::TilingData::TmpBufDataFieldDefine(const std::string &tmp_tbuf_name) const {
  std::stringstream ss;
  ss << "TILING_DATA_FIELD_DEF_T(uint32_t, " << tmp_tbuf_name << "_size);";
  return ss.str();
}

std::string codegen::TilingData::TmpBufDataFieldConstDefine(const std::string &tmp_tbuf_name) {
  return DataFieldConstDefine(tmp_tbuf_name);
}
