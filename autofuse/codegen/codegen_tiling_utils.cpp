/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen_tiling_utils.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "common_utils.h"
#include "common/platform_context.h"
#include "optimize/platform/platform_factory.h"
#include "optimize/pre_process/pre_process.h"

#include <cstdint>
#include <algorithm>
#include <limits>

namespace codegen {
std::vector<ge::Expression> GetCvBroadcastOutputShape(const ascir::FusedScheduledResult &result) {
  std::vector<ge::Expression> output_shape;
  ascir::AnyCvUbGraph(result, [&output_shape](const ascir::ImplGraph &graph) {
    for (const auto &node : graph.GetAllNodes()) {
      const auto shape = ascir::GetCvBroadcastShape(*node);
      if (shape.size() == 2UL) {
        output_shape = shape;
        return true;
      }
    }
    return false;
  });
  return output_shape;
}

namespace {
bool HasFixpipeRelu(const ascir::ImplGraph &graph, bool is_inductor) {
  if (!is_inductor && !ascgen_utils::IsCubeType(graph)) {
    return false;
  }
  for (const auto &node : graph.GetAllNodes()) {
    if (!is_inductor) {
      ascgen_utils::MatMulAttr attr;
      const auto &type = node->GetType();
      if ((type == af::ascir_op::MatMul::Type || type == af::ascir_op::MatMulBias::Type ||
           type == af::ascir_op::BatchMatMul::Type || type == af::ascir_op::BatchMatMulBias::Type) &&
          ascgen_utils::ParseMatmulAttr(node, attr) == af::SUCCESS && attr.has_relu != 0) {
        return true;
      }
      continue;
    }
    bool enabled = false;
    if (af::AttrUtils::GetBool(node->GetOpDesc(), af::pre_process::kInductorFixpipeReluAttr, enabled) && enabled) {
      return true;
    }
  }
  return false;
}
}  // namespace

FixpipeReluCube FindFixpipeReluCube(const ascir::FusedScheduledResult &fused, bool is_inductor) {
  if (fused.output_nodes.size() != 1U || fused.node_idx_to_scheduled_results.size() != 1U ||
      !ascgen_utils::IsCubeCommonFusedScheduled(fused) || FindBmmInputView(fused) != nullptr) {
    return {};
  }
  const auto &results = fused.node_idx_to_scheduled_results.front();
  for (size_t result_index = 0U; result_index < results.size(); ++result_index) {
    if (results[result_index].cube_type != ascir::CubeTemplateType::kCommon) {
      continue;
    }
    const auto &groups = results[result_index].schedule_groups;
    for (size_t group_index = 0U; group_index < groups.size(); ++group_index) {
      const auto &graphs = groups[group_index].impl_graphs;
      const auto impl = std::find_if(graphs.begin(), graphs.end(), [is_inductor](const ascir::ImplGraph &graph) {
        return HasFixpipeRelu(graph, is_inductor);
      });
      if (impl != graphs.end()) {
        return {&(*impl), 0U, result_index, group_index};
      }
    }
  }
  return {};
}

FixpipeReluCube FindInductorFixpipeReluCube(const ascir::FusedScheduledResult &fused) {
  return FindFixpipeReluCube(fused, true);
}

bool CvBasicMatMulNeedsVectorRelu(const ascir::FusedScheduledResult &fused, bool &is_batch) {
  bool is_conv = false;
  std::string input_type;
  std::string output_type;
  // FP32 Basic without full load can split K on device even when the key says BASIC.
  if (ascgen_utils::GetCubeInfo(fused, is_batch, is_conv, input_type, output_type) != af::SUCCESS) {
    is_batch = false;
    return true;
  }
  return !is_conv && (input_type.empty() || input_type == "float");
}

std::string GenCvFixpipeReluKeyExpr(const ascir::FusedScheduledResult &fused) {
  std::string expr = kCvFixpipeReluKeyExpr;
  bool is_batch = false;
  if (CvBasicMatMulNeedsVectorRelu(fused, is_batch)) {
    expr += " && (key & ~0x50LL) != 1";
  }
  // On-the-fly IterBatch and MergeBatch support ReLU on writeback.
  if (is_batch) {
    expr = "((" + expr + ") || (key & ~0x50LL) == 257 || (key & ~0x50LL) == 258 || (key & ~0x50LL) == 769)";
  }
  return expr;
}

std::string GenCvStageSizeExpr(const af::Expression &size, const std::string &tiling_data) {
  // Match ProcessSingleGroup/ProcessMultiGroup: constants are not serialized.
  if (size.IsConstExpr()) {
    return af::SymbolicUtils::AsNumerDenomToString(size);
  }
  return tiling_data + "." + size.Str().get();
}

// Preserve the existing first-inner (Inductor) / last-inner (GE) selection.
void AppendCvStageSizeAccessor(const af::AscGraph &graph, bool first_inner, std::stringstream &ss) {
  af::Expression stage_size = af::Symbol(0);
  for (const auto &axis : graph.GetAllAxis()) {
    if (axis->type == ascir::Axis::kAxisTypeTileInner) {
      stage_size = axis->size;
      if (first_inner) {
        break;
      }
    }
  }
  ss << "#define GET_CV_STAGE_SIZE(tiling_data) ";
  if (stage_size.IsConstExpr()) {
    // Keep the argument used even when the budget is folded to a constant.
    ss << "(static_cast<void>(tiling_data), " << GenCvStageSizeExpr(stage_size, "") << ")\n";
  } else {
    ss << GenCvStageSizeExpr(stage_size, "(tiling_data)") << "\n";
  }
}

ge::AscNodePtr GetBmmInputView(const ge::AscNodePtr &node) {
  if (node == nullptr || node->GetType() != "BatchMatMul" || node->GetInDataNodesSize() != 2U) {
    return nullptr;
  }
  const auto input = node->GetInDataAnchor(1);
  if (input == nullptr || input->GetPeerOutAnchor() == nullptr) {
    return nullptr;
  }
  const auto load = std::dynamic_pointer_cast<ge::AscNode>(input->GetPeerOutAnchor()->GetOwnerNode());
  if (load == nullptr || load->GetType() != "Load" || load->GetInDataNodesSize() != 1U ||
      (*load->GetInDataNodes().begin())->GetType() != "Data") {
    return nullptr;
  }
  const auto &attr = load->outputs[0].attr;
  if (attr.repeats.size() != 3U || attr.strides.size() != 3U ||
      !std::all_of(attr.repeats.begin(), attr.repeats.end() - 1, [](const af::Expression &dim) {
        int64_t value = 0;
        return !dim.GetConstValue(value) || value > 1;
      })) {
    return nullptr;
  }
  int64_t batch = 0;
  int64_t n = 0;
  (void)attr.repeats[0].GetConstValue(batch);
  if (attr.repeats[2].GetConstValue(n) && n <= 0) {
    return nullptr;
  }
  const auto type_bytes = af::GetSizeByDataType(attr.dtype);
  // Leave at least two rows in each 64 KiB prologue buffer.
  constexpr int64_t kMaxInputRowBytes = 32 * 1024;
  if (type_bytes <= 0 ||
      (n > 0 && (n > kMaxInputRowBytes / type_bytes ||
                 (batch > 0 && (batch - 1) > std::numeric_limits<uint32_t>::max() / (n * type_bytes))))) {
    return nullptr;
  }
  if ((n != 1 && af::SymbolicUtils::StaticCheckEq(attr.strides[2], af::sym::kSymbolOne) != af::TriBool::kTrue) ||
      af::SymbolicUtils::StaticCheckEq(attr.strides[0], attr.repeats[2]) != af::TriBool::kTrue ||
      af::SymbolicUtils::StaticCheckEq(attr.strides[1], attr.repeats[0] * attr.repeats[2]) != af::TriBool::kTrue) {
    return nullptr;
  }
  return load;
}

ge::AscNodePtr FindBmmInputView(const ascir::FusedScheduledResult &fused) {
  if (!ascgen_utils::IsCubeFusedScheduled(fused) || ascgen_utils::IsConv2DFusedScheduled(fused)) {
    return nullptr;
  }
  for (const auto &results : fused.node_idx_to_scheduled_results) {
    for (const auto &result : results) {
      for (const auto &group : result.schedule_groups) {
        for (const auto &graph : group.impl_graphs) {
          for (const auto &node : graph.GetAllNodes()) {
            const auto load = GetBmmInputView(node);
            if (load != nullptr) {
              return load;
            }
          }
        }
      }
    }
  }
  return nullptr;
}

bool IsRegisterBmmInputPackSupported() {
  const auto impl = ascgen_utils::GetAscIrCodegenImpl("Transpose");
  return impl != nullptr && impl->GetApiCallName() == "TransposeRegApiCall";
}

bool CanPackBmmInput(const ge::AscNodePtr &view) {
  if (view == nullptr || !IsRegisterBmmInputPackSupported()) {
    return false;
  }
  const auto &attr = view->outputs[0].attr;
  int64_t n = 0;
  const auto bytes = af::GetSizeByDataType(attr.dtype);
  return attr.repeats.size() == 3U && (!attr.repeats.back().GetConstValue(n) || n == 1) &&
         (bytes == sizeof(int16_t) || bytes == sizeof(int32_t));
}

using namespace ascgen_utils;

bool UseVvWorkspaceBase(const ascir::FusedScheduledResult &result) {
  if (ascgen_utils::IsCubeFusedScheduled(result)) {
    return false;
  }
  const auto *platform = optimize::PlatformFactory::GetInstance().GetPlatform();
  return platform != nullptr && platform->GetPlatformConfig().use_vv_workspace_base;
}

bool UseGeMatmulSsbuf(const ascir::FusedScheduledResult &result) {
  if (!ascgen_utils::IsCubeFusedScheduled(result) || ascgen_utils::IsConv2DFusedScheduled(result)) {
    return false;
  }
  const auto *platform = optimize::PlatformFactory::GetInstance().GetPlatform();
  return platform != nullptr && platform->GetPlatformConfig().use_matmul_ssbuf;
}

std::string GetMixedCvKernelTaskType(bool is_conv) {
  std::string npu_arch;
  ge::PlatformContext::GetInstance().GetCurrentPlatformString(npu_arch);
  if (is_conv ? npu_arch == "5102" : (npu_arch == "9201" || npu_arch == "9202")) {
    return kKernelTaskTypeMixAICOneOne;
  }
  return kKernelTaskTypeMixAICOneTwo;
}

std::string GetKernelTaskType(const ascir::FusedScheduledResult &schedule_results) {
  return GetKernelTaskType(schedule_results, false);
}

std::string GetKernelTaskType(const ascir::FusedScheduledResult &schedule_results, bool is_inductor) {
  if (ascgen_utils::IsJustCubeFixpip(schedule_results)) {
    // A non-contiguous B input needs an AIV materialization prologue even
    // when the epilogue itself consists only of the native Cube kernel.
    return is_inductor && FindBmmInputView(schedule_results) != nullptr ? GetMixedCvKernelTaskType(false)
                                                                        : kKernelTaskTypeAICOnly;
  }
  if (ascgen_utils::IsCubeFusedScheduled(schedule_results)) {
    return GetMixedCvKernelTaskType(ascgen_utils::IsConv2DFusedScheduled(schedule_results));
  }
  return schedule_results.workspace_nodes.size() != 0 ? kKernelTaskTypeMixAIVOneZero : kKernelTaskTypeAIVOnly;
}

namespace {
void AppendCvCoreLimitNormalizer(std::stringstream &ss, bool aic_only, bool is_conv) {
  ss << R"(
// Resource limits are resolved before either tiler assigns work.
inline bool NormalizeCvCoreLimit(uint32_t &aic_num, uint32_t &aiv_num,
                                 uint32_t platform_aic, uint32_t platform_aiv,
)";
  ss << "                                 bool mixed = " << (is_conv ? "true" : "false") << ") {\n";
  ss << R"(
  const uint32_t aic_limit = aic_num == 0U ? platform_aic : std::min(aic_num, platform_aic);
  const uint32_t aiv_limit = aiv_num == 0U ? platform_aiv : std::min(aiv_num, platform_aiv);
)";
  if (aic_only) {
    ss << "  (void)mixed;\n  aic_num = aic_limit;\n  aiv_num = aiv_limit;\n  return aic_num != 0U;\n}\n";
  } else {
    ss << R"(
  if (!mixed) {
    aic_num = aic_limit;
    aiv_num = aiv_limit;
    if (aic_num == 0U || aiv_num == 0U) {
      OP_LOGE(OP_NAME, "Invalid AutoFuse CV tiling core limits, got Cube=%u, Vector=%u.", aic_num, aiv_num);
      return false;
    }
    return true;
  }
  const uint32_t groups = std::min(aic_limit, aiv_limit / kCvTaskRatio);
  if (groups == 0U) {
    OP_LOGE(OP_NAME, "AutoFuse MIX_1_%u requires Cube >= 1 and Vector >= %u, got Cube=%u, Vector=%u.",
            kCvTaskRatio, kCvTaskRatio, aic_limit, aiv_limit);
    return false;
  }
  aic_num = groups;
  aiv_num = groups * kCvTaskRatio;
  return true;
}
)";
  }
}

void AppendCvCoreLimitExport(std::stringstream &ss, bool aic_only, bool is_conv) {
  ss << R"(

// GE also tiles static CV nodes after compilation. Export the actual kernel ratio
// so that its Cube and Vector tilers use the same resource budget.
extern "C" bool GetCvCoreLimits(uint32_t *aic_num, uint32_t *aiv_num, uint32_t *task_ratio) {
)";
  if (aic_only) {
    ss << "  const bool mixed = false;\n";
  } else if (!is_conv) {
    ss << "#ifdef CUBE_TILING_KEY\n"
          "  const bool mixed = !is_cv_safety_aiv_only_mode(CUBE_TILING_KEY);\n"
          "#else\n  const bool mixed = false;\n#endif\n";
  } else {
    ss << "  const bool mixed = true;\n";
  }
  ss << R"(
  if (aic_num == nullptr || aiv_num == nullptr || task_ratio == nullptr) {
    return false;
  }
  const uint32_t platform_aic = *aic_num;
  const uint32_t platform_aiv = *aiv_num;
#if defined(CV_COMPILED_AIC_LIMIT) && defined(CV_COMPILED_AIV_LIMIT)
  // Static native tiling is baked into device code. GE's second tiling must
  // retain the compilation budget instead of restoring physical core counts.
  *aic_num = CV_COMPILED_AIC_LIMIT;
  *aiv_num = CV_COMPILED_AIV_LIMIT;
#endif
  if (!NormalizeCvCoreLimit(*aic_num, *aiv_num, platform_aic, platform_aiv, mixed)) {
    return false;
  }
  *task_ratio = kCvTaskRatio;
  return true;
}
)";
}
}  // namespace

void AppendCvCoreLimitHelperDefs(std::stringstream &ss, const ascir::FusedScheduledResult &result, bool is_inductor) {
  const auto kernel_type = GetKernelTaskType(result, is_inductor);
  const bool aic_only = kernel_type == kKernelTaskTypeAICOnly;
  const bool is_conv = ascgen_utils::IsConv2DFusedScheduled(result);
  const auto mixed_kernel_type = aic_only ? GetMixedCvKernelTaskType(is_conv) : kernel_type;
  const uint32_t task_ratio = mixed_kernel_type == kKernelTaskTypeMixAICOneOne ? 1U : 2U;
  ss << "#include <mutex>\n";
  ss << "constexpr uint32_t kCvTaskRatio = " << task_ratio << "U;\n";
  AppendCvCoreLimitNormalizer(ss, aic_only, is_conv);
  AppendCvCoreLimitExport(ss, aic_only, is_conv);
}

namespace {
// Native key: Tensor API (2), BroadcastBatch (5), without transpose bits.
constexpr int64_t kTensorBroadcastBatchTilingKey = 1282;
constexpr int64_t kMatMulEmuBf16x9TilingKey = 0x8002;

const std::vector<int64_t> &CvSafetyAivOnlyKeys(bool is_batch) {
  static const std::vector<int64_t> batch_keys{513, 8193};
  static const std::vector<int64_t> matmul_keys{8193,  8209,  8257,  8273,  12289, 12305,
                                                12353, 12369, 16385, 16401, 16449, 16465};
  return is_batch ? batch_keys : matmul_keys;
}

void AppendCvSafetyAivOnlyModeDef(std::stringstream &ss, bool is_batch, bool is_device) {
  ss << "static inline " << (is_device ? "__aicore__ " : "")
     << "constexpr bool is_cv_safety_aiv_only_mode(int64_t tiling_key) {" << std::endl;
  ss << "    switch (tiling_key) {" << std::endl;
  for (const auto key : CvSafetyAivOnlyKeys(is_batch)) {
    ss << "      case " << key << ":" << std::endl;
  }
  ss << "        return true;" << std::endl;
  ss << "      default:" << std::endl;
  ss << "        return false;" << std::endl;
  ss << "    }" << std::endl;
  ss << "}" << std::endl;
}

void AppendCvSafetyBlockIdxScheduledModeDef(std::stringstream &ss, bool is_batch, bool is_device) {
  ss << "static inline " << (is_device ? "__aicore__ " : "")
     << "constexpr bool is_cv_safety_blockidx_scheduled_mode(int64_t tiling_key) {" << std::endl;
  // Native Stream-K must notify paired AIVs even on AICs with no MM task.
  // Keep every launched AIC in the native mixed kernel without changing its usedCoreNum.
  ss << "    const int64_t model = (tiling_key >> 12) & 0xF;" << std::endl;
  ss << "    if ((model == 1 || model == 7) && is_cv_safety_mix_mode(tiling_key)) { return true; }" << std::endl;
  if (is_batch) {
    ss << "    if ((tiling_key & ~0xF0LL) == " << kTensorBroadcastBatchTilingKey << "LL) {" << std::endl;
    ss << "      return true;" << std::endl;
    ss << "    }" << std::endl;
  }
  if (!is_batch) {
    // Native BF16x9 splits/merges on AIV and synchronizes all launched AIC/AIV cores.
    ss << "    if ((tiling_key & ~0xF0LL) == " << kMatMulEmuBf16x9TilingKey << "LL) { return true; }" << std::endl;
  }
  ss << "    switch (tiling_key) {" << std::endl;
  if (is_batch) {
    for (auto key : {257, 273, 321, 337, 769, 785, 833, 849, 2097409, 2097425, 2097473, 2097489}) {
      ss << "      case " << key << ":" << std::endl;
      ss << "      case " << (key + 1) << ":" << std::endl;  // Tensor API uses the same block-index scheduling.
    }
    ss << "        return true;" << std::endl;
  }
  ss << "      default:" << std::endl;
  ss << "        return false;" << std::endl;
  ss << "    }" << std::endl;
  ss << "}" << std::endl;
}

void AppendCvSafetyMixModeDef(std::stringstream &ss, bool is_batch, bool is_device) {
  ss << "static inline " << (is_device ? "__aicore__ " : "")
     << "constexpr bool is_cv_safety_mix_mode(int64_t tiling_key) {" << std::endl;
  if (!is_batch) {
    // Native BF16x9 splits/merges on AIV and synchronizes all launched AIC/AIV cores.
    ss << "    if ((tiling_key & ~0xF0LL) == " << kMatMulEmuBf16x9TilingKey << "LL) { return true; }" << std::endl;
  }
  ss << "    switch (tiling_key) {" << std::endl;
  if (is_batch) {
    for (auto key :
         {513, 4097, 4113, 4161, 4177, 8193, 2097409, 2097425, 2097473, 2097489, 2101249, 2101265, 2101313, 2101329}) {
      ss << "      case " << key << ":" << std::endl;
      ss << "      case " << (key + 1) << ":" << std::endl;
    }
  } else {
    for (auto key :
         {4097,    4113,    4161,    4177,    8193,    8209,    8257,    8273,    12289,   12305,   12353,
          12369,   16385,   16401,   16449,   16465,   28673,   28689,   28737,   28753,   1048577, 1048593,
          1048641, 1048657, 1179649, 1179665, 1179713, 1179729, 2097153, 2097169, 2097217, 2097233, 2101249,
          2101265, 2101313, 2101329, 2125825, 2125841, 2125889, 2125905, 2228225, 2228241, 2228289, 2228305}) {
      ss << "      case " << key << ":" << std::endl;
      ss << "      case " << (key + 1) << ":" << std::endl;
    }
  }
  ss << "        return true;" << std::endl;
  ss << "      default:" << std::endl;
  ss << "        return false;" << std::endl;
  ss << "    }" << std::endl;
  ss << "}" << std::endl;
}
}  // namespace

void AppendCvBaseAlignHelperDefs(std::stringstream &ss) {
  ss << std::endl;
  ss << "static int32_t g_basen_basem_align = 0;" << std::endl << std::endl;
  ss << "int32_t get_g_basen_basem_align() {" << std::endl;
  ss << "  return g_basen_basem_align;" << std::endl;
  ss << "}" << std::endl << std::endl;
  ss << "void set_g_basen_basem_align(int32_t value) {" << std::endl;
  ss << "  g_basen_basem_align = value;" << std::endl;
  ss << "}" << std::endl;
}

void AppendCvPlatformSelectionDefs(std::stringstream &ss, const ascir::FusedScheduledResult &fused,
                                   const ascgen_utils::MatMulAttr &attr) {
  const auto b_view = FindBmmInputView(fused);
  int64_t input_n = 0;
  const bool may_normalize_unit_n =
      b_view != nullptr && (!b_view->outputs[0].attr.repeats.back().GetConstValue(input_n) || input_n == 1);
  const bool avoid_tensor_api = attr.offset_x == ascgen_utils::kAvoidTensorApiOffset;
  const bool a_trans = (attr.transpose_x1 != 0) || (attr.adj_x1 != 0);
  const bool b_trans = (attr.transpose_x2 != 0) || (attr.adj_x2 != 0) || may_normalize_unit_n;

  // Match native MM/BMM capabilities in both host and device compilation.
  ss << "#if defined(__FIXED_POINT_ONLY_CUBE_TO_L0C__) && __FIXED_POINT_ONLY_CUBE_TO_L0C__\n"
     << "#define CV_TENSOR_API_SUPPORTED 0\n#else\n#define CV_TENSOR_API_SUPPORTED 1\n#endif\n"
     << "#define CV_AVOID_TENSOR_API " << (avoid_tensor_api ? 1 : 0) << "\n"
     << "#define CV_MM_DISPATCH_SUPPORTED(API, MD, FL, LO) \\\n"
     << "  (CV_TENSOR_API_SUPPORTED ? \\\n"
     << "   ((API) != 1 || CV_AVOID_TENSOR_API || (MD) != 0) : \\\n"
     << "   ((API) == 1 && (MD) == 0 && (LO) == 0))\n"
     << "#define CV_BMM_DISPATCH_SUPPORTED(API, MD, FL, LO, ITER) \\\n"
     << "  (CV_TENSOR_API_SUPPORTED ? \\\n"
     << "   ((API) != 1 || CV_AVOID_TENSOR_API || (FL) == 0) : \\\n"
     << "   ((MD) == 0 && (LO) == 0 && (((API) == 0 && (ITER) == 0) || \\\n"
     << "    ((API) == 1 && ((ITER) == 0 || (ITER) == 1)))))\n";
  // Choices include native normalization: K=0/ToMul/MergeBatch may clear transpose; unit-N B may set it.
  ss << "#define CV_USE_TENSOR_API (CV_TENSOR_API_SUPPORTED && !CV_AVOID_TENSOR_API)\n"
     << "#if CV_USE_TENSOR_API\n"
     << "#define CV_A_TRANS_CHOICES MAT_MUL_NO_TRANS" << (a_trans ? ", MAT_MUL_TRANS" : "") << "\n"
     << "#define CV_B_TRANS_CHOICES MAT_MUL_NO_TRANS" << (b_trans ? ", MAT_MUL_TRANS" : "") << "\n"
     << "#define CV_TRANSPOSE_SUPPORTED(AT, BT) (((AT) == 0 || " << (a_trans ? 1 : 0) << ") && ((BT) == 0 || "
     << (b_trans ? 1 : 0) << "))\n"
     << "#else\n"
     << "#define CV_A_TRANS_CHOICES MAT_MUL_NO_TRANS, MAT_MUL_TRANS\n"
     << "#define CV_B_TRANS_CHOICES MAT_MUL_NO_TRANS, MAT_MUL_TRANS\n"
     << "#define CV_TRANSPOSE_SUPPORTED(AT, BT) 1\n"
     << "#endif\n";
}

void AppendCvSafetyMixModeHelperDefs(std::stringstream &ss, bool is_batch, bool is_device) {
  AppendCvSafetyAivOnlyModeDef(ss, is_batch, is_device);
  AppendCvSafetyMixModeDef(ss, is_batch, is_device);
  AppendCvSafetyBlockIdxScheduledModeDef(ss, is_batch, is_device);
  ss << "static inline " << (is_device ? "__aicore__ " : "")
     << "constexpr int is_cv_safety_fusion_mode(int64_t tiling_key) {\n"
        "  return is_cv_safety_aiv_only_mode(tiling_key) ? 2 : (is_cv_safety_mix_mode(tiling_key) ? 1 : 0);\n"
        "}\n";
}

bool IsCvSafetyAivOnlyKey(int64_t tiling_key, bool is_batch) {
  const auto &keys = CvSafetyAivOnlyKeys(is_batch);
  return std::find(keys.begin(), keys.end(), tiling_key) != keys.end();
}

void AppendCvUbSupportedKeyHelperDef(std::stringstream &ss, const std::string &tensor_b_full_load, bool is_device,
                                     bool native_iterbatch) {
  const bool single_aiv = GetMixedCvKernelTaskType(false) == kKernelTaskTypeMixAICOneOne;
  ss << "static inline " << (is_device ? "__aicore__ " : "")
     << "constexpr bool is_cv_ub_supported_key(int64_t tiling_key) {\n"
        "  const int64_t key = tiling_key & ~0xF0LL;\n"
        "  return (key == 1) || (key == 2)";
  if (!single_aiv) {
    ss << " || (key == 0x20001) || ((" << tensor_b_full_load << ") && (key == 0x20002))";
  }
  if (native_iterbatch && !single_aiv) {
    ss << " || (key == 258)";
  }
  ss << ";\n}\n";
}

void AppendCvIterBatchUbStageSize(std::stringstream &ss, const std::string &tiling_pointer,
                                  const std::string &failure_return) {
  ss << "  if (kCvTaskRatio == 2U && (cube_tiling_key & ~0xF0LL) == 258) {\n"
        "    const auto *native = reinterpret_cast<const BatchMatMulV3IterBatchBasicTilingData *>("
     << tiling_pointer
     << "->matmul_tiling_data);\n"
        "    const uint64_t rows = static_cast<uint64_t>(native->baseM) * native->iterBatchL0 + 1U;\n"
        "    if (native->baseM == 0U || native->iterBatchL0 == 0U || basen_align <= 0 ||\n"
        "        rows > static_cast<uint64_t>(INT32_MAX / basen_align)) { "
     << failure_return
     << "; }\n"
        "    basen_basem_align = static_cast<int32_t>(rows * basen_align);\n"
        "  }\n";
}

void AppendTilingBlockDimExportGuard(std::stringstream &ss) {
  ss << "  if (*blockDim == 0U) {" << std::endl;
  ss << "    OP_LOGE(OP_NAME, \"AutofuseTiling selected zero block_dim.\");" << std::endl;
  ss << "    return -1;" << std::endl;
  ss << "  }" << std::endl;
}

}  // namespace codegen
