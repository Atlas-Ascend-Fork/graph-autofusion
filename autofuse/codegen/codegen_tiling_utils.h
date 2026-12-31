/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_CODEGEN_CODEGEN_TILING_UTILS_H_
#define AUTOFUSE_CODEGEN_CODEGEN_TILING_UTILS_H_

#include <sstream>
#include <string>
#include <vector>
#include "ascir.h"
#include "schedule_result.h"

namespace ascgen_utils {
struct MatMulAttr;
}

namespace codegen {
// GE tiling and the standalone PGO runner allocate for the same compile_op wrapper.
constexpr char kWorkspacePrefixHelper[] = R"(
inline bool EnsureWorkspacePrefix(uint64_t &size, uint32_t prefix, uint64_t external_size) {
  // Static GE adds the native Cube payload to TilingFuncVec's result outside this function.
  if (size == 0U && external_size == 0U) {
    return true;
  }
  if (prefix == UINT32_MAX || __builtin_add_overflow(size, prefix, &size)) {
    return false;
  }
  return size <= UINT64_MAX - external_size;
}
)";

__attribute__((visibility("hidden"))) std::vector<ge::Expression> GetCvBroadcastOutputShape(
    const ascir::FusedScheduledResult &result);

// Basic or Tensor API, Basic model, for-batch iteration, and on-the-fly writeback.
// No full load, A full load, and B full load are supported.
// Keep in sync with is_matmul_relu_fixpip in asc_codegen_compile.py.
inline constexpr char kCvFixpipeReluKeyExpr[] =
    "((key & 0x30000LL) != 0x30000LL && ((key & ~0x30050LL) == 1 || (key & ~0x30050LL) == 2))";
bool CvBasicMatMulNeedsVectorRelu(const ascir::FusedScheduledResult &fused, bool &is_batch);
std::string GenCvFixpipeReluKeyExpr(const ascir::FusedScheduledResult &fused);

struct FixpipeReluCube {
  const ascir::ImplGraph *impl{nullptr};
  size_t graph_index{0};
  size_t result_index{0};
  size_t group_index{0};
};
FixpipeReluCube FindInductorFixpipeReluCube(const ascir::FusedScheduledResult &fused);
FixpipeReluCube FindFixpipeReluCube(const ascir::FusedScheduledResult &fused, bool is_inductor);

// Resolve the stage budget from the size expression, which may have no tiling-data field.
__attribute__((visibility("hidden"))) std::string GenCvStageSizeExpr(const af::Expression &size,
                                                                     const std::string &tiling_data);
__attribute__((visibility("hidden"))) void AppendCvStageSizeAccessor(const af::AscGraph &graph, bool first_inner,
                                                                     std::stringstream &ss);

// A [K, B, N] storage exposed as a zero-offset [B, K, N] B input.
__attribute__((visibility("hidden"))) ge::AscNodePtr GetBmmInputView(const ge::AscNodePtr &node);
__attribute__((visibility("hidden"))) ge::AscNodePtr FindBmmInputView(const ascir::FusedScheduledResult &fused);
__attribute__((visibility("hidden"))) bool IsRegisterBmmInputPackSupported();
__attribute__((visibility("hidden"))) bool CanPackBmmInput(const ge::AscNodePtr &view);

// Emit a fail-fast guard after the host ABI writes *blockDim. A zero value
// would request zero cores at launch and is never a valid tiling result.
void AppendTilingBlockDimExportGuard(std::stringstream &ss);
// GE tiling, its AscendC entry and standalone PGO must agree on the workspace base.
__attribute__((visibility("hidden"))) bool UseVvWorkspaceBase(const ascir::FusedScheduledResult &result);
// GE MatMul/BMM use the same SSBUF contract for the AscendC stub and all tiling entry points.
__attribute__((visibility("hidden"))) bool UseGeMatmulSsbuf(const ascir::FusedScheduledResult &result);
std::string GetMixedCvKernelTaskType(bool is_conv);
std::string GetKernelTaskType(const ascir::FusedScheduledResult &result);
std::string GetKernelTaskType(const ascir::FusedScheduledResult &result, bool is_inductor);
bool IsCvSafetyAivOnlyKey(int64_t tiling_key, bool is_batch);
__attribute__((visibility("hidden"))) void AppendCvCoreLimitHelperDefs(std::stringstream &ss,
                                                                       const ascir::FusedScheduledResult &result,
                                                                       bool is_inductor = false);

__attribute__((visibility("hidden"))) void AppendCvBaseAlignHelperDefs(std::stringstream &ss);
__attribute__((visibility("hidden"))) void AppendCvPlatformSelectionDefs(std::stringstream &ss,
                                                                         const ascir::FusedScheduledResult &fused,
                                                                         const ascgen_utils::MatMulAttr &attr);
__attribute__((visibility("hidden"))) void AppendCvSafetyMixModeHelperDefs(std::stringstream &ss, bool is_batch,
                                                                           bool is_device = false);
__attribute__((visibility("hidden"))) void AppendCvUbSupportedKeyHelperDef(std::stringstream &ss,
                                                                           const std::string &tensor_b_full_load,
                                                                           bool is_device = false,
                                                                           bool native_iterbatch = false);
__attribute__((visibility("hidden"))) void AppendCvIterBatchUbStageSize(std::stringstream &ss,
                                                                        const std::string &tiling_pointer,
                                                                        const std::string &failure_return);

}  // namespace codegen

#endif  // AUTOFUSE_CODEGEN_CODEGEN_TILING_UTILS_H_
