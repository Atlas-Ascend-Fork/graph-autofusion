/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDUCTOR_CV_FUSION
#include "autofuse_cube_tiling_data.h"
#endif
// 兼容旧版 CANN 工具链中缺失的 mat_mul_v3 model 宏定义
#ifndef MAT_MUL_K_EQUAL_ZERO
#define MAT_MUL_K_EQUAL_ZERO 2
#endif
#ifndef MAT_MUL_TO_MUL
#define MAT_MUL_TO_MUL 3
#endif
#ifndef MAT_MUL_FMA_MUL
#define MAT_MUL_FMA_MUL 4
#endif
#ifndef MAT_MUL_SLICE
#define MAT_MUL_SLICE 5
#endif
#ifndef MAT_MUL_BASIC_SPLIT_K
#define MAT_MUL_BASIC_SPLIT_K 6
#endif
#ifndef MAT_MUL_SK_SPLIT_K
#define MAT_MUL_SK_SPLIT_K 7
#endif

using namespace Cmct;
using namespace Cmct::Gemm;

using namespace AscendC;
using namespace matmul;
// 此处和act模板代码有差异，注意不要 DTYPE_BIAS

#if defined(FORMAT_X1) && FORMAT_X1 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x1 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x1 = CubeFormat::ND;
#endif

#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x2 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x2 = CubeFormat::ND;
#endif

#if defined(FORMAT_Y) && FORMAT_Y == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_y = CubeFormat::NZ;
#else
constexpr CubeFormat format_y = CubeFormat::ND;
#endif
#ifdef INDUCTOR_TILING_DATA
#define MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, transA, transB, workspace, templateClass, ...)   \
  do {                                                                                               \
    uint64_t tilingdata_offset =                                                                     \
        (sizeof(MatMulV3TilingData) > TILINGDATA_OFFSET)                                             \
            ? 0                                                                                      \
            : MMV3DivFloor(GetCurrentBlockIdx(), MMV3DivCeil(GetBlockNum(), TILINGDATA_SPLIT_NUM)) * \
                  TILINGDATA_OFFSET;                                                                 \
    const MatMulV3TilingData &tilingData = *reinterpret_cast<const MatMulV3TilingData *>(            \
        reinterpret_cast<const uint8_t *>(&(tilingGM.matmul_tiling_data)) + tilingdata_offset);      \
    using cType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_Y>;                       \
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>;                 \
    TPipe pipe;                                                                                      \
    using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, transA>;                   \
    using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, transB>;                   \
    templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                    \
    op.Init(aGM, bGM, cGM, biasGM, offsetWGM, workspace, &tilingData, &pipe);                        \
    op.Process();                                                                                    \
  } while (0)
#else
#define MMV3_IMPL_CLASS_TRANS(tilingData, tilingGM, transA, transB, workspace, templateClass, ...)   \
  do {                                                                                               \
    uint64_t tilingdata_offset =                                                                     \
        (sizeof(MatMulV3TilingData) > TILINGDATA_OFFSET)                                             \
            ? 0                                                                                      \
            : MMV3DivFloor(GetCurrentBlockIdx(), MMV3DivCeil(GetBlockNum(), TILINGDATA_SPLIT_NUM)) * \
                  TILINGDATA_OFFSET;                                                                 \
    GET_TILING_DATA_WITH_STRUCT(MatMulV3TilingData, tilingData, tilingGM + tilingdata_offset);       \
    using cType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_Y>;                       \
    using biasType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_BIAS>;                 \
    TPipe pipe;                                                                                      \
    using aType = MatmulType<AscendC::TPosition::GM, format_x1, DTYPE_X1, transA>;                   \
    using bType = MatmulType<AscendC::TPosition::GM, format_x2, DTYPE_X2, transB>;                   \
    templateClass<aType, bType, cType, biasType, __VA_ARGS__> op;                                    \
    op.Init(aGM, bGM, cGM, biasGM, offsetWGM, workspace, &tilingData, &pipe);                        \
    op.Process();                                                                                    \
  } while (0)
#endif
#ifdef INDUCTOR_TILING_DATA
template <typename CVTilingT, int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL,
          int8_t FULL_LOAD, int8_t L0C2OUT_MODEL>
#else
template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL>
#endif
// Keep core-specific CANN code in the caller; outlined weak helpers can be shared across AIC/AIV images.
__aicore__ inline __attribute__((always_inline)) void mat_mul_v3(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
                                                                 GM_ADDR offsetWGM, GM_ADDR cGM, GM_ADDR workspaceGM,
#ifdef INDUCTOR_TILING_DATA
                                                                 const CVTilingT &tilingGM
#else
                                                                 GM_ADDR tilingGM
#endif
) {
  constexpr bool aTran = (A_TRANS == 1);
  constexpr bool bTran = (B_TRANS == 1);

#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
  using aLayout = std::conditional_t<aTran, layout::ColumnMajor, layout::RowMajor>;
  using bLayout = std::conditional_t<(format_x2 == CubeFormat::NZ), std::conditional_t<bTran, layout::Zn, layout::Nz>,
                                     std::conditional_t<bTran, layout::ColumnMajor, layout::RowMajor>>;
  using layoutA = std::conditional_t<aTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
  using layoutB = std::conditional_t<
      bTran, std::conditional_t<(format_x2 == CubeFormat::NZ), asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>,
      std::conditional_t<(format_x2 == CubeFormat::NZ), asc::te::nz_layout_ptn, asc::te::nd_ext_layout_ptn>>;
  using layoutC = asc::te::nd_ext_layout_ptn;
#endif

  REGISTER_TILING_DEFAULT(MatMulV3TilingDataCopy);
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
  if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                (MODEL == MAT_MUL_BASIC || MODEL == MAT_MUL_SLICE || MODEL == MAT_MUL_BASIC_SPLIT_K) &&
                L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    // FP32 BASIC may split K on device. SLICE and BASIC_SPLIT_K also leave ReLU to Vector.
    constexpr uint64_t activation =
        MODEL == MAT_MUL_BASIC && !AscendC::Std::is_same_v<DTYPE_X1, float> ? OP_TYPE_RELU_VALUE : 0;
    MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor, 0,
                                      activation>(aGM, bGM, biasGM, cGM, nullptr, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                      B_FULL_LOAD_MODE, OP_TYPE_RELU_VALUE>(aGM, bGM, biasGM, cGM, nullptr, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_A_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {  // A全载模板切换基础API kernel实现
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                      A_FULL_LOAD_MODE, OP_TYPE_RELU_VALUE>(aGM, bGM, biasGM, cGM, nullptr, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       (MODEL == MAT_MUL_STREAM_K || MODEL == MAT_MUL_SK_SPLIT_K) &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                           MatMulL0C2Out::ON_THE_FLY, 0>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       (MODEL == MAT_MUL_STREAM_K || MODEL == MAT_MUL_SK_SPLIT_K) &&
                       L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                           MatMulL0C2Out::ND_FIXPIPE_1_2, 0>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_K_EQUAL_ZERO && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    TPipe pipe;
#ifdef INDUCTOR_TILING_DATA
    GET_TILING_DATA_WITH_STRUCT_PTR(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
#else
    GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
#endif
    MatmulV3Advanced::MatMulInputKEqZeroClearOutput(biasGM, cGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {  // Fixpipe B全载fp16场景act kernel
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor, B_FULL_LOAD_MODE>(aGM, bGM, biasGM, cGM, workspaceGM,
                                                                                     tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {  // Fixpipe B全载fp32场景切换act kernel
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor, B_FULL_LOAD_MODE>(aGM, bGM, biasGM, cGM, workspaceGM,
                                                                                     tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_TO_MUL && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulToMulBasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulToMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_FMA_MUL && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulFmaTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFmaMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                            layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
#ifdef MAT_MUL_EMU_BF16X9
  } else if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL && MODEL == MAT_MUL_EMU_BF16X9 &&
                       FULL_LOAD == MAT_MUL_NO_FULL_LOAD && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY &&
                       AscendC::Std::is_same_v<DTYPE_X1, float> && AscendC::Std::is_same_v<DTYPE_X2, float> &&
                       AscendC::Std::is_same_v<DTYPE_Y, float> && AscendC::Std::is_same_v<DTYPE_BIAS, float> &&
                       format_x1 == CubeFormat::ND && format_x2 == CubeFormat::ND) {
    GET_TILING_DATA_WITH_STRUCT(MatMulEmuBf16x9TilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulEmuBf16x9Kernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
#endif
  } else if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    constexpr uint64_t tensor_relu =
        MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY ? OP_TYPE_RELU_VALUE : 0;
#ifdef INDUCTOR_CV_FUSION
    if constexpr (MODEL == MAT_MUL_STREAM_K && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                  L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY && !aTran && bTran && AscendC::Std::is_same_v<DTYPE_X1, float> &&
                  AscendC::Std::is_same_v<DTYPE_X2, float>) {
      MatmulV3Advanced::MatMulStreamKCommonWithCacheHint<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB>(
          aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
    } else
#endif
    {
      MatmulV3Advanced::MatMulTensorCommonKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                                 MODEL, FULL_LOAD, L0C2OUT_MODEL, tensor_relu>(aGM, bGM, biasGM, cGM,
                                                                                               workspaceGM, tilingData);
    }
  }
#endif
}

#ifdef INDUCTOR_TILING_DATA
// Common-only kernels and explicit callbacks need not define the legacy
// defaults, but their names must be declared when parsing these templates.
class AutoFusionVector;
class AutoFusionVectorDB;
template <typename CVTilingT, int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL,
          int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, typename FusionOp = AutoFusionVector>
#else
template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL, typename FusionOp>
#endif
__aicore__ inline __attribute__((always_inline)) void mat_mul_v3_fusion(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
                                                                        GM_ADDR offsetWGM, GM_ADDR cGM,
                                                                        GM_ADDR workspaceGM,
#ifdef INDUCTOR_TILING_DATA
                                                                        const CVTilingT &tilingGM,
#else
                                                                        GM_ADDR tilingGM,
#endif
                                                                        typename FusionOp::Params *param) {
  constexpr bool aTran = (A_TRANS == 1);
  constexpr bool bTran = (B_TRANS == 1);

#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
  using aLayout = std::conditional_t<aTran, layout::ColumnMajor, layout::RowMajor>;
  using bLayout = std::conditional_t<(format_x2 == CubeFormat::NZ), std::conditional_t<bTran, layout::Zn, layout::Nz>,
                                     std::conditional_t<bTran, layout::ColumnMajor, layout::RowMajor>>;
  using layoutA = std::conditional_t<aTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
  using layoutB = std::conditional_t<
      bTran, std::conditional_t<(format_x2 == CubeFormat::NZ), asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>,
      std::conditional_t<(format_x2 == CubeFormat::NZ), asc::te::nz_layout_ptn, asc::te::nd_ext_layout_ptn>>;
  using layoutC = asc::te::nd_ext_layout_ptn;
#endif

  REGISTER_TILING_DEFAULT(MatMulV3TilingDataCopy);
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
  if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                (MODEL == MAT_MUL_BASIC || MODEL == MAT_MUL_SLICE || MODEL == MAT_MUL_BASIC_SPLIT_K) &&
                L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulActKernelFusion<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                            0, 0, FusionOp>(aGM, bGM, biasGM, cGM, nullptr, tilingData, param);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulActKernelFusion<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                            B_FULL_LOAD_MODE, 0, FusionOp>(aGM, bGM, biasGM, cGM, nullptr, tilingData,
                                                                           param);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_A_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {  // A全载模板切换基础API kernel实现
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulActKernelFusion<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                            A_FULL_LOAD_MODE, 0, FusionOp>(aGM, bGM, biasGM, cGM, nullptr, tilingData,
                                                                           param);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       (MODEL == MAT_MUL_STREAM_K || MODEL == MAT_MUL_SK_SPLIT_K) &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                           MatMulL0C2Out::ON_THE_FLY, 0>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       (MODEL == MAT_MUL_STREAM_K || MODEL == MAT_MUL_SK_SPLIT_K) &&
                       L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                           MatMulL0C2Out::ND_FIXPIPE_1_2, 0>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_K_EQUAL_ZERO && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    TPipe pipe;
#ifdef INDUCTOR_TILING_DATA
    GET_TILING_DATA_WITH_STRUCT_PTR(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
#else
    GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
#endif
    MatmulV3Advanced::MatMulInputKEqZeroClearOutput(biasGM, cGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {  // Fixpipe B全载fp16场景act kernel
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor, B_FULL_LOAD_MODE>(aGM, bGM, biasGM, cGM, workspaceGM,
                                                                                     tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {  // Fixpipe B全载fp32场景切换act kernel
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor, B_FULL_LOAD_MODE>(aGM, bGM, biasGM, cGM, workspaceGM,
                                                                                     tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_TO_MUL && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulToMulBasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulToMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_FMA_MUL && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulFmaTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFmaMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                            layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY &&
                       AscendC::Std::is_same_v<DTYPE_Y, float>) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulTensorCVKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                           MAT_MUL_B_FULL_LOAD, MAT_MUL_ON_THE_FLY, FusionOp>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, param);
  } else if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulTensorCVKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                           MAT_MUL_NO_FULL_LOAD, MAT_MUL_ON_THE_FLY, FusionOp,
                                           MatmulV3Advanced::CvNmColumnSplit<FusionOp>::value>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, param);
  }
#endif
}

#ifdef INDUCTOR_TILING_DATA
template <typename CVTilingT, int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL,
          int8_t FULL_LOAD, int8_t L0C2OUT_MODEL, typename FusionOp = AutoFusionVectorDB>
#else
template <int8_t API_LEVEL, int8_t A_TRANS, int8_t B_TRANS, int8_t BATCH_MODEL, int8_t MODEL, int8_t FULL_LOAD,
          int8_t L0C2OUT_MODEL, typename FusionOp>
#endif
__aicore__ inline __attribute__((always_inline)) void mat_mul_v3_fusion_db(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM,
                                                                           GM_ADDR offsetWGM, GM_ADDR cGM,
                                                                           GM_ADDR workspaceGM,
#ifdef INDUCTOR_TILING_DATA
                                                                           const CVTilingT &tilingGM,
#else
                                                                           GM_ADDR tilingGM,
#endif
                                                                           typename FusionOp::Params *param) {
  constexpr bool aTran = (A_TRANS == 1);
  constexpr bool bTran = (B_TRANS == 1);

#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
  using aLayout = std::conditional_t<aTran, layout::ColumnMajor, layout::RowMajor>;
  using bLayout = std::conditional_t<(format_x2 == CubeFormat::NZ), std::conditional_t<bTran, layout::Zn, layout::Nz>,
                                     std::conditional_t<bTran, layout::ColumnMajor, layout::RowMajor>>;
  using layoutA = std::conditional_t<aTran, asc::te::dn_ext_layout_ptn, asc::te::nd_ext_layout_ptn>;
  using layoutB = std::conditional_t<
      bTran, std::conditional_t<(format_x2 == CubeFormat::NZ), asc::te::zn_layout_ptn, asc::te::dn_ext_layout_ptn>,
      std::conditional_t<(format_x2 == CubeFormat::NZ), asc::te::nz_layout_ptn, asc::te::nd_ext_layout_ptn>>;
  using layoutC = asc::te::nd_ext_layout_ptn;
#endif

  REGISTER_TILING_DEFAULT(MatMulV3TilingDataCopy);
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102))
  if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                (MODEL == MAT_MUL_BASIC || MODEL == MAT_MUL_SLICE || MODEL == MAT_MUL_BASIC_SPLIT_K) &&
                L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulActKernelFusion<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                            0, 0, FusionOp>(aGM, bGM, biasGM, cGM, nullptr, tilingData, param);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulActKernelFusion<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                            B_FULL_LOAD_MODE, 0, FusionOp>(aGM, bGM, biasGM, cGM, nullptr, tilingData,
                                                                           param);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_A_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {  // A全载模板切换基础API kernel实现
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulActKernelFusion<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                                            A_FULL_LOAD_MODE, 0, FusionOp>(aGM, bGM, biasGM, cGM, nullptr, tilingData,
                                                                           param);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       (MODEL == MAT_MUL_STREAM_K || MODEL == MAT_MUL_SK_SPLIT_K) &&
                       L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                           MatMulL0C2Out::ON_THE_FLY, 0>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       (MODEL == MAT_MUL_STREAM_K || MODEL == MAT_MUL_SK_SPLIT_K) &&
                       L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatMulStreamKActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor,
                           MatMulL0C2Out::ND_FIXPIPE_1_2, 0>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_K_EQUAL_ZERO && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    TPipe pipe;
#ifdef INDUCTOR_TILING_DATA
    GET_TILING_DATA_WITH_STRUCT_PTR(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
#else
    GET_TILING_DATA_WITH_STRUCT(MatMulV3KEqZeroBasicTilingData, tilingData, tilingGM);
#endif
    MatmulV3Advanced::MatMulInputKEqZeroClearOutput(biasGM, cGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {  // Fixpipe B全载fp16场景act kernel
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor, B_FULL_LOAD_MODE>(aGM, bGM, biasGM, cGM, workspaceGM,
                                                                                     tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD && MODEL == MAT_MUL_BASIC &&
                       L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {  // Fixpipe B全载fp32场景切换act kernel
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFixpipeOptiActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                                 layout::RowMajor, B_FULL_LOAD_MODE>(aGM, bGM, biasGM, cGM, workspaceGM,
                                                                                     tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_TO_MUL && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulToMulBasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulToMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout, layout::RowMajor>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_BASIC_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_FMA_MUL && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulFmaTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulFmaMulActKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, aLayout, bLayout,
                                            layout::RowMajor>(aGM, bGM, biasGM, cGM, workspaceGM, tilingData);
  } else if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_1V1_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulTensorCVKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                           MAT_MUL_NO_FULL_LOAD, MAT_MUL_1V1_ND_ALIG_FIXPIPE, FusionOp>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, param);
  } else if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_1V2_ND_ALIG_FIXPIPE) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulTensorCVKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                           MAT_MUL_NO_FULL_LOAD, MAT_MUL_1V2_ND_ALIG_FIXPIPE, FusionOp>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, param);
  } else if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL && FULL_LOAD == MAT_MUL_B_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY &&
                       AscendC::Std::is_same_v<DTYPE_Y, float>) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulTensorCVKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                           MAT_MUL_B_FULL_LOAD, MAT_MUL_ON_THE_FLY, FusionOp>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, param);
  } else if constexpr (API_LEVEL == MAT_MUL_TENSOR_LEVEL && FULL_LOAD == MAT_MUL_NO_FULL_LOAD &&
                       MODEL == MAT_MUL_BASIC && L0C2OUT_MODEL == MAT_MUL_ON_THE_FLY) {
    GET_TILING_DATA_WITH_STRUCT(MatMulV3BasicTilingData, tilingData, tilingGM);
    MatmulV3Advanced::MatMulTensorCVKernel<DTYPE_X1, DTYPE_X2, DTYPE_Y, DTYPE_BIAS, layoutA, layoutB, layoutC,
                                           MAT_MUL_NO_FULL_LOAD, MAT_MUL_ON_THE_FLY, FusionOp,
                                           MatmulV3Advanced::CvNmColumnSplit<FusionOp>::value>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, param);
  }
#endif
}
