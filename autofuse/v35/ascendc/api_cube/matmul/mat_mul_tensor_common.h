/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MAT_MUL_TENSOR_COMMON_H
#define MAT_MUL_TENSOR_COMMON_H

namespace MatmulV3Advanced {

template <class Params, class Tiling>
__aicore__ inline auto FillTensorCommonSplitKBase(Params &params, const Tiling &tiling, int)
    -> decltype(params.splitSingleCoreKBase = tiling.splitSingleCoreKBase, void()) {
  params.splitSingleCoreKBase = tiling.splitSingleCoreKBase;
}

// Older native MMADs use a fixed split threshold and have no corresponding tiling field.
template <class Params, class Tiling>
__aicore__ inline void FillTensorCommonSplitKBase(Params &, const Tiling &, long) {}

// Native block parameter layouts differ between Basic and full-load MMADs.
template <int8_t Model, int8_t FullLoad, class Params>
__aicore__ inline void FillTensorCommonMmadParams(Params &params, GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                  const MatMulV3BasicTilingData &tiling) {
  params.aGmAddr = aGM;
  params.bGmAddr = bGM;
  params.cGmAddr = cGM;
  params.biasGmAddr = biasGM;
  params.mL1 = tiling.mL1;
  params.kL1 = tiling.kL1;
  params.mL0 = tiling.baseM;
  params.nL0 = tiling.baseN;
  params.kL0 = tiling.baseK;
  params.l1Stages = tiling.l1BufferNum;
  params.l0cStages = tiling.l0cDB;
  params.rowStride = tiling.rowStride;
  if constexpr (FullLoad != MAT_MUL_A_FULL_LOAD) {
    params.nL1 = tiling.nL1;
  }
  if constexpr (Model == MAT_MUL_BASIC_SPLIT_K) {
    params.k = tiling.k;
    FillTensorCommonSplitKBase(params, tiling, 0);
  } else if constexpr (FullLoad != MAT_MUL_NO_FULL_LOAD) {
    params.oriK = tiling.k;
  }
}

template <class AType, class BType, class CType, class BiasType, class LayoutA, class LayoutB, class LayoutC,
          int8_t Model, int8_t FullLoad, uint64_t NonContiguous, uint64_t FusedOpType, class... ResidentStride>
__aicore__ inline void MatMulTensorCommonScheduledKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                         const MatMulV3BasicTilingData &tiling, int64_t batch,
                                                         ResidentStride... resident_batch_stride) {
  using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
  using BlockScheduler =
      Blaze::Gemm::Block::TensorCommonBlockScheduler<ProblemShape, FullLoad, AscendC::Std::is_same_v<BType, float>,
                                                     !Blaze::Gemm::IsWeightNz<LayoutB>::value>;
  using BasicPolicy =
      Blaze::Gemm::MatmulMultiBlockBasic<FullLoad, FusedOpType, Blaze::Gemm::KernelMmadMultiBlockBasic, NonContiguous>;
  using SplitKPolicy =
      Blaze::Gemm::MatmulMultiBlockBasicSplitK<FullLoad, true, Blaze::Gemm::KernelMmadMultiBlockBasic, NonContiguous>;
  using AFullPolicy =
      Blaze::Gemm::MatmulMultiBlockAFullLoad<FullLoad, FusedOpType, Blaze::Gemm::KernelMmadMultiBlockAFullLoad>;
  using BFullPolicy = Blaze::Gemm::MatmulMultiBlockBFullLoad<MAT_MUL_ON_THE_FLY, FusedOpType,
                                                             Blaze::Gemm::KernelMmadMultiBlockBFullLoad>;
  using BasicOrSplitKPolicy = AscendC::Std::conditional_t<Model == MAT_MUL_BASIC_SPLIT_K, SplitKPolicy, BasicPolicy>;
  using Policy = AscendC::Std::conditional_t<
      FullLoad == MAT_MUL_A_FULL_LOAD, AFullPolicy,
      AscendC::Std::conditional_t<FullLoad == MAT_MUL_B_FULL_LOAD, BFullPolicy, BasicOrSplitKPolicy>>;
  using BlockMmad =
      Blaze::Gemm::Block::BlockMmad<Policy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutC>;
  using Kernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, Blaze::Epilogue::Block::BlockEpilogueEmpty,
                                                    BlockScheduler>;
  typename Kernel::Params params{};
  params.problemShape = {tiling.m, tiling.n, tiling.k, batch};
  FillTensorCommonMmadParams<Model, FullLoad>(params.mmadParams, aGM, bGM, biasGM, cGM, tiling);
  if constexpr (FullLoad != MAT_MUL_NO_FULL_LOAD) {
    ((params.mmadParams.residentBatchStride = resident_batch_stride), ...);
  }
  params.schParams = {tiling.mL1,
                      tiling.nL1,
                      tiling.kL1,
                      tiling.baseM,
                      tiling.baseN,
                      tiling.baseK,
                      tiling.mTailCnt,
                      tiling.nTailCnt,
                      tiling.mBaseTailSplitCnt,
                      tiling.nBaseTailSplitCnt,
                      tiling.mTailMain,
                      tiling.nTailMain,
                      tiling.mmadParam,
                      static_cast<uint32_t>(tiling.l2CacheDisable),
                      tiling.sliceM,
                      tiling.srcNdStride,
                      tiling.usedCoreNum,
                      tiling.innerBatch};
  Kernel mm;
  mm(params);
}

template <class AType, class BType, class CType, class BiasType, class LayoutA, class LayoutB, class LayoutC,
          int8_t Model, int8_t FullLoad, uint64_t NonContiguous, uint64_t FusedOpType, class... ResidentStride>
__aicore__ inline void MatMulTensorOnTheFlyCommonKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                        GM_ADDR workspaceGM, const MatMulV3BasicTilingData &tiling,
                                                        int64_t batch, ResidentStride... resident_batch_stride) {
  if (AscendC::GetBlockNum() > tiling.usedCoreNum && tiling.usedCoreNum > 0) {
    MatMulTensorCommonScheduledKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, Model, FullLoad,
                                      NonContiguous, FusedOpType>(aGM, bGM, biasGM, cGM, tiling, batch,
                                                                  resident_batch_stride...);
  } else if constexpr (FullLoad == MAT_MUL_A_FULL_LOAD) {
    MatMulAL1FullLoadKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, FullLoad, FusedOpType>(
        aGM, bGM, biasGM, cGM, workspaceGM, tiling, batch, resident_batch_stride...);
  } else if constexpr (FullLoad == MAT_MUL_B_FULL_LOAD) {
    MatMulBL1FullLoadKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, FullLoad, MAT_MUL_ON_THE_FLY,
                            FusedOpType>(aGM, bGM, biasGM, cGM, workspaceGM, tiling, batch, resident_batch_stride...);
  } else if constexpr (Model == MAT_MUL_BASIC_SPLIT_K) {
    MatMulBasicSplitKKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC>(aGM, bGM, biasGM, cGM,
                                                                                      workspaceGM, tiling, batch);
  } else {
    MatMulBasicKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, 0, FusedOpType, NonContiguous>(
        aGM, bGM, biasGM, cGM, workspaceGM, tiling, batch);
  }
}

#ifdef INDUCTOR_CV_FUSION
// Temporary until the native Tensor Stream-K kernel applies the cache hint itself.
template <class NativeBlockMmad>
class StreamKCacheHintBlockMmad : public NativeBlockMmad {
 public:
  struct Params : NativeBlockMmad::Params {
    bool disable_a_l2;
    bool align_k_slices;
    int64_t k;
    int64_t single_core_k;
    int64_t k_l1;
  };

  __aicore__ inline void Init(const Params &params) {
    NativeBlockMmad::Init(params);
    disable_a_l2_ = params.disable_a_l2;
    align_k_slices_ = params.align_k_slices;
    if (align_k_slices_) {
      const int64_t slices = Blaze::Gemm::CeilDiv(params.k, params.single_core_k);
      const int64_t tiles = params.k / params.k_l1;
      tiles_per_slice_ = tiles / slices;
      extra_tiles_ = tiles % slices;
      single_core_k_ = params.single_core_k;
      k_l1_ = params.k_l1;
    }
  }

  template <class TensorA, class TensorB, class TensorBias, class TensorC, class TensorWorkspace>
  __aicore__ inline void operator()(TensorA &a, TensorB &b, TensorBias &bias, TensorC &c, TensorWorkspace workspace,
                                    typename NativeBlockMmad::BlockShape shape, int64_t k_slice, bool is_stream_k) {
    if (align_k_slices_ && is_stream_k) {
      const int64_t offset = (k_slice * tiles_per_slice_ + AscendC::Std::min(k_slice, extra_tiles_)) * k_l1_;
      const int64_t shift = offset - k_slice * single_core_k_;
      const int64_t length = (tiles_per_slice_ + (k_slice < extra_tiles_ ? 1 : 0)) * k_l1_;
      const auto m = asc::te::get<0>(shape);
      const auto n = asc::te::get<1>(shape);
      // Rebase the native views within the original allocations. Workspace ownership and reduction stay native.
      // A nested slice would clamp an enlarged K interval to the native view's old extent.
      const auto a_shape =
          asc::te::make_shape(asc::te::make_shape(asc::te::_1{}, m), asc::te::make_shape(asc::te::_1{}, length));
      const auto b_shape =
          asc::te::make_shape(asc::te::make_shape(asc::te::_1{}, length), asc::te::make_shape(asc::te::_1{}, n));
      auto aligned_a = asc::te::make_tensor(a.data() + shift, asc::te::make_slice_pattern_layout(a.layout(), a_shape));
      auto aligned_b = asc::te::make_tensor(b.data() + shift, asc::te::make_slice_pattern_layout(b.layout(), b_shape));
      aligned_a.set_l2_cache_hint(asc::te::cache_mode::disable);
      shape = {m, n, length, asc::te::get<3>(shape)};
      NativeBlockMmad::operator()(aligned_a, aligned_b, bias, c, workspace, shape, k_slice, is_stream_k);
      return;
    }
    if (disable_a_l2_) {
      a.set_l2_cache_hint(asc::te::cache_mode::disable);
    }
    NativeBlockMmad::operator()(a, b, bias, c, workspace, shape, k_slice, is_stream_k);
  }

 private:
  bool disable_a_l2_ = false;
  bool align_k_slices_ = false;
  int64_t tiles_per_slice_ = 0;
  int64_t extra_tiles_ = 0;
  int64_t single_core_k_ = 0;
  int64_t k_l1_ = 0;
};

template <class AType, class BType, class CType, class BiasType, class LayoutA, class LayoutB>
__aicore__ inline void MatMulStreamKCommonWithCacheHint(GM_ADDR a, GM_ADDR b, GM_ADDR bias, GM_ADDR c,
                                                        GM_ADDR workspace, const MatMulV3BasicTilingData &tiling) {
  using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
  using LayoutC = asc::te::nd_ext_layout_ptn;
  using Policy = Blaze::Gemm::MatmulMultiBlockWithStreamK<Blaze::Gemm::MatMulL0C2Out::ON_THE_FLY, 0>;
  using NativeMmad =
      Blaze::Gemm::Block::BlockMmad<Policy, AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutC>;
  using Epilogue = Blaze::Epilogue::Block::BlockEpilogueMatmulStreamK<float, CType, Policy>;
  using Scheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<Shape>;
  using StreamKKernel =
      Blaze::Gemm::Kernel::GemmUniversal<Shape, StreamKCacheHintBlockMmad<NativeMmad>, Epilogue, Scheduler>;
  // The native tiler already requests A-only bypass for the measured single-column case.
  const bool disable_a_l2 =
      tiling.mmadParam != 0U && tiling.n == 1U && tiling.l2CacheDisable == L2CacheMode::A_L2_CACHE_DISABLE;
  // Divide whole L1 tiles as CATLASS does. Limit rebasing to a full single wave with no K tail tile.
  const int64_t slices = tiling.skSingleCoreK == 0U ? 0
                                                    : Blaze::Gemm::CeilDiv(static_cast<int64_t>(tiling.k),
                                                                           static_cast<int64_t>(tiling.skSingleCoreK));
  const bool align_k_slices =
      disable_a_l2 && tiling.kL1 != 0U && tiling.k % tiling.kL1 == 0U && slices > 1 &&
      slices <= tiling.k / tiling.kL1 && tiling.baseM != 0U &&
      Blaze::Gemm::CeilDiv(static_cast<int64_t>(tiling.m), static_cast<int64_t>(tiling.baseM)) * slices ==
          tiling.usedCoreNum;
  typename StreamKKernel::Params params = {
      {tiling.m, tiling.n, tiling.k, 1},
      {{a, b, c, bias, nullptr, workspace, tiling.mL1, tiling.nL1, tiling.kL1, tiling.baseM, tiling.baseN, tiling.baseK,
        tiling.l1BufferNum, tiling.l0cDB},
       disable_a_l2,
       align_k_slices,
       tiling.k,
       tiling.skSingleCoreK,
       tiling.kL1},
      {c, workspace},
      {tiling.usedCoreNum, tiling.baseM, tiling.baseN, tiling.baseK, tiling.skSingleCoreK, tiling.kL1, tiling.mmadParam,
       static_cast<uint32_t>(tiling.l2CacheDisable), tiling.aswWindowLen}};
  StreamKKernel kernel;
  kernel(params);
}
#endif

// An omitted batch denotes one matrix; the native StreamK kernel uses this count directly.
// Static and dynamic Common fusion preserve the native Tensor kernel selected by its tiling key.
template <class AType, class BType, class CType, class BiasType, class LayoutA, class LayoutB, class LayoutC,
          int8_t Model, int8_t FullLoad, int8_t L0C2Out, uint64_t FusedOpType = 0, class... ResidentStride>
__aicore__ inline void MatMulTensorCommonKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                GM_ADDR workspaceGM, const MatMulV3BasicTilingData &tilingData,
                                                int64_t batch = 1, ResidentStride... resident_batch_stride) {
  if constexpr (L0C2Out == MAT_MUL_ON_THE_FLY &&
                (Model == MAT_MUL_BASIC || Model == MAT_MUL_SLICE || Model == MAT_MUL_BASIC_SPLIT_K)) {
    MatMulTensorOnTheFlyCommonKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, Model, FullLoad,
                                     Model == MAT_MUL_SLICE ? 1 : 0, FusedOpType>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, batch, resident_batch_stride...);
  } else if constexpr (FullLoad == MAT_MUL_NO_FULL_LOAD && Model == MAT_MUL_STREAM_K) {
    MatMulStreamKKernel<AType, BType, CType, BiasType, LayoutA, LayoutB,
                        static_cast<Blaze::Gemm::MatMulL0C2Out>(L0C2Out)>(aGM, bGM, biasGM, cGM, workspaceGM,
                                                                          tilingData, batch);
  } else if constexpr (FullLoad == MAT_MUL_NO_FULL_LOAD && Model == MAT_MUL_SK_SPLIT_K) {
    MatMulStreamKSplitKKernel<AType, BType, CType, BiasType, LayoutA, LayoutB,
                              static_cast<Blaze::Gemm::MatMulL0C2Out>(L0C2Out)>(aGM, bGM, biasGM, cGM, workspaceGM,
                                                                                tilingData);
  } else if constexpr (FullLoad == MAT_MUL_B_FULL_LOAD && Model == MAT_MUL_BASIC) {
    MatMulBL1FullLoadKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, FullLoad, L0C2Out>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, batch, resident_batch_stride...);
  } else if constexpr (FullLoad == MAT_MUL_NO_FULL_LOAD && Model == MAT_MUL_BASIC) {
    MatMulFixpipeOptiTensorKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, FullLoad, L0C2Out>(
        aGM, bGM, biasGM, cGM, workspaceGM, tilingData, batch);
  }
}

// New BMM tiling carries the resident input stride outside matMulTilingData. Keep
// the native argument omitted for older ops-nn headers, whose full-load entry has no such argument.
template <class AType, class BType, class CType, class BiasType, class LayoutA, class LayoutB, class LayoutC,
          int8_t Model, int8_t FullLoad, int8_t L0C2Out, uint64_t FusedOpType = 0, class Tiling>
__aicore__ inline auto BatchMatMulTensorCommonKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                     GM_ADDR workspaceGM, const Tiling &tiling,
                                                     int) -> decltype(tiling.residentBatchStride, void()) {
  MatMulTensorCommonKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, Model, FullLoad, L0C2Out,
                           FusedOpType>(aGM, bGM, biasGM, cGM, workspaceGM, tiling.matMulTilingData, tiling.batchDimAll,
                                        tiling.residentBatchStride);
}

template <class AType, class BType, class CType, class BiasType, class LayoutA, class LayoutB, class LayoutC,
          int8_t Model, int8_t FullLoad, int8_t L0C2Out, uint64_t FusedOpType = 0, class Tiling>
__aicore__ inline void BatchMatMulTensorCommonKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                     GM_ADDR workspaceGM, const Tiling &tiling, long) {
  MatMulTensorCommonKernel<AType, BType, CType, BiasType, LayoutA, LayoutB, LayoutC, Model, FullLoad, L0C2Out,
                           FusedOpType>(aGM, bGM, biasGM, cGM, workspaceGM, tiling.matMulTilingData,
                                        tiling.batchDimAll);
}

}  // namespace MatmulV3Advanced
#endif  // MAT_MUL_TENSOR_COMMON_H
