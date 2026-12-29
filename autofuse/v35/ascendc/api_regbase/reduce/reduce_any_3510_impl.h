/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_REDUCE_EXTEND_REDUCE_ANY_REDUCE_ANY_C310_IMPL_H_
#define AUTOFUSE_REDUCE_EXTEND_REDUCE_ANY_REDUCE_ANY_C310_IMPL_H_

#include "kernel_tensor.h"
#include "kernel_basic_intf.h"
#include "reduce/reduce_common_util_3510_impl.h"
#include "reduce/reduce_common_ar_reuse_align_3510_impl.h"
#include "reduce/reduce_common_ar_ra_reuse_unalign_3510_impl.h"
#include "reduce/reduce_prod_3510_impl.h"
#include "reduce/reduce_common_ra_reuse_align_3510_impl.h"

namespace AscendC {
namespace ReduceExtendInternal {
namespace Internal {

// Clamp uint8 any outputs to bool semantics: dst[i] = min(dst[i], 1), so any row whose raw max is 2/255
// reports 1 instead of the raw value. Runs after every uint8 any path (AR fast path, AR row path, RA path).
template <class T>
__simd_vf__ inline void ReduceAnyU8NormalizeDst(__ubuf__ T *dstAddr, uint32_t elementCount) {
  if (elementCount == 0U) {
    return;
  }
  // dst was just written by the reduce path above (staged stream stores or row stores); make those
  // vector stores visible to the readback loads below (same pattern as the inplace folds in reduce_common).
  Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
  constexpr uint16_t vlSize = GetVecLen() / sizeof(T);
  Reg::RegTensor<T, Reg::RegTraitNumOne> vreg0;
  Reg::RegTensor<T, Reg::RegTraitNumOne> oneVreg;
  Reg::MaskReg fullMask = Reg::CreateMask<T, Reg::MaskPattern::ALL, Reg::RegTraitNumOne>();
  Reg::Duplicate(oneVreg, static_cast<T>(1), fullMask);
  uint32_t offset = 0U;
  while (offset < elementCount) {
    uint32_t cur = (elementCount - offset < vlSize) ? elementCount - offset : vlSize;
    Reg::MaskReg mask = Reg::UpdateMask<T, Reg::RegTraitNumOne>(cur);
    Reg::LoadAlign(vreg0, dstAddr + offset);
    Reg::Min<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T>>(vreg0, vreg0, oneVreg, mask);
    Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM>(dstAddr + offset, vreg0, mask);
    offset += vlSize;
  }
}

// Cross-row fast path for uint8 AR any when dimR fills one 32B data block (the E2E codegen pads
// torch.any(bool[..., 16], dim=-1) to dimR=32). The register is viewed as uint16 lanes: a row is
// nonzero iff max(its 16 u16 lanes) != 0, so each iteration reduces 8 rows with no b8<->f16 cast:
// one aligned 256B load, one block max, one clamp-to-bool, one DeInterleave low-byte pick and one
// unaligned stream store (no 32B dst alignment requirement). Normalization stays in-register, so
// the dst readback pass is skipped for this shape.
template <class T>
__simd_vf__ inline void ReduceAnyU8ARU16LaneBlockReduce(__ubuf__ T *dstAddr, __ubuf__ T *srcAddr, uint32_t dimA,
                                                        uint32_t dimR) {
  constexpr uint16_t u16VlSize = GetVecLen() / sizeof(uint16_t);                   // 128 lanes
  constexpr uint16_t blockDataLen = GetDataBlockSizeInBytes() / sizeof(uint16_t);  // 16 lanes per 32B block
  constexpr uint16_t rowsPerIter = u16VlSize / blockDataLen;                       // 8 rows per iteration
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> srcVreg;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> maxVreg;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> oneVreg;
  Reg::RegTensor<T, Reg::RegTraitNumOne> packedVreg;
  Reg::RegTensor<T, Reg::RegTraitNumOne> oddVreg;
  Reg::UnalignReg uDst;
  Reg::MaskReg fullU16Mask = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL, Reg::RegTraitNumOne>();
  Reg::Duplicate(oneVreg, static_cast<uint16_t>(1), fullU16Mask);
  const uint32_t iterCount = (dimA + rowsPerIter - 1U) / rowsPerIter;
  for (uint32_t iter = 0U; iter < iterCount; ++iter) {
    const uint32_t remain = dimA - iter * rowsPerIter;
    const uint32_t validRows = (remain > rowsPerIter) ? static_cast<uint32_t>(rowsPerIter) : remain;
    Reg::LoadAlign(srcVreg, (__ubuf__ uint16_t *)(srcAddr + iter * rowsPerIter * dimR));
    Reg::ReduceMaxWithDataBlock(maxVreg, srcVreg, fullU16Mask);
    Reg::Min<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(maxVreg, maxVreg, oneVreg, fullU16Mask);
    Reg::DeInterleave(packedVreg, oddVreg, (Reg::RegTensor<T, Reg::RegTraitNumOne> &)maxVreg,
                      (Reg::RegTensor<T, Reg::RegTraitNumOne> &)maxVreg);
    Reg::StoreUnAlign((__ubuf__ T *&)dstAddr, packedVreg, uDst, validRows);
  }
  Reg::StoreUnAlignPost((__ubuf__ T *&)dstAddr, uDst, 0);
}

template <class T>
__simd_callee__ inline void ReduceAnyU8ARU16LaneOrRow(__ubuf__ uint16_t *rowSrc, uint32_t chunkCount,
                                                      uint32_t tailOffset, bool hasTail,
                                                      Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> &acc0,
                                                      Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> &acc1,
                                                      Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> &acc2,
                                                      Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> &acc3,
                                                      Reg::MaskReg &fullU16Mask) {
  constexpr uint32_t vecBytes = GetVecLen();
  constexpr uint32_t fullChunks = 4U;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> src0;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> src1;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> src2;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> src3;
  Reg::Duplicate(acc0, static_cast<uint16_t>(0), fullU16Mask);
  Reg::Duplicate(acc1, static_cast<uint16_t>(0), fullU16Mask);
  Reg::Duplicate(acc2, static_cast<uint16_t>(0), fullU16Mask);
  Reg::Duplicate(acc3, static_cast<uint16_t>(0), fullU16Mask);
  uint32_t chunk = 0U;
  for (; chunk + fullChunks <= chunkCount; chunk += fullChunks) {
    __ubuf__ uint16_t *chunkSrc = rowSrc + static_cast<uint64_t>(chunk) * vecBytes / sizeof(uint16_t);
    Reg::LoadAlign(src0, chunkSrc);
    Reg::LoadAlign(src1, chunkSrc + vecBytes / sizeof(uint16_t));
    Reg::LoadAlign(src2, chunkSrc + 2U * vecBytes / sizeof(uint16_t));
    Reg::LoadAlign(src3, chunkSrc + 3U * vecBytes / sizeof(uint16_t));
    Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc0, acc0, src0, fullU16Mask);
    Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc1, acc1, src1, fullU16Mask);
    Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc2, acc2, src2, fullU16Mask);
    Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc3, acc3, src3, fullU16Mask);
  }
  for (; chunk < chunkCount; ++chunk) {
    __ubuf__ uint16_t *chunkSrc = rowSrc + static_cast<uint64_t>(chunk) * vecBytes / sizeof(uint16_t);
    Reg::LoadAlign(src0, chunkSrc);
    Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc0, acc0, src0, fullU16Mask);
  }
  if (hasTail) {
    Reg::LoadAlign(src0, rowSrc + tailOffset / sizeof(uint16_t));
    Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc0, acc0, src0, fullU16Mask);
  }
  Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc0, acc0, acc1, fullU16Mask);
  Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc2, acc2, acc3, fullU16Mask);
  Reg::Or<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(acc0, acc0, acc2, fullU16Mask);
}

template <class T>
__simd_callee__ inline void ReduceAnyU8ARU16LanePackRow(__ubuf__ T *&dstAddr, Reg::UnalignReg &uDst,
                                                        Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> &acc,
                                                        Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> &oneVreg,
                                                        Reg::MaskReg &fullU16Mask) {
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> maxVreg;
  Reg::RegTensor<T, Reg::RegTraitNumOne> packedVreg;
  Reg::RegTensor<T, Reg::RegTraitNumOne> oddVreg;
  Reg::ReduceMax<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(maxVreg, acc, fullU16Mask);
  Reg::Min<uint16_t, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<uint16_t>>(maxVreg, maxVreg, oneVreg, fullU16Mask);
  Reg::DeInterleave(packedVreg, oddVreg, (Reg::RegTensor<T, Reg::RegTraitNumOne> &)maxVreg,
                    (Reg::RegTensor<T, Reg::RegTraitNumOne> &)maxVreg);
  Reg::StoreUnAlign((__ubuf__ T *&)dstAddr, packedVreg, uDst, 1);
}

// Register-resident fast path for uint8 AR any when dimR spans multiple vectors. The row is viewed as
// uint16 lanes so the reduction uses native u16 OR / ReduceMax without b8<->f16 casts or UB round trips.
// Any is idempotent, so the final 256B window is overlapped with the full-vector loop to cover a tail
// whose start is 32B aligned (dimR is a multiple of 32). Normalization stays in-register.
template <class T>
__simd_vf__ inline void ReduceAnyU8ARU16LaneLargeReduce(__ubuf__ T *dstAddr, __ubuf__ T *srcAddr, uint32_t dimA,
                                                        uint32_t dimR) {
  constexpr uint32_t vecBytes = GetVecLen();
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> acc0;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> acc1;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> acc2;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> acc3;
  Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> oneVreg;
  Reg::UnalignReg uDst;
  Reg::MaskReg fullU16Mask = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL, Reg::RegTraitNumOne>();
  Reg::Duplicate(oneVreg, static_cast<uint16_t>(1), fullU16Mask);
  const uint32_t chunkCount = dimR / vecBytes;
  const uint32_t tailOffset = dimR - vecBytes;
  const bool hasTail = (dimR % vecBytes) != 0U;
  for (uint32_t row = 0U; row < dimA; ++row) {
    __ubuf__ uint16_t *rowSrc = (__ubuf__ uint16_t *)(srcAddr + static_cast<uint64_t>(row) * dimR);
    ReduceAnyU8ARU16LaneOrRow<T>(rowSrc, chunkCount, tailOffset, hasTail, acc0, acc1, acc2, acc3, fullU16Mask);
    ReduceAnyU8ARU16LanePackRow<T>(dstAddr, uDst, acc0, oneVreg, fullU16Mask);
  }
  Reg::StoreUnAlignPost((__ubuf__ T *&)dstAddr, uDst, 0);
}

// Returns true when the chosen uint8 AR path already normalized outputs in-register.
template <class T, bool isReuseSource = false>
__aicore__ inline bool ReduceAnyARImpl(__ubuf__ T *dstAddr, __ubuf__ T *srcAddr, __ubuf__ T *tmpAddr, uint32_t dimA,
                                       uint32_t dimR) {
  constexpr uint16_t vlSize = GetVecLen() / sizeof(T);
  using CastType = typename ReduceOpInternal::template ExtractReduceCastType<T>::CastT;

  if constexpr (std::is_same_v<T, uint8_t>) {
    if (dimR == GetDataBlockSizeInBytes() / sizeof(T)) {
      ReduceAnyU8ARU16LaneBlockReduce<T>(dstAddr, srcAddr, dimA, dimR);
      return true;
    } else if (dimR > vlSize && (dimR % GetDataBlockSizeInBytes()) == 0U) {
      ReduceAnyU8ARU16LaneLargeReduce<T>(dstAddr, srcAddr, dimA, dimR);
      return true;
    } else if (dimR <= vlSize) {
      ReduceARReuseSourceLessThanVL<T, Reg::RegTraitNumOne, vlSize,
                                    Reg::Or<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T>>,
                                    Reg::ReduceMax<CastType, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<CastType>>>(
          dstAddr, srcAddr, dimA, dimR);
    } else {
      ReduceAROverVLImpl<T, Reg::RegTraitNumOne, vlSize, Reg::Or<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T>>,
                         Reg::ReduceMax<CastType, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<CastType>>,
                         isReuseSource>(dstAddr, srcAddr, tmpAddr, dimA, dimR);
    }
  } else {
    if (dimR <= vlSize) {
      ReduceARReuseSourceLessThanVL<T, Reg::RegTraitNumOne, vlSize,
                                    Reg::Max<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T>>,
                                    Reg::ReduceMax<CastType, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<CastType>>>(
          dstAddr, srcAddr, dimA, dimR);
    } else {
      ReduceAROverVLImpl<T, Reg::RegTraitNumOne, vlSize, Reg::Max<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T>>,
                         Reg::ReduceMax<CastType, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<CastType>>,
                         isReuseSource>(dstAddr, srcAddr, tmpAddr, dimA, dimR);
    }
  }
  return false;
}

template <class T, bool isReuseSource = false>
__aicore__ inline void ReduceAnyB64ARCompute(__ubuf__ T *dstAddr, __ubuf__ T *srcAddr, __ubuf__ T *tmpAddr,
                                             const uint32_t srcShape[]) {
  if ((srcShape[1] * sizeof(T)) % 32 == 0) {
    ReduceARImpl<T, Reg::RegTraitNumTwo,
                 Reg::Max<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T, Reg::RegTraitNumTwo>>,
                 Reg::ReduceMax<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T, Reg::RegTraitNumTwo>>, isReuseSource>(
        dstAddr, srcAddr, tmpAddr, srcShape[0], srcShape[1]);
  } else {
    if constexpr (!isReuseSource) {
      ReduceProdCopyUnaligned<T>(tmpAddr, srcAddr, srcShape[0] * srcShape[1]);
      srcAddr = tmpAddr;
    }
    ReduceARReuseSourceUnAligned<
        T, Reg::RegTraitNumTwo, Reg::Max<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T, Reg::RegTraitNumTwo>>,
        Reg::ReduceMax<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T, Reg::RegTraitNumTwo>>>(
        dstAddr, srcAddr, srcShape[0], srcShape[1]);
  }
}

template <class T, bool isReuseSource = false>
__aicore__ inline void ReduceAnyB64RACompute(__ubuf__ T *dstAddr, __ubuf__ T *srcAddr, __ubuf__ T *tmpAddr,
                                             const uint32_t srcShape[]) {
  if ((srcShape[1] * sizeof(T)) % 32 == 0) {
    ReduceRAB64ReuseSource<T, Reg::RegTraitNumTwo,
                           Reg::Max<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T, Reg::RegTraitNumTwo>>,
                           isReuseSource>(dstAddr, srcAddr, tmpAddr, srcShape[1], srcShape[0]);
  } else {
    if constexpr (!isReuseSource) {
      ReduceProdCopyUnaligned<T>(tmpAddr, srcAddr, srcShape[1] * srcShape[0]);
      srcAddr = tmpAddr;
    }
    ReduceRAReuseSourceUnAlignedB64<T, Reg::RegTraitNumTwo,
                                    Reg::Max<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T, Reg::RegTraitNumTwo>>>(
        dstAddr, srcAddr, srcShape[1], srcShape[0]);
  }
}

template <typename T, typename pattern, bool isReuseSource = false>
__aicore__ inline void ReduceAnyImpl(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                                     const LocalTensor<uint8_t> &sharedTmpBuffer, const uint32_t srcShape[],
                                     bool srcInnerPad) {
  CHECK_FUNC_HIGHLEVEL_API(ReduceAny, (T, pattern), (dst, src, sharedTmpBuffer, srcShape, srcInnerPad, srcShape[1]));

  CheckTensorPos<T>(dst, Hardware::UB, "dst", "VECIN/VECCALC/VECOUT", "ReduceAny");
  CheckTensorPos<T>(src, Hardware::UB, "src", "VECIN/VECCALC/VECOUT", "ReduceAny");
  CheckTensorPos<uint8_t>(sharedTmpBuffer, Hardware::UB, "sharedTmpBuffer", "VECIN/VECCALC/VECOUT", "ReduceAny");
  static_assert(SupportType<T, uint8_t, int8_t, int16_t, int32_t, float, int64_t>(),
                "ReduceAny only support uint8_t/int8_t/int16_t/int32_t/float/int64_t data type on current device!");
  static_assert(std::is_same_v<pattern, Pattern::Reduce::AR> || std::is_same_v<pattern, Pattern::Reduce::RA>,
                "ReduceAny only support AR and RA pattern on current device!");

  __ubuf__ T *dstAddr = (__ubuf__ T *)dst.GetPhyAddr();
  __ubuf__ T *srcAddr = (__ubuf__ T *)src.GetPhyAddr();
  LocalTensor<T> tmpBuf = sharedTmpBuffer.ReinterpretCast<T>();
  __ubuf__ T *tmpAddr = (__ubuf__ T *)tmpBuf.GetPhyAddr();
  if constexpr (std::is_same_v<pattern, Pattern::Reduce::AR>) {
    if constexpr (SupportBytes<T, 8>()) {
      ReduceAnyB64ARCompute<T, isReuseSource>(dstAddr, srcAddr, tmpAddr, srcShape);
    } else {
      const bool normalized = ReduceAnyARImpl<T, isReuseSource>(dstAddr, srcAddr, tmpAddr, srcShape[0], srcShape[1]);
      if constexpr (std::is_same_v<T, uint8_t>) {
        if (!normalized) {
          ReduceAnyU8NormalizeDst(dstAddr, srcShape[0]);
        }
      }
    }
  } else {
    if constexpr (SupportBytes<T, 8>()) {
      ReduceAnyB64RACompute<T, isReuseSource>(dstAddr, srcAddr, tmpAddr, srcShape);
    } else {
      if constexpr (std::is_same_v<T, uint8_t>) {
        ReduceRAImpl<T, Reg::RegTraitNumOne, Reg::Or<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T>>, isReuseSource>(
            dstAddr, srcAddr, tmpAddr, srcShape[1], srcShape[0]);
      } else {
        ReduceRAImpl<T, Reg::RegTraitNumOne, Reg::Max<T, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<T>>,
                     isReuseSource>(dstAddr, srcAddr, tmpAddr, srcShape[1], srcShape[0]);
      }
    }
    if constexpr (std::is_same_v<T, uint8_t>) {
      ReduceAnyU8NormalizeDst(dstAddr, srcShape[1]);
    }
  }
}
}  // namespace Internal
}  // namespace ReduceExtendInternal
}  // namespace AscendC
#endif  // AUTOFUSE_REDUCE_EXTEND_REDUCE_ANY_REDUCE_ANY_C310_IMPL_H_
