/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_GATHER_H__
#define __ASCENDC_API_GATHER_H__

template <typename T1>
inline __aicore__ void ZeroGatherPadding(const LocalTensor<T1> &dst, uint32_t row, uint32_t inner_size,
                                         uint32_t row_stride, uint32_t span) {
  // Padding slots are never stored out, but downstream vector ops may read full 256-bit blocks covering
  // them; residual garbage (esp. NaN/Inf) can pollute logical outputs via reductions, so clear defensively.
  // Less than ONE_BLK_SIZE/sizeof(T1) elements per row: scalar cost is negligible vs vector Duplicate.
  const uint32_t begin = row * row_stride + inner_size;
  uint32_t end = row * row_stride + row_stride;
  if (end > span) {
    end = span;
  }
  for (uint32_t i = begin; i < end; ++i) {
    dst.SetValue(i, static_cast<T1>(0));
  }
}

// 向量 Gather 指令要求个数为 8 的倍数：非 8 倍数时按 8 倍数前缀向量 Gather + 尾部标量补齐，
// 避免大 tile 全量标量回退的性能悬崖（尾部最多 7 个元素标量）。
// vec_operand_aligned=false（切片基址不满足 32B 对齐）时整段退化标量，见 GatherRows 行循环注释。
template <typename T1>
inline __aicore__ void GatherWithTail(const LocalTensor<T1> &dst, const LocalTensor<T1> &src0_ub,
                                      const LocalTensor<uint32_t> &src1_offsets, uint32_t dst_pos, uint32_t idx_pos,
                                      uint32_t count, bool vec_operand_aligned = true) {
  const uint32_t vec_count = vec_operand_aligned ? count / 8U * 8U : 0U;
  if (vec_count != 0U) {
    AscendC::Gather(dst[dst_pos], src0_ub, src1_offsets[idx_pos], 0, vec_count);
  }
  for (uint32_t i = vec_count; i < count; ++i) {
    const uint32_t offset = src1_offsets.GetValue(idx_pos + i) / sizeof(T1);
    dst.SetValue(dst_pos + i, src0_ub.GetValue(offset));
  }
}

template <typename T1>
inline __aicore__ void GatherRows(const LocalTensor<T1> &dst, const LocalTensor<T1> &src0_ub,
                                  const LocalTensor<uint32_t> &src1_offsets, uint32_t vectorized_axis_size,
                                  uint32_t inner_size, uint32_t row_stride, uint32_t rows, uint32_t span,
                                  uint32_t offsets_stride) {
  const bool single_shot = (inner_size == 0 || row_stride == 0 || inner_size >= vectorized_axis_size);
  // 行切片向量操作数的基址对齐：AscendC::Gather 的向量操作数须 32B 对齐（910C 设备态无断言，
  // 未对齐直接 VEC trap）。offsets 切片基址 = row * offsets_stride * sizeof(uint32)，
  // 紧凑落盘（offsets_stride == inner）时 inner 非 8 倍数则 row>=1 必不对齐（如 inner=9 时
  // 36B）；dst 切片基址 = row * row_stride * sizeof(T1)。offsets 侧由调用方保证
  // （对齐落盘 offsets_stride 为 8 倍数，或紧凑落盘时 inner 本身 8 倍数），此处校验为安全网；
  // 不满足时整行退化标量。单发路径 idx_pos=dst_pos=0 基址恒对齐，不受影响。
  const bool vec_row_aligned = (offsets_stride % 8U) == 0U && (row_stride % (32U / sizeof(T1))) == 0U;
  // 标量读 offsets 的所有形态都需要 V->S 同步（尾部标量补齐，或整行退化标量）。
  const bool has_scalar_tail =
      single_shot ? ((vectorized_axis_size % 8U) != 0U) : (!vec_row_aligned || ((inner_size % 8U) != 0U));
  if (has_scalar_tail) {
    // src1_offsets is produced by the vector Muls in GatherUbCompute; the scalar tail in GatherWithTail reads it,
    // so a vector-to-scalar sync is required (same pattern as broadcast.h / argmax.h).
    int32_t event_id_v_to_s = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(event_id_v_to_s);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(event_id_v_to_s);
  }
  if (single_shot) {
    GatherWithTail(dst, src0_ub, src1_offsets, 0U, 0U, vectorized_axis_size);
    return;
  }
  // 行不重叠约束：行距小于行内元素数时相邻行写区间重叠（含 ZeroGatherPadding 越界清零
  // 下一行数据），行布局不成立。对齐策略构造 row_stride = Align(inner, 32/sizeof(T1)) >= inner
  // 恒满足；本断言兜底非构造来源的视图。
  ASCENDC_ASSERT((row_stride >= inner_size), {
    KERNEL_LOG(KERNEL_ERROR, "row_stride(%u) must be >= inner_size(%u) to avoid row overlap!", row_stride, inner_size);
  });
  for (uint32_t row = 0; row < rows; ++row) {
    GatherWithTail(dst, src0_ub, src1_offsets, row * row_stride, row * offsets_stride, inner_size, vec_row_aligned);
    ZeroGatherPadding(dst, row, inner_size, row_stride, span);
  }
}

template <typename T1, typename T2>
inline __aicore__ void GatherUbCompute(const LocalTensor<T1> &dst, const LocalTensor<T1> &src0_ub,
                                       const LocalTensor<T2> &src1_ub, LocalTensor<uint8_t> &tmp_buf, uint32_t offset,
                                       uint32_t vectorized_axis_size, uint32_t inner_size, uint32_t row_stride,
                                       uint32_t rows, uint32_t span, uint32_t offsets_stride, int32_t data_bytes_t1) {
  // 落盘元素数：对齐落盘（offsets_stride > inner）时为 rows * offsets_stride（含 padding 槽，
  // padding 槽参与 Cast/Muls 产生 junk，不被行切片读取，无害）；紧凑落盘时等于逻辑元素数。
  const uint32_t staged_count = (rows > 0U) ? rows * offsets_stride : vectorized_axis_size;
  int32_t event_id_mte2_to_v = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
  int32_t event_id_mte3_to_v = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V));
  AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(event_id_mte2_to_v);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(event_id_mte2_to_v);
  AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(event_id_mte3_to_v);
  AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(event_id_mte3_to_v);
  if constexpr (AscendC::IsSameType<T2, int64_t>::value) {
    auto src1_tmp_ub = tmp_buf[offset].template ReinterpretCast<int32_t>();
    src1_tmp_ub.SetSize(staged_count);
    AscendC::Cast(src1_tmp_ub, src1_ub, AscendC::RoundMode::CAST_NONE, staged_count);
    AscendC::Muls(src1_tmp_ub, src1_tmp_ub, data_bytes_t1, staged_count);
    auto src1_offsets = src1_tmp_ub.template ReinterpretCast<uint32_t>();
    GatherRows(dst, src0_ub, src1_offsets, vectorized_axis_size, inner_size, row_stride, rows, span, offsets_stride);
  } else {
    auto src1_mul_ub = src1_ub;
    AscendC::Muls(src1_mul_ub, src1_mul_ub, data_bytes_t1, staged_count);
    auto src1_offsets = src1_mul_ub.template ReinterpretCast<uint32_t>();
    GatherRows(dst, src0_ub, src1_offsets, vectorized_axis_size, inner_size, row_stride, rows, span, offsets_stride);
  }
}

template <typename T1, typename T2>
inline __aicore__ void GatherUbNotFullLoad(const LocalTensor<T1> &dst, const GlobalTensor<T1> &src0,
                                           const GlobalTensor<T2> &src1, uint32_t vectorized_axis_size,
                                           LocalTensor<uint8_t> &tmp_buf, uint32_t inner_size = 0,
                                           uint32_t row_stride = 0) {
  AscendC::DataCopyExtParams param_src1;
  param_src1.blockCount = 1;
  param_src1.blockLen = vectorized_axis_size * sizeof(T2);
  param_src1.srcStride = 0;
  param_src1.dstStride = 0;

  auto src1_ub = tmp_buf[0].template ReinterpretCast<T2>();
  src1_ub.SetSize(vectorized_axis_size);
  AscendC::DataCopyPad(src1_ub, src1, param_src1, AscendC::DataCopyPadExtParams<T2>());
  int32_t event_id_mte2_to_s = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S));
  AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(event_id_mte2_to_s);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(event_id_mte2_to_s);
  const bool padded = inner_size > 0 && row_stride > 0 && inner_size < vectorized_axis_size;
  if (!padded) {
    for (uint32_t i = 0; i < vectorized_axis_size; i++) {
      T2 index = src1_ub.GetValue(i);
      T1 value = src0.GetValue(static_cast<uint64_t>(index));
      dst.SetValue(i, value);
    }
    return;
  }
  ASCENDC_ASSERT((vectorized_axis_size % inner_size == 0), {
    KERNEL_LOG(KERNEL_ERROR, "vectorized_axis_size(%u) must be divisible by inner_size(%u)!", vectorized_axis_size,
               inner_size);
  });
  const uint32_t rows = vectorized_axis_size / inner_size;
  const uint32_t span = (rows - 1U) * row_stride + inner_size;
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t i = 0; i < inner_size; ++i) {
      T2 index = src1_ub.GetValue(row * inner_size + i);
      T1 value = src0.GetValue(static_cast<uint64_t>(index));
      dst.SetValue(row * row_stride + i, value);
    }
    ZeroGatherPadding(dst, row, inner_size, row_stride, span);
  }
}

// offsets 暂存行距：紧凑落盘为 inner 本身；仅当 padded 且 inner 非 8 倍数且 >= 8（行内存在
// 向量子调用）时按 8 元素对齐行距落盘，保证每行切片基址 32B 对齐。inner < 8 时行内无向量
// 子调用（vec_count=0 纯标量），无需扩容落盘。
inline __aicore__ uint32_t GatherOffsetsStride(uint32_t inner_size, bool padded) {
  if (!padded || inner_size < 8U || (inner_size % 8U) == 0U) {
    return inner_size;
  }
  return (inner_size + 7U) / 8U * 8U;
}

template <typename T1, typename T2>
inline __aicore__ void GatherUbFullLoad(const LocalTensor<T1> &dst, const GlobalTensor<T1> &src0,
                                        const GlobalTensor<T2> &src1, uint32_t param_last_axis_size,
                                        uint32_t vectorized_axis_size, uint32_t param_last_axis_bytes,
                                        uint32_t offsets_staged_bytes, LocalTensor<uint8_t> &tmp_buf,
                                        uint32_t inner_size = 0, uint32_t row_stride = 0) {
  AscendC::DataCopyExtParams param_src0;
  param_src0.blockCount = 1;
  param_src0.blockLen = param_last_axis_size * sizeof(T1);
  param_src0.srcStride = 0;
  param_src0.dstStride = 0;

  AscendC::DataCopyExtParams param_src1;
  param_src1.blockCount = 1;
  param_src1.blockLen = vectorized_axis_size * sizeof(T2);
  param_src1.srcStride = 0;
  param_src1.dstStride = 0;

  const bool padded = inner_size > 0 && row_stride > 0 && inner_size < vectorized_axis_size;
  ASCENDC_ASSERT((inner_size == 0U || vectorized_axis_size % inner_size == 0U), {
    KERNEL_LOG(KERNEL_ERROR, "vectorized_axis_size(%u) must be divisible by inner_size(%u)!", vectorized_axis_size,
               inner_size);
  });
  const uint32_t rows = padded ? vectorized_axis_size / inner_size : 0U;
  const uint32_t span = padded ? (rows - 1U) * row_stride + inner_size : 0U;
  const uint32_t offsets_stride = GatherOffsetsStride(inner_size, padded);
  const bool offsets_pad_layout = offsets_stride > inner_size;

  auto src0_ub = tmp_buf[0].template ReinterpretCast<T1>();
  src0_ub.SetSize(param_last_axis_size);
  uint32_t offset = param_last_axis_bytes;
  auto src1_ub = tmp_buf[offset].template ReinterpretCast<T2>();
  src1_ub.SetSize(offsets_pad_layout ? rows * offsets_stride : vectorized_axis_size);
  offset += offsets_staged_bytes;

  int32_t event_id_v_to_mte2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
  int32_t event_id_v_to_mte3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
  int32_t event_id_mte3_to_mte2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
  int32_t event_id_mte2_to_mte3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_MTE3));

  AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(event_id_v_to_mte2);
  AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(event_id_v_to_mte2);
  AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event_id_mte3_to_mte2);
  AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event_id_mte3_to_mte2);

  AscendC::DataCopyPad(src0_ub, src0, param_src0, AscendC::DataCopyPadExtParams<T1>());
  if (offsets_pad_layout) {
    // 对齐落盘（单次跨行 DataCopyPad）：实测（见 test_dcpad_multiblock_rounded_block_advance）
    // UB 侧相邻块的推进量 = "前块补齐到 32B 整数倍后实际占用的字节数 + dstStride*32B"，
    // 不是前块数据本身的字节数（blockLen）。T2=int32 时每块实际占用 = AlignUp(inner,8)*4 =
    // offsets_stride*4，dstStride=0 即得对齐行距；T2=int64 时每块实际占用按 8B 粒度补齐，
    // 需周期 = 8*offsets_stride 保证 cast 后 uint32 行基址 32B 对齐，差额用 dstStride（32B 块）
    // 补足；行 padding 槽由 Pad dummy 填充（不被读取）。
    AscendC::DataCopyExtParams param_pad;
    param_pad.blockCount = rows;
    param_pad.blockLen = inner_size * sizeof(T2);
    param_pad.srcStride = 0;
    if constexpr (AscendC::IsSameType<T2, int64_t>::value) {
      const uint32_t block_bytes = (inner_size * 8U + 31U) / 32U * 32U;
      const uint32_t period = 8U * offsets_stride;
      param_pad.dstStride = (period > block_bytes) ? ((period - block_bytes) / 32U) : 0U;
    } else {
      param_pad.dstStride = 0;
    }
    AscendC::DataCopyPad(src1_ub, src1, param_pad, AscendC::DataCopyPadExtParams<T2>());
  } else {
    AscendC::DataCopyPad(src1_ub, src1, param_src1, AscendC::DataCopyPadExtParams<T2>());
  }

  GatherUbCompute(dst, src0_ub, src1_ub, tmp_buf, offset, vectorized_axis_size, inner_size, row_stride, rows, span,
                  offsets_stride, sizeof(T1));

  AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event_id_v_to_mte3);
  AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event_id_v_to_mte3);
  AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event_id_mte2_to_mte3);
  AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event_id_mte2_to_mte3);
}

template <typename T1, typename T2>
inline __aicore__ void GatherExtend(const LocalTensor<T1> &dst, const GlobalTensor<T1> &src0,
                                    const GlobalTensor<T2> &src1, uint32_t param_last_axis_size,
                                    uint32_t vectorized_axis_size, LocalTensor<uint8_t> &tmp_buf,
                                    uint32_t inner_size = 0, uint32_t row_stride = 0) {
  const bool padded = inner_size > 0 && row_stride > 0 && inner_size < vectorized_axis_size;
  if (tmp_buf.GetSize() < vectorized_axis_size * sizeof(T2)) {  // tmpbuffer smaller than index space: read both from GM
    if (!padded) {
      for (uint32_t i = 0; i < vectorized_axis_size; i++) {
        T2 index = src1.GetValue(i);
        T1 value = src0.GetValue(static_cast<uint64_t>(index));
        dst.SetValue(i, value);
      }
      return;
    }
    ASCENDC_ASSERT((vectorized_axis_size % inner_size == 0), {
      KERNEL_LOG(KERNEL_ERROR, "vectorized_axis_size(%u) must be divisible by inner_size(%u)!", vectorized_axis_size,
                 inner_size);
    });
    const uint32_t rows = vectorized_axis_size / inner_size;
    const uint32_t span = (rows - 1U) * row_stride + inner_size;
    for (uint32_t row = 0; row < rows; ++row) {
      for (uint32_t i = 0; i < inner_size; ++i) {
        T2 index = src1.GetValue(row * inner_size + i);
        T1 value = src0.GetValue(static_cast<uint64_t>(index));
        dst.SetValue(row * row_stride + i, value);
      }
      ZeroGatherPadding(dst, row, inner_size, row_stride, span);
    }
    return;
  }
  uint32_t param_last_axis_bytes = AscendC::AlignUp(param_last_axis_size * sizeof(T1), ONE_BLK_SIZE);
  // offsets 暂存需求按落盘布局计算：对齐落盘（inner 非 8 倍数且 >= 9）时为
  // rows * AlignUp(inner, 8)，大于紧凑布局；tmp 不足时回落 NotFullLoad（紧凑+标量行）。
  const uint32_t offsets_stride = GatherOffsetsStride(inner_size, padded);
  const uint32_t staged_count = padded ? (vectorized_axis_size / inner_size) * offsets_stride : vectorized_axis_size;
  uint32_t offsets_staged_bytes = AscendC::AlignUp(staged_count * sizeof(T2), ONE_BLK_SIZE);
  uint32_t ub_full_load_bytes = 0;
  if constexpr (AscendC::IsSameType<T2, int64_t>::value) {
    ub_full_load_bytes = param_last_axis_bytes + offsets_staged_bytes + staged_count * sizeof(uint32_t);
  } else {
    ub_full_load_bytes = param_last_axis_bytes + offsets_staged_bytes;
  }
  if (tmp_buf.GetSize() < ub_full_load_bytes) {  // index from UB, param from GM
    GatherUbNotFullLoad(dst, src0, src1, vectorized_axis_size, tmp_buf, inner_size, row_stride);
  } else {  // both from UB
    GatherUbFullLoad(dst, src0, src1, param_last_axis_size, vectorized_axis_size, param_last_axis_bytes,
                     offsets_staged_bytes, tmp_buf, inner_size, row_stride);
  }
}
#endif  // __ASCENDC_API_GATHER_H__
