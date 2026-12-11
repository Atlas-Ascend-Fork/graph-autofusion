/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __ASCENDC_API_COMPARE_H__
#define __ASCENDC_API_COMPARE_H__

inline __aicore__ void TmpDupInt64(int64_t src, AscendC::LocalTensor<uint8_t> &tmp_buf) {
  uint16_t bit_00 = src & 0xFFFF;        // 最低16位
  uint16_t bit_16 = src >> 16 & 0xFFFF;  // 次低16位
  uint16_t bit_32 = src >> 32 & 0xFFFF;  // 次高16位
  uint16_t bit_48 = src >> 48 & 0xFFFF;  // 最高16位

  constexpr uint32_t TRANSPOSE_MIN_NUM = 16;
  constexpr uint32_t TRANSPOSE_MIN_CUBE_BYTE_SIZE = TRANSPOSE_MIN_NUM * TRANSPOSE_MIN_NUM * sizeof(uint16_t);

  AscendC::LocalTensor<uint16_t> init_buf = KernelUtils::NewTensor<uint16_t>(tmp_buf, 0, TRANSPOSE_MIN_CUBE_BYTE_SIZE);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 0], bit_00, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 1], bit_16, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 2], bit_32, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 3], bit_48, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 4], bit_00, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 5], bit_16, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 6], bit_32, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 7], bit_48, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 8], bit_00, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 9], bit_16, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 10], bit_32, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 11], bit_48, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 12], bit_00, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 13], bit_16, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 14], bit_32, TRANSPOSE_MIN_NUM);
  Duplicate(init_buf[TRANSPOSE_MIN_NUM * 15], bit_48, TRANSPOSE_MIN_NUM);
  AscendC::PipeBarrier<PIPE_V>();
  Transpose(init_buf, init_buf);
}

// int64 EQ/NE 减法方案的中间缓冲、指令参数与主循环每批的规模。
// sub_res 存放按 int32 分段相减的差值，起始处复用为 CompareScalar 的位掩码（cmp_res）和 Select 的结果（sel_res）；
// cast_res 存放差值转换成的 float；all_one 为 Select 在比较成立处填充的 1。
struct Int64ScalarEqNeCtx {
  LocalTensor<int32_t> sub_res;
  LocalTensor<int64_t> sub_res_64;
  LocalTensor<float> cast_res;
  LocalTensor<uint8_t> cmp_res;
  LocalTensor<half> sel_res;
  LocalTensor<half> all_one;
  BinaryRepeatParams sub_params;  // 单块数据源每个 repeat 都读首个 block
  BinaryRepeatParams sel_params;  // 位掩码与全 1 张量每个 repeat 都读首个 block
  uint32_t max_do_rpt_num;        // 主循环每批的 repeat 次数
  uint32_t max_dst_rpt_num;       // 主循环每批 Select 的 repeat 次数
  uint32_t max_dst_size;          // 主循环每批输出的元素个数
};

// 两块中间缓冲（int32 差值、float 差值）各自的大小；0 表示临时空间放不下减法方案的中间结果
inline __aicore__ uint32_t GetInt64EqNeEachPartBytes(const uint32_t tmp_bytes) {
  constexpr uint32_t PARTITION_NUMBER = sizeof(int32_t) + sizeof(float);
  const uint32_t rest_buf_byte_size = tmp_bytes - ONE_BLK_SIZE - ONE_REPEAT_BYTE_SIZE;
  return rest_buf_byte_size / PARTITION_NUMBER / ONE_REPEAT_BYTE_SIZE * ONE_REPEAT_BYTE_SIZE;
}

inline __aicore__ Int64ScalarEqNeCtx MakeInt64ScalarEqNeCtx(LocalTensor<uint8_t> &tmp_buf,
                                                            const uint32_t each_part_buf_byte_size) {
  constexpr uint32_t RATIO = sizeof(int64_t) / sizeof(int32_t);
  constexpr uint32_t ONE_RPT_SIZE = KernelUtils::RptSize<int32_t>();
  Int64ScalarEqNeCtx ctx;
  ctx.all_one = KernelUtils::NewTensor<half>(tmp_buf, ONE_BLK_SIZE, KernelUtils::RptSize<half>());
  Duplicate(ctx.all_one, (half)1.0f, KernelUtils::RptSize<half>());

  //   1. sub_res：Sub 的结果，复用为 CompareScalar 与 Select 的结果
  //   2. cast_res：Sub 的结果由 int64 转成 float
  ctx.sub_res = KernelUtils::NewTensor<int32_t>(tmp_buf, ONE_BLK_SIZE + ONE_REPEAT_BYTE_SIZE, each_part_buf_byte_size);
  ctx.sub_res_64 = ctx.sub_res.template ReinterpretCast<int64_t>();
  const uint32_t offset = ONE_BLK_SIZE + ONE_REPEAT_BYTE_SIZE + each_part_buf_byte_size * sizeof(int32_t);
  ctx.cast_res = KernelUtils::NewTensor<float>(tmp_buf, offset, each_part_buf_byte_size);

  // reuse buf from sub_res for CompareScalar & Select
  LocalTensor<uint8_t> sub_res_reuse_buf = ctx.sub_res.template ReinterpretCast<uint8_t>();
  ctx.cmp_res = KernelUtils::NewTensor<uint8_t>(sub_res_reuse_buf, 0, each_part_buf_byte_size);
  ctx.sel_res = KernelUtils::NewTensor<half>(sub_res_reuse_buf, each_part_buf_byte_size, each_part_buf_byte_size);

  ctx.sub_params.src1BlkStride = 0;
  ctx.sub_params.src1RepStride = 0;
  ctx.sel_params.src0BlkStride = 0;
  ctx.sel_params.src0RepStride = 0;
  ctx.sel_params.src1BlkStride = 0;
  ctx.sel_params.src1RepStride = 0;

  const uint32_t max_buf_rpt_num = KernelUtils::RptNum<int32_t>(ctx.sub_res.GetSize());
  ctx.max_do_rpt_num = KernelUtils::Min(MAX_REPEAT_TIME, max_buf_rpt_num);
  const uint32_t max_do_size = ctx.max_do_rpt_num * ONE_RPT_SIZE;
  ctx.sub_params.blockNumber = KernelUtils::BlkNum<int32_t>(max_do_size);  // real block number
  ctx.max_dst_rpt_num = ctx.max_do_rpt_num / RATIO;
  ctx.max_dst_size = max_do_size / RATIO;
  ctx.sel_params.blockNumber = KernelUtils::BlkNum<half>(ctx.max_dst_size);  // real block number
  return ctx;
}

// 减法方案的单批处理：src0 与单块数据源 src1（int32 视图）分段相减，差值转成 float 后与 0 比较，
// Select 成 0/1 再写回 dst。sub_cnt / sub_rpt 为 Sub 的元素个数与 repeat 次数，cast_cnt / cmp_cnt 为
// Cast 与 CompareScalar 的元素个数，sel_rpt 为 Select 的 repeat 次数。
template <typename T>
inline __aicore__ void CompareInt64EqNeBatch(Int64ScalarEqNeCtx &ctx, const LocalTensor<T> &dst,
                                             const LocalTensor<int32_t> &src0, const LocalTensor<int32_t> &src1,
                                             const uint32_t calc_size, const CMPMODE mode, const uint32_t sub_cnt,
                                             const uint32_t sub_rpt, const uint32_t cast_cnt, const uint32_t cmp_cnt,
                                             const uint32_t sel_rpt) {
  constexpr uint32_t RATIO = sizeof(int64_t) / sizeof(int32_t);
  AscendC::Sub(ctx.sub_res[0], src0[calc_size], src1[0], sub_cnt, sub_rpt, ctx.sub_params);
  AscendC::Cast(ctx.cast_res[0], ctx.sub_res_64[0], AscendC::RoundMode::CAST_RINT, cast_cnt);
  AscendC::CompareScalar(ctx.cmp_res[0], ctx.cast_res[0], 0.0f, mode, cmp_cnt);
  AscendC::Select(ctx.sel_res[0],                             // output
                  ctx.cmp_res[0],                             // condition
                  ctx.all_one[0],                             // then
                  (half)0,                                    // else
                  AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,  // scalar mode
                  KernelUtils::RptSize<half>(),               // mask
                  sel_rpt,                                    // repeat times
                  ctx.sel_params);
  AscendC::Cast(dst[calc_size / RATIO], ctx.sel_res[0], AscendC::RoundMode::CAST_NONE, cast_cnt);
}

// 逐元素比较，用于临时空间放不下减法方案中间结果的场景
template <typename T>
inline __aicore__ void CompareInt64ScalarElementwise(const LocalTensor<T> &dst, const LocalTensor<int64_t> &src0,
                                                     const int64_t src1, const CMPMODE mode, const uint32_t cal_cnt) {
  for (uint32_t i = 0U; i < cal_cnt; ++i) {
    const bool equal = src0.GetValue(i) == src1;
    dst.SetValue(i, (mode == CMPMODE::NE) != equal ? static_cast<T>(1) : static_cast<T>(0));
  }
}

// int64 标量与 tensor 的 EQ/NE：按减法方案分批比较；临时空间不足时退化为逐元素比较。
// src1_buf 为已写入 src1 的单块缓冲，tmp_buf 的首块即 src1_buf。
template <typename T>
inline __aicore__ void CompareScalarExtendInt64EqNe(const LocalTensor<T> &dst, const LocalTensor<int64_t> &src0,
                                                    const int64_t src1, const LocalTensor<int64_t> &src1_buf,
                                                    const CMPMODE mode, const uint32_t cal_cnt,
                                                    LocalTensor<uint8_t> &tmp_buf) {
  constexpr uint32_t RATIO = sizeof(int64_t) / sizeof(int32_t);
  constexpr uint32_t ONE_RPT_SIZE = KernelUtils::RptSize<int32_t>();
  const uint32_t each_part_buf_byte_size = GetInt64EqNeEachPartBytes(tmp_buf.GetSize());
  if (each_part_buf_byte_size == 0U) {
    // 临时空间放不下减法方案的中间结果：退化为逐元素比较，避免下方按 0 步长循环
    CompareInt64ScalarElementwise(dst, src0, src1, mode, cal_cnt);
    return;
  }

  Int64ScalarEqNeCtx ctx = MakeInt64ScalarEqNeCtx(tmp_buf, each_part_buf_byte_size);
  LocalTensor<int32_t> src0_new = src0.ReinterpretCast<int32_t>();
  LocalTensor<int32_t> src1_new = src1_buf.ReinterpretCast<int32_t>();
  const uint32_t size = cal_cnt * RATIO;
  const uint32_t max_do_size = ctx.max_do_rpt_num * ONE_RPT_SIZE;

  // ----- Step3.1: do compare: do max repeat once time -----
  uint32_t calc_size = 0;
  for (; calc_size + max_do_size <= size; calc_size += max_do_size) {
    CompareInt64EqNeBatch<T>(ctx, dst, src0_new, src1_new, calc_size, mode, ONE_RPT_SIZE, ctx.max_do_rpt_num,
                             ctx.max_dst_size, ctx.max_dst_size, ctx.max_dst_rpt_num);
  }

  // ----- Step3.2: do compare: do rest repeats -----
  if (calc_size + ONE_RPT_SIZE <= size) {
    const uint32_t left_rpt_num = KernelUtils::RptNum<int32_t>(size - calc_size);
    const uint32_t do_size = left_rpt_num * ONE_RPT_SIZE;
    CompareInt64EqNeBatch<T>(ctx, dst, src0_new, src1_new, calc_size, mode, ONE_RPT_SIZE, left_rpt_num, do_size / RATIO,
                             do_size, left_rpt_num);
    calc_size += do_size;
  }

  // ----- Step3.3: do compare: do rest blocks -----
  if (calc_size < size) {
    const uint32_t left_size = size - calc_size;
    const uint32_t dst_size = left_size / RATIO;
    const uint32_t mask = KernelUtils::SizeAlign(left_size, KernelUtils::BlkSize<int32_t>());
    ctx.sub_params.blockNumber = KernelUtils::BlkNum<int32_t>(mask);
    ctx.sel_params.blockNumber = KernelUtils::SizeAlign(dst_size, KernelUtils::BlkSize<half>());
    CompareInt64EqNeBatch<T>(ctx, dst, src0_new, src1_new, calc_size, mode, mask, 1U, dst_size, ONE_RPT_SIZE, 1U);
  }
}

// 定义在 compare_v2.h（依赖其中的 int64 Ordering 实现）：int64 数据与单块数据源的大小比较（LT/LE/GT/GE）
inline __aicore__ void CompareScalarExtendInt64Ordering(const AscendC::LocalTensor<uint8_t> &dst,
                                                        const AscendC::LocalTensor<int64_t> &src0,
                                                        const AscendC::LocalTensor<int64_t> &src1, const CMPMODE mode,
                                                        const uint32_t cal_cnt, AscendC::LocalTensor<uint8_t> &tmp_buf);

template <typename T>
inline __aicore__ void CompareScalarExtend(const AscendC::LocalTensor<T> &dst,         // output
                                           const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                           const int64_t src1,                         // input 1 is a constant
                                           CMPMODE mode,                               // compare mode
                                           const uint32_t cal_cnt,                     // total numbers
                                           AscendC::LocalTensor<uint8_t> &tmp_buf) {
  // ------ Step1: duplicate tensors -----
  TmpDupInt64(src1, tmp_buf);
  LocalTensor<int64_t> src1_buf = KernelUtils::NewTensor<int64_t>(tmp_buf, 0, KernelUtils::BlkSize<int64_t>());
  LocalTensor<uint8_t> rest_buf = tmp_buf[ONE_BLK_SIZE].template ReinterpretCast<uint8_t>();

  if (mode == CMPMODE::LT || mode == CMPMODE::LE || mode == CMPMODE::GT || mode == CMPMODE::GE) {
    // 下面的减法方案分段相减不传递借位，差值的符号不可靠，只能判断是否为 0；大小比较改走 compare_v2.h 的实现
    ASSERT(sizeof(T) == sizeof(uint8_t) &&
           "CompareScalarExtend LT/LE/GT/GE only supports uint8_t output when DataType is int64.");
    CompareScalarExtendInt64Ordering(dst.template ReinterpretCast<uint8_t>(), src0, src1_buf, mode, cal_cnt, rest_buf);
    return;
  }
  CompareScalarExtendInt64EqNe(dst, src0, src1, src1_buf, mode, cal_cnt, tmp_buf);
}

inline __aicore__ void ApplyCompareMode(LocalTensor<int32_t> &inter_buf, CMPMODE mode, uint32_t num_elements) {
  // 根据比较模式进行不同的后处理
  switch (mode) {
    case CMPMODE::GE:
      AscendC::Adds(inter_buf, inter_buf, (int32_t)1, num_elements);
      AscendC::PipeBarrier<PIPE_V>();
    case CMPMODE::GT:
      AscendC::Maxs(inter_buf, inter_buf, (int32_t)0, num_elements);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mins(inter_buf, inter_buf, (int32_t)1, num_elements);
      break;

    case CMPMODE::LE:
      AscendC::Adds(inter_buf, inter_buf, (int32_t)(-1), num_elements);
      AscendC::PipeBarrier<PIPE_V>();
    case CMPMODE::LT:
    case CMPMODE::NE:
      AscendC::Maxs(inter_buf, inter_buf, (int32_t)(-1), num_elements);
      AscendC::PipeBarrier<PIPE_V>();
      if (mode == CMPMODE::NE) {
        AscendC::Mins(inter_buf, inter_buf, (int32_t)1, num_elements);
      } else {
        AscendC::Mins(inter_buf, inter_buf, (int32_t)0, num_elements);
      }
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul(inter_buf, inter_buf, inter_buf, num_elements);
      break;
    default:
      break;
  }
  AscendC::PipeBarrier<PIPE_V>();
}

template <typename OutT>
inline __aicore__ void PerformTypeConversion(const LocalTensor<OutT> &dst, LocalTensor<int32_t> &inter_buf,
                                             uint32_t offset, uint32_t num_elements) {
  // int32 -> int16
  LocalTensor<int16_t> int16_buf = inter_buf.template ReinterpretCast<int16_t>();
  AscendC::Cast(int16_buf, inter_buf, RoundMode::CAST_NONE, num_elements);

  // int16 -> half
  LocalTensor<half> half_buf = inter_buf.template ReinterpretCast<half>();
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(half_buf, int16_buf, RoundMode::CAST_NONE, num_elements);

  // half -> OutT
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(dst[offset], half_buf, RoundMode::CAST_NONE, num_elements);
}

// 处理标量比较的一个计算块
template <typename OutT>
inline __aicore__ void ProcessScalarCompareBlock(const LocalTensor<OutT> &dst, const LocalTensor<int32_t> &src0,
                                                 const LocalTensor<int32_t> &tensor_src1,
                                                 LocalTensor<int32_t> &inter_buf, uint32_t offset, uint32_t mask,
                                                 uint32_t repeat_times, uint32_t num_elements, CMPMODE mode,
                                                 const BinaryRepeatParams &binary_param) {
  AscendC::Sub(inter_buf, src0[offset], tensor_src1[0], mask, repeat_times, binary_param);
  AscendC::PipeBarrier<PIPE_V>();

  ApplyCompareMode(inter_buf, mode, num_elements);
  PerformTypeConversion(dst, inter_buf, offset, num_elements);
}

template <typename OutT>
inline __aicore__ void CompareScalarExtendInt32(const LocalTensor<OutT> &dst, const LocalTensor<int32_t> &src0,
                                                const int32_t scalar_src1, CMPMODE mode, const uint32_t cal_cnt,
                                                LocalTensor<uint8_t> &tmp_buf) {
  uint32_t tmp_buf_size = tmp_buf.GetSize() * sizeof(uint8_t) - ONE_BLK_SIZE;
  uint32_t loop_cnt;
  uint32_t repeat_times = MAX_REPEAT_TIME;
  uint32_t one_blk_num = KernelUtils::BlkSize<int32_t>();
  uint32_t one_repeat_num = KernelUtils::RptSize<int32_t>();
  // 计算循环参数
  if (tmp_buf_size >= (ONE_REPEAT_BYTE_SIZE * MAX_REPEAT_TIME)) {
    loop_cnt = cal_cnt / (one_repeat_num * MAX_REPEAT_TIME);
  } else {
    repeat_times = tmp_buf_size / ONE_REPEAT_BYTE_SIZE;
    loop_cnt = cal_cnt / (repeat_times * one_repeat_num);
  }

  uint32_t one_step_num = repeat_times * one_repeat_num;
  LocalTensor<int32_t> tensor_src1 = tmp_buf[0].template ReinterpretCast<int32_t>();
  tensor_src1.SetSize(one_blk_num);
  Duplicate(tensor_src1, scalar_src1, one_blk_num);

  uint32_t inter_buf_offset = KernelUtils::BlkAlign<uint8_t>(one_blk_num * sizeof(int32_t));
  LocalTensor<int32_t> inter_buf = tmp_buf[inter_buf_offset].template ReinterpretCast<int32_t>();
  inter_buf.SetSize(one_step_num);

  BinaryRepeatParams binary_param(1, 1, 0, 8, 8, 0);
  uint64_t mask = one_repeat_num;
  uint32_t offset = 0;
  // 主循环处理
  for (uint32_t i = 0; i < loop_cnt; i++) {
    ProcessScalarCompareBlock(dst, src0, tensor_src1, inter_buf, offset, mask, repeat_times, one_step_num, mode,
                              binary_param);
    offset += one_step_num;
  }
  // 剩余完整repeat块处理
  uint32_t remain_rpt_times = (cal_cnt - offset) / one_repeat_num;
  uint32_t remain_nums = remain_rpt_times * one_repeat_num;

  if (remain_rpt_times != 0) {
    ProcessScalarCompareBlock(dst, src0, tensor_src1, inter_buf, offset, mask, remain_rpt_times, remain_nums, mode,
                              binary_param);
    offset += remain_nums;
  }
  // 尾部处理
  uint32_t calc_tail = cal_cnt - offset;
  if (calc_tail != 0) {
    uint32_t aligned_tail = KernelUtils::BlkAlign<int32_t>(calc_tail);
    BinaryRepeatParams tail_param(1, 1, 0, 8, 8, 0);
    tail_param.src0RepStride = aligned_tail;
    tail_param.dstRepStride = aligned_tail;
    ProcessScalarCompareBlock(dst, src0, tensor_src1, inter_buf, offset, calc_tail, 1, calc_tail, mode, tail_param);
  }
}

template <typename InT, typename OutT>
inline __aicore__ void CompareScalarExtend(const LocalTensor<OutT> &dst, const LocalTensor<InT> &src,
                                           const InT constant_y, CMPMODE mode, const uint32_t cal_cnt,
                                           LocalTensor<uint8_t> &tmp_buf) {
  // 如果输入是int32, 且model是GE/GT/LE/LT/NE, 则走特化处理方法
  if constexpr (AscendC::IsSameType<InT, int32_t>::value) {
    if (mode == CMPMODE::GT || mode == CMPMODE::GE || mode == CMPMODE::LE || mode == CMPMODE::LT ||
        mode == CMPMODE::NE) {
      return CompareScalarExtendInt32(dst, src, constant_y, mode, cal_cnt, tmp_buf);
    }
  }

  constexpr int32_t one_block_cnt = ONE_BLK_SIZE / sizeof(InT);
  constexpr uint16_t compare_size = KernelUtils::BlkAlign<uint8_t>((64 * MAX_REPEAT_TIMES) / 8);
  constexpr uint16_t max_compare_size = (compare_size > 3072) ? 3072 : compare_size;
  constexpr uint16_t max_block_cnt = max_compare_size / sizeof(InT);
  const int32_t loop_num = cal_cnt / max_block_cnt;
  uint32_t tmp_offset = 0;
  LocalTensor<half> tensor_src1 = tmp_buf[0].template ReinterpretCast<half>();
  tensor_src1.SetSize(KernelUtils::BlkSize<half>());
  Duplicate(tensor_src1, (half)1.0, KernelUtils::BlkSize<half>());
  tmp_offset += ONE_BLK_SIZE;
  LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
  compare_out.SetSize(max_block_cnt / 8);
  tmp_offset += max_block_cnt * sizeof(uint8_t) / 8;
  LocalTensor<half> select_out = tmp_buf[tmp_offset].template ReinterpretCast<half>();
  select_out.SetSize(max_block_cnt);
  tmp_offset += max_block_cnt * sizeof(half);
  BinaryRepeatParams binary_param(1, 0, 0, 8, 0, 0);
  constexpr uint16_t one_repeat_cnt_half = KernelUtils::RptSize<half>();
  constexpr int32_t one_repeat_cnt_in = KernelUtils::RptSize<InT>();
  constexpr int32_t one_repeat_cnt_out = KernelUtils::RptSize<OutT>();
  constexpr uint64_t cast_mask = sizeof(OutT) > sizeof(half) ? one_repeat_cnt_out : one_repeat_cnt_half;
  UnaryRepeatParams cast_param{1, 1, 8 * cast_mask / one_repeat_cnt_out, 8 * cast_mask / one_repeat_cnt_half};
  int32_t cnt = 0;
  int loop = 0;
  for (loop = 0; loop < loop_num; loop++) {
    AscendC::PipeBarrier<PIPE_V>();
    CompareScalar(compare_out[0], src[cnt], constant_y, mode, one_repeat_cnt_in, max_block_cnt / one_repeat_cnt_in,
                  {1, 1, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    Select(select_out[0], compare_out[0], tensor_src1[0], (half)0.0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
           one_repeat_cnt_half, max_block_cnt / one_repeat_cnt_half, {1, 0, 0, 8, 0, 0});
    AscendC::PipeBarrier<PIPE_V>();
    Cast(dst[cnt], select_out[0], RoundMode::CAST_NONE, cast_mask, max_block_cnt / cast_mask, cast_param);
    cnt += max_block_cnt;
  }
  // loop for repeat
  int32_t left_cnt_num = cal_cnt % max_block_cnt;
  if (left_cnt_num >= one_repeat_cnt_in) {
    int32_t do_block_cnt = left_cnt_num / one_repeat_cnt_in * one_repeat_cnt_in;
    AscendC::PipeBarrier<PIPE_V>();
    CompareScalar(compare_out[0], src[cnt], constant_y, mode, one_repeat_cnt_in, do_block_cnt / one_repeat_cnt_in,
                  {1, 1, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    Select(select_out[0], compare_out[0], tensor_src1[0], (half)0.0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
           one_repeat_cnt_half, (do_block_cnt + one_repeat_cnt_half - 1) / one_repeat_cnt_half, binary_param);
    AscendC::PipeBarrier<PIPE_V>();
    Cast(dst[cnt], select_out[0], RoundMode::CAST_NONE, do_block_cnt);
    cnt += do_block_cnt;
  }
  int32_t block_cnt = DivCeil((int32_t)cal_cnt - cnt, one_block_cnt);
  if (block_cnt > 0) {
    const int32_t left_cnt = block_cnt * one_block_cnt;
    AscendC::PipeBarrier<PIPE_V>();
    CompareScalar(compare_out[0], src[cnt], constant_y, mode, left_cnt, 1, {1, 1, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    Select(select_out[0], compare_out[0], tensor_src1[0], (half)0.0, SELMODE::VSEL_TENSOR_SCALAR_MODE, left_cnt, 1,
           {1, 0, 0, 8, 0, 0});
    AscendC::PipeBarrier<PIPE_V>();
    Cast(dst[cnt], select_out[0], RoundMode::CAST_NONE, left_cnt, 1, cast_param);
  }
}

template <typename T>
inline __aicore__ void CompareScalarExtend(const LocalTensor<T> &dst, const LocalTensor<T> &src, const T constant_y,
                                           CMPMODE mode, const uint32_t cal_cnt, LocalTensor<uint8_t> &tmp_buf) {
  const int32_t one_block_cnt = ONE_BLK_SIZE / sizeof(T);
  const uint16_t compare_size = KernelUtils::BlkAlign<uint8_t>((64 * MAX_REPEAT_TIMES) / 8);
  const uint16_t max_compare_size = (compare_size > 49152) ? 49152 : compare_size;
  const uint16_t max_block_cnt = max_compare_size / sizeof(T);
  const int32_t loop_num = cal_cnt / max_block_cnt;
  uint32_t tmp_offset = 0;
  LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
  compare_out.SetSize(max_block_cnt / 8);
  Duplicate(dst[0], (T)1.0, max_block_cnt);
  tmp_offset += max_block_cnt * sizeof(T) / 8;
  LocalTensor<T> src_tmp = tmp_buf[tmp_offset].template ReinterpretCast<T>();
  int32_t cnt = 0;
  for (int loop = 0; loop < loop_num; loop++) {
    AscendC::PipeBarrier<PIPE_V>();
    CompareScalar(compare_out[0], src[cnt], constant_y, mode, max_block_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    Select(dst[cnt], compare_out[0], dst[cnt], (T)0.0, SELMODE::VSEL_TENSOR_SCALAR_MODE, max_block_cnt);
    cnt += max_block_cnt;
  }
  const int32_t block_cnt = ((int32_t)cal_cnt - cnt) / one_block_cnt;
  if (block_cnt > 0) {
    int32_t left_cnt = block_cnt * one_block_cnt;
    if (left_cnt * sizeof(T) < 256) {
      AscendC::PipeBarrier<PIPE_V>();
      DataCopy(src_tmp[0], src[cnt], left_cnt);
      AscendC::PipeBarrier<PIPE_V>();
      // 尾块数据拷贝到临时缓冲起始位置，因此下标改为 0。
      CompareScalar(compare_out[0], src_tmp[0], constant_y, mode, 256 / sizeof(T));
    } else {
      AscendC::PipeBarrier<PIPE_V>();
      CompareScalar(compare_out[0], src[cnt], constant_y, mode, left_cnt);
    }
    AscendC::PipeBarrier<PIPE_V>();
    Select(dst[cnt], compare_out[0], dst[cnt], (T)0.0, SELMODE::VSEL_TENSOR_SCALAR_MODE, left_cnt);
    cnt += left_cnt;
  }
  const int32_t tail_size = cal_cnt - cnt;
  if (tail_size > 0) {
    ASCENDC_ASSERT(false, {
      KERNEL_LOG(KERNEL_ERROR, "CompareScalarExtend size is not supported, tail_size=%d must be <= 0.", tail_size);
    });
  }
}

// ==================== 以下是输出bit掩码的scalar compare api实现 ====================
// 比较结果以bit掩码写入dst，供WhereBitMask直接作为Select条件使用，省去bit掩码与字节掩码之间的往返转换。
// 布局约束：掩码按bit连续排布，每个向量repeat占RptSize<InT> / 8字节（float为8字节），repeat内第i个bit对应第i个元素；
// 不足一个repeat的尾部同样占RptSize<InT> / 8字节。dst需按32B对齐。
// 每次调用的掩码起始地址需32B对齐，因此调用边界只能落在4个repeat的整数倍处：尾部掩码放在首个对齐的空槽上，
// 单次调用的repeat数上限也向下取整为4的倍数。
// NE模式下NaN与任意值比较结果为真，与CompareScalarExtend的字节掩码语义一致。
// NE的NaN修正位与比较结果不能共用一块buffer，用tmp_buf暂存比较结果，按tmp_buf容量切分repeat。
template <typename InT>
inline __aicore__ void CompareScalarBitMaskRepeat(const AscendC::LocalTensor<uint8_t> &dst,
                                                  const AscendC::LocalTensor<InT> &src, const InT constant_y,
                                                  const CMPMODE mode, const uint32_t mask, const uint32_t rpt,
                                                  const uint32_t src_rep_stride,
                                                  AscendC::LocalTensor<uint8_t> &tmp_buf) {
  constexpr uint32_t WORDS_PER_RPT = KernelUtils::RptSize<InT>() / 16U;  // 每个repeat的掩码按int16计的字数
  const bool is_float_type = AscendC::IsSameType<InT, float>::value || AscendC::IsSameType<InT, half>::value;
  if (is_float_type && mode == CMPMODE::NE) {
    // result = NE(src, constant_y) | isnan(src) | isnan(constant_y)，其中isnan(src) = ~EQ(src, src)
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::CompareScalar(tmp_buf[0], src[0], constant_y, mode, mask, rpt,
                           {1, 1, 1, static_cast<uint8_t>(src_rep_stride)});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(dst[0], src[0], src[0], CMPMODE::EQ, mask, rpt,
                     {1, 1, 1, 1, static_cast<uint8_t>(src_rep_stride), static_cast<uint8_t>(src_rep_stride)});
    AscendC::PipeBarrier<PIPE_V>();
    const LocalTensor<int16_t> dst_int16 = dst.template ReinterpretCast<int16_t>();
    const LocalTensor<int16_t> ne_int16 = tmp_buf.template ReinterpretCast<int16_t>();
    AscendC::Not(dst_int16[0], dst_int16[0], rpt * WORDS_PER_RPT);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(dst_int16[0], dst_int16[0], ne_int16, rpt * WORDS_PER_RPT);
    const float constant_float = static_cast<float>(constant_y);
    if (constant_float != constant_float) {
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Duplicate(dst_int16[0], static_cast<int16_t>(-1), rpt * WORDS_PER_RPT);
    }
  } else {
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::CompareScalar(dst[0], src[0], constant_y, mode, mask, rpt,
                           {1, 1, 1, static_cast<uint8_t>(src_rep_stride)});
  }
  AscendC::PipeBarrier<PIPE_V>();
}

// 返回CompareScalarBitMask一次最多可处理的repeat数：NE的NaN修正需要每个repeat占用tmp_buf RptSize<InT> / 8字节
template <typename InT>
inline __aicore__ uint32_t GetBitMaskMaxRepeatNum(const CMPMODE mode, const AscendC::LocalTensor<uint8_t> &tmp_buf) {
  const bool is_float_type = AscendC::IsSameType<InT, float>::value || AscendC::IsSameType<InT, half>::value;
  if (!(is_float_type && mode == CMPMODE::NE)) {
    return KernelUtils::BitMaskMaxRepeatNum(static_cast<uint32_t>(MAX_REPEAT_TIME));
  }
  return KernelUtils::BitMaskMaxRepeatNum(tmp_buf.GetSize() / (KernelUtils::RptSize<InT>() / 8U));
}

// 连续场景：cal_cnt个元素连续处理，不足一个repeat的尾部按32B对齐，不会越过输出tensor所在UB分块的边界。
// dst容量需不小于DivCeil(cal_cnt, RptSize<InT>) * (RptSize<InT> / 8)字节。
template <typename InT>
inline __aicore__ void CompareScalarBitMask(const AscendC::LocalTensor<uint8_t> &dst,
                                            const AscendC::LocalTensor<InT> &src, const InT constant_y,
                                            const CMPMODE mode, const uint32_t cal_cnt,
                                            AscendC::LocalTensor<uint8_t> &tmp_buf) {
  constexpr uint32_t ONE_RPT_SIZE = KernelUtils::RptSize<InT>();
  constexpr uint32_t MASK_BYTES_PER_RPT = ONE_RPT_SIZE / 8U;
  constexpr uint32_t src_rep_stride = ONE_REPEAT_BYTE_SIZE / ONE_BLK_SIZE;
  const uint32_t max_rpt_num = GetBitMaskMaxRepeatNum<InT>(mode, tmp_buf);
  if (max_rpt_num == 0U) {
    KERNEL_LOG(KERNEL_ERROR, "CompareScalarBitMask tmp buf is too small: buf=%u, one repeat needs %u.",
               tmp_buf.GetSize(), MASK_BYTES_PER_RPT);
    ASSERT(false);
    return;
  }
  const uint32_t full_rpt_num = cal_cnt / ONE_RPT_SIZE;
  for (uint32_t done_rpt_num = 0U; done_rpt_num < full_rpt_num;) {
    const uint32_t rpt = KernelUtils::Min(full_rpt_num - done_rpt_num, max_rpt_num);
    CompareScalarBitMaskRepeat(dst[done_rpt_num * MASK_BYTES_PER_RPT], src[done_rpt_num * ONE_RPT_SIZE], constant_y,
                               mode, ONE_RPT_SIZE, rpt, src_rep_stride, tmp_buf);
    done_rpt_num += rpt;
  }
  const uint32_t tail_size = cal_cnt - full_rpt_num * ONE_RPT_SIZE;
  if (tail_size > 0U) {
    const uint32_t tail_mask =
        KernelUtils::BlkNum<InT>(tail_size + KernelUtils::BlkSize<InT>() - 1U) * KernelUtils::BlkSize<InT>();
    CompareScalarBitMaskRepeat(dst[KernelUtils::BitMaskAlignedSlot(full_rpt_num) * MASK_BYTES_PER_RPT],
                               src[full_rpt_num * ONE_RPT_SIZE], constant_y, mode, tail_mask, 1U, src_rep_stride,
                               tmp_buf);
  }
}

// 两根向量轴场景：repeat_times为行数，last_axis为每行元素数，尾轴按一个向量repeat切分。
// 掩码按分片优先排布：第chunk个分片第row行的掩码位于dst中第(chunk * slot_num + row)个RptSize<InT> / 8字节处，
// 其中slot_num为repeat_times向上对齐到4的倍数，dst容量需不小于分片数 * slot_num * (RptSize<InT> / 8)字节。
template <typename InT>
inline __aicore__ void CompareScalarBitMask(const AscendC::LocalTensor<uint8_t> &dst,
                                            const AscendC::LocalTensor<InT> &src, const InT constant_y,
                                            const CMPMODE mode, const uint32_t repeat_times, const uint32_t last_axis,
                                            const uint32_t src_last_axis_stride,
                                            AscendC::LocalTensor<uint8_t> &tmp_buf) {
  constexpr uint32_t ONE_RPT_SIZE = KernelUtils::RptSize<InT>();
  constexpr uint32_t MASK_BYTES_PER_RPT = ONE_RPT_SIZE / 8U;
  const uint32_t max_rpt_num = GetBitMaskMaxRepeatNum<InT>(mode, tmp_buf);
  if (max_rpt_num == 0U) {
    KERNEL_LOG(KERNEL_ERROR, "CompareScalarBitMask tmp buf is too small: buf=%u, one repeat needs %u.",
               tmp_buf.GetSize(), MASK_BYTES_PER_RPT);
    ASSERT(false);
    return;
  }
  const uint32_t extent = last_axis / ONE_RPT_SIZE;
  const uint32_t reminder = last_axis - extent * ONE_RPT_SIZE;
  const uint32_t chunk_num = extent + (reminder > 0U ? 1U : 0U);
  const uint32_t src_rep_stride = src_last_axis_stride * sizeof(InT) / ONE_BLK_SIZE;
  if (src_rep_stride > KernelUtils::kMaxRepStrideBlocks) {
    KERNEL_LOG(KERNEL_ERROR, "CompareScalarBitMask src repeat stride %u exceeds %u blocks.", src_rep_stride,
               KernelUtils::kMaxRepStrideBlocks);
    ASSERT(false);
    return;
  }
  // 每个分片的掩码槽位数向上对齐到4的倍数，保证各分片的起始地址32B对齐
  const uint32_t chunk_slots = KernelUtils::BitMaskAlignedSlot(repeat_times);
  for (uint32_t done_rpt_num = 0U; done_rpt_num < repeat_times;) {
    const uint32_t rpt = KernelUtils::Min(repeat_times - done_rpt_num, max_rpt_num);
    for (uint32_t chunk = 0U; chunk < chunk_num; chunk++) {
      const uint32_t mask = chunk < extent ? ONE_RPT_SIZE : reminder;
      CompareScalarBitMaskRepeat(dst[(chunk * chunk_slots + done_rpt_num) * MASK_BYTES_PER_RPT],
                                 src[done_rpt_num * src_last_axis_stride + chunk * ONE_RPT_SIZE], constant_y, mode,
                                 mask, rpt, src_rep_stride, tmp_buf);
    }
    done_rpt_num += rpt;
  }
}

// ================================ 以下是两个tensor compare的api实现 =================================================
// int64_t类型的两个tensor比较，输出dtype是uint8_t类型的, 支持的mode：NE，EQ
template <typename T>
inline __aicore__ void CompareExtendEQ(const AscendC::LocalTensor<T> &dst,         // output
                                       const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                       const AscendC::LocalTensor<int64_t> &src1,  // input 1 is a tensor
                                       CMPMODE mode,                               // compare mode
                                       const uint32_t cal_cnt,                     // total numbers
                                       AscendC::LocalTensor<uint8_t> &tmp_buf) {
  // ------ Step1: duplicate tensors -----
  LocalTensor<half> all_one_buf = KernelUtils::NewTensor<half>(tmp_buf, ONE_BLK_SIZE, KernelUtils::RptSize<half>());
  Duplicate(all_one_buf, (half)1.0f, KernelUtils::RptSize<half>());

  // ----- Step2: allocate buffer, split the rest tmp_buf to 2 parts -----
  //   1. sub_res_buf: for Sub result and reuse for CompareScalar & SelectScalar result.
  //   2. cast_res_buf: for Cast sub result from int64 -> float
  constexpr uint32_t RATIO = sizeof(int64_t) / sizeof(int32_t);
  constexpr uint32_t ONE_RPT_SIZE = KernelUtils::RptSize<int32_t>();
  constexpr uint32_t PARTITION_NUMBER = sizeof(int32_t) + sizeof(float);
  const uint32_t rest_buf_byte_size = tmp_buf.GetSize() - ONE_BLK_SIZE - ONE_REPEAT_BYTE_SIZE;
  const uint32_t each_part_buf_byte_size =
      rest_buf_byte_size / PARTITION_NUMBER / ONE_REPEAT_BYTE_SIZE * ONE_REPEAT_BYTE_SIZE;
  const uint32_t size = cal_cnt * RATIO;

  LocalTensor<int32_t> sub_res_buf =
      KernelUtils::NewTensor<int32_t>(tmp_buf, ONE_BLK_SIZE + ONE_REPEAT_BYTE_SIZE, each_part_buf_byte_size);
  LocalTensor<int64_t> sub_res_64_buf = sub_res_buf.ReinterpretCast<int64_t>();

  uint32_t offset = ONE_BLK_SIZE + ONE_REPEAT_BYTE_SIZE + each_part_buf_byte_size * sizeof(int32_t);
  LocalTensor<float> cast_res_buf = KernelUtils::NewTensor<float>(tmp_buf, offset, each_part_buf_byte_size);

  // reuse buf from sub_res_buf for CompareScalar & SelectScalar
  LocalTensor<uint8_t> sub_res_reuse_buf = sub_res_buf.template ReinterpretCast<uint8_t>();
  LocalTensor<uint8_t> cmp_res_buf = KernelUtils::NewTensor<uint8_t>(sub_res_reuse_buf, 0, each_part_buf_byte_size);
  LocalTensor<half> sel_res_buf =
      KernelUtils::NewTensor<half>(sub_res_reuse_buf, each_part_buf_byte_size, each_part_buf_byte_size);

  LocalTensor<int32_t> src0_new = src0.ReinterpretCast<int32_t>();
  LocalTensor<int32_t> src1_new = src1.ReinterpretCast<int32_t>();

  // ----- Step3: do compare -----
  BinaryRepeatParams sel_params;
  sel_params.src0BlkStride = 0;
  sel_params.src0RepStride = 0;
  sel_params.src1BlkStride = 0;
  sel_params.src1RepStride = 0;

  uint32_t max_buf_size = sub_res_buf.GetSize();
  uint32_t max_buf_rpt_num = KernelUtils::RptNum<int32_t>(max_buf_size);
  uint32_t max_do_rpt_num = KernelUtils::Min(MAX_REPEAT_TIME, max_buf_rpt_num);
  uint32_t max_do_size = max_do_rpt_num * ONE_RPT_SIZE;
  uint32_t max_dst_rpt_num = max_do_rpt_num / RATIO;
  uint32_t max_dst_size = max_do_size / RATIO;
  sel_params.blockNumber = KernelUtils::BlkNum<half>(max_dst_size);  // real block number
  uint32_t calc_size = 0;

  // ----- Step3.1: do compare: do max repeat once time -----
  for (; calc_size + max_do_size <= size; calc_size += max_do_size) {
    AscendC::Sub(sub_res_buf[0], src0_new[calc_size], src1_new[calc_size], max_do_size);
    AscendC::Cast(cast_res_buf[0], sub_res_64_buf[0], AscendC::RoundMode::CAST_RINT, max_dst_size);
    AscendC::CompareScalar(cmp_res_buf[0], cast_res_buf[0], 0.0f, mode, max_dst_size);
    AscendC::Select(sel_res_buf[0],                             // output
                    cmp_res_buf[0],                             // condition
                    all_one_buf[0],                             // then
                    (half)0,                                    // else
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,  // scalar mode
                    KernelUtils::RptSize<half>(),               // mask
                    max_dst_rpt_num,                            // repeat times
                    sel_params);
    AscendC::Cast(dst[calc_size / RATIO], sel_res_buf[0], AscendC::RoundMode::CAST_NONE, max_dst_size);
  }

  // ----- Step3.2: do compare: do rest repeats -----
  if (calc_size + ONE_RPT_SIZE <= size) {
    uint32_t left_rpt_num = KernelUtils::RptNum<int32_t>(size - calc_size);
    uint32_t do_size = left_rpt_num * KernelUtils::RptSize<int32_t>();
    uint32_t dst_size = do_size / RATIO;

    AscendC::Sub(sub_res_buf[0], src0_new[calc_size], src1_new[calc_size], (ONE_RPT_SIZE * left_rpt_num));
    AscendC::Cast(cast_res_buf[0], sub_res_64_buf[0], AscendC::RoundMode::CAST_RINT, dst_size);
    AscendC::CompareScalar(cmp_res_buf[0], cast_res_buf[0], 0.0f, mode, do_size);
    AscendC::Select(sel_res_buf[0],                             // output
                    cmp_res_buf[0],                             // condition
                    all_one_buf[0],                             // then
                    (half)0,                                    // else
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,  // scalar mode
                    KernelUtils::RptSize<half>(),               // mask
                    left_rpt_num,                               // repeat times
                    sel_params);
    AscendC::Cast(dst[calc_size / RATIO], sel_res_buf[0], AscendC::RoundMode::CAST_NONE, dst_size);

    calc_size += do_size;
  }

  // ----- Step3.3: do compare: do rest blocks -----
  if (calc_size < size) {
    uint32_t left_size = size - calc_size;
    uint32_t dst_size = left_size / RATIO;
    uint32_t mask = KernelUtils::SizeAlign(left_size, KernelUtils::BlkSize<int32_t>());
    sel_params.blockNumber = KernelUtils::SizeAlign(dst_size, KernelUtils::BlkSize<half>());

    AscendC::Sub(sub_res_buf[0], src0_new[calc_size], src1_new[calc_size], mask);
    AscendC::Cast(cast_res_buf[0], sub_res_64_buf[0], AscendC::RoundMode::CAST_RINT, dst_size);
    AscendC::CompareScalar(cmp_res_buf[0], cast_res_buf[0], 0.0f, mode, ONE_RPT_SIZE);
    AscendC::Select(sel_res_buf[0],                             // output
                    cmp_res_buf[0],                             // condition
                    all_one_buf[0],                             // then
                    (half)0,                                    // else
                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,  // scalar mode
                    KernelUtils::RptSize<half>(),               // mask
                    1,                                          // repeat times
                    sel_params);
    AscendC::Cast(dst[calc_size / RATIO], sel_res_buf[0], AscendC::RoundMode::CAST_NONE, dst_size);
  }
}

template <typename OutT>
inline __aicore__ void ProcessTensorCompareBlock(const LocalTensor<OutT> &dst, const LocalTensor<int32_t> &src0,
                                                 const LocalTensor<int32_t> &src1, LocalTensor<int32_t> &inter_buf,
                                                 uint32_t offset, uint32_t num_elements, CMPMODE mode) {
  AscendC::Sub(inter_buf, src0[offset], src1[offset], num_elements);
  AscendC::PipeBarrier<PIPE_V>();

  ApplyCompareMode(inter_buf, mode, num_elements);
  PerformTypeConversion(dst, inter_buf, offset, num_elements);
}

template <typename OutT>
inline __aicore__ void CompareExtendInt32(const LocalTensor<OutT> &dst, const LocalTensor<int32_t> &src0,
                                          const LocalTensor<int32_t> &src1, CMPMODE mode, const uint32_t cal_cnt,
                                          LocalTensor<uint8_t> &tmp_buf) {
  uint32_t buf_max_cnt = tmp_buf.GetSize() * sizeof(uint8_t) / sizeof(int32_t);
  // 每块起点需 32B 对齐，否则 src0[offset](int32)/dst[offset](uint8) 会触发 VEC 的 UB 对齐错误。
  constexpr uint32_t kCompareInt32BlkCnt = ONE_BLK_SIZE;
  if (buf_max_cnt >= kCompareInt32BlkCnt) {
    buf_max_cnt = buf_max_cnt / kCompareInt32BlkCnt * kCompareInt32BlkCnt;
  }
  uint32_t loop_cnt = cal_cnt / buf_max_cnt;
  uint32_t max_rpt_cnts = buf_max_cnt * sizeof(int32_t) / ONE_REPEAT_BYTE_SIZE;

  LocalTensor<int32_t> inter_buf = tmp_buf.ReinterpretCast<int32_t>();
  uint32_t offset = 0;

  // 主循环处理完整块
  for (uint32_t i = 0; i < loop_cnt; i++) {
    ProcessTensorCompareBlock(dst, src0, src1, inter_buf, offset, buf_max_cnt, mode);
    offset += buf_max_cnt;
  }

  // 处理尾部剩余元素
  uint32_t tail_cnt = cal_cnt - offset;
  if (tail_cnt > 0) {
    ProcessTensorCompareBlock(dst, src0, src1, inter_buf, offset, tail_cnt, mode);
  }
}

// 通用张量比较的中间缓冲、指令参数与主循环每批的规模。
// compare_out 为 Compare 的位掩码；select_out 为 Select 得到的 0/1 结果；mask_true_vals 为整块重复的填充值，
// 与 mask_false 分别填在比较成立和不成立的位置。
struct TensorCompareCtx {
  LocalTensor<uint8_t> compare_out;
  LocalTensor<half> select_out;
  LocalTensor<half> mask_true_vals;
  BinaryRepeatParams compare_param;
  BinaryRepeatParams select_param;
  CMPMODE compare_mode;
  half mask_false;
  uint32_t max_block_cnt;  // 主循环每批的元素个数
  int32_t loop_num;        // 主循环的批数
};

// 浮点 NE 不能直接取 Compare(NE) 的掩码：底层 NE 对 NaN 返回 0，而 IEEE 语义要求 NaN 与任何值 NE 为真。
// 改用 EQ 掩码并反转 Select 的两个常量：EQ(NaN, y) 为 0，反转后 NE 为 1；不额外占用临时空间。
template <typename InT>
inline __aicore__ TensorCompareCtx MakeTensorCompareCtx(LocalTensor<uint8_t> &tmp_buf, const CMPMODE mode,
                                                        const uint32_t cal_cnt) {
  constexpr int32_t one_block_cnt = ONE_BLK_SIZE / sizeof(half);
  constexpr bool is_float_input = AscendC::IsSameType<InT, float>::value || AscendC::IsSameType<InT, half>::value;
  const bool invert_equal = is_float_input && mode == CMPMODE::NE;
  const half mask_true = invert_equal ? (half)0.0 : (half)1.0;
  TensorCompareCtx ctx;
  ctx.compare_mode = invert_equal ? CMPMODE::EQ : mode;
  ctx.mask_false = invert_equal ? (half)1.0 : (half)0.0;
  ctx.max_block_cnt = (tmp_buf.GetSize() - ONE_BLK_SIZE) / 3;
  ctx.max_block_cnt = ctx.max_block_cnt * sizeof(half) / ONE_REPEAT_BYTE_SIZE * ONE_REPEAT_BYTE_SIZE / sizeof(half);
  ctx.loop_num = ctx.max_block_cnt == 0 ? 0 : cal_cnt / ctx.max_block_cnt;
  ctx.mask_true_vals = tmp_buf.template ReinterpretCast<half>();
  Duplicate(ctx.mask_true_vals, mask_true, one_block_cnt);
  uint32_t tmp_offset = ONE_BLK_SIZE;
  ctx.select_out = tmp_buf[tmp_offset].template ReinterpretCast<half>();
  tmp_offset += ctx.max_block_cnt == 0 ? ONE_REPEAT_BYTE_SIZE : ctx.max_block_cnt * sizeof(half);
  ctx.compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
  ctx.select_param = {1, 0, 0, 8, 0, 0};
  ctx.compare_param = {1, 1, 1, 8, 8, 8};
  return ctx;
}

// 通用张量比较的单批处理：Compare 生成位掩码，Select 转成 0/1，Cast 写回 dst。
// cmp_cnt / cmp_rpt 为 Compare 的元素个数与 repeat 次数，sel_cnt / sel_rpt 为 Select 的，out_cnt 为 Cast
// 写回的元素个数。
template <typename InT, typename OutT>
inline __aicore__ void CompareSelectCastBatch(TensorCompareCtx &ctx, const LocalTensor<OutT> &dst,
                                              const LocalTensor<InT> &src0, const LocalTensor<InT> &src1,
                                              const int32_t offset, const int32_t cmp_cnt, const int32_t cmp_rpt,
                                              const int32_t sel_cnt, const int32_t sel_rpt, const int32_t out_cnt) {
  Compare(ctx.compare_out, src0[offset], src1[offset], ctx.compare_mode, cmp_cnt, cmp_rpt, ctx.compare_param);
  AscendC::PipeBarrier<PIPE_V>();
  Select(ctx.select_out, ctx.compare_out, ctx.mask_true_vals, ctx.mask_false, SELMODE::VSEL_TENSOR_SCALAR_MODE, sel_cnt,
         sel_rpt, ctx.select_param);
  AscendC::PipeBarrier<PIPE_V>();
  Cast(dst[offset], ctx.select_out, RoundMode::CAST_NONE, out_cnt);
}

template <typename InT, typename OutT>
inline __aicore__ void CompareExtend(const LocalTensor<OutT> &dst, const LocalTensor<InT> &src0,
                                     const LocalTensor<InT> &src1, CMPMODE mode, const uint32_t cal_cnt,
                                     LocalTensor<uint8_t> &tmp_buf) {
  if constexpr (AscendC::IsSameType<InT, int32_t>::value && AscendC::IsSameType<OutT, uint8_t>::value) {
    if (mode != CMPMODE::GT && mode != CMPMODE::GE && mode != CMPMODE::LE && mode != CMPMODE::LT &&
        mode != CMPMODE::NE && mode != CMPMODE::EQ) {
      ASCENDC_ASSERT(false, {
        KERNEL_LOG(KERNEL_ERROR, "CompareExtend mode(=%d) only supports EQ/GT/GE/LE/LT/NE when DataType is int32.",
                   static_cast<int32_t>(mode));
      });
    }
    if (mode == CMPMODE::GT || mode == CMPMODE::GE || mode == CMPMODE::LE || mode == CMPMODE::LT ||
        mode == CMPMODE::NE) {
      return CompareExtendInt32(dst, src0, src1, mode, cal_cnt, tmp_buf);
    }
  }
  constexpr int32_t one_repeat_cnt_in = KernelUtils::RptSize<InT>();
  constexpr uint16_t one_repeat_cnt_half = KernelUtils::RptSize<half>();
  constexpr int32_t one_repeat_cnt_out = KernelUtils::RptSize<OutT>();
  TensorCompareCtx ctx = MakeTensorCompareCtx<InT>(tmp_buf, mode, cal_cnt);
  const uint32_t compare_max_rpt_times = ctx.max_block_cnt / one_repeat_cnt_in;
  const uint32_t select_max_rpt_times = ctx.max_block_cnt / one_repeat_cnt_half;
  int32_t cnt = 0;
  for (int32_t loop = 0; loop < ctx.loop_num; loop++) {
    CompareSelectCastBatch<InT, OutT>(ctx, dst, src0, src1, cnt, one_repeat_cnt_in, compare_max_rpt_times,
                                      one_repeat_cnt_half, select_max_rpt_times, ctx.max_block_cnt);
    cnt += ctx.max_block_cnt;
  }
  // loop for repeat
  int32_t left_cnt_num = cal_cnt - cnt;
  if (left_cnt_num >= one_repeat_cnt_in) {
    const int32_t repeat_times = left_cnt_num / one_repeat_cnt_in;
    const int32_t do_block_cnt = repeat_times * one_repeat_cnt_in;
    CompareSelectCastBatch<InT, OutT>(ctx, dst, src0, src1, cnt, one_repeat_cnt_in, repeat_times, one_repeat_cnt_half,
                                      (do_block_cnt + one_repeat_cnt_half - 1) / one_repeat_cnt_half, do_block_cnt);
    cnt += do_block_cnt;
  }
  int32_t tail_cnt = cal_cnt - cnt;
  if (tail_cnt > 0) {
    CompareSelectCastBatch<InT, OutT>(ctx, dst, src0, src1, cnt, tail_cnt, 1, tail_cnt, 1, tail_cnt);
  }
}

template <typename T>
inline __aicore__ void CompareExtend(const LocalTensor<T> &dst, const LocalTensor<T> &src0, const LocalTensor<T> &src1,
                                     CMPMODE mode, const uint32_t cal_cnt, LocalTensor<uint8_t> &tmp_buf) {
  const int32_t one_block_cnt = ONE_BLK_SIZE / sizeof(T);
  const uint16_t compare_size = KernelUtils::BlkAlign<uint8_t>((64 * MAX_REPEAT_TIMES) / 8);
  const uint16_t max_compare_size = (compare_size > 49152) ? 49152 : compare_size;
  const uint16_t max_block_cnt = max_compare_size / sizeof(T);
  const int32_t loop_num = cal_cnt / max_block_cnt;
  uint32_t tmp_offset = 0;
  LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
  compare_out.SetSize(max_block_cnt / 8);
  Duplicate(dst[0], (T)1.0, max_block_cnt);
  tmp_offset += max_block_cnt * sizeof(T) / 8;
  LocalTensor<T> src_tmp = tmp_buf[tmp_offset].template ReinterpretCast<T>();
  int32_t cnt = 0;
  int loop = 0;
  for (loop = 0; loop < loop_num; loop++) {
    AscendC::PipeBarrier<PIPE_V>();
    Compare(compare_out[0], src0[cnt], src1[cnt], mode, max_block_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    Duplicate(dst[cnt], (T)1.0, max_block_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    Select(dst[cnt], compare_out[0], dst[cnt], (T)0.0, SELMODE::VSEL_TENSOR_SCALAR_MODE, max_block_cnt);
    cnt += max_block_cnt;
  }
  const int32_t block_cnt = ((int32_t)cal_cnt - cnt) / one_block_cnt;
  if (block_cnt > 0) {
    int32_t left_cnt = block_cnt * one_block_cnt;
    if (left_cnt * sizeof(T) < 256) {
      AscendC::PipeBarrier<PIPE_V>();
      DataCopy(src_tmp[0], src0[cnt], left_cnt);
      AscendC::PipeBarrier<PIPE_V>();
      DataCopy(src_tmp[256 / sizeof(T)], src1[cnt], left_cnt);
      AscendC::PipeBarrier<PIPE_V>();
      // 尾块数据拷贝到临时缓冲起始位置，因此下标改为 0。
      Compare(compare_out[0], src_tmp[0], src_tmp[256 / sizeof(T)], mode, 256 / sizeof(T));
    } else {
      AscendC::PipeBarrier<PIPE_V>();
      Compare(compare_out[0], src0[cnt], src1[cnt], mode, left_cnt);
    }
    AscendC::PipeBarrier<PIPE_V>();
    Duplicate(dst[cnt], (T)1.0, left_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    Select(dst[cnt], compare_out[0], dst[cnt], (T)0.0, SELMODE::VSEL_TENSOR_SCALAR_MODE, left_cnt);
    cnt += left_cnt;
  }
  const int32_t tail_size = cal_cnt - cnt;
  if (tail_size > 0) {
    ASCENDC_ASSERT(false, { KERNEL_LOG(KERNEL_ERROR, "CompareExtend tail_size=%d must be 0.", tail_size); });
  }
}

inline __aicore__ void GetSignBitTensor(const AscendC::LocalTensor<uint16_t> &dst0,
                                        const AscendC::LocalTensor<uint16_t> &dst1,
                                        const AscendC::LocalTensor<int64_t> &src0,
                                        const AscendC::LocalTensor<int64_t> &src1,
                                        const AscendC::LocalTensor<uint32_t> &inner_dup, const uint32_t cal_cnt) {
  AscendC::PipeBarrier<PIPE_V>();
  uint32_t quadruple_cal_cnt = 4 * cal_cnt;
  AscendC::Duplicate(inner_dup, uint32_t(0x80000000), 2 * cal_cnt);
  AscendC::LocalTensor<uint16_t> inner_dup_tmp = inner_dup.ReinterpretCast<uint16_t>();
  AscendC::LocalTensor<uint16_t> src0_tmp = src0.ReinterpretCast<uint16_t>();
  AscendC::LocalTensor<uint16_t> src1_tmp = src1.ReinterpretCast<uint16_t>();
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(dst0, src0_tmp, inner_dup_tmp, quadruple_cal_cnt);
  AscendC::And(dst1, src1_tmp, inner_dup_tmp, quadruple_cal_cnt);
  AscendC::LocalTensor<int32_t> dst0_tmp = dst0.ReinterpretCast<int32_t>();
  AscendC::LocalTensor<int32_t> dst1_tmp = dst1.ReinterpretCast<int32_t>();
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Maxs(dst0_tmp, dst0_tmp, -1, 2 * cal_cnt);
  AscendC::Maxs(dst1_tmp, dst1_tmp, -1, 2 * cal_cnt);
  uint32_t one_rpt_cnt = KernelUtils::RptSize<int64_t>();
  uint32_t rpt_times = cal_cnt / one_rpt_cnt;
  uint32_t tail_rpt_cnt = cal_cnt - rpt_times * one_rpt_cnt;
  uint64_t mask[2] = {uint64_t(0x5555555555555555), 0};
  AscendC::Duplicate(inner_dup, uint32_t(0xFFFFFFFF), 2 * cal_cnt);
  AscendC::Duplicate(inner_dup, 1U, mask, rpt_times, 1, 8);
  if (tail_rpt_cnt != 0) {
    uint64_t mask_tail = 0b01;
    for (uint32_t i = 1; i < tail_rpt_cnt; i++) {
      mask_tail += (uint64_t(1) << (2 * i));
    }
    mask[0] = mask_tail;
    AscendC::Duplicate(inner_dup[2 * (cal_cnt - tail_rpt_cnt)], 1U, mask, 1, 1, 8);
  }
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(dst0, dst0, inner_dup_tmp, quadruple_cal_cnt);
  AscendC::And(dst1, dst1, inner_dup_tmp, quadruple_cal_cnt);
}

inline __aicore__ void CastTensorToHalf(const AscendC::LocalTensor<int32_t> &dst,
                                        const AscendC::LocalTensor<uint16_t> &src0_bits,
                                        const AscendC::LocalTensor<uint16_t> &src1_bits,
                                        const AscendC::LocalTensor<uint32_t> &inner_dup, uint32_t cal_cnt) {
  AscendC::PipeBarrier<PIPE_V>();
  uint32_t quadruple_cal_cnt = 4 * cal_cnt;
  uint32_t double_cal_cnt = 2 * cal_cnt;
  int32_t repeat_times = AscendC::DivCeil(cal_cnt * sizeof(int64_t), ONE_REPEAT_BYTE_SIZE);
  AscendC::Duplicate(inner_dup, uint32_t(0x0000BC00), double_cal_cnt);
  AscendC::LocalTensor<uint16_t> inner_dup_tmp = inner_dup.ReinterpretCast<uint16_t>();
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(src1_bits, src0_bits, inner_dup_tmp, quadruple_cal_cnt);
  AscendC::LocalTensor<int32_t> sub_tmp = inner_dup.ReinterpretCast<int32_t>();
  AscendC::Duplicate(sub_tmp, 0, double_cal_cnt);
  AscendC::Sub(dst, sub_tmp, src0_bits.ReinterpretCast<int32_t>(), double_cal_cnt);
  AscendC::Duplicate(inner_dup, uint32_t(0x00003C00), double_cal_cnt);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(src0_bits, dst.ReinterpretCast<uint16_t>(), inner_dup_tmp, quadruple_cal_cnt);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Or(src0_bits, src1_bits, src0_bits, quadruple_cal_cnt);
  uint32_t one_rpt_cnt = KernelUtils::RptSize<half>();
  uint32_t rpt_cnt = quadruple_cal_cnt / one_rpt_cnt;
  uint32_t tail_cnt = quadruple_cal_cnt - rpt_cnt * one_rpt_cnt;
  AscendC::LocalTensor<half> dst_tmp = dst.ReinterpretCast<half>();
  AscendC::LocalTensor<half> sign_tmp = src0_bits.ReinterpretCast<half>();
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::PairReduceSum(dst_tmp, sign_tmp, rpt_cnt, 128, 1, 1, 8);
  if (tail_cnt != 0) {
    AscendC::PairReduceSum(dst_tmp[rpt_cnt * one_rpt_cnt / 2], sign_tmp[rpt_cnt * one_rpt_cnt], 1, tail_cnt, 1, 1, 8);
  }
}

inline __aicore__ void CalcWeightedTensor(const AscendC::LocalTensor<half> &dst, const AscendC::LocalTensor<half> &src,
                                          const AscendC::LocalTensor<uint32_t> &inner_dup, const uint32_t cal_cnt,
                                          const half weight0, const half weight1) {
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::LocalTensor<half> inner_dup_tmp = inner_dup.ReinterpretCast<half>();
  AscendC::Duplicate(inner_dup_tmp, weight0, 2 * cal_cnt);
  uint32_t one_rpt_cnt = KernelUtils::RptSize<half>();
  uint32_t rpt_times = 2 * cal_cnt / one_rpt_cnt;
  uint32_t tail_rpt_cnt = 2 * cal_cnt - rpt_times * one_rpt_cnt;
  uint64_t mask[2] = {uint64_t(0x5555555555555555), uint64_t(0x5555555555555555)};
  AscendC::Duplicate(inner_dup_tmp, weight1, mask, rpt_times, 1, 8);
  if (tail_rpt_cnt != 0) {
    if (tail_rpt_cnt * sizeof(half) < ONE_REPEAT_BYTE_SIZE / 2) {
      uint64_t mask_tail = 0b01;
      for (uint32_t i = 1; i < tail_rpt_cnt / 2; i++) {
        mask_tail += (uint64_t(1) << (2 * i));
      }
      mask[0] = mask_tail;
      mask[1] = 0;
    } else {
      mask[0] = uint64_t(0x5555555555555555);
      uint32_t tail_cnt = tail_rpt_cnt - 128 / sizeof(half);
      uint64_t mask_tail = 0b01;
      for (uint32_t i = 1; i < tail_cnt / 2; i++) {
        mask_tail += (uint64_t(1) << (2 * i));
      }
      mask[1] = mask_tail;
    }
    AscendC::Duplicate(inner_dup_tmp[rpt_times * one_rpt_cnt], weight1, mask, 1, 1, 8);
  }
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Mul(src, src, inner_dup_tmp, 2 * cal_cnt);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::PairReduceSum(dst, src, rpt_times, 128, 1, 1, 8);
  if (tail_rpt_cnt != 0) {
    AscendC::PairReduceSum(dst[rpt_times * one_rpt_cnt / 2], src[rpt_times * one_rpt_cnt], 1, tail_rpt_cnt, 1, 1, 8);
  }
}

template <typename T>
inline __aicore__ void CompareSingleLoopGT(const AscendC::LocalTensor<T> &dst,         // output
                                           const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                           const AscendC::LocalTensor<int64_t> &src1,  // input 1 is a tensor
                                           CMPMODE mode,
                                           const uint32_t cal_cnt,  // total numbers
                                           AscendC::LocalTensor<uint8_t> &tmp_buf) {
  // Divide int64_t into 2 int32_t digits,
  // calculate the sign bits and value bits separately, and calculate as a whole in the end
  uint32_t quadruple_cal_cnt = 4 * cal_cnt;
  uint32_t double_cal_cnt = 2 * cal_cnt;
  // make sure every tensor address is aligned to 32B
  uint32_t offset_aligned = DivCeil(cal_cnt * sizeof(int64_t), ONE_BLK_SIZE) * ONE_BLK_SIZE;
  uint32_t offset = 0;
  // src0_bits is used to store the sign bits of src0, while the value bits are all zeros
  AscendC::LocalTensor<uint16_t> src0_bits = KernelUtils::NewTensor<uint16_t>(tmp_buf, 0, quadruple_cal_cnt);
  offset += offset_aligned;
  // src1_bits is used to store the sign bits of src0, while the value bits are all zeros
  AscendC::LocalTensor<uint16_t> src1_bits = KernelUtils::NewTensor<uint16_t>(tmp_buf, offset, quadruple_cal_cnt);
  offset += offset_aligned;
  // sub_res is used to store the compute result of src0_bits and src1_bits
  AscendC::LocalTensor<int32_t> sub_res = KernelUtils::NewTensor<int32_t>(tmp_buf, offset, double_cal_cnt);
  offset += offset_aligned;
  // sign_res is used to store the weighted compute result of sign bits
  AscendC::LocalTensor<half> sign_res = KernelUtils::NewTensor<half>(tmp_buf, offset, cal_cnt);
  offset += DivCeil(offset_aligned / 4, ONE_BLK_SIZE) * ONE_BLK_SIZE;
  // value_res is used to store the weighted compute result of value bits
  AscendC::LocalTensor<half> value_res = KernelUtils::NewTensor<half>(tmp_buf, offset, cal_cnt);
  offset += DivCeil(offset_aligned / 4, ONE_BLK_SIZE) * ONE_BLK_SIZE;
  // inner_dup is used for internal-compute
  AscendC::LocalTensor<uint32_t> inner_dup = KernelUtils::NewTensor<uint32_t>(tmp_buf, offset, double_cal_cnt);
  AscendC::LocalTensor<uint16_t> inner_dup_tmp = inner_dup.ReinterpretCast<uint16_t>();
  // step 1. Get src0 and src1 sign bit
  GetSignBitTensor(src0_bits, src1_bits, src0, src1, inner_dup, cal_cnt);
  // step 2. use src0_bits to store sign bit sub results
  AscendC::LocalTensor<int32_t> src0_bits_tmp = src0_bits.ReinterpretCast<int32_t>();
  AscendC::LocalTensor<int32_t> src1_bits_tmp = src1_bits.ReinterpretCast<int32_t>();
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Sub(src0_bits_tmp, src0_bits_tmp, src1_bits_tmp, double_cal_cnt);
  // step 3. change sign bit sub results which represented as int32_t into half which only keep the results of sign bit
  CastTensorToHalf(sub_res, src0_bits, src1_bits, inner_dup, cal_cnt);

  // step 4. calculate the weighted values of sign bit and sum them up
  CalcWeightedTensor(sign_res, sub_res.ReinterpretCast<half>(), inner_dup, cal_cnt, half(8), half(2));
  // step 5. get the value bits of src0 and src1
  AscendC::Duplicate(inner_dup, uint32_t(0x7FFFFFFF), 2 * cal_cnt);
  AscendC::LocalTensor<uint16_t> src0_tmp = src0.ReinterpretCast<uint16_t>();
  AscendC::LocalTensor<uint16_t> src1_tmp = src1.ReinterpretCast<uint16_t>();
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(src0_bits, src0_tmp, inner_dup_tmp, quadruple_cal_cnt);
  AscendC::And(src1_bits, src1_tmp, inner_dup_tmp, quadruple_cal_cnt);
  // step 6. sub the two value bits interval, and change the result into 0/1/-1
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Sub(src0_bits_tmp, src0_bits_tmp, src1_bits_tmp, double_cal_cnt);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Maxs(src0_bits_tmp, src0_bits_tmp, -1, double_cal_cnt);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Mins(src0_bits_tmp, src0_bits_tmp, 1, double_cal_cnt);
  // step 7. change value bits sub results which represented as int32_t into half which only keep the results of value
  // bits
  CastTensorToHalf(sub_res, src0_bits, src1_bits, inner_dup, cal_cnt);

  // step 8. calculate the weighted values of value bits and sum them up.
  CalcWeightedTensor(value_res, sub_res.ReinterpretCast<half>(), inner_dup, cal_cnt, half(4), half(1));

  // step 9. sum up the results of sign bit and value bits, change the result into 0/1
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(sign_res, sign_res, value_res, cal_cnt);
  AscendC::PipeBarrier<PIPE_V>();
  if (mode == CMPMODE::GT) {
    AscendC::Maxs(sign_res, sign_res, half(0), cal_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(sign_res, sign_res, half(1), cal_cnt);
    // step 10. cast the final result into int8
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dst, sign_res, AscendC::RoundMode::CAST_NONE, cal_cnt);
  } else {
    AscendC::Maxs(sign_res, sign_res, half(-1), cal_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(sign_res, sign_res, half(0), cal_cnt);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(sign_res, sign_res, half(1), cal_cnt);
    // step 10. cast the final result into int8
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(dst, sign_res, AscendC::RoundMode::CAST_NONE, cal_cnt);
  }
}

template <typename T>
inline __aicore__ void CompareExtendGT(const AscendC::LocalTensor<T> &dst,         // output
                                       const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                       const AscendC::LocalTensor<int64_t> &src1,  // input 1 is a tensor
                                       CMPMODE mode,
                                       const uint32_t cal_cnt,  // total numbers
                                       AscendC::LocalTensor<uint8_t> &tmp_buf) {
  const uint32_t max_buf_cnt = tmp_buf.GetSize() / (5 * sizeof(uint64_t));
  const uint32_t one_max_rpt_cal_cnt = MAX_REPEAT_TIME * ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  uint32_t max_cnt = KernelUtils::Min(max_buf_cnt, one_max_rpt_cal_cnt);
  max_cnt = max_cnt / ONE_BLK_SIZE * ONE_BLK_SIZE;  // make sure the dst tensor address each loop is aligned to 32B
  const uint32_t loop_num = cal_cnt / max_cnt;
  uint32_t offset = 0;
  for (uint32_t loop = 0; loop < loop_num; loop++) {
    CompareSingleLoopGT(dst[offset], src0[offset], src1[offset], mode, max_cnt, tmp_buf);
    offset += max_cnt;
  }
  uint32_t tail_cnt = cal_cnt - offset;
  if (tail_cnt > 0) {
    CompareSingleLoopGT(dst[offset], src0[offset], src1[offset], mode, tail_cnt, tmp_buf);
  }
}

template <typename T>
inline __aicore__ void CompareExtend(const AscendC::LocalTensor<T> &dst,         // output
                                     const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                     const AscendC::LocalTensor<int64_t> &src1,  // input 1 is a tensor
                                     CMPMODE mode,                               // compare mode
                                     const uint32_t cal_cnt,                     // total numbers
                                     AscendC::LocalTensor<uint8_t> &tmp_buf) {
  if (mode == CMPMODE::EQ || mode == CMPMODE::NE) {
    CompareExtendEQ(dst, src0, src1, mode, cal_cnt, tmp_buf);
  } else if (mode == CMPMODE::LE) {
    // a <= b 等价于 b >= a：交换操作数后按 GE 比较
    CompareExtendGT(dst, src1, src0, CMPMODE::GE, cal_cnt, tmp_buf);
  } else if (mode == CMPMODE::LT) {
    // a < b 等价于 b > a：交换操作数后按 GT 比较
    CompareExtendGT(dst, src1, src0, CMPMODE::GT, cal_cnt, tmp_buf);
  } else {
    CompareExtendGT(dst, src0, src1, mode, cal_cnt, tmp_buf);
  }
}

#endif  // __ASCENDC_API_COMPARE_H__
