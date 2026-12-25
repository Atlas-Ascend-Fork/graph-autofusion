/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_COMPARE_V2_H__
#define __ASCENDC_API_COMPARE_V2_H__

constexpr uint32_t kShortBitWidth = 16;

template <typename T, CMPMODE mode>
inline __aicore__ void CompareNormalNoLoop(const AscendC::LocalTensor<uint8_t> &dst,  // output
                                           const AscendC::LocalTensor<T> &src0,       // input 0 is a tensor
                                           const AscendC::LocalTensor<T> &src1,       // input 1 is a tensor
                                           const uint8_t repeat_times, const uint32_t last_axis,
                                           const uint8_t dst_repeat_stride, const uint8_t src_repeat_stride,
                                           AscendC::LocalTensor<uint8_t> &tmp_buf, const bool src1_is_one_block) {
  uint32_t tmp_offset = 0;
  // compare_out用1bit表示1个元素
  LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
  uint8_t compare_element_num = 256 / sizeof(T);
  compare_out.SetSize((repeat_times * compare_element_num) /
                      8);  // Compare指令一次处理256B的数据，根据数据类型计算需要的空间
  // compare每次根据数据类型读取固定数量的数据，并进行固定数量的stride
  tmp_offset += (repeat_times * 256 / sizeof(T)) * sizeof(uint8_t) / 8;
  LocalTensor<half> select_out = tmp_buf[KernelUtils::BlkAlign<uint8_t>(tmp_offset)].template ReinterpretCast<half>();
  uint32_t select_repeat_times = DivCeil(repeat_times * 2, sizeof(T));
  select_out.SetSize(
      128 *
      select_repeat_times);  // == ONE_REPEAT_BYTE_SIZE / sizeof(half) * DivCeil(repeat_times * sizeof(half), sizeof(T))

  // 由于轴内是连续的， mask直接使用last_axis
  const uint64_t mask = last_axis;
  // compare mask必须是连续的，所以dst_repeat_stride为8
  BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};

  T scalar_value = static_cast<T>(0);
  bool scalar_is_nan = false;
  if (src1_is_one_block) {
    event_t eventid_v_to_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventid_v_to_s);
    WaitFlag<HardEvent::V_S>(eventid_v_to_s);
    scalar_value = src1.GetValue(0);
    event_t eventid_s_to_v = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventid_s_to_v);
    WaitFlag<HardEvent::S_V>(eventid_s_to_v);
    if constexpr ((AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, half>::value) &&
                  mode == CMPMODE::NE) {
      // half在aicore内不支持标量运算，先转float再判NaN；该值仅NE的NaN修正分支使用
      scalar_is_nan = static_cast<float>(scalar_value) != static_cast<float>(scalar_value);
    }
  }
  // 处理 float/half 数据类型输入tensor存在NaN场景
  // NE模式下，Compare对NaN总是返回0，但期望NaN与任何值做NE比较返回1
  // 使用位掩码修正法：result = NE_mask | is_nan0 | is_nan1
  // 其中 is_nan = ~Compare(x, x, EQ)，通过Not翻转EQ结果得到
  if constexpr ((AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, half>::value) && mode == CMPMODE::NE) {
    uint32_t select_bits_per_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(half);
    uint8_t cast_dst_blk_stride = dst_repeat_stride;
    const uint32_t src_offset_per_repeat = static_cast<uint32_t>(src_repeat_stride) * ONE_BLK_SIZE / sizeof(T);
    // compare_out的bit数按int16对齐（Not/Or只支持int16），每个int16包含16个比较bit
    uint32_t mask_int16_count = (compare_element_num + kShortBitWidth - 1) / kShortBitWidth;
    // nan_buf复用select_out空间（步骤1-7使用，步骤8的Duplicate会覆盖）
    LocalTensor<uint8_t> nan_buf = select_out.ReinterpretCast<uint8_t>();
    LocalTensor<int16_t> nan_buf_int16 = select_out.ReinterpretCast<int16_t>();
    LocalTensor<int16_t> compare_out_int16 = compare_out.ReinterpretCast<int16_t>();

    for (uint8_t r = 0; r < repeat_times; r++) {
      const uint32_t src0_offset = r * src_offset_per_repeat;
      const uint32_t src1_offset = src1_is_one_block ? 0 : src0_offset;
      // Step 1: Compare(src0, src0, EQ) → nan_buf (NaN=0, 非NaN=1)
      AscendC::PipeBarrier<PIPE_V>();
      Compare(nan_buf, src0[src0_offset], src0[src0_offset], CMPMODE::EQ, mask, 1,
              {1, 1, 1, 8, src_repeat_stride, src_repeat_stride});
      // Step 2: Not → is_nan0 (NaN=1, 非NaN=0)
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Not(nan_buf_int16, nan_buf_int16, mask_int16_count);

      // Step 3 + 4: Compare(src1, src1, EQ) → compare_out (NaN=0, 非NaN=1)
      if (src1_is_one_block) {
        AscendC::Duplicate<int16_t, true>(compare_out_int16, scalar_is_nan ? (int16_t)-1 : (int16_t)0, mask_int16_count,
                                          1, 1, 8);
      } else {
        Compare(compare_out, src1[src1_offset], src1[src1_offset], CMPMODE::EQ, mask, 1, repeat_params);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Not(compare_out_int16, compare_out_int16, mask_int16_count);
      }

      // Step 5: Or → is_nan = is_nan0 | is_nan1
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Or(compare_out_int16, compare_out_int16, nan_buf_int16, mask_int16_count);

      // Step 6: Compare(src0, src1, NE) → nan_buf (原始NE结果)
      AscendC::PipeBarrier<PIPE_V>();
      if (src1_is_one_block) {
        AscendC::CompareScalar(nan_buf, src0[src0_offset], scalar_value, mode, mask, 1, {1, 1, 8, 8});
      } else {
        Compare(nan_buf, src0[src0_offset], src1[src1_offset], mode, mask, 1, repeat_params);
      }

      // Step 7: Or → 修正后的NE结果 (NE | is_nan)，写入compare_out
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Or(compare_out_int16, nan_buf_int16, compare_out_int16, mask_int16_count);

      // Step 8: Select+Cast → dst（与非NE路径相同）
      AscendC::PipeBarrier<PIPE_V>();
      Duplicate<half, true>(select_out, (half)1, select_bits_per_repeat, 1, 1, 8);
      AscendC::PipeBarrier<PIPE_V>();
      Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                  select_bits_per_repeat, 1, {1, 1, 1, 8, 8, 8});
      AscendC::PipeBarrier<PIPE_V>();
      Cast<uint8_t, half, true>(dst[r * dst_repeat_stride * ONE_BLK_SIZE], select_out, RoundMode::CAST_NONE, mask, 1,
                                {1, 1, cast_dst_blk_stride, 8});
    }
  } else {
    AscendC::PipeBarrier<PIPE_V>();
    if (src1_is_one_block) {
      AscendC::CompareScalar(compare_out, src0, scalar_value, mode, mask, repeat_times, {1, 1, 8, src_repeat_stride});
    } else {
      Compare(compare_out, src0, src1, mode, mask, repeat_times, repeat_params);
    }
    Duplicate<half, true>(select_out, 1, ONE_REPEAT_BYTE_SIZE / sizeof(half), select_repeat_times, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    repeat_params = {1, 1, 1, 8, 8, 8};
    Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                ONE_REPEAT_BYTE_SIZE / sizeof(half), select_repeat_times, repeat_params);
    // 为了更高效，select的repeat进行完整的8个block，而与T无关，因为compare out上是连续的
    // 因为可能一次select跨了多个src对应的repeat stride，所以repeat times可以更少
    uint8_t select_out_stride =
        compare_element_num * sizeof(half) / ONE_BLK_SIZE;  // select_out中有效数据的stride由compare的输出决定
    UnaryRepeatParams unary_repeat_params = {1, 1, dst_repeat_stride, select_out_stride};
    AscendC::PipeBarrier<PIPE_V>();
    Cast<uint8_t, half, true>(dst, select_out, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
  }
}

template <typename T, CMPMODE mode>
inline __aicore__ void CompareNormal(const AscendC::LocalTensor<uint8_t> &dst,  // output
                                     const AscendC::LocalTensor<T> &src0,       // input 0 is a tensor
                                     const AscendC::LocalTensor<T> &src1,       // input 1 is a tensor
                                     const uint8_t repeat_times, const uint32_t last_axis,
                                     const uint32_t input_last_dim_stride, const uint32_t output_last_dim_stride,
                                     AscendC::LocalTensor<uint8_t> &tmp_buf, const bool src1_is_one_block) {
  const uint8_t dst_repeat_stride = output_last_dim_stride / ONE_BLK_SIZE;  // 由于输出均为uint8_t，所以不用乘类型大小
  const uint8_t src_repeat_stride =
      input_last_dim_stride * sizeof(T) / ONE_BLK_SIZE;  // 这里的stride，应该由用户保证是按block对齐的
  const uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(T);

  // last_axis < 256B, 直接使用first_dim作为repeat_times执行
  // 临时空间不满足一条指令做完
  if (last_axis < elem_in_one_repeat) {
    CompareNormalNoLoop<T, mode>(dst, src0, src1, repeat_times, last_axis, dst_repeat_stride, src_repeat_stride,
                                 tmp_buf, src1_is_one_block);
  } else {  // 如果last_dim轴大于256B，一次repeat做不完，
    uint32_t element_extent = last_axis / elem_in_one_repeat;
    uint32_t element_reminder = last_axis - element_extent * elem_in_one_repeat;
    if (element_extent <= repeat_times) {
      uint32_t tmp_offset = 0;
      LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
      compare_out.SetSize((repeat_times * elem_in_one_repeat) / 8);
      tmp_offset += (repeat_times * elem_in_one_repeat) * sizeof(uint8_t) / 8;
      LocalTensor<half> select_out =
          tmp_buf[KernelUtils::BlkAlign<uint8_t>(tmp_offset)].template ReinterpretCast<half>();
      select_out.SetSize(ONE_REPEAT_BYTE_SIZE / sizeof(half) * repeat_times);

      T scalar_value = static_cast<T>(0);
      bool scalar_is_nan = false;
      if (src1_is_one_block) {
        event_t eventid_v_to_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventid_v_to_s);
        WaitFlag<HardEvent::V_S>(eventid_v_to_s);
        scalar_value = src1.GetValue(0);
        event_t eventid_s_to_v = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventid_s_to_v);
        WaitFlag<HardEvent::S_V>(eventid_s_to_v);
        if constexpr ((AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, half>::value) &&
                      mode == CMPMODE::NE) {
          // half在aicore内不支持标量运算，先转float再判NaN；该值仅NE的NaN修正分支使用
          scalar_is_nan = static_cast<float>(scalar_value) != static_cast<float>(scalar_value);
        }
      }

      for (uint32_t outer_for = 0; outer_for < element_extent; outer_for++) {
        uint32_t mask = elem_in_one_repeat;
        // 处理 T = float/half, mode = NE 存在NaN场景
        // NE模式下，Compare对NaN总是返回0，需要先将NaN替换后再做Compare
        if constexpr ((AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, half>::value) &&
                      mode == CMPMODE::NE) {
          // 逐repeat处理，复用select_out空间作为nan_buf
          uint32_t select_bits_per_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(half);
          // compare_out的bit数按int16对齐（Not/Or只支持int16），每个int16包含SHORT_BIT_WIDTH个比较bit
          uint32_t mask_int16_count = (elem_in_one_repeat + kShortBitWidth - 1) / kShortBitWidth;
          LocalTensor<uint8_t> nan_buf = select_out.ReinterpretCast<uint8_t>();
          LocalTensor<int16_t> nan_buf_int16 = select_out.ReinterpretCast<int16_t>();
          LocalTensor<int16_t> compare_out_int16 = compare_out.ReinterpretCast<int16_t>();

          for (uint8_t r = 0; r < repeat_times; r++) {
            // Step 1: Compare(src0, src0, EQ) → nan_buf (NaN=0, 非NaN=1)
            AscendC::PipeBarrier<PIPE_V>();
            Compare(nan_buf, src0[r * input_last_dim_stride + outer_for * elem_in_one_repeat],
                    src0[r * input_last_dim_stride + outer_for * elem_in_one_repeat], CMPMODE::EQ, mask, 1,
                    {1, 1, 1, 8, src_repeat_stride, src_repeat_stride});
            // Step 2: Not → is_nan0
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Not(nan_buf_int16, nan_buf_int16, mask_int16_count);

            // Step 3 + 4: Compare(src1, src1, EQ) → compare_out
            AscendC::PipeBarrier<PIPE_V>();
            if (src1_is_one_block) {
              AscendC::Duplicate<int16_t, true>(compare_out_int16, scalar_is_nan ? (int16_t)-1 : (int16_t)0,
                                                mask_int16_count, 1, 1, 8);
            } else {
              Compare(compare_out, src1[r * input_last_dim_stride + outer_for * elem_in_one_repeat],
                      src1[r * input_last_dim_stride + outer_for * elem_in_one_repeat], CMPMODE::EQ, mask, 1,
                      {1, 1, 1, 8, src_repeat_stride, src_repeat_stride});
              AscendC::PipeBarrier<PIPE_V>();
              AscendC::Not(compare_out_int16, compare_out_int16, mask_int16_count);
            }

            // Step 5: Or → is_nan = is_nan0 | is_nan1
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(compare_out_int16, compare_out_int16, nan_buf_int16, mask_int16_count);

            // Step 6: Compare(src0, src1, NE) → nan_buf
            AscendC::PipeBarrier<PIPE_V>();
            if (src1_is_one_block) {
              AscendC::CompareScalar(nan_buf, src0[r * input_last_dim_stride + outer_for * elem_in_one_repeat],
                                     scalar_value, mode, mask, 1, {1, 1, 8, 8});
            } else {
              Compare(nan_buf, src0[r * input_last_dim_stride + outer_for * elem_in_one_repeat],
                      src1[r * input_last_dim_stride + outer_for * elem_in_one_repeat], mode, mask, 1,
                      {1, 1, 1, 8, src_repeat_stride, src_repeat_stride});
            }

            // Step 7: Or → 修正后的NE结果
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(compare_out_int16, nan_buf_int16, compare_out_int16, mask_int16_count);

            // Step 8: Select+Cast → dst
            AscendC::PipeBarrier<PIPE_V>();
            Duplicate<half, true>(select_out, (half)1, select_bits_per_repeat, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                        select_bits_per_repeat, 1, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            Cast<uint8_t, half, true>(dst[outer_for * elem_in_one_repeat + r * dst_repeat_stride * ONE_BLK_SIZE],
                                      select_out, RoundMode::CAST_NONE, mask, 1, {1, 1, dst_repeat_stride, 8});
          }
        } else {
          PipeBarrier<PIPE_V>();
          BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
          if (src1_is_one_block) {
            AscendC::CompareScalar(compare_out, src0[outer_for * elem_in_one_repeat], scalar_value, mode, mask,
                                   repeat_times, {1, 1, 8, src_repeat_stride});
          } else {
            Compare(compare_out, src0[outer_for * elem_in_one_repeat], src1[outer_for * elem_in_one_repeat], mode, mask,
                    repeat_times, repeat_params);
          }
          PipeBarrier<PIPE_V>();
          Duplicate<half, true>(select_out, 1, ONE_REPEAT_BYTE_SIZE / sizeof(half), repeat_times, 1, 8);
          AscendC::PipeBarrier<PIPE_V>();
          repeat_params = {1, 1, 1, 8, 8, 8};
          Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                      ONE_REPEAT_BYTE_SIZE / sizeof(uint8_t), repeat_times, repeat_params);
          UnaryRepeatParams unary_repeat_params = {1, 1, dst_repeat_stride, 4};
          AscendC::PipeBarrier<PIPE_V>();
          Cast<uint8_t, half, true>(dst[outer_for * elem_in_one_repeat], select_out, RoundMode::CAST_NONE, mask,
                                    repeat_times, unary_repeat_params);
        }
      }
      if (element_reminder != 0) {
        uint32_t mask = element_reminder;
        // 处理 T = float/half, mode = NE 存在NaN场景
        if constexpr ((AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, half>::value) &&
                      mode == CMPMODE::NE) {
          uint32_t select_bits_per_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(half);
          uint32_t mask_int16_count = (elem_in_one_repeat + kShortBitWidth - 1) / kShortBitWidth;
          LocalTensor<uint8_t> nan_buf = select_out.ReinterpretCast<uint8_t>();
          LocalTensor<int16_t> nan_buf_int16 = select_out.ReinterpretCast<int16_t>();
          LocalTensor<int16_t> compare_out_int16 = compare_out.ReinterpretCast<int16_t>();

          for (uint8_t r = 0; r < repeat_times; r++) {
            // Step 1: Compare(src0, src0, EQ) → nan_buf
            AscendC::PipeBarrier<PIPE_V>();
            Compare(nan_buf, src0[r * input_last_dim_stride + element_extent * elem_in_one_repeat],
                    src0[r * input_last_dim_stride + element_extent * elem_in_one_repeat], CMPMODE::EQ, mask, 1,
                    {1, 1, 1, 8, src_repeat_stride, src_repeat_stride});
            // Step 2: Not → is_nan0
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Not(nan_buf_int16, nan_buf_int16, mask_int16_count);

            // Step 3 + 4: Compare(src1, src1, EQ) → compare_out
            AscendC::PipeBarrier<PIPE_V>();
            if (src1_is_one_block) {
              AscendC::Duplicate<int16_t, true>(compare_out_int16, scalar_is_nan ? (int16_t)-1 : (int16_t)0,
                                                mask_int16_count, 1, 1, 8);
            } else {
              Compare(compare_out, src1[r * input_last_dim_stride + element_extent * elem_in_one_repeat],
                      src1[r * input_last_dim_stride + element_extent * elem_in_one_repeat], CMPMODE::EQ, mask, 1,
                      {1, 1, 1, 8, src_repeat_stride, src_repeat_stride});
              AscendC::PipeBarrier<PIPE_V>();
              AscendC::Not(compare_out_int16, compare_out_int16, mask_int16_count);
            }

            // Step 5: Or → is_nan
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(compare_out_int16, compare_out_int16, nan_buf_int16, mask_int16_count);

            // Step 6: Compare(src0, src1, NE) → nan_buf
            AscendC::PipeBarrier<PIPE_V>();
            if (src1_is_one_block) {
              AscendC::CompareScalar(nan_buf, src0[r * input_last_dim_stride + element_extent * elem_in_one_repeat],
                                     scalar_value, mode, mask, 1, {1, 1, 8, 8});
            } else {
              Compare(nan_buf, src0[r * input_last_dim_stride + element_extent * elem_in_one_repeat],
                      src1[r * input_last_dim_stride + element_extent * elem_in_one_repeat], mode, mask, 1,
                      {1, 1, 1, 8, src_repeat_stride, src_repeat_stride});
            }

            // Step 7: Or → 修正后的NE结果
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(compare_out_int16, nan_buf_int16, compare_out_int16, mask_int16_count);

            // Step 8: Select+Cast → dst
            AscendC::PipeBarrier<PIPE_V>();
            Duplicate<half, true>(select_out, (half)1, select_bits_per_repeat, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                        select_bits_per_repeat, 1, {1, 1, 1, 8, 8, 8});
            AscendC::PipeBarrier<PIPE_V>();
            Cast<uint8_t, half, true>(dst[element_extent * elem_in_one_repeat + r * dst_repeat_stride * ONE_BLK_SIZE],
                                      select_out, RoundMode::CAST_NONE, mask, 1, {1, 1, dst_repeat_stride, 8});
          }
        } else {
          AscendC::PipeBarrier<PIPE_V>();
          BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
          if (src1_is_one_block) {
            AscendC::CompareScalar(compare_out, src0[element_extent * elem_in_one_repeat], scalar_value, mode, mask,
                                   repeat_times, {1, 1, 8, src_repeat_stride});
          } else {
            Compare(compare_out, src0[element_extent * elem_in_one_repeat], src1[element_extent * elem_in_one_repeat],
                    mode, mask, repeat_times, repeat_params);
          }
          PipeBarrier<PIPE_V>();
          Duplicate<half, true>(select_out, 1, ONE_REPEAT_BYTE_SIZE / sizeof(half), repeat_times, 1, 8);
          repeat_params = {1, 1, 1, 8, 8, 8};
          AscendC::PipeBarrier<PIPE_V>();
          Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                      ONE_REPEAT_BYTE_SIZE / sizeof(uint8_t), repeat_times, repeat_params);
          UnaryRepeatParams unary_repeat_params = {1, 1, dst_repeat_stride, 4};
          AscendC::PipeBarrier<PIPE_V>();
          Cast<uint8_t, half, true>(dst[element_extent * elem_in_one_repeat], select_out, RoundMode::CAST_NONE, mask,
                                    repeat_times, unary_repeat_params);
        }
      }
    } else {
      uint32_t tmp_offset = 0;
      LocalTensor<uint8_t> compare_out = tmp_buf[tmp_offset].template ReinterpretCast<uint8_t>();
      compare_out.SetSize(KernelUtils::BlkAlign<uint8_t>(last_axis) / 8);
      tmp_offset += (KernelUtils::BlkAlign<uint8_t>(last_axis)) * sizeof(uint8_t) / 8;
      LocalTensor<half> select_out =
          tmp_buf[KernelUtils::BlkAlign<uint8_t>(tmp_offset)].template ReinterpretCast<half>();
      select_out.SetSize(last_axis);
      const uint32_t select_bits_per_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(half);
      const uint32_t mask_int16_count = (elem_in_one_repeat + kShortBitWidth - 1) / kShortBitWidth;
      LocalTensor<uint8_t> nan_buf = select_out.ReinterpretCast<uint8_t>();
      LocalTensor<int16_t> nan_buf_int16 = select_out.ReinterpretCast<int16_t>();
      LocalTensor<int16_t> compare_out_int16 = compare_out.ReinterpretCast<int16_t>();
      BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};

      T scalar_value = static_cast<T>(0);
      bool scalar_is_nan = false;
      if (src1_is_one_block) {
        event_t eventid_v_to_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventid_v_to_s);
        WaitFlag<HardEvent::V_S>(eventid_v_to_s);
        scalar_value = src1.GetValue(0);
        event_t eventid_s_to_v = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventid_s_to_v);
        WaitFlag<HardEvent::S_V>(eventid_s_to_v);
        if constexpr ((AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, half>::value) &&
                      mode == CMPMODE::NE) {
          // half在aicore内不支持标量运算，先转float再判NaN；该值仅NE的NaN修正分支使用
          scalar_is_nan = static_cast<float>(scalar_value) != static_cast<float>(scalar_value);
        }
      }

      for (uint8_t row = 0; row < repeat_times; row++) {
        const uint32_t src0_base = row * input_last_dim_stride;
        const uint32_t src1_base = src1_is_one_block ? 0 : row * input_last_dim_stride;
        const uint32_t dst_base = row * output_last_dim_stride;
        for (uint32_t chunk = 0; chunk <= element_extent; chunk++) {
          const uint32_t mask = (chunk < element_extent) ? elem_in_one_repeat : element_reminder;
          if (mask == 0) {
            break;
          }
          const uint32_t offset = chunk * elem_in_one_repeat;
          const uint32_t src1_offset = src1_is_one_block ? 0 : offset;
          if constexpr ((AscendC::IsSameType<T, float>::value || AscendC::IsSameType<T, half>::value) &&
                        mode == CMPMODE::NE) {
            AscendC::PipeBarrier<PIPE_V>();
            Compare(nan_buf, src0[src0_base + offset], src0[src0_base + offset], CMPMODE::EQ, mask, 1,
                    {1, 1, 1, 8, src_repeat_stride, src_repeat_stride});

            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Not(nan_buf_int16, nan_buf_int16, mask_int16_count);
            AscendC::PipeBarrier<PIPE_V>();
            if (src1_is_one_block) {
              AscendC::Duplicate<int16_t, true>(compare_out_int16, scalar_is_nan ? (int16_t)-1 : (int16_t)0,
                                                mask_int16_count, 1, 1, 8);
            } else {
              Compare(compare_out, src1[src1_base + src1_offset], src1[src1_base + src1_offset], CMPMODE::EQ, mask, 1,
                      repeat_params);
              AscendC::PipeBarrier<PIPE_V>();
              AscendC::Not(compare_out_int16, compare_out_int16, mask_int16_count);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(compare_out_int16, compare_out_int16, nan_buf_int16, mask_int16_count);
            AscendC::PipeBarrier<PIPE_V>();
            if (src1_is_one_block) {
              AscendC::CompareScalar(nan_buf, src0[src0_base + offset], scalar_value, mode, mask, 1, {1, 1, 8, 8});
            } else {
              Compare(nan_buf, src0[src0_base + offset], src1[src1_base + src1_offset], mode, mask, 1, repeat_params);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Or(compare_out_int16, nan_buf_int16, compare_out_int16, mask_int16_count);
          } else {
            PipeBarrier<PIPE_V>();
            if (src1_is_one_block) {
              AscendC::CompareScalar(compare_out, src0[src0_base + offset], scalar_value, mode, mask, 1, {1, 1, 8, 8});
            } else {
              Compare(compare_out, src0[src0_base + offset], src1[src1_base + src1_offset], mode, mask, 1,
                      repeat_params);
            }
          }

          AscendC::PipeBarrier<PIPE_V>();
          Duplicate<half, true>(select_out, (half)1, select_bits_per_repeat, 1, 1, 8);
          AscendC::PipeBarrier<PIPE_V>();
          Select<half, uint8_t, true>(select_out, compare_out, select_out, (half)0, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                                      select_bits_per_repeat, 1, {1, 1, 1, 8, 8, 8});
          AscendC::PipeBarrier<PIPE_V>();
          Cast<uint8_t, half, true>(dst[dst_base + offset], select_out, RoundMode::CAST_NONE, mask, 1,
                                    {1, 1, dst_repeat_stride, 8});
        }
      }
    }
  }
}

template <CMPMODE mode>
inline __aicore__ void ApplyCompareModeNormal(LocalTensor<int32_t> &inter_buf, uint32_t mask, uint8_t repeat_times,
                                              const UnaryRepeatParams &unary_repeat_params) {
  // 根据比较模式进行不同的后处理
  switch (mode) {
    case CMPMODE::GE:
      AscendC::Adds(inter_buf, inter_buf, (int32_t)1, mask, repeat_times, unary_repeat_params);
      AscendC::PipeBarrier<PIPE_V>();
    case CMPMODE::GT:
      AscendC::Maxs(inter_buf, inter_buf, (int32_t)0, mask, repeat_times, unary_repeat_params);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mins(inter_buf, inter_buf, (int32_t)1, mask, repeat_times, unary_repeat_params);
      break;

    case CMPMODE::LE:
      AscendC::Adds(inter_buf, inter_buf, (int32_t)(-1), mask, repeat_times, unary_repeat_params);
      AscendC::PipeBarrier<PIPE_V>();
    case CMPMODE::LT:
    case CMPMODE::NE:
      AscendC::Maxs(inter_buf, inter_buf, (int32_t)(-1), mask, repeat_times, unary_repeat_params);
      AscendC::PipeBarrier<PIPE_V>();
      if (mode == CMPMODE::NE) {
        AscendC::Mins(inter_buf, inter_buf, (int32_t)1, mask, repeat_times, unary_repeat_params);
      } else {
        AscendC::Mins(inter_buf, inter_buf, (int32_t)0, mask, repeat_times, unary_repeat_params);
      }
      AscendC::PipeBarrier<PIPE_V>();
      BinaryRepeatParams binary_repeat_params = {1, 1, 1, 8, 8, 8};
      AscendC::Mul(inter_buf, inter_buf, inter_buf, mask, repeat_times, binary_repeat_params);
      break;
  }
  AscendC::PipeBarrier<PIPE_V>();
}

template <CMPMODE mode>
inline __aicore__ void ApplyCompareModeCount(LocalTensor<int32_t> &inter_buf, uint32_t count) {
  // 根据比较模式进行不同的后处理
  switch (mode) {
    case CMPMODE::GE:
      AscendC::Adds(inter_buf, inter_buf, (int32_t)1, count);
      AscendC::PipeBarrier<PIPE_V>();
    case CMPMODE::GT:
      AscendC::Maxs(inter_buf, inter_buf, (int32_t)0, count);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mins(inter_buf, inter_buf, (int32_t)1, count);
      break;

    case CMPMODE::LE:
      AscendC::Adds(inter_buf, inter_buf, (int32_t)(-1), count);
      AscendC::PipeBarrier<PIPE_V>();
    case CMPMODE::LT:
    case CMPMODE::NE:
      AscendC::Maxs(inter_buf, inter_buf, (int32_t)(-1), count);
      AscendC::PipeBarrier<PIPE_V>();
      if (mode == CMPMODE::NE) {
        AscendC::Mins(inter_buf, inter_buf, (int32_t)1, count);
      } else {
        AscendC::Mins(inter_buf, inter_buf, (int32_t)0, count);
      }
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul(inter_buf, inter_buf, inter_buf, count);
      break;
  }
  AscendC::PipeBarrier<PIPE_V>();
}

inline __aicore__ void PerformTypeConversionNormal(const AscendC::LocalTensor<uint8_t> &dst,
                                                   AscendC::LocalTensor<int16_t> &int16_buf,
                                                   AscendC::LocalTensor<half> &half_buf,
                                                   AscendC::LocalTensor<int32_t> &inter_buf, uint32_t mask,
                                                   uint8_t repeat_times, uint8_t dst_repeat_stride,
                                                   uint32_t dst_offset = 0) {
  UnaryRepeatParams unary_repeat_params = {1, 1, 4, 8};
  AscendC::Cast(int16_buf, inter_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);

  unary_repeat_params = {1, 1, 4, 4};
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(half_buf, int16_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);

  unary_repeat_params = {1, 1, dst_repeat_stride, 4};
  AscendC::PipeBarrier<PIPE_V>();
  if (dst_offset == 0) {
    AscendC::Cast(dst, half_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
  } else {
    AscendC::Cast(dst[dst_offset], half_buf, RoundMode::CAST_NONE, mask, repeat_times, unary_repeat_params);
  }
}

inline __aicore__ void PerformTypeConversionCount(const AscendC::LocalTensor<uint8_t> &dst,
                                                  AscendC::LocalTensor<int16_t> &int16_buf,
                                                  AscendC::LocalTensor<half> &half_buf,
                                                  AscendC::LocalTensor<int32_t> &inter_buf, uint32_t num_elements,
                                                  uint32_t dst_offset = 0) {
  AscendC::Cast(int16_buf, inter_buf, RoundMode::CAST_NONE, num_elements);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(half_buf, int16_buf, RoundMode::CAST_NONE, num_elements);
  AscendC::PipeBarrier<PIPE_V>();
  if (dst_offset == 0) {
    AscendC::Cast(dst, half_buf, RoundMode::CAST_NONE, num_elements);
  } else {
    AscendC::Cast(dst[dst_offset], half_buf, RoundMode::CAST_NONE, num_elements);
  }
}

template <CMPMODE mode>
inline __aicore__ void ProcessSmallAxisCase(const AscendC::LocalTensor<uint8_t> &dst,
                                            const AscendC::LocalTensor<int32_t> &src0,
                                            const AscendC::LocalTensor<int32_t> &src1, const uint8_t repeat_times,
                                            const uint64_t mask, const uint8_t src_repeat_stride,
                                            const uint8_t dst_repeat_stride, AscendC::LocalTensor<int32_t> &inter_buf,
                                            AscendC::LocalTensor<int16_t> &int16_buf,
                                            AscendC::LocalTensor<half> &half_buf, const bool src1_is_one_block) {
  AscendC::PipeBarrier<PIPE_V>();
  BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
  if (src1_is_one_block) {
    event_t eventid_v_to_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventid_v_to_s);
    WaitFlag<HardEvent::V_S>(eventid_v_to_s);
    int32_t scalar_value = src1.GetValue(0);
    event_t eventid_s_to_v = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventid_s_to_v);
    WaitFlag<HardEvent::S_V>(eventid_s_to_v);
    AscendC::Adds(inter_buf, src0, -scalar_value, mask, repeat_times, {1, 1, 8, src_repeat_stride});
  } else {
    AscendC::Sub(inter_buf, src0, src1, mask, repeat_times, repeat_params);
  }
  AscendC::PipeBarrier<PIPE_V>();

  UnaryRepeatParams unary_repeat_params = {1, 1, 8, 8};
  ApplyCompareModeNormal<mode>(inter_buf, mask, repeat_times, unary_repeat_params);

  PerformTypeConversionNormal(dst, int16_buf, half_buf, inter_buf, mask, repeat_times, dst_repeat_stride);
}

template <CMPMODE mode>
inline __aicore__ void ProcessBlock(const AscendC::LocalTensor<uint8_t> &dst, const AscendC::LocalTensor<int32_t> &src0,
                                    const AscendC::LocalTensor<int32_t> &src1, const uint8_t repeat_times,
                                    const uint32_t mask, const uint8_t src_repeat_stride,
                                    const uint8_t dst_repeat_stride, AscendC::LocalTensor<int32_t> &inter_buf,
                                    AscendC::LocalTensor<int16_t> &int16_buf, AscendC::LocalTensor<half> &half_buf,
                                    uint32_t offset_src0, uint32_t offset_src1, uint32_t offset_dst,
                                    const bool src1_is_one_block) {
  BinaryRepeatParams repeat_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
  AscendC::PipeBarrier<PIPE_V>();

  if (src1_is_one_block) {
    event_t eventid_v_to_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventid_v_to_s);
    WaitFlag<HardEvent::V_S>(eventid_v_to_s);
    int32_t scalar_value = src1.GetValue(0);
    event_t eventid_s_to_v = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventid_s_to_v);
    WaitFlag<HardEvent::S_V>(eventid_s_to_v);
    AscendC::Adds(inter_buf, src0[offset_src0], -scalar_value, mask, repeat_times, {1, 1, 8, src_repeat_stride});
  } else {
    AscendC::Sub(inter_buf, src0[offset_src0], src1[offset_src1], mask, repeat_times, repeat_params);
  }

  UnaryRepeatParams unary_repeat_params = {1, 1, 8, 8};
  AscendC::PipeBarrier<PIPE_V>();
  ApplyCompareModeNormal<mode>(inter_buf, mask, repeat_times, unary_repeat_params);

  PerformTypeConversionNormal(dst, int16_buf, half_buf, inter_buf, mask, repeat_times, dst_repeat_stride, offset_dst);
}

template <CMPMODE mode>
inline __aicore__ void ProcessMediumAxisCase(const AscendC::LocalTensor<uint8_t> &dst,
                                             const AscendC::LocalTensor<int32_t> &src0,
                                             const AscendC::LocalTensor<int32_t> &src1, const uint8_t repeat_times,
                                             const uint32_t last_axis, const uint32_t input_last_dim_stride,
                                             const uint32_t output_last_dim_stride,
                                             AscendC::LocalTensor<int32_t> &inter_buf,
                                             AscendC::LocalTensor<int16_t> &int16_buf,
                                             AscendC::LocalTensor<half> &half_buf, const bool src1_is_one_block) {
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int32_t);
  const uint8_t src_repeat_stride = input_last_dim_stride * sizeof(int32_t) / ONE_BLK_SIZE;
  const uint8_t dst_repeat_stride = output_last_dim_stride / ONE_BLK_SIZE;

  uint32_t element_extent = last_axis / elem_in_one_repeat;
  uint32_t element_reminder = last_axis - element_extent * elem_in_one_repeat;

  for (uint32_t outer_for = 0; outer_for < element_extent; outer_for++) {
    constexpr uint32_t mask = elem_in_one_repeat;
    ProcessBlock<mode>(dst, src0, src1, repeat_times, mask, src_repeat_stride, dst_repeat_stride, inter_buf, int16_buf,
                       half_buf, outer_for * elem_in_one_repeat, outer_for * elem_in_one_repeat,
                       outer_for * elem_in_one_repeat, src1_is_one_block);
  }

  if (element_reminder != 0) {
    uint32_t mask = element_reminder;
    ProcessBlock<mode>(dst, src0, src1, repeat_times, mask, src_repeat_stride, dst_repeat_stride, inter_buf, int16_buf,
                       half_buf, element_extent * elem_in_one_repeat, element_extent * elem_in_one_repeat,
                       element_extent * elem_in_one_repeat, src1_is_one_block);
  }
}

template <CMPMODE mode>
inline __aicore__ void ProcessLargeAxisCase(const AscendC::LocalTensor<uint8_t> &dst,
                                            const AscendC::LocalTensor<int32_t> &src0,
                                            const AscendC::LocalTensor<int32_t> &src1, const uint8_t repeat_times,
                                            const uint32_t last_axis, const uint32_t input_last_dim_stride,
                                            const uint32_t output_last_dim_stride,
                                            AscendC::LocalTensor<int32_t> &inter_buf,
                                            AscendC::LocalTensor<int16_t> &int16_buf,
                                            AscendC::LocalTensor<half> &half_buf, const bool src1_is_one_block) {
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int32_t);
  uint32_t element_extent = last_axis / elem_in_one_repeat;
  uint32_t element_reminder = last_axis - element_extent * elem_in_one_repeat;
  // 行循环已外抛，单条向量指令内的多个 repeat 处理的是同一行的连续分片，
  // 相邻 repeat 的源地址只相差一个 repeat 的字节数（8 个 block），而不是跨行步长。
  constexpr uint8_t src_repeat_stride = ONE_REPEAT_BYTE_SIZE / ONE_BLK_SIZE;

  for (auto outer_for = 0; outer_for < repeat_times; outer_for++) {
    AscendC::PipeBarrier<PIPE_V>();

    if (src1_is_one_block) {
      event_t eventid_v_to_s = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
      SetFlag<HardEvent::V_S>(eventid_v_to_s);
      WaitFlag<HardEvent::V_S>(eventid_v_to_s);
      int32_t scalar_value = src1.GetValue(0);
      event_t eventid_s_to_v = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
      SetFlag<HardEvent::S_V>(eventid_s_to_v);
      WaitFlag<HardEvent::S_V>(eventid_s_to_v);
      AscendC::Adds(inter_buf, src0[outer_for * input_last_dim_stride], -scalar_value, elem_in_one_repeat,
                    element_extent, {1, 1, 8, src_repeat_stride});

      if (element_reminder != 0) {
        AscendC::Adds(inter_buf[element_extent * elem_in_one_repeat],
                      src0[outer_for * input_last_dim_stride + element_extent * elem_in_one_repeat], -scalar_value,
                      element_reminder, 1, {1, 1, 8, 8});
      }
    } else {
      AscendC::Sub(inter_buf, src0[outer_for * input_last_dim_stride], src1[outer_for * input_last_dim_stride],
                   last_axis);
    }

    AscendC::PipeBarrier<PIPE_V>();
    ApplyCompareModeCount<mode>(inter_buf, last_axis);

    // 额外操作：Maxs和Mins
    AscendC::Maxs(inter_buf, inter_buf, (int32_t)0, last_axis);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(inter_buf, inter_buf, (int32_t)1, last_axis);
    AscendC::PipeBarrier<PIPE_V>();

    PerformTypeConversionCount(dst, int16_buf, half_buf, inter_buf, last_axis, outer_for * output_last_dim_stride);
  }
}

template <CMPMODE mode>
inline __aicore__ void CompareExtendInt32(const AscendC::LocalTensor<uint8_t> &dst,
                                          const AscendC::LocalTensor<int32_t> &src0,
                                          const AscendC::LocalTensor<int32_t> &src1, const uint8_t repeat_times,
                                          const uint32_t last_axis, const uint32_t input_last_dim_stride,
                                          const uint32_t output_last_dim_stride, AscendC::LocalTensor<uint8_t> &tmp_buf,
                                          const bool src1_is_one_block) {
  const uint8_t dst_repeat_stride = output_last_dim_stride / ONE_BLK_SIZE;
  const uint8_t src_repeat_stride = input_last_dim_stride * sizeof(int32_t) / ONE_BLK_SIZE;
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int32_t);

  LocalTensor<int32_t> inter_buf = tmp_buf.ReinterpretCast<int32_t>();
  LocalTensor<int16_t> int16_buf = inter_buf.ReinterpretCast<int16_t>();
  LocalTensor<half> half_buf = inter_buf.ReinterpretCast<half>();

  if (last_axis < elem_in_one_repeat) {
    const uint64_t mask = last_axis;
    ProcessSmallAxisCase<mode>(dst, src0, src1, repeat_times, mask, src_repeat_stride, dst_repeat_stride, inter_buf,
                               int16_buf, half_buf, src1_is_one_block);
  } else {
    uint32_t element_extent = last_axis / elem_in_one_repeat;
    if (element_extent <= repeat_times) {
      ProcessMediumAxisCase<mode>(dst, src0, src1, repeat_times, last_axis, input_last_dim_stride,
                                  output_last_dim_stride, inter_buf, int16_buf, half_buf, src1_is_one_block);
    } else {
      ProcessLargeAxisCase<mode>(dst, src0, src1, repeat_times, last_axis, input_last_dim_stride,
                                 output_last_dim_stride, inter_buf, int16_buf, half_buf, src1_is_one_block);
    }
  }
}

// int64 比较（EQ/NE/LT/LE/GT/GE）的临时空间需求。必须与下面 *Once 实现里的 carve 逻辑严格一致，
// 用于按 tmp_buf 实际可用大小对 repeat_times 分块，避免调用方少配 tmp_buf 时读写越界。
inline __aicore__ uint32_t Int64CompareAlignedBytes(uint32_t bytes) {
  return (bytes + ONE_BLK_SIZE - 1U) / ONE_BLK_SIZE * ONE_BLK_SIZE;
}

inline __aicore__ uint32_t Int64CompareTmpBytes(uint32_t repeat_times, bool is_eq_ne) {
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  if (is_eq_ne) {
    // all_one_buf(ONE_REPEAT_BYTE_SIZE) + sub_res_buf 与 cast_res_buf 各 ONE_REPEAT_BYTE_SIZE * rt
    return ONE_REPEAT_BYTE_SIZE + 2U * ONE_REPEAT_BYTE_SIZE * repeat_times;
  }
  const uint32_t quadruple = 4U * repeat_times * elem_in_one_repeat;
  const uint32_t dbl = 2U * repeat_times * elem_in_one_repeat;
  return Int64CompareAlignedBytes(quadruple * sizeof(uint16_t)) +
         Int64CompareAlignedBytes(quadruple * sizeof(uint16_t)) + Int64CompareAlignedBytes(dbl * sizeof(int32_t)) +
         Int64CompareAlignedBytes(dbl * sizeof(half)) + Int64CompareAlignedBytes(dbl * sizeof(half)) +
         Int64CompareAlignedBytes(dbl * sizeof(uint32_t));
}

// 返回 tmp_buf 实际可用空间下本次调用最多能处理的行数；0 表示连 1 行都放不下。
inline __aicore__ uint32_t Int64CompareMaxRepeats(uint32_t tmp_bytes, uint32_t repeat_times, bool is_eq_ne) {
  uint32_t hi = KernelUtils::Min(repeat_times, static_cast<uint32_t>(MAX_REPEAT_TIME));
  if (hi == 0U) {
    return 0U;
  }
  if (Int64CompareTmpBytes(hi, is_eq_ne) <= tmp_bytes) {
    return hi;
  }
  uint32_t lo = 0U;
  while (hi - lo > 1U) {
    const uint32_t mid = lo + (hi - lo) / 2U;
    if (Int64CompareTmpBytes(mid, is_eq_ne) <= tmp_bytes) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

inline __aicore__ void GetSignBitTensorNormal(const AscendC::LocalTensor<uint16_t> &dst,
                                              const AscendC::LocalTensor<int64_t> &src,
                                              const AscendC::LocalTensor<uint32_t> &inner_dup, const uint32_t mask,
                                              const uint32_t repeat_times, const uint8_t src_repeat_stride,
                                              const uint8_t dst_stride, const bool src_is_one_block) {
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Duplicate(inner_dup, uint32_t(0x80000000), inner_dup.GetSize());
  AscendC::LocalTensor<uint16_t> inner_dup_tmp = inner_dup.ReinterpretCast<uint16_t>();
  AscendC::LocalTensor<uint16_t> src_tmp = src.ReinterpretCast<uint16_t>();
  AscendC::PipeBarrier<PIPE_V>();
  BinaryRepeatParams repeat_params = {1, 1, 1, dst_stride, src_repeat_stride, 0};
  if (src_is_one_block) {
    repeat_params = {1, 0, 0, dst_stride, 0, 0};
  }
  AscendC::And(dst, src_tmp, inner_dup_tmp, mask * 4, repeat_times, repeat_params);
  AscendC::LocalTensor<int32_t> dst_tmp = dst.ReinterpretCast<int32_t>();
  AscendC::PipeBarrier<PIPE_V>();
  UnaryRepeatParams unary_repeat_params = {1, 1, dst_stride, dst_stride};
  AscendC::Maxs(dst_tmp, dst_tmp, -1, mask * 2, repeat_times, unary_repeat_params);
  AscendC::Duplicate(inner_dup, uint32_t(0xFFFFFFFF), inner_dup.GetSize());
  uint64_t mask_half[2] = {uint64_t(0x5555555555555555), 0};
  AscendC::Duplicate(inner_dup, 1U, mask_half, repeat_times, 1, dst_stride);
  repeat_params = {1, 1, 1, dst_stride, dst_stride, dst_stride};
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(dst, dst, inner_dup_tmp, mask * 4, repeat_times, repeat_params);
}

inline __aicore__ void CastTensorToHalfNormal(const AscendC::LocalTensor<int32_t> &dst,
                                              const AscendC::LocalTensor<uint16_t> &src0_bits,
                                              const AscendC::LocalTensor<uint16_t> &src1_bits,
                                              const AscendC::LocalTensor<uint32_t> &inner_dup, const uint32_t mask,
                                              const uint32_t repeat_times, const uint8_t dst_stride) {
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Duplicate(inner_dup, uint32_t(0x0000BC00), inner_dup.GetSize());
  AscendC::LocalTensor<uint16_t> inner_dup_tmp = inner_dup.ReinterpretCast<uint16_t>();
  AscendC::PipeBarrier<PIPE_V>();
  BinaryRepeatParams repeat_params = {1, 1, 1, dst_stride, dst_stride, dst_stride};
  AscendC::And(src1_bits, src0_bits, inner_dup_tmp, mask * 4, repeat_times, repeat_params);
  AscendC::LocalTensor<int32_t> sub_tmp = inner_dup.ReinterpretCast<int32_t>();
  AscendC::Duplicate(sub_tmp, 0, sub_tmp.GetSize());
  AscendC::Sub(dst, sub_tmp, src0_bits.ReinterpretCast<int32_t>(), mask * 2, repeat_times, repeat_params);
  AscendC::Duplicate(inner_dup, uint32_t(0x00003C00), inner_dup.GetSize());
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::And(src0_bits, dst.ReinterpretCast<uint16_t>(), inner_dup_tmp, mask * 4, repeat_times, repeat_params);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Or(src0_bits, src1_bits, src0_bits, mask * 4, repeat_times, repeat_params);
  AscendC::LocalTensor<half> dst_tmp = dst.ReinterpretCast<half>();
  AscendC::LocalTensor<half> sign_tmp = src0_bits.ReinterpretCast<half>();
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::PairReduceSum(dst_tmp, sign_tmp, repeat_times, mask * 4, 1, 1, dst_stride);
}

inline __aicore__ void CalcWeightedTensorNormal(const AscendC::LocalTensor<half> &dst,
                                                const AscendC::LocalTensor<half> &src,
                                                const AscendC::LocalTensor<uint32_t> &inner_dup, const uint32_t mask,
                                                const uint32_t repeat_times, const half weight0, const half weight1) {
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::LocalTensor<half> inner_dup_tmp = inner_dup.ReinterpretCast<half>();
  AscendC::Duplicate(inner_dup_tmp, weight0, inner_dup_tmp.GetSize());
  uint64_t mask_half[2] = {uint64_t(0x5555555555555555), uint64_t(0x5555555555555555)};
  AscendC::Duplicate(inner_dup_tmp, weight1, mask_half, repeat_times, 1, 8);
  AscendC::PipeBarrier<PIPE_V>();
  // PairReduceSum packs each repeat into a four-block intermediate row.
  constexpr uint8_t reduced_repeat_stride = ONE_REPEAT_BYTE_SIZE / 2 / ONE_BLK_SIZE;
  BinaryRepeatParams repeat_params = {1, 1, 1, reduced_repeat_stride, reduced_repeat_stride, reduced_repeat_stride};
  AscendC::Mul(src, src, inner_dup_tmp, mask * 2, repeat_times, repeat_params);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::PairReduceSum(dst, src, repeat_times, mask * 2, 1, 1, 4);
}

// EQ/NE 计算的中间缓冲布局（分时复用 sub_res 的低/高半区）
struct Int64EqNeCtx {
  AscendC::LocalTensor<half> all_one_buf;
  AscendC::LocalTensor<int32_t> sub_res_buf;
  AscendC::LocalTensor<int64_t> sub_res_64_buf;
  AscendC::LocalTensor<uint8_t> sub_res_reuse_buf;
  AscendC::LocalTensor<float> cast_res_buf;
  AscendC::LocalTensor<uint8_t> cmp_res_buf;
  AscendC::LocalTensor<half> sel_res_buf;
};

inline __aicore__ Int64EqNeCtx MakeInt64EqNeCtx(AscendC::LocalTensor<uint8_t> &tmp_buf, uint32_t repeat_times) {
  Int64EqNeCtx ctx;
  ctx.all_one_buf = KernelUtils::NewTensor<half>(tmp_buf, 0, KernelUtils::RptSize<half>());
  Duplicate(ctx.all_one_buf, (half)1.0f, KernelUtils::RptSize<half>());
  ctx.sub_res_buf = KernelUtils::NewTensor<int32_t>(tmp_buf, ONE_REPEAT_BYTE_SIZE,
                                                    ONE_REPEAT_BYTE_SIZE * repeat_times / sizeof(int32_t));
  ctx.sub_res_64_buf = ctx.sub_res_buf.ReinterpretCast<int64_t>();
  ctx.sub_res_reuse_buf = ctx.sub_res_buf.template ReinterpretCast<uint8_t>();
  ctx.cast_res_buf = KernelUtils::NewTensor<float>(tmp_buf, ONE_REPEAT_BYTE_SIZE * (1 + repeat_times),
                                                   ONE_REPEAT_BYTE_SIZE * repeat_times / sizeof(float));
  ctx.cmp_res_buf =
      KernelUtils::NewTensor<uint8_t>(ctx.sub_res_reuse_buf, 0, (ONE_REPEAT_BYTE_SIZE * repeat_times) / 8);
  ctx.sel_res_buf = KernelUtils::NewTensor<half>(ctx.sub_res_reuse_buf, (ONE_REPEAT_BYTE_SIZE * repeat_times) / 8,
                                                 ONE_REPEAT_BYTE_SIZE * repeat_times / sizeof(half));
  return ctx;
}

// EQ/NE 单段五指令序列（Sub→Cast(RINT)→CompareScalar→Select→Cast(NONE)）的段参数：
// 四个调用段（单段/列主序整段/列主序余数/行主序）仅在以下取值上不同。
struct Int64EqNeSegParams {
  BinaryRepeatParams sub_params;       // Sub 的 repeat 参数（src1 为普通 tensor）
  BinaryRepeatParams sub_one_params;   // Sub 的 repeat 参数（src1 单块：src1 stride 置 0）
  UnaryRepeatParams cast_rint_params;  // Cast(RINT) 的 repeat 参数
  uint32_t cmp_scalar_rpt;             // CompareScalar 的 repeat 次数
  uint32_t select_mask;                // Select 的 mask
  uint32_t select_rpt;                 // Select 的 repeat 次数
  BinaryRepeatParams select_params;    // Select 的 repeat 参数
  UnaryRepeatParams emit_cast_params;  // Cast(NONE) 写回输出的 repeat 参数
};

// 单段全宽（last_axis <= elem_in_one_repeat）：一条 repeat 序列处理整行
inline __aicore__ Int64EqNeSegParams MakeEqNeSegSingle(const uint8_t src_repeat_stride, const uint8_t dst_repeat_stride,
                                                       const uint32_t rpt) {
  Int64EqNeSegParams seg;
  seg.sub_params = {1, 1, 1, 8, src_repeat_stride, src_repeat_stride};
  seg.sub_one_params = {1, 1, 0, 8, src_repeat_stride, 0};
  seg.cast_rint_params = {1, 1, 8, 8};
  seg.cmp_scalar_rpt = rpt;
  seg.select_mask = KernelUtils::RptSize<half>();
  seg.select_rpt = rpt;
  seg.select_params = {1, 1, 1, 8, 0, 8};
  seg.emit_cast_params = {1, 1, dst_repeat_stride, 4};
  return seg;
}

// 分段扫描（列主序/行主序共用）：src_stride 为 Sub 的源步长，dst_stride 为写回步长，
// rpt 为本段的 repeat 基数（CompareScalar/Select 的 repeat 按其减半/四分摊开）。
inline __aicore__ Int64EqNeSegParams MakeEqNeSegSegment(const uint8_t src_stride, const uint8_t dst_stride,
                                                        const uint32_t rpt) {
  Int64EqNeSegParams seg;
  seg.sub_params = {1, 1, 1, 8, src_stride, src_stride};
  seg.sub_one_params = {1, 1, 0, 8, src_stride, 0};
  seg.cast_rint_params = {1, 1, 4, 8};
  seg.cmp_scalar_rpt = DivCeil(rpt, 2);
  seg.select_mask = 128;
  seg.select_rpt = DivCeil(rpt, 4);
  seg.select_params = {1, 0, 0, 8, 0, 0};
  seg.emit_cast_params = {1, 1, dst_stride, 2};
  return seg;
}

// EQ/NE 五指令序列：每条指令前均有同步屏障，写回后再补一道（与原实现一致）。
// src0_row / src1_row 为本段起点的 int32 视图，dst_row 为本段输出的 uint8 视图。
template <CMPMODE mode>
inline __aicore__ void CompareInt64EqNeSegment(const AscendC::LocalTensor<uint8_t> &dst_row,
                                               const AscendC::LocalTensor<int32_t> &src0_row,
                                               const AscendC::LocalTensor<int32_t> &src1_row, Int64EqNeCtx &ctx,
                                               const Int64EqNeSegParams &seg, const uint32_t mask, const uint32_t rpt,
                                               const bool src1_is_one_block) {
  BinaryRepeatParams repeat_params = seg.sub_params;
  if (src1_is_one_block) {
    repeat_params = seg.sub_one_params;
  }
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Sub(ctx.sub_res_buf, src0_row, src1_row, mask * 2, rpt, repeat_params);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(ctx.cast_res_buf, ctx.sub_res_64_buf, AscendC::RoundMode::CAST_RINT, mask, rpt, seg.cast_rint_params);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::CompareScalar(ctx.cmp_res_buf, ctx.cast_res_buf, 0.0f, mode, mask, seg.cmp_scalar_rpt,
                         (UnaryRepeatParams){1, 1, 8, 8});
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Select<half, uint8_t, true>(ctx.sel_res_buf, ctx.cmp_res_buf, ctx.all_one_buf, (half)0,
                                       AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, seg.select_mask, seg.select_rpt,
                                       seg.select_params);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(dst_row, ctx.sel_res_buf, AscendC::RoundMode::CAST_NONE, mask, rpt, seg.emit_cast_params);
  AscendC::PipeBarrier<PIPE_V>();
}

// last_axis > 一个 repeat：element_extent <= repeat_times 时按列主序（整 repeat 段循环 + 余数段），
// 否则按行主序（逐行处理，行内整 repeat 段 + 余数段，src/dst 步长取整块常量）
template <CMPMODE mode>
inline __aicore__ void CompareInt64EqNeMultiSegment(
    const AscendC::LocalTensor<uint8_t> &dst, const AscendC::LocalTensor<int32_t> &src0_new,
    const AscendC::LocalTensor<int32_t> &src1_new, Int64EqNeCtx &ctx, const uint8_t repeat_times,
    const uint32_t last_axis, const uint8_t src_repeat_stride, const uint8_t dst_repeat_stride,
    const uint32_t input_last_dim_stride, const uint32_t output_last_dim_stride, const bool src1_is_one_block) {
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  const uint32_t element_extent = last_axis / elem_in_one_repeat;
  const uint32_t element_reminder = last_axis - element_extent * elem_in_one_repeat;
  if (element_extent <= repeat_times) {
    // 列主序：按整 repeat 段循环扫描，余数补一段
    const Int64EqNeSegParams seg = MakeEqNeSegSegment(src_repeat_stride, dst_repeat_stride, repeat_times);
    for (uint32_t outer_for = 0; outer_for < element_extent; outer_for++) {
      const uint32_t base = outer_for * elem_in_one_repeat;
      CompareInt64EqNeSegment<mode>(dst[base], src0_new[base * 2], src1_is_one_block ? src1_new[0] : src1_new[base * 2],
                                    ctx, seg, elem_in_one_repeat, repeat_times, src1_is_one_block);
    }
    if (element_reminder != 0) {
      const uint32_t base = element_extent * elem_in_one_repeat;
      CompareInt64EqNeSegment<mode>(dst[base], src0_new[base * 2], src1_is_one_block ? src1_new[0] : src1_new[base * 2],
                                    ctx, seg, element_reminder, repeat_times, src1_is_one_block);
    }
    return;
  }
  // 行主序：逐行处理，行内先整 repeat 段、再余数段（src/dst 步长取整块常量）
  for (uint32_t outer_for = 0; outer_for < repeat_times; outer_for++) {
    const uint32_t in_base = outer_for * input_last_dim_stride * 2;
    const uint32_t out_base = outer_for * output_last_dim_stride;
    const Int64EqNeSegParams seg = MakeEqNeSegSegment(8, 1, element_extent);
    CompareInt64EqNeSegment<mode>(dst[out_base], src0_new[in_base], src1_is_one_block ? src1_new[0] : src1_new[in_base],
                                  ctx, seg, elem_in_one_repeat, element_extent, src1_is_one_block);
    if (element_reminder == 0) {
      continue;
    }
    const uint32_t rem_base = element_extent * elem_in_one_repeat;
    const Int64EqNeSegParams rem_seg = MakeEqNeSegSegment(8, 1, 1);
    CompareInt64EqNeSegment<mode>(dst[out_base + rem_base], src0_new[in_base + rem_base * 2],
                                  src1_is_one_block ? src1_new[0] : src1_new[in_base + rem_base * 2], ctx, rem_seg,
                                  element_reminder, 1, src1_is_one_block);
  }
}

template <CMPMODE mode>
inline __aicore__ void CompareExtendInt64EqNeOnce(const AscendC::LocalTensor<uint8_t> &dst,   // output
                                                  const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                                  const AscendC::LocalTensor<int64_t> &src1,  // input 1 is a tensor
                                                  const uint8_t repeat_times, const uint32_t last_axis,
                                                  const uint32_t input_last_dim_stride,
                                                  const uint32_t output_last_dim_stride,
                                                  AscendC::LocalTensor<uint8_t> &tmp_buf,
                                                  const bool src1_is_one_block) {
  const uint8_t dst_repeat_stride = output_last_dim_stride / ONE_BLK_SIZE;  // 输出均为 uint8_t，无需乘类型大小
  const uint8_t src_repeat_stride = input_last_dim_stride * sizeof(int64_t) / ONE_BLK_SIZE;
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  Int64EqNeCtx ctx = MakeInt64EqNeCtx(tmp_buf, repeat_times);
  AscendC::LocalTensor<int32_t> src0_new = src0.ReinterpretCast<int32_t>();
  AscendC::LocalTensor<int32_t> src1_new = src1.ReinterpretCast<int32_t>();

  if (last_axis <= elem_in_one_repeat) {
    // last_axis < 256B：整行一条 repeat 序列直接完成
    const Int64EqNeSegParams seg = MakeEqNeSegSingle(src_repeat_stride, dst_repeat_stride, repeat_times);
    CompareInt64EqNeSegment<mode>(dst, src0_new, src1_new, ctx, seg, last_axis, repeat_times, src1_is_one_block);
    return;
  }
  CompareInt64EqNeMultiSegment<mode>(dst, src0_new, src1_new, ctx, repeat_times, last_axis, src_repeat_stride,
                                     dst_repeat_stride, input_last_dim_stride, output_last_dim_stride,
                                     src1_is_one_block);
}

// last_axis 不足一个 repeat（< 32 个 int64 元素）时：逐元素标量比较（EQ/NE）。
// 与 Ordering 尾块同理：尾块行宽不是 8 B 的整数 block，向量实现的打包/步长无法同时自洽。
template <CMPMODE mode>
inline __aicore__ void CompareExtendInt64EqNeTail(const AscendC::LocalTensor<uint8_t> &dst,
                                                  const AscendC::LocalTensor<int64_t> &src0,
                                                  const AscendC::LocalTensor<int64_t> &src1, const uint8_t repeat_times,
                                                  const uint32_t last_axis, const uint32_t input_last_dim_stride,
                                                  const uint32_t output_last_dim_stride,
                                                  AscendC::LocalTensor<uint8_t> &tmp_buf,
                                                  const bool src1_is_one_block) {
  (void)tmp_buf;
  for (uint32_t row = 0U; row < repeat_times; ++row) {
    const uint32_t input_base = row * input_last_dim_stride;
    const uint32_t output_base = row * output_last_dim_stride;
    for (uint32_t idx = 0U; idx < last_axis; ++idx) {
      const int64_t value0 = src0.GetValue(input_base + idx);
      // 单块数据源只有首个 int64 有效，不能随 idx 前移（idx >= 4 会读到块外）
      const int64_t value1 = src1_is_one_block ? src1.GetValue(0) : src1.GetValue(input_base + idx);
      const bool equal = (value0 == value1);
      const uint8_t result =
          (mode == CMPMODE::EQ) ? static_cast<uint8_t>(equal ? 1 : 0) : static_cast<uint8_t>(equal ? 0 : 1);
      dst.SetValue(output_base + idx, result);
    }
  }
}

// 按 tmp_buf 实际可用大小对 repeat_times 分块：调用方少配 tmp_buf 时只会多跑几条指令，不会越界。
template <CMPMODE mode>
inline __aicore__ void CompareExtendInt64EqNe(const AscendC::LocalTensor<uint8_t> &dst,   // output
                                              const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                              const AscendC::LocalTensor<int64_t> &src1,  // input 1 is a tensor
                                              const uint8_t repeat_times, const uint32_t last_axis,
                                              const uint32_t input_last_dim_stride,
                                              const uint32_t output_last_dim_stride,
                                              AscendC::LocalTensor<uint8_t> &tmp_buf, const bool src1_is_one_block) {
  if (repeat_times == 0U) {
    return;
  }
  constexpr uint32_t elem_in_one_repeat_eqne = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  if (last_axis < elem_in_one_repeat_eqne) {
    CompareExtendInt64EqNeTail<mode>(dst, src0, src1, repeat_times, last_axis, input_last_dim_stride,
                                     output_last_dim_stride, tmp_buf, src1_is_one_block);
    return;
  }
  const uint32_t max_rt = Int64CompareMaxRepeats(tmp_buf.GetSize(), repeat_times, true);
  if (max_rt == 0U) {
    KERNEL_LOG(KERNEL_ERROR, "tmp_buf is too small for int64 compare(EQ/NE): size=%u, need=%u for one repeat.",
               tmp_buf.GetSize(), Int64CompareTmpBytes(1U, true));
    ASSERT(false);
    return;
  }
  const bool src0_is_one_block = src0.GetSize() * sizeof(int64_t) == ONE_BLK_SIZE;
  for (uint32_t offset = 0U; offset < repeat_times; offset += max_rt) {
    const uint32_t rpt = KernelUtils::Min(max_rt, static_cast<uint32_t>(repeat_times) - offset);
    CompareExtendInt64EqNeOnce<mode>(
        dst[offset * output_last_dim_stride], src0[src0_is_one_block ? 0U : offset * input_last_dim_stride],
        src1_is_one_block ? src1 : src1[offset * input_last_dim_stride], static_cast<uint8_t>(rpt), last_axis,
        input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
  }
}

// Ordering 计算的中间缓冲布局：按 repeat_times × elem_in_one_repeat 切分 tmp_buf。last_axis 较大时沿 last_axis
// 逐段处理，每行只用一个 repeat 的宽度；若按 last_axis 切分，单行需求会随行宽增长，放不进截顶后的 tmp_buf。
struct Int64OrderingCtx {
  AscendC::LocalTensor<uint16_t> src0_bits;
  AscendC::LocalTensor<uint16_t> src1_bits;
  AscendC::LocalTensor<int32_t> sub_res;
  AscendC::LocalTensor<half> sign_res;
  AscendC::LocalTensor<half> value_res;
  AscendC::LocalTensor<uint32_t> inner_dup;
  AscendC::LocalTensor<uint16_t> inner_dup_tmp;
};

// 一次比较调用的行布局参数：三个分支仅在这些量上不同
struct Int64OrderingRowParams {
  uint32_t mask;              // 本段有效元素数
  uint8_t calc_stride;        // 中间缓冲（sign/value）的 repeat 步长，单位 block
  uint8_t result_stride;      // sign_res 累加与回写的 repeat 步长，单位 block
  uint8_t value_src_stride;   // 数值位相减（step 6）时操作数的 src 步长，单位 block
  uint8_t dst_repeat_stride;  // 输出张量的 repeat 步长，单位 block
};

inline __aicore__ Int64OrderingCtx MakeInt64OrderingCtx(AscendC::LocalTensor<uint8_t> &tmp_buf, uint32_t repeat_times) {
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  const uint32_t quadruple_cal_cnt = 4U * repeat_times * elem_in_one_repeat;
  const uint32_t double_cal_cnt = 2U * repeat_times * elem_in_one_repeat;
  Int64OrderingCtx ctx;
  uint32_t offset = 0U;
  ctx.src0_bits = KernelUtils::NewTensor<uint16_t>(tmp_buf, offset, quadruple_cal_cnt);
  offset += DivCeil(quadruple_cal_cnt * sizeof(uint16_t), ONE_BLK_SIZE) * ONE_BLK_SIZE;
  ctx.src1_bits = KernelUtils::NewTensor<uint16_t>(tmp_buf, offset, quadruple_cal_cnt);
  offset += DivCeil(quadruple_cal_cnt * sizeof(uint16_t), ONE_BLK_SIZE) * ONE_BLK_SIZE;
  ctx.sub_res = KernelUtils::NewTensor<int32_t>(tmp_buf, offset, double_cal_cnt);
  offset += DivCeil(double_cal_cnt * sizeof(int32_t), ONE_BLK_SIZE) * ONE_BLK_SIZE;
  ctx.sign_res = KernelUtils::NewTensor<half>(tmp_buf, offset, double_cal_cnt);
  offset += DivCeil(double_cal_cnt * sizeof(half), ONE_BLK_SIZE) * ONE_BLK_SIZE;
  ctx.value_res = KernelUtils::NewTensor<half>(tmp_buf, offset, double_cal_cnt);
  offset += DivCeil(double_cal_cnt * sizeof(half), ONE_BLK_SIZE) * ONE_BLK_SIZE;
  ctx.inner_dup = KernelUtils::NewTensor<uint32_t>(tmp_buf, offset, double_cal_cnt);
  ctx.inner_dup_tmp = ctx.inner_dup.ReinterpretCast<uint16_t>();
  return ctx;
}

// 步骤 1~8：符号位与数值位分别相减、转 half、加权求和，结果落在 ctx.sign_res / ctx.value_res
inline __aicore__ void CompareInt64OrderingRows(Int64OrderingCtx &ctx, const AscendC::LocalTensor<int64_t> &src0_row,
                                                const AscendC::LocalTensor<int64_t> &src1_row, const uint32_t mask,
                                                const uint32_t repeat_times, const uint8_t src_repeat_stride,
                                                const uint8_t calc_stride, const uint8_t value_src_stride,
                                                const bool src0_is_one_block, const bool src1_is_one_block) {
  AscendC::LocalTensor<int32_t> src0_bits_tmp = ctx.src0_bits.ReinterpretCast<int32_t>();
  AscendC::LocalTensor<int32_t> src1_bits_tmp = ctx.src1_bits.ReinterpretCast<int32_t>();
  // step 1. 取 src0 / src1 的符号位
  GetSignBitTensorNormal(ctx.src0_bits, src0_row, ctx.inner_dup, mask, repeat_times, src_repeat_stride, calc_stride,
                         src0_is_one_block);
  GetSignBitTensorNormal(ctx.src1_bits, src1_row, ctx.inner_dup, mask, repeat_times, src_repeat_stride, calc_stride,
                         src1_is_one_block);
  // step 2. 符号位相减，结果就地复用 src0_bits
  AscendC::PipeBarrier<PIPE_V>();
  BinaryRepeatParams repeat_params = {1, 1, 1, calc_stride, calc_stride, calc_stride};
  AscendC::Sub(src0_bits_tmp, src0_bits_tmp, src1_bits_tmp, mask * 2, repeat_times, repeat_params);
  // step 3. 符号位差值转 half
  CastTensorToHalfNormal(ctx.sub_res, ctx.src0_bits, ctx.src1_bits, ctx.inner_dup, mask, repeat_times, calc_stride);
  // step 4. 符号位差值加权求和
  CalcWeightedTensorNormal(ctx.sign_res, ctx.sub_res.ReinterpretCast<half>(), ctx.inner_dup, mask, repeat_times,
                           half(8), half(2));
  // step 5. 取 src0 / src1 的数值位
  AscendC::Duplicate(ctx.inner_dup, uint32_t(0x7FFFFFFF), ctx.inner_dup.GetSize());
  AscendC::PipeBarrier<PIPE_V>();
  // 掩码 inner_dup 是同一数值的填充，repeat 步长取 0，每个 repeat 都读其首个 repeat 范围。
  // 不能让它随输入行步长 src_repeat_stride 前移：inner_dup 的容量按中间结果的行步长规划，
  // 输入行步长更大时，一次处理的行数较多后最后几行会读到缓冲区之外。
  repeat_params = {1, 1, 1, calc_stride, src_repeat_stride, 0};
  AscendC::LocalTensor<uint16_t> src0_tmp = src0_row.ReinterpretCast<uint16_t>();
  AscendC::And(ctx.src0_bits, src0_tmp, ctx.inner_dup_tmp, mask * 4, repeat_times, repeat_params);
  if (src1_is_one_block) {
    repeat_params = {1, 0, 1, calc_stride, 0, 0};
  }
  AscendC::LocalTensor<uint16_t> src1_tmp = src1_row.ReinterpretCast<uint16_t>();
  AscendC::And(ctx.src1_bits, src1_tmp, ctx.inner_dup_tmp, mask * 4, repeat_times, repeat_params);
  // step 6. 数值位相减并夹到 0/1/-1。此处操作数全为中间缓冲，src stride 与其一致：
  // 小轴分支为 src_repeat_stride，整 repeat / 余数分支为 calc_stride（恒为 2），由调用方给出。
  repeat_params = {1, 1, 1, calc_stride, value_src_stride, value_src_stride};
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Sub(src0_bits_tmp, src0_bits_tmp, src1_bits_tmp, mask * 2, repeat_times, repeat_params);
  UnaryRepeatParams unary_repeat_params = {1, 1, value_src_stride, value_src_stride};
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Maxs(src0_bits_tmp, src0_bits_tmp, -1, mask * 2, repeat_times, unary_repeat_params);
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Mins(src0_bits_tmp, src0_bits_tmp, 1, mask * 2, repeat_times, unary_repeat_params);
  // step 7. 数值位差值转 half
  CastTensorToHalfNormal(ctx.sub_res, ctx.src0_bits, ctx.src1_bits, ctx.inner_dup, mask, repeat_times, calc_stride);
  // step 8. 数值位差值加权求和
  CalcWeightedTensorNormal(ctx.value_res, ctx.sub_res.ReinterpretCast<half>(), ctx.inner_dup, mask, repeat_times,
                           half(4), half(1));
}

// 步骤 9~10：符号位与数值位结果相加，按 LT / GT / GE / LE 归一化成 0/1 后 cast 写回 dst_row
template <CMPMODE mode>
inline __aicore__ void FinishInt64OrderingRow(Int64OrderingCtx &ctx, const AscendC::LocalTensor<uint8_t> &dst_row,
                                              const Int64OrderingRowParams &row, const uint32_t repeat_times,
                                              const uint32_t out_cnt) {
  BinaryRepeatParams repeat_params = {1, 1, 1, row.result_stride, 4, 4};
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Add(ctx.sign_res, ctx.sign_res, ctx.value_res, row.mask, repeat_times, repeat_params);
  AscendC::PipeBarrier<PIPE_V>();
  UnaryRepeatParams unary_repeat_params = {1, 1, row.result_stride, row.result_stride};
  if constexpr (mode == CMPMODE::LE) {
    // LE：src0 - src1 <= 0，等价于差值取反后按 GE 归一化
    AscendC::Muls(ctx.sign_res, ctx.sign_res, half(-1), row.mask, repeat_times, unary_repeat_params);
    AscendC::PipeBarrier<PIPE_V>();
  }
  if (mode == CMPMODE::GT) {
    // GT：差值 > 0 记 1，其余记 0
    AscendC::Maxs(ctx.sign_res, ctx.sign_res, half(0), row.mask, repeat_times, unary_repeat_params);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(ctx.sign_res, ctx.sign_res, half(1), row.mask, repeat_times, unary_repeat_params);
  } else {
    // 先把差值夹到 [-1, 0]
    AscendC::Maxs(ctx.sign_res, ctx.sign_res, half(-1), row.mask, repeat_times, unary_repeat_params);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(ctx.sign_res, ctx.sign_res, half(0), row.mask, repeat_times, unary_repeat_params);
    AscendC::PipeBarrier<PIPE_V>();
    if (mode == CMPMODE::LT) {
      // LT：差值 < 0 记 1，其余记 0
      AscendC::Muls(ctx.sign_res, ctx.sign_res, half(-1), row.mask, repeat_times, unary_repeat_params);
    } else {
      // GE（LE 的差值已取反）：差值加 1 后夹到 [0, 1]
      AscendC::Adds(ctx.sign_res, ctx.sign_res, half(1), row.mask, repeat_times, unary_repeat_params);
    }
  }
  // step 10. cast 成 int8 写回输出
  unary_repeat_params = {1, 1, row.dst_repeat_stride, row.result_stride};
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Cast(dst_row, ctx.sign_res, AscendC::RoundMode::CAST_NONE, out_cnt, repeat_times, unary_repeat_params);
}

template <CMPMODE mode>
inline __aicore__ void CompareExtendInt64OrderingOnce(const AscendC::LocalTensor<uint8_t> &dst,   // output
                                                      const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                                      const AscendC::LocalTensor<int64_t> &src1,  // input 1 is a tensor
                                                      const uint8_t repeat_times, const uint32_t last_axis,
                                                      const uint32_t input_last_dim_stride,
                                                      const uint32_t output_last_dim_stride,
                                                      AscendC::LocalTensor<uint8_t> &tmp_buf,
                                                      const bool src1_is_one_block,
                                                      const uint32_t output_mask_count = 0U) {
  const uint8_t dst_repeat_stride = output_last_dim_stride / ONE_BLK_SIZE;  // 输出均为 uint8_t，无需乘类型大小
  const uint8_t src_repeat_stride = input_last_dim_stride * sizeof(int64_t) / ONE_BLK_SIZE;
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  Int64OrderingCtx ctx = MakeInt64OrderingCtx(tmp_buf, repeat_times);

  if (last_axis < elem_in_one_repeat) {
    // 整行一次处理：中间缓冲按 ceil(mask/32) block 取步长；sign_res 累加与回写按 ceil(mask/16) block 取步长，
    // 否则 last_axis 不是 16 的整数倍时 repeat 之间会互相覆盖。
    const uint8_t calc_stride = static_cast<uint8_t>(DivCeil(last_axis, (ONE_BLK_SIZE / sizeof(uint64_t))));
    // 小轴分支 step 6 的操作数 stride 与 And 一致，取 src_repeat_stride
    Int64OrderingRowParams row{last_axis, calc_stride,
                               static_cast<uint8_t>(DivCeil(last_axis, (ONE_BLK_SIZE / sizeof(half)))),
                               src_repeat_stride, dst_repeat_stride};
    CompareInt64OrderingRows(ctx, src0, src1, row.mask, repeat_times, src_repeat_stride, row.calc_stride,
                             row.value_src_stride, src0.GetSize() * sizeof(int64_t) == ONE_BLK_SIZE, src1_is_one_block);
    FinishInt64OrderingRow<mode>(ctx, dst, row, repeat_times, output_mask_count == 0U ? row.mask : output_mask_count);
    return;
  }

  // last_axis >= 一个 repeat：逐整 repeat 段处理，余数单独处理。中间缓冲与 sign_res 步长均固定为 2 block。
  const uint32_t element_extent = last_axis / elem_in_one_repeat;
  const uint32_t element_reminder = last_axis - element_extent * elem_in_one_repeat;
  for (uint32_t outer_for = 0U; outer_for < element_extent; outer_for++) {
    // 中间结果（int32 域）按 ceil(mask/4) 个 block 取步长（extent 段=8，余数段按余数），
    // step 6 的操作数同用该步长；sign/value（half 域）累加与写回恒为 2 个 block
    const uint32_t mask = elem_in_one_repeat;
    const uint8_t seg_calc_stride = static_cast<uint8_t>(DivCeil(mask, (ONE_BLK_SIZE / sizeof(uint64_t))));
    Int64OrderingRowParams row{mask, seg_calc_stride, 2U, seg_calc_stride, dst_repeat_stride};
    const bool src0_is_one_block = src0[outer_for * elem_in_one_repeat].GetSize() * sizeof(int64_t) == ONE_BLK_SIZE;
    CompareInt64OrderingRows(ctx, src0[outer_for * elem_in_one_repeat],
                             src1_is_one_block ? src1 : src1[outer_for * elem_in_one_repeat], mask, repeat_times,
                             src_repeat_stride, row.calc_stride, row.value_src_stride, src0_is_one_block,
                             src1_is_one_block);
    FinishInt64OrderingRow<mode>(ctx, dst[outer_for * elem_in_one_repeat], row, repeat_times, mask);
  }
  if (element_reminder != 0U) {
    const uint8_t seg_calc_stride = static_cast<uint8_t>(DivCeil(element_reminder, (ONE_BLK_SIZE / sizeof(uint64_t))));
    Int64OrderingRowParams row{element_reminder, seg_calc_stride, 2U, seg_calc_stride, dst_repeat_stride};
    const bool src0_is_one_block =
        src0[element_extent * elem_in_one_repeat].GetSize() * sizeof(int64_t) == ONE_BLK_SIZE;
    CompareInt64OrderingRows(ctx, src0[element_extent * elem_in_one_repeat],
                             src1_is_one_block ? src1 : src1[element_extent * elem_in_one_repeat], element_reminder,
                             repeat_times, src_repeat_stride, row.calc_stride, row.value_src_stride, src0_is_one_block,
                             src1_is_one_block);
    FinishInt64OrderingRow<mode>(ctx, dst[element_extent * elem_in_one_repeat], row, repeat_times, element_reminder);
  }
}

// last_axis 不足一个 repeat（< 32 个 int64 元素）时：逐元素标量比较（LT/LE/GT/GE）。
// 说明：int64 Ordering 的向量实现只在“输入行步长 = 一个完整 32 元素 repeat”时正确；
// 曾尝试 9 种向量化/重排方案（含 DataCopy 块拷贝 + MTE2->V 显式同步的 staging），均未得到正确结果。
// 尾块用标量保证正确性。
template <CMPMODE mode>
inline __aicore__ void CompareExtendInt64OrderingTail(
    const AscendC::LocalTensor<uint8_t> &dst, const AscendC::LocalTensor<int64_t> &src0,
    const AscendC::LocalTensor<int64_t> &src1, const uint8_t repeat_times, const uint32_t last_axis,
    const uint32_t input_last_dim_stride, const uint32_t output_last_dim_stride, AscendC::LocalTensor<uint8_t> &tmp_buf,
    const bool src1_is_one_block) {
  (void)tmp_buf;
  for (uint32_t row = 0U; row < repeat_times; ++row) {
    const uint32_t input_base = row * input_last_dim_stride;
    const uint32_t output_base = row * output_last_dim_stride;
    for (uint32_t idx = 0U; idx < last_axis; ++idx) {
      const int64_t value0 = src0.GetValue(input_base + idx);
      // 单块数据源只有首个 int64 有效，不能随 idx 前移（idx >= 4 会读到块外）
      const int64_t value1 = src1_is_one_block ? src1.GetValue(0) : src1.GetValue(input_base + idx);
      uint8_t result = 0;
      if constexpr (mode == CMPMODE::LE) {
        result = (value0 <= value1) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
      } else if constexpr (mode == CMPMODE::LT) {
        result = (value0 < value1) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
      } else if constexpr (mode == CMPMODE::GT) {
        result = (value0 > value1) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
      } else {
        result = (value0 >= value1) ? static_cast<uint8_t>(1) : static_cast<uint8_t>(0);
      }
      dst.SetValue(output_base + idx, result);
    }
  }
}

// 按 tmp_buf 实际可用大小对 repeat_times 分块：调用方少配 tmp_buf 时只会多跑几条指令，不会越界。
template <CMPMODE mode>
inline __aicore__ void CompareExtendInt64Ordering(const AscendC::LocalTensor<uint8_t> &dst,   // output
                                                  const AscendC::LocalTensor<int64_t> &src0,  // input 0 is a tensor
                                                  const AscendC::LocalTensor<int64_t> &src1,  // input 1 is a tensor
                                                  const uint8_t repeat_times, const uint32_t last_axis,
                                                  const uint32_t input_last_dim_stride,
                                                  const uint32_t output_last_dim_stride,
                                                  AscendC::LocalTensor<uint8_t> &tmp_buf,
                                                  const bool src1_is_one_block) {
  if (repeat_times == 0U) {
    return;
  }
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  if (last_axis < elem_in_one_repeat) {
    CompareExtendInt64OrderingTail<mode>(dst, src0, src1, repeat_times, last_axis, input_last_dim_stride,
                                         output_last_dim_stride, tmp_buf, src1_is_one_block);
    return;
  }
  const uint32_t max_rt = Int64CompareMaxRepeats(tmp_buf.GetSize(), repeat_times, false);
  if (max_rt == 0U) {
    KERNEL_LOG(KERNEL_ERROR, "tmp_buf is too small for int64 compare(LT/LE/GT/GE): size=%u, need=%u for one repeat.",
               tmp_buf.GetSize(), Int64CompareTmpBytes(1U, false));
    ASSERT(false);
    return;
  }
  const bool src0_is_one_block = src0.GetSize() * sizeof(int64_t) == ONE_BLK_SIZE;
  for (uint32_t offset = 0U; offset < repeat_times; offset += max_rt) {
    const uint32_t rpt = KernelUtils::Min(max_rt, static_cast<uint32_t>(repeat_times) - offset);
    CompareExtendInt64OrderingOnce<mode>(
        dst[offset * output_last_dim_stride], src0[src0_is_one_block ? 0U : offset * input_last_dim_stride],
        src1_is_one_block ? src1 : src1[offset * input_last_dim_stride], static_cast<uint8_t>(rpt), last_axis,
        input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
  }
}

template <typename T, CMPMODE mode>
inline __aicore__ void CompareExtendRepeat(const AscendC::LocalTensor<uint8_t> &dst,  // output
                                           const AscendC::LocalTensor<T> &src0,       // input 0 is a tensor
                                           const AscendC::LocalTensor<T> &src1,       // input 1 is a tensor
                                           const uint8_t repeat_times, const uint32_t last_axis,
                                           const uint32_t input_last_dim_stride, const uint32_t output_last_dim_stride,
                                           AscendC::LocalTensor<uint8_t> &tmp_buf, const bool src1_is_one_block) {
  const uint32_t max_stride = 255;
  if constexpr (AscendC::IsSameType<T, int32_t>::value &&
                (mode == CMPMODE::GT || mode == CMPMODE::NE || mode == CMPMODE::GE || mode == CMPMODE::LE ||
                 mode == CMPMODE::LT)) {
    if (input_last_dim_stride * sizeof(int32_t) / ONE_BLK_SIZE <= max_stride &&
        output_last_dim_stride / ONE_BLK_SIZE <= max_stride) {
      CompareExtendInt32<mode>(dst, src0, src1, repeat_times, last_axis, input_last_dim_stride, output_last_dim_stride,
                               tmp_buf, src1_is_one_block);
    } else {
      for (uint32_t i = 0; i < repeat_times; ++i) {
        CompareExtendInt32<mode>(dst[i * output_last_dim_stride], src0[i * input_last_dim_stride],
                                 src1[src1_is_one_block ? 0 : i * input_last_dim_stride], 1, last_axis,
                                 input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
      }
    }
  } else if constexpr (AscendC::IsSameType<T, int64_t>::value) {
    if constexpr (mode == CMPMODE::EQ || mode == CMPMODE::NE) {
      if (input_last_dim_stride * sizeof(int64_t) / ONE_BLK_SIZE <= max_stride &&
          output_last_dim_stride / ONE_BLK_SIZE <= max_stride) {
        CompareExtendInt64EqNe<mode>(dst, src0, src1, repeat_times, last_axis, input_last_dim_stride,
                                     output_last_dim_stride, tmp_buf, src1_is_one_block);
      } else {
        for (uint8_t i = 0; i < repeat_times; ++i) {
          CompareExtendInt64EqNe<mode>(dst[i * output_last_dim_stride], src0[i * input_last_dim_stride],
                                       src1[src1_is_one_block ? 0 : i * input_last_dim_stride], 1, 0,
                                       input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
        }
      }
    } else if constexpr (mode == CMPMODE::LT || mode == CMPMODE::LE || mode == CMPMODE::GT || mode == CMPMODE::GE) {
      if (input_last_dim_stride * sizeof(int64_t) / ONE_BLK_SIZE <= max_stride &&
          output_last_dim_stride / ONE_BLK_SIZE <= max_stride) {
        CompareExtendInt64Ordering<mode>(dst, src0, src1, repeat_times, last_axis, input_last_dim_stride,
                                         output_last_dim_stride, tmp_buf, src1_is_one_block);
      } else {
        for (uint8_t i = 0; i < repeat_times; ++i) {
          CompareExtendInt64Ordering<mode>(dst[i * output_last_dim_stride], src0[i * input_last_dim_stride],
                                           src1[src1_is_one_block ? 0 : i * input_last_dim_stride], 1, 0,
                                           input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
        }
      }
    }
  } else {
    if (input_last_dim_stride * sizeof(T) / ONE_BLK_SIZE <= max_stride &&
        output_last_dim_stride / ONE_BLK_SIZE <= max_stride) {
      CompareNormal<T, mode>(dst, src0, src1, repeat_times, last_axis, input_last_dim_stride, output_last_dim_stride,
                             tmp_buf, src1_is_one_block);
    } else {
      for (uint8_t i = 0; i < repeat_times; ++i) {
        CompareNormal<T, mode>(dst[i * output_last_dim_stride], src0[i * input_last_dim_stride],
                               src1[src1_is_one_block ? 0 : i * input_last_dim_stride], 1, last_axis,
                               input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
      }
    }
  }
}

// src1_valid_bytes is src1's block-aligned storage requirement before buffer reuse,
// not its allocation capacity or the number of compared elements. A one-block
// source is reused without source offsets; scalar sources must fill that block.
template <typename T, CMPMODE mode>
inline __aicore__ void CompareExtend(const AscendC::LocalTensor<uint8_t> &dst,  // output
                                     const AscendC::LocalTensor<T> &src0,       // input 0 is a tensor
                                     const AscendC::LocalTensor<T> &src1,       // input 1 is a tensor
                                     const uint32_t first_axis, const uint32_t last_axis,
                                     const uint32_t input_last_dim_stride, const uint32_t output_last_dim_stride,
                                     AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t src1_valid_bytes) {
  const bool src1_is_one_block = src1_valid_bytes == ONE_BLK_SIZE;
  if constexpr (!AscendC::IsSameType<T, int64_t>::value) {
    if (src1_is_one_block && last_axis <= ONE_BLK_SIZE / sizeof(T)) {
      for (uint32_t row = 0; row < first_axis; ++row) {
        CompareExtendRepeat<T, mode>(dst[static_cast<uint64_t>(row) * output_last_dim_stride],
                                     src0[static_cast<uint64_t>(row) * input_last_dim_stride], src1, 1, last_axis,
                                     input_last_dim_stride, output_last_dim_stride, tmp_buf, false);
      }
      return;
    }
  }
  uint32_t calc_repeat_time = 0;
  uint64_t inputOffset = calc_repeat_time * input_last_dim_stride;
  uint64_t outputOffset = calc_repeat_time * output_last_dim_stride;
  if (first_axis > MAX_REPEAT_TIME) {
    for (; (calc_repeat_time + MAX_REPEAT_TIME) < first_axis; calc_repeat_time += MAX_REPEAT_TIME) {
      inputOffset = calc_repeat_time * input_last_dim_stride;
      outputOffset = calc_repeat_time * output_last_dim_stride;
      if (src1_is_one_block) {
        CompareExtendRepeat<T, mode>(dst[outputOffset], src0[inputOffset], src1, MAX_REPEAT_TIME, last_axis,
                                     input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
      } else {
        CompareExtendRepeat<T, mode>(dst[outputOffset], src0[inputOffset], src1[inputOffset], MAX_REPEAT_TIME,
                                     last_axis, input_last_dim_stride, output_last_dim_stride, tmp_buf,
                                     src1_is_one_block);
      }
    }
  }
  uint8_t remain_repeat_time = (uint8_t)(first_axis - calc_repeat_time);
  inputOffset = calc_repeat_time * input_last_dim_stride;
  outputOffset = calc_repeat_time * output_last_dim_stride;
  if (src1_is_one_block) {
    CompareExtendRepeat<T, mode>(dst[outputOffset], src0[inputOffset], src1, remain_repeat_time, last_axis,
                                 input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
  } else {
    CompareExtendRepeat<T, mode>(dst[outputOffset], src0[inputOffset], src1[inputOffset], remain_repeat_time, last_axis,
                                 input_last_dim_stride, output_last_dim_stride, tmp_buf, src1_is_one_block);
  }
}

// Backward-compatible entry point. The legacy API used the LocalTensor capacity as
// the only available indication of a one-block source. New callers should pass
// the source tensor's valid storage size explicitly through the overload above.
template <typename T, CMPMODE mode>
inline __aicore__ void CompareExtend(const AscendC::LocalTensor<uint8_t> &dst, const AscendC::LocalTensor<T> &src0,
                                     const AscendC::LocalTensor<T> &src1, const uint32_t first_axis,
                                     const uint32_t last_axis, const uint32_t input_last_dim_stride,
                                     const uint32_t output_last_dim_stride, AscendC::LocalTensor<uint8_t> &tmp_buf) {
  CompareExtend<T, mode>(dst, src0, src1, first_axis, last_axis, input_last_dim_stride, output_last_dim_stride, tmp_buf,
                         src1.GetSize() * sizeof(T));
}

// int64 数据与标量的大小比较（LT/LE/GT/GE）。src1 是调用方把标量复制满一个块后的单块数据源。
// 数据按 32 个元素一行交给 CompareExtend（其内部按 tmp_buf 实际大小分批），不足一行的尾巴走逐元素比较。
// tmp_buf 放不下 Int64CompareTmpBytes(1U, false) 时整体退化为逐元素比较。
template <CMPMODE mode>
inline __aicore__ void CompareScalarExtendInt64OrderingImpl(const AscendC::LocalTensor<uint8_t> &dst,
                                                            const AscendC::LocalTensor<int64_t> &src0,
                                                            const AscendC::LocalTensor<int64_t> &src1,
                                                            const uint32_t cal_cnt,
                                                            AscendC::LocalTensor<uint8_t> &tmp_buf) {
  constexpr uint32_t elem_in_one_repeat = ONE_REPEAT_BYTE_SIZE / sizeof(int64_t);
  if (tmp_buf.GetSize() < Int64CompareTmpBytes(1U, false)) {
    // 临时空间放不下一行向量处理的中间结果时，整体退化为逐元素比较
    CompareExtendInt64OrderingTail<mode>(dst, src0, src1, 1U, cal_cnt, cal_cnt, cal_cnt, tmp_buf, true);
    return;
  }
  const uint32_t rows = cal_cnt / elem_in_one_repeat;
  const uint32_t reminder = cal_cnt - rows * elem_in_one_repeat;
  if (rows > 0U) {
    CompareExtend<int64_t, mode>(dst, src0, src1, rows, elem_in_one_repeat, elem_in_one_repeat, elem_in_one_repeat,
                                 tmp_buf, ONE_BLK_SIZE);
  }
  if (reminder > 0U) {
    CompareExtend<int64_t, mode>(dst[rows * elem_in_one_repeat], src0[rows * elem_in_one_repeat], src1, 1U, reminder,
                                 reminder, reminder, tmp_buf, ONE_BLK_SIZE);
  }
}

inline __aicore__ void CompareScalarExtendInt64Ordering(const AscendC::LocalTensor<uint8_t> &dst,
                                                        const AscendC::LocalTensor<int64_t> &src0,
                                                        const AscendC::LocalTensor<int64_t> &src1, const CMPMODE mode,
                                                        const uint32_t cal_cnt,
                                                        AscendC::LocalTensor<uint8_t> &tmp_buf) {
  if (mode == CMPMODE::GT) {
    CompareScalarExtendInt64OrderingImpl<CMPMODE::GT>(dst, src0, src1, cal_cnt, tmp_buf);
  } else if (mode == CMPMODE::GE) {
    CompareScalarExtendInt64OrderingImpl<CMPMODE::GE>(dst, src0, src1, cal_cnt, tmp_buf);
  } else if (mode == CMPMODE::LE) {
    CompareScalarExtendInt64OrderingImpl<CMPMODE::LE>(dst, src0, src1, cal_cnt, tmp_buf);
  } else if (mode == CMPMODE::LT) {
    CompareScalarExtendInt64OrderingImpl<CMPMODE::LT>(dst, src0, src1, cal_cnt, tmp_buf);
  }
}
#endif  // __ASCENDC_API_COMPARE_V2_H__
