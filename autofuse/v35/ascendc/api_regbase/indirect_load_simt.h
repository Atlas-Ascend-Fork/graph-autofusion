/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_V35_ASCENDC_API_REGBASE_INDIRECT_LOAD_SIMT_H_
#define AUTOFUSE_V35_ASCENDC_API_REGBASE_INDIRECT_LOAD_SIMT_H_

#include <type_traits>

// The SIMT runtime (async_invoke thread stacks and launch metadata) occupies the top of UB.
// Kernels containing this header must keep temporary UB buffers below that reserve, e.g. the
// ReduceInit maskBuf selected by this macro in reduce_init.h.
#ifndef AUTOFUSE_SIMT_RESERVED_UB_SIZE
#define AUTOFUSE_SIMT_RESERVED_UB_SIZE 40960  // 32 * 1024 + 8 * 1024
#endif

#if defined(ASCENDC_CPU_DEBUG) && !defined(AUTOFUSE_SIMT_CPU_API_COMPAT_DEFINED)
#define AUTOFUSE_SIMT_CPU_API_COMPAT_DEFINED
// asc-devkit 的 simt_api C 接口定义在 ASCENDC_CPU_DEBUG 下被关闭，ST/CPU UT 用旧 C++ 实现兼容回退。
__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint32_t asc_uintdiv(uint32_t dividend, uint32_t magic, uint32_t shift) {
  return AscendC::Simt::UintDiv(dividend, magic, shift);
}
__SIMT_DEVICE_FUNCTIONS_DECL__ inline uint64_t asc_uintdiv(uint64_t dividend, uint64_t magic, uint64_t shift) {
  return AscendC::Simt::UintDiv(dividend, magic, shift);
}
__aicore__ inline void asc_get_uintdiv_magic_and_shift(uint32_t *magic, uint32_t *shift, uint32_t divisor) {
  AscendC::GetUintDivMagicAndShift(*magic, *shift, divisor);
}
__aicore__ inline void asc_get_uintdiv_magic_and_shift(uint64_t *magic, uint64_t *shift, uint64_t divisor) {
  AscendC::GetUintDivMagicAndShift(*magic, *shift, divisor);
}
#endif

namespace AscendC {
enum class IndirectLoadSimtCase : uint8_t {
  kStaticPowerOfTwo = 0,
  kStaticInner = 1,
  kStructuredMagic = 2,
  kEmbedding = 3,
  kRecursive = 4,
  kStrided = 5,
};

template <IndirectLoadSimtCase Case, typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InnerSpan = 0U,
          uint64_t OutputAxisSpan = 0U, uint64_t InputAxisStride = 0U, uint64_t InputAxisSpan = 0U,
          uint64_t InputStrideMask = 0U, uint64_t IndexStrideMask = 0U>
struct IndirectLoadSimtCaseTag {
  static constexpr uint64_t kInnerSpan = InnerSpan;
  static constexpr uint64_t kOutputAxisSpan = OutputAxisSpan;
};

template <int32_t Rank>
struct IndirectLoadSimtShapeLayout {
  static constexpr int32_t kInputStrideBase = Rank;
  static constexpr int32_t kIndexStrideBase = kInputStrideBase + Rank;
  static constexpr int32_t kRecursiveShapeSize = kIndexStrideBase;
  static constexpr int32_t kStridedShapeSize = kIndexStrideBase + Rank;
};

struct IndirectLoadSimtStaticPowerOfTwoParams {};

template <typename OffsetT>
struct IndirectLoadSimtStaticInnerParams {
  OffsetT output_axis_span;
};

template <typename OffsetT>
struct IndirectLoadSimtStructuredMagicParams {
  OffsetT inner_span;
  OffsetT output_axis_span;
  OffsetT input_axis_stride;
  OffsetT input_axis_span;
};

template <typename OffsetT, int32_t Rank>
struct IndirectLoadSimtEmbeddingParams {
  OffsetT shape[IndirectLoadSimtShapeLayout<Rank>::kStridedShapeSize];
};

template <typename OffsetT, int32_t Rank>
struct IndirectLoadSimtRecursiveParams {
  OffsetT shape[IndirectLoadSimtShapeLayout<Rank>::kRecursiveShapeSize];
};

template <typename OffsetT, int32_t Rank>
struct IndirectLoadSimtStridedParams {
  OffsetT shape[IndirectLoadSimtShapeLayout<Rank>::kStridedShapeSize];
};

namespace Internal {
__aicore__ inline uint64_t IndirectLoadGetUintDivMagic(uint64_t dividend, uint64_t divisor) {
  uint64_t quotient = 0U;
  uint64_t remainder = dividend;
  constexpr uint64_t kHighestBit = 1ULL << 63U;
  for (uint32_t bit = 0U; bit < 64U; ++bit) {
    quotient <<= 1U;
    const bool borrow = (remainder & kHighestBit) != 0U;
    remainder <<= 1U;
    if (borrow) {
      remainder = ~uint64_t{0U} - divisor + 1U + remainder;
      quotient |= 1U;
    } else if (remainder >= divisor) {
      remainder -= divisor;
      quotient |= 1U;
    }
  }
  return quotient + 1U;
}

template <typename T>
__aicore__ inline void IndirectLoadGetUintDivMagicAndShift(T &magic, T &shift, T divisor) {
  static_assert(std::is_same<T, uint32_t>::value || std::is_same<T, uint64_t>::value,
                "IndirectLoad SIMT division only supports uint32_t and uint64_t.");
  uint32_t position = 0U;
  for (T value = divisor; value != 0U; value >>= 1U) {
    ++position;
  }
  shift = static_cast<T>((divisor & (divisor - 1U)) == 0U ? position - 1U : position);
  if constexpr (std::is_same<T, uint32_t>::value) {
    magic = static_cast<T>((1ULL << 32U) * ((1ULL << shift) - divisor) / divisor + 1U);
  } else {
    const uint64_t dividend = shift < 64U ? (1ULL << shift) - divisor : ~uint64_t{0U} - divisor + 1U;
    magic = static_cast<T>(IndirectLoadGetUintDivMagic(dividend, divisor));
  }
}

// [SIMT 32 位快速除法] AIV 上 32 位乘移序列显著短于 64 位；动态 64 位偏移域的
// 热点除法在「值 < 2^32 且 32 位 magic 套有效（除数 < 2^32，哨兵 0）」时走
// 32 位 UintDiv（同除数按 32 位公式独立预算的 magic/shift 对），否则回退
// 64 位 UintDiv。
template <typename T>
__simt_callee__ __aicore__ inline T IndirectLoadSimtFastDiv(T value, T magic32, T shift32, T magic, T shift) {
  if constexpr (sizeof(T) == 8U) {
    if (value < (static_cast<T>(1U) << 32U) && magic32 != 0U) {
      return static_cast<T>(
          asc_uintdiv(static_cast<uint32_t>(value), static_cast<uint32_t>(magic32), static_cast<uint32_t>(shift32)));
    }
  }
  return asc_uintdiv(value, magic, shift);
}

template <uint64_t Value>
inline __aicore__ constexpr uint32_t IndirectLoadLog2() {
  static_assert(Value > 0U && (Value & (Value - 1U)) == 0U, "IndirectLoad SIMT span must be a power of two.");
  uint32_t shift = 0U;
  uint64_t value = Value;
  while (value > 1U) {
    value >>= 1U;
    ++shift;
  }
  return shift;
}

// [负索引支持] 负索引回绕：仅一次加法（idx += dim），回绕后仍 < 0 或 >= dim 的输入沿用
// 既有越界契约。T 为索引的有符号类型（int32_t/int64_t）——OffsetT 是无符号的，转正必须
// 先于向 OffsetT 的转换，否则负值已回绕为大正数、判断失效。
template <typename T>
__simt_callee__ __aicore__ inline T IndirectLoadSimtNormalizeNegativeIndex(T index, T input_axis_size) {
  return index < 0 ? static_cast<T>(index + input_axis_size) : index;
}

// [负索引支持] MTE 路径索引解析：AicoreIndex 返回有符号索引类型，先在有符号域回绕再转
// 无符号 OffsetT（Embedding 家族 kEmbedding 恒真，回绕在乘 input_axis_stride 前）。
// NegativeSupport 为 false 时不访问 context.input_axis_size，Context 布局保持现状。
// 不能标 __simt_callee__：MTE 快路径全程普通 __aicore__ 上下文，bisheng 限制
// simt_callee 函数仅可被 simt_vf/simt_callee 函数调用，普通上下文调用会报
// "simt_callee function can only be called by simt_vf/simt_callee function"。
// 回绕算式在此内联（与 IndirectLoadSimtNormalizeNegativeIndex 逐字等价）：该 helper 的
// simt_vf kernel 调用方要求其保持 __simt_callee__ 标记，普通上下文不可复用。
template <bool NegativeSupport, typename OffsetT, typename FusedBody, typename ContextT>
__aicore__ inline OffsetT IndirectLoadSimtResolveMteIndex(OffsetT row, OffsetT index_stride, ContextT context) {
  const auto raw_index = FusedBody::AicoreIndex(row * index_stride, context);
  if constexpr (NegativeSupport) {
    // 仅一次加法（idx += dim），回绕后仍 < 0 或 >= dim 的输入沿用既有越界契约。
    const auto input_axis_size = static_cast<decltype(raw_index)>(context.input_axis_size);
    return static_cast<OffsetT>(raw_index < 0 ? static_cast<decltype(raw_index)>(raw_index + input_axis_size)
                                              : raw_index);
  }
  return static_cast<OffsetT>(raw_index);
}

template <typename OffsetT>
struct IndirectLoadSimtAddress {
  OffsetT index_offset;
  OffsetT input_base;
  // [SIMT 分解共享] gather 轴坐标与「轴前压平商」（output_index / inner_size），
  // 供 fused consumer 的坐标分解复用：broadcast 对齐视图的地址可差分表示
  // （inner 维 = output_index - axis_prefix * inner_size；axis 维直接取坐标），
  // 免去逐元素除法。axis 维与自身重合时（Axis == Rank - 1）axis_prefix 退化为
  // output_index 本身。
  OffsetT coord_axis;
  OffsetT axis_prefix;
};

template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> BuildInnerPowerOfTwoAddress(OffsetT output_index,
                                                                                               OffsetT outer) {
  const OffsetT inner = output_index & static_cast<OffsetT>(InnerSpan - 1U);
  return {output_index, outer * static_cast<OffsetT>(InputAxisSpan) + inner};
}

template <int32_t Dim, typename OffsetT, typename AddressPolicy>
struct IndirectLoadSimtAddressDecoder {
  __simt_callee__ __aicore__ inline static void Call(OffsetT linear_index, const AddressPolicy &policy,
                                                     IndirectLoadSimtAddress<OffsetT> &address) {
    const OffsetT quotient = asc_uintdiv(linear_index, policy.magic[Dim], policy.shift[Dim]);
    const OffsetT coordinate = linear_index - quotient * policy.shape[Dim];
    policy.template AddCoordinate<Dim>(coordinate, address);
    if constexpr (Dim == AddressPolicy::kAxis) {
      // [SIMT 分解共享] Axis 层：linear_index 即轴前压平商（i / inner_size），
      // coordinate 即 gather 轴坐标。
      address.coord_axis = coordinate;
      address.axis_prefix = linear_index;
    }
    if constexpr (Dim > 0) {
      IndirectLoadSimtAddressDecoder<Dim - 1, OffsetT, AddressPolicy>::Call(quotient, policy, address);
    }
  }
};
}  // namespace Internal

template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan>
struct IndirectLoadSimtStaticPowerOfTwoPolicy {
  using OffsetType = OffsetT;
  static constexpr IndirectLoadSimtCase kCase = IndirectLoadSimtCase::kStaticPowerOfTwo;
  static constexpr int32_t kAxis = 0;
  static constexpr bool kStructured = true;
  static constexpr bool kUsesInputAxis = true;
  static constexpr bool kEmbedding = false;

  __simt_callee__ __aicore__ inline Internal::IndirectLoadSimtAddress<OffsetT> GetAddress(OffsetT output_index) const {
    constexpr uint32_t output_axis_shift = Internal::IndirectLoadLog2<OutputAxisSpan>();
    const OffsetT outer = output_index >> output_axis_shift;
    return Internal::BuildInnerPowerOfTwoAddress<OffsetT, InnerSpan, InputAxisSpan>(output_index, outer);
  }

  static constexpr OffsetT input_axis_stride = static_cast<OffsetT>(InputAxisStride);
};

template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisStride, uint64_t InputAxisSpan>
struct IndirectLoadSimtStaticInnerPolicy {
  using OffsetType = OffsetT;
  static constexpr IndirectLoadSimtCase kCase = IndirectLoadSimtCase::kStaticInner;
  static constexpr int32_t kAxis = 0;
  static constexpr bool kStructured = true;
  static constexpr bool kUsesInputAxis = true;
  static constexpr bool kEmbedding = false;

  IndirectLoadSimtStaticInnerPolicy() = default;  // 仅供聚合初始化——默认状态无效
  __aicore__ explicit IndirectLoadSimtStaticInnerPolicy(OffsetT output_axis_span) {
    Internal::IndirectLoadGetUintDivMagicAndShift(output_axis_magic, output_axis_shift, output_axis_span);
  }

  __simt_callee__ __aicore__ inline Internal::IndirectLoadSimtAddress<OffsetT> GetAddress(OffsetT output_index) const {
    const OffsetT outer = asc_uintdiv(output_index, output_axis_magic, output_axis_shift);
    return Internal::BuildInnerPowerOfTwoAddress<OffsetT, InnerSpan, InputAxisSpan>(output_index, outer);
  }

  static constexpr OffsetT input_axis_stride = static_cast<OffsetT>(InputAxisStride);
  OffsetT output_axis_magic{0U};
  OffsetT output_axis_shift{0U};
};

template <typename OffsetT>
struct IndirectLoadSimtStructuredMagicPolicy {
  using OffsetType = OffsetT;
  static constexpr IndirectLoadSimtCase kCase = IndirectLoadSimtCase::kStructuredMagic;
  static constexpr int32_t kAxis = 0;
  static constexpr bool kStructured = true;
  static constexpr bool kUsesInputAxis = true;
  static constexpr bool kEmbedding = false;

  IndirectLoadSimtStructuredMagicPolicy() =
      default;  // 默认构造仅供聚合初始化——无效状态，必须被 MakePolicy 覆盖后 VF 侧才读
  __aicore__ explicit IndirectLoadSimtStructuredMagicPolicy(OffsetT inner_span_arg, OffsetT output_axis_span_arg,
                                                            OffsetT input_axis_stride_arg, OffsetT input_axis_span_arg)
      : inner_span(inner_span_arg), input_axis_stride(input_axis_stride_arg), input_axis_span(input_axis_span_arg) {
    Internal::IndirectLoadGetUintDivMagicAndShift(inner_magic, inner_shift, inner_span);
    Internal::IndirectLoadGetUintDivMagicAndShift(output_axis_magic, output_axis_shift, output_axis_span_arg);
  }

  __simt_callee__ __aicore__ inline Internal::IndirectLoadSimtAddress<OffsetT> GetAddress(OffsetT output_index) const {
    const OffsetT outer = asc_uintdiv(output_index, output_axis_magic, output_axis_shift);
    const OffsetT inner_quotient = asc_uintdiv(output_index, inner_magic, inner_shift);
    const OffsetT inner = output_index - inner_quotient * inner_span;
    return {output_index, outer * input_axis_span + inner};
  }

  OffsetT inner_span;
  OffsetT input_axis_stride;
  OffsetT input_axis_span;
  OffsetT inner_magic{0U};
  OffsetT inner_shift{0U};
  OffsetT output_axis_magic{0U};
  OffsetT output_axis_shift{0U};
};

// Embedding-like views use a zero-stride index payload.  Keep the canonical
// rank-2 path compact and use the same stride-aware decoder for higher ranks.
template <typename OffsetT, int32_t Rank = 2, int32_t Axis = 0, uint64_t InputStrideMask = 0U,
          uint64_t IndexStrideMask = 0U>
struct IndirectLoadSimtEmbeddingPolicy {
  using OffsetType = OffsetT;
  using ShapeLayout = IndirectLoadSimtShapeLayout<Rank>;
  static constexpr IndirectLoadSimtCase kCase = IndirectLoadSimtCase::kEmbedding;
  static constexpr int32_t kAxis = Axis;
  static constexpr int32_t kRank = Rank;
  static constexpr bool kStructured = true;
  static constexpr bool kUsesInputAxis = true;
  static constexpr bool kEmbedding = Rank == 2 && Axis == 0 && InputStrideMask == 0U && IndexStrideMask == 0U;

  IndirectLoadSimtEmbeddingPolicy() = default;  // 仅供聚合初始化
  template <typename... ShapeArgs>
  __aicore__ explicit IndirectLoadSimtEmbeddingPolicy(ShapeArgs... shape_args)
      : shape{static_cast<OffsetT>(shape_args)...} {
    static_assert(Rank > 0 && Axis >= 0 && Axis < Rank, "IndirectLoad SIMT embedding rank or axis is invalid.");
    static_assert(sizeof...(ShapeArgs) == static_cast<size_t>(ShapeLayout::kStridedShapeSize),
                  "IndirectLoad SIMT embedding shape is invalid.");
    if constexpr (Rank == 2 && Axis == 0 && InputStrideMask == 0U && IndexStrideMask == 0U) {
      Internal::IndirectLoadGetUintDivMagicAndShift(magic[1], shift[1], shape[1]);
    } else {
      for (int32_t dim = 0; dim < Rank; ++dim) {
        Internal::IndirectLoadGetUintDivMagicAndShift(magic[dim], shift[dim], shape[dim]);
      }
    }
    input_axis_stride = shape[ShapeLayout::kInputStrideBase + Axis];
  }

  __aicore__ explicit IndirectLoadSimtEmbeddingPolicy(const IndirectLoadSimtEmbeddingParams<OffsetT, Rank> &params)
      : shape{} {
    for (int32_t dim = 0; dim < ShapeLayout::kStridedShapeSize; ++dim) {
      shape[dim] = params.shape[dim];
    }
    if constexpr (Rank == 2 && Axis == 0 && InputStrideMask == 0U && IndexStrideMask == 0U) {
      Internal::IndirectLoadGetUintDivMagicAndShift(magic[1], shift[1], shape[1]);
    } else {
      for (int32_t dim = 0; dim < Rank; ++dim) {
        Internal::IndirectLoadGetUintDivMagicAndShift(magic[dim], shift[dim], shape[dim]);
      }
    }
    input_axis_stride = shape[ShapeLayout::kInputStrideBase + Axis];
  }

  __simt_callee__ __aicore__ inline Internal::IndirectLoadSimtAddress<OffsetT> GetAddress(OffsetT output_index) const {
    if constexpr (Rank == 2 && Axis == 0 && InputStrideMask == 0U && IndexStrideMask == 0U) {
      const OffsetT row = asc_uintdiv(output_index, magic[1], shift[1]);
      const OffsetT inner = output_index - row * shape[1];
      const Internal::IndirectLoadSimtAddress<OffsetT> address{
          row * shape[ShapeLayout::kIndexStrideBase], inner * shape[ShapeLayout::kInputStrideBase + 1], row, row};
      return address;
    } else {
      Internal::IndirectLoadSimtAddress<OffsetT> address{0U, 0U, 0U, 0U};
      Internal::IndirectLoadSimtAddressDecoder<Rank - 1, OffsetT, IndirectLoadSimtEmbeddingPolicy>::Call(
          output_index, *this, address);
      return address;
    }
  }

  template <int32_t Dim>
  __simt_callee__ __aicore__ inline void AddCoordinate(OffsetT coordinate,
                                                       Internal::IndirectLoadSimtAddress<OffsetT> &address) const {
    if constexpr ((IndexStrideMask & (1ULL << Dim)) != 0U) {
      address.index_offset += coordinate * shape[ShapeLayout::kIndexStrideBase + Dim];
    }
    if constexpr (Dim != Axis && (InputStrideMask & (1ULL << Dim)) != 0U) {
      address.input_base += coordinate * shape[ShapeLayout::kInputStrideBase + Dim];
    }
  }

  OffsetT shape[ShapeLayout::kStridedShapeSize];
  OffsetT magic[Rank];
  OffsetT shift[Rank];
  OffsetT input_axis_stride{0U};
};

template <typename OffsetT, int32_t Rank, int32_t Axis>
struct IndirectLoadSimtRecursivePolicy {
  using OffsetType = OffsetT;
  static constexpr IndirectLoadSimtCase kCase = IndirectLoadSimtCase::kRecursive;
  static constexpr int32_t kAxis = Axis;
  static constexpr int32_t kRank = Rank;
  using ShapeLayout = IndirectLoadSimtShapeLayout<Rank>;
  static constexpr bool kStructured = false;
  static constexpr bool kUsesInputAxis = true;
  static constexpr bool kEmbedding = false;

  IndirectLoadSimtRecursivePolicy() = default;  // 仅供聚合初始化
  template <typename... ShapeArgs>
  __aicore__ explicit IndirectLoadSimtRecursivePolicy(ShapeArgs... shape_args)
      : shape{static_cast<OffsetT>(shape_args)...} {
    static_assert(Rank > 0 && Axis >= 0 && Axis < Rank, "IndirectLoad SIMT rank or axis is invalid.");
    static_assert(sizeof...(ShapeArgs) == static_cast<size_t>(ShapeLayout::kRecursiveShapeSize),
                  "IndirectLoad SIMT shape is invalid.");
    for (int32_t dim = 0; dim < Rank; ++dim) {
      Internal::IndirectLoadGetUintDivMagicAndShift(magic[dim], shift[dim], shape[dim]);
    }
    input_axis_stride = shape[ShapeLayout::kInputStrideBase + Axis];
  }

  __aicore__ explicit IndirectLoadSimtRecursivePolicy(const IndirectLoadSimtRecursiveParams<OffsetT, Rank> &params)
      : shape{} {
    for (int32_t dim = 0; dim < ShapeLayout::kRecursiveShapeSize; ++dim) {
      shape[dim] = params.shape[dim];
    }
    for (int32_t dim = 0; dim < Rank; ++dim) {
      Internal::IndirectLoadGetUintDivMagicAndShift(magic[dim], shift[dim], shape[dim]);
    }
    input_axis_stride = shape[ShapeLayout::kInputStrideBase + Axis];
  }

  __simt_callee__ __aicore__ inline Internal::IndirectLoadSimtAddress<OffsetT> GetAddress(OffsetT output_index) const {
    Internal::IndirectLoadSimtAddress<OffsetT> address{output_index, 0U};
    Internal::IndirectLoadSimtAddressDecoder<Rank - 1, OffsetT, IndirectLoadSimtRecursivePolicy>::Call(output_index,
                                                                                                       *this, address);
    return address;
  }

  template <int32_t Dim>
  __simt_callee__ __aicore__ inline void AddCoordinate(OffsetT coordinate,
                                                       Internal::IndirectLoadSimtAddress<OffsetT> &address) const {
    if constexpr (Dim != Axis) {
      address.input_base += coordinate * shape[ShapeLayout::kInputStrideBase + Dim];
    }
  }

  OffsetT shape[ShapeLayout::kRecursiveShapeSize];
  OffsetT magic[Rank];
  OffsetT shift[Rank];
  OffsetT input_axis_stride{0U};
};

template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
struct IndirectLoadSimtStridedPolicy {
  using OffsetType = OffsetT;
  static constexpr IndirectLoadSimtCase kCase = IndirectLoadSimtCase::kStrided;
  using ShapeLayout = IndirectLoadSimtShapeLayout<Rank>;
  static constexpr int32_t kAxis = Axis;
  static constexpr int32_t kRank = Rank;
  static constexpr bool kStructured = false;
  static constexpr bool kUsesInputAxis = (InputStrideMask & (1ULL << Axis)) != 0U;
  static constexpr bool kEmbedding = false;

  IndirectLoadSimtStridedPolicy() = default;  // 仅供聚合初始化
  template <typename... ShapeArgs>
  __aicore__ explicit IndirectLoadSimtStridedPolicy(ShapeArgs... shape_args)
      : shape{static_cast<OffsetT>(shape_args)...} {
    static_assert(Rank > 0 && Axis >= 0 && Axis < Rank, "IndirectLoad SIMT rank or axis is invalid.");
    static_assert(sizeof...(ShapeArgs) == static_cast<size_t>(ShapeLayout::kStridedShapeSize),
                  "IndirectLoad SIMT shape is invalid.");
    for (int32_t dim = 0; dim < Rank; ++dim) {
      Internal::IndirectLoadGetUintDivMagicAndShift(magic[dim], shift[dim], shape[dim]);
      if constexpr (sizeof(OffsetT) == 8U) {
        if (shape[dim] < (static_cast<OffsetT>(1U) << 32U)) {
          uint32_t m32 = 0U;
          uint32_t s32 = 0U;
          Internal::IndirectLoadGetUintDivMagicAndShift(m32, s32, static_cast<uint32_t>(shape[dim]));
          magic32[dim] = m32;
          shift32[dim] = s32;
        } else {
          magic32[dim] = 0U;
          shift32[dim] = 0U;
        }
      } else {
        // 32 位实例化时 FastDiv 直接走本套 magic，32 位副套无需（避免移位 UB）。
        magic32[dim] = magic[dim];
        shift32[dim] = shift[dim];
      }
    }
    input_axis_stride = shape[ShapeLayout::kInputStrideBase + Axis];
  }

  __aicore__ explicit IndirectLoadSimtStridedPolicy(const IndirectLoadSimtStridedParams<OffsetT, Rank> &params)
      : shape{} {
    for (int32_t dim = 0; dim < ShapeLayout::kStridedShapeSize; ++dim) {
      shape[dim] = params.shape[dim];
    }
    for (int32_t dim = 0; dim < Rank; ++dim) {
      Internal::IndirectLoadGetUintDivMagicAndShift(magic[dim], shift[dim], shape[dim]);
      if constexpr (sizeof(OffsetT) == 8U) {
        if (shape[dim] < (static_cast<OffsetT>(1U) << 32U)) {
          uint32_t m32 = 0U;
          uint32_t s32 = 0U;
          Internal::IndirectLoadGetUintDivMagicAndShift(m32, s32, static_cast<uint32_t>(shape[dim]));
          magic32[dim] = m32;
          shift32[dim] = s32;
        } else {
          magic32[dim] = 0U;
          shift32[dim] = 0U;
        }
      } else {
        // 32 位实例化时 FastDiv 直接走本套 magic，32 位副套无需（避免移位 UB）。
        magic32[dim] = magic[dim];
        shift32[dim] = shift[dim];
      }
    }
    input_axis_stride = shape[ShapeLayout::kInputStrideBase + Axis];
  }

  __simt_callee__ __aicore__ inline Internal::IndirectLoadSimtAddress<OffsetT> GetAddress(OffsetT output_index) const {
    Internal::IndirectLoadSimtAddress<OffsetT> address{0U, 0U, 0U, 0U};
    // [SIMT 分解共享] Rank3/Axis1 特化放宽 IndexStrideMask 限制：dim0 位的
    // index stride 贡献按位补全，分解结构不变；填充共享坐标（gather 轴坐标与
    // 轴前压平商）供 fused consumer 免除逐元素除法。
    if constexpr (Rank == 3 && Axis == 1) {
      const OffsetT axis_and_inner =
          Internal::IndirectLoadSimtFastDiv(output_index, magic32[2], shift32[2], magic[2], shift[2]);
      const OffsetT inner = output_index - axis_and_inner * shape[2];
      const OffsetT outer =
          Internal::IndirectLoadSimtFastDiv(axis_and_inner, magic32[1], shift32[1], magic[1], shift[1]);
      const OffsetT axis = axis_and_inner - outer * shape[1];
      if constexpr ((InputStrideMask & 1U) != 0U) {
        address.input_base += outer * shape[ShapeLayout::kInputStrideBase];
      }
      if constexpr ((InputStrideMask & 4U) != 0U) {
        address.input_base += inner * shape[ShapeLayout::kInputStrideBase + 2];
      }
      if constexpr ((IndexStrideMask & 1U) != 0U) {
        address.index_offset += outer * shape[ShapeLayout::kIndexStrideBase];
      }
      if constexpr ((IndexStrideMask & 2U) != 0U) {
        address.index_offset += axis * shape[ShapeLayout::kIndexStrideBase + 1];
      }
      if constexpr ((IndexStrideMask & 4U) != 0U) {
        address.index_offset += inner * shape[ShapeLayout::kIndexStrideBase + 2];
      }
      address.coord_axis = axis;
      address.axis_prefix = axis_and_inner;
      return address;
    }
    if constexpr (Rank == 2 && Axis == 0) {
      const OffsetT row = Internal::IndirectLoadSimtFastDiv(output_index, magic32[1], shift32[1], magic[1], shift[1]);
      const OffsetT column = output_index - row * shape[1];
      if constexpr ((IndexStrideMask & 1U) != 0U) {
        address.index_offset += row * shape[ShapeLayout::kIndexStrideBase];
      }
      if constexpr ((IndexStrideMask & 2U) != 0U) {
        address.index_offset += column * shape[ShapeLayout::kIndexStrideBase + 1];
      }
      if constexpr ((InputStrideMask & 2U) != 0U) {
        address.input_base += column * shape[ShapeLayout::kInputStrideBase + 1];
      }
      address.coord_axis = row;
      address.axis_prefix = row;
      return address;
    }
    Internal::IndirectLoadSimtAddressDecoder<Rank - 1, OffsetT, IndirectLoadSimtStridedPolicy>::Call(output_index,
                                                                                                     *this, address);
    return address;
  }

  template <int32_t Dim>
  __simt_callee__ __aicore__ inline void AddCoordinate(OffsetT coordinate,
                                                       Internal::IndirectLoadSimtAddress<OffsetT> &address) const {
    if constexpr ((IndexStrideMask & (1ULL << Dim)) != 0U) {
      address.index_offset += coordinate * shape[ShapeLayout::kIndexStrideBase + Dim];
    }
    if constexpr (Dim != Axis && (InputStrideMask & (1ULL << Dim)) != 0U) {
      address.input_base += coordinate * shape[ShapeLayout::kInputStrideBase + Dim];
    }
  }

  OffsetT shape[ShapeLayout::kStridedShapeSize];
  OffsetT magic[Rank];
  OffsetT shift[Rank];
  // [SIMT 32 位快速除法] 与 magic/shift 同除数的 32 位套（除数 < 2^32 时有效，
  // 否则置 0 哨兵回退 64 位）。
  OffsetT magic32[Rank];
  OffsetT shift32[Rank];
  OffsetT input_axis_stride{0U};
};

namespace Internal {
// ===== [seq-V2] Policy UB 中转配套（多 gather 水平融合的 SIMT 栈预算治理）=====
// 背景：按值 FusedCtx 传入 VF 后逐线程物化 + 工作集降级会击穿每线程 SIMT 通用栈
// （默认 1152B；8 路动态 kStrided 实测帧 1304B，硬件 errcode 354 "VEC SIMT stack
// overflows"）。codegen 对超预算融合组改发射「policy 落 UB、ctx 携带 __ubuf__ 指针
// 字段」形态：VF 线程经共享地址按需裸读字段，帧不再驻留按值物化。编译器对 __ubuf__
// 指针仅放行裸字段读写（成员调用与跨地址空间指针转换均被禁止），故地址分解以自由
// 函数 + 显式 self 指针提供，逻辑与各 case 成员版逐行对齐——六个 case 全覆盖：
// kStaticPowerOfTwo（GetAddress 纯 constexpr，不读 self）/ kStaticInner / kStructuredMagic
// （自包含镜像）/ kEmbedding（R2/A0 特化 + 通用递归）/ kRecursive（纯通用递归）/
// kStrided（R3/A1、R2/A0 特化 + 通用递归）。
// self/policy 指针的 volatile 限定按融合组形态选择（codegen 按 SimtFusedNeedVolatilePolicy 的栈帧
// 阈值决定 FusedCtx 指针字段是否带 volatile）：带 volatile 时字段读不得被编译器提升出元素循环
// （被提升的逐成员常量以 spill 形式驻留每线程 SIMT 栈，11 成员最坏几何 512 线程档实测 1008B；
// 禁止提升后降到 304B，代价是每次迭代重读 UB）；不带时允许提升，小形态栈帧远低于预算且免去
// 重读。启动参数区（ctx 指针字段）上的 volatile 不起同样的作用（实测编译器照旧外提，帧反而
// 增大），ctx 指针字段带 volatile 只为与 UB 侧读类型一致。
// 每个入口按指针限定各有一份重载，转发到同一个按指针类型推导的实现（模板实参推导不能透过按
// 开关选限定符的别名模板）：字段读的 volatile 语义随实参指针的限定。

// [UB] 坐标贡献实现：与各 Policy::AddCoordinate 逐行对齐（kStrided/kEmbedding 带掩码，掩码取模板
// 实参；kRecursive 无掩码概念——input 掩码取全 1、index 掩码取 0），字段经 __ubuf__ 指针裸读。
template <int32_t Dim, uint64_t InputStrideMask, uint64_t IndexStrideMask, typename PolicyPtr, typename OffsetT>
__simt_callee__ __aicore__ inline void IndirectLoadSimtAddCoordinateUbImpl(PolicyPtr policy, OffsetT coordinate,
                                                                           IndirectLoadSimtAddress<OffsetT> &address) {
  using Policy = std::remove_cv_t<std::remove_pointer_t<PolicyPtr>>;
  using ShapeLayout = IndirectLoadSimtShapeLayout<Policy::kRank>;
  if constexpr ((IndexStrideMask & (1ULL << Dim)) != 0U) {
    address.index_offset += coordinate * policy->shape[ShapeLayout::kIndexStrideBase + Dim];
  }
  if constexpr (Dim != Policy::kAxis && (InputStrideMask & (1ULL << Dim)) != 0U) {
    address.input_base += coordinate * policy->shape[ShapeLayout::kInputStrideBase + Dim];
  }
}

// [UB] 坐标贡献——kStrided：与 IndirectLoadSimtStridedPolicy::AddCoordinate 逐行对齐。
template <int32_t Dim, typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline void IndirectLoadSimtAddCoordinateUb(
    volatile __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>
        *policy,
    OffsetT coordinate, IndirectLoadSimtAddress<OffsetT> &address) {
  IndirectLoadSimtAddCoordinateUbImpl<Dim, InputStrideMask, IndexStrideMask>(policy, coordinate, address);
}
template <int32_t Dim, typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline void IndirectLoadSimtAddCoordinateUb(
    __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *policy,
    OffsetT coordinate, IndirectLoadSimtAddress<OffsetT> &address) {
  IndirectLoadSimtAddCoordinateUbImpl<Dim, InputStrideMask, IndexStrideMask>(policy, coordinate, address);
}

// [UB] 坐标贡献——kEmbedding：与 IndirectLoadSimtEmbeddingPolicy::AddCoordinate 逐行对齐
// （掩码语义与 kStrided 同型，shape 布局同为 kStridedShapeSize）。
template <int32_t Dim, typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline void IndirectLoadSimtAddCoordinateUb(
    volatile __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>
        *policy,
    OffsetT coordinate, IndirectLoadSimtAddress<OffsetT> &address) {
  IndirectLoadSimtAddCoordinateUbImpl<Dim, InputStrideMask, IndexStrideMask>(policy, coordinate, address);
}
template <int32_t Dim, typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline void IndirectLoadSimtAddCoordinateUb(
    __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *policy,
    OffsetT coordinate, IndirectLoadSimtAddress<OffsetT> &address) {
  IndirectLoadSimtAddCoordinateUbImpl<Dim, InputStrideMask, IndexStrideMask>(policy, coordinate, address);
}

// [UB] 坐标贡献——kRecursive：与 IndirectLoadSimtRecursivePolicy::AddCoordinate 逐行对齐
// （无掩码：仅 input_base 贡献，Dim != Axis 恒判；shape 布局为 kRecursiveShapeSize，无
// index stride 区）。
template <int32_t Dim, typename OffsetT, int32_t Rank, int32_t Axis>
__simt_callee__ __aicore__ inline void IndirectLoadSimtAddCoordinateUb(
    volatile __ubuf__ const IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis> *policy, OffsetT coordinate,
    IndirectLoadSimtAddress<OffsetT> &address) {
  IndirectLoadSimtAddCoordinateUbImpl<Dim, ~uint64_t{0U}, 0U>(policy, coordinate, address);
}
template <int32_t Dim, typename OffsetT, int32_t Rank, int32_t Axis>
__simt_callee__ __aicore__ inline void IndirectLoadSimtAddCoordinateUb(
    __ubuf__ const IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis> *policy, OffsetT coordinate,
    IndirectLoadSimtAddress<OffsetT> &address) {
  IndirectLoadSimtAddCoordinateUbImpl<Dim, ~uint64_t{0U}, 0U>(policy, coordinate, address);
}

// [UB] 递归坐标分解：与 IndirectLoadSimtAddressDecoder 逐行对齐，按 Policy 类型泛化
// （kStrided/kEmbedding/kRecursive 共用同一递归骨架；AddCoordinateUb 按指针类型重载
// 分派，magic/shift/shape[Dim] 索引三 case 一致）。
template <int32_t Dim, typename OffsetT, typename Policy>
struct IndirectLoadSimtAddressDecoderUb {
  template <typename PolicyPtr>
  __simt_callee__ __aicore__ inline static void Call(OffsetT linear_index, PolicyPtr policy,
                                                     IndirectLoadSimtAddress<OffsetT> &address) {
    const OffsetT quotient = asc_uintdiv(linear_index, policy->magic[Dim], policy->shift[Dim]);
    const OffsetT coordinate = linear_index - quotient * policy->shape[Dim];
    IndirectLoadSimtAddCoordinateUb<Dim>(policy, coordinate, address);
    if constexpr (Dim == Policy::kAxis) {
      // [SIMT 分解共享] Axis 层：linear_index 即轴前压平商（i / inner_size），
      // coordinate 即 gather 轴坐标。
      address.coord_axis = coordinate;
      address.axis_prefix = linear_index;
    }
    if constexpr (Dim > 0) {
      IndirectLoadSimtAddressDecoderUb<Dim - 1, OffsetT, Policy>::Call(quotient, policy, address);
    }
  }
};

// [kStrided UB] R2/A0 特化：与 GetAddress 的 Rank2/Axis0 分支逐行对齐（magic32 快路径）。
template <typename OffsetT, uint64_t InputStrideMask, uint64_t IndexStrideMask, typename PolicyPtr>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressRank2Axis0UbImpl(
    PolicyPtr self, OffsetT output_index) {
  using ShapeLayout = IndirectLoadSimtShapeLayout<2>;
  IndirectLoadSimtAddress<OffsetT> address{0U, 0U, 0U, 0U};
  const OffsetT row =
      IndirectLoadSimtFastDiv(output_index, self->magic32[1], self->shift32[1], self->magic[1], self->shift[1]);
  const OffsetT column = output_index - row * self->shape[1];
  if constexpr ((IndexStrideMask & 1U) != 0U) {
    address.index_offset += row * self->shape[ShapeLayout::kIndexStrideBase];
  }
  if constexpr ((IndexStrideMask & 2U) != 0U) {
    address.index_offset += column * self->shape[ShapeLayout::kIndexStrideBase + 1];
  }
  if constexpr ((InputStrideMask & 2U) != 0U) {
    address.input_base += column * self->shape[ShapeLayout::kInputStrideBase + 1];
  }
  address.coord_axis = row;
  address.axis_prefix = row;
  return address;
}

// [kStrided UB] 地址分解实现：与 IndirectLoadSimtStridedPolicy::GetAddress 逐行对齐
// （Rank3/Axis1、Rank2/Axis0 特化 + 通用递归路径），字段经 __ubuf__ self 指针裸读；
// PolicyPtr 按实参推导，字段读的 volatile 语义随指针限定。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask,
          typename PolicyPtr>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressStridedUbImpl(
    PolicyPtr self, OffsetT output_index) {
  using Policy = std::remove_cv_t<std::remove_pointer_t<PolicyPtr>>;
  using ShapeLayout = IndirectLoadSimtShapeLayout<Rank>;
  IndirectLoadSimtAddress<OffsetT> address{0U, 0U, 0U, 0U};
  // [SIMT 分解共享] Rank3/Axis1 特化放宽 IndexStrideMask 限制：dim0 位的
  // index stride 贡献按位补全，分解结构不变；填充共享坐标（gather 轴坐标与
  // 轴前压平商）供 fused consumer 免除逐元素除法。
  if constexpr (Rank == 3 && Axis == 1) {
    const OffsetT axis_and_inner =
        IndirectLoadSimtFastDiv(output_index, self->magic32[2], self->shift32[2], self->magic[2], self->shift[2]);
    const OffsetT inner = output_index - axis_and_inner * self->shape[2];
    const OffsetT outer =
        IndirectLoadSimtFastDiv(axis_and_inner, self->magic32[1], self->shift32[1], self->magic[1], self->shift[1]);
    const OffsetT axis = axis_and_inner - outer * self->shape[1];
    if constexpr ((InputStrideMask & 1U) != 0U) {
      address.input_base += outer * self->shape[ShapeLayout::kInputStrideBase];
    }
    if constexpr ((InputStrideMask & 4U) != 0U) {
      address.input_base += inner * self->shape[ShapeLayout::kInputStrideBase + 2];
    }
    if constexpr ((IndexStrideMask & 1U) != 0U) {
      address.index_offset += outer * self->shape[ShapeLayout::kIndexStrideBase];
    }
    if constexpr ((IndexStrideMask & 2U) != 0U) {
      address.index_offset += axis * self->shape[ShapeLayout::kIndexStrideBase + 1];
    }
    if constexpr ((IndexStrideMask & 4U) != 0U) {
      address.index_offset += inner * self->shape[ShapeLayout::kIndexStrideBase + 2];
    }
    address.coord_axis = axis;
    address.axis_prefix = axis_and_inner;
    return address;
  }
  if constexpr (Rank == 2 && Axis == 0) {
    return IndirectLoadSimtGetAddressRank2Axis0UbImpl<OffsetT, InputStrideMask, IndexStrideMask>(self, output_index);
  }
  IndirectLoadSimtAddressDecoderUb<Rank - 1, OffsetT, Policy>::Call(output_index, self, address);
  return address;
}

// [kStrided UB] 入口重载对（指针限定二选一，转发到同一实现）。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    volatile __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    OffsetT output_index) {
  return IndirectLoadSimtGetAddressStridedUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                        output_index);
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    OffsetT output_index) {
  return IndirectLoadSimtGetAddressStridedUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                        output_index);
}

// [kStaticPowerOfTwo UB] 地址分解：与成员版逐行对齐——GetAddress 纯 constexpr
// （不读任何对象字段），self 仅为形态统一保留、不解引。
template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressStaticPowerOfTwoUbImpl(
    OffsetT output_index) {
  constexpr uint32_t output_axis_shift = IndirectLoadLog2<OutputAxisSpan>();
  const OffsetT outer = output_index >> output_axis_shift;
  return BuildInnerPowerOfTwoAddress<OffsetT, InnerSpan, InputAxisSpan>(output_index, outer);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    volatile __ubuf__ const IndirectLoadSimtStaticPowerOfTwoPolicy<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride,
                                                                   InputAxisSpan> *self,
    OffsetT output_index) {
  (void)self;
  return IndirectLoadSimtGetAddressStaticPowerOfTwoUbImpl<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride,
                                                          InputAxisSpan>(output_index);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    __ubuf__ const IndirectLoadSimtStaticPowerOfTwoPolicy<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride,
                                                          InputAxisSpan> *self,
    OffsetT output_index) {
  (void)self;
  return IndirectLoadSimtGetAddressStaticPowerOfTwoUbImpl<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride,
                                                          InputAxisSpan>(output_index);
}

// [kStaticInner UB] 地址分解：与成员版逐行对齐（仅读 output_axis_magic/shift 两字段）。
template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisStride, uint64_t InputAxisSpan, typename PolicyPtr>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressStaticInnerUbImpl(
    PolicyPtr self, OffsetT output_index) {
  const OffsetT outer = asc_uintdiv(output_index, self->output_axis_magic, self->output_axis_shift);
  return BuildInnerPowerOfTwoAddress<OffsetT, InnerSpan, InputAxisSpan>(output_index, outer);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisStride, uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    volatile __ubuf__ const IndirectLoadSimtStaticInnerPolicy<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan> *self,
    OffsetT output_index) {
  return IndirectLoadSimtGetAddressStaticInnerUbImpl<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan>(self,
                                                                                                         output_index);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisStride, uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    __ubuf__ const IndirectLoadSimtStaticInnerPolicy<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan> *self,
    OffsetT output_index) {
  return IndirectLoadSimtGetAddressStaticInnerUbImpl<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan>(self,
                                                                                                         output_index);
}

// [kStructuredMagic UB] 地址分解：与成员版逐行对齐（自包含双 FastDiv）。
template <typename OffsetT, typename PolicyPtr>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressStructuredMagicUbImpl(
    PolicyPtr self, OffsetT output_index) {
  const OffsetT outer = asc_uintdiv(output_index, self->output_axis_magic, self->output_axis_shift);
  const OffsetT inner_quotient = asc_uintdiv(output_index, self->inner_magic, self->inner_shift);
  const OffsetT inner = output_index - inner_quotient * self->inner_span;
  return IndirectLoadSimtAddress<OffsetT>{output_index, outer * self->input_axis_span + inner};
}
template <typename OffsetT>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    volatile __ubuf__ const IndirectLoadSimtStructuredMagicPolicy<OffsetT> *self, OffsetT output_index) {
  return IndirectLoadSimtGetAddressStructuredMagicUbImpl<OffsetT>(self, output_index);
}
template <typename OffsetT>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    __ubuf__ const IndirectLoadSimtStructuredMagicPolicy<OffsetT> *self, OffsetT output_index) {
  return IndirectLoadSimtGetAddressStructuredMagicUbImpl<OffsetT>(self, output_index);
}

// [kEmbedding UB] 地址分解：与成员版逐行对齐（R2/A0 纯 embedding 特化 + 通用递归）。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask,
          typename PolicyPtr>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressEmbeddingUbImpl(
    PolicyPtr self, OffsetT output_index) {
  using Policy = std::remove_cv_t<std::remove_pointer_t<PolicyPtr>>;
  using ShapeLayout = IndirectLoadSimtShapeLayout<Rank>;
  if constexpr (Rank == 2 && Axis == 0 && InputStrideMask == 0U && IndexStrideMask == 0U) {
    const OffsetT row = asc_uintdiv(output_index, self->magic[1], self->shift[1]);
    const OffsetT inner = output_index - row * self->shape[1];
    const IndirectLoadSimtAddress<OffsetT> address{row * self->shape[ShapeLayout::kIndexStrideBase],
                                                   inner * self->shape[ShapeLayout::kInputStrideBase + 1], row, row};
    return address;
  }
  IndirectLoadSimtAddress<OffsetT> address{0U, 0U, 0U, 0U};
  IndirectLoadSimtAddressDecoderUb<Rank - 1, OffsetT, Policy>::Call(output_index, self, address);
  return address;
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    volatile __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>
        *self,
    OffsetT output_index) {
  return IndirectLoadSimtGetAddressEmbeddingUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                          output_index);
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    OffsetT output_index) {
  return IndirectLoadSimtGetAddressEmbeddingUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                          output_index);
}

// [kRecursive UB] 地址分解：与成员版逐行对齐（index_offset 初值取 output_index，纯
// 通用递归路径）。
template <typename OffsetT, int32_t Rank, int32_t Axis, typename PolicyPtr>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressRecursiveUbImpl(
    PolicyPtr self, OffsetT output_index) {
  IndirectLoadSimtAddress<OffsetT> address{output_index, 0U};
  IndirectLoadSimtAddressDecoderUb<Rank - 1, OffsetT, IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis>>::Call(
      output_index, self, address);
  return address;
}
template <typename OffsetT, int32_t Rank, int32_t Axis>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    volatile __ubuf__ const IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis> *self, OffsetT output_index) {
  return IndirectLoadSimtGetAddressRecursiveUbImpl<OffsetT, Rank, Axis>(self, output_index);
}
template <typename OffsetT, int32_t Rank, int32_t Axis>
__simt_callee__ __aicore__ inline IndirectLoadSimtAddress<OffsetT> IndirectLoadSimtGetAddressUb(
    __ubuf__ const IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis> *self, OffsetT output_index) {
  return IndirectLoadSimtGetAddressRecursiveUbImpl<OffsetT, Rank, Axis>(self, output_index);
}

// [SIMT 分层共享] 三级地址分解：把 GetAddressUb 的整链拆成按视图依赖分层的自由函数，供 fused 发射按层
// 去重（六种地址策略全覆盖——流程与嵌套发射共用，各策略入口重载对各与自己的 GetAddressUb 同源）——
//   层1 坐标分解：只依赖 output 视图（dims + magic/shift——最贵的除法链；融合组内输出视图按构造对齐，
//       恒可跨成员共享）。递归族（kStrided / kEmbedding / kRecursive）产出 Rank 个坐标；structured 三档
//       （kStaticPowerOfTwo / kStaticInner / kStructuredMagic）只有外层商 / 内层余两个值
//   层2 坐标 -> index_offset：只依赖 index 视图，层键相同的成员共享一份字段与一次累加
//       （kRecursive 与 structured 三档的 index_offset 即 output_index——没有此层）
//   层3 坐标 -> input_base：只依赖 input 视图，逐全组一次（轴坐标不贡献——由 idx x
//       input_axis_stride 在成员侧补；structured 三档为 outer × input_axis_span + inner；kRecursive
//       无掩码，除轴维外全部贡献）
// 除法链与坐标贡献逐行对齐：kStrided 的 R3/A1、R2/A0 特化复刻其 magic32 快路径，kEmbedding 的 R2/A0
// 纯 embedding 特化复刻其单次 UintDiv，通用递归复刻 AddressDecoderUb 骨架；累加掩码语义与 AddCoordinateUb
// 一致。GetAddressUb 自身不动（单路 kernel 仍在用）。
template <int32_t Rank, typename OffsetT>
struct IndirectLoadSimtCoords {
  OffsetT c[Rank];
  OffsetT coord_axis;
  OffsetT axis_prefix;
};

// [分层共享·层1] 通用递归坐标分解（与 AddressDecoderUb 同骨架，只产出坐标不累加）。
template <int32_t Dim, typename OffsetT, int32_t Rank, int32_t Axis, typename Policy>
struct IndirectLoadSimtCoordsDecoderUb {
  template <typename PolicyPtr>
  __simt_callee__ __aicore__ inline static void Call(OffsetT linear_index, PolicyPtr policy,
                                                     IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
    const OffsetT quotient = asc_uintdiv(linear_index, policy->magic[Dim], policy->shift[Dim]);
    coords.c[Dim] = linear_index - quotient * policy->shape[Dim];
    if constexpr (Dim == Axis) {
      coords.coord_axis = coords.c[Dim];
      coords.axis_prefix = linear_index;
    }
    if constexpr (Dim > 0) {
      IndirectLoadSimtCoordsDecoderUb<Dim - 1, OffsetT, Rank, Axis, Policy>::Call(quotient, policy, coords);
    }
  }
};

// [分层共享·层2] 坐标 -> index_offset 累加（掩码语义与 AddCoordinateUb(kStrided) 一致：
// 仅 IndexStrideMask 位判定，轴坐标参与与否由掩码决定）。
template <int32_t Dim, typename OffsetT, int32_t Rank, uint64_t IndexStrideMask, typename Policy>
struct IndirectLoadSimtIndexOffsetAccUb {
  template <typename PolicyPtr>
  __simt_callee__ __aicore__ inline static void Call(const IndirectLoadSimtCoords<Rank, OffsetT> &coords,
                                                     PolicyPtr policy, OffsetT &index_offset) {
    using ShapeLayout = IndirectLoadSimtShapeLayout<Rank>;
    if constexpr ((IndexStrideMask & (1ULL << Dim)) != 0U) {
      index_offset += coords.c[Dim] * policy->shape[ShapeLayout::kIndexStrideBase + Dim];
    }
    if constexpr (Dim > 0) {
      IndirectLoadSimtIndexOffsetAccUb<Dim - 1, OffsetT, Rank, IndexStrideMask, Policy>::Call(coords, policy,
                                                                                              index_offset);
    }
  }
};

// [分层共享·层3] 坐标 -> input_base 累加（Dim != Axis 且 InputStrideMask 位——与
// AddCoordinateUb(kStrided) 一致；轴坐标由成员侧 idx x input_axis_stride 补）。
template <int32_t Dim, typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, typename Policy>
struct IndirectLoadSimtInputBaseAccUb {
  template <typename PolicyPtr>
  __simt_callee__ __aicore__ inline static void Call(const IndirectLoadSimtCoords<Rank, OffsetT> &coords,
                                                     PolicyPtr policy, OffsetT &input_base) {
    using ShapeLayout = IndirectLoadSimtShapeLayout<Rank>;
    if constexpr (Dim != Axis && (InputStrideMask & (1ULL << Dim)) != 0U) {
      input_base += coords.c[Dim] * policy->shape[ShapeLayout::kInputStrideBase + Dim];
    }
    if constexpr (Dim > 0) {
      IndirectLoadSimtInputBaseAccUb<Dim - 1, OffsetT, Rank, Axis, InputStrideMask, Policy>::Call(coords, policy,
                                                                                                  input_base);
    }
  }
};

// [分层共享·层1 入口] 坐标分解，三种递归族策略各与自己的 GetAddressUb 分解逐行对齐（坐标值数学等价）：
// kStrided 的 R3/A1、R2/A0 特化走 magic32 快路径；kEmbedding 的 R2/A0 纯 embedding 特化走单次 UintDiv；
// 其余（kStrided / kEmbedding 通用递归、kRecursive）走与 AddressDecoderUb 同骨架的通用递归。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask,
          typename PolicyPtr>
__simt_callee__ __aicore__ inline IndirectLoadSimtCoords<Rank, OffsetT> IndirectLoadSimtDecomposeCoordsUbImpl(
    PolicyPtr self, OffsetT output_index) {
  using Policy = std::remove_cv_t<std::remove_pointer_t<PolicyPtr>>;
  // 策略判定比常量不比类型：policy 指针带 __ubuf__ 地址空间限定，std::is_same 在设备编译下恒为 false。
  constexpr bool kFastDiv = Policy::kCase == IndirectLoadSimtCase::kStrided;
  IndirectLoadSimtCoords<Rank, OffsetT> coords{};
  if constexpr (kFastDiv && Rank == 3 && Axis == 1) {
    const OffsetT axis_and_inner =
        IndirectLoadSimtFastDiv(output_index, self->magic32[2], self->shift32[2], self->magic[2], self->shift[2]);
    const OffsetT inner = output_index - axis_and_inner * self->shape[2];
    const OffsetT outer =
        IndirectLoadSimtFastDiv(axis_and_inner, self->magic32[1], self->shift32[1], self->magic[1], self->shift[1]);
    const OffsetT axis = axis_and_inner - outer * self->shape[1];
    coords.c[0] = outer;
    coords.c[1] = axis;
    coords.c[2] = inner;
    coords.coord_axis = axis;
    coords.axis_prefix = axis_and_inner;
    return coords;
  }
  if constexpr (kFastDiv && Rank == 2 && Axis == 0) {
    const OffsetT row =
        IndirectLoadSimtFastDiv(output_index, self->magic32[1], self->shift32[1], self->magic[1], self->shift[1]);
    coords.c[0] = row;
    coords.c[1] = output_index - row * self->shape[1];
    coords.coord_axis = row;
    coords.axis_prefix = row;
    return coords;
  }
  if constexpr (Policy::kEmbedding && Rank == 2 && Axis == 0) {
    const OffsetT row = asc_uintdiv(output_index, self->magic[1], self->shift[1]);
    coords.c[0] = row;
    coords.c[1] = output_index - row * self->shape[1];
    coords.coord_axis = row;
    coords.axis_prefix = row;
    return coords;
  }
  IndirectLoadSimtCoordsDecoderUb<Rank - 1, OffsetT, Rank, Axis, Policy>::Call(output_index, self, coords);
  return coords;
}
// [分层共享·层1 入口] 重载对（指针限定二选一，转发到同一实现）。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline IndirectLoadSimtCoords<Rank, OffsetT> IndirectLoadSimtDecomposeCoordsUb(
    volatile __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    OffsetT output_index) {
  return IndirectLoadSimtDecomposeCoordsUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                      output_index);
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline IndirectLoadSimtCoords<Rank, OffsetT> IndirectLoadSimtDecomposeCoordsUb(
    __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    OffsetT output_index) {
  return IndirectLoadSimtDecomposeCoordsUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                      output_index);
}
// [分层共享·层1 入口] kEmbedding 重载对。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline IndirectLoadSimtCoords<Rank, OffsetT> IndirectLoadSimtDecomposeCoordsUb(
    volatile __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>
        *self,
    OffsetT output_index) {
  return IndirectLoadSimtDecomposeCoordsUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                      output_index);
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline IndirectLoadSimtCoords<Rank, OffsetT> IndirectLoadSimtDecomposeCoordsUb(
    __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    OffsetT output_index) {
  return IndirectLoadSimtDecomposeCoordsUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                      output_index);
}
// [分层共享·层1 入口] kRecursive 重载对（无步长掩码：坐标分解只读除数区）。
template <typename OffsetT, int32_t Rank, int32_t Axis>
__simt_callee__ __aicore__ inline IndirectLoadSimtCoords<Rank, OffsetT> IndirectLoadSimtDecomposeCoordsUb(
    volatile __ubuf__ const IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis> *self, OffsetT output_index) {
  return IndirectLoadSimtDecomposeCoordsUbImpl<OffsetT, Rank, Axis, ~uint64_t{0U}, 0U>(self, output_index);
}
template <typename OffsetT, int32_t Rank, int32_t Axis>
__simt_callee__ __aicore__ inline IndirectLoadSimtCoords<Rank, OffsetT> IndirectLoadSimtDecomposeCoordsUb(
    __ubuf__ const IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis> *self, OffsetT output_index) {
  return IndirectLoadSimtDecomposeCoordsUbImpl<OffsetT, Rank, Axis, ~uint64_t{0U}, 0U>(self, output_index);
}

// [分层共享·层2 入口] kStrided index_offset。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask,
          typename PolicyPtr>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtIndexOffsetFromCoordsUbImpl(
    PolicyPtr self, const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  using Policy = std::remove_cv_t<std::remove_pointer_t<PolicyPtr>>;
  OffsetT index_offset = 0U;
  IndirectLoadSimtIndexOffsetAccUb<Rank - 1, OffsetT, Rank, IndexStrideMask, Policy>::Call(coords, self, index_offset);
  return index_offset;
}
// [分层共享·有效掩码] kEmbedding 的 R2/A0 纯 embedding 特化（kEmbedding）在 GetAddressUb 里不按掩码走，
// 但它的两个乘加式恰为通用累加式取 input 掩码 0b10、index 掩码 0b01——分层入口按这两组掩码转发。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
constexpr uint64_t kSimtStagedEmbeddingInputMask =
    IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>::kEmbedding
        ? 2ULL
        : InputStrideMask;
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
constexpr uint64_t kSimtStagedEmbeddingIndexMask =
    IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>::kEmbedding
        ? 1ULL
        : IndexStrideMask;
// [分层共享·层2 入口] 重载对（指针限定二选一，转发到同一实现）。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtIndexOffsetFromCoordsUb(
    volatile __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtIndexOffsetFromCoordsUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                            coords);
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtIndexOffsetFromCoordsUb(
    __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtIndexOffsetFromCoordsUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self,
                                                                                                            coords);
}
// [分层共享·层2 入口] kEmbedding 重载对（有效掩码见 kSimtStagedEmbeddingIndexMask）。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtIndexOffsetFromCoordsUb(
    volatile __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>
        *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtIndexOffsetFromCoordsUbImpl<
      OffsetT, Rank, Axis, InputStrideMask,
      kSimtStagedEmbeddingIndexMask<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>>(self, coords);
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtIndexOffsetFromCoordsUb(
    __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtIndexOffsetFromCoordsUbImpl<
      OffsetT, Rank, Axis, InputStrideMask,
      kSimtStagedEmbeddingIndexMask<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>>(self, coords);
}

// [分层共享·层3 入口] kStrided input_base。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask,
          typename PolicyPtr>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromCoordsUbImpl(
    PolicyPtr self, const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  using Policy = std::remove_cv_t<std::remove_pointer_t<PolicyPtr>>;
  OffsetT input_base = 0U;
  IndirectLoadSimtInputBaseAccUb<Rank - 1, OffsetT, Rank, Axis, InputStrideMask, Policy>::Call(coords, self,
                                                                                               input_base);
  return input_base;
}
// [分层共享·层3 入口] 重载对（指针限定二选一，转发到同一实现）。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromCoordsUb(
    volatile __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromCoordsUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self, coords);
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromCoordsUb(
    __ubuf__ const IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromCoordsUbImpl<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>(self, coords);
}
// [分层共享·层3 入口] kEmbedding 重载对（有效掩码见 kSimtStagedEmbeddingInputMask）。
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromCoordsUb(
    volatile __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>
        *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromCoordsUbImpl<
      OffsetT, Rank, Axis, kSimtStagedEmbeddingInputMask<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>,
      IndexStrideMask>(self, coords);
}
template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InputStrideMask, uint64_t IndexStrideMask>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromCoordsUb(
    __ubuf__ const IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask> *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromCoordsUbImpl<
      OffsetT, Rank, Axis, kSimtStagedEmbeddingInputMask<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>,
      IndexStrideMask>(self, coords);
}
// [分层共享·层3 入口] kRecursive 重载对（无掩码概念：除轴维外全部贡献）。
template <typename OffsetT, int32_t Rank, int32_t Axis>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromCoordsUb(
    volatile __ubuf__ const IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis> *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromCoordsUbImpl<OffsetT, Rank, Axis, ~uint64_t{0U}, 0U>(self, coords);
}
template <typename OffsetT, int32_t Rank, int32_t Axis>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromCoordsUb(
    __ubuf__ const IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis> *self,
    const IndirectLoadSimtCoords<Rank, OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromCoordsUbImpl<OffsetT, Rank, Axis, ~uint64_t{0U}, 0U>(self, coords);
}

// [分层共享·structured 三档] 外层商 / 内层余两次除法只依赖 output 视图，同档成员共享一次（层1）；
// input_base = outer × input_axis_span + inner 逐全组一次（层3）；index_offset 即 output_index，没有层2。
template <typename OffsetT>
struct IndirectLoadSimtOuterInner {
  OffsetT outer;
  OffsetT inner;
};

// [分层共享·structured 层1] 与三档成员版 GetAddress 的分解逐行对齐：全 2 的幂走移位，内层 2 的幂走一次
// UintDiv + 掩码，魔数档两次 UintDiv。
template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan, typename PolicyPtr>
__simt_callee__ __aicore__ inline IndirectLoadSimtOuterInner<OffsetT> IndirectLoadSimtDecomposeOuterInnerUbImpl(
    PolicyPtr self, OffsetT output_index) {
  using Policy = std::remove_cv_t<std::remove_pointer_t<PolicyPtr>>;
  if constexpr (Policy::kCase == IndirectLoadSimtCase::kStaticPowerOfTwo) {
    (void)self;
    return {output_index >> IndirectLoadLog2<OutputAxisSpan>(), output_index & static_cast<OffsetT>(InnerSpan - 1U)};
  } else if constexpr (Policy::kCase == IndirectLoadSimtCase::kStaticInner) {
    return {asc_uintdiv(output_index, self->output_axis_magic, self->output_axis_shift),
            output_index & static_cast<OffsetT>(InnerSpan - 1U)};
  } else {
    const OffsetT outer = asc_uintdiv(output_index, self->output_axis_magic, self->output_axis_shift);
    const OffsetT inner_quotient = asc_uintdiv(output_index, self->inner_magic, self->inner_shift);
    return {outer, output_index - inner_quotient * self->inner_span};
  }
}

// [分层共享·structured 层3] input_base：魔数档读 input_axis_span 字段，静态两档为编译期常量。
template <typename OffsetT, uint64_t InputAxisSpan, typename PolicyPtr>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromOuterInnerUbImpl(
    PolicyPtr self, const IndirectLoadSimtOuterInner<OffsetT> &coords) {
  using Policy = std::remove_cv_t<std::remove_pointer_t<PolicyPtr>>;
  if constexpr (Policy::kCase == IndirectLoadSimtCase::kStructuredMagic) {
    return coords.outer * self->input_axis_span + coords.inner;
  } else {
    (void)self;
    return coords.outer * static_cast<OffsetT>(InputAxisSpan) + coords.inner;
  }
}

// [分层共享·structured 入口] 三档各一对重载（指针限定二选一，转发到同一实现）。
template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtOuterInner<OffsetT> IndirectLoadSimtDecomposeOuterInnerUb(
    volatile __ubuf__ const IndirectLoadSimtStaticPowerOfTwoPolicy<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride,
                                                                   InputAxisSpan> *self,
    OffsetT output_index) {
  return IndirectLoadSimtDecomposeOuterInnerUbImpl<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride, InputAxisSpan>(
      self, output_index);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtOuterInner<OffsetT> IndirectLoadSimtDecomposeOuterInnerUb(
    __ubuf__ const IndirectLoadSimtStaticPowerOfTwoPolicy<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride,
                                                          InputAxisSpan> *self,
    OffsetT output_index) {
  return IndirectLoadSimtDecomposeOuterInnerUbImpl<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride, InputAxisSpan>(
      self, output_index);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromOuterInnerUb(
    volatile __ubuf__ const IndirectLoadSimtStaticPowerOfTwoPolicy<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride,
                                                                   InputAxisSpan> *self,
    const IndirectLoadSimtOuterInner<OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromOuterInnerUbImpl<OffsetT, InputAxisSpan>(self, coords);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t OutputAxisSpan, uint64_t InputAxisStride,
          uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromOuterInnerUb(
    __ubuf__ const IndirectLoadSimtStaticPowerOfTwoPolicy<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride,
                                                          InputAxisSpan> *self,
    const IndirectLoadSimtOuterInner<OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromOuterInnerUbImpl<OffsetT, InputAxisSpan>(self, coords);
}

template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisStride, uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtOuterInner<OffsetT> IndirectLoadSimtDecomposeOuterInnerUb(
    volatile __ubuf__ const IndirectLoadSimtStaticInnerPolicy<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan> *self,
    OffsetT output_index) {
  return IndirectLoadSimtDecomposeOuterInnerUbImpl<OffsetT, InnerSpan, 1U, InputAxisStride, InputAxisSpan>(
      self, output_index);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisStride, uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline IndirectLoadSimtOuterInner<OffsetT> IndirectLoadSimtDecomposeOuterInnerUb(
    __ubuf__ const IndirectLoadSimtStaticInnerPolicy<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan> *self,
    OffsetT output_index) {
  return IndirectLoadSimtDecomposeOuterInnerUbImpl<OffsetT, InnerSpan, 1U, InputAxisStride, InputAxisSpan>(
      self, output_index);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisStride, uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromOuterInnerUb(
    volatile __ubuf__ const IndirectLoadSimtStaticInnerPolicy<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan> *self,
    const IndirectLoadSimtOuterInner<OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromOuterInnerUbImpl<OffsetT, InputAxisSpan>(self, coords);
}
template <typename OffsetT, uint64_t InnerSpan, uint64_t InputAxisStride, uint64_t InputAxisSpan>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromOuterInnerUb(
    __ubuf__ const IndirectLoadSimtStaticInnerPolicy<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan> *self,
    const IndirectLoadSimtOuterInner<OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromOuterInnerUbImpl<OffsetT, InputAxisSpan>(self, coords);
}

template <typename OffsetT>
__simt_callee__ __aicore__ inline IndirectLoadSimtOuterInner<OffsetT> IndirectLoadSimtDecomposeOuterInnerUb(
    volatile __ubuf__ const IndirectLoadSimtStructuredMagicPolicy<OffsetT> *self, OffsetT output_index) {
  return IndirectLoadSimtDecomposeOuterInnerUbImpl<OffsetT, 1U, 1U, 0U, 0U>(self, output_index);
}
template <typename OffsetT>
__simt_callee__ __aicore__ inline IndirectLoadSimtOuterInner<OffsetT> IndirectLoadSimtDecomposeOuterInnerUb(
    __ubuf__ const IndirectLoadSimtStructuredMagicPolicy<OffsetT> *self, OffsetT output_index) {
  return IndirectLoadSimtDecomposeOuterInnerUbImpl<OffsetT, 1U, 1U, 0U, 0U>(self, output_index);
}
template <typename OffsetT>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromOuterInnerUb(
    volatile __ubuf__ const IndirectLoadSimtStructuredMagicPolicy<OffsetT> *self,
    const IndirectLoadSimtOuterInner<OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromOuterInnerUbImpl<OffsetT, 0U>(self, coords);
}
template <typename OffsetT>
__simt_callee__ __aicore__ inline OffsetT IndirectLoadSimtInputBaseFromOuterInnerUb(
    __ubuf__ const IndirectLoadSimtStructuredMagicPolicy<OffsetT> *self,
    const IndirectLoadSimtOuterInner<OffsetT> &coords) {
  return IndirectLoadSimtInputBaseFromOuterInnerUbImpl<OffsetT, 0U>(self, coords);
}

// [UB 中转] Policy 整体落 UB：u32 粒度裸写 + 尾字节补齐（结构体整体赋值与成员调用在
// __ubuf__ 指针上均被编译器禁止）。src 为向量侧局部对象（通用空间），每 tile 一次；dst
// 为 codegen 发射的函数内 __ubuf__ 静态数组（u64 定容、8B 对齐），全 block 共享地址、
// VF 侧只读。u32 而非 u64 粒度：src 局部对象仅保证自然对齐（u32 变体 OffsetT=uint32_t
// 时结构体对齐为 4），u64 视图读存在错位访问风险；u32 粒度在两种位宽下均天然对齐。
// 尾字节路径仅空结构体类 policy（kStaticPowerOfTwo sizeof=1，无字段可存，读写各 1 字节
// 形式化经过）；四个 OffsetT 字段族 case 的 sizeof 均为 4 的倍数，尾循环编译期裁剪。
// [S→V 可见性契约] 写（本函数，向量侧标量通路）与读（VF 线程，GetAddressUb/裸字段）
// 跨 S/V 通路，未加显式 SetFlag/WaitFlag<HardEvent::S_V>：SASS 实测 async_invoke 降级
// 对每次 VF 发射固定伴随 DSB（发射前置序列 DSB→地址计算→VF_SIMT，3/3 发射点命中），
// 按值路径的传参中转区（scalar 写 UB→VF 线程读）同机制生产验证；本函数的写与传参写
// 同处发射调用前的程序序位置，同被 DSB 覆盖。若未来出现「进入 UB 中转的融合组静默
// 精度错值」优先复查此处（半落盘 policy → magic/shift 与 shape 失配 → 坐标分解错值）。
template <typename PolicyT>
__aicore__ inline void IndirectLoadSimtStorePolicyUb(__ubuf__ PolicyT *dst, const PolicyT &src) {
  __ubuf__ uint32_t *dst_words = (__ubuf__ uint32_t *)dst;
  const uint32_t *src_words = (const uint32_t *)&src;
  constexpr uint32_t kWordCount = sizeof(PolicyT) / sizeof(uint32_t);
  constexpr uint32_t kTailBytes = sizeof(PolicyT) % sizeof(uint32_t);
  for (uint32_t i = 0U; i < kWordCount; ++i) {
    dst_words[i] = src_words[i];
  }
  if constexpr (kTailBytes != 0U) {
    __ubuf__ uint8_t *dst_bytes = (__ubuf__ uint8_t *)(dst_words + kWordCount);
    const uint8_t *src_bytes = (const uint8_t *)(src_words + kWordCount);
    for (uint32_t i = 0U; i < kTailBytes; ++i) {
      dst_bytes[i] = src_bytes[i];
    }
  }
}

template <typename...>
using IndirectLoadVoidT = void;

template <typename Context, typename = void>
struct IndirectLoadSimtNeedCheckBound {
  static constexpr bool kValue = false;
};

template <typename Context>
struct IndirectLoadSimtNeedCheckBound<Context, IndirectLoadVoidT<decltype(Context::kNeedCheckBound)>> {
  static constexpr bool kValue = Context::kNeedCheckBound;
};

// 在地址转换前按原始下标检查。即便断言桩返回，调用方也必须跳过该次访问。
template <bool NegativeSupport = true>
__simt_callee__ __aicore__ inline bool IndirectLoadSimtCheckBound(int64_t index, uint64_t axis_size) {
  const int64_t size = static_cast<int64_t>(axis_size);
  if (size <= 0 || index < (NegativeSupport ? -size : 0) || index >= size) {
#if defined(ascendc_assert)
    ascendc_assert(false, "[AutoFuse] Gather index out of bounds: index=%lld, axis_size=%lld\n",
                   static_cast<long long>(index), static_cast<long long>(axis_size));
#endif
    return false;
  }
  return true;
}

template <bool NegativeSupport, bool UsesInputAxis, typename Index, typename Context, typename OffsetT>
__simt_callee__ __aicore__ inline bool IndirectLoadSimtResolveIndex(Index index, const Context &context,
                                                                    OffsetT &offset) {
  if constexpr (IndirectLoadSimtNeedCheckBound<Context>::kValue) {
    if (!IndirectLoadSimtCheckBound<NegativeSupport>(index, context.input_axis_size)) {
      return false;
    }
    if constexpr (NegativeSupport && UsesInputAxis) {
      offset = static_cast<OffsetT>(IndirectLoadSimtNormalizeNegativeIndex(
          static_cast<int64_t>(index), static_cast<int64_t>(context.input_axis_size)));
    } else {
      offset = static_cast<OffsetT>(index);
    }
  } else if constexpr (NegativeSupport && UsesInputAxis) {
    offset = static_cast<OffsetT>(
        IndirectLoadSimtNormalizeNegativeIndex(index, static_cast<Index>(context.input_axis_size)));
  } else {
    offset = static_cast<OffsetT>(index);
  }
  return true;
}

template <typename FusedBody, typename = void>
struct IndirectLoadHasAicoreIndex {
  static constexpr bool kValue = false;
};

template <typename FusedBody>
struct IndirectLoadHasAicoreIndex<FusedBody, IndirectLoadVoidT<decltype(FusedBody::kSupportsAicoreIndex)>> {
  static constexpr bool kValue = FusedBody::kSupportsAicoreIndex;
};

template <typename FusedBody, typename = void>
struct IndirectLoadHasIdentityOutput {
  static constexpr bool kValue = false;
};

template <typename FusedBody>
struct IndirectLoadHasIdentityOutput<FusedBody, IndirectLoadVoidT<decltype(FusedBody::kSimtOutputIdentity)>> {
  static constexpr bool kValue = FusedBody::kSimtOutputIdentity;
};

template <typename CaseTag>
struct IndirectLoadSimtCaseSelector;

template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InnerSpan, uint64_t OutputAxisSpan,
          uint64_t InputAxisStride, uint64_t InputAxisSpan, uint64_t InputStrideMask, uint64_t IndexStrideMask>
struct IndirectLoadSimtCaseSelector<
    IndirectLoadSimtCaseTag<IndirectLoadSimtCase::kStaticPowerOfTwo, OffsetT, Rank, Axis, InnerSpan, OutputAxisSpan,
                            InputAxisStride, InputAxisSpan, InputStrideMask, IndexStrideMask>> {
  using OffsetType = OffsetT;
  using Params = IndirectLoadSimtStaticPowerOfTwoParams;
  using Policy =
      IndirectLoadSimtStaticPowerOfTwoPolicy<OffsetT, InnerSpan, OutputAxisSpan, InputAxisStride, InputAxisSpan>;

  __aicore__ inline static Policy MakePolicy(const Params &) {
    return {};
  }
};

template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InnerSpan, uint64_t OutputAxisSpan,
          uint64_t InputAxisStride, uint64_t InputAxisSpan, uint64_t InputStrideMask, uint64_t IndexStrideMask>
struct IndirectLoadSimtCaseSelector<
    IndirectLoadSimtCaseTag<IndirectLoadSimtCase::kStaticInner, OffsetT, Rank, Axis, InnerSpan, OutputAxisSpan,
                            InputAxisStride, InputAxisSpan, InputStrideMask, IndexStrideMask>> {
  using OffsetType = OffsetT;
  using Params = IndirectLoadSimtStaticInnerParams<OffsetT>;
  using Policy = IndirectLoadSimtStaticInnerPolicy<OffsetT, InnerSpan, InputAxisStride, InputAxisSpan>;

  __aicore__ inline static Policy MakePolicy(const Params &params) {
    return Policy{params.output_axis_span};
  }
};

template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InnerSpan, uint64_t OutputAxisSpan,
          uint64_t InputAxisStride, uint64_t InputAxisSpan, uint64_t InputStrideMask, uint64_t IndexStrideMask>
struct IndirectLoadSimtCaseSelector<
    IndirectLoadSimtCaseTag<IndirectLoadSimtCase::kStructuredMagic, OffsetT, Rank, Axis, InnerSpan, OutputAxisSpan,
                            InputAxisStride, InputAxisSpan, InputStrideMask, IndexStrideMask>> {
  using OffsetType = OffsetT;
  using Params = IndirectLoadSimtStructuredMagicParams<OffsetT>;
  using Policy = IndirectLoadSimtStructuredMagicPolicy<OffsetT>;

  __aicore__ inline static Policy MakePolicy(const Params &params) {
    return Policy{params.inner_span, params.output_axis_span, params.input_axis_stride, params.input_axis_span};
  }
};

template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InnerSpan, uint64_t OutputAxisSpan,
          uint64_t InputAxisStride, uint64_t InputAxisSpan, uint64_t InputStrideMask, uint64_t IndexStrideMask>
struct IndirectLoadSimtCaseSelector<
    IndirectLoadSimtCaseTag<IndirectLoadSimtCase::kEmbedding, OffsetT, Rank, Axis, InnerSpan, OutputAxisSpan,
                            InputAxisStride, InputAxisSpan, InputStrideMask, IndexStrideMask>> {
  using OffsetType = OffsetT;
  using Params = IndirectLoadSimtEmbeddingParams<OffsetT, Rank>;
  using Policy = IndirectLoadSimtEmbeddingPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>;

  __aicore__ inline static Policy MakePolicy(const Params &params) {
    return Policy{params};
  }
};

template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InnerSpan, uint64_t OutputAxisSpan,
          uint64_t InputAxisStride, uint64_t InputAxisSpan, uint64_t InputStrideMask, uint64_t IndexStrideMask>
struct IndirectLoadSimtCaseSelector<
    IndirectLoadSimtCaseTag<IndirectLoadSimtCase::kRecursive, OffsetT, Rank, Axis, InnerSpan, OutputAxisSpan,
                            InputAxisStride, InputAxisSpan, InputStrideMask, IndexStrideMask>> {
  using OffsetType = OffsetT;
  using Params = IndirectLoadSimtRecursiveParams<OffsetT, Rank>;
  using Policy = IndirectLoadSimtRecursivePolicy<OffsetT, Rank, Axis>;

  __aicore__ inline static Policy MakePolicy(const Params &params) {
    return Policy{params};
  }
};

template <typename OffsetT, int32_t Rank, int32_t Axis, uint64_t InnerSpan, uint64_t OutputAxisSpan,
          uint64_t InputAxisStride, uint64_t InputAxisSpan, uint64_t InputStrideMask, uint64_t IndexStrideMask>
struct IndirectLoadSimtCaseSelector<
    IndirectLoadSimtCaseTag<IndirectLoadSimtCase::kStrided, OffsetT, Rank, Axis, InnerSpan, OutputAxisSpan,
                            InputAxisStride, InputAxisSpan, InputStrideMask, IndexStrideMask>> {
  using OffsetType = OffsetT;
  using Params = IndirectLoadSimtStridedParams<OffsetT, Rank>;
  using Policy = IndirectLoadSimtStridedPolicy<OffsetT, Rank, Axis, InputStrideMask, IndexStrideMask>;

  __aicore__ inline static Policy MakePolicy(const Params &params) {
    return Policy{params};
  }
};

template <uint32_t ThreadNum, typename X, typename FusedBody, typename Context, typename AddressPolicy,
          bool NegativeSupport = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(ThreadNum) inline void IndirectLoadSimtKernel(
    __gm__ X *x, typename FusedBody::OutputTargets targets, Context context, uint32_t actual_size,
    typename AddressPolicy::OffsetType output_offset, AddressPolicy address_policy) {
  using OffsetT = typename AddressPolicy::OffsetType;
  for (uint32_t i = threadIdx.x; i < actual_size; i += blockDim.x) {
    const OffsetT output_index = output_offset + static_cast<OffsetT>(i);
    const auto address = address_policy.GetAddress(output_index);
    // 零 stride 也要检查逻辑下标；关闭检查时保留原来的有符号回绕路径。
    const auto raw_index = FusedBody::Index(output_index, address.index_offset, context);
    OffsetT indirect_index;
    if (!Internal::IndirectLoadSimtResolveIndex<NegativeSupport, AddressPolicy::kUsesInputAxis>(raw_index, context,
                                                                                                indirect_index)) {
      continue;
    }
    OffsetT input_offset = address.input_base;
    if constexpr (AddressPolicy::kUsesInputAxis) {
      input_offset += indirect_index * address_policy.input_axis_stride;
    }
    const X value = x[input_offset];
    // [SIMT 分解共享] bisheng -x asc 的 SIMT 通道限制 __simt_callee__ 签名不能
    // 引用 Internal 命名空间的类模板，Policy 分解结果（gather 轴坐标与轴前压
    // 平商）以标量透传，fused consumer 的坐标分解免逐元素除法（不可差分的维
    // 仍回退除法）。
    const typename FusedBody::OutputPack outputs =
        FusedBody::Outputs(value, output_index, address.index_offset, address.coord_axis, address.axis_prefix, context);
    FusedBody::Store(targets, output_index, static_cast<OffsetT>(i), context, outputs);
  }
}

template <uint32_t ThreadNum, typename X, typename FusedBody, typename Context, typename AddressPolicy,
          bool NegativeSupport = false>
__aicore__ inline void LaunchIndirectLoadSimt(__gm__ X *x, typename FusedBody::OutputTargets targets, Context context,
                                              uint32_t actual_size, typename AddressPolicy::OffsetType output_offset,
                                              AddressPolicy address_policy) {
  asc_vf_call<IndirectLoadSimtKernel<ThreadNum, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
      dim3(ThreadNum), x, targets, context, actual_size, output_offset, address_policy);
}

// Embedding rows share one index across the payload dimension.  Load that
// index once per warp so boundary fragments do not fall back to one index load
// for every payload element when a flattened tile cuts through a row.
template <uint32_t ThreadNum, typename X, typename FusedBody, typename Context, typename AddressPolicy,
          bool NegativeSupport = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(ThreadNum) inline void IndirectLoadSimtEmbeddingKernel(
    __gm__ X *x, typename FusedBody::OutputTargets targets, Context context, uint32_t actual_size,
    typename AddressPolicy::OffsetType output_offset, AddressPolicy address_policy) {
  using OffsetT = typename AddressPolicy::OffsetType;
  const OffsetT inner_size = address_policy.shape[1];
  const OffsetT index_stride = address_policy.shape[4];
  const OffsetT input_axis_stride = address_policy.input_axis_stride;
  const OffsetT payload_stride = address_policy.shape[3];
  const OffsetT output_end = output_offset + static_cast<OffsetT>(actual_size);
  const OffsetT first_row = output_offset / inner_size;
  const OffsetT last_row = (output_end - 1U) / inner_size;
  const uint32_t warp_id = static_cast<uint32_t>(threadIdx.x) / static_cast<uint32_t>(warpSize);
  const uint32_t lane_id = static_cast<uint32_t>(threadIdx.x) % static_cast<uint32_t>(warpSize);
  const uint32_t warp_count =
      (static_cast<uint32_t>(blockDim.x) + static_cast<uint32_t>(warpSize) - 1U) / static_cast<uint32_t>(warpSize);
  for (OffsetT row = first_row + static_cast<OffsetT>(warp_id); row <= last_row;
       row += static_cast<OffsetT>(warp_count)) {
    const OffsetT row_begin = row * inner_size;
    const OffsetT begin = output_offset > row_begin ? output_offset : row_begin;
    const OffsetT row_end = row_begin + inner_size;
    const OffsetT end = output_end < row_end ? output_end : row_end;
    const OffsetT index_offset = row * index_stride;
    OffsetT indirect_index = 0U;
    if (lane_id == 0U) {
      // [负索引支持] Index() 返回有符号索引类型：先回绕再转无符号 OffsetT（Embedding
      // Policy 的 kUsesInputAxis 恒真，无需重复判定），回绕发生在乘 input_axis_stride 前。
      const auto raw_index = FusedBody::Index(row_begin, index_offset, context);
      if constexpr (NegativeSupport) {
        indirect_index = static_cast<OffsetT>(Internal::IndirectLoadSimtNormalizeNegativeIndex(
            raw_index, static_cast<decltype(raw_index)>(context.input_axis_size)));
      } else {
        indirect_index = static_cast<OffsetT>(raw_index);
      }
    }
    indirect_index = asc_shfl(indirect_index, 0);
    const OffsetT input_row = indirect_index * input_axis_stride;
    OffsetT output_index = begin + static_cast<OffsetT>(lane_id);
    OffsetT input_offset = input_row + (output_index - row_begin) * payload_stride;
    for (; output_index < end; output_index += static_cast<OffsetT>(warpSize),
                               input_offset += static_cast<OffsetT>(warpSize) * payload_stride) {
      const X value = x[input_offset];
      // [SIMT 分解共享] 标量透传与 Rank2/Axis0 特化同语义：coord_axis = row，
      // axis_prefix = row * inner_size（行首压平前缀）。
      const typename FusedBody::OutputPack outputs =
          FusedBody::Outputs(value, output_index, index_offset, row, row_begin, context);
      FusedBody::Store(targets, output_index, output_index - output_offset, context, outputs);
    }
  }
}

// 根据选embedding行，选择择合适的线程数
template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport = false>
__aicore__ inline void LaunchIndirectLoadSimtEmbeddingByRows(__gm__ X *x, typename FusedBody::OutputTargets targets,
                                                             Context context, uint32_t row_count,
                                                             typename AddressPolicy::OffsetType output_offset,
                                                             AddressPolicy address_policy) {
  const uint32_t actual_size = row_count * static_cast<uint32_t>(address_policy.shape[1]);
  if (row_count <= 1U) {
    asc_vf_call<IndirectLoadSimtEmbeddingKernel<32U, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
        dim3(32U), x, targets, context, actual_size, output_offset, address_policy);
  } else if (row_count <= 2U) {
    asc_vf_call<IndirectLoadSimtEmbeddingKernel<64U, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
        dim3(64U), x, targets, context, actual_size, output_offset, address_policy);
  } else if (row_count <= 4U) {
    asc_vf_call<IndirectLoadSimtEmbeddingKernel<128U, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
        dim3(128U), x, targets, context, actual_size, output_offset, address_policy);
  } else if (row_count <= 8U) {
    asc_vf_call<IndirectLoadSimtEmbeddingKernel<256U, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
        dim3(256U), x, targets, context, actual_size, output_offset, address_policy);
  } else if (row_count <= 16U) {
    asc_vf_call<IndirectLoadSimtEmbeddingKernel<512U, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
        dim3(512U), x, targets, context, actual_size, output_offset, address_policy);
  } else {
    asc_vf_call<IndirectLoadSimtEmbeddingKernel<1024U, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
        dim3(1024U), x, targets, context, actual_size, output_offset, address_policy);
  }
}

// 处理 embedding 输出中的“残片”——不是完整一行的数据
template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport = false>
__aicore__ inline void LaunchIndirectLoadSimtEmbeddingFragment(__gm__ X *x, typename FusedBody::OutputTargets targets,
                                                               Context context, uint32_t actual_size,
                                                               typename AddressPolicy::OffsetType output_offset,
                                                               AddressPolicy address_policy) {
  asc_vf_call<IndirectLoadSimtEmbeddingKernel<32U, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
      dim3(32U), x, targets, context, actual_size, output_offset, address_policy);
}

template <typename AddressPolicy>
inline __aicore__ constexpr bool IndirectLoadUse2048Threads() {
  return sizeof(typename AddressPolicy::OffsetType) == sizeof(uint32_t);
}

// [codecheck 门禁] MTE 事件等待三连（FetchEventID/SetFlag/WaitFlag）收敛为独立 helper：
// Event 为编译期模板实参，逐行等价于原处内联三行，事件同步语义不变。
// 不能标 __simt_callee__：GetTPipePtr/FetchEventID 被 bisheng 限定为仅普通 __aicore__
// 上下文可调，simt_callee 函数调用会报 "simt_callee function can only call simt_callee
// function"；与重构前内联于普通 __aicore__ Try* 函数的已上板形态保持一致。
template <HardEvent Event>
__aicore__ inline void IndirectLoadSimtWaitEvent() {
  const int32_t event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(Event));
  SetFlag<Event>(event_id);
  WaitFlag<Event>(event_id);
}

// [codecheck 门禁] Embedding MTE 行批 gather 循环收敛为独立 helper：循环体逐行保持原文本
// （含负索引回绕注释与 Internal:: 前缀），row/indirect_index 局部量语义不变。
// 不能标 __simt_callee__：仅被普通 __aicore__ 的 MteCopyRows 调用，MTE 快路径全程
// 普通 __aicore__ 上下文；bisheng 限制 simt_callee 函数仅可被 simt_vf/simt_callee
// 函数调用，普通上下文调用会报 "simt_callee function can only be called by
// simt_vf/simd_callee function"。
template <typename X, typename FusedBody, typename Context, typename OffsetT, bool NegativeSupport>
__aicore__ inline void IndirectLoadSimtEmbeddingMteGatherBatch(LocalTensor<X> &input_local, GlobalTensor<X> &input_gm,
                                                               Context context, OffsetT first_row, uint32_t row_offset,
                                                               uint32_t batch_rows, OffsetT inner_size,
                                                               OffsetT input_axis_stride, OffsetT index_stride) {
  for (uint32_t local_row = 0U; local_row < batch_rows; ++local_row) {
    const OffsetT row = first_row + static_cast<OffsetT>(row_offset + local_row);
    // [负索引支持] AicoreIndex 返回有符号索引：先回绕再转无符号 OffsetT（回绕在乘
    // input_axis_stride 前），收敛至 MTE 索引解析 helper。
    const OffsetT indirect_index =
        Internal::IndirectLoadSimtResolveMteIndex<NegativeSupport, OffsetT, FusedBody>(row, index_stride, context);
    DataCopy(input_local[static_cast<OffsetT>(local_row) * inner_size], input_gm[indirect_index * input_axis_stride],
             static_cast<uint32_t>(inner_size));
  }
}

// [codecheck 门禁] Embedding MTE 行搬运收敛为独立 helper（行为等价重构）：TQue 初始化、事件
// 同步、行批 DataCopy 与 suffix 收尾逐行保持原文本；inner_size/row_bytes 等常量按同一
// address_policy 原地重算（编译期折叠同值）；full_row_elements = row_count * inner_size 与原式
// remaining_elements - remaining_elements % inner_size 商乘恒等。InitBuffer 失败沿用 Try 语义
// 返回 false，交由上层回退其他路径。
// 不能标 __simt_callee__：TQue/GetTPipePtr/InitBuffer 被 bisheng 限定为仅普通 __aicore__
// 上下文可调（同 IndirectLoadSimtWaitEvent）；与重构前内联于普通 __aicore__ Try* 函数的
// 已上板形态保持一致。
template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport>
__aicore__ inline bool IndirectLoadSimtEmbeddingMteCopyRows(__gm__ X *x, typename FusedBody::OutputTargets targets,
                                                            Context context, AddressPolicy address_policy,
                                                            uint32_t remaining_elements, uint32_t row_count,
                                                            uint32_t prefix_elements,
                                                            typename AddressPolicy::OffsetType output_offset) {
  using OffsetT = typename AddressPolicy::OffsetType;
  constexpr uint32_t kBufferBytes = 192U * 1024U - 256U;
  const OffsetT inner_size = address_policy.shape[1];
  const OffsetT input_axis_stride = address_policy.input_axis_stride;
  const OffsetT index_stride = address_policy.shape[4];
  const uint64_t row_bytes = static_cast<uint64_t>(inner_size) * sizeof(X);
  const uint32_t batch_capacity = kBufferBytes / static_cast<uint32_t>(row_bytes);
  TQue<QuePosition::VECIN, 1> input_queue;
  if (!GetTPipePtr()->InitBuffer(input_queue, 1U, kBufferBytes)) {
    return false;
  }
  GlobalTensor<X> input_gm;
  input_gm.SetGlobalBuffer(x);
  GlobalTensor<X> output_gm;
  output_gm.SetGlobalBuffer((__gm__ X *)targets.output0);
  const OffsetT aligned_output_offset = output_offset + static_cast<OffsetT>(prefix_elements);
  const OffsetT first_row = aligned_output_offset / inner_size;
  const uint32_t mte_row_count = row_count;
  for (uint32_t row_offset = 0U; row_offset < mte_row_count; row_offset += batch_capacity) {
    const uint32_t remaining_rows = mte_row_count - row_offset;
    const uint32_t batch_rows = remaining_rows < batch_capacity ? remaining_rows : batch_capacity;
    LocalTensor<X> input_local = input_queue.template AllocTensor<X>();
    IndirectLoadSimtEmbeddingMteGatherBatch<X, FusedBody, Context, OffsetT, NegativeSupport>(
        input_local, input_gm, context, first_row, row_offset, batch_rows, inner_size, input_axis_stride, index_stride);
    input_queue.EnQue(input_local);
    input_local = input_queue.template DeQue<X>();
    IndirectLoadSimtWaitEvent<HardEvent::MTE2_MTE3>();
    DataCopy(output_gm[aligned_output_offset + static_cast<OffsetT>(row_offset) * inner_size], input_local,
             batch_rows * static_cast<uint32_t>(inner_size));
    if (row_offset + batch_rows < mte_row_count) {
      IndirectLoadSimtWaitEvent<HardEvent::MTE3_MTE2>();
    }
    input_queue.FreeTensor(input_local);
  }

  const uint32_t full_row_elements = row_count * static_cast<uint32_t>(inner_size);
  const uint32_t suffix_elements = remaining_elements - full_row_elements;
  if (suffix_elements != 0U) {
    const OffsetT suffix_offset = aligned_output_offset + static_cast<OffsetT>(full_row_elements);
    LaunchIndirectLoadSimtEmbeddingFragment<X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, suffix_elements, suffix_offset, address_policy);
  }
  return true;
}

// [codecheck 门禁] Embedding MTE 模板形态与 dtype 资格判定收敛为独立 constexpr 谓词：
// 逐条件与 TryIndirectLoadSimtEmbeddingMte 守卫链等价（De Morgan 取反合取），编译期
// 路径选择不变，不触及任何发射文本。
template <typename X, typename FusedBody, typename AddressPolicy>
inline __aicore__ constexpr bool IndirectLoadSimtEmbeddingMteEligible() {
  return FusedBody::kGmOutputCount == 1U && FusedBody::kUbOutputCount == 0U &&
         IndirectLoadHasAicoreIndex<FusedBody>::kValue && IndirectLoadHasIdentityOutput<FusedBody>::kValue &&
         AddressPolicy::kEmbedding && std::is_same<X, typename FusedBody::PrimaryOutputType>::value &&
         (sizeof(X) == sizeof(uint16_t) || sizeof(X) == sizeof(uint32_t));
}

template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport = false>
__aicore__ inline bool TryIndirectLoadSimtEmbeddingMte(__gm__ X *x, typename FusedBody::OutputTargets targets,
                                                       Context context, uint32_t actual_size,
                                                       typename AddressPolicy::OffsetType output_offset,
                                                       AddressPolicy address_policy) {
  if constexpr (!IndirectLoadSimtEmbeddingMteEligible<X, FusedBody, AddressPolicy>()) {
    return false;
  } else {
    using OffsetT = typename AddressPolicy::OffsetType;
    if (actual_size == 0U) {
      return true;
    }
    constexpr uint32_t kBufferBytes = 192U * 1024U - 256U;
    constexpr uint32_t kAlignmentBytes = 32U;
    const OffsetT inner_size = address_policy.shape[1];
    const OffsetT input_axis_stride = address_policy.input_axis_stride;
    const OffsetT payload_stride = address_policy.shape[3];
    const OffsetT index_stride = address_policy.shape[4];
    const uint64_t row_bytes = static_cast<uint64_t>(inner_size) * sizeof(X);
    if (inner_size <= static_cast<OffsetT>(warpSize) || payload_stride != 1U || input_axis_stride != inner_size ||
        row_bytes == 0U || row_bytes > kBufferBytes || row_bytes % kAlignmentBytes != 0U) {
      return false;
    }
    const OffsetT output_row_offset = output_offset % inner_size;
    const OffsetT prefix_room = output_row_offset == 0U ? 0U : inner_size - output_row_offset;
    const uint32_t prefix_elements =
        prefix_room < static_cast<OffsetT>(actual_size) ? static_cast<uint32_t>(prefix_room) : actual_size;
    const uint32_t remaining_elements = actual_size - prefix_elements;
    const uint32_t full_row_elements = remaining_elements - remaining_elements % static_cast<uint32_t>(inner_size);
    const uint32_t row_count = full_row_elements / static_cast<uint32_t>(inner_size);
    const uint32_t batch_capacity = kBufferBytes / static_cast<uint32_t>(row_bytes);
    if (batch_capacity == 0U) {
      return false;
    }
    if (row_count == 0U) {
      LaunchIndirectLoadSimtEmbeddingFragment<X, FusedBody, Context, AddressPolicy, NegativeSupport>(
          x, targets, context, actual_size, output_offset, address_policy);
      return true;
    }
    if (prefix_elements != 0U) {
      LaunchIndirectLoadSimtEmbeddingFragment<X, FusedBody, Context, AddressPolicy, NegativeSupport>(
          x, targets, context, prefix_elements, output_offset, address_policy);
    }

    return IndirectLoadSimtEmbeddingMteCopyRows<X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, address_policy, remaining_elements, row_count, prefix_elements, output_offset);
  }
}

// Keep at most eight elements per thread and at least one warp per row.
template <uint64_t Payload>
inline __aicore__ constexpr uint32_t IndirectLoadSimtRowThreads() {
  constexpr uint32_t threads = Payload <= 256U ? 32U : (Payload <= 512U ? 64U : 128U);
  return Payload >= 96U && Payload <= 1024U && Payload % threads == 0U ? threads : 0U;
}

template <typename X, typename FusedBody, typename Context, typename OffsetT>
__simt_callee__ __aicore__ inline void CopyIndirectLoadSimtColumn(__gm__ X *row_data,
                                                                  typename FusedBody::OutputTargets targets,
                                                                  Context context, OffsetT row, OffsetT row_begin,
                                                                  OffsetT column, OffsetT output_offset) {
  const OffsetT output_index = row_begin + column;
  const auto outputs = FusedBody::Outputs(row_data[column], output_index, row, row, row, context);
  FusedBody::Store(targets, output_index, output_index - output_offset, context, outputs);
}

// A zero Payload denotes a runtime row of five to eight warp-sized parts.
template <uint32_t Payload, typename X, typename FusedBody, typename Context, typename AddressPolicy,
          bool NegativeSupport>
__simt_callee__ __aicore__ inline void CopyIndirectLoadSimtRow(__gm__ X *x, typename FusedBody::OutputTargets targets,
                                                               Context context,
                                                               typename AddressPolicy::OffsetType output_offset,
                                                               uint32_t width, typename AddressPolicy::OffsetType row,
                                                               uint32_t lane) {
  using OffsetT = typename AddressPolicy::OffsetType;
  constexpr uint32_t threads = Payload == 0U ? 32U : IndirectLoadSimtRowThreads<Payload>();
  constexpr uint32_t full_parts = Payload == 0U ? 5U : Payload / threads;
  const OffsetT row_begin = row * width;
  const auto raw_index = FusedBody::Index(row_begin, row, context);
  OffsetT index;
  if (!Internal::IndirectLoadSimtResolveIndex<NegativeSupport, true>(raw_index, context, index)) {
    return;
  }
#pragma unroll
  for (uint32_t part = 0U; part < full_parts; ++part) {
    const OffsetT column = lane + part * threads;
    CopyIndirectLoadSimtColumn<X, FusedBody>(x + index * width, targets, context, row, row_begin, column,
                                             output_offset);
  }
  if constexpr (Payload == 0U) {
    if (width > full_parts * threads) {
#pragma unroll
      for (uint32_t part = full_parts; part < 8U; ++part) {
        const OffsetT column = lane + part * threads;
        if (column < width) {
          CopyIndirectLoadSimtColumn<X, FusedBody>(x + index * width, targets, context, row, row_begin, column,
                                                   output_offset);
        }
      }
    }
  }
}

// Fixed payloads permit unrolling and hoisting row-invariant fused inputs.
template <uint32_t Payload, typename X, typename FusedBody, typename Context, typename AddressPolicy,
          bool NegativeSupport = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(2048U) inline void IndirectLoadSimtEmbeddingRowsKernel(
    __gm__ X *x, typename FusedBody::OutputTargets targets, Context context, uint32_t actual_size,
    typename AddressPolicy::OffsetType output_offset) {
  using OffsetT = typename AddressPolicy::OffsetType;
  constexpr uint32_t kRowThreads = IndirectLoadSimtRowThreads<Payload>();
  static_assert(kRowThreads != 0U, "Embedding rows must cover whole thread groups.");
  const uint32_t lane = threadIdx.x % kRowThreads;
  const uint32_t group = threadIdx.x / kRowThreads;
  const OffsetT last_row = (output_offset + static_cast<OffsetT>(actual_size)) / Payload;
  for (OffsetT row = output_offset / Payload + group; row < last_row; row += blockDim.x / kRowThreads) {
    CopyIndirectLoadSimtRow<Payload, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, output_offset, Payload, row, lane);
  }
}

template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport>
__simt_vf__ __aicore__ LAUNCH_BOUND(2048U) inline void IndirectLoadSimtRuntimeRowsKernel(
    __gm__ X *x, typename FusedBody::OutputTargets targets, Context context, uint32_t output_offset, uint32_t width,
    uint32_t first, uint32_t end) {
  constexpr uint32_t threads = 32U;
  for (uint32_t row = first + threadIdx.x / threads; row < end; row += blockDim.x / threads) {
    CopyIndirectLoadSimtRow<0U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, output_offset, width, row, threadIdx.x % threads);
  }
}

// [embedding-bag 规约直出·整行搬运] 一次调用搬完调用方给定的全部行：行 = (gather 轴组, 尾轴
// lookup)，每行 payload 列，value 写 ub_window 行主 [行, payload]，供调用方按组做向量规约。
// 每个 lane 做一次 16 字节向量读：SIMT 每轮的代价取决于每线程一次访存的延迟，与一次搬运
// 的字节数无关，一条 128 位读让 lanes_per_row = payload/4 个 lane 一轮搬完整行；payload
// 不足一个 warp 的行由同一 warp 的其余 lane 并行搬其它行。行号经 FusedBody::Index 按行
// 求值（索引张量远小于表，常驻缓存；真机实测与从 UB 读无差别）。
// payload 为 4 的倍数且不超过 128、value 为 32 位 float，均由形态门控保证。
// [SIMT 栈约束] 关键尺寸全部以标量参数传入，禁止在 kernel 内构造 AddressPolicy 结构体——
// SIMT 线程栈位于 UB 顶部保留区（AUTOFUSE_SIMT_RESERVED_UB_SIZE），2048 线程 × 大结构体
// 按值构造会栈溢出踩坏 tpipe 数据。
template <typename X, typename FusedBody, typename Context, bool NegativeSupport>
__simt_vf__ __aicore__ LAUNCH_BOUND(2048U) inline void IndirectLoadSimtEmbeddingBagRowsKernel(
    __gm__ X *x, __ubuf__ X *ub_window, Context context, uint32_t group_begin, uint32_t groups, uint32_t tail_size,
    uint32_t payload) {
  static_assert(std::is_same<X, float>::value, "IndirectLoadSimtEmbeddingBagRows requires 32-bit float values.");
  // 行宽须为 4 的倍数且不超过 128、尾轴长度非 0（形态门控保证）：否则每个 warp 的行数会
  // 出现除零或零步长循环。这里作兜底，不满足时不做任何写入直接返回。
  if (payload < 4U || payload > 128U || payload % 4U != 0U || tail_size == 0U) {
    return;
  }
  const uint32_t lanes_per_row = payload / 4U;
  const uint32_t rows_per_warp = 32U / lanes_per_row;
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x) % 32U;
  const uint32_t warp = static_cast<uint32_t>(threadIdx.x) / 32U;
  const uint32_t warp_count = static_cast<uint32_t>(blockDim.x) / 32U;
  const uint32_t column = (lane % lanes_per_row) * 4U;
  const uint32_t total_rows = groups * tail_size;
  for (uint32_t row = warp * rows_per_warp + lane / lanes_per_row; row < total_rows;
       row += warp_count * rows_per_warp) {
    const uint32_t group = group_begin + row / tail_size;
    const uint32_t lookup = row % tail_size;
    // 行首元素的输出逻辑序号（输出按 [gather 轴, payload, 尾轴] 稠密）与索引逻辑序号
    // （索引视图 [gather 轴, 尾轴] 稠密、沿 payload 值不变），均为形态门控保证的布局。
    const uint32_t row_head = group * (payload * tail_size) + lookup;
    const uint32_t index_offset = group * tail_size + lookup;
    const auto raw_index = FusedBody::Index(row_head, index_offset, context);
    uint32_t input_row;
    if (!Internal::IndirectLoadSimtResolveIndex<NegativeSupport, true>(raw_index, context, input_row)) {
      continue;
    }
    const float4 value = *reinterpret_cast<__gm__ float4 *>(x + input_row * payload + column);
    *reinterpret_cast<__ubuf__ float4 *>(ub_window + row * payload + column) = value;
  }
}

template <typename X, typename FusedBody, typename Context, bool NegativeSupport = false>
__aicore__ inline void IndirectLoadSimtEmbeddingBagRows(__gm__ X *x, __ubuf__ X *ub_window, Context context,
                                                        uint32_t group_begin, uint32_t groups, uint32_t tail_size,
                                                        uint32_t payload) {
  asc_vf_call<IndirectLoadSimtEmbeddingBagRowsKernel<X, FusedBody, Context, NegativeSupport>>(
      dim3(2048U), x, ub_window, context, group_begin, groups, tail_size, payload);
}

// [embedding-bag 规约直出·整行搬运] 节点开启负索引支持时的入口：Context 带 input_axis_size，
// 行号先回绕再寻址。
template <typename X, typename FusedBody, typename Context>
__aicore__ inline void IndirectLoadSimtEmbeddingBagRowsNegative(__gm__ X *x, __ubuf__ X *ub_window, Context context,
                                                                uint32_t group_begin, uint32_t groups,
                                                                uint32_t tail_size, uint32_t payload) {
  asc_vf_call<IndirectLoadSimtEmbeddingBagRowsKernel<X, FusedBody, Context, true>>(
      dim3(2048U), x, ub_window, context, group_begin, groups, tail_size, payload);
}

template <uint32_t Payload, typename X, typename FusedBody, typename Context, typename AddressPolicy,
          bool NegativeSupport>
__aicore__ inline void LaunchIndirectLoadSimtEmbeddingRows(__gm__ X *x, typename FusedBody::OutputTargets targets,
                                                           Context context, uint32_t actual_size,
                                                           typename AddressPolicy::OffsetType output_offset,
                                                           uint32_t threads) {
  asc_vf_call<IndirectLoadSimtEmbeddingRowsKernel<Payload, X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
      dim3(threads), x, targets, context, actual_size, output_offset);
}

template <typename OffsetT>
__aicore__ inline bool SupportsIndirectLoadRuntimeRows(OffsetT width) {
  return width >= 160U && width <= 256U && width % 32U == 0U;
}

template <typename X, typename AddressPolicy, uint64_t InnerSpan>
__aicore__ inline bool IsIndirectLoadSimtEmbeddingLayoutValid(const AddressPolicy &address_policy, uint32_t actual_size,
                                                              typename AddressPolicy::OffsetType output_offset) {
  const auto payload = address_policy.shape[1];
  if constexpr (InnerSpan == 0U && !std::is_same<X, float>::value) {
    // Reject unsupported widths before the variable division and alignment checks.
    if (!SupportsIndirectLoadRuntimeRows(payload)) {
      return false;
    }
  }
  if (payload == 0U || address_policy.input_axis_stride != payload || address_policy.shape[3] != 1U ||
      address_policy.shape[4] != 1U || actual_size / payload < 64U || output_offset % payload != 0U ||
      actual_size % payload != 0U) {
    return false;
  }
  return true;
}

template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport>
__aicore__ inline bool TryDynamicIndirectLoadSimtEmbeddingRows(__gm__ X *x, typename FusedBody::OutputTargets targets,
                                                               Context context, uint32_t actual_size,
                                                               typename AddressPolicy::OffsetType output_offset,
                                                               uint32_t payload) {
  if constexpr (std::is_same<X, float>::value) {
    switch (payload) {
      case 128U:
        LaunchIndirectLoadSimtEmbeddingRows<128U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
            x, targets, context, actual_size, output_offset, 2048U);
        return true;
      case 256U:
        LaunchIndirectLoadSimtEmbeddingRows<256U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
            x, targets, context, actual_size, output_offset, 2048U);
        return true;
      case 512U:
        LaunchIndirectLoadSimtEmbeddingRows<512U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
            x, targets, context, actual_size, output_offset, 2048U);
        return true;
      case 1024U:
        LaunchIndirectLoadSimtEmbeddingRows<1024U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
            x, targets, context, actual_size, output_offset, 2048U);
        return true;
      default:
        break;
    }
  }
  if (!SupportsIndirectLoadRuntimeRows(payload)) {
    return false;
  }
  constexpr uint32_t threads = std::is_same<X, float>::value ? 2048U : 1152U;
  const uint32_t first = output_offset / payload;
  const uint32_t end = first + actual_size / payload;
  asc_vf_call<IndirectLoadSimtRuntimeRowsKernel<X, FusedBody, Context, AddressPolicy, NegativeSupport>>(
      dim3(threads), x, targets, context, output_offset, payload, first, end);
  return true;
}

template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport = false,
          uint64_t InnerSpan = 0U>
__aicore__ inline bool TryIndirectLoadSimtEmbeddingRows(__gm__ X *x, typename FusedBody::OutputTargets targets,
                                                        Context context, uint32_t actual_size,
                                                        typename AddressPolicy::OffsetType output_offset,
                                                        AddressPolicy address_policy) {
  constexpr bool supported_type =
      std::is_same<X, float>::value || std::is_same<X, half>::value || std::is_same<X, bfloat16_t>::value;
  if constexpr (!AddressPolicy::kEmbedding || sizeof(typename AddressPolicy::OffsetType) != sizeof(uint32_t) ||
                !supported_type || FusedBody::kGmOutputCount != 1U || FusedBody::kUbOutputCount != 0U) {
    return false;
  } else {
    const auto payload = address_policy.shape[1];
    if (!IsIndirectLoadSimtEmbeddingLayoutValid<X, AddressPolicy, InnerSpan>(address_policy, actual_size,
                                                                             output_offset)) {
      return false;
    }
    if constexpr (IndirectLoadSimtRowThreads<InnerSpan>() != 0U) {
      if (payload != InnerSpan) {
        return false;
      }
      constexpr uint32_t threads = std::is_same<X, float>::value ? 2048U : 1152U;
      LaunchIndirectLoadSimtEmbeddingRows<InnerSpan, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
          x, targets, context, actual_size, output_offset, threads);
      return true;
    } else if constexpr (InnerSpan != 0U) {
      return false;
    } else {
      return TryDynamicIndirectLoadSimtEmbeddingRows<X, FusedBody, Context, AddressPolicy, NegativeSupport>(
          x, targets, context, actual_size, output_offset, payload);
    }
  }
}

// 把输出下标 [0, Span) 各自的取表值取进 UB 缓存；逐元素的取表结果只取决于 gather 轴及其后各维时，
// 后续计算可直接按周期读缓存。
template <uint32_t ThreadNum, uint32_t Span, typename X, typename FusedBody, typename Context, typename AddressPolicy,
          bool NegativeSupport = false>
__simt_vf__ __aicore__ LAUNCH_BOUND(ThreadNum) inline void IndirectLoadSimtCacheFillKernel(
    __gm__ X *x, __ubuf__ X *cache, Context context, AddressPolicy address_policy) {
  using OffsetT = typename AddressPolicy::OffsetType;
  for (uint32_t i = threadIdx.x; i < Span; i += blockDim.x) {
    const OffsetT output_index = static_cast<OffsetT>(i);
    const auto address = address_policy.GetAddress(output_index);
    // 与 IndirectLoadSimtKernel 一致：负索引先在有符号域回绕再转无符号 OffsetT。
    const auto raw_index = FusedBody::Index(output_index, address.index_offset, context);
    OffsetT indirect_index;
    if (!Internal::IndirectLoadSimtResolveIndex<NegativeSupport, AddressPolicy::kUsesInputAxis>(raw_index, context,
                                                                                                indirect_index)) {
      continue;
    }
    OffsetT input_offset = address.input_base;
    if constexpr (AddressPolicy::kUsesInputAxis) {
      input_offset += indirect_index * address_policy.input_axis_stride;
    }
    cache[i] = x[input_offset];
  }
}

template <typename X, typename FusedBody, typename Context, typename AddressPolicy, bool NegativeSupport = false,
          uint64_t InnerSpan = 0U>
__aicore__ inline void DispatchIndirectLoadSimt(__gm__ X *x, typename FusedBody::OutputTargets targets, Context context,
                                                uint32_t actual_size, typename AddressPolicy::OffsetType output_offset,
                                                AddressPolicy address_policy) {
  // MTE 整行和 warp 残片共用未校验的行索引；开启检查时仅走下方受保护的 Rows 或通用 SIMT。
  if constexpr (AddressPolicy::kEmbedding && !IndirectLoadSimtNeedCheckBound<Context>::kValue) {
    if (TryIndirectLoadSimtEmbeddingMte<X, FusedBody, Context, AddressPolicy, NegativeSupport>(
            x, targets, context, actual_size, output_offset, address_policy)) {
      return;
    }
  }
  if (TryIndirectLoadSimtEmbeddingRows<X, FusedBody, Context, AddressPolicy, NegativeSupport, InnerSpan>(
          x, targets, context, actual_size, output_offset, address_policy)) {
    return;
  }
  // A tile fitting in one warp needs no additional idle warps.
  if (actual_size <= 32U) {
    LaunchIndirectLoadSimt<32U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(x, targets, context, actual_size,
                                                                                       output_offset, address_policy);
    return;
  }
  if (actual_size <= 128U) {
    LaunchIndirectLoadSimt<128U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, actual_size, output_offset, address_policy);
    return;
  }
  if (actual_size <= 256U) {
    LaunchIndirectLoadSimt<256U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, actual_size, output_offset, address_policy);
    return;
  }
  if (actual_size <= 512U) {
    LaunchIndirectLoadSimt<512U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, actual_size, output_offset, address_policy);
    return;
  }
  if (actual_size <= 1024U) {
    LaunchIndirectLoadSimt<1024U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, actual_size, output_offset, address_policy);
    return;
  }
  if constexpr (IndirectLoadUse2048Threads<AddressPolicy>()) {
    LaunchIndirectLoadSimt<2048U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, actual_size, output_offset, address_policy);
  } else {
    LaunchIndirectLoadSimt<1024U, X, FusedBody, Context, AddressPolicy, NegativeSupport>(
        x, targets, context, actual_size, output_offset, address_policy);
  }
}
}  // namespace Internal

template <typename CaseTag>
using IndirectLoadSimtParams = typename Internal::IndirectLoadSimtCaseSelector<CaseTag>::Params;

// [负索引支持] NegativeSupport 置于 Context 之前（带默认值 false）：Context 仍从实参推导，
// codegen 开启时发射 IndirectLoadSimt<X, Body, Case, true>，关闭时保持三实参现状。
template <typename X, typename FusedBody, typename CaseTag, bool NegativeSupport = false, typename Context>
__aicore__ inline void IndirectLoadSimt(
    __gm__ X *x, typename FusedBody::OutputTargets targets, Context context, uint32_t actual_size,
    typename Internal::IndirectLoadSimtCaseSelector<CaseTag>::OffsetType output_offset,
    const IndirectLoadSimtParams<CaseTag> &params) {
  static_assert(FusedBody::kGmOutputCount + FusedBody::kUbOutputCount > 0U,
                "IndirectLoad SIMT requires at least one output target.");
  static_assert(FusedBody::kUbOutputCount <= 1U, "IndirectLoad SIMT supports at most one UB output target.");
  using Selector = Internal::IndirectLoadSimtCaseSelector<CaseTag>;
  if (actual_size != 0U) {
    const typename Selector::Policy address_policy = Selector::MakePolicy(params);
    Internal::DispatchIndirectLoadSimt<X, FusedBody, Context, typename Selector::Policy, NegativeSupport,
                                       CaseTag::kInnerSpan>(x, targets, context, actual_size, output_offset,
                                                            address_policy);
  }
  if constexpr (FusedBody::kGmOutputCount > 0U) {
    const int32_t event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(event_id);
    WaitFlag<HardEvent::V_MTE3>(event_id);
  } else {
    PipeBarrier<PIPE_V>();
  }
}

// 一次取表进 UB 缓存，供向量代码按周期广播读取。cache 须能容纳 CaseTag::kOutputAxisSpan 个元素；
// 取表结果是否只随 gather 轴及其后各维变化由代码生成侧判定（CalcSimtGatherCacheBytes）。
template <typename X, typename FusedBody, typename CaseTag, bool NegativeSupport = false, typename Context>
__aicore__ inline void IndirectLoadSimtFillGatherCache(__gm__ X *x, LocalTensor<X> cache, Context context,
                                                       const IndirectLoadSimtParams<CaseTag> &params) {
  static_assert(FusedBody::kGmOutputCount > 0U && FusedBody::kUbOutputCount == 0U,
                "IndirectLoad SIMT gather cache requires GM output targets only.");
  using Selector = Internal::IndirectLoadSimtCaseSelector<CaseTag>;
  using Policy = typename Selector::Policy;
  constexpr uint32_t kSpan = static_cast<uint32_t>(CaseTag::kOutputAxisSpan);
  static_assert(kSpan > 0U && kSpan * sizeof(X) <= 4096U,
                "IndirectLoad SIMT gather cache span must be in (0, 4096 / sizeof(X)].");
  constexpr uint32_t kFillThreads = kSpan <= 64U ? 64U : (kSpan <= 256U ? 256U : 1024U);
  const typename Selector::Policy address_policy = Selector::MakePolicy(params);
  asc_vf_call<
      Internal::IndirectLoadSimtCacheFillKernel<kFillThreads, kSpan, X, FusedBody, Context, Policy, NegativeSupport>>(
      dim3(kFillThreads), x, (__ubuf__ X *)cache.GetPhyAddr(), context, address_policy);
  PipeBarrier<PIPE_ALL>();
}

template <typename X, typename FusedBody, typename CaseTag, bool NegativeSupport = false, typename Context>
__aicore__ inline void IndirectLoadSimtMulti(
    __gm__ X *x, typename FusedBody::OutputTargets targets, Context context, uint32_t actual_size,
    typename Internal::IndirectLoadSimtCaseSelector<CaseTag>::OffsetType output_offset,
    const IndirectLoadSimtParams<CaseTag> &params) {
  IndirectLoadSimt<X, FusedBody, CaseTag, NegativeSupport, Context>(x, targets, context, actual_size, output_offset,
                                                                    params);
}

// [seq-V2] 多 gather 水平融合 fused kernel：单 evaluator、逐路 load + 寄存器归并。
// FusedBody 由 codegen 生成：Context 含 N 路 input 指针 / index 链 GM 张量 / 指向 UB policy 的指针
// （向量侧每 tile 构造一次，VF 侧只读）。
// [seq-V2 LICM] 形态阈值判为"不开 volatile"时（kHasHoistedPolicy=true）：__ubuf__ 指针与 Store 目标
// 同址空间，编译器别名校验保守不敢跨 Store 提升 → 留在循环内反复 UB 读；codegen 在 FusedBody 生成
// HoistedPolicy / HoistPolicyFields，把热字段手动提升到元素循环外读一次。判为"开 volatile"时
// （kHasHoistedPolicy=false）policy 指针带 volatile，走不带提升的 FusedEval 签名。
template <uint32_t ThreadNum, typename FusedBody, typename Context>
__simt_vf__ __aicore__ LAUNCH_BOUND(ThreadNum) inline void IndirectLoadSimtFusedKernel(
    typename FusedBody::OutputTargets targets, Context context, uint32_t actual_size,
    typename FusedBody::OffsetType output_offset) {
  using OffsetT = typename FusedBody::OffsetType;
  if constexpr (FusedBody::kHasHoistedPolicy) {
    // [LICM] 一次性读热字段进寄存器，消循环内 UB 重读
    const typename FusedBody::HoistedPolicy hoisted = FusedBody::HoistPolicyFields(context);
    for (uint32_t i = threadIdx.x; i < actual_size; i += blockDim.x) {
      const OffsetT output_index = output_offset + static_cast<OffsetT>(i);
      const typename FusedBody::OutputPack outputs = FusedBody::FusedEval(output_index, context, hoisted);
      FusedBody::Store(targets, output_index, static_cast<OffsetT>(i), context, outputs);
    }
  } else {
    for (uint32_t i = threadIdx.x; i < actual_size; i += blockDim.x) {
      const OffsetT output_index = output_offset + static_cast<OffsetT>(i);
      const typename FusedBody::OutputPack outputs = FusedBody::FusedEval(output_index, context);
      FusedBody::Store(targets, output_index, static_cast<OffsetT>(i), context, outputs);
    }
  }
}

template <typename FusedBody, typename Context>
__aicore__ inline void IndirectLoadSimtFused(typename FusedBody::OutputTargets targets, Context context,
                                             uint32_t actual_size, typename FusedBody::OffsetType output_offset) {
  if (actual_size != 0U) {
    // 六级降级阶梯的线程档封顶（模型规格见双 gather 设计文档「寄存器压力模型」）：
    // kMaxThreadTier 由 codegen 按资源压力模型与 offset 位宽门槛推得。封顶档吞吐不变：
    // 预算受限下时间 ∝ 总 load 数，线程 ≥128 即打满 outstanding；线程以 blockDim.x 步进
    // 循环覆盖 actual_size。
    constexpr uint32_t kTierCap = FusedBody::kMaxThreadTier;
    const uint32_t tier = actual_size <= 128U || kTierCap < 256U
                              ? 128U
                              : (actual_size <= 256U || kTierCap < 512U
                                     ? 256U
                                     : (actual_size <= 512U || kTierCap < 1024U
                                            ? 512U
                                            : (actual_size <= 1024U || kTierCap < 2048U ? 1024U : 2048U)));
    if (tier == 2048U) {
      asc_vf_call<IndirectLoadSimtFusedKernel<2048U, FusedBody, Context>>(dim3(2048U), targets, context, actual_size,
                                                                          output_offset);
    } else if (tier == 1024U) {
      asc_vf_call<IndirectLoadSimtFusedKernel<1024U, FusedBody, Context>>(dim3(1024U), targets, context, actual_size,
                                                                          output_offset);
    } else if (tier == 512U) {
      asc_vf_call<IndirectLoadSimtFusedKernel<512U, FusedBody, Context>>(dim3(512U), targets, context, actual_size,
                                                                         output_offset);
    } else if (tier == 256U) {
      asc_vf_call<IndirectLoadSimtFusedKernel<256U, FusedBody, Context>>(dim3(256U), targets, context, actual_size,
                                                                         output_offset);
    } else {
      asc_vf_call<IndirectLoadSimtFusedKernel<128U, FusedBody, Context>>(dim3(128U), targets, context, actual_size,
                                                                         output_offset);
    }
  }
  PipeBarrier<PIPE_V>();
}

template <typename X, typename FusedBody, typename Context>
__aicore__ inline void IndirectLoadSimtEmbeddingBagRows(__gm__ X *x, __ubuf__ X *ub_window, Context context,
                                                        uint32_t group_begin, uint32_t groups, uint32_t tail_size,
                                                        uint32_t payload) {
  Internal::IndirectLoadSimtEmbeddingBagRows<X, FusedBody, Context>(x, ub_window, context, group_begin, groups,
                                                                    tail_size, payload);
}

template <typename X, typename FusedBody, typename Context>
__aicore__ inline void IndirectLoadSimtEmbeddingBagRowsNegative(__gm__ X *x, __ubuf__ X *ub_window, Context context,
                                                                uint32_t group_begin, uint32_t groups,
                                                                uint32_t tail_size, uint32_t payload) {
  Internal::IndirectLoadSimtEmbeddingBagRowsNegative<X, FusedBody, Context>(x, ub_window, context, group_begin, groups,
                                                                            tail_size, payload);
}

}  // namespace AscendC

#endif  // AUTOFUSE_V35_ASCENDC_API_REGBASE_INDIRECT_LOAD_SIMT_H_
