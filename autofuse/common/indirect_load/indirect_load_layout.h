/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_INDIRECT_LOAD_LAYOUT_H
#define AUTOFUSE_COMMON_INDIRECT_LOAD_LAYOUT_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "ascir.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace ascgen_utils::indirect_load {
struct LogicalTensorView {
  std::vector<af::AxisId> axis_ids;
  std::vector<af::Expression> sizes;
  std::vector<af::Expression> strides;
};

// [动态视图判据] size 或 stride 任一含非常量表达式。Inductor 动态图里存在 size 全为常量、仅 stride
// 含符号的视图（切片源张量的行距等于动态维），其非重叠性同样只能留到运行期判定。布局分类
// （TryClassifyDynamicShapeLayout）与视图写回（ApplyIndirectLoadPathLayout）必须共用本判据，避免
// “分类走动态分支判 kStrided、写回按静态处理”的分裂。
bool IsSymbolicExpr(const af::Expression &expr);
bool HasSymbolicExtent(const LogicalTensorView &view);

enum class IndirectLoadLayoutKind : int64_t {
  kDense = 0,
  kZeroStrideCompact = 1,
  kStrided = 2,
  kUnsupported = 3,
};

enum class IndirectLoadStoreKind : int64_t {
  kDense = 0,
  kSliceStrided = 1,
  kUnsupported = 2,
};

struct IndirectLoadTensorLayout : LogicalTensorView {
  IndirectLoadLayoutKind kind = IndirectLoadLayoutKind::kUnsupported;
  std::vector<af::Expression> physical_repeats;
};

// 判定向量化视图是否可能带行间物理 padding：物理跨度（Σ(size-1)*stride+1）无法静态证明
// 等于逻辑元素积（Πsize）即视为存在。通用对齐把尾轴 pad 到对齐块时跨度含取整结构，动态
// shape 下通常不可证明相等；变位宽生产者（如 cast）的输出缓冲同样会被 pad。保守误判只会
// 把 SIMD 降级到布局参数完备的 strided facade 或改按物理步长寻址，漏判则使 dense 消费者按
// 紧凑布局读写带 padding 的缓冲产生越界。视图信息缺失、视图轴不在张量轴列表或仅单轴
// （无行间 padding 可言）时不判，维持既有行为。
template <typename AxisIdRange, typename SizeRange, typename StrideRange>
inline bool MayHaveVectorizedPadding(const AxisIdRange &axis, const SizeRange &sizes,
                                     const AxisIdRange &vectorized_axis, const StrideRange &vectorized_strides) {
  if (axis.size() != sizes.size() || vectorized_axis.size() != vectorized_strides.size() ||
      vectorized_axis.size() <= 1UL) {
    return false;
  }
  af::Expression span = af::sym::kSymbolOne;
  af::Expression product = af::sym::kSymbolOne;
  for (size_t dim = 0UL; dim < vectorized_axis.size(); ++dim) {
    const auto axis_it = std::find(axis.begin(), axis.end(), vectorized_axis[dim]);
    if (axis_it == axis.end()) {
      return false;
    }
    const size_t axis_pos = static_cast<size_t>(std::distance(axis.begin(), axis_it));
    const auto &stride = vectorized_strides[dim];
    if (af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    span = span + (sizes[axis_pos] - af::sym::kSymbolOne) * stride;
    product = product * sizes[axis_pos];
  }
  return af::SymbolicUtils::StaticCheckEq(span, product) != af::TriBool::kTrue;
}

// allow_non_overlapping_permuted：行主序单调与转置稠密（倍数链）证明均失败后，是否再按
// stride 升序逐维跨度检查证明非重叠（转置 + 切片间隙复合视图，如 gather 轴位于逻辑 dim0
// 且其余轴为非稠密切片）。该布局仅 SIMT 直读 GM 逐元素按 strides 寻址可安全消费，SIMD 的
// UB staging 与 SK workspace 的 store 段按行主序批量搬运，未验证前不得放行。
af::Status ClassifyIndirectLoadLayout(const LogicalTensorView &logical, IndirectLoadTensorLayout &layout,
                                      bool allow_non_overlapping_zero_stride = false,
                                      bool allow_transposed_zero_stride_broadcast = false,
                                      bool allow_non_overlapping_permuted = false);
af::Status ValidateIndirectLoadOutputLayout(const LogicalTensorView &output);
// 判断 load 的物理视图是否与输出逻辑视图覆盖同一 dense 连续区域（语义等价）：
// 1) load 视图各有效轴（size!=1 且 stride!=0）的 stride 满足后缀乘积连续性；
// 2) 所有有效轴 sizes 的乘积与输出视图 sizes 乘积符号相等。
// 满足时 load 的线性偏移与 output_index 相同，可直接使用线性偏移，无需坐标重建。
// 调度会把普通节点视图 merge/split 到模板轴空间（如 outer 被拆为
// [s3*s4*s5/Tb, Tb]），符号级全等比较会漏判这类等价视图。
bool IsDenseEquivalentView(const LogicalTensorView &load_view, const LogicalTensorView &output_view);
af::Status ClassifyIndirectLoadStoreTarget(const std::vector<af::Expression> &sizes,
                                           const std::vector<af::Expression> &strides, const af::Expression &offset,
                                           IndirectLoadStoreKind &kind);
}  // namespace ascgen_utils::indirect_load

#endif  // AUTOFUSE_COMMON_INDIRECT_LOAD_LAYOUT_H
