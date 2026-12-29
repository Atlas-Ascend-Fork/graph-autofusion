/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_layout.h"
#include "indirect_load/indirect_load_lowering_metadata.h"
#include "indirect_load/indirect_load_simd_metadata.h"
#include "indirect_load/indirect_load_simt_group.h"
#include "indirect_load/indirect_load_simt_index_prepass.h"
#include "indirect_load/indirect_load_simt_metadata.h"
#include "indirect_load/indirect_load_simt_resource_model.h"
#include "indirect_load/indirect_load_template_attrs.h"

#include <algorithm>
#include <limits>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir_def.h"
#include "common/platform_context.h"
#include "common_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "schedule_result.h"
#include "utils/extern_math_util.h"

namespace ascgen_utils::indirect_load {
bool IsSymbolicExpr(const af::Expression &expr) {
  return !expr.IsConstExpr();
}

bool HasSymbolicExtent(const LogicalTensorView &view) {
  return std::any_of(view.sizes.begin(), view.sizes.end(), IsSymbolicExpr) ||
         std::any_of(view.strides.begin(), view.strides.end(), IsSymbolicExpr);
}

namespace {
constexpr char kTemplateOuterAxisAttr[] = "af.internal.indirect_load.outer_axis";
constexpr char kTemplateInnerAxisAttr[] = "af.internal.indirect_load.inner_axis";
constexpr char kTemplateInputInnerAxisAttr[] = "af.internal.indirect_load.input_inner_axis";
constexpr char kTemplateIndexInnerAxisAttr[] = "af.internal.indirect_load.index_inner_axis";
constexpr char kTemplateTileOuterAxisAttr[] = "af.internal.indirect_load.tile_outer_axis";
constexpr char kTemplateTileInnerAxisAttr[] = "af.internal.indirect_load.tile_inner_axis";
constexpr char kTemplateVectorizedAxesAttr[] = "af.internal.indirect_load.vectorized_axes";
constexpr char kTemplateSyntheticOuterAttr[] = "af.internal.indirect_load.synthetic_outer";
constexpr char kTemplateTileGroupElementsAttr[] = "af.internal.indirect_load.tile_group_elements";
constexpr char kSimdInputInnerAxisHintAttr[] = "af.internal.indirect_load.simd_input_inner_axis";
constexpr char kSimtGroupMemberAttr[] = "af.internal.indirect_load.simt_group_member";
constexpr char kSimtBoundaryFusionAttr[] = "af.internal.indirect_load.simt_boundary_fusion";
bool IsValidLogicalTensorView(const LogicalTensorView &view) {
  return !view.axis_ids.empty() && view.axis_ids.size() == view.sizes.size() &&
         view.axis_ids.size() == view.strides.size();
}

enum class TensorDimKind : int64_t { kIllegal, kZeroStride, kRegular };
TensorDimKind ClassifyTensorDim(const af::Expression &size, const af::Expression &stride) {
  if (af::SymbolicUtils::StaticCheckLe(size, af::sym::kSymbolZero) == af::TriBool::kTrue ||
      af::SymbolicUtils::StaticCheckLt(stride, af::sym::kSymbolZero) == af::TriBool::kTrue) {
    return TensorDimKind::kIllegal;
  }
  if (af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) == af::TriBool::kTrue) {
    return TensorDimKind::kZeroStride;
  }
  return TensorDimKind::kRegular;
}

bool TryClassifyDynamicShapeLayout(const LogicalTensorView &logical, IndirectLoadTensorLayout &layout) {
  // 动态判据见 HasSymbolicExtent（size 或 stride 含符号）：Inductor 动态图里 size 全为常量、仅 stride
  // 含符号的视图（如切片源张量的行距等于动态维），静态证明对符号 stride 一律 kUnknown，走静态流程
  // 会被判 kUnsupported；其非重叠性同样只能留到运行期，按动态视图处理（证不出即 kStrided）。
  if (!HasSymbolicExtent(logical)) {
    return false;
  }
  // A dynamic outer dimension does not prevent proving a compact zero-stride
  // view when all non-broadcast dimensions are contiguous. Preserve this
  // producer-side layout so Broadcast and its source use the same tensor view.
  bool has_zero_stride = false;
  af::Expression physical_span = af::sym::kSymbolOne;
  for (size_t dim = 0UL; dim < logical.sizes.size(); ++dim) {
    const auto dim_kind = ClassifyTensorDim(logical.sizes[dim], logical.strides[dim]);
    if (dim_kind == TensorDimKind::kIllegal) {
      return false;
    }
    if (dim_kind == TensorDimKind::kZeroStride) {
      layout.physical_repeats[dim] = af::sym::kSymbolOne;
      has_zero_stride = true;
    }
  }
  if (has_zero_stride) {
    physical_span = af::sym::kSymbolOne;
    for (size_t index = logical.sizes.size(); index > 0UL; --index) {
      const size_t dim = index - 1UL;
      if (ClassifyTensorDim(logical.sizes[dim], logical.strides[dim]) == TensorDimKind::kZeroStride) {
        continue;
      }
      if (af::SymbolicUtils::StaticCheckEq(logical.strides[dim], physical_span) != af::TriBool::kTrue) {
        layout.kind = IndirectLoadLayoutKind::kStrided;
        return true;
      }
      physical_span = physical_span + (logical.sizes[dim] - af::sym::kSymbolOne) * logical.strides[dim];
    }
    layout.kind = IndirectLoadLayoutKind::kZeroStrideCompact;
    return true;
  }
  // 无零 stride 的动态视图与静态流程使用同一符号连续性判据证明 dense：证明成立时
  // dense facade（RegisterGather/GatherApi）的 kernel 参数全部为运行时表达式，
  // 动态 shape 可安全使用向量化 Gather；证明不成立（维间存在不可排除的物理间隙）
  // 时保持 kStrided，由 codegen 运行时推导 offsets。
  physical_span = af::sym::kSymbolOne;
  bool has_physical_gap = false;
  for (size_t index = logical.sizes.size(); index > 0UL; --index) {
    const size_t dim = index - 1UL;
    if (af::SymbolicUtils::StaticCheckLt(logical.strides[dim], physical_span) != af::TriBool::kFalse) {
      layout.kind = IndirectLoadLayoutKind::kStrided;
      return true;
    }
    has_physical_gap =
        has_physical_gap || af::SymbolicUtils::StaticCheckEq(logical.strides[dim], physical_span) != af::TriBool::kTrue;
    physical_span = physical_span + (logical.sizes[dim] - af::sym::kSymbolOne) * logical.strides[dim];
  }
  layout.kind = has_physical_gap ? IndirectLoadLayoutKind::kStrided : IndirectLoadLayoutKind::kDense;
  return true;
}

// 转置稠密视图检测：存在轴排列使行主序稠密链精确衔接（每层 stride 等于已覆盖跨度）
// 时，视图物理非重叠且完整覆盖底层数据，仅逻辑轴序非行主序，判 kStrided（与动态
// 分支对动态形状统一判 kStrided 的语义一致；kDense 要求轴序与物理序一致，不适用）。
// 链按 stride 值唯一吸收：歧义只会出现在重叠视图（链必断，正确拒绝）；退化轴
// （size==1）单元素，任意位置入链。stride 互质的混洗（如 [2,3] strides=[3,2]）
// 每维跨步、不在倍数链内，维持拒绝。
// 转置稠密（倍数链）证明：非退化轴 strides 构成完整倍数链即非重叠；退化轴（size==1）
// 单元素扫尾。零步长广播轴（size>1, stride==0）物理上单元素重复读，非重叠，仅在调用方
// 允许（SIMT 直读 GM，无 UB 批量搬运假设）时同样扫尾并置 physical_repeats[dim]=1；
// SIMD staging 与 SK workspace 的 store 段按行主序批量搬运，不允许时该轴无法入链、证明失败。
bool TryClassifyTransposedDenseLayout(const LogicalTensorView &logical, IndirectLoadTensorLayout &layout,
                                      bool allow_zero_stride_broadcast) {
  const size_t rank = logical.sizes.size();
  std::vector<bool> used(rank, false);
  af::Expression expected = af::sym::kSymbolOne;
  for (;;) {
    // 非退化轴优先入链并推进已覆盖跨度；退化轴随后扫尾（不改变链）。
    bool progressed = false;
    for (size_t dim = 0UL; dim < rank; ++dim) {
      if (used[dim] || af::SymbolicUtils::StaticCheckEq(logical.sizes[dim], af::ops::One) == af::TriBool::kTrue) {
        continue;
      }
      if (af::SymbolicUtils::StaticCheckEq(logical.strides[dim], expected) != af::TriBool::kTrue) {
        continue;
      }
      used[dim] = true;
      expected = af::sym::Mul(expected, logical.sizes[dim]);
      progressed = true;
    }
    if (!progressed) {
      break;
    }
  }
  for (size_t dim = 0UL; dim < rank; ++dim) {
    if (used[dim]) {
      continue;
    }
    if (af::SymbolicUtils::StaticCheckEq(logical.sizes[dim], af::ops::One) == af::TriBool::kTrue) {
      used[dim] = true;  // 退化轴（size==1）单元素，任意正 stride 均非重叠。
      continue;
    }
    // 零步长广播轴：与单调路径零步长维同语义（物理单元素重复读）。单调循环从内向外
    // 处理，可能在轮到更外侧零步长轴之前已提前进入本证明，因此此处必须显式置
    // physical_repeats（与 ClassifyIndirectLoadLayout 的零步长维处理幂等一致）。
    if (allow_zero_stride_broadcast &&
        af::SymbolicUtils::StaticCheckEq(logical.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      used[dim] = true;
      layout.physical_repeats[dim] = af::sym::kSymbolOne;
      continue;
    }
  }
  if (!std::all_of(used.begin(), used.end(), [](bool dim_used) { return dim_used; })) {
    return false;
  }
  layout.kind = IndirectLoadLayoutKind::kStrided;
  return true;
}

// 在未吸收维中选出 stride 可证最小的维度（min_dim 为出参，无未吸收维时置 rank）。
// 并列最小仅接受 stride 可证相等（第二个随后必然因 stride < 已覆盖跨度判重叠）；
// 两维互不可比且不可证相等时无法确定吸收序，返回 false。
bool SelectMinStrideDim(const LogicalTensorView &logical, const std::vector<bool> &used, size_t &min_dim) {
  const size_t rank = logical.sizes.size();
  min_dim = rank;
  for (size_t dim = 0UL; dim < rank; ++dim) {
    if (used[dim]) {
      continue;
    }
    bool is_min = true;
    for (size_t other = 0UL; other < rank && is_min; ++other) {
      is_min = other == dim || used[other] ||
               af::SymbolicUtils::StaticCheckLt(logical.strides[other], logical.strides[dim]) != af::TriBool::kTrue;
    }
    if (!is_min) {
      continue;
    }
    if (min_dim != rank &&
        af::SymbolicUtils::StaticCheckEq(logical.strides[dim], logical.strides[min_dim]) != af::TriBool::kTrue) {
      return false;
    }
    min_dim = dim;
  }
  return true;
}

// 转置 + 间隙（切片）复合视图的非重叠证明：按 stride 升序逐维吸收，每维仅要求 stride >=
// 已覆盖跨度（不要求稠密衔接），故同时不受逻辑轴序与物理间隙限制，是倍数链证明的放宽。
// 切片只缩小 size 不改变 stride，strides 编码的是原张量维度结构，倍数链必然断裂（如
// (71,51,51,20)/strides=[1,276900,2769,71]）；按升序 1→71→2769→276900 逐维跨度检查
// 可严格证明非重叠：吸收第 k 维时其 size 个副本起点间距 >= 已覆盖跨度，彼此及与历史
// 区域均不相交。退化轴（size==1）与零步长广播轴的扫尾语义同倍数链证明。
// 未吸收维中 stride 序不可静态证明（两维互不可比且不可证相等）时无法确定吸收序，保守拒绝。
bool TryClassifyNonOverlappingPermutedLayout(const LogicalTensorView &logical, IndirectLoadTensorLayout &layout,
                                             bool allow_zero_stride_broadcast) {
  const size_t rank = logical.sizes.size();
  std::vector<bool> used(rank, false);
  for (size_t dim = 0UL; dim < rank; ++dim) {
    const auto dim_kind = ClassifyTensorDim(logical.sizes[dim], logical.strides[dim]);
    if (dim_kind == TensorDimKind::kIllegal) {
      return false;
    }
    if (af::SymbolicUtils::StaticCheckEq(logical.sizes[dim], af::ops::One) == af::TriBool::kTrue) {
      used[dim] = true;  // 退化轴（size==1）单元素，任意非负 stride 均非重叠。
    } else if (dim_kind == TensorDimKind::kZeroStride) {
      if (!allow_zero_stride_broadcast) {
        return false;
      }
      used[dim] = true;
      layout.physical_repeats[dim] = af::sym::kSymbolOne;  // 物理单元素重复读。
    }
  }
  af::Expression physical_span = af::sym::kSymbolOne;
  // 每轮吸收一个非退化维，至多 rank 轮；循环条件保证退出，未吸收维耗尽时提前结束。
  for (size_t remaining = rank; remaining > 0UL; --remaining) {
    size_t min_dim = 0UL;
    if (!SelectMinStrideDim(logical, used, min_dim)) {
      return false;
    }
    if (min_dim == rank) {
      break;
    }
    if (af::SymbolicUtils::StaticCheckLt(logical.strides[min_dim], physical_span) != af::TriBool::kFalse) {
      return false;
    }
    physical_span = physical_span + (logical.sizes[min_dim] - af::sym::kSymbolOne) * logical.strides[min_dim];
    used[min_dim] = true;
  }
  layout.kind = IndirectLoadLayoutKind::kStrided;
  return true;
}

bool IsValidTensorLayout(const IndirectLoadTensorLayout &layout) {
  return IsValidLogicalTensorView(layout) && layout.kind != IndirectLoadLayoutKind::kUnsupported &&
         layout.physical_repeats.size() == layout.sizes.size();
}

TemplateAxes ReadTemplateAxes(const af::AscNodePtr &node) {
  TemplateAxes axes;
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return axes;
  }
  const auto op_desc = node->GetOpDesc();
  axes.outer_axis = op_desc->TryGetExtAttr(kTemplateOuterAxisAttr, static_cast<int64_t>(af::kIdNone));
  axes.inner_axis = op_desc->TryGetExtAttr(kTemplateInnerAxisAttr, static_cast<int64_t>(af::kIdNone));
  axes.input_inner_axis = op_desc->TryGetExtAttr(kTemplateInputInnerAxisAttr, static_cast<int64_t>(af::kIdNone));
  axes.index_inner_axis = op_desc->TryGetExtAttr(kTemplateIndexInnerAxisAttr, static_cast<int64_t>(af::kIdNone));
  axes.tile_outer_axis = op_desc->TryGetExtAttr(kTemplateTileOuterAxisAttr, static_cast<int64_t>(af::kIdNone));
  axes.tile_inner_axis = op_desc->TryGetExtAttr(kTemplateTileInnerAxisAttr, static_cast<int64_t>(af::kIdNone));
  axes.vectorized_axes = op_desc->TryGetExtAttr(kTemplateVectorizedAxesAttr, std::vector<af::AxisId>{});
  axes.synthetic_outer = op_desc->TryGetExtAttr(kTemplateSyntheticOuterAttr, false);
  axes.tile_group_elements = op_desc->TryGetExtAttr(kTemplateTileGroupElementsAttr, static_cast<int64_t>(0));
  return axes;
}

TemplateRole GetAnnotatedTemplateRole(const af::AscNodePtr &node) {
  if (node == nullptr) {
    return TemplateRole::kNone;
  }
  return static_cast<TemplateRole>(::ascir::GetTemplateRoleOrDefault(*node, static_cast<int64_t>(TemplateRole::kNone)));
}

TemplateBehavior GetBehavior(TemplateRole role) {
  TemplateBehavior behavior;
  switch (role) {
    case TemplateRole::kSimdInputPre:
    case TemplateRole::kSimdInputPreStridedUbPath:
    case TemplateRole::kSimdIndexPre:
      behavior.excludes_tiling_group = true;
      behavior.preserves_vectorized_axis = true;
      break;
    case TemplateRole::kSimtInputBoundary:
    case TemplateRole::kSimtDirectGmBoundary:
    case TemplateRole::kSimtInlineTransform:
      behavior.skips_main_schedule_tiling = true;
      behavior.skips_api_emit = true;
      behavior.uses_direct_gm_pipeline = true;
      behavior.preserves_vectorized_axis = true;
      break;
    case TemplateRole::kSimtFanoutBranch:
      behavior.skips_main_schedule_tiling = true;
      behavior.skips_api_emit = true;
      behavior.skips_ub_lifecycle = true;
      behavior.uses_direct_gm_pipeline = true;
      behavior.preserves_vectorized_axis = true;
      break;
    case TemplateRole::kSimtOp:
      behavior.uses_direct_gm_pipeline = true;
      behavior.skips_ub_lifecycle = true;
      behavior.preserves_vectorized_axis = true;
      break;
    case TemplateRole::kSkInputBoundary:
      behavior.skips_main_schedule_tiling = true;
      behavior.skips_api_emit = true;
      behavior.preserves_vectorized_axis = true;
      break;
    default:
      break;
  }
  return behavior;
}

struct PostReduceChain {
  af::AscNodePtr input_producer;
  af::AscNodePtr reduce;
};

PostReduceChain FindPostReduceChain(const af::AscNodePtr &node) {
  if (node == nullptr) {
    return {};
  }
  std::vector<af::AscNodePtr> pending;
  std::unordered_set<af::AscNode *> visited;
  for (const auto &out_node : node->GetOutDataNodes()) {
    const auto out_asc_node = std::dynamic_pointer_cast<af::AscNode>(out_node);
    if (out_asc_node != nullptr && visited.emplace(out_asc_node.get()).second) {
      pending.emplace_back(out_asc_node);
    }
  }

  af::AscNodePtr reduce;
  for (size_t index = 0UL; index < pending.size(); ++index) {
    const auto current = pending[index];
    if (current->attr.api.compute_type == af::ComputeType::kComputeReduce) {
      if (reduce == nullptr) {
        reduce = current;
      }
      // 不在 Reduce 处截断：继续遍历 Reduce 下游的 Broadcast/Elementwise，
      // 使串行 R1→Broadcast→Elementwise→R2 仍由现有 post-reduce lowering
      // 看到首个 Reduce；后续 Reduce 由普通调度链执行，不新增专用 Norm API。
    }
    for (const auto &out_node : current->GetOutDataNodes()) {
      const auto out_asc_node = std::dynamic_pointer_cast<af::AscNode>(out_node);
      if (out_asc_node != nullptr && visited.emplace(out_asc_node.get()).second) {
        pending.emplace_back(out_asc_node);
      }
    }
  }
  if (reduce == nullptr) {
    return {};
  }
  return {GetInputProducer(reduce, 0UL), reduce};
}
}  // namespace

TemplateRole GetTemplateRole(const af::AscNodePtr &node) {
  return GetAnnotatedTemplateRole(node);
}

TemplateBehavior GetTemplateBehavior(const af::AscNodePtr &node) {
  const TemplateRole role = GetTemplateRole(node);
  TemplateBehavior behavior = GetBehavior(role);
  // 边界化与 post-Reduce 共用同一复位机制（发现性驱动的逐 tile 非提升）：value 走 UB
  // 局部目标后本就非 direct-GM，FindIndirectLoadOpCall(require_direct_gm) 不可发现，
  // 循环体内逐 tile 发射；skips_ub_lifecycle 同步清零使通用 AllocOutputs 接管 value
  // tensor 的声明（reg 侧显式 TensorAlloc 跳过，防重定义）。
  if (role == TemplateRole::kSimtOp && (GetPostReduceConsumer(node) != nullptr || IsSimtBoundaryFusion(node))) {
    behavior = {};
    behavior.excludes_tiling_group = true;
  }
  behavior.skips_input_lifecycle = node != nullptr && af::ops::IsOps<af::ascir_op::IndirectLoad>(node) &&
                                   ::ascir::GetTemplateIdOrDefault(*node) == ::ascir::TemplateId::kIndirectLoadSimt;
  return behavior;
}

af::AscNodePtr GetOnlyOutputConsumer(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOutDataNodesSize() != 1UL) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<af::AscNode>(*node->GetOutDataNodes().begin());
}

ascir::TensorId FindSkippedChainResultTensor(const af::AscNodePtr &root) {
  if (root == nullptr || root->outputs().empty()) {
    return af::kIdNone;
  }
  std::vector<af::AscNodePtr> pending{root};
  std::unordered_set<af::AscNode *> visited;
  ascir::TensorId result = root->outputs()[0]->attr.mem.tensor_id;
  for (size_t i = 0UL; i < pending.size(); ++i) {
    const auto &node = pending[i];
    if (node == nullptr || !visited.emplace(node.get()).second || node->outputs().empty()) {
      continue;
    }
    result = node->outputs()[0]->attr.mem.tensor_id;
    bool has_skipped_consumer = false;
    for (const auto &out_node : node->GetOutDataNodes()) {
      const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
      if (consumer == nullptr) {
        continue;
      }
      const auto behavior = GetTemplateBehavior(consumer);
      if (behavior.skips_api_emit) {
        has_skipped_consumer = true;
        pending.emplace_back(consumer);
      }
    }
    if (!has_skipped_consumer) {
      return result;
    }
  }
  return result;
}

af::AscNodePtr GetPostReduceConsumer(const af::AscNodePtr &node) {
  return FindPostReduceChain(node).reduce;
}

af::AscNodePtr GetPostReduceInputProducer(const af::AscNodePtr &node) {
  return FindPostReduceChain(node).input_producer;
}

namespace {
// 归约后尾链闭包：Reduce 自身及其全部下游节点。
void CollectPostReduceTailNodes(const af::AscNodePtr &reduce, std::unordered_set<const af::AscNode *> &tail) {
  std::vector<af::AscNodePtr> tail_nodes{reduce};
  for (size_t i = 0UL; i < tail_nodes.size(); ++i) {
    const auto current = tail_nodes[i];
    if (!tail.emplace(current.get()).second) {
      continue;
    }
    for (const auto &out : current->GetOutDataNodes()) {
      const auto next = std::dynamic_pointer_cast<af::AscNode>(out);
      if (next != nullptr) {
        tail_nodes.emplace_back(next);
      }
    }
  }
}
}  // namespace

af::AscNodePtr GetSimtPostReduceLocalProducer(const af::AscNodePtr &node) {
  const auto chain = FindPostReduceChain(node);
  const auto reduce = chain.reduce;
  const auto input_producer = chain.input_producer;
  if (reduce == nullptr) {
    return nullptr;
  }
  // Materialize the shared pre-reduction value when the normalization tail
  // consumes it as well. A scalar evaluator cannot expose intermediate values
  // through the single UB target reserved for the reduction input.
  std::unordered_set<const af::AscNode *> tail;
  CollectPostReduceTailNodes(reduce, tail);
  auto local_producer = input_producer;
  auto boundary = input_producer;
  while (boundary != nullptr && boundary != node) {
    for (const auto &out : boundary->GetOutDataNodes()) {
      const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out);
      if (consumer != nullptr && consumer != reduce && tail.count(consumer.get()) != 0UL) {
        local_producer = boundary;
      }
    }
    const auto producer = GetInputProducer(boundary, 0UL);
    bool same_producer = producer != nullptr;
    for (size_t i = 1UL; i < boundary->inputs.Size() && same_producer; ++i) {
      same_producer = GetInputProducer(boundary, i) == producer;
    }
    if (!same_producer) {
      break;
    }
    boundary = producer;
  }
  return local_producer;
}

bool IsSimtValueConsumedByPostReduceTail(const af::AscNodePtr &node) {
  const auto reduce = GetPostReduceConsumer(node);
  if (node == nullptr || reduce == nullptr) {
    return false;
  }
  std::unordered_set<const af::AscNode *> tail;
  CollectPostReduceTailNodes(reduce, tail);
  for (const auto &out : node->GetOutDataNodes()) {
    const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out);
    if (consumer != nullptr && consumer != reduce && tail.count(consumer.get()) != 0UL) {
      return true;
    }
  }
  return false;
}

bool ShouldSkipTpipeTensorCollection(const af::AscNodePtr &node) {
  const TemplateBehavior behavior = GetTemplateBehavior(node);
  const af::AscNodePtr consumer = GetOnlyOutputConsumer(node);
  if (!(behavior.skips_api_emit || behavior.skips_ub_lifecycle)) {
    return false;
  }
  // 豁免1：kSimtInlineTransform 的唯一消费者是 Reduce，其输出需进入 tpipe。
  if (GetTemplateRole(node) == TemplateRole::kSimtInlineTransform && consumer != nullptr &&
      consumer->attr.api.compute_type == af::ComputeType::kComputeReduce) {
    return false;
  }
  // 豁免2：post-Reduce 输出重定向的目标节点（post-Reduce 输入生产者链末端），
  // 其输出 tensor 会被 IndirectLoad 的 outputs[0].id 重定向引用，
  // RegisterApiCallOutputs 需要从 tpipe 取到该 tensor，必须收集。
  const auto owner_graph = node->GetOwnerComputeGraph();
  if (owner_graph != nullptr) {
    for (const auto &graph_node : owner_graph->GetDirectNode()) {
      const auto candidate = std::dynamic_pointer_cast<af::AscNode>(graph_node);
      if (candidate == nullptr || !af::ops::IsOps<af::ascir_op::IndirectLoad>(candidate)) {
        continue;
      }
      const auto post_reduce_producer = GetSimtPostReduceLocalProducer(candidate);
      if (post_reduce_producer != nullptr && post_reduce_producer->GetName() == node->GetName()) {
        return false;
      }
    }
  }
  // 豁免3：SIMT 组成员（kSimtOp + 组员标记）的输出即成员 value 的 UB 局部目标——
  // 调度期已按真实 UB buffer/queue 分配（与同 buffer 其他租户共用，不新增分配），
  // fused GenerateSimt 按 target_tensor_id 从 tpipe 取该张量，L3 归并链的扇出向量
  // 代码亦经 tpipe 解析输入，必须收集。kSimtOp + post-Reduce 形态已由 GetTemplateBehavior
  // 清 skip 覆盖（组路径无 post-Reduce 时依赖本豁免）；单 gather IL 无组员标记不受影响。
  if (af::ops::IsOps<af::ascir_op::IndirectLoad>(node) && GetTemplateRole(node) == TemplateRole::kSimtOp &&
      IsSimtGroupMember(node)) {
    return false;
  }
  return true;
}

af::Status InheritTemplateRoleIfIL(af::AscGraph &graph, const std::string &vf_node_name, const af::AscNodePtr &src) {
  GE_ASSERT_NOTNULL(src);
  if (GetTemplateRole(src) == TemplateRole::kNone) {
    return af::SUCCESS;
  }
  auto vf_node = graph.FindNode(vf_node_name.c_str());
  GE_ASSERT_NOTNULL(vf_node, "IndirectLoad: cannot find new VectorFunc node %s.", vf_node_name.c_str());
  GE_ASSERT_SUCCESS(::ascir::SetTemplateRole(vf_node, ::ascir::GetTemplateRoleOrDefault(*src)));
  return af::SUCCESS;
}

af::Status SetTemplateRole(const af::AscNodePtr &node, TemplateRole role) {
  return ::ascir::SetTemplateRole(node, static_cast<int64_t>(role));
}

af::Status SetTemplateAxes(const af::AscNodePtr &node, const TemplateAxes &axes) {
  GE_ASSERT_NOTNULL(node);
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateOuterAxisAttr, static_cast<int64_t>(axes.outer_axis)),
                 "Set IndirectLoad outer axis failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateInnerAxisAttr, static_cast<int64_t>(axes.inner_axis)),
                 "Set IndirectLoad inner axis failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateInputInnerAxisAttr, static_cast<int64_t>(axes.input_inner_axis)),
                 "Set IndirectLoad input inner axis failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateIndexInnerAxisAttr, static_cast<int64_t>(axes.index_inner_axis)),
                 "Set IndirectLoad index inner axis failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateTileOuterAxisAttr, static_cast<int64_t>(axes.tile_outer_axis)),
                 "Set IndirectLoad tile outer axis failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateTileInnerAxisAttr, static_cast<int64_t>(axes.tile_inner_axis)),
                 "Set IndirectLoad tile inner axis failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateVectorizedAxesAttr, axes.vectorized_axes),
                 "Set IndirectLoad vectorized axes failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateSyntheticOuterAttr, axes.synthetic_outer),
                 "Set IndirectLoad synthetic outer failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateTileGroupElementsAttr, axes.tile_group_elements),
                 "Set IndirectLoad tile group elements failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

af::Status GetTemplateAxes(const af::AscNodePtr &node, TemplateAxes &axes) {
  GE_ASSERT_NOTNULL(node);
  axes = ReadTemplateAxes(node);
  GE_ASSERT_TRUE(axes.outer_axis != af::kIdNone, "IndirectLoad template axes are missing, node = %s",
                 node->GetNamePtr());
  return af::SUCCESS;
}

af::Status SetTemplateLogicalView(const af::AscNodePtr &node, const TemplateLogicalView &view) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_TRUE(
      IsValidTensorLayout(view.input) && IsValidTensorLayout(view.index) && IsValidLogicalTensorView(view.output),
      "IndirectLoad logical view is invalid, node = %s", node->GetNamePtr());
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kTemplateLogicalViewAttr, view), "Set IndirectLoad logical view failed, node = %s",
                 node->GetNamePtr());
  return af::SUCCESS;
}

af::Status GetTemplateLogicalView(const af::AscNodePtr &node, TemplateLogicalView &view) {
  GE_ASSERT_NOTNULL(node);
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  view = op_desc->TryGetExtAttr(kTemplateLogicalViewAttr, TemplateLogicalView{});
  GE_ASSERT_TRUE(
      IsValidTensorLayout(view.input) && IsValidTensorLayout(view.index) && IsValidLogicalTensorView(view.output),
      "IndirectLoad logical view is missing or invalid, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

af::Status SetIndirectLoadAccessInfo(const af::AscNodePtr &node, const IndirectLoadAccessInfo &info) {
  GE_ASSERT_NOTNULL(node);
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kAccessInfoAttr, info), "Set IndirectLoad access info failed, node = %s",
                 node->GetNamePtr());
  return af::SUCCESS;
}

af::Status GetIndirectLoadAccessInfo(const af::AscNodePtr &node, IndirectLoadAccessInfo &info) {
  GE_ASSERT_NOTNULL(node);
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  info = op_desc->TryGetExtAttr(kAccessInfoAttr, IndirectLoadAccessInfo{});
  return af::SUCCESS;
}

af::Status SetLoweringMetadata(const af::AscNodePtr &node, const IndirectLoadLoweringMetadata &metadata) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_TRUE(metadata.version == 1U && metadata.axis >= 0L && metadata.outer_axis != af::kIdNone,
                 "IndirectLoad lowering metadata is invalid, node = %s", node->GetNamePtr());
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kLoweringMetadataAttr, metadata),
                 "Set IndirectLoad lowering metadata failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

af::Status GetLoweringMetadata(const af::AscNodePtr &node, IndirectLoadLoweringMetadata &metadata) {
  GE_ASSERT_NOTNULL(node);
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  metadata = op_desc->TryGetExtAttr(kLoweringMetadataAttr, IndirectLoadLoweringMetadata{});
  GE_ASSERT_TRUE(metadata.version == 1U && metadata.axis >= 0L && metadata.outer_axis != af::kIdNone,
                 "IndirectLoad lowering metadata is missing or invalid, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

bool HasLoweringMetadata(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return false;
  }
  const auto metadata = node->GetOpDesc()->TryGetExtAttr(kLoweringMetadataAttr, IndirectLoadLoweringMetadata{});
  return metadata.version == 1U && metadata.axis >= 0L && metadata.outer_axis != af::kIdNone;
}

namespace {
bool GetIndirectLoadFlag(const af::AscNodePtr &node, const char *name) {
  if (node == nullptr || node->attr.ir_attr == nullptr) {
    return false;
  }
  bool enabled = false;
  (void)node->attr.ir_attr->GetAttrValue(name, enabled);
  return enabled;
}

bool HasIndirectLoadFlag(const af::AscNodePtr &node, const char *name) {
  if (GetIndirectLoadFlag(node, name)) {
    return true;
  }
  if (!IsSimtFusedPrimary(node)) {
    return false;
  }
  const auto owner_graph = node->GetOwnerComputeGraph();
  if (owner_graph == nullptr) {
    return false;
  }
  // 成员节点名是跨图副本稳定的唯一可信引用（与 GenerateSimt 成员收集同一寻址方式）。
  for (const auto &member_name : GetSimtFusedMemberNames(node)) {
    const auto member = std::dynamic_pointer_cast<af::AscNode>(owner_graph->FindNode(member_name.c_str()));
    if (GetIndirectLoadFlag(member, name)) {
      return true;
    }
  }
  return false;
}
}  // namespace

bool GetNegativeIndexSupport(const af::AscNodePtr &node) {
  return GetIndirectLoadFlag(node, kNegativeIndexSupportAttr);
}

bool GetNeedCheckBound(const af::AscNodePtr &node) {
  return GetIndirectLoadFlag(node, kNeedCheckBoundAttr);
}

bool HasIndirectLoadNegativeSupport(const af::AscNodePtr &node) {
  return HasIndirectLoadFlag(node, kNegativeIndexSupportAttr);
}

bool HasIndirectLoadNeedCheckBound(const af::AscNodePtr &node) {
  return HasIndirectLoadFlag(node, kNeedCheckBoundAttr);
}

namespace {
af::Expression ProductFrom(const LogicalTensorView &view, size_t begin) {
  af::Expression product = af::sym::kSymbolOne;
  for (size_t index = begin; index < view.sizes.size(); ++index) {
    product = product * view.sizes[index];
  }
  return product;
}

// Verifies that the suffix after axis_index is contiguous.  When skip_zero_stride is set,
// zero-stride (broadcast) dimensions are ignored by the stride chain.  has_payload reports
// whether any suffix dimension carries data; axis_stride receives the dense stride of the
// axis dimension on success.
bool IsContiguousSuffixImpl(const LogicalTensorView &view, size_t axis_index, bool skip_zero_stride, bool &has_payload,
                            af::Expression &axis_stride) {
  has_payload = false;
  if (axis_index >= view.sizes.size()) {
    return false;
  }
  af::Expression expected_stride = af::sym::kSymbolOne;
  for (size_t index = view.sizes.size(); index > axis_index + 1UL; --index) {
    const size_t dim = index - 1UL;
    if (skip_zero_stride &&
        af::SymbolicUtils::StaticCheckEq(view.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    if (af::SymbolicUtils::StaticCheckEq(view.strides[dim], expected_stride) != af::TriBool::kTrue) {
      return false;
    }
    has_payload = true;
    expected_stride = expected_stride + (view.sizes[dim] - af::sym::kSymbolOne) * view.strides[dim];
  }
  axis_stride = expected_stride;
  return true;
}

// [动态 shape 步长正性·稠密等式证据] gather 轴步长的正性判定：优先独立证明 stride > 0；
// 证不出时接受「轴步长 == 后缀稠密积」的等式证据（由调用点的连续性链复证）。shape 维度
// 语义非负，等式成立时负步长不可达；步长为 0 仅当某后缀 size 为 0（空轴），该后缀迭代
// 空间为空、行寻址不实例化，运行语义自守恒。动态 sizevar 无正性公理，StaticCheckGt 恒为
// kUnknown——历史上一票否决 embedding_like / IsSimdEmbeddingAccess，使动态 embedding 图
// （前端产出符号步长视图，如 strides=[ks2, 1]）整体失去 SIMT 结构化通道（同图静态可得
// 行向量化 kernel，动态退化为逐元素标量）；静态图 Gt(0) 通常直接可证，行为不变。等式
// 不可证时维持保守拒绝；负步长/非正 size 由布局分类 ClassifyTensorDim 上游已判
// kIllegal、无法到达此处，不依赖本函数兜底。
bool IsAxisStrideProvablyPositive(const af::Expression &axis_stride, const af::Expression &dense_stride) {
  return af::SymbolicUtils::StaticCheckGt(axis_stride, af::sym::kSymbolZero) == af::TriBool::kTrue ||
         af::SymbolicUtils::StaticCheckEq(axis_stride, dense_stride) == af::TriBool::kTrue;
}

bool IsContiguousSuffix(const LogicalTensorView &view, size_t axis_index) {
  bool has_payload = false;
  af::Expression axis_stride;
  return IsContiguousSuffixImpl(view, axis_index, false, has_payload, axis_stride);
}

bool IsContiguousPayloadSuffix(const LogicalTensorView &view, size_t axis_index) {
  bool has_payload = false;
  af::Expression axis_stride;
  return IsContiguousSuffixImpl(view, axis_index, true, has_payload, axis_stride);
}

bool HasZeroStrideOnInputPayload(const LogicalTensorView &input, const LogicalTensorView &index, size_t axis_index) {
  bool has_payload = false;
  af::Expression axis_stride;
  if (input.sizes.size() != index.sizes.size() ||
      !IsContiguousSuffixImpl(input, axis_index, true, has_payload, axis_stride)) {
    return false;
  }
  if (!has_payload) {
    return false;
  }
  for (size_t dim = axis_index + 1UL; dim < input.sizes.size(); ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(input.strides[dim], af::sym::kSymbolZero) != af::TriBool::kTrue &&
        af::SymbolicUtils::StaticCheckEq(index.strides[dim], af::sym::kSymbolZero) != af::TriBool::kTrue) {
      return false;
    }
  }
  return true;
}

bool IsPayloadInvariantView(const af::AscTensorAttr &source_attr, const LogicalTensorView &input,
                            const LogicalTensorView &index, size_t axis_index) {
  if (source_attr.axis.size() != source_attr.repeats.size() || source_attr.axis.size() != source_attr.strides.size()) {
    return false;
  }
  for (size_t dim = axis_index + 1UL; dim < index.axis_ids.size(); ++dim) {
    // Only dimensions that carry the gathered payload need an invariant index.
    // Other dimensions may legitimately enumerate independent lookups (for
    // example the sequence axis in [B, D, S] embedding views).
    if (af::SymbolicUtils::StaticCheckEq(input.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    const auto source_axis = std::find(source_attr.axis.begin(), source_attr.axis.end(), index.axis_ids[dim]);
    if (source_axis == source_attr.axis.end()) {
      return false;
    }
    const size_t source_dim = static_cast<size_t>(std::distance(source_attr.axis.begin(), source_axis));
    const auto &source_size = source_attr.repeats[source_dim];
    const auto &source_stride = source_attr.strides[source_dim];
    if (af::SymbolicUtils::StaticCheckEq(source_stride, af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    if (af::SymbolicUtils::StaticCheckGt(source_size, af::sym::kSymbolOne) != af::TriBool::kFalse) {
      return false;
    }
  }
  return true;
}

bool IsIndexPayloadInvariantFromSources(const af::AscNodePtr &indirect_load, const LogicalTensorView &input,
                                        const LogicalTensorView &index, size_t axis_index) {
  // A converged index requires at least one payload axis after the gather axis.
  // With an axis-last gather, an empty suffix would otherwise vacuously pass the invariant check.
  if (axis_index + 1UL >= index.axis_ids.size()) {
    return false;
  }
  const af::AscNodePtr root = GetInputProducer(indirect_load, kIndexTensorIndex);
  if (root == nullptr) {
    return false;
  }
  std::vector<af::AscNodePtr> pending{root};
  std::unordered_set<const af::AscNode *> visited;
  bool saw_source = false;
  for (size_t cursor = 0UL; cursor < pending.size(); ++cursor) {
    const af::AscNodePtr node = pending[cursor];
    if (node == nullptr || !visited.emplace(node.get()).second) {
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Scalar>(node) || af::ops::IsOps<af::ascir_op::ScalarData>(node)) {
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Load>(node)) {
      const auto outputs = node->outputs();
      if (outputs.empty() || outputs.front() == nullptr ||
          !IsPayloadInvariantView(outputs.front()->attr, input, index, axis_index)) {
        return false;
      }
      saw_source = true;
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Data>(node)) {
      const auto outputs = node->outputs();
      if (!outputs.empty() && outputs.front() != nullptr && !outputs.front()->attr.axis.empty()) {
        if (!IsPayloadInvariantView(outputs.front()->attr, input, index, axis_index)) {
          return false;
        }
        saw_source = true;
      }
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::IndirectLoad>(node)) {
      return false;
    }
    for (size_t input_index = 0UL; input_index < node->inputs.Size(); ++input_index) {
      pending.emplace_back(GetInputProducer(node, input_index));
    }
  }
  return saw_source;
}

bool IsSimdEmbeddingAccess(const TemplateLogicalView &logical_view, const IndirectLoadAccessInfo &info) {
  const size_t rank = logical_view.input.sizes.size();
  if (info.kind != IndirectLoadAccessInfo::Kind::kEmbeddingLike || rank < 2UL ||
      logical_view.index.sizes.size() != rank || logical_view.output.sizes.size() != rank || info.axis < 0L ||
      static_cast<size_t>(info.axis + 1L) >= rank) {
    return false;
  }
  const auto &input = logical_view.input;
  const auto &index = logical_view.index;
  const auto &output = logical_view.output;
  const size_t axis = static_cast<size_t>(info.axis);
  for (size_t dim = 0UL; dim < rank; ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(index.sizes[dim], output.sizes[dim]) != af::TriBool::kTrue) {
      return false;
    }
  }
  bool has_payload = false;
  af::Expression input_axis_stride;
  if (!IsContiguousSuffixImpl(input, axis, false, has_payload, input_axis_stride)) {
    return false;
  }
  for (size_t dim = axis + 1UL; dim < rank; ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(input.sizes[dim], output.sizes[dim]) != af::TriBool::kTrue) {
      return false;
    }
  }
  if (af::SymbolicUtils::StaticCheckEq(input.strides[axis], input_axis_stride) != af::TriBool::kTrue) {
    return false;
  }
  for (size_t dim = 0UL; dim < axis; ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(input.strides[dim], af::sym::kSymbolZero) != af::TriBool::kTrue &&
        af::SymbolicUtils::StaticCheckEq(input.sizes[dim], output.sizes[dim]) != af::TriBool::kTrue) {
      return false;
    }
  }
  return IsAxisStrideProvablyPositive(input.strides[axis], input_axis_stride);
}
}  // namespace

namespace {
// [访问分析辅助] Embedding-like 判定：gather 轴后必须存在非空且承载真实数据的
// payload 后缀（全零 stride 的广播后缀会使 payload 不变性证明空洞化），index 在
// payload 内轴零 stride（视图证据或源头回溯证据），input/output 后缀均连续且
// gather 轴步长静态可证为正。任一条件不满足即回落 generic。
bool IsEmbeddingLikeAccess(const af::AscNodePtr &node, const LogicalTensorView &input, const LogicalTensorView &index,
                           const LogicalTensorView &output, size_t rank, size_t axis_index,
                           bool input_suffix_has_payload, bool input_axis_stride_is_positive) {
  const bool has_payload_suffix = axis_index + 1UL < rank && input_suffix_has_payload;
  // 视图层证据（inner 轴零 stride）与源头回溯证据为「或」关系：点序输出即使值沿
  // payload 轴重复，其源视图仍可提供稠密性证明。
  const bool index_invariant_on_payload = HasZeroStrideOnInputPayload(input, index, axis_index) ||
                                          IsIndexPayloadInvariantFromSources(node, input, index, axis_index);
  return has_payload_suffix && index_invariant_on_payload && IsContiguousPayloadSuffix(input, axis_index) &&
         IsContiguousSuffix(output, axis_index) && input_axis_stride_is_positive;
}

// [访问分析辅助] 尾轴 gather 的整行窗口口径填充：SIMD dense facade 以外层坐标固定的
// 整行窗口为 staging 单位，供结构回退平局按真实 staging 经济性评分。仅窗口 stride
// 静态可证为正时填充（动态 stride 保守不启用）；index 沿 axis 维零 stride 时单窗口
// 仅 1 个有效 lookup，计 0 保持既有 SIMT 倾向。
void FillTailWindowMetrics(const LogicalTensorView &input, const LogicalTensorView &index,
                           const af::Expression &dtype_bytes, size_t rank, size_t axis_index,
                           bool input_axis_stride_is_positive, IndirectLoadAccessInfo &info) {
  if (axis_index + 1UL != rank || !input_axis_stride_is_positive) {
    return;
  }
  info.has_tail_window = true;
  info.window_bytes = input.sizes[axis_index] * input.strides[axis_index] * dtype_bytes;
  info.window_lookup_count =
      af::SymbolicUtils::StaticCheckEq(index.strides[axis_index], af::sym::kSymbolZero) == af::TriBool::kTrue
          ? af::sym::kSymbolZero
          : index.sizes[axis_index];
}
}  // namespace

// gather 轴之前各维的 index/input stride 全为 0（轴局部）时，取表
// 结果只取决于 gather 轴及其后各维坐标，不同取值共 gather 轴后缀积个。该积可静态确定、与策略
// 元数据的 OutputAxisSpan 一致且不超过 4KB 时，返回按 32B 对齐的缓存字节数，否则返回 0。
uint32_t CalcSimtGatherCacheBytes(const af::AscNodePtr &node) {
  IndirectLoadLoweringMetadata metadata;
  if (!HasLoweringMetadata(node) || GetLoweringMetadata(node, metadata) != af::SUCCESS) {
    return 0U;
  }
  const auto &policy = metadata.simt.policy;
  if (policy.policy != SimtAddressPolicy::kEmbedding && policy.policy != SimtAddressPolicy::kStrided) {
    return 0U;
  }
  const auto &sizes = metadata.logical_view.output.sizes;
  if (metadata.axis < 0L || static_cast<size_t>(metadata.axis) >= sizes.size() || policy.output_axis_span == 0ULL) {
    return 0U;
  }
  const uint64_t below_axis = (1ULL << static_cast<uint64_t>(metadata.axis)) - 1ULL;
  if (((policy.input_stride_mask | policy.index_stride_mask) & below_axis) != 0ULL) {
    return 0U;
  }
  if (node == nullptr) {
    return 0U;
  }
  af::Expression suffix = af::sym::kSymbolOne;
  for (size_t dim = static_cast<size_t>(metadata.axis); dim < sizes.size(); ++dim) {
    suffix = suffix * sizes[dim];
  }
  if (af::SymbolicUtils::StaticCheckEq(suffix, af::Symbol(static_cast<int64_t>(policy.output_axis_span))) !=
      af::TriBool::kTrue) {
    return 0U;
  }
  if (node->inputs().size() <= kInputTensorIndex) {
    return 0U;
  }
  const uint64_t bytes = policy.output_axis_span *
                         static_cast<uint64_t>(af::GetSizeByDataType(node->inputs()[kInputTensorIndex]->attr.dtype));
  // 输出总元素数不足不同取值个数的 4 倍（kGatherCacheMinReuse）时，填充缓存的取表次数与逐元素取表
  // 相当，不启用。
  constexpr int64_t kGatherCacheMinReuse = 4;
  af::Expression total = af::sym::kSymbolOne;
  for (const auto &size : sizes) {
    total = total * size;
  }
  if (af::SymbolicUtils::StaticCheckGe(total, af::Symbol(kGatherCacheMinReuse) * suffix) != af::TriBool::kTrue) {
    return 0U;
  }
  // 上限 4KB：动态 UB 按本口径预留，而缓存只在本核一次调用的形态下启用，预留不宜过大。
  constexpr uint64_t kGatherCacheUbLimit = 4096ULL;
  if (bytes == 0ULL || bytes > kGatherCacheUbLimit) {
    return 0U;
  }
  // 缓存按 32 字节对齐申请。
  constexpr uint64_t kUbAlignBytes = 32ULL;
  return static_cast<uint32_t>((bytes + kUbAlignBytes - 1ULL) / kUbAlignBytes * kUbAlignBytes);
}

af::Status AnalyzeIndirectLoadAccess(const af::AscNodePtr &node, const TemplateLogicalView &logical_view,
                                     IndirectLoadAccessInfo &info) {
  GE_ASSERT_NOTNULL(node);
  const auto &input = logical_view.input;
  const auto &index = logical_view.index;
  const auto &output = logical_view.output;
  GE_ASSERT_TRUE(input.sizes.size() == index.sizes.size() && input.sizes.size() == output.sizes.size(),
                 "IndirectLoad access analysis rank mismatch.");
  const size_t rank = input.sizes.size();
  const auto *ir_attr = node->attr.ir_attr == nullptr
                            ? nullptr
                            : node->attr.ir_attr->DownCastTo<af::ascir_op::IndirectLoad::AscIndirectLoadIrAttrDef>();
  GE_ASSERT_NOTNULL(ir_attr, "IndirectLoad access analysis axis attribute is missing.");
  int64_t axis = 0L;
  GE_ASSERT_SUCCESS(ir_attr->GetAxis(axis));
  GE_ASSERT_TRUE(axis >= -static_cast<int64_t>(rank) && axis < static_cast<int64_t>(rank),
                 "IndirectLoad access analysis axis is invalid.");
  const size_t axis_index = static_cast<size_t>(axis < 0L ? axis + static_cast<int64_t>(rank) : axis);

  info = {};
  info.axis = static_cast<int64_t>(axis_index);
  const af::Expression input_inner_span = ProductFrom(input, axis_index + 1UL);
  const auto indirect_load_inputs = node->inputs();
  GE_ASSERT_TRUE(indirect_load_inputs.size() > kInputTensorIndex, "IndirectLoad access analysis input is missing.");
  const af::Expression dtype_bytes =
      af::Symbol(af::GetSizeByDataType(indirect_load_inputs[kInputTensorIndex]->attr.dtype));
  info.input_slice_bytes = input_inner_span * dtype_bytes;
  info.index_varying_extent = af::sym::kSymbolOne;
  for (size_t dim = 0UL; dim < rank; ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(index.strides[dim], af::sym::kSymbolZero) != af::TriBool::kTrue) {
      info.index_varying_extent = info.index_varying_extent * index.sizes[dim];
    }
  }
  // The index is invariant on the payload axes when proven from IL's view or from source
  // Load/Data views reached through the x2 producer subgraph (pointwise outputs can be
  // dense even when their values repeat along a payload axis).
  const bool index_has_zero_stride_on_inner_axes = HasZeroStrideOnInputPayload(input, index, axis_index) ||
                                                   IsIndexPayloadInvariantFromSources(node, input, index, axis_index);
  bool input_suffix_has_payload = false;
  af::Expression input_axis_dense_stride;
  IsContiguousSuffixImpl(input, axis_index, true, input_suffix_has_payload, input_axis_dense_stride);
  // [动态 shape 正性证据] Gt(stride, 0) 不可证时以「轴步长 == 后缀稠密积」等式为正性
  // 替代证据（见 IsAxisStrideProvablyPositive 注释）：静态图 Gt(0) 通常直接可证、行为
  // 不变；动态符号步长（inductor 前端 strides=[ks2, 1] 形态）由 Eq(stride, dense) 解锁
  // embedding_like，恢复 SIMT 结构化通道。
  const bool input_axis_stride_is_positive =
      IsAxisStrideProvablyPositive(input.strides[axis_index], input_axis_dense_stride);
  const bool embedding_like = IsEmbeddingLikeAccess(node, input, index, output, rank, axis_index,
                                                    input_suffix_has_payload, input_axis_stride_is_positive);
  info.kind = embedding_like ? IndirectLoadAccessInfo::Kind::kEmbeddingLike : IndirectLoadAccessInfo::Kind::kGeneric;
  info.can_use_simt_structured = embedding_like;
  info.can_use_simd_embedding = IsSimdEmbeddingAccess(logical_view, info);
  FillTailWindowMetrics(input, index, dtype_bytes, rank, axis_index, input_axis_stride_is_positive, info);
  // [SK窗口可行性] 源头收敛：视图层证据（inner 轴零 stride）或生产链回溯的源头
  // 视图证据。源头收敛时 gather 引用成组（按行/列），SK 行窗口只需装载被引用
  // 分片；源头不收敛（逐元素独立引用）时 SK 窗口必须覆盖 axis 维全部，退化为
  // 全量。尾轴 gather（无 payload 后缀）等 kind 为 generic 但源头收敛的形态
  // 由此字段正确区分。
  info.index_source_converged =
      index_has_zero_stride_on_inner_axes || IsIndexPayloadInvariantFromSources(node, input, index, axis_index);
  return af::SUCCESS;
}
namespace {
using NodePath = std::vector<af::AscNodePtr>;
using NodeSet = std::unordered_set<const af::AscNode *>;

bool IsSimtDirectGmBoundary(const af::AscNodePtr &node) {
  return af::ops::IsOps<af::ascir_op::Load>(node) ||
         (af::ops::IsOps<af::ascir_op::Nddma>(node) && GetTemplateBehavior(node).uses_direct_gm_pipeline);
}

bool SimtLoadUsesZeroOffset(const af::AscNodePtr &node) {
  if (node == nullptr || node->outputs().empty()) {
    return false;
  }
  const auto &attr = node->outputs()[0]->attr;
  const bool all_zero_strides =
      !attr.strides.empty() && std::all_of(attr.strides.begin(), attr.strides.end(), [](const af::Expression &stride) {
        return af::SymbolicUtils::StaticCheckEq(stride, af::ops::Zero) == af::TriBool::kTrue;
      });
  const bool single_element_shape =
      !attr.repeats.empty() && std::all_of(attr.repeats.begin(), attr.repeats.end(), [](const af::Expression &size) {
        return af::SymbolicUtils::StaticCheckEq(size, af::ops::One) == af::TriBool::kTrue;
      });
  return all_zero_strides || single_element_shape;
}

bool SimtLoadViewsMatch(const af::AscNodePtr &lhs, const af::AscNodePtr &rhs) {
  if (lhs == nullptr || rhs == nullptr || lhs->outputs().empty() || rhs->outputs().empty()) {
    return false;
  }
  const auto &lhs_attr = lhs->outputs()[0]->attr;
  const auto &rhs_attr = rhs->outputs()[0]->attr;
  if (lhs_attr.repeats.empty() || lhs_attr.strides.empty() || lhs_attr.repeats.size() != rhs_attr.repeats.size() ||
      lhs_attr.strides.size() != rhs_attr.strides.size()) {
    return false;
  }
  for (size_t dim = 0UL; dim < lhs_attr.repeats.size(); ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(lhs_attr.repeats[dim], rhs_attr.repeats[dim]) != af::TriBool::kTrue ||
        af::SymbolicUtils::StaticCheckEq(lhs_attr.strides[dim], rhs_attr.strides[dim]) != af::TriBool::kTrue) {
      return false;
    }
  }
  return true;
}

af::Status GetStableGraphNodes(const af::AscNodePtr &node, NodePath &nodes) {
  const auto owner_graph = node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_graph, "IndirectLoad node has no owner graph.");
  for (const auto &graph_node : owner_graph->GetDirectNode()) {
    const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(graph_node);
    GE_ASSERT_NOTNULL(asc_node, "IndirectLoad graph contains invalid node.");
    nodes.emplace_back(asc_node);
  }
  return af::SUCCESS;
}

af::Status CollectSimtLoweringBackwardNodes(const af::AscNodePtr &root, const af::AscNodePtr &indirect_load,
                                            NodeSet &nodes) {
  NodePath pending = {root};
  for (size_t cursor = 0UL; cursor < pending.size(); ++cursor) {
    const af::AscNodePtr current = pending[cursor];
    if (current == nullptr || current == indirect_load || !nodes.emplace(current.get()).second) {
      continue;
    }
    // Nddma 无论是否带 SIMT direct-GM 角色，本质都是 GM 搬运节点，标量求值器不能展开其内部：
    // 复合 Norm 普通调度侧输入经 NddmaTemplate 合并 Load→Broadcast 后即为无角色的队列搬运
    // Nddma，越过它会走到 Data 图输入端子。Data 按定义无生产者，同样是合法的 walk 终止边界。
    // IndexExpr 是无输入的运行期标量表达式（动态 shape 归一化链的除数等），值由 ir_attr.expr
    // 在求值器内直接求值，与 Scalar 同属 walk 终止边界。
    if (IsSimtDirectGmBoundary(current) || af::ops::IsOps<af::ascir_op::Nddma>(current) ||
        af::ops::IsOps<af::ascir_op::Data>(current) || af::ops::IsOps<af::ascir_op::Scalar>(current) ||
        af::ops::IsOps<af::ascir_op::ScalarData>(current) || af::ops::IsOps<af::ascir_op::Arange>(current) ||
        af::ops::IsOps<af::ascir_op::IndexExpr>(current)) {
      continue;
    }
    GE_ASSERT_TRUE(current->inputs.Size() > 0UL, "IndirectLoad SIMT node[%s] has no input.", current->GetNamePtr());
    for (size_t i = 0UL; i < current->inputs.Size(); ++i) {
      const auto producer = GetInputProducer(current, i);
      GE_ASSERT_NOTNULL(producer, "IndirectLoad SIMT node[%s] input[%zu] has no producer.", current->GetNamePtr(), i);
      pending.emplace_back(producer);
    }
  }
  return af::SUCCESS;
}

size_t GetProducerOutputIndex(const af::AscNodePtr &consumer) {
  const auto input_anchor = consumer == nullptr ? nullptr : consumer->GetInDataAnchor(0UL);
  const auto peer_anchor = input_anchor == nullptr ? nullptr : input_anchor->GetPeerOutAnchor();
  return peer_anchor == nullptr ? 0UL : static_cast<size_t>(peer_anchor->GetIdx());
}

struct SimtOutputChainBuild {
  SimtOutputChainMetadata metadata;
  NodeSet nodes;
};

af::Status CollectSimtOutputDescendants(const af::AscNodePtr &indirect_load, NodeSet &descendants) {
  NodePath pending;
  for (const auto &out_node : indirect_load->GetOutDataNodes()) {
    const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
    GE_ASSERT_NOTNULL(consumer, "IndirectLoad SIMT output successor is invalid.");
    pending.emplace_back(consumer);
  }
  for (size_t cursor = 0UL; cursor < pending.size(); ++cursor) {
    const auto &node = pending[cursor];
    if (!descendants.emplace(node.get()).second || af::ops::IsOps<af::ascir_op::Store>(node)) {
      continue;
    }
    for (const auto &out_node : node->GetOutDataNodes()) {
      const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
      GE_ASSERT_NOTNULL(consumer, "IndirectLoad SIMT output successor is invalid.");
      pending.emplace_back(consumer);
    }
  }
  return af::SUCCESS;
}

af::Status CollectSimtOutputChainBuilds(const NodePath &graph_nodes, const af::AscNodePtr &indirect_load,
                                        std::vector<SimtOutputChainBuild> &chains) {
  NodeSet descendants;
  GE_ASSERT_SUCCESS(CollectSimtOutputDescendants(indirect_load, descendants));
  std::unordered_map<const af::AscNode *, size_t> cached_node_sets;
  for (const af::AscNodePtr &node : graph_nodes) {
    if (descendants.count(node.get()) == 0UL || !af::ops::IsOps<af::ascir_op::Store>(node)) {
      continue;
    }
    const auto producer = GetInputProducer(node, 0UL);
    GE_ASSERT_NOTNULL(producer, "IndirectLoad SIMT output terminal[%s] has no producer.", node->GetNamePtr());
    const size_t producer_output_index = GetProducerOutputIndex(node);
    GE_ASSERT_TRUE(producer_output_index < producer->outputs().size(),
                   "IndirectLoad SIMT terminal[%s] producer output index[%zu] is invalid.", node->GetNamePtr(),
                   producer_output_index);
    SimtOutputChainBuild chain;
    const auto cached = cached_node_sets.find(producer.get());
    if (cached == cached_node_sets.end()) {
      GE_ASSERT_SUCCESS(CollectSimtLoweringBackwardNodes(producer, indirect_load, chain.nodes));
      cached_node_sets.emplace(producer.get(), chains.size());
    } else {
      chain.nodes = chains[cached->second].nodes;
    }
    chain.metadata.result_tensor_id = producer->outputs()[producer_output_index]->attr.mem.tensor_id;
    chain.metadata.target_tensor_id = node->outputs()[0]->attr.mem.tensor_id;
    chain.metadata.dtype = producer->outputs()[producer_output_index]->attr.dtype;
    const auto &target_attr = node->outputs()[0]->attr;
    chain.metadata.target_sizes = target_attr.repeats;
    chain.metadata.target_strides = target_attr.strides;
    af::Expression store_offset = af::ops::Zero;
    if (node->attr.ir_attr != nullptr) {
      (void)node->attr.ir_attr->GetAttrValue("offset", store_offset);
    }
    chain.metadata.target_offset = store_offset;
    chains.emplace_back(std::move(chain));
  }
  return af::SUCCESS;
}

// [index 链外部 store] index 生产链尾部张量除喂给 IndirectLoad 的 index 输入外，
// 还可能存在区域外直连 store（调度侧已校验唯一合法外部消费形态并将其纳入融合
// 区域）。该 store 收为额外输出链：nodes 恒为空，链值在 codegen 侧由 Index()
// 求值器结果注入；与值侧收集器按 target 去重，避免合流 store 双链双写。
af::Status CollectSimtIndexChainStoreBuilds(const NodePath &graph_nodes, const af::AscNodePtr &index_root,
                                            ascir::TensorId index_result_tensor_id,
                                            std::vector<SimtOutputChainBuild> &chains) {
  if (index_root == nullptr) {
    return af::SUCCESS;
  }
  std::unordered_set<ascir::TensorId> collected_targets;
  for (const auto &chain : chains) {
    collected_targets.emplace(chain.metadata.target_tensor_id);
  }
  for (const af::AscNodePtr &node : graph_nodes) {
    if (!af::ops::IsOps<af::ascir_op::Store>(node)) {
      continue;
    }
    const auto producer = GetInputProducer(node, 0UL);
    if (producer != index_root) {
      continue;
    }
    const size_t producer_output_index = GetProducerOutputIndex(node);
    GE_ASSERT_TRUE(producer_output_index < producer->outputs().size(),
                   "IndirectLoad SIMT index terminal[%s] producer output index[%zu] is invalid.", node->GetNamePtr(),
                   producer_output_index);
    const ascir::TensorId result_tensor_id = producer->outputs()[producer_output_index]->attr.mem.tensor_id;
    const ascir::TensorId target_tensor_id = node->outputs()[0]->attr.mem.tensor_id;
    if (result_tensor_id != index_result_tensor_id || collected_targets.count(target_tensor_id) != 0UL) {
      continue;
    }
    SimtOutputChainBuild chain;
    chain.metadata.result_tensor_id = result_tensor_id;
    chain.metadata.target_tensor_id = target_tensor_id;
    chain.metadata.dtype = producer->outputs()[producer_output_index]->attr.dtype;
    chains.emplace_back(std::move(chain));
    collected_targets.emplace(target_tensor_id);
  }
  return af::SUCCESS;
}

// [共享 side-input 外部 store walk] 与 CollectSimtLoweringBackwardNodes 同边界语义的
// 优雅回溯（后者对无输入非边界节点硬断言，适用于已校验链；本回溯面对任意外部
// store，不可收集时返回 false，调用方跳过、由调度侧供值守卫拒绝候选）。边界集合一致
// 是两侧相交判定同构的前提：Nddma / Data / Scalar / ScalarData / Arange / IndexExpr
// 均为终止点，任何一侧都不越过 Nddma。
bool TryCollectSimtSharedValueBackwardNodes(const af::AscNodePtr &root, const af::AscNodePtr &indirect_load,
                                            NodeSet &nodes) {
  NodePath pending = {root};
  for (size_t cursor = 0UL; cursor < pending.size(); ++cursor) {
    const af::AscNodePtr current = pending[cursor];
    if (current == nullptr || current == indirect_load || !nodes.emplace(current.get()).second) {
      continue;
    }
    if (IsSimtDirectGmBoundary(current) || af::ops::IsOps<af::ascir_op::Nddma>(current) ||
        af::ops::IsOps<af::ascir_op::Data>(current) || af::ops::IsOps<af::ascir_op::Scalar>(current) ||
        af::ops::IsOps<af::ascir_op::ScalarData>(current) || af::ops::IsOps<af::ascir_op::Arange>(current) ||
        af::ops::IsOps<af::ascir_op::IndexExpr>(current)) {
      continue;
    }
    if (current->inputs.Size() == 0UL) {
      return false;
    }
    for (size_t i = 0UL; i < current->inputs.Size(); ++i) {
      const auto producer = GetInputProducer(current, i);
      if (producer == nullptr) {
        return false;
      }
      pending.emplace_back(producer);
    }
  }
  return true;
}

// [共享 side-input 外部 store] Store 自身消费者是否全部为 Output（kernel 输出汇聚点）。
bool SimtStoreConsumersAreOutputsOnly(const af::AscNodePtr &node) {
  for (const auto &out_node : node->GetOutDataNodes()) {
    const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
    if (consumer == nullptr || !af::ops::IsOps<af::ascir_op::Output>(consumer)) {
      return false;
    }
  }
  return true;
}

// [共享 side-input 外部 store] 候选判定与生产链收集（调度侧区域折叠与 lowering 侧收链
// 共用，保证两侧纳入判定逐谓词一致）：Store 且自身消费者全部为 Output（再往下的普通
// 调度链无法消费求值器标量值，不收、由调度侧供值守卫拒绝候选）；生产者有效且非 IL /
// index_root（IL 直连 Store 属值侧链、index_root 直连 Store 属 index 链外部 store，各自
// 有专门收链路径，本判定不重复承担）；生产链按与值侧链相同的边界语义可回溯收集。
// chain_nodes 只含生产链节点（不含 Store 自身）。
bool TryCollectSimtSharedValueChain(const af::AscNodePtr &store, const af::AscNodePtr &indirect_load,
                                    const af::AscNodePtr &index_root, NodeSet &chain_nodes) {
  if (!af::ops::IsOps<af::ascir_op::Store>(store) || !SimtStoreConsumersAreOutputsOnly(store)) {
    return false;
  }
  const auto producer = GetInputProducer(store, 0UL);
  if (producer == nullptr || producer == indirect_load || producer == index_root) {
    return false;
  }
  return TryCollectSimtSharedValueBackwardNodes(producer, indirect_load, chain_nodes);
}

// [共享 side-input 外部 store] 收链元数据：链值 = 生产者输出 tensor，目标视图取自
// Store 自身（含 offset），与 CollectSimtOutputChainBuilds 的填充口径一致。
af::Status FillSimtSharedValueChainMetadata(const af::AscNodePtr &store, SimtOutputChainBuild &chain) {
  const auto producer = GetInputProducer(store, 0UL);
  GE_ASSERT_NOTNULL(producer, "IndirectLoad SIMT shared value terminal[%s] has no producer.", store->GetNamePtr());
  const size_t producer_output_index = GetProducerOutputIndex(store);
  GE_ASSERT_TRUE(producer_output_index < producer->outputs().size(),
                 "IndirectLoad SIMT shared value terminal[%s] producer output index[%zu] is invalid.",
                 store->GetNamePtr(), producer_output_index);
  chain.metadata.result_tensor_id = producer->outputs()[producer_output_index]->attr.mem.tensor_id;
  chain.metadata.target_tensor_id = store->outputs()[0]->attr.mem.tensor_id;
  chain.metadata.dtype = producer->outputs()[producer_output_index]->attr.dtype;
  const auto &target_attr = store->outputs()[0]->attr;
  chain.metadata.target_sizes = target_attr.repeats;
  chain.metadata.target_strides = target_attr.strides;
  af::Expression store_offset = af::ops::Zero;
  if (store->attr.ir_attr != nullptr) {
    (void)store->attr.ir_attr->GetAttrValue("offset", store_offset);
  }
  chain.metadata.target_offset = store_offset;
  return af::SUCCESS;
}

// [共享 side-input 外部 store] 输出链消费的节点可能被 IL 前向闭包外直连 Store 消费
// （融合 kernel 的另一路输出，如 embedding 查表融合图中位置编码 broadcast 侧输入被
// 独立物化）。该 Store 收为输出链：链值 = 该节点在输出链求值中已产出的标量表达式
// （values 按 result_tensor_id 解析）。纳入判定与调度侧 FoldSimtSharedValueStores 逐
// 谓词一致（共用 TryCollectSimtSharedValueChain 与同样的相交基构造/扩张语义——节点名
// 跨图副本稳定）：链 backward 可收集且与既有求值器节点（值侧链）相交——独立链保持
// 普通调度发射。注意 SIMT 模板 pass 会把输出链 broadcast 改写为 backward_broadcast
// 新节点（原节点只保留给本类 store），相交判定必须沿生产链回溯，不能只查直连
// producer。
af::Status CollectSimtSharedValueStoreBuilds(const NodePath &graph_nodes, const af::AscNodePtr &indirect_load,
                                             const af::AscNodePtr &index_root,
                                             std::vector<SimtOutputChainBuild> &chains) {
  NodeSet evaluator_nodes;
  std::unordered_set<ascir::TensorId> collected_targets;
  for (const auto &chain : chains) {
    evaluator_nodes.insert(chain.nodes.begin(), chain.nodes.end());
    collected_targets.emplace(chain.metadata.target_tensor_id);
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (const af::AscNodePtr &node : graph_nodes) {
      if (!af::ops::IsOps<af::ascir_op::Store>(node) ||
          collected_targets.count(node->outputs()[0]->attr.mem.tensor_id) != 0UL) {
        continue;
      }
      SimtOutputChainBuild chain;
      if (!TryCollectSimtSharedValueChain(node, indirect_load, index_root, chain.nodes)) {
        continue;
      }
      const bool connected = std::any_of(
          chain.nodes.begin(), chain.nodes.end(),
          [&evaluator_nodes](const af::AscNode *chain_node) { return evaluator_nodes.count(chain_node) != 0UL; });
      if (!connected) {
        continue;
      }
      GE_ASSERT_SUCCESS(FillSimtSharedValueChainMetadata(node, chain));
      evaluator_nodes.insert(chain.nodes.begin(), chain.nodes.end());
      collected_targets.emplace(node->outputs()[0]->attr.mem.tensor_id);
      chains.emplace_back(std::move(chain));
      changed = true;
    }
  }
  return af::SUCCESS;
}

af::Status ValidateSimtLoweringNode(const af::AscNodePtr &node) {
  // IndexExpr 无输入，值来自 ir_attr.expr 的运行期标量求值，无需 scalar evaluator 角色展开。
  if (IsSimtDirectGmBoundary(node) || af::ops::IsOps<af::ascir_op::Scalar>(node) ||
      af::ops::IsOps<af::ascir_op::ScalarData>(node) || af::ops::IsOps<af::ascir_op::Arange>(node) ||
      af::ops::IsOps<af::ascir_op::IndexExpr>(node) || af::ops::IsOps<af::ascir_op::Store>(node) ||
      af::ops::IsOps<af::ascir_op::Transpose>(node)) {
    return af::SUCCESS;
  }
  const auto role = GetTemplateRole(node);
  GE_ASSERT_TRUE(role == TemplateRole::kSimtInlineTransform || role == TemplateRole::kSimtFanoutBranch,
                 "IndirectLoad SIMT node[%s] has no scalar evaluator role.", node->GetNamePtr());
  GE_ASSERT_TRUE(!af::ops::IsOps<af::ascir_op::VectorFunc>(node),
                 "IndirectLoad SIMT transform must use scalar emission, node:%s", node->GetNamePtr());
  return af::SUCCESS;
}

bool TryBuildStaticSpan(const af::Expression &size_expr, uint64_t stride, uint64_t &span) {
  int64_t size = 0L;
  if (!size_expr.GetConstValue(size) || size < 0L) {
    return false;
  }
  return !ge::MulOverflow(static_cast<uint64_t>(size), stride, span);
}

bool TryAccumulateStaticOffset(const af::Expression &size_expr, const af::Expression &stride_expr, uint64_t &offset) {
  int64_t size = 0L;
  int64_t stride = 0L;
  if (!size_expr.GetConstValue(size) || size <= 0L || !stride_expr.GetConstValue(stride) || stride < 0L) {
    return false;
  }
  uint64_t dim_offset = 0U;
  return !ge::MulOverflow(static_cast<uint64_t>(size - 1L), static_cast<uint64_t>(stride), dim_offset) &&
         !ge::AddOverflow(offset, dim_offset, offset);
}

// [span 坐标系] policy span 必须与 kernel 侧 Index()/output_offset 的全局输出坐标
// 分解同构：列分块只改变单次调用的循环范围与段基址，不改变坐标分解的 span 语义。
// span 若换用 tile 内列块值，GetAddress 的 outer = y / output_axis_span 会得出非零
// 组号，input_base = outer × input_axis_span 越过输入张量边界（aivec 334）。
bool TryGetStaticSpans(const LogicalTensorView &input, const LogicalTensorView &output, size_t axis,
                       SimtPolicyMetadata &policy) {
  uint64_t inner = 1U;
  for (size_t i = axis + 1U; i < output.sizes.size(); ++i) {
    if (!TryBuildStaticSpan(output.sizes[i], inner, inner)) {
      return false;
    }
  }
  int64_t input_stride = 0L;
  if (!input.strides[axis].GetConstValue(input_stride) || input_stride < 0L ||
      !TryBuildStaticSpan(output.sizes[axis], inner, policy.output_axis_span) ||
      !TryBuildStaticSpan(input.sizes[axis], static_cast<uint64_t>(input_stride), policy.input_axis_span)) {
    return false;
  }
  policy.inner_span = inner;
  policy.input_axis_stride = static_cast<uint64_t>(input_stride);
  return true;
}

bool TryGetMaxElementOffset(const LogicalTensorView &tensor, uint64_t &max_offset) {
  max_offset = 0U;
  for (size_t i = 0U; i < tensor.sizes.size(); ++i) {
    if (!TryAccumulateStaticOffset(tensor.sizes[i], tensor.strides[i], max_offset)) {
      return false;
    }
  }
  return true;
}

bool IsDense(const LogicalTensorView &tensor) {
  af::Expression expected_stride = af::ops::One;
  for (size_t i = tensor.sizes.size(); i > 0U; --i) {
    const size_t dim = i - 1U;
    if (af::SymbolicUtils::StaticCheckEq(tensor.strides[dim], expected_stride) != af::TriBool::kTrue) {
      return false;
    }
    expected_stride = af::sym::Mul(expected_stride, tensor.sizes[dim]);
  }
  return true;
}

bool IsStructuredSimt(const LogicalTensorView &input, const LogicalTensorView &index, const LogicalTensorView &output,
                      size_t axis) {
  if (!IsDense(input) || !IsDense(index) || !IsDense(output) || index.sizes.size() != output.sizes.size() ||
      input.sizes.size() != output.sizes.size()) {
    return false;
  }
  for (size_t i = 0U; i < output.sizes.size(); ++i) {
    if (af::SymbolicUtils::StaticCheckEq(index.sizes[i], output.sizes[i]) != af::TriBool::kTrue ||
        (i != axis && af::SymbolicUtils::StaticCheckEq(input.sizes[i], output.sizes[i]) != af::TriBool::kTrue)) {
      return false;
    }
  }
  return true;
}

bool IsPowerOfTwo(uint64_t value) {
  return value != 0U && (value & (value - 1U)) == 0U;
}

bool CanUseUint32Offsets(const LogicalTensorView &input, const LogicalTensorView &index,
                         const LogicalTensorView &output) {
  uint64_t input_max = 0U;
  uint64_t index_max = 0U;
  uint64_t output_max = 0U;
  const uint64_t limit = std::numeric_limits<uint32_t>::max();
  return TryGetMaxElementOffset(input, input_max) && input_max <= limit && TryGetMaxElementOffset(index, index_max) &&
         index_max <= limit && TryGetMaxElementOffset(output, output_max) && output_max <= limit;
}

// Decomposed store addressing only engages when the target view mirrors the logical output view
// (rank and sizes equal); every other target view keeps legacy linear addressing (offset +
// output_index), whose extent the dense logical output view already bounds. Merged (ApplyMerge)
// or split store views therefore only need the static offset check, while mirroring views must
// prove their full static span fits the offset width.
bool StoreTargetsFitUint32(const std::vector<SimtOutputChainMetadata> &chains, const LogicalTensorView &output) {
  const uint64_t limit = std::numeric_limits<uint32_t>::max();
  uint64_t output_max = 0U;
  if (!TryGetMaxElementOffset(output, output_max)) {
    return false;
  }
  for (const SimtOutputChainMetadata &chain : chains) {
    if (chain.local_target) {
      continue;
    }
    int64_t offset = 0L;
    if (!chain.target_offset.GetConstValue(offset) || offset < 0L) {
      return false;
    }
    uint64_t span = static_cast<uint64_t>(offset);
    if (span > limit) {
      return false;
    }
    if (chain.target_sizes.size() != output.sizes.size() || chain.target_strides.size() != output.sizes.size() ||
        chain.target_sizes != output.sizes) {
      if (output_max + span > limit) {
        return false;
      }
      continue;
    }
    for (size_t dim = 0UL; dim < chain.target_sizes.size(); ++dim) {
      if (!TryAccumulateStaticOffset(chain.target_sizes[dim], chain.target_strides[dim], span) || span > limit) {
        return false;
      }
    }
  }
  return true;
}

bool CanUseUint32Divisors(const LogicalTensorView &index) {
  for (const af::Expression &size_expr : index.sizes) {
    int64_t size = 0L;
    if (!size_expr.GetConstValue(size) || size < 0L || size > static_cast<int64_t>(INT32_MAX)) {
      return false;
    }
  }
  return true;
}

uint64_t BuildNonZeroStrideMask(const std::vector<af::Expression> &strides) {
  uint64_t mask = 0U;
  for (size_t dim = 0U; dim < strides.size() && dim < 64UL; ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(strides[dim], af::sym::kSymbolZero) != af::TriBool::kTrue) {
      mask |= 1ULL << dim;
    }
  }
  return mask;
}

bool SimtPhysicalStridesEqual(const std::vector<af::Expression> &lhs, const std::vector<af::Expression> &rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  return std::equal(lhs.begin(), lhs.end(), rhs.begin(), [](const af::Expression &left, const af::Expression &right) {
    return af::SymbolicUtils::StaticCheckEq(left, right) == af::TriBool::kTrue;
  });
}

bool SimtHasZeroStride(const std::vector<af::Expression> &strides) {
  return std::any_of(strides.begin(), strides.end(), [](const af::Expression &stride) {
    return af::SymbolicUtils::StaticCheckEq(stride, af::ops::Zero) == af::TriBool::kTrue;
  });
}

bool ApplySimtIndexPhysicalStrides(const NodePath &index_nodes, LogicalTensorView &index, bool &mixed_views) {
  mixed_views = false;
  const std::vector<af::Expression> *canonical_strides = nullptr;
  bool has_zero_stride = false;
  for (const af::AscNodePtr &node : index_nodes) {
    if (!IsSimtDirectGmBoundary(node) || node->outputs().empty() ||
        node->outputs()[0]->attr.strides.size() != index.strides.size()) {
      continue;
    }
    const auto &strides = node->outputs()[0]->attr.strides;
    if (canonical_strides == nullptr) {
      canonical_strides = &strides;
    } else if (!SimtPhysicalStridesEqual(*canonical_strides, strides)) {
      mixed_views = true;
    }
    has_zero_stride = has_zero_stride || SimtHasZeroStride(strides);
  }
  if (canonical_strides == nullptr) {
    for (const af::AscNodePtr &node : index_nodes) {
      const std::vector<af::Expression> *physical_strides = nullptr;
      if (af::ops::IsOps<af::ascir_op::Broadcast>(node) && !node->inputs().empty() &&
          node->inputs()[0]->attr.strides.size() == index.strides.size()) {
        physical_strides = &node->inputs()[0]->attr.strides;
      } else if (!node->outputs().empty() && node->outputs()[0]->attr.strides.size() == index.strides.size()) {
        physical_strides = &node->outputs()[0]->attr.strides;
      }
      if (physical_strides != nullptr && SimtHasZeroStride(*physical_strides)) {
        canonical_strides = physical_strides;
        has_zero_stride = true;
        break;
      }
    }
  }
  if (canonical_strides != nullptr && has_zero_stride && !mixed_views) {
    index.strides = *canonical_strides;
  }
  return has_zero_stride || mixed_views;
}

void AppendRuntimeParams(std::vector<af::Expression> &target, const std::vector<af::Expression> &source) {
  target.insert(target.end(), source.begin(), source.end());
}

// [span 坐标系] 单次 SIMT 调用的 inner 跨度恒为 gather 轴之后各维尺寸的乘积（全局
// 语义，与 TryGetStaticSpans 一致）：列分块不在此改写，否则 policy span 与 kernel
// 侧全局坐标分解不一致（GetAddress 越界）。
af::Expression BuildSimtInnerSpan(const LogicalTensorView &output, size_t axis) {
  af::Expression inner_span = af::sym::kSymbolOne;
  for (size_t i = axis + 1U; i < output.sizes.size(); ++i) {
    inner_span = af::sym::Mul(inner_span, output.sizes[i]);
  }
  return inner_span;
}

// [SIMT policy] 选择地址策略与 stride mask（embedding / strided / structured 三档）。
void SelectSimtAddressPolicy(bool embedding_structured, bool strided, bool structured, bool static_spans, size_t rank,
                             size_t axis, const LogicalTensorView &input, const LogicalTensorView &index,
                             SimtPolicyMetadata &metadata) {
  if (embedding_structured) {
    metadata.policy = SimtAddressPolicy::kEmbedding;
    metadata.input_stride_mask = BuildNonZeroStrideMask(input.strides);
    metadata.index_stride_mask = BuildNonZeroStrideMask(index.strides);
    if (rank == 2UL && axis == 0UL) {
      metadata.input_stride_mask = 0U;
      metadata.index_stride_mask = 0U;
    }
    return;
  }
  if (strided) {
    metadata.policy = SimtAddressPolicy::kStrided;
    metadata.input_stride_mask = BuildNonZeroStrideMask(input.strides);
    metadata.index_stride_mask = BuildNonZeroStrideMask(index.strides);
    return;
  }
  if (!structured) {
    return;
  }
  const bool static_power_of_two =
      static_spans && IsPowerOfTwo(metadata.inner_span) && IsPowerOfTwo(metadata.output_axis_span);
  const bool static_inner = static_spans && IsPowerOfTwo(metadata.inner_span);
  const bool magic_divisors_supported =
      !static_spans || (metadata.inner_span <= static_cast<uint64_t>(INT64_MAX) &&
                        metadata.output_axis_span <= static_cast<uint64_t>(INT64_MAX));
  metadata.policy = static_power_of_two        ? SimtAddressPolicy::kStaticPowerOfTwo
                    : static_inner             ? SimtAddressPolicy::kStaticInner
                    : magic_divisors_supported ? SimtAddressPolicy::kStructuredMagic
                                               : SimtAddressPolicy::kRecursive;
}

// [SIMT policy] 决定 offset 宽度是否可收紧到 uint32。
void SelectSimtOffsetWidth(const LogicalTensorView &input, const LogicalTensorView &index,
                           const LogicalTensorView &output, bool store_targets_fit_uint32, bool static_spans,
                           SimtPolicyMetadata &metadata) {
  const bool structured_magic_supported = metadata.policy != SimtAddressPolicy::kStructuredMagic ||
                                          (static_spans && metadata.inner_span <= static_cast<uint64_t>(INT32_MAX) &&
                                           metadata.output_axis_span <= static_cast<uint64_t>(INT32_MAX));
  const bool static_inner_magic_supported = metadata.policy != SimtAddressPolicy::kStaticInner ||
                                            metadata.output_axis_span <= static_cast<uint64_t>(INT32_MAX);
  const bool general_magic_supported =
      (metadata.policy != SimtAddressPolicy::kRecursive && metadata.policy != SimtAddressPolicy::kStrided &&
       metadata.policy != SimtAddressPolicy::kEmbedding) ||
      CanUseUint32Divisors(index);
  if (CanUseUint32Offsets(input, index, output) && store_targets_fit_uint32 && structured_magic_supported &&
      static_inner_magic_supported && general_magic_supported) {
    metadata.offset_width = SimtOffsetWidth::kUint32;
  }
}

// [SIMT policy] 按策略追加运行时参数（尺寸/stride 序列）。
void AppendSimtRuntimeParams(const LogicalTensorView &input, const LogicalTensorView &index,
                             const LogicalTensorView &output, const af::Expression &inner_span,
                             const af::Expression &output_axis_span, const af::Expression &input_axis_stride,
                             const af::Expression &input_axis_span, SimtPolicyMetadata &metadata) {
  switch (metadata.policy) {
    case SimtAddressPolicy::kStaticPowerOfTwo:
      break;
    case SimtAddressPolicy::kStaticInner:
      metadata.runtime_params.emplace_back(output_axis_span);
      break;
    case SimtAddressPolicy::kStructuredMagic:
      metadata.runtime_params = {inner_span, output_axis_span, input_axis_stride, input_axis_span};
      break;
    case SimtAddressPolicy::kEmbedding:
      // 坐标分解的除数取 IL 自身输出尺寸：output_index 定义在输出坐标空间上，索引视图只
      // 描述索引的逻辑坐标，两者尺寸不保证一致（索引路径可能解析为原始装载窗口而非
      // broadcast 视图）。除数取索引视图尺寸时，非 gather 轴坐标被解为 0，input_base
      // 随该维步长偏移丢失；input/index 的 strides 仍按各自视图表达。
      AppendRuntimeParams(metadata.runtime_params, output.sizes);
      AppendRuntimeParams(metadata.runtime_params, input.strides);
      AppendRuntimeParams(metadata.runtime_params, index.strides);
      break;
    case SimtAddressPolicy::kRecursive:
      AppendRuntimeParams(metadata.runtime_params, index.sizes);
      AppendRuntimeParams(metadata.runtime_params, input.strides);
      break;
    case SimtAddressPolicy::kStrided:
      // 与 kEmbedding 同一坐标空间约定：分解除数取 IL 自身输出尺寸，strides 按各自视图
      // 表达。
      AppendRuntimeParams(metadata.runtime_params, output.sizes);
      AppendRuntimeParams(metadata.runtime_params, input.strides);
      AppendRuntimeParams(metadata.runtime_params, index.strides);
      break;
  }
}

af::Status BuildSimtPolicyMetadata(const TemplateLogicalView &logical_view, const NodePath &index_nodes, size_t axis,
                                   bool embedding_structured, bool &mixed_index_views, bool store_targets_fit_uint32,
                                   SimtPolicyMetadata &metadata, LogicalTensorView &policy_index_view) {
  const size_t rank = logical_view.input.sizes.size();
  GE_ASSERT_TRUE(rank < 64UL, "IndirectLoad SIMT rank must be smaller than 64.");
  LogicalTensorView input = logical_view.input;
  LogicalTensorView index = logical_view.index;
  const auto &output = logical_view.output;
  const bool index_broadcast_strided = ApplySimtIndexPhysicalStrides(index_nodes, index, mixed_index_views);
  policy_index_view = index;
  const bool strided = logical_view.input.kind != IndirectLoadLayoutKind::kDense ||
                       logical_view.index.kind != IndirectLoadLayoutKind::kDense || index_broadcast_strided;
  af::Expression inner_span = BuildSimtInnerSpan(output, axis);
  const af::Expression output_axis_span = af::sym::Mul(output.sizes[axis], inner_span);
  const af::Expression input_axis_stride = input.strides[axis];
  const af::Expression input_axis_span = af::sym::Mul(input.sizes[axis], input_axis_stride);
  const bool structured = IsStructuredSimt(input, index, output, axis);
  const bool static_spans = TryGetStaticSpans(input, output, axis, metadata);
  SelectSimtAddressPolicy(embedding_structured, strided, structured, static_spans, rank, axis, input, index, metadata);
  SelectSimtOffsetWidth(input, index, output, store_targets_fit_uint32, static_spans, metadata);
  AppendSimtRuntimeParams(input, index, output, inner_span, output_axis_span, input_axis_stride, input_axis_span,
                          metadata);
  return af::SUCCESS;
}

LogicalTensorView GetNodeOutputView(const af::AscNodePtr &node) {
  const auto &attr = node->outputs()[0]->attr;
  return {attr.axis, attr.repeats, attr.strides};
}

void AppendSimtGmTensorMetadata(const af::AscNodePtr &node, SimtLoweringMetadata &metadata,
                                std::unordered_set<ascir::TensorId> &seen_tensor_ids) {
  const auto output = node->outputs()[0];
  if (!seen_tensor_ids.emplace(output->attr.mem.tensor_id).second) {
    return;
  }
  if (IsSimtDirectGmBoundary(node)) {
    metadata.gm_tensors.push_back(
        {output->attr.mem.tensor_id, node->inputs()[0]->attr.mem.tensor_id, output->attr.dtype, false});
  } else {
    metadata.gm_tensors.push_back({output->attr.mem.tensor_id, output->attr.mem.tensor_id, output->attr.dtype, true});
  }
}

af::Status ValidateSimtOutputPlan(const SimtLoweringMetadata &metadata) {
  GE_ASSERT_TRUE(!metadata.output_chains.empty(), "IndirectLoad SIMT output chains are empty.");
  const size_t local_target_count =
      static_cast<size_t>(std::count_if(metadata.output_chains.begin(), metadata.output_chains.end(),
                                        [](const SimtOutputChainMetadata &chain) { return chain.local_target; }));
  GE_ASSERT_TRUE(local_target_count <= 1UL, "IndirectLoad SIMT supports at most one local output target, but got %zu.",
                 local_target_count);
  // 单 gather：post Reduce 与 local target 必须成对出现；多 gather 组员：value 直接写 UB 局部
  // 目标（归并/输出链为普通向量代码），允许 local target 不伴随 post Reduce。
  GE_ASSERT_TRUE(!metadata.has_post_reduce || local_target_count == 1UL,
                 "IndirectLoad SIMT post Reduce requires a local output target.");
  if (metadata.has_post_reduce) {
    const auto &local_chain = metadata.output_chains.back();
    GE_ASSERT_TRUE(local_chain.local_target && local_chain.result_tensor_id == metadata.output_result_tensor_id &&
                       local_chain.target_tensor_id == metadata.output_result_tensor_id &&
                       local_chain.node_names == metadata.output_node_names,
                   "IndirectLoad SIMT local output must be the synthetic post Reduce chain.");
  }
  return af::SUCCESS;
}

// 分类 SIMT lowering 节点：index 链、输出区域/输出链，收集 GM 直接边界张量，并把保留的
// 输出链移入 metadata（与调用方后续按 index_nodes/output_load_nodes 播种的顺序一致）。
af::Status ClassifySimtLoweringNodes(const NodePath &graph_nodes, const NodeSet &index_set, const NodeSet &output_set,
                                     std::vector<SimtOutputChainBuild> &chain_builds,
                                     const std::vector<bool> &keep_chain, NodePath &index_nodes,
                                     NodePath &output_load_nodes, SimtLoweringMetadata &simt) {
  std::unordered_set<ascir::TensorId> seen_gm_tensors;
  for (const af::AscNodePtr &node : graph_nodes) {
    const bool in_index = index_set.count(node.get()) != 0UL;
    const bool in_output_region = output_set.count(node.get()) != 0UL;
    bool in_output_chain = false;
    for (size_t chain_index = 0UL; chain_index < chain_builds.size(); ++chain_index) {
      if (keep_chain[chain_index] && chain_builds[chain_index].nodes.count(node.get()) != 0UL) {
        chain_builds[chain_index].metadata.node_names.emplace_back(node->GetName());
        in_output_chain = true;
      }
    }
    if (!in_index && !in_output_region && !in_output_chain) {
      continue;
    }
    GE_ASSERT_SUCCESS(ValidateSimtLoweringNode(node));
    if (in_index) {
      index_nodes.emplace_back(node);
      simt.index_node_names.emplace_back(node->GetName());
    }
    if (in_output_region || in_output_chain) {
      simt.output_node_names.emplace_back(node->GetName());
    }
    if ((in_output_region || in_output_chain) && IsSimtDirectGmBoundary(node)) {
      output_load_nodes.emplace_back(node);
    }
    if (IsSimtDirectGmBoundary(node) || af::ops::IsOps<af::ascir_op::ScalarData>(node)) {
      AppendSimtGmTensorMetadata(node, simt, seen_gm_tensors);
    }
  }
  for (size_t chain_index = 0UL; chain_index < chain_builds.size(); ++chain_index) {
    if (keep_chain[chain_index]) {
      simt.output_chains.emplace_back(std::move(chain_builds[chain_index].metadata));
    }
  }
  return af::SUCCESS;
}

namespace {
// [SIMT lowering] 节点集合与输出链构建的中间状态。
struct SimtLoweringSets {
  NodeSet index_set;
  NodeSet output_set;
  af::AscNodePtr output_root;
  std::vector<SimtOutputChainBuild> chain_builds;
  std::vector<bool> keep_chain;
  NodePath index_nodes;
  NodePath output_load_nodes;
};

// [SIMT lowering] 收集 index/输出链节点集合与待保留的输出链。
af::Status CollectSimtLoweringSets(const af::AscNodePtr &indirect_load, const NodePath &graph_nodes,
                                   bool is_local_target_only, SimtLoweringMetadata &simt, SimtLoweringSets &sets) {
  const auto index_root = GetInputProducer(indirect_load, kIndexTensorIndex);
  GE_ASSERT_NOTNULL(index_root, "IndirectLoad SIMT index input has no producer.");
  GE_ASSERT_SUCCESS(CollectSimtLoweringBackwardNodes(index_root, indirect_load, sets.index_set));
  if (simt.has_post_reduce) {
    sets.output_root = GetSimtPostReduceLocalProducer(indirect_load);
    GE_ASSERT_NOTNULL(sets.output_root, "IndirectLoad post Reduce input has no producer.");
    GE_ASSERT_SUCCESS(CollectSimtLoweringBackwardNodes(sets.output_root, indirect_load, sets.output_set));
  }

  if (is_local_target_only) {
    // 组员/边界化：仅收 index 生产链尾部的外部 store 链（per-IL，无共享）；不收集 IL
    // 前向输出链（组员为共享链不进计划；边界化为输出链交普通 VF 代码）。
    GE_ASSERT_SUCCESS(
        CollectSimtIndexChainStoreBuilds(graph_nodes, index_root, simt.index_result_tensor_id, sets.chain_builds));
  } else {
    GE_ASSERT_SUCCESS(CollectSimtOutputChainBuilds(graph_nodes, indirect_load, sets.chain_builds));
    GE_ASSERT_SUCCESS(
        CollectSimtIndexChainStoreBuilds(graph_nodes, index_root, simt.index_result_tensor_id, sets.chain_builds));
    if (!simt.has_post_reduce) {
      // 共享 side-input 外部 store 仅在全链折叠（无 post-Reduce）形态收链：post-Reduce
      // 形态下调度侧不将其纳入区域（普通调度发射），值侧链收集会与父图发射双写冲突。
      GE_ASSERT_SUCCESS(CollectSimtSharedValueStoreBuilds(graph_nodes, indirect_load, index_root, sets.chain_builds));
    }
  }
  sets.keep_chain.assign(sets.chain_builds.size(), true);
  for (size_t chain_index = 0UL; chain_index < sets.chain_builds.size(); ++chain_index) {
    const bool contains_reduce =
        simt.has_post_reduce && std::any_of(sets.chain_builds[chain_index].nodes.begin(),
                                            sets.chain_builds[chain_index].nodes.end(), [](const af::AscNode *node) {
                                              return node != nullptr &&
                                                     node->attr.api.compute_type == af::ComputeType::kComputeReduce;
                                            });
    sets.keep_chain[chain_index] = !contains_reduce;
  }
  return af::SUCCESS;
}

// [SIMT lowering] 依据 post-Reduce / 组员/边界化形态确定输出 tensor 与输出链。
af::Status BuildSimtOutputChainMetadata(const af::AscNodePtr &indirect_load, const af::AscNodePtr &output_root,
                                        bool is_local_target_only, SimtLoweringMetadata &simt) {
  if (simt.has_post_reduce) {
    GE_ASSERT_TRUE(!output_root->outputs().empty(), "IndirectLoad post Reduce input producer has no output.");
    simt.output_result_tensor_id = output_root->outputs()[0]->attr.mem.tensor_id;
    simt.output_dtype = output_root->outputs()[0]->attr.dtype;
    simt.output_chains.push_back({simt.output_node_names,
                                  simt.output_result_tensor_id,
                                  simt.output_result_tensor_id,
                                  simt.output_dtype,
                                  true,
                                  {},
                                  {},
                                  af::ops::Zero});
    return af::SUCCESS;
  }
  if (is_local_target_only) {
    // 组员/边界化输出 = value 直写 UB 局部目标：空变换链，evaluator 的 value 种子直接落
    // target（与 post Reduce 合成链同构，见 GenerateSimtOutputsEvaluator 的
    // values[value_tensor_id]）。
    simt.output_result_tensor_id = simt.value_tensor_id;
    simt.output_dtype = indirect_load->outputs()[0]->attr.dtype;
    simt.output_chains.push_back({std::vector<std::string>{},
                                  simt.value_tensor_id,
                                  simt.value_tensor_id,
                                  simt.output_dtype,
                                  true,
                                  {},
                                  {},
                                  af::ops::Zero});
    return af::SUCCESS;
  }
  GE_ASSERT_TRUE(!simt.output_chains.empty(), "IndirectLoad SIMT output chains are empty.");
  if (simt.output_chains.size() == 1UL) {
    simt.output_result_tensor_id = simt.output_chains[0].result_tensor_id;
    simt.output_node_names = simt.output_chains[0].node_names;
  }
  simt.output_dtype = simt.output_chains.front().dtype;
  return af::SUCCESS;
}

// [SIMT lowering] 计算每个输出侧 GM load 的地址来源（zero-offset / index-offset / output-offset）。
af::Status CollectSimtLoadAddressSources(const NodePath &index_nodes, const NodePath &output_load_nodes,
                                         NodePath &index_load_nodes,
                                         std::unordered_map<std::string, SimtLoadAddressSource> &output_sources) {
  for (const auto &node : index_nodes) {
    if (IsSimtDirectGmBoundary(node)) {
      index_load_nodes.emplace_back(node);
    }
  }
  for (const auto &node : output_load_nodes) {
    auto source = SimtLoadAddressSource::kOutputOffset;
    if (SimtLoadUsesZeroOffset(node)) {
      source = SimtLoadAddressSource::kZeroOffset;
    } else if (std::any_of(index_load_nodes.begin(), index_load_nodes.end(), [&node](const af::AscNodePtr &index_load) {
                 return SimtLoadViewsMatch(node, index_load);
               })) {
      source = SimtLoadAddressSource::kIndexOffset;
    }
    output_sources.emplace(node->GetName(), source);
  }
  return af::SUCCESS;
}

// [SIMT lowering] index/output 侧 GM load 的地址元数据（物理视图 + 逻辑偏移策略）。
void AppendSimtLoadMetadata(SimtLoweringMetadata &simt, const NodePath &index_load_nodes,
                            const NodePath &output_load_nodes,
                            const std::unordered_map<std::string, SimtLoadAddressSource> &output_sources,
                            const LogicalTensorView &policy_index_view, const LogicalTensorView &logical_output,
                            bool mixed_index_views) {
  const bool policy_index_dense = IsDense(policy_index_view);
  for (const auto &node : index_load_nodes) {
    const LogicalTensorView current_view = GetNodeOutputView(node);
    SimtLoadMetadata load_meta;
    load_meta.node_name = node->GetName();
    load_meta.address_source =
        SimtLoadUsesZeroOffset(node) ? SimtLoadAddressSource::kZeroOffset : SimtLoadAddressSource::kOutputOffset;
    // 唯一 index Load 通常可直接使用按其物理 view 计算的 index_offset。对于 dense policy
    // 下的非 dense 物理 view，或多个 index Load，仍必须按各自 view 做 logical offset
    // 坐标折叠，避免丢失行 stride 或将主 Load 的偏移用于 side-input。
    load_meta.use_logical_offset = index_load_nodes.size() != 1UL || mixed_index_views ||
                                   (policy_index_dense && !IsDenseEquivalentView(current_view, logical_output));
    load_meta.physical_view = current_view;
    // [行级广播 side-input] 读 generator 在视图改写前写入的节点 attr 标记（改写后视图
    // 的 split 会破坏结构特征，无法可靠判定）。
    load_meta.is_row_broadcast = ascir::IsRowBroadcastLoad(*node);
    load_meta.original_view = load_meta.physical_view;
    simt.index_loads.push_back(std::move(load_meta));
  }
  // Every GM side load inside the SIMT region is addressed with the full logical output_index,
  // including post-Reduce regions, so its physical view must always provide the coordinate
  // folding; a raw output_index is only valid for dense-matching views.
  for (const auto &node : output_load_nodes) {
    SimtLoadMetadata output_load_meta;
    output_load_meta.node_name = node->GetName();
    output_load_meta.address_source = output_sources.at(node->GetName());
    output_load_meta.use_logical_offset = true;
    output_load_meta.physical_view = GetNodeOutputView(node);
    output_load_meta.original_view = output_load_meta.physical_view;
    // [行级广播] 输出侧 GM load 同样读 attr 标记（SIMT body 内联融合算子的 side-input
    // 归属 output evaluator，报错栈走 simt_output_loads_）。
    output_load_meta.is_row_broadcast = ascir::IsRowBroadcastLoad(*node);
    simt.output_loads.push_back(std::move(output_load_meta));
  }
}
}  // namespace

af::Status BuildSimtLoweringMetadata(const af::AscNodePtr &indirect_load, IndirectLoadLoweringMetadata &metadata) {
  NodePath graph_nodes;
  GE_ASSERT_SUCCESS(GetStableGraphNodes(indirect_load, graph_nodes));
  auto &simt = metadata.simt;
  // 多 gather 组员：SIMT 计划仅含本路 index 链与 input 读取；共享归并/输出链不进入计划
  // （普通向量代码在全部组员 invocation 之后执行），value 直接写 UB 局部目标。
  // 单 gather 边界化（输出链含不可标量发射算子）与组员同构：输出链不进入计划（普通
  // 向量代码在同一循环迭代内消费），value 直接写 UB 局部目标。两类形态的 post Reduce
  // 消费者均不参与 SIMT 计划，post_reduce 置空。
  const bool is_group_member = IsSimtGroupMember(indirect_load);
  const bool is_local_target_only = is_group_member || IsSimtBoundaryFusion(indirect_load);
  const af::AscNodePtr post_reduce = is_local_target_only ? nullptr : GetPostReduceConsumer(indirect_load);
  simt.has_post_reduce = post_reduce != nullptr;
  const auto inputs = indirect_load->inputs();
  GE_ASSERT_TRUE(inputs.size() == 2UL, "Invalid IndirectLoad SIMT input number:%zu, expect 2.", inputs.size());
  simt.index_result_tensor_id = inputs[kIndexTensorIndex]->attr.mem.tensor_id;
  simt.index_dtype = inputs[kIndexTensorIndex]->attr.dtype;
  simt.value_tensor_id = indirect_load->outputs()[0]->attr.mem.tensor_id;

  SimtLoweringSets sets;
  GE_ASSERT_SUCCESS(CollectSimtLoweringSets(indirect_load, graph_nodes, is_local_target_only, simt, sets));
  GE_ASSERT_SUCCESS(ClassifySimtLoweringNodes(graph_nodes, sets.index_set, sets.output_set, sets.chain_builds,
                                              sets.keep_chain, sets.index_nodes, sets.output_load_nodes, simt));
  GE_ASSERT_SUCCESS(BuildSimtOutputChainMetadata(indirect_load, sets.output_root, is_local_target_only, simt));

  NodePath index_load_nodes;
  std::unordered_map<std::string, SimtLoadAddressSource> output_sources;
  GE_ASSERT_SUCCESS(
      CollectSimtLoadAddressSources(sets.index_nodes, sets.output_load_nodes, index_load_nodes, output_sources));

  bool mixed_index_views = false;
  const bool store_targets_fit_uint32 = StoreTargetsFitUint32(simt.output_chains, metadata.logical_view.output);
  LogicalTensorView policy_index_view;
  GE_ASSERT_SUCCESS(BuildSimtPolicyMetadata(metadata.logical_view, sets.index_nodes, static_cast<size_t>(metadata.axis),
                                            metadata.access_info.can_use_simt_structured, mixed_index_views,
                                            store_targets_fit_uint32, simt.policy, policy_index_view));
  AppendSimtLoadMetadata(simt, index_load_nodes, sets.output_load_nodes, output_sources, policy_index_view,
                         metadata.logical_view.output, mixed_index_views);
  return af::SUCCESS;
}
}  // namespace

// [共享 side-input 外部 store] 调度侧区域折叠：输出链侧节点被 IL 前向闭包外直连
// Store 消费（融合 kernel 的另一路输出，如 embedding 查表融合图中位置编码 broadcast
// 侧输入被独立物化）且该 Store 消费者全部为 Output 时，连同其生产链纳入 SIMT 区域
// （获得 skip 角色、跳过普通调度发射）；不纳入则其普通 VectorFunc 读不到生产者
// tensor（已被求值器折叠），目标 buffer 永不写入。
// 相交基 = IL 输出各 Store 终态生产链的求值器节点并集（与 lowering 侧
// CollectSimtSharedValueStoreBuilds 的 evaluator_nodes 初始构造同源：同样的回溯边界、
// 同样的从各值侧链生产者起步），并随每次折叠的生产链扩张实现真不动点（链式共享
// store 逐路命中）——两侧纳入判定互为充要，杜绝"调度侧折叠而 lowering 不收链"（目标
// buffer 静默丢写）与反向（无 scalar 角色断言/与父图双写）。生产链与基不相交的独立
// 输出保持普通调度发射。
void FoldSimtSharedValueStores(const af::AscNodePtr &indirect_load, const af::AscNodePtr &index_root,
                               const std::vector<af::AscNodePtr> &terminal_stores,
                               std::unordered_set<const af::AscNode *> &region) {
  const auto owner_graph = indirect_load->GetOwnerComputeGraph();
  if (owner_graph == nullptr) {
    return;
  }
  NodeSet shared_base;
  for (const auto &terminal : terminal_stores) {
    NodeSet chain_nodes;
    if (TryCollectSimtSharedValueChain(terminal, indirect_load, index_root, chain_nodes)) {
      shared_base.insert(chain_nodes.begin(), chain_nodes.end());
    }
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (const auto &graph_node : owner_graph->GetDirectNode()) {
      const auto node = std::dynamic_pointer_cast<af::AscNode>(graph_node);
      if (node == nullptr || region.count(node.get()) != 0UL) {
        continue;
      }
      NodeSet chain_nodes;
      if (!TryCollectSimtSharedValueChain(node, indirect_load, index_root, chain_nodes)) {
        continue;
      }
      const bool connected =
          std::any_of(chain_nodes.begin(), chain_nodes.end(),
                      [&shared_base](const af::AscNode *chain_node) { return shared_base.count(chain_node) != 0UL; });
      if (!connected) {
        continue;
      }
      region.insert(chain_nodes.begin(), chain_nodes.end());
      region.emplace(node.get());
      shared_base.insert(chain_nodes.begin(), chain_nodes.end());
      changed = true;
    }
  }
}

// [SK窗口可行性] 现场判定 index 源头收敛性（不依赖候选流程构建的 AccessInfo attr——
// attr 写在先跑的 SIMD/SIMT 候选图副本上，SK 候选副本从原图拷贝时为空，跨副本读取
// 会把收敛形态误判为非收敛而误触发重定向）。视图直接取 IL 两个输入生产者的输出
// 视图，与 HasZeroStrideOnInputPayload / IsIndexPayloadInvariantFromSources 同源。
bool IsIndexSourceConverged(const af::AscNodePtr &indirect_load) {
  if (indirect_load == nullptr) {
    return false;
  }
  const auto input_producer = GetInputProducer(indirect_load, kInputTensorIndex);
  const auto index_producer = GetInputProducer(indirect_load, kIndexTensorIndex);
  if (input_producer == nullptr || index_producer == nullptr) {
    return false;
  }
  const auto input = GetNodeOutputView(input_producer);
  const auto index = GetNodeOutputView(index_producer);
  int64_t axis = -1L;
  // 注意 GetAttrValue 返回 graphStatus（成功为 0），不能以 !status 判定失败。
  if (indirect_load->attr.ir_attr == nullptr || indirect_load->attr.ir_attr->GetAttrValue("axis", axis) != 0 ||
      axis < 0L) {
    return false;
  }
  const size_t axis_index = static_cast<size_t>(axis);
  return HasZeroStrideOnInputPayload(input, index, axis_index) ||
         IsIndexPayloadInvariantFromSources(indirect_load, input, index, axis_index);
}

namespace {
// 单个 tensor 视图是否将被通用对齐 pad: 与 MayHaveVectorizedPadding 同门槛
// （vectorized 视图至少两轴才有行间 padding 可言），尾轴宽度按 dtype 对齐 32B 块
// （ONE_BLK_SIZE同源）有余，即对齐后将引入行间空洞（对齐公式与Tiler::TensorActualSize 的
// 尾轴 pad 同源。只判静态可证的非对齐：动态shape不动评分，codegen 兜底降级（GenerateSimd padded视图检查）仍兜底正确性
bool PredictTensorTailPadding(const af::AscTensorAttr &attr) {
  if (attr.axis.size() != attr.repeats.size() || attr.vectorized_axis.size() != attr.vectorized_strides.size() ||
      attr.vectorized_axis.size() <= 1UL) {
    return false;
  }
  if (af::SymbolicUtils::StaticCheckEq(attr.vectorized_strides.back(), af::sym::kSymbolZero) == af::TriBool::kTrue) {
    return false;
  }
  const auto axis_it = std::find(attr.axis.begin(), attr.axis.end(), attr.vectorized_axis.back());
  if (axis_it == attr.axis.end()) {
    return false;
  }
  const size_t axis_pos = static_cast<size_t>(std::distance(attr.axis.begin(), axis_it));
  int64_t tail_size = 0L;
  if (!attr.repeats[axis_pos].GetConstValue(tail_size) || tail_size <= 1L) {
    return false;
  }
  const int64_t dtype_size = static_cast<int64_t>(af::GetSizeByDataType(attr.dtype));
  constexpr int64_t kAlignBlkBytes = 32L;
  const int64_t blk_elems = kAlignBlkBytes / dtype_size;
  return blk_elems > 0L && tail_size % blk_elems != 0L;
}
}  // namespace

bool PredictSimdAlignmentPadding(const af::AscNodePtr &node) {
  if (node == nullptr || node->outputs().empty() || node->inputs().size() <= kIndexTensorIndex) {
    return false;
  }
  // 与 FinalizeLoweringMetadata pre-check 的两视图对称：输出 + 索引（变位宽生产者
  // （cast）产生的索引缓冲同样会被通用对齐 pad）。
  return PredictTensorTailPadding(node->outputs()[0]->attr) ||
         PredictTensorTailPadding(node->inputs()[kIndexTensorIndex]->attr);
}

namespace {

// [SIMT index 闭包预计算] 调度期判定并 stash scratch 需求：CalcTmpBufSize（impl
// 注册库）只读 ext attr，不跨库回调本库符号；codegen 期用同一 builder 再判一次
// 决定是否发射（两处图副本结构漂移时以 tmp 缺失/白分配为安全方向）。
// [列分块 × prepass scratch] 边界化列分块把执行行宽切成 col（< 逻辑尾轴 inner）时，
// prepass 的整行对齐前置（CanUseSimtIndexPrepass 按 plan.inner_size 整行判定
// row_aligned）静态不可证，codegen 期必回退 Index() 标量折叠——调度期 stash 的
// 整行宽 scratch 是纯白分配，且以常数项顶爆 b0=Max(列块, demand) 的 UB 下界（大
// 行宽形态 6×Align(inner×4,32) 超 UB 误杀边界化模板）。此形态不 stash：-1 tmp
// 缺失使发射侧 find(-1L) 即拒（tmp 缺失为安全方向，与上方漂移防护同哲学）；
// col==0（无列分块）或 col>=inner（未切小）时保持 stash 行为不变。inner_size 在
// eligible 前置下必为正常量，GetConstValue 失败时保守走 stash（与既有行为一致）。
af::Status FinalizeSimtIndexPrepassDemand(const af::AscNodePtr &node) {
  SimtIndexPrepassPlan prepass_plan;
  GE_ASSERT_SUCCESS(BuildSimtIndexPrepassPlan(*node, prepass_plan));
  const int64_t column_tile_inner = GetSimtColumnTileInner(node);
  int64_t prepass_inner = 0L;
  if (prepass_plan.eligible && column_tile_inner > 0L && prepass_plan.inner_size.GetConstValue(prepass_inner) &&
      prepass_inner > column_tile_inner) {
    GELOGI(
        "[IndirectLoad] Skip SIMT prepass tmp demand stash: column tile[%d] < inner[%d], "
        "prepass row alignment is statically unprovable, node[%s].",
        static_cast<int32_t>(column_tile_inner), static_cast<int32_t>(prepass_inner), node->GetNamePtr());
  } else {
    GE_ASSERT_SUCCESS(SetSimtIndexPrepassTmpDemand(node, prepass_plan));
  }
  return af::SUCCESS;
}

}  // namespace

af::Status FinalizeLoweringMetadata(const af::AscNodePtr &node, bool &is_supported) {
  is_supported = false;
  GE_ASSERT_NOTNULL(node);
  const auto template_id = ::ascir::GetTemplateIdOrDefault(*node);
  GE_ASSERT_TRUE(
      template_id == ::ascir::TemplateId::kIndirectLoadSimd || template_id == ::ascir::TemplateId::kIndirectLoadSimt,
      "IndirectLoad lowering metadata only supports SIMD/SIMT, node = %s", node->GetNamePtr());
  IndirectLoadLoweringMetadata metadata;
  GE_ASSERT_SUCCESS(GetTemplateLogicalView(node, metadata.logical_view));
  GE_ASSERT_SUCCESS(AnalyzeIndirectLoadAccess(node, metadata.logical_view, metadata.access_info));
  TemplateAxes axes;
  GE_ASSERT_SUCCESS(GetTemplateAxes(node, axes));
  metadata.axis = metadata.access_info.axis;
  metadata.outer_axis = axes.outer_axis;
  Implementation implementation;
  GE_ASSERT_SUCCESS(GetImplementation(node, implementation));
  if (template_id == ::ascir::TemplateId::kIndirectLoadSimd) {
    // [padded 视图强制 strided] 通用对齐把视图尾轴 pad 到对齐块（如 [32行, 4有效+4空洞]
    // 的行 stride 8）时，dense facade（RegGather）线性稠密读写与视图布局不符——输出侧稠密
    // 写出被下游按 strided 行解释（数值错乱），索引侧按紧凑布局连续读越过真实数据（越界
    // 读表 AIC 341）。strided facade 按视图 strides 逐行寻址，与 padded 视图自洽。输出与
    // 索引两视图都判：变位宽生产者（cast）产生的索引缓冲同样会被通用对齐 pad。
    // [padded 判定源] 必须用 tensor 的 vectorized_strides（通用对齐改写的向量化视图，
    // Tiler::TensorActualSize 的 actual_size 公式同源）而非 logical_view 的 strides
    // （图原生视图，可能仍为稠密 (4,1)，而对齐已把 vectorized_strides 改写为 (8,1)——
    // 生产 gather+sum 即此：判定读 logical 层会漏判）。
    // [判定方向保守] 物理跨度（Σ(size-1)*stride+1）无法静态证明等于逻辑元素积（Πsize）
    // 即视为存在 pad——动态 shape 下对齐取整表达式（Ceiling(Rational..)）通常无法证明相等，
    // 误判只降级 strided（正确性保持），漏判则产生越界。
    const auto &simd_out_attr = node->outputs()[0]->attr;
    const bool out_padded = MayHaveVectorizedPadding(simd_out_attr.axis, simd_out_attr.repeats,
                                                     simd_out_attr.vectorized_axis, simd_out_attr.vectorized_strides);
    const auto &simd_index_attr = node->inputs()[kIndexTensorIndex]->attr;
    const bool index_padded =
        MayHaveVectorizedPadding(simd_index_attr.axis, simd_index_attr.repeats, simd_index_attr.vectorized_axis,
                                 simd_index_attr.vectorized_strides);
    GELOGI("[IndirectLoad] SIMD fallback pre-check at lowering: node[%s] out_padded[%d] index_padded[%d].",
           node->GetNamePtr(), static_cast<int>(out_padded), static_cast<int>(index_padded));
    const bool strided = metadata.logical_view.input.kind != IndirectLoadLayoutKind::kDense ||
                         metadata.logical_view.index.kind != IndirectLoadLayoutKind::kDense || out_padded ||
                         index_padded;
    metadata.simd.fallback = strided                                        ? SimdFallback::kStrided
                             : implementation == Implementation::kGatherApi ? SimdFallback::kGatherApi
                                                                            : SimdFallback::kRegisterGather;
    metadata.simd.try_embedding =
        implementation == Implementation::kDefault && metadata.access_info.can_use_simd_embedding;
  } else {
    if (metadata.logical_view.input.sizes.size() >= 64UL) {
      GELOGI("[IndirectLoad] Reject SIMT lowering metadata for node[%s]: rank[%zu] must be smaller than 64.",
             node->GetNamePtr(), metadata.logical_view.input.sizes.size());
      return af::SUCCESS;
    }
    GE_ASSERT_SUCCESS(BuildSimtLoweringMetadata(node, metadata));
    GE_ASSERT_SUCCESS(ValidateSimtOutputPlan(metadata.simt));
    // [SIMT index 闭包预计算] 调度期 stash prepass scratch 需求（判定与列分块跳过
    // 逻辑见 FinalizeSimtIndexPrepassDemand）。
    GE_ASSERT_SUCCESS(FinalizeSimtIndexPrepassDemand(node));
  }
  GE_ASSERT_SUCCESS(SetIndirectLoadAccessInfo(node, metadata.access_info));
  GE_ASSERT_SUCCESS(SetLoweringMetadata(node, metadata));
  is_supported = true;
  return af::SUCCESS;
}

bool IsDenseEquivalentView(const LogicalTensorView &load_view, const LogicalTensorView &output_view) {
  if (load_view.sizes.size() != load_view.strides.size() || output_view.sizes.size() != output_view.strides.size()) {
    return false;
  }
  // 两侧 axis_ids 齐备且为同一组轴时轴序必须一致：转置视图（Load→Transpose）即使自身稠密、
  // 元素总数与输出相同，直接用 output_index 寻址读到的也是转置前的元素。轴集合不同（调度期
  // 合轴/拆轴后的视图）不在此判定，沿用下方的稠密与元素总数比较。
  if (load_view.axis_ids.size() == load_view.sizes.size() && output_view.axis_ids.size() == output_view.sizes.size() &&
      load_view.sizes.size() == output_view.sizes.size() && load_view.axis_ids != output_view.axis_ids &&
      std::is_permutation(load_view.axis_ids.begin(), load_view.axis_ids.end(), output_view.axis_ids.begin())) {
    return false;
  }
  af::Expression load_total = af::sym::kSymbolOne;
  af::Expression expected_stride = af::sym::kSymbolOne;
  bool has_dense_tail = false;
  for (size_t rev = 0UL; rev < load_view.sizes.size(); ++rev) {
    const size_t dim = load_view.sizes.size() - 1UL - rev;
    const bool unit_size = af::SymbolicUtils::StaticCheckEq(load_view.sizes[dim], af::ops::One) == af::TriBool::kTrue;
    const bool zero_stride =
        af::SymbolicUtils::StaticCheckEq(load_view.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue;
    if (unit_size || zero_stride) {
      continue;  // 退化轴不参与连续性与计数
    }
    if (!has_dense_tail) {
      // 最右侧有效轴必须 stride==1
      if (af::SymbolicUtils::StaticCheckEq(load_view.strides[dim], af::ops::One) != af::TriBool::kTrue) {
        return false;
      }
      has_dense_tail = true;
    } else if (af::SymbolicUtils::StaticCheckEq(load_view.strides[dim], expected_stride) != af::TriBool::kTrue) {
      return false;
    }
    expected_stride = af::sym::Mul(load_view.sizes[dim], expected_stride);
    load_total = af::sym::Mul(load_view.sizes[dim], load_total);
  }
  af::Expression output_total = af::sym::kSymbolOne;
  for (const auto &size : output_view.sizes) {
    output_total = af::sym::Mul(size, output_total);
  }
  return af::SymbolicUtils::StaticCheckEq(load_total, output_total) == af::TriBool::kTrue;
}

af::Status ClassifyIndirectLoadLayout(const LogicalTensorView &logical, IndirectLoadTensorLayout &layout,
                                      bool allow_non_overlapping_zero_stride,
                                      bool allow_transposed_zero_stride_broadcast,
                                      bool allow_non_overlapping_permuted) {
  GE_ASSERT_TRUE(IsValidLogicalTensorView(logical), "IndirectLoad input layout rank is invalid.");
  static_cast<LogicalTensorView &>(layout) = logical;
  layout.kind = IndirectLoadLayoutKind::kUnsupported;
  layout.physical_repeats = logical.sizes;

  if (TryClassifyDynamicShapeLayout(logical, layout)) {
    return af::SUCCESS;
  }
  af::Expression physical_span = af::sym::kSymbolOne;
  bool has_zero_stride = false;
  bool has_physical_gap = false;
  for (size_t index = logical.sizes.size(); index > 0UL; --index) {
    const size_t dim = index - 1UL;
    const auto dim_kind = ClassifyTensorDim(logical.sizes[dim], logical.strides[dim]);
    if (dim_kind == TensorDimKind::kIllegal) {
      return af::SUCCESS;
    }
    if (dim_kind == TensorDimKind::kZeroStride) {
      layout.physical_repeats[dim] = af::sym::kSymbolOne;
      has_zero_stride = true;
      continue;
    }
    if (af::SymbolicUtils::StaticCheckLt(logical.strides[dim], physical_span) != af::TriBool::kFalse) {
      // 行主序单调性证明失败，依次尝试转置稠密（倍数链）与转置间隙（升序跨度，仅调用方
      // 允许时）证明非重叠；均证不出维持 kUnsupported。
      if (!TryClassifyTransposedDenseLayout(logical, layout, allow_transposed_zero_stride_broadcast) &&
          allow_non_overlapping_permuted) {
        static_cast<void>(
            TryClassifyNonOverlappingPermutedLayout(logical, layout, allow_transposed_zero_stride_broadcast));
      }
      return af::SUCCESS;
    }
    has_physical_gap =
        has_physical_gap || af::SymbolicUtils::StaticCheckEq(logical.strides[dim], physical_span) != af::TriBool::kTrue;
    physical_span = physical_span + (logical.sizes[dim] - af::sym::kSymbolOne) * logical.strides[dim];
  }
  if (has_zero_stride && has_physical_gap) {
    if (allow_non_overlapping_zero_stride) {
      layout.kind = IndirectLoadLayoutKind::kStrided;
      layout.physical_repeats = logical.sizes;
    }
    return af::SUCCESS;
  }
  layout.kind = has_zero_stride
                    ? IndirectLoadLayoutKind::kZeroStrideCompact
                    : (has_physical_gap ? IndirectLoadLayoutKind::kStrided : IndirectLoadLayoutKind::kDense);
  return af::SUCCESS;
}

af::Status ValidateIndirectLoadOutputLayout(const LogicalTensorView &output) {
  GE_ASSERT_TRUE(IsValidLogicalTensorView(output), "IndirectLoad output layout rank is invalid.");
  af::Expression expected_stride = af::sym::kSymbolOne;
  for (size_t index = output.sizes.size(); index > 0UL; --index) {
    const size_t dim = index - 1UL;
    if (af::SymbolicUtils::StaticCheckEq(output.sizes[dim], af::sym::kSymbolOne) == af::TriBool::kTrue) {
      continue;
    }
    GE_ASSERT_TRUE(af::SymbolicUtils::StaticCheckEq(output.strides[dim], expected_stride) == af::TriBool::kTrue,
                   "IndirectLoad output must use a dense contiguous layout.");
    expected_stride = af::sym::Mul(expected_stride, output.sizes[dim]);
  }
  return af::SUCCESS;
}

// Classifies the layout of an IndirectLoad output Store target.  The supported
// non-dense form mirrors a ConcatKernel slice view: a contiguous suffix starting
// at the innermost dim, arbitrary positive static strides on the prefix dims, and
// a provably non-negative static offset.
// Every stride (including dims skipped below) must be provably positive.
af::Status ClassifyIndirectLoadStoreTarget(const std::vector<af::Expression> &sizes,
                                           const std::vector<af::Expression> &strides, const af::Expression &offset,
                                           IndirectLoadStoreKind &kind) {
  GE_ASSERT_TRUE(!sizes.empty() && sizes.size() == strides.size(),
                 "IndirectLoad store target rank is invalid, sizes:%zu, strides:%zu.", sizes.size(), strides.size());
  kind = IndirectLoadStoreKind::kUnsupported;
  if (af::SymbolicUtils::StaticCheckGe(offset, af::sym::kSymbolZero) != af::TriBool::kTrue) {
    return af::SUCCESS;
  }
  for (const af::Expression &stride : strides) {
    if (af::SymbolicUtils::StaticCheckGt(stride, af::sym::kSymbolZero) != af::TriBool::kTrue) {
      return af::SUCCESS;
    }
  }
  af::Expression expected_stride = af::sym::kSymbolOne;
  bool has_contiguous_suffix = false;
  for (size_t index = sizes.size(); index > 0UL; --index) {
    const size_t dim = index - 1UL;
    if (af::SymbolicUtils::StaticCheckEq(sizes[dim], af::sym::kSymbolOne) == af::TriBool::kTrue) {
      continue;
    }
    if (!has_contiguous_suffix) {
      if (af::SymbolicUtils::StaticCheckEq(strides[dim], expected_stride) != af::TriBool::kTrue) {
        return af::SUCCESS;
      }
      has_contiguous_suffix = true;
      expected_stride = af::sym::Mul(expected_stride, sizes[dim]);
      continue;
    }
    if (af::SymbolicUtils::StaticCheckEq(strides[dim], expected_stride) == af::TriBool::kTrue) {
      expected_stride = af::sym::Mul(expected_stride, sizes[dim]);
      continue;
    }
    kind = IndirectLoadStoreKind::kSliceStrided;
    return af::SUCCESS;
  }
  kind = IndirectLoadStoreKind::kDense;
  return af::SUCCESS;
}

af::Status SetImplementation(const af::AscNodePtr &node, Implementation implementation) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kImplementationAttr, static_cast<int64_t>(implementation)),
                 "Set IndirectLoad implementation failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

af::Status GetImplementation(const af::AscNodePtr &node, Implementation &implementation) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  implementation = static_cast<Implementation>(op_desc->TryGetExtAttr(kImplementationAttr, -1L));
  GE_ASSERT_TRUE(implementation == Implementation::kDefault || implementation == Implementation::kGatherApi ||
                     implementation == Implementation::kEmbeddingBagReduce,
                 "IndirectLoad implementation is missing or invalid, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

// [embedding-bag 规约直出] 形态判定：Rank3 embedding-bag（gather axis=0、index 沿
// payload 维广播、表行内列 dense、表行不随尾轴变化、输出稠密）+ 尾轴单 Sum 的直接
// post-Reduce。该形态下 AR 布局（行=输出对、行内=尾轴）使 gather 的表行方向与规约
// 行内方向正交，逐元素读散 + 行号重复解析；专用实现以 RA 布局（行=(gather 轴,尾轴)、
// 行内=payload 列）整行搬运后分组规约。判据全部来自静态可证的布局特征，任一动态/
// 不匹配即保持既有实现。判定拆分为消费者形态/布局/载荷/UB 可行四组子判据。

namespace indirect_load_detail {
// 消费者形态：Sum 是 IndirectLoad 的直接唯一 post-Reduce（FindPostReduceChain 为
// 传递 BFS，可能返回非直接消费者，需显式校验生产者回链与 IL 单出边）。
// 单出边判定内联实现（与 v35/ascir/reg_func/reduce_reuse_utils.h 的 HasSingleOutNode
// 同语义），避免 common 层对 v35 头的跨层 include 依赖。
bool IsBagReduceConsumerShape(const af::AscNodePtr &indirect_load, const af::AscNodePtr &reduce) {
  if (reduce == nullptr || !af::ops::IsOps<af::ascir_op::Sum>(reduce) || reduce->inputs().size() != 1UL ||
      reduce->outputs().size() != 1UL) {
    return false;
  }
  return GetInputProducer(reduce, 0UL) == indirect_load && indirect_load->GetOutAllNodes().size() == 1UL;
}

// 布局判据（索引与输出）：索引物理视图 [gather 轴, payload, 尾轴] 的行距 = 尾轴长度、payload 维
// 步长 = 0、尾轴步长 = 1——行搬运 kernel 以 (组号 * 尾轴长度 + lookup) 为索引逻辑序号；输出
// 视图稠密 [payload * 尾轴长度, 尾轴长度, 1]——行首元素的输出逻辑序号为
// 组号 * payload * 尾轴长度 + lookup。
bool IsBagReduceIndexOutputLayout(const TemplateLogicalView &logical_view,
                                  const std::vector<af::Expression> &index_strides) {
  if (index_strides.size() != 3UL || logical_view.output.strides.size() != 3UL) {
    return false;
  }
  const af::Expression tail_size = logical_view.output.sizes[2];
  const af::Expression tail_stride = index_strides[2];
  // 索引物理视图：行距 = 尾轴长度、payload 维 stride = 0、尾轴 stride = 1。
  if (af::SymbolicUtils::StaticCheckEq(index_strides[0], tail_size) != af::TriBool::kTrue ||
      af::SymbolicUtils::StaticCheckEq(index_strides[1], af::sym::kSymbolZero) != af::TriBool::kTrue ||
      af::SymbolicUtils::StaticCheckEq(tail_stride, af::sym::kSymbolOne) != af::TriBool::kTrue) {
    return false;
  }
  return af::SymbolicUtils::StaticCheckEq(logical_view.output.strides[1], tail_size) == af::TriBool::kTrue &&
         af::SymbolicUtils::StaticCheckEq(logical_view.output.strides[2], af::sym::kSymbolOne) == af::TriBool::kTrue &&
         af::SymbolicUtils::StaticCheckEq(logical_view.output.strides[0], logical_view.output.sizes[1] * tail_size) ==
             af::TriBool::kTrue;
}

// 布局判据：Rank3、归约轴 == value 尾轴（Reduce 输出尾轴 repeat=1 且 stride==0）、
// 表行内列 dense（payload 维 input stride==1）、表行不随尾轴变化（尾轴维 stride==0）。
bool IsBagReduceLogicalLayout(const TemplateLogicalView &logical_view, const af::AscTensorAttr &value_attr,
                              const af::AscTensorAttr &reduce_out, const std::vector<af::Expression> &index_strides) {
  if (logical_view.input.sizes.size() != 3UL || logical_view.input.strides.size() != 3UL ||
      value_attr.axis.size() != 3UL || value_attr.repeats.size() != 3UL || value_attr.strides.size() != 3UL ||
      reduce_out.repeats.size() != 3UL || reduce_out.strides.size() != 3UL) {
    return false;
  }
  if (af::SymbolicUtils::StaticCheckEq(reduce_out.repeats[2], af::sym::kSymbolOne) != af::TriBool::kTrue ||
      af::SymbolicUtils::StaticCheckEq(reduce_out.strides[2], af::sym::kSymbolZero) != af::TriBool::kTrue) {
    return false;
  }
  int64_t payload_stride = 0L;
  int64_t input_tail_stride = 0L;
  if (!logical_view.input.strides[1].GetConstValue(payload_stride) || payload_stride != 1L) {
    return false;
  }
  if (!logical_view.input.strides[2].GetConstValue(input_tail_stride) || input_tail_stride != 0L) {
    return false;
  }
  // 表行距须等于 payload：行搬运 kernel 以行号 * payload 计算表行地址，表为带补齐或转置的
  // 非紧凑视图时读到的会是错位数据。
  int64_t input_row_stride = 0L;
  if (!logical_view.input.strides[0].GetConstValue(input_row_stride) ||
      af::SymbolicUtils::StaticCheckEq(logical_view.output.sizes[1], af::Symbol(input_row_stride)) !=
          af::TriBool::kTrue) {
    return false;
  }
  return indirect_load_detail::IsBagReduceIndexOutputLayout(logical_view, index_strides);
}

// 载荷判据：payload 静态、为 4 的倍数且不超过 128（行搬运 kernel 每个 lane 一次 16 字节读，
// lanes_per_row = payload/4 需为 1~32 的整数）；尾轴静态（UB 可行性与行数上界依赖）；
// value dtype 为 float（128 位读与 Reduce 搬运发射均按 4 字节元素展开）。
bool IsBagReducePayloadCompat(const TemplateLogicalView &logical_view, const af::AscTensorAttr &value_attr) {
  int64_t payload = 0L;
  if (!logical_view.output.sizes[1].GetConstValue(payload) || payload < 4L || payload > 128L || payload % 4L != 0L) {
    return false;
  }
  int64_t tail = 0L;
  if (!logical_view.output.sizes[2].GetConstValue(tail) || tail <= 0L) {
    return false;
  }
  return value_attr.dtype == af::DT_FLOAT;
}

// 行窗口的 UB 可行性：行窗口走节点 tmp 缓冲（尺寸随块内输出对数增长，进入 tiling 的 UB
// 模型），最小占用为两组行（块边界最多跨两个不完整组）加一组规约落地。最小占用放不下
// 时任何 tiling 都无解，必须在标记前排除。预算取平台 UB 的 3/4：扣除 SIMT 栈保留区与
// 固定开销后，至少留 1/4 给局部目标缓冲与输出队列（块取最小时它们最小）。
constexpr int64_t kBagReduceSimtReservedUbBytes = 40960L;
constexpr int64_t kBagReduceFixedUbBytes = 41024L;
// 平台 UB 尺寸未知时（如只设置了 SoC 版本的调度层单测环境）的保守评估值：取本形态面向的
// 向量核 UB 下限 192KB。
constexpr int64_t kBagReduceDefaultUbBytes = 196608L;

bool IsBagReduceWindowFeasible(const int64_t payload, const int64_t tail) {
  ge::PlatformInfo platform_info;
  if (!ge::PlatformContext::GetInstance().TryGetInitializedPlatformInfo(platform_info) || platform_info.ub_size <= 0L) {
    platform_info.ub_size = kBagReduceDefaultUbBytes;
  }
  const int64_t group_bytes = tail * payload * static_cast<int64_t>(sizeof(float));
  const int64_t min_window_bytes = 2L * group_bytes + payload * static_cast<int64_t>(sizeof(float));
  const int64_t budget = platform_info.ub_size - kBagReduceSimtReservedUbBytes - kBagReduceFixedUbBytes;
  return min_window_bytes * 4L <= budget * 3L;
}
}  // namespace indirect_load_detail

namespace {
// [embedding-bag 规约直出] 取 SIMT kernel 实际寻址使用的索引步长（与策略参数的取值顺序一致）：
// 优先取索引路径上第一个带零步长的视图（Broadcast 取其源视图，其余节点取输出视图）；路径上
// 没有零步长视图时（广播只表达在逻辑视图里的构图），取逻辑视图的索引步长。IL 输入边与逻辑
// 视图都可能已是稠密的展开视图，判定前须按此顺序还原。
// 索引链只有装载、广播、逐元素掩码几层；回溯超过该层数仍未找到即视为构图异常，停止回溯。
constexpr int32_t kBagIndexPathMaxHops = 32;

std::vector<af::Expression> FindBagIndexStrides(const af::AscNodePtr &indirect_load,
                                                const TemplateLogicalView &logical_view) {
  af::AscNodePtr node = GetInputProducer(indirect_load, kIndexTensorIndex);
  for (int32_t hops = 0; node != nullptr && hops < kBagIndexPathMaxHops; ++hops) {
    const std::vector<af::Expression> *strides = nullptr;
    if (af::ops::IsOps<af::ascir_op::Broadcast>(node) && !node->inputs().empty()) {
      strides = &node->inputs()[0]->attr.strides;
    } else if (!node->outputs().empty()) {
      strides = &node->outputs()[0]->attr.strides;
    }
    bool has_zero_stride = false;
    if (strides != nullptr && strides->size() == 3UL) {
      for (const af::Expression &stride : *strides) {
        has_zero_stride =
            has_zero_stride || af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) == af::TriBool::kTrue;
      }
      if (has_zero_stride) {
        return *strides;
      }
    }
    node = GetInputProducer(node, 0UL);
  }
  return logical_view.index.strides;
}
}  // namespace

bool TryMarkEmbeddingBagReduce(const af::AscNodePtr &indirect_load) {
  if (indirect_load == nullptr || !af::ops::IsOps<af::ascir_op::IndirectLoad>(indirect_load)) {
    return false;
  }
  const af::AscNodePtr reduce = GetPostReduceConsumer(indirect_load);
  if (!indirect_load_detail::IsBagReduceConsumerShape(indirect_load, reduce)) {
    return false;
  }
  // gather 轴须为第 0 轴：行搬运 kernel 按输出第 0 轴的组号寻址，调度侧的分块对齐也作用于该轴。
  // GetAttrValue 成功返回 0，不能以逻辑非判定失败。
  int64_t gather_axis = -1L;
  if (indirect_load->attr.ir_attr == nullptr || indirect_load->attr.ir_attr->GetAttrValue("axis", gather_axis) != 0 ||
      gather_axis != 0L) {
    return false;
  }
  TemplateLogicalView logical_view;
  if (GetTemplateLogicalView(indirect_load, logical_view) != af::SUCCESS) {
    return false;
  }
  // 索引步长须在逻辑视图取到之后还原（路径上无零步长视图时取逻辑视图）。
  const std::vector<af::Expression> index_strides = FindBagIndexStrides(indirect_load, logical_view);
  const auto &value_attr = indirect_load->outputs()[0]->attr;
  if (!indirect_load_detail::IsBagReduceLogicalLayout(logical_view, value_attr, reduce->outputs()[0]->attr,
                                                      index_strides)) {
    return false;
  }
  if (!indirect_load_detail::IsBagReducePayloadCompat(logical_view, value_attr)) {
    return false;
  }
  // 表、索引、输出的最大元素偏移须可静态证明落在 32 位域内：行搬运 kernel 以 uint32 寻址，
  // 且本实现固定使用单套 body（不走按运行期偏移域选择宽度的双发 body）。
  if (!CanUseUint32Offsets(logical_view.input, logical_view.index, logical_view.output)) {
    return false;
  }
  int64_t bag_payload = 0L;
  int64_t bag_tail = 0L;
  if (!logical_view.output.sizes[1].GetConstValue(bag_payload) ||
      !logical_view.output.sizes[2].GetConstValue(bag_tail) ||
      !indirect_load_detail::IsBagReduceWindowFeasible(bag_payload, bag_tail)) {
    return false;
  }
  // index 沿 payload 维值不变：物理视图在广播展开后是 dense 的，值级不变性由
  // 访问分析（源头回溯/视图证据）给出，can_use_simt_structured 已含该条件。
  IndirectLoadAccessInfo access_info;
  if (GetIndirectLoadAccessInfo(indirect_load, access_info) != af::SUCCESS || !access_info.can_use_simt_structured) {
    return false;
  }
  if (SetImplementation(indirect_load, Implementation::kEmbeddingBagReduce) != af::SUCCESS) {
    return false;
  }
  GELOGI("[IndirectLoad] Mark node[%s] as embedding-bag reduce implementation (row copy + RA reduce).",
         indirect_load->GetNamePtr());
  return true;
}

bool ShouldApplyInputInnerVectorization(const af::AscNodePtr &node) {
  const TemplateRole role = GetTemplateRole(node);
  return role == TemplateRole::kSimdInputPre || role == TemplateRole::kSimdInputPreStridedUbPath ||
         role == TemplateRole::kSkInputBoundary;
}

af::AscNodePtr GetInputProducer(const af::AscNodePtr &node, size_t input_index) {
  auto input_anchor = node == nullptr ? nullptr : node->GetInDataAnchor(input_index);
  if (input_anchor == nullptr || input_anchor->GetPeerOutAnchor() == nullptr) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<af::AscNode>(input_anchor->GetPeerOutAnchor()->GetOwnerNode());
}

namespace {
std::vector<af::AscNodePtr> CollectIndirectLoadNodes(const af::AscGraph &graph) {
  std::vector<af::AscNodePtr> nodes;
  for (const af::AscNodePtr &node : graph.GetAllNodes()) {
    if (af::ops::IsOps<af::ascir_op::IndirectLoad>(node)) {
      nodes.push_back(node);
    }
  }
  return nodes;
}
}  // namespace

af::AscNodePtr FindIndirectLoadNode(const af::AscGraph &graph) {
  const auto nodes = CollectIndirectLoadNodes(graph);
  return nodes.empty() ? nullptr : nodes.front();
}

std::vector<af::AscNodePtr> GetAllIndirectLoadNodes(const af::AscGraph &graph) {
  return CollectIndirectLoadNodes(graph);
}

af::Status SetSimdInputInnerAxis(const af::AscNodePtr &node, af::AxisId axis) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimdInputInnerAxisHintAttr, static_cast<int64_t>(axis)),
                 "Set IndirectLoad SIMD input inner axis hint failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

af::AxisId GetSimdInputInnerAxis(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return af::kIdNone;
  }
  return node->GetOpDesc()->TryGetExtAttr(kSimdInputInnerAxisHintAttr, static_cast<int64_t>(af::kIdNone));
}

constexpr char kSimdIndexInnerAxisHintAttr[] = "af.internal.indirect_load.simd_index_inner_axis";

af::Status SetSimdIndexInnerAxis(const af::AscNodePtr &node, af::AxisId axis) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimdIndexInnerAxisHintAttr, static_cast<int64_t>(axis)),
                 "Set IndirectLoad SIMD index inner axis hint failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

af::AxisId GetSimdIndexInnerAxis(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return af::kIdNone;
  }
  return node->GetOpDesc()->TryGetExtAttr(kSimdIndexInnerAxisHintAttr, static_cast<int64_t>(af::kIdNone));
}

af::Status SetSimtGroupMember(const af::AscNodePtr &node) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimtGroupMemberAttr, true),
                 "Set IndirectLoad SIMT group member flag failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

bool IsSimtGroupMember(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return false;
  }
  return node->GetOpDesc()->TryGetExtAttr(kSimtGroupMemberAttr, false);
}

af::Status SetSimtBoundaryFusion(const af::AscNodePtr &node, bool enabled) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimtBoundaryFusionAttr, enabled),
                 "Set IndirectLoad SIMT boundary fusion flag failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

bool IsSimtBoundaryFusion(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return false;
  }
  return node->GetOpDesc()->TryGetExtAttr(kSimtBoundaryFusionAttr, false);
}

// [列分块] 读取边界化列分块的单次调用 inner 跨度（未标记或非法时返回 0）。
int64_t GetSimtColumnTileInner(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return 0L;
  }
  int64_t column_tile_inner = 0L;
  if (!af::AttrUtils::GetInt(node->GetOpDesc(), "af.internal.indirect_load.column_tile_inner", column_tile_inner)) {
    return 0L;
  }
  return column_tile_inner > 0L ? column_tile_inner : 0L;
}

constexpr char kSimtFusedPrimaryAttr[] = "af.internal.indirect_load.simt_fused_primary";
constexpr char kSimtFusedMembersAttr[] = "af.internal.indirect_load.simt_fused_members";

af::Status SetSimtFusedPrimary(const af::AscNodePtr &node, const std::vector<std::string> &member_names) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimtFusedPrimaryAttr, true),
                 "Set IndirectLoad SIMT fused primary flag failed, node = %s", node->GetNamePtr());
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimtFusedMembersAttr, member_names),
                 "Set IndirectLoad SIMT fused member names failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

bool IsSimtFusedPrimary(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return false;
  }
  return node->GetOpDesc()->TryGetExtAttr(kSimtFusedPrimaryAttr, false);
}

std::vector<std::string> GetSimtFusedMemberNames(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return {};
  }
  return node->GetOpDesc()->TryGetExtAttr(kSimtFusedMembersAttr, std::vector<std::string>{});
}

constexpr char kSimtFusedMergeInfoAttr[] = "af.internal.indirect_load.simt_fused_merge_info";

af::Status SetSimtFusedMergeInfo(const af::AscNodePtr &node, const SimtFusedMergeInfo &info) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimtFusedMergeInfoAttr, info),
                 "Set IndirectLoad SIMT fused merge info failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

SimtFusedMergeInfo GetSimtFusedMergeInfo(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return {};
  }
  return node->GetOpDesc()->TryGetExtAttr(kSimtFusedMergeInfoAttr, SimtFusedMergeInfo{});
}

// 逐 case 布局（与 runtime header 各 case 的字段一一对应，生成侧 static_assert 兜底漂移）：
//   kStaticPowerOfTwo: params 空（1）+ policy 空（1，全 constexpr 静态成员无存储）
//   kStaticInner:      params 1×S + policy 2×S（input_axis_stride 为 constexpr 无存储）
//   kStructuredMagic:  params 4×S + policy 7×S
//   kEmbedding:        params shape[3R]×S + policy (shape[3R]+magic[R]+shift[R]+stride)×S
//   kRecursive:        params shape[2R]×S + policy (shape[2R]+magic[R]+shift[R]+stride)×S
//   kStrided:          params shape[3R]×S + policy (shape[3R]+magic/shift/magic32/shift32[4R]+stride)×S
size_t SimtFusedPolicyBytes(const SimtAddressPolicy policy_case, const size_t rank, const size_t offset_size) {
  switch (policy_case) {
    case SimtAddressPolicy::kStaticPowerOfTwo:
      return 1UL;
    case SimtAddressPolicy::kStaticInner:
      return 2UL * offset_size;
    case SimtAddressPolicy::kStructuredMagic:
      return 7UL * offset_size;
    case SimtAddressPolicy::kEmbedding:
      return (5UL * rank + 1UL) * offset_size;
    case SimtAddressPolicy::kRecursive:
      return (4UL * rank + 1UL) * offset_size;
    default:
      GE_ASSERT_TRUE(policy_case == SimtAddressPolicy::kStrided, "Unknown policy case %d in fused policy bytes.",
                     static_cast<int64_t>(policy_case));
      return (7UL * rank + 1UL) * offset_size;
  }
}

size_t SimtFusedParamsBytes(const SimtAddressPolicy policy_case, const size_t rank, const size_t offset_size) {
  switch (policy_case) {
    case SimtAddressPolicy::kStaticPowerOfTwo:
      return 1UL;
    case SimtAddressPolicy::kStaticInner:
      return offset_size;
    case SimtAddressPolicy::kStructuredMagic:
      return 4UL * offset_size;
    case SimtAddressPolicy::kRecursive:
      return 2UL * rank * offset_size;
    default:
      GE_ASSERT_TRUE(policy_case == SimtAddressPolicy::kEmbedding || policy_case == SimtAddressPolicy::kStrided,
                     "Unknown policy case %d in fused params bytes.", static_cast<int64_t>(policy_case));
      return 3UL * rank * offset_size;
  }
}

bool SimtFusedEmitsDualOffsetBody(const std::vector<SimtFusedMemberPolicy> &members) {
  bool has_uint64_offset = false;
  for (const SimtFusedMemberPolicy &member : members) {
    if (member.policy != SimtAddressPolicy::kEmbedding || member.rank != 2UL || member.axis != 0L) {
      return false;
    }
    has_uint64_offset = has_uint64_offset || member.offset_width != SimtOffsetWidth::kUint32;
  }
  return has_uint64_offset;
}

uint32_t SimtFusedPolicyUbReserveBytes(const std::vector<SimtFusedMemberPolicy> &members) {
  bool all_offset_uint32 = true;
  for (const SimtFusedMemberPolicy &member : members) {
    all_offset_uint32 = all_offset_uint32 && member.offset_width == SimtOffsetWidth::kUint32;
  }
  const size_t body_offset_size = all_offset_uint32 ? 4UL : 8UL;
  const bool dual_offset_body = SimtFusedEmitsDualOffsetBody(members);
  size_t bytes = 0UL;
  for (const SimtFusedMemberPolicy &member : members) {
    bytes += SimtFusedPolicyBytes(member.policy, member.rank, body_offset_size);
    if (dual_offset_body) {
      bytes += SimtFusedPolicyBytes(member.policy, member.rank, 4UL);
    }
  }
  return static_cast<uint32_t>(bytes);
}

af::Status UpdateSimtFusedPolicyUbReserve(const af::AscGraph &graph, const af::AscNodePtr &fused_primary) {
  std::vector<SimtFusedMemberPolicy> member_policies;
  for (const std::string &member_name : GetSimtFusedMemberNames(fused_primary)) {
    const af::AscNodePtr member = graph.FindNode(member_name.c_str());
    GE_ASSERT_NOTNULL(member, "SIMT fused group member[%s] of primary[%s] is missing in graph[%s].",
                      member_name.c_str(), fused_primary->GetNamePtr(), graph.GetName().c_str());
    IndirectLoadLoweringMetadata metadata;
    GE_ASSERT_SUCCESS(GetLoweringMetadata(member, metadata));
    SimtFusedMemberPolicy member_policy;
    member_policy.policy = metadata.simt.policy.policy;
    member_policy.offset_width = metadata.simt.policy.offset_width;
    member_policy.rank = static_cast<uint32_t>(metadata.logical_view.input.sizes.size());
    member_policy.axis = metadata.axis;
    member_policies.emplace_back(member_policy);
  }
  SimtFusedMergeInfo merge_info = GetSimtFusedMergeInfo(fused_primary);
  merge_info.policy_ub_reserve_bytes = SimtFusedPolicyUbReserveBytes(member_policies);
  return SetSimtFusedMergeInfo(fused_primary, merge_info);
}

constexpr char kSimtFusedMemberEmittedAttr[] = "af.internal.indirect_load.simt_fused_member_emitted";

af::Status SetSimtFusedMemberEmitted(const af::AscNodePtr &node) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimtFusedMemberEmittedAttr, true),
                 "Set IndirectLoad SIMT fused member emitted flag failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

bool IsSimtFusedMemberEmitted(const af::AscNodePtr &node) {
  if (node == nullptr || node->GetOpDesc() == nullptr) {
    return false;
  }
  return node->GetOpDesc()->TryGetExtAttr(kSimtFusedMemberEmittedAttr, false);
}

bool IsSimtDirectGmLoadNode(const af::AscNodePtr &node) {
  return IsSimtDirectGmBoundary(node);
}

af::Status BuildSimtMergeSideLoadMetadata(const af::AscNodePtr &load, SimtLoadMetadata &metadata) {
  metadata = SimtLoadMetadata{};
  GE_ASSERT_NOTNULL(load);
  GE_ASSERT_TRUE(!load->outputs().empty() && load->outputs()[0] != nullptr,
                 "IndirectLoad SIMT merge side load[%s] has no output.", load->GetNamePtr());
  // 与单 gather 输出侧 load 同构的分类（kZeroOffset / kOutputOffset）。视图匹配成员 index
  // load 的 ② 形态无需特判：use_logical_offset 恒为 true，寻址按自身物理视图从 output_index
  // 坐标折叠——分类值在折叠路径下不被消费（单 gather 输出侧 load 同此），不存在 N 路
  // index_offset 歧义。
  if (SimtLoadUsesZeroOffset(load)) {
    metadata.address_source = SimtLoadAddressSource::kZeroOffset;
  } else {
    metadata.address_source = SimtLoadAddressSource::kOutputOffset;
  }
  metadata.node_name = load->GetName();
  // 输出侧 load 恒走逻辑偏移坐标折叠（与单 gather 输出侧一致）：物理 view 承载 strided/
  // 行广播/② 形态的正确寻址，行广播标记读改写前写入的节点 attr（跨漂移稳定）。
  metadata.use_logical_offset = true;
  metadata.physical_view = GetNodeOutputView(load);
  metadata.original_view = metadata.physical_view;
  metadata.is_row_broadcast = ascir::IsRowBroadcastLoad(*load);
  return af::SUCCESS;
}

af::Status ValidateSingleIndirectLoadNode(const af::AscGraph &graph, af::AscNodePtr &node) {
  node = nullptr;
  const auto nodes = CollectIndirectLoadNodes(graph);
  GE_ASSERT_TRUE(nodes.size() <= 1UL,
                 "[IndirectLoad] Graph[%s] contains multiple IndirectLoad nodes, first[%s], next[%s].",
                 graph.GetName().c_str(), nodes.empty() ? "<null>" : nodes[0]->GetNamePtr(),
                 nodes.size() < 2UL ? "<null>" : nodes[1]->GetNamePtr());
  node = nodes.empty() ? nullptr : nodes.front();
  if (node != nullptr) {
    GELOGD("[IndirectLoad] Graph[%s] found IndirectLoad node[%s].", graph.GetName().c_str(), node->GetNamePtr());
  }
  return af::SUCCESS;
}

bool GetPrebuiltYTilingCase(const af::AscGraph &graph, af::AxisId &tile_id,
                            std::pair<af::AxisPtr, af::AxisPtr> &tiling) {
  tile_id = af::kIdNone;
  tiling = {nullptr, nullptr};

  const af::AscNodePtr indirect_load = FindIndirectLoadNode(graph);
  if (indirect_load == nullptr) {
    return false;
  }

  const TemplateAxes axes = ReadTemplateAxes(indirect_load);
  if (axes.outer_axis == af::kIdNone) {
    // 模板候选全部被拒时节点无模板标注：节点存在不等于模板接管，此时不存在可预建
    // 的 tile 轴。返回 false 让调用方走通用 tiling case 生成，避免 kIdNone 毒化
    // PruneTilingCase 的轴查找（axis_id:-1 断言）。
    return false;
  }
  tile_id = axes.outer_axis;
  const auto all_axes = graph.GetAllAxis();
  if (axes.tile_outer_axis >= 0L && static_cast<size_t>(axes.tile_outer_axis) < all_axes.size()) {
    tiling.first = all_axes[static_cast<size_t>(axes.tile_outer_axis)];
  }
  if (axes.tile_inner_axis >= 0L && static_cast<size_t>(axes.tile_inner_axis) < all_axes.size()) {
    tiling.second = all_axes[static_cast<size_t>(axes.tile_inner_axis)];
  }
  return true;
}

// ===== [SIMT index 闭包预计算] =====
// 预计算可行性判定与发射计划构建。判定为纯图结构推导，调度期（tmp 尺寸规划，
// IndirectLoadAscIrCodegenImplV2::CalcTmpBufSize）与 codegen 期（pre-pass 发射）共
// 用同一位点，避免两处判定位漂移导致 scratch 缺口或白分配。
namespace {
// 值域区间：双精度端点 + 未知标记。无穷端点仅可能来自 Ln(0) 类退化输入（引用
// int64 语义在该路径同样产生整型极值哨兵，最终由 Select 语义丢弃——与逐元素
// 路径同一契约），有限端点必须落入 int32 才能写入索引表。
struct PrepassRange {
  double lo = 0.0;
  double hi = 0.0;
  bool unknown = false;
  bool has_inf = false;
};

PrepassRange MakeScalarRange(double value) {
  return {value, value, false, false};
}

// int32 索引表值域的校验端点（double 承载，按 fp32 槽重放约束取值）：下界 -2^31
// （INT32_MIN，fp32 可精确表示）；上界 2^31-128 是不超过 INT32_MAX 的最大可表示
// fp32——fp32 在 [2^30, 2^31) 的尾数粒度为 128，更大的值会舍入到 2^31 后溢出。
constexpr double kPrepassInt32DomainLo = -2147483648.0;
constexpr double kPrepassInt32DomainHi = 2147483520.0;
// fp32 逐位精确整数界限：|v| ≤ 2^24 时整数在 24 位尾数（含隐含位）下精确。
constexpr double kPrepassFp32ExactIntLimit = 16777216.0;

// 标量字面量解析为 double：要求整串消费（与 att 侧 stod 判定同模式）；不可解析
// 或超出 double 表示域时按数值不可用处理，由调用方按各自口径回退。
bool ParsePrepassScalarDouble(const std::string &text, double &value) {
  try {
    size_t parsed = 0UL;
    value = std::stod(text, &parsed);
    return parsed == text.size();
  } catch (...) {
    return false;
  }
}

bool RangeFitsInt32(const PrepassRange &range) {
  return !range.unknown && range.lo >= kPrepassInt32DomainLo && range.hi <= kPrepassInt32DomainHi;
}

// int 值物化为 fp32 的精确性检查点：int64 算术在 fp32 槽内重放必须逐位可表示。
bool RangeIsExactFp32(const PrepassRange &range) {
  return !range.unknown && !range.has_inf && range.lo >= -kPrepassFp32ExactIntLimit &&
         range.hi <= kPrepassFp32ExactIntLimit;
}

PrepassRange RangeBinary(const PrepassRange &lhs, const PrepassRange &rhs, bool is_mul) {
  if (lhs.unknown || rhs.unknown) {
    return {0.0, 0.0, true, false};
  }
  if (is_mul) {
    const double products[4] = {lhs.lo * rhs.lo, lhs.lo * rhs.hi, lhs.hi * rhs.lo, lhs.hi * rhs.hi};
    return {*std::min_element(products, products + 4), *std::max_element(products, products + 4), false,
            lhs.has_inf || rhs.has_inf};
  }
  return {lhs.lo + rhs.lo, lhs.hi + rhs.hi, false, lhs.has_inf || rhs.has_inf};
}

bool IsPrepassFloatDtype(af::DataType dtype) {
  return dtype == af::DT_FLOAT;
}

bool IsPrepassIntDtype(af::DataType dtype) {
  return dtype == af::DT_BOOL || dtype == af::DT_INT8 || dtype == af::DT_INT16 || dtype == af::DT_INT32 ||
         dtype == af::DT_INT64 || dtype == af::DT_UINT8 || dtype == af::DT_UINT16 || dtype == af::DT_UINT32 ||
         dtype == af::DT_UINT64;
}

// 预计算 scratch 槽位需求上限：4B 槽（fp32 值、int32 ramp、截断往返、Where 标量
// 分支物化均计入峰值）与 uint8 比较 mask 槽。超限形态回退逐元素路径。
constexpr size_t kPrepassMaxFourByteSlots = 6UL;
constexpr size_t kPrepassMaxMaskSlots = 2UL;
constexpr size_t kPrepassInvalidSlot = static_cast<size_t>(-1);

// 沿透传/同域 Cast 回溯 Where 掩码的比较来源；非比较来源不可作掩码。
size_t ResolvePrepassMaskOrigin(const std::vector<SimtIndexPrepassNodePlan> &nodes, size_t node_index) {
  size_t cursor = node_index;
  for (size_t hop = 0UL; hop < nodes.size() && cursor < nodes.size(); ++hop) {
    const auto &node = nodes[cursor];
    if (node.kind == SimtIndexPrepassNodeKind::kOpCompare) {
      return cursor;
    }
    if ((node.kind == SimtIndexPrepassNodeKind::kPassthrough || node.kind == SimtIndexPrepassNodeKind::kCastNoop) &&
        !node.operands.empty() && node.operands.front().is_node) {
      cursor = node.operands.front().node_index;
      continue;
    }
    break;
  }
  return nodes.size();
}

bool PrepassNodeOwnsFourByteSlot(SimtIndexPrepassNodeKind kind) {
  return kind == SimtIndexPrepassNodeKind::kLeafArangeInnerRamp ||
         kind == SimtIndexPrepassNodeKind::kLeafArangeRowConstant || kind == SimtIndexPrepassNodeKind::kOpBinary ||
         kind == SimtIndexPrepassNodeKind::kOpUnary || kind == SimtIndexPrepassNodeKind::kOpWhere ||
         kind == SimtIndexPrepassNodeKind::kCastTruncToInt;
}
}  // namespace

af::Status BuildSimtIndexPrepassPlan(const af::AscNode &indirect_load, SimtIndexPrepassPlan &plan) {
  plan = SimtIndexPrepassPlan{};
  // 按节点引用归位 owner 图内的 AscNodePtr（锚点遍历与闭包收集基于指针接口）。
  const auto owner_graph = indirect_load.GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_graph, "IndirectLoad node[%s] has no owner graph.", indirect_load.GetNamePtr());
  af::AscNodePtr indirect_load_ptr;
  for (const auto &candidate : owner_graph->GetAllNodes()) {
    const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(candidate);
    if (asc_node != nullptr && asc_node.get() == std::addressof(indirect_load)) {
      indirect_load_ptr = asc_node;
      break;
    }
  }
  GE_ASSERT_NOTNULL(indirect_load_ptr, "IndirectLoad node[%s] is absent from its owner graph.",
                    indirect_load.GetNamePtr());
  if (!af::ops::IsOps<af::ascir_op::IndirectLoad>(indirect_load_ptr)) {
    return af::SUCCESS;
  }
  const auto il_inputs = indirect_load_ptr->inputs();
  if (il_inputs.size() != 2UL || il_inputs[kInputTensorIndex] == nullptr) {
    return af::SUCCESS;
  }
  // 索引表复用 value tensor 存储（int32 视图）：值 dtype 小于 4B 时表宽超出存储。
  if (af::GetSizeByDataType(il_inputs[kInputTensorIndex]->attr.dtype) < 4) {
    return af::SUCCESS;
  }
  TemplateLogicalView view;
  GE_ASSERT_SUCCESS(GetTemplateLogicalView(indirect_load_ptr, view));
  if (view.output.sizes.empty() || view.output.strides.empty() || view.output.axis_ids.empty() ||
      view.output.sizes.size() != view.output.strides.size() ||
      view.output.sizes.size() != view.output.axis_ids.size()) {
    return af::SUCCESS;
  }
  // 尾轴尺寸需编译期可知（Arange 值域与行常量坐标推导依赖常量边界）。
  int64_t inner_const = 0L;
  if (!view.output.sizes.back().GetConstValue(inner_const) || inner_const <= 0L) {
    return af::SUCCESS;
  }
  const af::AscNodePtr index_root = GetInputProducer(indirect_load_ptr, kIndexTensorIndex);
  if (index_root == nullptr) {
    return af::SUCCESS;
  }
  NodeSet index_set;
  GE_ASSERT_SUCCESS(CollectSimtLoweringBackwardNodes(index_root, indirect_load_ptr, index_set));
  NodePath graph_nodes;
  GE_ASSERT_SUCCESS(GetStableGraphNodes(indirect_load_ptr, graph_nodes));
  std::vector<af::AscNodePtr> chain;
  for (const af::AscNodePtr &node : graph_nodes) {
    if (node != nullptr && index_set.count(node.get()) != 0UL) {
      chain.emplace_back(node);
    }
  }
  if (chain.empty()) {
    return af::SUCCESS;
  }

  auto reject = [&plan](const char *reason, const af::AscNodePtr &node) {
    GELOGI("[IndirectLoad] SIMT index prepass is ineligible (%s), node[%s, %s].", reason,
           node == nullptr ? "<null>" : node->GetTypePtr(), node == nullptr ? "<null>" : node->GetNamePtr());
    plan = SimtIndexPrepassPlan{};
    return af::SUCCESS;
  };

  plan.nodes.resize(chain.size());
  std::vector<PrepassRange> ranges(chain.size());
  // 死亡期下界为自身：值至少存活到自身节点完成；被消费时用 max 抬升。若初始化为
  // chain.size()，max 更新永远无法下调，所有槽将被视为活到链尾（峰值虚高）。
  std::vector<size_t> last_consumer(chain.size());
  for (size_t i = 0UL; i < chain.size(); ++i) {
    last_consumer[i] = i;
  }
  // 操作数解析按生产者节点指针而非 tensor_id：调度期图的 tensor_id 尚未赋值（全部
  // 解析会命中同一默认值），而 SIMT 元数据收集同样基于节点可达性，指针语义与其
  // 一致；链外单输入视图节点（折叠 broadcast 中继）沿输入上溯到链内等价值。
  std::map<const af::AscNode *, size_t> producer_index;
  for (size_t i = 0UL; i < chain.size(); ++i) {
    producer_index.emplace(chain[i].get(), i);
  }
  auto is_view_relay = [](const af::AscNodePtr &n) {
    return n != nullptr && n->inputs.Size() == 1UL &&
           (af::ops::IsOps<af::ascir_op::Store>(n) || af::ops::IsOps<af::ascir_op::Transpose>(n) ||
            af::ops::IsOps<af::ascir_op::Broadcast>(n));
  };
  // 解析 node 的第 input_pos 个输入：返回 0=链内节点 / 1=链外常量标量 / -1=不可解。
  auto resolve_input = [&producer_index, &is_view_relay](const af::AscNodePtr &node, size_t input_pos,
                                                         SimtIndexPrepassOperand &operand) -> int {
    af::AscNodePtr cur = GetInputProducer(node, input_pos);
    for (size_t hops = 0UL; cur != nullptr && hops < 8UL; ++hops) {
      const auto found = producer_index.find(cur.get());
      if (found != producer_index.end()) {
        operand = SimtIndexPrepassOperand{true, found->second, ""};
        return 0;
      }
      if (af::ops::IsOps<af::ascir_op::Scalar>(cur)) {
        std::string value;
        std::string dtype_name;
        if (cur->attr.ir_attr == nullptr || cur->outputs().empty() ||
            cur->attr.ir_attr->GetAttrValue("value", value) != ge::GRAPH_SUCCESS ||
            ascgen_utils::DtypeName(cur->outputs()[0]->attr.dtype, dtype_name) != af::SUCCESS) {
          return -1;
        }
        std::string processed;
        if (ascgen_utils::ScalarValuePreProcess(value, dtype_name, processed) != af::SUCCESS) {
          return -1;
        }
        operand = SimtIndexPrepassOperand{false, 0UL, processed};
        return 1;
      }
      if (!is_view_relay(cur)) {
        return -1;
      }
      cur = GetInputProducer(cur, 0UL);
    }
    return -1;
  };
  for (size_t i = 0UL; i < chain.size(); ++i) {
    const af::AscNodePtr node = chain[i];
    auto &node_plan = plan.nodes[i];
    if (af::ops::IsOps<af::ascir_op::Store>(node) || af::ops::IsOps<af::ascir_op::Transpose>(node) ||
        af::ops::IsOps<af::ascir_op::Broadcast>(node)) {
      // Broadcast 为纯视图复制（零步长轴扩展），逐元素值与输入一致：SIMT 标量发射
      // 同样直接透传输入表达式，此处按透传处理保持两路径一致。
      if (node->inputs.Size() != 1UL || node->inputs().empty()) {
        return reject("passthrough arity", node);
      }
      SimtIndexPrepassOperand relay;
      if (resolve_input(node, 0UL, relay) != 0) {
        return reject("passthrough input is external", node);
      }
      node_plan.kind = SimtIndexPrepassNodeKind::kPassthrough;
      node_plan.operands.emplace_back(relay);
      node_plan.slot = plan.nodes[relay.node_index].slot;
      ranges[i] = ranges[relay.node_index];
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Scalar>(node)) {
      std::string value;
      if (node->attr.ir_attr == nullptr || node->outputs().empty() ||
          node->attr.ir_attr->GetAttrValue("value", value) != ge::GRAPH_SUCCESS) {
        return reject("scalar value attr", node);
      }
      std::string dtype_name;
      GE_ASSERT_SUCCESS(ascgen_utils::DtypeName(node->outputs()[0]->attr.dtype, dtype_name));
      std::string processed;
      GE_ASSERT_SUCCESS(ascgen_utils::ScalarValuePreProcess(value, dtype_name, processed));
      double numeric = 0.0;
      if (!ParsePrepassScalarDouble(processed, numeric)) {
        return reject("scalar value is not numeric", node);
      }
      if (!IsPrepassIntDtype(node->outputs()[0]->attr.dtype) && !IsPrepassFloatDtype(node->outputs()[0]->attr.dtype)) {
        return reject("scalar dtype is not prepass-representable", node);
      }
      node_plan.kind = SimtIndexPrepassNodeKind::kLeafScalar;
      node_plan.operands.emplace_back(SimtIndexPrepassOperand{false, 0UL, processed});
      ranges[i] = MakeScalarRange(numeric);
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::ScalarData>(node) || IsSimtDirectGmBoundary(node)) {
      // 运行期标量与 GM 装载：index 闭包不再是输出坐标的纯函数。
      return reject("index chain is data dependent", node);
    }
    if (af::ops::IsOps<af::ascir_op::Arange>(node)) {
      const auto &out_attr = node->outputs()[0]->attr;
      if (out_attr.axis.size() != out_attr.strides.size() || out_attr.strides.empty()) {
        return reject("arange view metadata", node);
      }
      size_t varying_pos = out_attr.strides.size();
      for (size_t pos = 0UL; pos < out_attr.strides.size(); ++pos) {
        if (af::SymbolicUtils::StaticCheckNe(out_attr.strides[pos], af::sym::kSymbolZero) == af::TriBool::kTrue) {
          varying_pos = pos;
          break;
        }
      }
      if (varying_pos == out_attr.strides.size()) {
        return reject("arange has no varying axis", node);
      }
      const auto axis_iter =
          std::find(view.output.axis_ids.begin(), view.output.axis_ids.end(), out_attr.axis[varying_pos]);
      if (axis_iter == view.output.axis_ids.end()) {
        return reject("arange varying axis is absent from output view", node);
      }
      const size_t logical_pos = static_cast<size_t>(std::distance(view.output.axis_ids.begin(), axis_iter));
      af::Expression base = af::ops::Zero;
      af::Expression step = af::ops::One;
      int64_t base_const = 0L;
      int64_t step_const = 1L;
      int64_t size_const = 0L;
      if (node->attr.ir_attr == nullptr || node->attr.ir_attr->GetAttrValue("base", base) != ge::GRAPH_SUCCESS ||
          node->attr.ir_attr->GetAttrValue("step", step) != ge::GRAPH_SUCCESS || !base.GetConstValue(base_const) ||
          !step.GetConstValue(step_const) || !view.output.sizes[logical_pos].GetConstValue(size_const) ||
          size_const <= 0L) {
        return reject("arange base/step/size is not compile-time", node);
      }
      node_plan.arange.view_stride = view.output.strides[logical_pos];
      node_plan.arange.view_size = view.output.sizes[logical_pos];
      node_plan.arange.base = base;
      node_plan.arange.step = step;
      const bool unit_stride =
          af::SymbolicUtils::StaticCheckEq(view.output.strides[logical_pos], af::sym::kSymbolOne) == af::TriBool::kTrue;
      if (unit_stride && size_const == inner_const) {
        // 尾轴 ramp：tile 基址按整行对齐，坐标退化为列号 ramp [0, inner)。
        node_plan.kind = SimtIndexPrepassNodeKind::kLeafArangeInnerRamp;
      } else {
        // 行常量：stride 整除 inner（行对齐边界）时行内坐标恒定。
        int64_t stride_const = 0L;
        const bool stride_divides =
            view.output.strides[logical_pos].GetConstValue(stride_const) && stride_const % inner_const == 0L;
        const bool stride_equals_inner =
            af::SymbolicUtils::StaticCheckEq(view.output.strides[logical_pos], view.output.sizes.back()) ==
            af::TriBool::kTrue;
        if (!stride_divides && !stride_equals_inner) {
          return reject("arange leaf shape is neither inner ramp nor row constant", node);
        }
        node_plan.kind = SimtIndexPrepassNodeKind::kLeafArangeRowConstant;
      }
      const double lo = static_cast<double>(base_const);
      const double hi = static_cast<double>(base_const) + static_cast<double>(size_const - 1L) * step_const;
      ranges[i] = {std::min(lo, hi), std::max(lo, hi), false, false};
    } else {
      // 通用算子：解析操作数（链内节点、链内/链外常量标量）。
      std::vector<SimtIndexPrepassOperand> operands;
      bool operand_ok = true;
      for (size_t input_pos = 0UL; input_pos < node->inputs.Size(); ++input_pos) {
        SimtIndexPrepassOperand operand;
        const int resolved = resolve_input(node, input_pos, operand);
        if (resolved < 0) {
          const auto producer = GetInputProducer(node, input_pos);
          if (producer != nullptr &&
              (af::ops::IsOps<af::ascir_op::ScalarData>(producer) || IsSimtDirectGmBoundary(producer))) {
            // 运行期标量与 GM 装载：index 闭包不再是输出坐标的纯函数。
            return reject("index chain is data dependent", node);
          }
          operand_ok = false;
          break;
        }
        operands.emplace_back(operand);
      }
      if (!operand_ok) {
        return reject("operand is not chain value or constant", node);
      }
      // Where/Select 掩码语义定位：输入端口序不保证 cond 在首位，按“唯一来源为
      // 比较节点的输入”识别掩码并换至 operands[0]（其余两支保持相对顺序，与
      // [cond, 真值, 假值] 规范序一致）。
      const std::string type = node->GetType();
      if (type == "Where" || type == "Select") {
        size_t mask_pos = operands.size();
        for (size_t pos = 0UL; pos < operands.size(); ++pos) {
          if (operands[pos].is_node &&
              ResolvePrepassMaskOrigin(plan.nodes, operands[pos].node_index) < plan.nodes.size()) {
            if (mask_pos != operands.size()) {
              return reject("where has multiple compare inputs", node);
            }
            mask_pos = pos;
          }
        }
        if (mask_pos == operands.size()) {
          return reject("where mask does not originate from a compare", node);
        }
        std::swap(operands[0UL], operands[mask_pos]);
      }
      node_plan.operands = operands;
      const af::DataType out_dtype = node->outputs().empty() ? af::DT_UNDEFINED : node->outputs()[0]->attr.dtype;
      auto operand_range = [&ranges](const SimtIndexPrepassOperand &operand) -> PrepassRange {
        if (operand.is_node) {
          return ranges[operand.node_index];
        }
        double numeric = 0.0;
        if (!ParsePrepassScalarDouble(operand.scalar_value, numeric)) {
          return {0.0, 0.0, true, false};
        }
        return MakeScalarRange(numeric);
      };
      if (af::ops::IsOps<af::ascir_op::Cast>(node)) {
        if (node->inputs.Size() != 1UL || node->inputs().empty() || node->outputs().empty() ||
            !operands.front().is_node) {
          return reject("cast arity", node);
        }
        const af::DataType in_dtype = node->inputs()[0]->attr.dtype;
        const bool in_float = IsPrepassFloatDtype(in_dtype);
        const bool out_float = IsPrepassFloatDtype(out_dtype);
        if ((!in_float && !IsPrepassIntDtype(in_dtype)) || (!out_float && !IsPrepassIntDtype(out_dtype))) {
          return reject("cast dtype is not prepass-representable", node);
        }
        if (in_float && !out_float) {
          // float→int 截断（CAST_ZERO）：经 int32 槽往返两段 Cast 还原截断语义。
          node_plan.kind = SimtIndexPrepassNodeKind::kCastTruncToInt;
          ranges[i] = ranges[operands.front().node_index];
        } else {
          if (!in_float && out_float && !RangeIsExactFp32(ranges[operands.front().node_index])) {
            // int 值物化 fp32 必须逐位精确，否则预计算改变取值。
            return reject("integer value range is not fp32 exact", node);
          }
          node_plan.kind = SimtIndexPrepassNodeKind::kCastNoop;
          ranges[i] = ranges[operands.front().node_index];
          node_plan.slot = plan.nodes[operands.front().node_index].slot;
        }
        continue;
      }
      if (!IsPrepassIntDtype(out_dtype) && !IsPrepassFloatDtype(out_dtype)) {
        return reject("node dtype is not prepass representable", node);
      }
      if (af::ops::IsOps<af::ascir_op::Abs>(node) || af::ops::IsOps<af::ascir_op::Ln>(node)) {
        if (operands.size() != 1UL || !operands.front().is_node) {
          return reject("unary arity", node);
        }
        node_plan.kind = SimtIndexPrepassNodeKind::kOpUnary;
        node_plan.op_code = af::ops::IsOps<af::ascir_op::Abs>(node) ? 0UL : 1UL;
        const PrepassRange input = ranges[operands.front().node_index];
        if (node_plan.op_code == 0UL) {
          ranges[i] = {0.0, std::max(std::fabs(input.lo), std::fabs(input.hi)), input.unknown, input.has_inf};
        } else {
          if (input.unknown || input.lo < 0.0) {
            return reject("ln input range includes negatives", node);
          }
          PrepassRange result{0.0, 0.0, false, false};
          result.lo = input.lo <= 0.0 ? -std::numeric_limits<double>::infinity() : std::log(input.lo);
          result.hi = input.hi <= 0.0 ? -std::numeric_limits<double>::infinity() : std::log(input.hi);
          result.has_inf = input.lo <= 0.0 || input.has_inf;
          ranges[i] = result;
        }
      } else if (type == "Add" || type == "Sub" || type == "Mul" || type == "Minimum" || type == "Maximum" ||
                 type == "Max") {
        if (operands.size() != 2UL) {
          return reject("binary arity", node);
        }
        node_plan.kind = SimtIndexPrepassNodeKind::kOpBinary;
        node_plan.op_code = type == "Add"       ? 0UL
                            : type == "Sub"     ? 1UL
                            : type == "Mul"     ? 2UL
                            : type == "Minimum" ? 3UL
                                                : 4UL;
        if (node_plan.op_code == 1UL && !operands[0].is_node && operands[1].is_node) {
          // Sub 的被减数为标量：*s 变体无法表达（tensor − scalar），标量物化又引入
          // 额外临时槽，保守回退逐元素路径。
          return reject("sub scalar minuend is not supported", node);
        }
        const PrepassRange lhs = operand_range(operands[0]);
        const PrepassRange rhs = operand_range(operands[1]);
        if (node_plan.op_code == 2UL) {
          ranges[i] = RangeBinary(lhs, rhs, true);
        } else if (node_plan.op_code == 1UL) {
          if (lhs.unknown || rhs.unknown) {
            ranges[i] = {0.0, 0.0, true, false};
          } else {
            ranges[i] = {lhs.lo - rhs.hi, lhs.hi - rhs.lo, false, lhs.has_inf || rhs.has_inf};
          }
        } else if (node_plan.op_code == 0UL) {
          ranges[i] = RangeBinary(lhs, rhs, false);
        } else {
          ranges[i] = lhs;
          if (node_plan.op_code == 3UL) {
            ranges[i].hi = std::min(lhs.hi, rhs.hi);
          } else {
            ranges[i].lo = std::max(lhs.lo, rhs.lo);
          }
          ranges[i].unknown = lhs.unknown || rhs.unknown;
        }
      } else if (type == "Gt" || type == "Ge" || type == "Lt" || type == "Le" || type == "Eq" || type == "Ne") {
        if (operands.size() != 2UL) {
          return reject("compare arity", node);
        }
        node_plan.kind = SimtIndexPrepassNodeKind::kOpCompare;
        node_plan.op_code = type == "Gt"   ? 0UL
                            : type == "Ge" ? 1UL
                            : type == "Lt" ? 2UL
                            : type == "Le" ? 3UL
                            : type == "Eq" ? 4UL
                                           : 5UL;
        ranges[i] = {0.0, 1.0, false, false};
      } else if (type == "Where" || type == "Select") {
        if (operands.size() != 3UL || !operands[0].is_node) {
          return reject("where arity", node);
        }
        node_plan.kind = SimtIndexPrepassNodeKind::kOpWhere;
        const PrepassRange branch0 = operand_range(operands[1]);
        const PrepassRange branch1 = operand_range(operands[2]);
        ranges[i] = {std::min(branch0.lo, branch1.lo), std::max(branch0.hi, branch1.hi),
                     branch0.unknown || branch1.unknown, branch0.has_inf || branch1.has_inf};
      } else {
        return reject("node type is not prepass supported", node);
      }
    }
  }

  // ===== 阶段 B：透传归并与死亡期推导 =====
  // 透传/同域 Cast 值穿透：槽位持有者沿链归并（effective_owner），操作数死亡期按
  // 持有者统计（消费透传输出即消费底层持有者的值）。
  std::vector<size_t> effective_owner(chain.size(), 0UL);
  for (size_t i = 0UL; i < chain.size(); ++i) {
    const auto &current = plan.nodes[i];
    if ((current.kind == SimtIndexPrepassNodeKind::kPassthrough ||
         current.kind == SimtIndexPrepassNodeKind::kCastNoop) &&
        !current.operands.empty() && current.operands.front().is_node) {
      effective_owner[i] = effective_owner[current.operands.front().node_index];
    } else {
      effective_owner[i] = i;
    }
  }
  for (size_t i = 0UL; i < chain.size(); ++i) {
    for (const auto &operand : plan.nodes[i].operands) {
      if (!operand.is_node) {
        continue;
      }
      const size_t owner = effective_owner[operand.node_index];
      last_consumer[owner] = std::max(last_consumer[owner], i);
    }
  }
  // 操作数预解析（发射语义）：沿 effective_owner 归并到值持有者——持有者是标量叶
  // 则直接内联字面量（透传 broadcast 包裹的常量在此摊平），否则改指槽持有者节
  // 点。发射端从此只见到“有效槽读取”或“字面量”两种操作数，无需再理解透传。
  for (size_t i = 0UL; i < chain.size(); ++i) {
    for (auto &operand : plan.nodes[i].operands) {
      if (!operand.is_node) {
        continue;
      }
      const size_t owner = effective_owner[operand.node_index];
      if (plan.nodes[owner].kind == SimtIndexPrepassNodeKind::kLeafScalar) {
        operand.is_node = false;
        operand.node_index = 0UL;
        operand.scalar_value = plan.nodes[owner].operands.front().scalar_value;
      } else {
        operand.node_index = owner;
      }
    }
  }

  // ===== 阶段 C：槽位分配（拓扑序单遍） =====
  // 死亡槽（持有者 last_consumer < 当前节点）先释放；节点内临时槽（int32 ramp /
  // 截断往返 / Where 标量分支物化）获取即释放（记录保留供发射期复用）；输出槽优
  // 先原地复用死亡操作数槽。峰值 = 任意时刻占用槽数的最大值。
  std::vector<size_t> free_slots;
  for (size_t slot = kPrepassMaxFourByteSlots; slot > 0UL; --slot) {
    free_slots.push_back(slot - 1UL);
  }
  std::vector<size_t> free_mask_slots;
  for (size_t slot = kPrepassMaxMaskSlots; slot > 0UL; --slot) {
    free_mask_slots.push_back(slot - 1UL);
  }
  size_t peak_slots = 0UL;
  size_t peak_masks = 0UL;
  // slot_holder[s] = 当前占用槽 s 的链节点：原地复用只转移持有关系，不回写旧持有
  // 者的 slot 字段（发射端仍按旧持有者的 slot 读取操作数值，复用节点在同槽先读后
  // 写）；释放仅当“当前持有者”死亡，避免重复释放。
  std::vector<size_t> slot_holder(kPrepassMaxFourByteSlots, chain.size());
  std::vector<bool> mask_owned(kPrepassMaxMaskSlots, false);
  for (size_t i = 0UL; i < chain.size(); ++i) {
    auto &node_plan = plan.nodes[i];
    for (size_t owner = 0UL; owner < i; ++owner) {
      if (effective_owner[owner] != owner || last_consumer[owner] >= i) {
        continue;
      }
      const auto &owner_plan = plan.nodes[owner];
      if (PrepassNodeOwnsFourByteSlot(owner_plan.kind) && owner_plan.slot != kPrepassInvalidSlot &&
          slot_holder[owner_plan.slot] == owner) {
        slot_holder[owner_plan.slot] = chain.size();
        free_slots.push_back(owner_plan.slot);
      } else if (owner_plan.kind == SimtIndexPrepassNodeKind::kOpCompare && owner_plan.slot != kPrepassInvalidSlot &&
                 mask_owned[owner_plan.slot]) {
        mask_owned[owner_plan.slot] = false;
        free_mask_slots.push_back(owner_plan.slot);
      }
    }
    size_t temp_count = 0UL;
    if (node_plan.kind == SimtIndexPrepassNodeKind::kLeafArangeInnerRamp ||
        node_plan.kind == SimtIndexPrepassNodeKind::kCastTruncToInt) {
      temp_count = 1UL;
    } else if (node_plan.kind == SimtIndexPrepassNodeKind::kOpWhere) {
      for (size_t branch_pos = 1UL; branch_pos < node_plan.operands.size(); ++branch_pos) {
        if (!node_plan.operands[branch_pos].is_node) {
          ++temp_count;
        }
      }
    }
    for (size_t temp = 0UL; temp < temp_count; ++temp) {
      if (free_slots.empty()) {
        return reject("four byte slot demand exceeds limit", chain[i]);
      }
      node_plan.temp_slots.push_back(free_slots.back());
      free_slots.pop_back();
      peak_slots = std::max(peak_slots, kPrepassMaxFourByteSlots - free_slots.size());
    }
    if (node_plan.kind == SimtIndexPrepassNodeKind::kOpCompare) {
      if (free_mask_slots.empty()) {
        return reject("mask slot demand exceeds limit", chain[i]);
      }
      node_plan.slot = free_mask_slots.back();
      free_mask_slots.pop_back();
      mask_owned[node_plan.slot] = true;
      peak_masks = std::max(peak_masks, kPrepassMaxMaskSlots - free_mask_slots.size());
    } else if (PrepassNodeOwnsFourByteSlot(node_plan.kind)) {
      size_t dying_input_slot = kPrepassInvalidSlot;
      for (const auto &operand : node_plan.operands) {
        if (!operand.is_node) {
          continue;
        }
        const size_t owner = effective_owner[operand.node_index];
        if (last_consumer[owner] == i && PrepassNodeOwnsFourByteSlot(plan.nodes[owner].kind) &&
            plan.nodes[owner].slot != kPrepassInvalidSlot) {
          dying_input_slot = plan.nodes[owner].slot;
          break;
        }
      }
      if (dying_input_slot != kPrepassInvalidSlot) {
        // 原地复用：持有关系转移给本节点；旧持有者的 slot 字段保留（发射端读取操
        // 作数仍指向该槽，本节点发射在同槽先读后写）。
        node_plan.slot = dying_input_slot;
        slot_holder[dying_input_slot] = i;
      } else {
        if (free_slots.empty()) {
          return reject("four byte slot demand exceeds limit", chain[i]);
        }
        node_plan.slot = free_slots.back();
        free_slots.pop_back();
        slot_holder[node_plan.slot] = i;
        peak_slots = std::max(peak_slots, kPrepassMaxFourByteSlots - free_slots.size());
      }
    }
    for (size_t temp : node_plan.temp_slots) {
      free_slots.push_back(temp);  // 临时槽归还（temp_slots 记录保留供发射期使用）。
    }
  }

  // 比较结果只允许作为 Where/Select 掩码消费（掩码是 uint8，不能进入算术域）。
  // 掩码经语义定位后位于 operands[0]，此处按操作数而非输入端口判断。
  for (size_t i = 0UL; i < chain.size(); ++i) {
    const auto &node_plan = plan.nodes[i];
    for (size_t pos = 0UL; pos < node_plan.operands.size(); ++pos) {
      if (!node_plan.operands[pos].is_node) {
        continue;
      }
      if (pos == 0UL && node_plan.kind == SimtIndexPrepassNodeKind::kOpWhere) {
        continue;
      }
      if (ResolvePrepassMaskOrigin(plan.nodes, node_plan.operands[pos].node_index) < plan.nodes.size()) {
        return reject("compare result is consumed outside a where mask", chain[i]);
      }
    }
  }
  // ===== 阶段 E：结果解析与终局校验 =====
  // 结果节点（index 输入的透传归并终点）的区间必须落入 int32 索引表。
  SimtIndexPrepassOperand index_operand;
  if (resolve_input(indirect_load_ptr, kIndexTensorIndex, index_operand) != 0) {
    return reject("index result is not produced inside the chain", indirect_load_ptr);
  }
  const size_t result_index = effective_owner[index_operand.node_index];
  if (!PrepassNodeOwnsFourByteSlot(plan.nodes[result_index].kind) ||
      plan.nodes[result_index].slot == kPrepassInvalidSlot) {
    return reject("index result has no prepass slot", chain[result_index]);
  }
  // Ln(0) 等哨兵 lane 会把区间端点推到 ±inf：这些 lane 的取值在参考路径同样铸成
  // 未定义 int64 索引（图契约默认不出现，或被 Where 掩码丢弃），按“无效应 lane”
  // 剪除无穷端点后仅校验有限区间。
  PrepassRange finite_range = ranges[result_index];
  if (std::isinf(finite_range.lo) && finite_range.lo < 0.0) {
    finite_range.lo = kPrepassInt32DomainLo;
  }
  if (std::isinf(finite_range.hi) && finite_range.hi > 0.0) {
    finite_range.hi = kPrepassInt32DomainHi;
  }
  finite_range.has_inf = false;
  if (!RangeFitsInt32(finite_range)) {
    return reject("index result range does not fit int32", chain[result_index]);
  }
  plan.result_slot = plan.nodes[result_index].slot;
  plan.four_byte_slot_count = peak_slots;
  plan.mask_slot_count = peak_masks;
  plan.inner_size = view.output.sizes.back();
  plan.eligible = true;
  GELOGI("[IndirectLoad] SIMT index prepass is eligible for node[%s]: chain[%zu], fp32 slots[%zu], masks[%zu].",
         indirect_load_ptr->GetNamePtr(), chain.size(), plan.four_byte_slot_count, plan.mask_slot_count);
  return af::SUCCESS;
}

// [归并链 DAG 宽度] 链求值任意瞬间一个线程必须同时持有的链内新产生临时数（forward
// 节点的输出值）。硬约束：不含成员 value（已在峰值模型 3N 常驻项内，重复计入会
// 双重计算，链形会误得 W=N）；不用最长路径当宽度（那是延迟，链形最长路径=N 而 W=1）；
// 位置序不信任图插入序（GetAllNodes 无拓扑保证——消费者先于生产者插入会使事件错位、
// 宽度被低估，恰为 spill 风险方向），改对前向闭包子图做 Kahn 拓扑排序，就绪集按
// GetAllNodes 序取最小（确定性，宽度可复现）。生命周期 = 节点算出至其最后一个前向
// 闭包内消费者，消费即释放；域外消费者（Store/Reduce/终端）不缩短生命周期（活到
// 链尾）；同一位置先释放后生产（事件净和体现）。事件按输出数计（每个输出张量一个
// 活跃值——上界语义；forward 闭包为 elementwise 单输出，计数与单值一致）。
uint64_t ComputeMergeChainWidth(const af::AscGraph &graph, const std::vector<af::AscNodePtr> &forward_nodes,
                                const std::vector<af::AscNodePtr> &members) {
  std::unordered_set<const af::AscNode *> member_set;
  for (const af::AscNodePtr &member : members) {
    member_set.emplace(member.get());
  }
  std::unordered_set<const af::AscNode *> forward_set;
  for (const af::AscNodePtr &node : forward_nodes) {
    forward_set.emplace(node.get());
  }
  if (forward_set.empty()) {
    return 0UL;
  }
  // 图内稳定序（仅作 Kahn 就绪集的确定性 tie-break，不承担拓扑保证）。
  std::unordered_map<const af::AscNode *, size_t> graph_order;
  size_t order_index = 0UL;
  for (const auto &graph_node : graph.GetAllNodes()) {
    if (graph_node != nullptr) {
      graph_order.emplace(graph_node.get(), order_index++);
    }
  }
  const auto order_of = [&graph_order](const af::AscNode *node) {
    const auto iter = graph_order.find(node);
    return iter != graph_order.end() ? iter->second : SIZE_MAX;
  };
  // 前向内部邻接与入度（成员/域外输入为边界源，不计入度）。
  std::unordered_map<const af::AscNode *, std::vector<const af::AscNode *>> consumers;
  std::unordered_map<const af::AscNode *, size_t> in_degree;
  for (const af::AscNodePtr &node : forward_nodes) {
    in_degree.emplace(node.get(), 0UL);
  }
  for (const af::AscNodePtr &node : forward_nodes) {
    for (const auto &out_node : node->GetOutDataNodes()) {
      const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
      if (consumer == nullptr || forward_set.count(consumer.get()) == 0UL) {
        continue;
      }
      consumers[node.get()].emplace_back(consumer.get());
      ++in_degree[consumer.get()];
    }
  }
  // Kahn：就绪集按 (graph_order, 节点指针) 有序，弹出最小——拓扑序确定可复现。
  std::set<std::pair<size_t, const af::AscNode *>> ready;
  for (const af::AscNodePtr &node : forward_nodes) {
    if (in_degree[node.get()] == 0UL) {
      ready.emplace(order_of(node.get()), node.get());
    }
  }
  std::vector<af::AscNode *> ordered;
  ordered.reserve(forward_nodes.size());
  std::unordered_map<const af::AscNode *, size_t> pos;
  while (!ready.empty()) {
    af::AscNode *current = const_cast<af::AscNode *>(ready.begin()->second);
    ready.erase(ready.begin());
    pos.emplace(current, ordered.size());
    ordered.emplace_back(current);
    const auto consumer_iter = consumers.find(current);
    if (consumer_iter == consumers.end()) {
      continue;
    }
    for (const af::AscNode *consumer : consumer_iter->second) {
      if (--in_degree[consumer] == 0UL) {
        ready.emplace(order_of(consumer), consumer);
      }
    }
  }
  const size_t node_count = ordered.size();
  // 前向闭包为无环子图（成员输出的前向 DAG），全部节点必被排序；防御性校验。
  if (node_count != forward_set.size()) {
    return static_cast<uint64_t>(forward_set.size());
  }
  std::vector<int64_t> events(node_count + 1U, 0);
  for (size_t index = 0UL; index < node_count; ++index) {
    af::AscNode *node = ordered[index];
    const size_t output_count = node->outputs().size();
    size_t last = node_count;  // 无前向闭包内消费者：活到链尾
    bool has_forward_consumer = false;
    for (const auto &out_node : node->GetOutDataNodes()) {
      const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
      if (consumer == nullptr || member_set.count(consumer.get()) != 0UL || pos.find(consumer.get()) == pos.end()) {
        continue;
      }
      const size_t consumer_pos = pos.at(consumer.get());
      if (!has_forward_consumer) {
        last = consumer_pos;
        has_forward_consumer = true;
      } else {
        last = std::max(last, consumer_pos);
      }
    }
    events[index] += static_cast<int64_t>(output_count);
    events[last] -= static_cast<int64_t>(output_count);
  }
  int64_t live = 0;
  int64_t width = 0;
  for (size_t index = 0UL; index < node_count; ++index) {
    live += events[index];
    width = std::max(width, live);
  }
  return static_cast<uint64_t>(width);
}

// [组共享轴等价化] 覆盖检查：从 schedule.cpp 的 sched_has_all_members 抽出，调度器与
// 候选生成期共用同一判据，避免两处独立实现漂移。节点的 sched.axis 需包含 merged_axis.from
// 的全部成员轴，否则模板轴折叠（ApplySchedAxisMerge 的连续性断言）不适用于该节点。
// merged_axis_id 为 kIdNone 或 merged_axis 无 from（非合并轴）时恒真。
bool GroupAxesCoverable(af::AscGraph &graph, const af::AscNodePtr &node, ascir::AxisId merged_axis_id) {
  if (merged_axis_id == af::kIdNone) {
    return true;
  }
  const auto merged_axis = graph.FindAxis(merged_axis_id);
  if (merged_axis == nullptr || merged_axis->from.empty()) {
    return true;
  }
  for (const auto member : merged_axis->from) {
    if (std::find(node->attr.sched.axis.begin(), node->attr.sched.axis.end(), member) == node->attr.sched.axis.end()) {
      return false;
    }
  }
  return true;
}

// [组共享轴等价化] 等价判定：两个成员 IL 的输出视图在同一 dim 上的轴是否指向同一索引
// 空间（可归一）。判据：视图位置相同 + 轴 size 符号相等 + 视图 repeats/strides 相等。
// 被改写节点（IL）的输出是新分配 buffer，替换轴不改变地址，天然满足安全前提。
// [组共享轴等价化] 表达式等价判定：先 StaticCheckEq（同符号/同值/静态可判不等），kUnknown
// 时退化为序列化串比较。机制澄清：CreateSizeVar(name) 每次调用都新建 SizeVar 对象（不做
// 按名复用）；同名恒等由符号引擎保证——StaticCheckEq 经 Eq(a.Simplify(), b.Simplify())
// 按符号名判等，同名即 kTrue，不会进入串比较分支。串比较覆盖的是"静态不可判但序列化结构
// 相同"的表达式（不同对象构成的等价运算树）；两个真正不同维度的符号名不同 → 静态判不等
// 或串不同 → 拒绝。前提"同一图内同名符号同值"是前端建轴约定，无代码级校验——若未来前端
// 允许同名不同值，此处需改为比较 SizeVar 绑定而非串。静态可判不等（kFalse）在串比较之前
// 短路——值确实不同的不会因串相似误判。
bool AreExpressionsEquivalent(const af::Expression &a, const af::Expression &b) {
  const af::TriBool check = af::SymbolicUtils::StaticCheckEq(a, b);
  if (check == af::TriBool::kTrue) {
    return true;
  }
  if (check == af::TriBool::kFalse) {
    return false;
  }
  const auto a_str = a.Str();
  const auto b_str = b.Str();
  return a_str != nullptr && b_str != nullptr && std::string(a_str.get()) == std::string(b_str.get());
}

bool AreAxesEquivalentInView(af::AscGraph &graph, const af::AscNodePtr &a, ascir::AxisId axis_a,
                             const af::AscNodePtr &b, ascir::AxisId axis_b) {
  if (a == nullptr || b == nullptr || a->outputs().empty() || b->outputs().empty()) {
    return false;
  }
  const auto &a_attr = a->outputs()[0]->attr;
  const auto &b_attr = b->outputs()[0]->attr;
  const auto a_iter = std::find(a_attr.axis.begin(), a_attr.axis.end(), axis_a);
  const auto b_iter = std::find(b_attr.axis.begin(), b_attr.axis.end(), axis_b);
  if (a_iter == a_attr.axis.end() || b_iter == b_attr.axis.end()) {
    return false;
  }
  const auto a_pos = static_cast<size_t>(std::distance(a_attr.axis.begin(), a_iter));
  const auto b_pos = static_cast<size_t>(std::distance(b_attr.axis.begin(), b_iter));
  if (a_pos != b_pos) {
    return false;
  }
  if (a_pos >= a_attr.repeats.size() || a_pos >= a_attr.strides.size() || b_pos >= b_attr.repeats.size() ||
      b_pos >= b_attr.strides.size()) {
    return false;
  }
  const auto *a_axis = graph.FindAxis(axis_a);
  const auto *b_axis = graph.FindAxis(axis_b);
  if (a_axis == nullptr || b_axis == nullptr) {
    return false;
  }
  if (!AreExpressionsEquivalent(a_axis->size, b_axis->size)) {
    return false;
  }
  if (!AreExpressionsEquivalent(a_attr.repeats[a_pos], b_attr.repeats[b_pos])) {
    return false;
  }
  if (!AreExpressionsEquivalent(a_attr.strides[a_pos], b_attr.strides[b_pos])) {
    return false;
  }
  return true;
}

// [组共享轴等价化] 分核/分 tile 类型轴判定：携带切分语义，不可与普通轴互相归一。按
// 轴类型判定——split_pair_other_id 的创建默认值为 0 而非 kIdNone，普通轴同样携带
// 非 kIdNone 值，不能作为 split 轴判据（会把全部普通维误判成 split 轴而恒跳过）。
bool IsSplitTypeAxis(const af::Axis &axis) {
  return axis.type == af::Axis::kAxisTypeTileOuter || axis.type == af::Axis::kAxisTypeTileInner ||
         axis.type == af::Axis::kAxisTypeBlockOuter || axis.type == af::Axis::kAxisTypeBlockInner;
}

// [组共享轴等价化] 主入口：逐 dim 分等价类，同类但 id 不同时新建组共享轴并替换。
// 失败（非等价、rank 不匹配、split 类型轴、轴缺失）时 is_legal=false，由调用方拒绝
// 候选；拒绝路径不触碰任何成员视图（原子性：等价判定与逐成员预检全部通过后才替换）。
// 仅处理输出 rank 内的原始维：primary 复合轴（from 非空）跳过——合法前端结构，由
// NormalizeSimtAxesForGroupTemplate 统一构建；成员复合轴可替换（视图寻址语义在
// repeats/strides，id 替换即归一化；成员视图需以组共享轴接入模板 from 覆盖链——成员
// 不参与模板轴构建，与 primary 是角色差异而非判据单侧）。split 类型轴（分核/分 tile）
// 双侧统一拒绝：携带切分语义，替换丢语义、跳过会把切分轴留给模板轴合并吞并。
af::Status NormalizeMemberAxes(af::AscGraph &graph, const std::vector<af::AscNodePtr> &members, bool &is_legal,
                               std::unordered_map<ascir::AxisId, ascir::AxisId> *old_to_group) {
  is_legal = true;
  if (members.size() < 2UL) {
    return af::SUCCESS;
  }
  const auto &primary_attr = members.front()->outputs()[0]->attr;
  const size_t rank = primary_attr.axis.size();
  for (size_t dim = 0UL; dim < rank; ++dim) {
    std::vector<ascir::AxisId> dim_axes(members.size(), af::kIdNone);
    for (size_t index = 0UL; index < members.size(); ++index) {
      const auto &attr = members[index]->outputs()[0]->attr;
      if (dim >= attr.axis.size()) {
        is_legal = false;
        GELOGI("[IndirectLoad] Reject: member[%s] output rank[%zu] < dim[%zu].", members[index]->GetNamePtr(),
               attr.axis.size(), dim);
        return af::SUCCESS;
      }
      dim_axes[index] = attr.axis[dim];
    }
    bool all_same = true;
    for (size_t index = 1UL; index < dim_axes.size(); ++index) {
      if (dim_axes[index] != dim_axes[0]) {
        all_same = false;
        break;
      }
    }
    if (all_same) {
      continue;
    }
    for (size_t index = 1UL; index < members.size(); ++index) {
      if (!AreAxesEquivalentInView(graph, members.front(), dim_axes[0], members[index], dim_axes[index])) {
        is_legal = false;
        const auto *pa = graph.FindAxis(dim_axes[0]);
        const auto *pb = graph.FindAxis(dim_axes[index]);
        GELOGI(
            "[IndirectLoad] Reject: dim[%zu] axis mismatch: primary axis[%ld, size=%s] vs member[%s] "
            "axis[%ld, size=%s].",
            dim, dim_axes[0], pa != nullptr ? pa->size.Str().get() : "?", members[index]->GetNamePtr(), dim_axes[index],
            pb != nullptr ? pb->size.Str().get() : "?");
        return af::SUCCESS;
      }
    }
    const auto *primary_axis = graph.FindAxis(dim_axes[0]);
    if (primary_axis == nullptr) {
      is_legal = false;
      GELOGI("[IndirectLoad] Reject: primary axis[%ld] at dim[%zu] not found.", dim_axes[0], dim);
      return af::SUCCESS;
    }
    // [split 类型轴双侧统一拒绝] 分核/分 tile 轴携带切分语义：不可替换（丢失切分语义），
    // 也不可静默跳过（会把切分轴留给模板轴合并吞并）。候选生成期轴系应为原始轴空间，
    // 出现 split 类型即为异常图态——primary 与成员同口径确定性拒绝，由其余候选/回退承接。
    if (IsSplitTypeAxis(*primary_axis)) {
      is_legal = false;
      GELOGI("[IndirectLoad] Reject: primary axis[%ld] at dim[%zu] is a split axis.", dim_axes[0], dim);
      return af::SUCCESS;
    }
    if (!primary_axis->from.empty()) {
      continue;  // 复合轴：合法前端结构，由 NormalizeSimtAxesForGroupTemplate 统一构建
    }
    // [原子性预检] 等价判定（上方）与逐成员存在性/split 类型核验全部通过后才进入替换：
    // 拒绝路径不触碰任何成员视图（候选图为独立副本，原子拒绝保证结果可复现）。
    for (size_t index = 0UL; index < members.size(); ++index) {
      const auto *member_axis = graph.FindAxis(dim_axes[index]);
      if (member_axis == nullptr) {
        is_legal = false;
        GELOGI("[IndirectLoad] Reject: member[%s] axis[%ld] at dim[%zu] not found.", members[index]->GetNamePtr(),
               dim_axes[index], dim);
        return af::SUCCESS;
      }
      if (IsSplitTypeAxis(*member_axis)) {
        is_legal = false;
        GELOGI("[IndirectLoad] Reject: member[%s] axis[%ld] at dim[%zu] is a split axis, not normalizable.",
               members[index]->GetNamePtr(), dim_axes[index], dim);
        return af::SUCCESS;
      }
    }
    const std::string group_name = members.front()->GetName() + "_group_" + std::to_string(dim);
    auto &group_axis = graph.CreateAxis(group_name, primary_axis->size);
    for (size_t index = 0UL; index < members.size(); ++index) {
      const auto *member_axis = graph.FindAxis(dim_axes[index]);
      if (member_axis == nullptr || !graph.TryApplyAxisReplace(members[index], *member_axis, group_axis)) {
        is_legal = false;
        GELOGI(
            "[IndirectLoad] Reject: axis replace failed for member[%s] at dim[%zu] "
            "(axis[%ld] not found in node view).",
            members[index]->GetNamePtr(), dim, dim_axes[index]);
        return af::SUCCESS;
      }
      if (old_to_group != nullptr) {
        (*old_to_group)[dim_axes[index]] = group_axis.id;
      }
    }
    GELOGI("[IndirectLoad] Normalized group axis[%ld, name=%s] at dim[%zu] (was %ld..%ld).", group_axis.id,
           group_name.c_str(), dim, dim_axes[0], dim_axes.back());
  }
  // [别名语义说明] ASCIR 中节点的 inputs[i].attr 是对生产者 outputs[j].attr 的引用
  // （AscTensor::attr 为非拥有引用 + AscNodeInputs::operator[] 每次重新 Init），轴替换
  // 后消费者输入视图自动同步。消费者自身的 output view 的轴系改写由后续模板轴合并
  // （调度器 ApplyIndirectNodeAxes → ApplyIndirectLoadTemplateMerge）完成，此处不做
  // input ⊆ output 前置检查——归一化时点消费者的输出视图尚未被模板轴合并改写，
  // 检查必然失败（组轴 ∈ 输入视图但 ∉ 原始输出视图）。不变量由 codegen 的
  // ValidateShapeConsistencyWithSingleOutput 在模板轴合并完成后校验。
  return af::SUCCESS;
}

af::Status PropagateGroupAxes(af::AscGraph &graph, const std::vector<af::AscNodePtr> &members,
                              const std::unordered_map<ascir::AxisId, ascir::AxisId> &old_to_group, bool &is_legal) {
  is_legal = true;
  if (old_to_group.empty() || members.empty()) {
    return af::SUCCESS;
  }
  // 成员归一化后的合法轴集合（组共享轴 + 未替换的共享轴）。
  std::unordered_set<ascir::AxisId> member_axis_ids;
  for (const af::AscNodePtr &member : members) {
    for (const auto *tensor : member->outputs()) {
      if (tensor != nullptr) {
        member_axis_ids.insert(tensor->attr.axis.begin(), tensor->attr.axis.end());
      }
    }
  }
  // 成员前向闭包（BFS：链/Store/Reduce 终端，成员为边界不重入）。
  std::vector<af::AscNodePtr> closure;
  std::unordered_set<const af::AscNode *> visited;
  for (const af::AscNodePtr &member : members) {
    (void)visited.emplace(member.get());
  }
  for (const af::AscNodePtr &member : members) {
    for (const auto &out_node : member->GetOutDataNodes()) {
      const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
      if (consumer != nullptr && visited.emplace(consumer.get()).second) {
        closure.emplace_back(consumer);
      }
    }
  }
  for (size_t cursor = 0UL; cursor < closure.size(); ++cursor) {
    for (const auto &out_node : closure[cursor]->GetOutDataNodes()) {
      const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
      if (consumer != nullptr && visited.emplace(consumer.get()).second) {
        closure.emplace_back(consumer);
      }
    }
  }
  // [输入侧闭包] 链的生产者不在前向闭包内（side 链/side load 是链的输入而非消费者），
  // 但链节点进 tiling group 后它们的旧轴 id 同样会并进 y_group——从链节点（含终端）
  // 的输入向后追溯：遇成员/数据源（Data/常量 Scalar）为边界，其余生产者（side load、
  // side 链节点）纳入同一套"映射 → 等价归并 → 广播豁免 → 真新维度拒绝"。
  const auto is_backward_boundary = [&members](const af::AscNodePtr &node) {
    if (node == nullptr || af::ops::IsOps<af::ascir_op::Data>(node) || af::ops::IsOps<af::ascir_op::Scalar>(node) ||
        af::ops::IsOps<af::ascir_op::ScalarData>(node) || af::ops::IsOps<af::ascir_op::Arange>(node)) {
      return true;
    }
    return std::any_of(members.begin(), members.end(),
                       [&node](const af::AscNodePtr &member) { return node.get() == member.get(); });
  };
  for (size_t cursor = 0UL; cursor < closure.size(); ++cursor) {
    for (const auto &in_node : closure[cursor]->GetInDataNodes()) {
      const auto producer = std::dynamic_pointer_cast<af::AscNode>(in_node);
      if (producer == nullptr || is_backward_boundary(producer)) {
        continue;
      }
      if (visited.emplace(producer.get()).second) {
        closure.emplace_back(producer);
      }
    }
  }
  // 核心闭包边界：成员前向 + 输入侧追溯到此为止——之后的节点属扩展区（见下方）。
  const size_t core_closure_size = closure.size();
  // [输入侧闭包的下游完备性] 被迁移的生产者（side 链/side load）可能同时被闭包外的
  // 节点消费：其输入视图（非拥有引用）自动跟随生产者输出视图的新轴，但其自身输出
  // 视图仍持旧 id → 同节点 input ⊄ output（ValidateInputTensorLoopAxis 失败）。从
  // 全部闭包节点再做一轮前向扩展（含 backward 节点的组外消费者，传递至终端），
  // 对扩展节点同样迁移被映射/等价的轴——其私有轴空间（非成员、非映射、非等价、
  // 非广播）不拒绝：组外流自有轴系不在本组一致性管辖内，仅保证与被迁移张量的
  // 视图衔接一致。
  for (size_t cursor = 0UL; cursor < closure.size(); ++cursor) {
    for (const auto &out_node : closure[cursor]->GetOutDataNodes()) {
      const auto consumer = std::dynamic_pointer_cast<af::AscNode>(out_node);
      if (consumer != nullptr && visited.emplace(consumer.get()).second) {
        closure.emplace_back(consumer);
      }
    }
  }
  // [计划 + 全量校验]（原子性：任一真新维度即拒绝且不改图）。核心闭包（成员前向 +
  // 输入侧追溯）执行全量规则；扩展区（输入侧节点的组外下游）仅迁移被映射/等价的轴，
  // 其私有轴空间不拒绝——组外流自有轴系不在本组一致性管辖内，仅保证与被迁移张量的
  // 视图衔接一致（input ⊆ output 不变量）。
  struct ReplacePlan {
    af::AscNodePtr node;
    ascir::AxisId from;
    ascir::AxisId to;
  };
  std::vector<ReplacePlan> plan;
  const auto &primary_attr = members.front()->outputs()[0]->attr;
  for (size_t cursor = 0UL; cursor < closure.size(); ++cursor) {
    const af::AscNodePtr &node = closure[cursor];
    const bool expansion_zone = cursor >= core_closure_size;
    for (const auto *tensor : node->outputs()) {
      if (tensor == nullptr) {
        continue;
      }
      const auto &attr = tensor->attr;
      for (size_t dim = 0UL; dim < attr.axis.size(); ++dim) {
        const ascir::AxisId axis_id = attr.axis[dim];
        const auto mapped = old_to_group.find(axis_id);
        if (mapped != old_to_group.end()) {
          plan.push_back({node, axis_id, mapped->second});
          continue;
        }
        if (member_axis_ids.count(axis_id) != 0UL) {
          continue;
        }
        // 广播轴豁免：size=1 或该维 stride=0（不参与切分与一致性检查）。
        const auto *axis = graph.FindAxis(axis_id);
        const bool size_one =
            axis != nullptr && af::SymbolicUtils::StaticCheckEq(axis->size, af::sym::kSymbolOne) == af::TriBool::kTrue;
        const bool stride_zero =
            dim < attr.strides.size() &&
            af::SymbolicUtils::StaticCheckEq(attr.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue;
        if (size_one || stride_zero) {
          continue;
        }
        // 等价轴归并：与成员同维轴同 size 且视图 repeats/strides 等价 → 替换为成员轴。
        if (dim < primary_attr.axis.size() && dim < primary_attr.repeats.size() && dim < primary_attr.strides.size() &&
            dim < attr.repeats.size() && dim < attr.strides.size()) {
          const auto *member_axis = graph.FindAxis(primary_attr.axis[dim]);
          if (axis != nullptr && member_axis != nullptr && AreExpressionsEquivalent(axis->size, member_axis->size) &&
              AreExpressionsEquivalent(attr.repeats[dim], primary_attr.repeats[dim]) &&
              AreExpressionsEquivalent(attr.strides[dim], primary_attr.strides[dim])) {
            plan.push_back({node, axis_id, primary_attr.axis[dim]});
            continue;
          }
        }
        // 扩展区私有轴：保留不迁移、不拒绝（见上方注释）。
        if (expansion_zone) {
          continue;
        }
        // 真新维度：不在映射/成员集合/广播豁免/等价归并内——拒绝候选（链上加维会改
        // 变 y_group 枚举，[k,R] 窗口失配；rank 级加维已被 BuildPostReduceLayout 的
        // rank 断言在 tiling 前拦下）。
        is_legal = false;
        GELOGI("[IndirectLoad] Reject: closure node[%s] carries true new axis[%ld] at dim[%zu].", node->GetNamePtr(),
               axis_id, dim);
        return af::SUCCESS;
      }
    }
  }
  // 统一执行：TryApplyAxisReplace 覆盖 sched.axis + 输出视图轴；vectorized_axis 另行
  // 替换（其元素是轴 id 列表，TryApplyAxisReplace 不触碰）。幂等：重复执行时旧 id 已
  // 消失，计划为空即 no-op。轴存在性在计划阶段已被创建方保证（组轴由 CreateAxis 新建、
  // 成员轴来自成员视图），此处缺轴属不可达的图状态破坏——硬断言而非拒绝，保住"失败
  // 不改图"的原子性承诺（执行中途拒绝会留下半改写图）。
  for (const ReplacePlan &entry : plan) {
    const auto *from_axis = graph.FindAxis(entry.from);
    const auto *to_axis = graph.FindAxis(entry.to);
    GE_ASSERT_TRUE(from_axis != nullptr && to_axis != nullptr, "IndirectLoad propagate axis[%ld->%ld] not found.",
                   entry.from, entry.to);
    (void)graph.TryApplyAxisReplace(entry.node, *from_axis, *to_axis);
    for (auto *tensor : entry.node->outputs()) {
      if (tensor != nullptr) {
        std::replace(tensor->attr.vectorized_axis.begin(), tensor->attr.vectorized_axis.end(), entry.from, entry.to);
      }
    }
  }
  GELOGI("[IndirectLoad] Propagated group axes to %zu closure nodes (%zu replacements).", closure.size(), plan.size());
  return af::SUCCESS;
}

}  // namespace ascgen_utils::indirect_load
