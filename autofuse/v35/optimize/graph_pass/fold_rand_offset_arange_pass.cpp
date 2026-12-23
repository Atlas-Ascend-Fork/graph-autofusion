/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fold_rand_offset_arange_pass.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "graph/symbolizer/symbolic.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "optimize/graph_pass/pass_utils.h"
#include "common/rand_offset_attrs.h"
#include "optimize/schedule_utils.h"

namespace optimize {
namespace {
using af::AscGraph;
using af::AscNode;
using af::AscNodePtr;

constexpr size_t kSeedTensorId = 0UL;
constexpr size_t kOffsetTensorId = 1UL;
constexpr size_t kRandInputNum = 2UL;

bool IsRandOrRandn(const AscNodePtr &node) {
  return node != nullptr && (af::ops::IsOps<af::ascir_op::Rand>(node) || af::ops::IsOps<af::ascir_op::Randn>(node));
}

bool IsPlainArange(const AscNodePtr &node) {
  return node != nullptr && af::ops::IsOps<af::ascir_op::Arange>(node) && node->GetAllInDataAnchorsSize() == 0U &&
         node->GetAllOutDataAnchorsSize() == 1U && node->GetInControlNodesSize() == 0U &&
         node->GetOutControlNodesSize() == 0U;
}

bool IsControlFree(const AscNodePtr &node) {
  return node->GetInControlNodesSize() == 0U && node->GetOutControlNodesSize() == 0U;
}

// 单输出、且唯一消费者是 consumer，避免删除中间节点时切断其它分支。
bool IsSoleConsumer(const AscNodePtr &node, const AscNodePtr &consumer) {
  if (node->GetAllOutDataAnchorsSize() != 1U) {
    return false;
  }
  const auto out_anchor = node->GetOutDataAnchor(0);
  if (out_anchor == nullptr) {
    return false;
  }
  const auto peers = out_anchor->GetPeerInDataAnchors();
  if (peers.size() != 1U) {
    return false;
  }
  auto iter = peers.begin();
  return iter != peers.end() && *iter != nullptr && (*iter)->GetOwnerNode() == consumer;
}

// offset 生产者树：由若干 Add 组成的二叉树，叶子是 Arange(base=0, step=c) 或其 Broadcast，
// 且每个中间节点只服务该 Rand/Randn 的 offset 输入。
struct OffsetArangeLeaf {
  AscNodePtr arange;
  af::Expression step;
  af::AscTensorAttr view;
};

struct OffsetArangeChain {
  AscNodePtr add;
  std::vector<OffsetArangeLeaf> leaves;
  std::vector<AscNodePtr> intermediate_nodes;  // 除 add 外的 Broadcast/Add，全部摘除。
};

// 只比较张量布局视图，不比较 buffer/queue 等存储属性；折叠改写只依赖视图等价。
bool IsTensorViewEqual(const af::AscTensorAttr &lhs, const af::AscTensorAttr &rhs) {
  return static_cast<ge::DataType>(lhs.dtype) == static_cast<ge::DataType>(rhs.dtype) && lhs.axis == rhs.axis &&
         PassUtils::IsExprVectorEqual(lhs.repeats, rhs.repeats) &&
         PassUtils::IsExprVectorEqual(lhs.strides, rhs.strides) && lhs.vectorized_axis == rhs.vectorized_axis &&
         PassUtils::IsExprVectorEqual(lhs.vectorized_strides, rhs.vectorized_strides);
}

bool MatchRandShape(const AscNodePtr &rand_node) {
  if (!IsRandOrRandn(rand_node) || rand_node->GetInDataNodes().size() != kRandInputNum ||
      rand_node->inputs().size() != kRandInputNum || rand_node->GetAllOutDataAnchorsSize() != 1U ||
      !IsControlFree(rand_node)) {
    return false;
  }
  const auto seed_anchor = rand_node->GetInDataAnchor(kSeedTensorId);
  const auto offset_anchor = rand_node->GetInDataAnchor(kOffsetTensorId);
  if (seed_anchor == nullptr || offset_anchor == nullptr || seed_anchor->GetPeerOutAnchor() == nullptr ||
      offset_anchor->GetPeerOutAnchor() == nullptr) {
    return false;
  }
  // Rand/Randn 的 offset 输入视图必须与生产者输出视图是同一份（否则改写会把两份布局拆散）。
  const auto &offset_input = rand_node->inputs[kOffsetTensorId].attr;
  const auto &producer_output = af::AscTensorAttr::GetTensorAttr(*offset_anchor->GetPeerOutAnchor());
  return offset_input.mem.tensor_id == producer_output.mem.tensor_id &&
         IsTensorViewEqual(offset_input, producer_output);
}

bool MatchOffsetAdd(const AscNodePtr &rand_node, AscNodePtr &add_out) {
  const auto offset_anchor = rand_node->GetInDataAnchor(kOffsetTensorId);
  const auto add = std::dynamic_pointer_cast<AscNode>(offset_anchor->GetPeerOutAnchor()->GetOwnerNode());
  if (add == nullptr || !af::ops::IsOps<af::ascir_op::Add>(add) || add->GetAllInDataAnchorsSize() != 2U ||
      add->GetAllOutDataAnchorsSize() != 1U || !IsControlFree(add) || !IsSoleConsumer(add, rand_node)) {
    return false;
  }
  add_out = add;
  return true;
}

bool ReadArangeAttrs(const AscNodePtr &arange, af::Expression &base, af::Expression &step) {
  if (arange->attr.ir_attr == nullptr) {
    return false;
  }
  return arange->attr.ir_attr->GetAttrValue("base", base) == af::GRAPH_SUCCESS &&
         arange->attr.ir_attr->GetAttrValue("step", step) == af::GRAPH_SUCCESS;
}

bool IsSymEq(const af::Expression &lhs, const af::Expression &rhs) {
  return af::SymbolicUtils::StaticCheckEq(lhs, rhs) == af::TriBool::kTrue;
}

bool MatchArangeLeaf(const AscNodePtr &producer, const AscNodePtr &consumer, OffsetArangeLeaf &leaf) {
  if (producer == nullptr || consumer == nullptr || !IsPlainArange(producer) || !IsSoleConsumer(producer, consumer)) {
    return false;
  }
  af::Expression base;
  if (!ReadArangeAttrs(producer, base, leaf.step) || !IsSymEq(base, af::sym::kSymbolZero)) {
    return false;
  }
  leaf.arange = producer;
  leaf.view = producer->outputs[0].attr;
  return true;
}

// BroadcastBackwardPass 插入的透传 Broadcast 只补齐重复轴：输出轴集合与源一致，
// 源为 repeat=1/stride=0 的广播轴允许在输出侧扩展为任意 repeat，其余轴必须保持原 repeat。
// 输出侧 strides 可能由 RecalculateStridesFromRepeats 按密集布局重算，不能作为透传判据。
bool IsBroadcastPassThroughView(const af::AscTensorAttr &src, const af::AscTensorAttr &dst) {
  if (static_cast<ge::DataType>(src.dtype) != static_cast<ge::DataType>(dst.dtype) || src.axis != dst.axis ||
      src.repeats.size() != dst.repeats.size() || src.strides.size() != dst.strides.size()) {
    return false;
  }
  for (size_t i = 0UL; i < src.repeats.size(); ++i) {
    const bool src_bcast =
        IsSymEq(src.repeats[i], af::sym::kSymbolOne) && IsSymEq(src.strides[i], af::sym::kSymbolZero);
    if (!src_bcast && !IsSymEq(src.repeats[i], dst.repeats[i])) {
      return false;
    }
  }
  return true;
}

bool CollectAddOffsetLeaves(const AscNodePtr &add, const AscNodePtr &consumer, OffsetArangeChain &chain,
                            std::vector<AscNodePtr> &intermediates);
bool CollectOffsetLeaves(const AscNodePtr &producer, const AscNodePtr &consumer, OffsetArangeChain &chain,
                         std::vector<AscNodePtr> &intermediates);

bool CollectBroadcastOffsetLeaves(const AscNodePtr &broadcast, const AscNodePtr &consumer, OffsetArangeChain &chain,
                                  std::vector<AscNodePtr> &intermediates) {
  const auto in_anchor = broadcast->GetInDataAnchor(0);
  if (broadcast->GetAllInDataAnchorsSize() != 1U || broadcast->GetAllOutDataAnchorsSize() != 1U ||
      !IsSoleConsumer(broadcast, consumer) || in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
    return false;
  }
  const auto src = std::dynamic_pointer_cast<AscNode>(in_anchor->GetPeerOutAnchor()->GetOwnerNode());
  if (src == nullptr) {
    return false;
  }
  const auto &broadcast_src_view = af::AscTensorAttr::GetTensorAttr(*in_anchor->GetPeerOutAnchor());
  if (!IsTensorViewEqual(broadcast->inputs[0].attr, broadcast_src_view)) {
    return false;
  }
  // BroadcastBackwardPass 会在中间 Add 的输出上插入 Broadcast（仅补重复轴），
  // 它不改变已求和的线性索引取值，作为透传节点记录后继续向下匹配。
  if (!IsBroadcastPassThroughView(src->outputs[0].attr, broadcast->outputs[0].attr)) {
    return false;
  }
  intermediates.push_back(broadcast);
  return CollectOffsetLeaves(src, broadcast, chain, intermediates);
}

bool CollectAddInputLeaves(const AscNodePtr &add, const size_t input, OffsetArangeChain &chain,
                           std::vector<AscNodePtr> &intermediates) {
  const auto anchor = add->GetInDataAnchor(static_cast<int32_t>(input));
  if (anchor == nullptr || anchor->GetPeerOutAnchor() == nullptr) {
    return false;
  }
  const auto &input_view = add->inputs[input].attr;
  const auto &src_view = af::AscTensorAttr::GetTensorAttr(*anchor->GetPeerOutAnchor());
  if (!IsTensorViewEqual(input_view, src_view)) {
    return false;
  }
  const auto input_node = std::dynamic_pointer_cast<AscNode>(anchor->GetPeerOutAnchor()->GetOwnerNode());
  return CollectOffsetLeaves(input_node, add, chain, intermediates);
}

bool CollectAddOffsetLeaves(const AscNodePtr &add, const AscNodePtr &consumer, OffsetArangeChain &chain,
                            std::vector<AscNodePtr> &intermediates) {
  if (add->GetAllInDataAnchorsSize() != 2U || add->GetAllOutDataAnchorsSize() != 1U || !IsSoleConsumer(add, consumer)) {
    return false;
  }
  if (add != chain.add) {
    intermediates.push_back(add);
  }
  for (size_t input = 0UL; input < 2UL; ++input) {
    if (!CollectAddInputLeaves(add, input, chain, intermediates)) {
      return false;
    }
  }
  return true;
}

bool CollectOffsetLeaves(const AscNodePtr &producer, const AscNodePtr &consumer, OffsetArangeChain &chain,
                         std::vector<AscNodePtr> &intermediates) {
  if (producer == nullptr || !IsControlFree(producer)) {
    return false;
  }
  if (af::ops::IsOps<af::ascir_op::Add>(producer)) {
    return CollectAddOffsetLeaves(producer, consumer, chain, intermediates);
  }
  if (af::ops::IsOps<af::ascir_op::Broadcast>(producer)) {
    return CollectBroadcastOffsetLeaves(producer, consumer, chain, intermediates);
  }
  OffsetArangeLeaf leaf;
  if (!MatchArangeLeaf(producer, consumer, leaf)) {
    return false;
  }
  chain.leaves.push_back(leaf);
  return true;
}

bool MatchOffsetChain(const AscNodePtr &rand_node, OffsetArangeChain &chain) {
  if (!MatchRandShape(rand_node)) {
    return false;
  }
  AscNodePtr add;
  if (!MatchOffsetAdd(rand_node, add)) {
    return false;
  }
  chain.add = add;
  std::vector<AscNodePtr> intermediates;
  if (!CollectOffsetLeaves(add, rand_node, chain, intermediates) || chain.leaves.size() < 2UL) {
    return false;
  }
  chain.intermediate_nodes = std::move(intermediates);
  return true;
}

// 折叠为单个 Arange(base=0, step=1)、视图沿用 Add 输出的等价性判据。
// Arange 的取值只由逻辑线性索引决定：value(k) = base + (logical_offset + arange_i) * step。
// 广播加 offset 的取值则是 sum(leaf.step * leaf.strides[k] * i_k)，其中 leaf.strides 是各叶 Arange
// 输出视图里各轴的索引步长、i_k 是该轴循环下标（广播轴 stride 为 0，自然不贡献）。
// 二者逐轴系数相等时，两者对任意逻辑索引取值完全一致：
//     sum(leaf.step * leaf.strides[k]) == out.strides[k]
// 且 out.strides 必须与 Arange 逻辑索引的物理布局一致（行主序）。
// 折叠后的 Arange 直接沿用 Add 输出的视图；要求它是行主序连续，否则 Arange 的
// “逻辑索引 -> 物理偏移”推进与本判据推导的系数不再对应。
bool IsRowMajorContiguous(const std::vector<af::Expression> &repeats, const std::vector<af::Expression> &out_strides) {
  for (size_t i = 0UL; i + 1UL < repeats.size(); ++i) {
    if (!IsSymEq(out_strides[i], af::sym::Mul(repeats[i + 1UL], out_strides[i + 1UL]))) {
      return false;
    }
  }
  return IsSymEq(out_strides.back(), af::sym::kSymbolOne);
}

// 每个 Arange 的广播轴必须等价于 repeat==1 且 stride==0：Arange 自身只沿“取值轴”推进。
bool IsBroadcastOrFull(const af::AscTensorAttr &view, const std::vector<af::Expression> &repeats) {
  for (size_t i = 0UL; i < repeats.size(); ++i) {
    const bool bcast = IsSymEq(view.repeats[i], af::sym::kSymbolOne) && IsSymEq(view.strides[i], af::sym::kSymbolZero);
    if (!bcast && !IsSymEq(view.repeats[i], repeats[i])) {
      return false;
    }
  }
  return true;
}

// 逐轴系数恒等式是折叠等价性的充分必要条件，任何一轴不成立都放弃改写。
bool HasCoveringCoefficients(const std::vector<af::Expression> &out_strides,
                             const std::vector<OffsetArangeLeaf> &leaves) {
  for (size_t i = 0UL; i < out_strides.size(); ++i) {
    af::Expression lhs = af::sym::kSymbolZero;
    for (const auto &leaf : leaves) {
      lhs = af::sym::Add(lhs, af::sym::Mul(leaf.step, leaf.view.strides[i]));
    }
    if (!IsSymEq(lhs, out_strides[i])) {
      return false;
    }
  }
  return true;
}

bool CheckLeafViews(const OffsetArangeChain &chain) {
  const auto &out_attr = chain.add->outputs[0].attr;
  const auto &repeats = out_attr.repeats;
  if (repeats.empty() || out_attr.axis.size() != repeats.size() || out_attr.strides.size() != repeats.size()) {
    return false;
  }
  if (chain.leaves.empty()) {
    return false;
  }
  for (const auto &leaf : chain.leaves) {
    if (out_attr.dtype != leaf.view.dtype || leaf.view.strides.size() != repeats.size() ||
        leaf.view.repeats.size() != repeats.size() || leaf.view.axis != out_attr.axis) {
      return false;
    }
    if (!IsBroadcastOrFull(leaf.view, repeats)) {
      return false;
    }
  }
  return true;
}

bool CheckFoldableViews(const OffsetArangeChain &chain) {
  if (!CheckLeafViews(chain)) {
    return false;
  }
  return IsRowMajorContiguous(chain.add->outputs[0].attr.repeats, chain.add->outputs[0].attr.strides) &&
         HasCoveringCoefficients(chain.add->outputs[0].attr.strides, chain.leaves);
}

// For a permuted offset chain that cannot be folded into a contiguous Arange, record the original axes and their
// constant element coefficients on the Rand node. Codegen uses this only to recognize a row-dense layout; the graph
// itself is left untouched so the permuted offset is still materialized and evaluated exactly as before.
bool TryAnnotateDenseRowOffset(const AscNodePtr &rand_node, const OffsetArangeChain &chain) {
  if (rand_node == nullptr || !af::ops::IsOps<af::ascir_op::Rand>(rand_node) || !CheckLeafViews(chain)) {
    return false;
  }
  const auto &out_attr = chain.add->outputs[0].attr;
  std::vector<int64_t> coeffs;
  coeffs.reserve(out_attr.axis.size());
  for (size_t axis_index = 0UL; axis_index < out_attr.axis.size(); ++axis_index) {
    af::Expression coeff = af::sym::kSymbolZero;
    for (const auto &leaf : chain.leaves) {
      coeff = af::sym::Add(coeff, af::sym::Mul(leaf.step, leaf.view.strides[axis_index]));
    }
    int64_t value = 0;
    const bool is_const = coeff.IsConstExpr();
    if (!is_const || !coeff.GetConstValue(value) || value < 0 ||
        static_cast<uint64_t>(value) > std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    coeffs.push_back(value);
  }
  auto op_desc = rand_node->GetOpDesc();
  if (op_desc == nullptr) {
    GELOGE(af::FAILED, "[FoldRandOffsetArange] node[%s] has no op desc to annotate dense row offset.",
           rand_node->GetNamePtr());
    return false;
  }
  if (!op_desc->SetExtAttr(af::kRandOffsetDenseRowAxesAttr, out_attr.axis) ||
      !op_desc->SetExtAttr(af::kRandOffsetDenseRowCoeffsAttr, coeffs)) {
    GELOGE(af::FAILED, "[FoldRandOffsetArange] node[%s] failed to annotate dense row offset.", rand_node->GetNamePtr());
    return false;
  }
  return true;
}

Status RemoveNode(const AscNodePtr &node) {
  auto compute_graph = node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  af::NodeUtils::UnlinkAll(*node);
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveNodeWithoutRelink(compute_graph, node));
  return af::SUCCESS;
}

// 复用任意一个叶 Arange 作为唯一生产者：调度属性与完整张量视图继承 Add，保证折叠后的
// Arange 与原来的广播加在同一轴空间、同一连续视图；张量 id 沿用被替换的 offset，使 Rand 侧
// 基于 offset.id 的 dense 判定仍指向同一张量。
Status FoldChain(const OffsetArangeChain &chain, const AscNodePtr &rand_node) {
  const int64_t old_tensor_id = rand_node->inputs[kOffsetTensorId].attr.mem.tensor_id;
  const auto kept_arange = chain.leaves.front().arange;
  auto *kept_ir = kept_arange->attr.ir_attr->DownCastTo<af::ascir_op::Arange::AscArangeIrAttrDef>();
  GE_ASSERT_NOTNULL(kept_ir);
  GE_ASSERT_GRAPH_SUCCESS(kept_ir->SetBase(af::sym::kSymbolZero));
  GE_ASSERT_GRAPH_SUCCESS(kept_ir->SetStep(af::sym::kSymbolOne));
  kept_arange->attr.sched = chain.add->attr.sched;
  kept_arange->outputs[0].attr = chain.add->outputs[0].attr;
  kept_arange->outputs[0].attr.mem.tensor_id = old_tensor_id;

  // 先摘除其余叶与中间 Broadcast/Add，再改接 Rand 的 offset 输入。
  for (const auto &leaf : chain.leaves) {
    if (leaf.arange != kept_arange) {
      GE_ASSERT_SUCCESS(RemoveNode(leaf.arange));
    }
  }
  for (const auto &node : chain.intermediate_nodes) {
    GE_ASSERT_SUCCESS(RemoveNode(node));
  }

  const auto rand_offset_anchor = rand_node->GetInDataAnchor(kOffsetTensorId);
  const auto kept_out_anchor = kept_arange->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(rand_offset_anchor);
  GE_ASSERT_NOTNULL(kept_out_anchor);
  GE_ASSERT_SUCCESS(
      af::GraphUtils::ReplaceEdgeSrc(chain.add->GetOutDataAnchor(0), rand_offset_anchor, kept_out_anchor));

  GE_ASSERT_SUCCESS(RemoveNode(chain.add));
  return af::SUCCESS;
}

}  // namespace

Status FoldRandOffsetArangePass::RunPass(AscGraph &graph) {
  std::vector<std::pair<OffsetArangeChain, AscNodePtr>> matched;
  for (const auto &node : graph.GetAllNodes()) {
    if (!IsRandOrRandn(node)) {
      continue;
    }
    OffsetArangeChain chain;
    if (!MatchOffsetChain(node, chain)) {
      continue;
    }
    if (!CheckFoldableViews(chain)) {
      if (TryAnnotateDenseRowOffset(node, chain)) {
        GELOGI("[FoldRandOffsetArange] node[%s] annotate non-foldable permuted offset as dense row.",
               node->GetNamePtr());
      } else {
        GELOGD("[FoldRandOffsetArange] node[%s] Arange base/step/view are not a complementary pair, skip.",
               node->GetNamePtr());
      }
      continue;
    }
    matched.emplace_back(chain, node);
  }
  if (matched.empty()) {
    return af::SUCCESS;
  }
  for (const auto &item : matched) {
    GELOGI("[FoldRandOffsetArange] fold offset tree Add[%s] of node[%s] (%zu leaves) into Arange[%s].",
           item.first.add->GetNamePtr(), item.second->GetNamePtr(), item.first.leaves.size(),
           item.first.leaves.front().arange->GetNamePtr());
    GE_ASSERT_SUCCESS(FoldChain(item.first, item.second));
  }
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(graph));
  return af::SUCCESS;
}
}  // namespace optimize
