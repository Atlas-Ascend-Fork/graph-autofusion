/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "bool_select_cast_elimination_pass.h"
#include <cmath>
#include <sstream>
#include <string>
#include <vector>
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "graph_utils.h"
#include "node_utils.h"
#include "optimize/graph_pass/pass_utils.h"
#include "schedule_utils.h"

using namespace ascir;
using namespace af::ascir_op;
using namespace af::ops;

namespace {
// Select 输入布局: [0]=x1(BOOL 条件掩码), [1]=x2(真值分支), [2]=x3(假值分支)
constexpr size_t kCondInputIndex = 0UL;
constexpr size_t kTrueInputIndex = 1UL;
constexpr size_t kFalseInputIndex = 2UL;
constexpr double kBoolTrueValue = 1.0;
constexpr double kBoolFalseValue = 0.0;
constexpr double kScalarEpsilon = 1e-9;
constexpr size_t kMaxBroadcastChainDepth = 8UL;

// Select 数据分支的常量来源: Scalar 直连, 或 Scalar -> Broadcast(-> Broadcast ...) 标量广播链
struct ConstScalarSource {
  af::AscNodePtr scalar_node;
  std::vector<af::AscNodePtr> broadcast_nodes;
  double value = 0.0;
};

struct BoolSelectCastPattern {
  af::AscNodePtr select_node;
  af::AscNodePtr cast_node;
  ConstScalarSource true_source;
  ConstScalarSource false_source;
};

af::AscNodePtr GetProducerOfInput(const af::AscNodePtr &node, size_t input_idx) {
  const auto &in_anchor = node->GetInDataAnchor(static_cast<int32_t>(input_idx));
  if (in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<af::AscNode>(in_anchor->GetPeerOutAnchor()->GetOwnerNode());
}

bool GetScalarDoubleValue(const af::AscNodePtr &scalar_node, double &value) {
  const auto &ir_attr = scalar_node->attr.ir_attr.get();
  if (ir_attr == nullptr) {
    return false;
  }
  std::string scalar_val;
  if (ir_attr->GetAttrValue("value", scalar_val) != af::SUCCESS) {
    return false;
  }
  std::istringstream iss(scalar_val);
  if (!(iss >> value)) {
    return false;
  }
  return true;
}

// 解析 Select 数据分支的常量 Scalar 来源: 沿 Broadcast 链逐层回溯至 Scalar
bool GetConstScalarSource(const af::AscNodePtr &select_node, size_t input_idx, ConstScalarSource &source) {
  const auto &producer = GetProducerOfInput(select_node, input_idx);
  if (producer == nullptr) {
    return false;
  }
  if (IsOps<af::ascir_op::Scalar>(producer)) {
    source.scalar_node = producer;
    return GetScalarDoubleValue(producer, source.value);
  }
  if (!IsOps<Broadcast>(producer)) {
    return false;
  }
  af::AscNodePtr current = producer;
  for (size_t depth = 0UL; depth < kMaxBroadcastChainDepth; depth++) {
    source.broadcast_nodes.push_back(current);
    const auto &upstream = GetProducerOfInput(current, 0UL);
    if (upstream == nullptr) {
      return false;
    }
    if (IsOps<af::ascir_op::Scalar>(upstream)) {
      source.scalar_node = upstream;
      return GetScalarDoubleValue(upstream, source.value);
    }
    if (!IsOps<Broadcast>(upstream)) {
      return false;
    }
    current = upstream;
  }
  return false;
}

bool HasOneOrZeroConstantBranches(const af::AscNodePtr &select_node, ConstScalarSource &true_source,
                                  ConstScalarSource &false_source) {
  if (!GetConstScalarSource(select_node, kTrueInputIndex, true_source) ||
      !GetConstScalarSource(select_node, kFalseInputIndex, false_source)) {
    GELOGD("BoolSelectCastElimination: Select[%s] branch is not a constant scalar chain, skip.",
           select_node->GetNamePtr());
    return false;
  }
  if (std::fabs(true_source.value - kBoolTrueValue) >= kScalarEpsilon ||
      std::fabs(false_source.value - kBoolFalseValue) >= kScalarEpsilon) {
    GELOGD("BoolSelectCastElimination: Select[%s] constant values[%lf, %lf] are not 1/0, skip.",
           select_node->GetNamePtr(), true_source.value, false_source.value);
    return false;
  }
  return true;
}

bool MatchBoolSelectCastPattern(const af::AscNodePtr &cast_node, BoolSelectCastPattern &pattern) {
  pattern.cast_node = cast_node;
  pattern.select_node = GetProducerOfInput(cast_node, 0UL);
  if (pattern.select_node == nullptr || !IsOps<Select>(pattern.select_node)) {
    return false;
  }
  if (pattern.select_node->GetOutDataNodesSize() != 1UL) {
    GELOGD("BoolSelectCastElimination: Select[%s] has %zu consumers, skip.", pattern.select_node->GetNamePtr(),
           pattern.select_node->GetOutDataNodesSize());
    return false;
  }
  GE_ASSERT_TRUE(pattern.select_node->inputs().size() > kFalseInputIndex, "Select[%s] input size(%zu) is less than 3.",
                 pattern.select_node->GetNamePtr(), pattern.select_node->inputs().size());
  if (pattern.select_node->inputs[kCondInputIndex].attr.dtype != af::DT_BOOL) {
    GELOGD("BoolSelectCastElimination: Select[%s] cond dtype[%d] is not BOOL, skip.", pattern.select_node->GetNamePtr(),
           static_cast<int32_t>(pattern.select_node->inputs[kCondInputIndex].attr.dtype));
    return false;
  }
  return HasOneOrZeroConstantBranches(pattern.select_node, pattern.true_source, pattern.false_source);
}

// Cast 的全部消费者必须是支持 BOOL 输入直连的逻辑归约算子(Any/All 的 codegen 走 ReinterpretCast 路径)
bool IsAllConsumersLogicalReduce(const af::AscNodePtr &cast_node) {
  bool has_consumer = false;
  for (const auto &out_anchor : cast_node->GetAllOutDataAnchors()) {
    if (out_anchor == nullptr) {
      continue;
    }
    const auto &peer_range = out_anchor->GetPeerInDataAnchors();
    const std::vector<af::InDataAnchorPtr> peer_in_anchors(peer_range.begin(), peer_range.end());
    for (const auto &next_in_anchor : peer_in_anchors) {
      if (next_in_anchor == nullptr) {
        continue;
      }
      const auto &next_node = std::dynamic_pointer_cast<af::AscNode>(next_in_anchor->GetOwnerNode());
      if (next_node == nullptr) {
        return false;
      }
      if (!IsOps<Any>(next_node) && !IsOps<All>(next_node)) {
        GELOGD("Consumer %s(%s) of Cast[%s] is not logical reduce, skip.", next_node->GetTypePtr(),
               next_node->GetNamePtr(), cast_node->GetNamePtr());
        return false;
      }
      has_consumer = true;
    }
  }
  return has_consumer;
}
}  // namespace

namespace optimize {
namespace {
std::vector<af::AscNodePtr> GetNodesToRemove(const BoolSelectCastPattern &pattern) {
  std::vector<af::AscNodePtr> nodes_to_remove = {pattern.select_node, pattern.cast_node};
  const std::vector<ConstScalarSource> branch_sources = {pattern.true_source, pattern.false_source};
  for (const auto &source : branch_sources) {
    // broadcast_nodes 按 Select 到 Scalar 的顺序排列。只有仍被本 Select 独占消费的节点才能
    // 删除；一旦遇到其它消费者，该节点及其全部上游都必须保留，否则留下的共享节点会失去输入。
    for (const auto &broadcast_node : source.broadcast_nodes) {
      if (broadcast_node->GetOutDataNodesSize() != 1UL) {
        GELOGD("BoolSelectCastElimination: Broadcast[%s] has %zu consumers, keep it and its producers.",
               broadcast_node->GetNamePtr(), broadcast_node->GetOutDataNodesSize());
        break;
      }
      nodes_to_remove.push_back(broadcast_node);
    }
  }
  return nodes_to_remove;
}

Status GetBoolConditionOutputAnchor(const BoolSelectCastPattern &pattern, af::OutDataAnchorPtr &cond_out_anchor) {
  const auto &cond_in_anchor = pattern.select_node->GetInDataAnchor(static_cast<int32_t>(kCondInputIndex));
  GE_CHECK_NOTNULL(cond_in_anchor);
  cond_out_anchor = cond_in_anchor->GetPeerOutAnchor();
  GE_CHECK_NOTNULL(cond_out_anchor);
  return af::SUCCESS;
}

Status RelinkLogicalReduceInputs(const BoolSelectCastPattern &pattern, const af::OutDataAnchorPtr &cond_out_anchor) {
  for (const auto &out_anchor : pattern.cast_node->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_anchor);
    const auto &peer_range = out_anchor->GetPeerInDataAnchors();
    const std::vector<af::InDataAnchorPtr> peer_in_anchors(peer_range.begin(), peer_range.end());
    for (const auto &next_in_anchor : peer_in_anchors) {
      GE_CHECK_NOTNULL(next_in_anchor);
      const auto &next_node = std::dynamic_pointer_cast<af::AscNode>(next_in_anchor->GetOwnerNode());
      GE_CHECK_NOTNULL(next_node);
      const auto idx = static_cast<size_t>(next_in_anchor->GetIdx());
      GE_ASSERT_TRUE(idx < next_node->inputs().size(), "Input index(%zu) of %s(%s) out of range(%zu).", idx,
                     next_node->GetTypePtr(), next_node->GetNamePtr(), next_node->inputs().size());
      next_node->inputs[idx].attr = pattern.select_node->inputs[kCondInputIndex].attr;
      GE_ASSERT_SUCCESS(af::GraphUtils::ReplaceEdgeSrc(out_anchor, next_in_anchor, cond_out_anchor));
    }
  }
  return af::SUCCESS;
}

Status EliminateBoolSelectCastPattern(const BoolSelectCastPattern &pattern) {
  af::OutDataAnchorPtr cond_out_anchor;
  GE_ASSERT_SUCCESS(GetBoolConditionOutputAnchor(pattern, cond_out_anchor));
  GELOGI("BoolSelectCastElimination: eliminate select[%s]->cast[%s] chain, link bool tensor to logical reduce.",
         pattern.select_node->GetNamePtr(), pattern.cast_node->GetNamePtr());
  GE_ASSERT_SUCCESS(RelinkLogicalReduceInputs(pattern, cond_out_anchor));
  for (const auto &remove_node : GetNodesToRemove(pattern)) {
    GELOGD("BoolSelectCastElimination: remove node [%s].", remove_node->GetNamePtr());
    af::NodeUtils::UnlinkAll(*remove_node);
    GE_CHECK_NOTNULL(remove_node->GetOwnerComputeGraph());
    af::GraphUtils::RemoveNodeWithoutRelink(remove_node->GetOwnerComputeGraph(), remove_node);
  }
  return af::SUCCESS;
}
}  // namespace

Status BoolSelectCastEliminationPass::RunPass(af::AscGraph &graph) {
  bool changed = false;
  for (const auto &node : graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    if (!IsOps<Cast>(node)) {
      continue;
    }
    const auto &cast_node = std::dynamic_pointer_cast<af::AscNode>(node);
    if (cast_node == nullptr || !IsAllConsumersLogicalReduce(cast_node)) {
      continue;
    }
    BoolSelectCastPattern pattern;
    if (MatchBoolSelectCastPattern(cast_node, pattern)) {
      GE_ASSERT_SUCCESS(EliminateBoolSelectCastPattern(pattern));
      changed = true;
    }
  }
  if (changed) {
    GE_ASSERT_SUCCESS(PassUtils::PruneGraph(graph));
    GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(graph));
  }
  return af::SUCCESS;
}
}  // namespace optimize
