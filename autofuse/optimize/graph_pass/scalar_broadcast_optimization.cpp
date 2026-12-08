/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "scalar_broadcast_optimization.h"
#include "schedule_result.h"
#include "attr_utils.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascgraph_info_complete.h"
#include "graph_utils.h"
#include "node_utils.h"
#include "schedule_utils.h"
#include "common_utils.h"

using namespace ascir;
using namespace af::ascir_op;
using namespace af::ops;

namespace {
constexpr int32_t kFirstInputIndex = 0;
constexpr int32_t kSecondInputIndex = 1;
constexpr int32_t kSupportScalarInputNum = 2;
}  // namespace

namespace optimize {
// 检查VF节点是否不支持Scalar输入，用于决定是否跳过scalar_broadcast优化
static bool IsVfNodeScalarUnsupported(const af::AscNodePtr &next_node, const af::AscNodePtr &first_brc_node) {
  // 判断节点是否支持VF
  if (!ascgen_utils::IsNodeSupportsVectorFunction(next_node)) {
    GELOGD("Node %s(%s) does not support VF, continue with other checks.", next_node->GetTypePtr(),
           next_node->GetNamePtr());
    return false;
  }
  // 从Broadcast链首个节点追溯源节点
  if (first_brc_node->GetInDataNodesSize() == 0UL) {
    GELOGD("First broadcast node %s(%s) has no input, skip optimization.", first_brc_node->GetTypePtr(),
           first_brc_node->GetNamePtr());
    return true;  // 无法追溯源节点，跳过优化（保守处理）
  }
  const auto &source_node = std::dynamic_pointer_cast<af::AscNode>(first_brc_node->GetInDataNodes().at(0UL));
  if (source_node == nullptr) {
    GELOGD("Source node of first broadcast %s(%s) is nullptr, skip optimization.", first_brc_node->GetTypePtr(),
           first_brc_node->GetNamePtr());
    return true;  // 源节点为空，跳过优化
  }
  // 源节点不是Scalar节点，跳过优化
  if (!IsOps<af::ascir_op::Scalar>(source_node)) {
    GELOGD("Source node %s(%s) is not Scalar, skip optimization for VF node %s(%s).", source_node->GetTypePtr(),
           source_node->GetNamePtr(), next_node->GetTypePtr(), next_node->GetNamePtr());
    return true;
  }
  // Scalar场景：检查Micro API是否支持scalar输入
  if (!ScheduleUtils::IsMicroApiSupportsScalarInput(next_node)) {
    GELOGD("VF node %s(%s) micro API does not support scalar input, skip optimization.", next_node->GetTypePtr(),
           next_node->GetNamePtr());
    return true;
  }
  return false;
}
Status ScalarBroadcastOptimizationPass::GetNodeScalarInputList(const af::NodePtr &node,
                                                               std::vector<bool> &is_scalar_list) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_NOTNULL(std::dynamic_pointer_cast<af::AscNode>(node));
  const auto &asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
  is_scalar_list.resize(asc_node->GetInDataNodesSize(), false);
  for (size_t i = 0UL; i < is_scalar_list.size(); ++i) {
    is_scalar_list[i] = ascgen_utils::IsScalarInput(asc_node->inputs[i].attr.repeats);
  }
  return af::SUCCESS;
}

Status ScalarBroadcastOptimizationPass::IsNextNodeSupportScalarInput(const NodeView &brc_node, bool &is_supported,
                                                                     const af::AscNodePtr &first_brc_node) {
  is_supported = false;
  if (!IsOps<Broadcast>(brc_node)) {
    return af::SUCCESS;
  }

  for (const auto &out_anchor : brc_node->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_anchor);
    for (const auto &next_in_anchor : out_anchor->GetPeerInDataAnchorsPtr()) {
      GE_CHECK_NOTNULL(next_in_anchor);
      const auto &next_node = std::dynamic_pointer_cast<af::AscNode>(next_in_anchor->GetOwnerNode());
      GE_CHECK_NOTNULL(next_node);
      // step1: 判断节点是否支持VF，如果支持VF，则需要判断节点的VF接口是否支持scalar
      if (IsVfNodeScalarUnsupported(next_node, first_brc_node)) {
        return af::SUCCESS;
      }
      // step2: 若当前节点支持全部是Scalar，则继续校验其他节点
      if (ascgen_utils::IsNodeSupportsAllScalar(next_node)) {
        continue;
      }

      // step3: 不支持全部是Scalar，则判断当前输入是Scalar时是否支持，若支持，则继续校验其他节点
      std::vector<bool> is_scalar_list;
      GE_ASSERT_SUCCESS(GetNodeScalarInputList(next_node, is_scalar_list));
      const auto idx = static_cast<size_t>(next_in_anchor->GetIdx());
      GE_ASSERT_TRUE(idx < is_scalar_list.size(), "Input index(%zu) of %s(%s) out of range(%zu)", idx,
                     next_node->GetTypePtr(), next_node->GetNamePtr(), is_scalar_list.size());
      is_scalar_list[idx] = true;
      if (ascgen_utils::IsNodeSupportsScalarInput(next_node, is_scalar_list)) {
        GELOGD("Node %s(%s) supports scalar input, index=%zu.", next_node->GetTypePtr(), next_node->GetNamePtr(), idx);
        continue;
      }

      // 因为1个输入和超过2个输入场景比较简单，不需要调换输入，直接结束
      if (is_scalar_list.size() != static_cast<size_t>(kSupportScalarInputNum)) {
        return af::SUCCESS;  // 直接返回， is_supported 为 false
      }

      // step4: 判断调换输入是否可以支持，若不支持，则结束
      if (!ascgen_utils::IsNodeSupportsScalarIfExchangeInputs(next_node, is_scalar_list)) {
        return af::SUCCESS;  // 直接返回， is_supported 为 false
      }

      // step5: 若调换的输入已经是scalar，则不支持，结束
      const int32_t swap_input_index = kSecondInputIndex - static_cast<int32_t>(idx);  // 总共2个输入
      if (ascgen_utils::IsScalarInput(next_node->inputs[swap_input_index].attr.repeats)) {
        GELOGD("The input index 1 of %s[%s] is already scalar, so swapping it with %d is not supported.",
               next_node->GetTypePtr(), next_node->GetNamePtr(), idx);
        return af::SUCCESS;  // 直接返回， is_supported 为 false
      }

      // step6: 可以交换顺序，但又不支持全部是Scalar，则不允许输入是相同节点（即输入都是Scalar），结束。
      if (ScheduleUtils::HasSameInput(next_node)) {
        GELOGD("Node %s(%s) has the same input, so swapping is not supported.", next_node->GetTypePtr(),
               next_node->GetNamePtr());
        return af::SUCCESS;
      }

      // step7: 交换两个输入
      GE_ASSERT_SUCCESS(ScheduleUtils::SwapInputIndex(next_node, kFirstInputIndex, kSecondInputIndex));
    }
  }
  // 所有节点都支持scalar输入，才算支持
  is_supported = true;
  return af::SUCCESS;
}

bool ScalarBroadcastOptimizationPass::IsScalarBroadcastCandidate(const af::NodePtr &node, af::AscNodePtr &asc_node) {
  asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
  if (!IsOps<Broadcast>(node) || asc_node == nullptr) {
    return false;
  }
  // IsScalarBrc 会直接读 inputs[0]，必须先保证有且仅有 1 个输入，避免 inputs[0] 越界
  // （原 IsScalarBroadcastNode 也是先判 GetInDataNodesSize()==1 再读）。
  if (asc_node->inputs.Size() != 1U) {
    return false;
  }
  // 用 IsScalarBrc（不限制 out-degree）替代 IsScalarBroadcastNode：SameSourceBroadcastCsePass
  // 会把同源多个标量广播合并成 out-degree>1 的共享 Broadcast，此时仍需折叠成标量。
  return ScheduleUtils::IsScalarBrc(asc_node) && ascir::GetCvBroadcastShape(*asc_node).empty();
}

Status ScalarBroadcastOptimizationPass::RemoveBroadcastChain(const std::vector<af::AscNodePtr> &brc_chain) {
  for (const auto &brc_node : brc_chain) {
    GELOGD("Scalar Broadcast node [%s] can be optimized, remove it.", brc_node->GetNamePtr());
    af::NodeUtils::UnlinkAll(*brc_node);
    GE_CHECK_NOTNULL(brc_node->GetOwnerComputeGraph());
    af::GraphUtils::RemoveNodeWithoutRelink(brc_node->GetOwnerComputeGraph(), brc_node);
  }
  return af::SUCCESS;
}

Status ScalarBroadcastOptimizationPass::RelinkAllConsumers(const af::AscNodePtr &head_brc_node,
                                                           const af::AscNodePtr &tail_brc_node) {
  GE_CHECK_NOTNULL(head_brc_node->GetInDataAnchor(0));
  auto scalar_src = head_brc_node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(scalar_src);
  const auto scalar_attr = head_brc_node->inputs[0].attr;
  for (const auto &out_anchor : tail_brc_node->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_anchor);
    for (const auto &next_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      GE_CHECK_NOTNULL(next_in_anchor);
      GE_CHECK_NOTNULL(next_in_anchor->GetOwnerNode());
      const auto next_node = std::dynamic_pointer_cast<af::AscNode>(next_in_anchor->GetOwnerNode());
      next_node->inputs[next_in_anchor->GetIdx()].attr = scalar_attr;
      GE_ASSERT_SUCCESS(af::GraphUtils::ReplaceEdgeSrc(out_anchor, next_in_anchor, scalar_src));
    }
  }
  return af::SUCCESS;
}

Status ScalarBroadcastOptimizationPass::FullFoldSingleOutScalarBroadcast(const af::AscNodePtr &head_brc_node) {
  std::vector<af::AscNodePtr> brc_chain;
  if (!ScheduleUtils::FindContinuesBroadcastNode(head_brc_node, brc_chain) || brc_chain.empty()) {
    return af::SUCCESS;
  }
  const auto &tail_brc_node = brc_chain.back();
  bool all_supported = false;
  GE_ASSERT_SUCCESS(IsNextNodeSupportScalarInput(tail_brc_node, all_supported, head_brc_node));
  if (!all_supported) {
    return af::SUCCESS;  // 原有语义：单输出但消费者不支持标量时不折叠
  }
  GE_ASSERT_SUCCESS(RelinkAllConsumers(head_brc_node, tail_brc_node));
  return RemoveBroadcastChain(brc_chain);
}

Status ScalarBroadcastOptimizationPass::CollectRandIntReroutes(const af::AscNodePtr &tail_brc_node,
                                                               std::vector<RerouteItem> &items) {
  items.clear();
  for (const auto &out_anchor : tail_brc_node->GetAllOutDataAnchors()) {
    if (out_anchor == nullptr) {
      continue;
    }
    for (const auto &next_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      if (next_in_anchor == nullptr) {
        continue;
      }
      const auto next_node = std::dynamic_pointer_cast<af::AscNode>(next_in_anchor->GetOwnerNode());
      // 用类型名判断 RandInt，避免依赖 v35 生成头在本编译单元的可见性
      if (next_node == nullptr || next_node->GetType() != "RandInt") {
        continue;
      }
      const size_t idx = static_cast<size_t>(next_in_anchor->GetIdx());
      if (idx >= static_cast<size_t>(next_node->inputs.Size())) {
        continue;
      }
      std::vector<bool> is_scalar_list;
      GE_ASSERT_SUCCESS(GetNodeScalarInputList(next_node, is_scalar_list));
      is_scalar_list[idx] = true;
      if (!ascgen_utils::IsNodeSupportsScalarInput(next_node, is_scalar_list)) {
        continue;
      }
      items.push_back({out_anchor, next_in_anchor, idx});
    }
  }
  return af::SUCCESS;
}

Status ScalarBroadcastOptimizationPass::CreateScalarClone(const af::AscNodePtr &source, const std::string &clone_name,
                                                          af::AscGraph &graph, af::OutDataAnchorPtr &clone_out) {
  std::string scalar_value;
  auto ir_attr = source->attr.ir_attr.get();
  GE_ASSERT_NOTNULL(ir_attr);
  GE_ASSERT_SUCCESS(ir_attr->GetAttrValue("value", scalar_value));
  af::ascir_op::Scalar clone_op(clone_name.c_str(), graph);
  clone_op.ir_attr.SetValue(scalar_value);
  const af::AscNodePtr clone_node = graph.FindNode(clone_name.c_str());
  GE_ASSERT_NOTNULL(clone_node);
  clone_node->attr.sched = source->attr.sched;
  // 动态创建的 Scalar 需标记为 buffer，避免后续 IsBuffer() 误判（参照 PassUtils::CreateOneScalarBrc）
  clone_node->attr.api.type = af::ApiType::kAPITypeBuffer;
  clone_node->outputs[0].attr = source->outputs[0].attr;
  clone_out = clone_node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(clone_out);
  return af::SUCCESS;
}

Status ScalarBroadcastOptimizationPass::ApplyRandIntReroutes(const af::AscNodePtr &head_brc_node,
                                                             const std::vector<RerouteItem> &items,
                                                             const af::OutDataAnchorPtr &clone_out,
                                                             bool &rerouted_any) {
  const auto scalar_attr = head_brc_node->inputs[0].attr;
  for (const auto &item : items) {
    const auto next_node = std::dynamic_pointer_cast<af::AscNode>(item.in_anchor->GetOwnerNode());
    // 必须先改接边、再写输入视图：inputs[idx].attr 引用的是"当前生产者"的输出 tensor attr，
    // 改接前它仍指向被保留的共享广播，先写会把广播输出视图覆盖成标量（repeats/strides 被清空），
    // 导致下游调度 empty vectorized_axis。改接到克隆标量后再写，等价于设置克隆自身属性。
    GE_ASSERT_SUCCESS(af::GraphUtils::ReplaceEdgeSrc(item.out_anchor, item.in_anchor, clone_out));
    next_node->inputs[item.input_index].attr = scalar_attr;
    rerouted_any = true;
  }
  return af::SUCCESS;
}

// 给 RandInt 消费者克隆一个专属 Scalar：RandInt 改读克隆的标量；原广播/原 Scalar 留给其它消费者。
// 这样避免了"同一个 Scalar 既被 RandInt(直接标量) 又被保留广播消费"的非法形态。
Status ScalarBroadcastOptimizationPass::CloneScalarForRandIntConsumers(const af::AscNodePtr &head_brc_node,
                                                                       const af::AscNodePtr &tail_brc_node,
                                                                       af::AscGraph &graph, bool &rerouted_any) {
  rerouted_any = false;
  GE_CHECK_NOTNULL(head_brc_node->GetInDataAnchor(0));
  auto src_out = head_brc_node->GetInDataAnchor(0)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_out);
  auto source = std::dynamic_pointer_cast<af::AscNode>(src_out->GetOwnerNode());
  // 只对常量 Scalar 做克隆；其它标量来源无法安全复制，保持原状（不改动，慢但不破坏图）。
  if (source == nullptr || !IsOps<Scalar>(source)) {
    return af::SUCCESS;
  }
  std::vector<RerouteItem> items;
  GE_ASSERT_SUCCESS(CollectRandIntReroutes(tail_brc_node, items));
  if (items.empty()) {
    return af::SUCCESS;
  }
  // 广播的全部消费者都是待改接的 RandInt 时，改接后广播会被整体删除：直接复用原 Scalar 源即可，
  // 无需克隆，也避免原 Scalar 变成孤立节点。
  if (items.size() == static_cast<size_t>(tail_brc_node->GetOutDataNodesSize())) {
    return ApplyRandIntReroutes(head_brc_node, items, src_out, rerouted_any);
  }
  const std::string clone_name = source->GetName() + "_for_" + tail_brc_node->GetName();
  af::OutDataAnchorPtr clone_out;
  GE_ASSERT_SUCCESS(CreateScalarClone(source, clone_name, graph, clone_out));
  return ApplyRandIntReroutes(head_brc_node, items, clone_out, rerouted_any);
}

Status ScalarBroadcastOptimizationPass::OptimizeScalarBroadcast(const af::AscNodePtr &head_brc_node,
                                                                af::AscGraph &graph) {
  // out-degree==1：保持原有整体折叠（含连续广播链），行为不变
  if (ScheduleUtils::IsScalarBroadcastNode(head_brc_node)) {
    return FullFoldSingleOutScalarBroadcast(head_brc_node);
  }
  // out-degree>1（多消费者共享广播）：不整体折叠（会破坏既有依赖"广播保留"的图），
  // 只把 RandInt 消费者改接到标量；消费者全是 RandInt 时直接复用原 Scalar 并删除广播，
  // 仍有其它消费者时为 RandInt 克隆专属 Scalar；无 RandInt 消费者则原样保留广播。
  bool rerouted = false;
  GE_ASSERT_SUCCESS(CloneScalarForRandIntConsumers(head_brc_node, head_brc_node, graph, rerouted));
  if (rerouted && head_brc_node->GetOutDataNodesSize() == 0UL) {
    std::vector<af::AscNodePtr> single_chain{head_brc_node};
    return RemoveBroadcastChain(single_chain);
  }
  return af::SUCCESS;
}

Status ScalarBroadcastOptimizationPass::RunPass(af::AscGraph &graph) {
  // 两阶段：先收集候选广播，再逐个处理。OptimizeScalarBroadcast 可能新建/删除节点，
  // 避免在遍历 GetAllNodes() 时改动图导致迭代器失效。
  std::vector<af::AscNodePtr> scalar_brcs;
  for (const auto &node : graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    af::AscNodePtr head_brc_node;
    if (IsScalarBroadcastCandidate(node, head_brc_node)) {
      scalar_brcs.push_back(head_brc_node);
    }
  }
  for (const auto &head_brc_node : scalar_brcs) {
    // 候选可能已随前面候选的连续广播链折叠/删除而失效，处理前复核存活，
    // 避免对已删除节点读取 inputs[0] 导致越界或返回失败。
    af::AscNodePtr refreshed;
    if (!IsScalarBroadcastCandidate(head_brc_node, refreshed)) {
      continue;
    }
    GE_ASSERT_SUCCESS(OptimizeScalarBroadcast(refreshed, graph));
  }
  return af::SUCCESS;
}
}  // namespace optimize
