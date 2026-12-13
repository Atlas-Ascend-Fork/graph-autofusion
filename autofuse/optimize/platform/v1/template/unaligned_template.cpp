/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "unaligned_template.h"
#include "graph_utils.h"
#include <queue>
namespace {
constexpr uint32_t kAlignWidth = 32U;

bool IsNonScalarBroadcast(const af::AscNodePtr &node) {
  return node != nullptr && optimize::ScheduleUtils::IsBroadcast(node) &&
         !optimize::ScheduleUtils::IsScalarBroadcastNode(node);
}

// Collect a Broadcast and all of its data ancestors. The unaligned template keeps this whole
// region 32B aligned and only compacts nodes after the Broadcast.
void CollectBroadcastInputRegion(const af::NodePtr &node, std::set<af::NodePtr> &region) {
  if (node == nullptr || !region.insert(node).second) {
    return;
  }
  for (const auto &in_node : node->GetInDataNodes()) {
    CollectBroadcastInputRegion(in_node, region);
  }
}
}  // namespace

namespace optimize {

std::string UnalignedTemplate::GenName(const std::string &general_case_name) {
  return general_case_name + "_unaligned";
}

bool UnalignedTemplate::NeedRemovePad(const af::AscNodePtr &node) {
  // 如果是非scalar的Broadcast节点，直接插RemovePad，结束循环
  if (ScheduleUtils::IsBroadcast(node) && !ScheduleUtils::IsScalarBroadcastNode(node)) {
    return true;
  }
  if (ScheduleUtils::IsLoad(node) && node->GetInDataNodesSize() == 1UL && node->GetOutDataNodesSize() > 0UL) {
    // 判断Load是否是非连续的
    const auto &repeats = node->outputs[0].attr.repeats;
    const auto &strides = node->outputs[0].attr.strides;
    return !ScheduleUtils::IsContinuesStrides(repeats, strides);
  }
  return false;
}

namespace {
// workspace 节点：Workspace 算子，或带数据消费者的 Output（图内中间缓冲，并非图输出）。
// workspace 两侧的布局由跨子图的写入方决定，本子图内无法保证一致，Store 连通域触及即视为坏点。
bool IsWorkspaceBuffer(const af::AscNodePtr &node) {
  return af::ops::IsOps<af::ascir_op::Workspace>(node) ||
         (af::ops::IsOps<af::ascir_op::Output>(node) && node->GetOutDataNodesSize() != 0UL);
}

// 从 Store 出发沿输入边与输出边双向 BFS，返回域内首次触及的坏点（Reduce 或 workspace），未触及时返回 nullptr。
// 撞墙点（NeedRemovePad 为真的非 scalar Broadcast / 非连续 Load）不沿输入边向上游扩展，上游保持对齐；
// 其输出边的全部消费者仍属于同一域：RemovePad 插入后所有消费者读的是同一紧凑张量，必须同域共命运。
// Reduce 的对齐要求会经 BackPropagate 横向传染到兄弟输入，拓扑上无法区分安全的多跳形态，
// 因此域内任一节点触及 Reduce 即视为整域被污染。
af::AscNodePtr FindBadNodeInStoreDomain(const af::AscNodePtr &store, std::set<af::NodePtr> &visited) {
  std::queue<af::NodePtr> pending;
  pending.push(store);
  visited.insert(store);
  while (!pending.empty()) {
    const auto node = pending.front();
    pending.pop();
    const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
    if (asc_node == nullptr) {
      continue;
    }
    if (IsWorkspaceBuffer(asc_node) || ScheduleUtils::IsReduce(asc_node)) {
      return asc_node;
    }
    if (ScheduleUtils::IsIOBuffer(node)) {
      continue;
    }
    if (!UnalignedTemplate::NeedRemovePad(asc_node)) {
      for (const auto &in_node : asc_node->GetInDataNodes()) {
        if (in_node != nullptr && visited.insert(in_node).second) {
          pending.push(in_node);
        }
      }
    }
    for (const auto &out_node : asc_node->GetOutDataNodes()) {
      if (out_node != nullptr && visited.insert(out_node).second) {
        pending.push(out_node);
      }
    }
  }
  return nullptr;
}
}  // namespace

bool UnalignedTemplate::HasBadNodeInStoreDomain(const af::AscGraph &graph) {
  std::set<af::NodePtr> visited;
  std::string store_names;
  for (const auto &node : graph.GetAllNodes()) {
    const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
    if (asc_node == nullptr || !ScheduleUtils::IsStore(asc_node)) {
      continue;
    }
    if (visited.count(node) == 0UL) {
      const auto bad_node = FindBadNodeInStoreDomain(asc_node, visited);
      if (bad_node != nullptr) {
        GELOGI("Graph[%s], Store[%s] domain reaches %s[%s], skip unaligned template.", graph.GetName().c_str(),
               asc_node->GetNamePtr(), bad_node->GetTypePtr(), bad_node->GetNamePtr());
        return true;
      }
    }
    if (!store_names.empty()) {
      store_names += ", ";
    }
    store_names += asc_node->GetNamePtr();
  }
  GELOGD("Graph[%s], all stores [%s] are free of Reduce and workspace, allow unaligned template.",
         graph.GetName().c_str(), store_names.c_str());
  return false;
}

// 手工注释：这种方式不能存在R轴切分，因为RA一起切会两层循环无法removepad后直接合并。
// 考虑已经排除了ws存在的场景，所以R轴分核不会触发。
// 普通双切分模板由于在reduce后接brc或者多输入节点时会切ws，所以也会被过滤掉，只剩下重计算模板会有R轴切分情况了，故排除。
bool UnalignedTemplate::IsNormRecomputeTemplate(const af::AscGraph &graph) {
  const bool is_norm_recompute = graph.GetName().find(kNormRecomputeNameSuffix) != std::string::npos;
  if (is_norm_recompute) {
    GELOGI("Graph[%s] belongs to NormRecompute template, skip unaligned template.", graph.GetName().c_str());
  }
  return is_norm_recompute;
}

Status UnalignedTemplate::UnAlignVectorizedStrides(const af::AscNodePtr &node) {
  GELOGD("Calc un-alignment vectorized strides for node: %s[%s]", node->GetTypePtr(), node->GetNamePtr());
  for (const auto &output_attr : node->outputs()) {
    GE_CHECK_NOTNULL(output_attr);
    auto &attr = output_attr->attr;
    std::vector<af::Expression> vector_repeats;
    GE_ASSERT_SUCCESS(ScheduleUtils::GetVectorRepeats(attr.repeats, attr.axis, attr.vectorized_axis, vector_repeats));
    GE_ASSERT_EQ(vector_repeats.size(), attr.vectorized_strides.size());
    af::Expression size_product = af::sym::kSymbolOne;
    for (int64_t i = static_cast<int64_t>(attr.vectorized_strides.size()) - 1; i >= 0; i--) {
      // 如果vector_strides不是0，说明要么repeat不是1，要么是非连续写，此时stride需要改为乘积
      if (attr.vectorized_strides[i] != af::sym::kSymbolZero) {
        attr.vectorized_strides[i] = size_product;
      }
      size_product = size_product * vector_repeats[i];
    }
  }
  return af::SUCCESS;
}

Status UnalignedTemplate::ReverseDfsUnAlignNode(af::AscGraph &impl_graph, const af::NodePtr &ge_node,
                                                std::set<af::NodePtr> &visited_nodes) {
  // 这些节点不需要对齐
  if (ScheduleUtils::IsIOBuffer(ge_node) || ScheduleUtils::IsRemovePad(ge_node)) {
    return af::SUCCESS;
  }
  const auto &node = std::dynamic_pointer_cast<af::AscNode>(ge_node);
  if (visited_nodes.find(node) != visited_nodes.end()) {
    return af::SUCCESS;
  }
  visited_nodes.insert(node);
  // step3: 判断是否需要插入RemovePad，如果需要则插入RemovePad并结束
  if (NeedRemovePad(node)) {
    af::AscNodePtr remove_pad_node = nullptr;
    GE_WARN_ASSERT(ScheduleUtils::AddRemovePadAfter(impl_graph, node, remove_pad_node) == af::SUCCESS);
    GE_WARN_ASSERT(UnAlignVectorizedStrides(remove_pad_node) == af::SUCCESS);
    visited_nodes.insert(remove_pad_node);
    return af::SUCCESS;
  }
  // step4: 如果不需要插入RemovePad，则还原不对齐的vector_strides
  GE_WARN_ASSERT(UnAlignVectorizedStrides(node) == af::SUCCESS);
  for (const auto &in_node : node->GetInDataNodes()) {
    GE_WARN_ASSERT(ReverseDfsUnAlignNode(impl_graph, in_node, visited_nodes) == af::SUCCESS);
  }
  return af::SUCCESS;
}

bool UnalignedTemplate::HasSharedUnalignConflict(const af::AscGraph &graph) {
  // The unaligned template keeps the Broadcast input region aligned and compacts everything
  // downstream of a Broadcast. If a node inside that region is also consumed outside it, the
  // same buffer would have to be both aligned (for the Broadcast) and compact (for the other
  // path). ReverseDfsUnAlignNode would compact the shared node in place through the outside
  // path, while the Broadcast still reads it with the aligned stride, producing wrong rows.
  std::set<af::NodePtr> broadcast_input_region;
  for (const auto &node : graph.GetAllNodes()) {
    if (IsNonScalarBroadcast(node)) {
      CollectBroadcastInputRegion(node, broadcast_input_region);
    }
  }
  for (const auto &node : broadcast_input_region) {
    const auto asc_node = std::dynamic_pointer_cast<af::AscNode>(node);
    if (asc_node == nullptr || ScheduleUtils::IsIOBuffer(node) || ScheduleUtils::IsRemovePad(node)) {
      continue;
    }
    // NeedRemovePad() returns true for non-scalar Broadcast and non-continuous Load: the reverse
    // DFS inserts a RemovePad and keeps them aligned. A Broadcast with more than one output is
    // treated as non-scalar there (IsScalarBroadcastNode requires exactly one output), so any
    // Broadcast that can also be consumed outside the region is protected and skipped here.
    if (NeedRemovePad(asc_node)) {
      continue;
    }
    for (const auto &out_node : node->GetOutDataNodes()) {
      if (out_node != nullptr && broadcast_input_region.count(out_node) == 0UL) {
        GELOGI("Node %s[%s] in Broadcast input region has consumer %s[%s] outside; skip unaligned template.",
               asc_node->GetTypePtr(), asc_node->GetNamePtr(), out_node->GetTypePtr(), out_node->GetNamePtr());
        return true;
      }
    }
  }
  return false;
}

/**
 * 在optimized graph基础上，对已经对齐到32B的vector_stride进行还原。具体逻辑如下：
 * 1. broadcast以及broadcast之前的节点尾轴正常对齐，broadcast之后的节点尾轴不做32B对齐。
 * 2. 在broadcast之后新增一个RemovePad节点，其输出也不做32B对齐。
 * 3. 若整个TilingCase中没有broadcast，则表示原TilingCase中存在的Broadcast因为冗余被消除了，此时所有节点都不做32B对齐。
 *
 * 处理逻辑如下：先找到所有的output节点，然后倒序遍历，逐节点还原vector_strides，若遇到brc则停止，并在其后插入RemovePad节点。
 */
af::Status UnalignedTemplate::Generate(const af::AscGraph &origin_graph,
                                       [[maybe_unused]] const af::AscGraph &based_case, af::AscGraph &new_case) {
  if (!ScheduleUtils::NotNeedAlignVectorStride(origin_graph) || HasSharedUnalignConflict(origin_graph) ||
      HasBadNodeInStoreDomain(origin_graph) || IsNormRecomputeTemplate(origin_graph)) {
    GELOGD("No need to generate unaligned template for TilingCase: %s", origin_graph.GetName().c_str());
    return af::FAILED;
  }
  // step1: 收集所有的Store节点，因为Output只有1个输入且必定是Store
  std::vector<af::NodePtr> store_nodes;
  for (const auto &node : new_case.GetAllNodes()) {
    if (ScheduleUtils::IsStore(node)) {
      store_nodes.push_back(node);
    }
  }

  std::set<af::NodePtr> visited_nodes;
  // step2: 从Store节点倒序遍历，output节点本身不需要取消对齐
  GE_CHECK_GE(store_nodes.size(), 1UL);
  size_t continues_store_cnt = 0UL;
  // 此处如果有Concat，则必为小尾轴case，需要进行连续处理
  // 只判断Store会因为Concat改变了shape导致误判，所以加此判断
  for (const auto &node : store_nodes) {
    const auto &src_nodes = node->GetInDataNodes();
    const auto connect_to_concat = (!src_nodes.empty()) && (src_nodes.at(0U)->GetType() == af::ascir_op::Concat::Type);
    if ((!connect_to_concat) && ScheduleUtils::IsContinuesVecStrides(std::dynamic_pointer_cast<af::AscNode>(node))) {
      GELOGD("Graph[%s] Node[%s] is continuous.", new_case.GetName().c_str(), node->GetNamePtr());
      continues_store_cnt++;
      continue;
    }
    GE_WARN_ASSERT(ReverseDfsUnAlignNode(new_case, node, visited_nodes) == af::SUCCESS);
  }
  if (continues_store_cnt == store_nodes.size()) {
    GELOGD("Graph[%s] is continuous, do not need to generate un-aligned tiling case.", new_case.GetName().c_str());
    return af::FAILED;
  }
  GE_ASSERT_SUCCESS(ScheduleUtils::TopologicalSorting(new_case));
  visited_nodes.clear();
  return af::SUCCESS;
}

bool UnalignedTemplate::NeedDropBasedCase([[maybe_unused]] const af::AscGraph &origin_graph,
                                          [[maybe_unused]] const af::AscGraph &based_case,
                                          const af::AscGraph &new_case) {
  // 场景1：有Concat节点并且没有RemovePad节点，此时一定是Concat小尾轴场景，所以一定走非对齐模板
  const auto has_concat_node = ScheduleUtils::FindFirstNodeOfType<af::ascir_op::Concat>(new_case) != nullptr;
  const auto has_remove_pad_node = ScheduleUtils::FindFirstNodeOfType<af::ascir_op::RemovePad>(new_case) != nullptr;
  if (has_concat_node && (!has_remove_pad_node)) {
    GELOGI("[%s] has concat node, and unaligned graph does not have RemovePad", new_case.GetName().c_str());
    return true;
  }

  // 场景2：静态shape，尾轴小于32B，一定走非对齐模板
  const auto store_node = ScheduleUtils::FindFirstNodeOfType<af::ascir_op::Store>(new_case);
  if (ScheduleUtils::IsTailAxisLessThan(store_node, kAlignWidth)) {
    GELOGI("Graph[%s] Store[%s] tail axis size < %u Bytes.", new_case.GetName().c_str(), store_node->GetNamePtr(),
           kAlignWidth);
    return true;
  }

  return false;
}

}  // namespace optimize
