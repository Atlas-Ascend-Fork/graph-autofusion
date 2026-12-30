/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "split_combine_pass.h"

#include <algorithm>
#include <map>
#include <set>
#include <vector>

#include "ascir_ops.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "optimize/schedule_utils.h"

namespace optimize {
namespace {

Status GetSplitNodeIndex(const af::AscNodePtr &node, int64_t &index_value) {
  GE_ASSERT_SUCCESS(ScheduleUtils::GetNodeIrAttrValue(node, "index", index_value));
  return af::SUCCESS;
}

bool SplitIndexCompare(const af::AscNodePtr &a, const af::AscNodePtr &b) {
  int64_t index_a = -1L;
  int64_t index_b = -1L;
  // index 缺失时返回 -1，两节点同为 -1 会让比较器失去严格弱序（std::sort 行为未定义）。
  // 排序前已用 CheckAscSplitIrAttrValidity 保证 index >= 0，这里再兜底断言。
  GE_ASSERT_TRUE(GetSplitNodeIndex(a, index_a) == af::SUCCESS && index_a >= 0L, "split node %s has no valid index",
                 a->GetName().c_str());
  GE_ASSERT_TRUE(GetSplitNodeIndex(b, index_b) == af::SUCCESS && index_b >= 0L, "split node %s has no valid index",
                 b->GetName().c_str());
  return index_a < index_b;
}

// 校验每个旧 Split 的 ir_attr index 合法（>=0），并校验 index 集合恰为 0..n-1 无重复；
// 否则新 Split 的输出下标与旧 index 的对应关系失真（不是报错就是静默接错输出）。
Status CheckAscSplitIrAttrValidity(const std::vector<af::AscNodePtr> &nodes_lists) {
  if (nodes_lists.empty()) {
    return af::SUCCESS;
  }
  std::set<int64_t> index_set;
  for (const auto &node : nodes_lists) {
    int64_t index_value = -1L;
    GE_ASSERT_SUCCESS(GetSplitNodeIndex(node, index_value));
    GE_ASSERT_TRUE(index_value >= 0L, "split node %s has invalid index %ld", node->GetName().c_str(), index_value);
    GE_ASSERT_TRUE(index_set.insert(index_value).second, "split node %s has duplicate index %ld",
                   node->GetName().c_str(), index_value);
    // 旧 Split 必须是单输出，否则 ReplaceNodesDataAnchors 按节点给的 outputs_map 会错位
    GE_ASSERT_TRUE(node->GetAllOutDataAnchorsSize() == 1U, "split node %s should have single output, but has %u",
                   node->GetName().c_str(), node->GetAllOutDataAnchorsSize());
    GELOGI("split ascir node %s has split_index: %ld", node->GetName().c_str(), index_value);
  }
  GE_ASSERT_TRUE(static_cast<int64_t>(index_set.size()) == *index_set.rbegin() + 1L,
                 "split index is not continuous [0, %zu)", index_set.size());
  return af::SUCCESS;
}

// 统计每个 Load 直连的 Split 数；断言 Split 的直接输入必须是 Load（后端契约）
Status GetSplitInfos(const af::AscGraph &graph, std::map<af::AscNodePtr, uint32_t> &connect_split_load_nodes) {
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetType() != af::ascir_op::Split::Type) {
      continue;
    }
    const auto in_anchor = node->GetInDataAnchor(0);
    GE_ASSERT_NOTNULL(in_anchor);
    const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(peer_out_anchor);
    const auto peer_out_node = std::dynamic_pointer_cast<af::AscNode>(peer_out_anchor->GetOwnerNode());
    GE_ASSERT_NOTNULL(peer_out_node);
    GE_ASSERT_TRUE(peer_out_node->GetType() == af::ascir_op::Load::Type);
    ++connect_split_load_nodes[peer_out_node];
  }
  return af::SUCCESS;
}

// 新建一个 out_num 输出的 Split 节点
af::AscNodePtr CreateSplitNode(af::AscGraph &graph, const af::AscNodePtr &load_node, uint32_t out_num) {
  af::ascir_op::Split op(("Split_Combine_" + load_node->GetName()).c_str());
  op.InstanceOutputy(out_num);
  return graph.AddNode(op);
}

Status CreateNewSplitNodeAndModifyEdge(af::AscGraph &graph, const af::AscNodePtr &load_node, uint32_t out_num) {
  std::vector<af::AscNodePtr> old_nodes_lists;
  std::vector<int32_t> outputs_map;
  const auto b_node = CreateSplitNode(graph, load_node, out_num);
  GE_ASSERT_NOTNULL(b_node);

  const auto load_outdata_anchor = load_node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(load_outdata_anchor);
  for (const auto &peer_in_data_anchor : load_outdata_anchor->GetPeerInDataAnchorsPtr()) {
    const auto peer_node = std::dynamic_pointer_cast<af::AscNode>(peer_in_data_anchor->GetOwnerNode());
    if (peer_node != nullptr && peer_node->GetType() == af::ascir_op::Split::Type) {
      old_nodes_lists.push_back(peer_node);
    }
  }
  GE_ASSERT_TRUE(old_nodes_lists.size() == out_num, "split count mismatch: %zu != %u", old_nodes_lists.size(), out_num);

  GE_ASSERT_SUCCESS(CheckAscSplitIrAttrValidity(old_nodes_lists));
  std::sort(old_nodes_lists.begin(), old_nodes_lists.end(), SplitIndexCompare);

  int32_t output_index = 0;
  for (const auto &old_split : old_nodes_lists) {
    outputs_map.push_back(output_index);
    // 整 struct 拷贝输出 tensor 属性（含 axis/repeats/strides/dtype/vectorized_*）
    b_node->outputs[static_cast<size_t>(output_index)].attr = old_split->outputs[0].attr;
    GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveEdge(load_node->GetOutDataAnchor(0), old_split->GetInDataAnchor(0)));
    ++output_index;
  }

  // ReplaceNodesDataAnchors 形参是 NodePtr 列表，AscNodePtr 不能直接转发（无隐式转换的 vector）
  std::vector<af::NodePtr> new_nodes_lists = {b_node};
  std::vector<af::NodePtr> old_nodes_lists_node_ptr;
  for (const auto &old_split : old_nodes_lists) {
    old_nodes_lists_node_ptr.push_back(old_split);
  }
  std::vector<int32_t> inputs_map;
  GE_ASSERT_GRAPH_SUCCESS(
      af::GraphUtils::ReplaceNodesDataAnchors(new_nodes_lists, old_nodes_lists_node_ptr, inputs_map, outputs_map));
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::AddEdge(load_node->GetOutDataAnchor(0), b_node->GetInDataAnchor(0)));
  b_node->attr.sched = load_node->attr.sched;

  auto compute_graph = b_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  for (const auto &del_node : old_nodes_lists) {
    GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveNodeWithoutRelink(compute_graph, del_node));
  }
  return af::SUCCESS;
}
}  // namespace

Status SplitCombineForBackend(af::AscGraph &graph) {
  std::map<af::AscNodePtr, uint32_t> connect_split_load_nodes;
  GE_ASSERT_SUCCESS(GetSplitInfos(graph, connect_split_load_nodes));
  if (connect_split_load_nodes.empty()) {
    return af::SUCCESS;
  }

  for (const auto &load_node_info : connect_split_load_nodes) {
    if (load_node_info.second > 1U) {
      GE_ASSERT_SUCCESS(CreateNewSplitNodeAndModifyEdge(graph, load_node_info.first, load_node_info.second));
    }
  }

  // 仅做纯拓扑重排（对齐 GE asc_adapt::TopologicalSorting 的按 op id 序）；
  // 不调用 ScheduleUtils::TopologicalSorting：它带 HoistInvariantLoads/LoopGroup 规则，
  // 此处所有图优化 pass 都已跑完，重复做规则排序可能把已外提的 Load/loop group 重新打散。
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  GE_ASSERT_GRAPH_SUCCESS(compute_graph->TopologicalSorting());
  return af::SUCCESS;
}
}  // namespace optimize
