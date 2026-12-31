/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cse_pass.h"

#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ascir_ops.h"
#include "common_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/type_utils.h"
#include "node_utils.h"
#include "optimize/graph_pass/pass_utils.h"
#include "optimize/schedule_utils.h"

namespace optimize {
namespace {

// 按 OpDesc ID 升序排序，保证 CSE 沿拓扑序消除、保留拓扑最早节点
struct NodePtrCompare {
  bool operator()(const af::AscNodePtr &a, const af::AscNodePtr &b) const {
    GE_ASSERT_NOTNULL(a->GetOpDescBarePtr());
    GE_ASSERT_NOTNULL(b->GetOpDescBarePtr());
    return a->GetOpDescBarePtr()->GetId() < b->GetOpDescBarePtr()->GetId();
  }
};

struct CandidateNodes {
  std::set<af::AscNodePtr, NodePtrCompare> sorted_nodes;
  std::unordered_set<af::AscNodePtr> candidate_nodes_set;
  void InsertCandidate(const af::AscNodePtr &node) {
    if (candidate_nodes_set.insert(node).second) {
      GELOGD("Node %s is candidate of CSE.", node->GetNamePtr());
      sorted_nodes.insert(node);
    }
  }
};

void AppendCseKeySched(const af::AscNodePtr &node, std::stringstream &ss) {
  if (node->GetType() == af::ascir_op::Output::Type) {
    return;
  }
  ss << "-sched-" << node->attr.sched.loop_axis << "-";
  for (const auto axis_id : node->attr.sched.axis) {
    ss << axis_id << ",";
  }
  ss << "-" << static_cast<int32_t>(node->attr.sched.exec_condition) << "-";
}

void AppendCseKeyDataInputs(const af::AscNodePtr &node, std::stringstream &ss) {
  ss << "-data-inputs-";
  for (size_t i = 0U; i < node->GetAllInDataAnchorsSize(); ++i) {
    const auto in_anchor = node->GetInDataAnchor(i);
    if (in_anchor == nullptr) {
      continue;
    }
    const auto src_anchor = in_anchor->GetPeerOutAnchor();
    if (src_anchor == nullptr) {
      ss << in_anchor->GetIdx() << "-null-";
    } else {
      ss << in_anchor->GetIdx() << "-" << src_anchor->GetOwnerNode()->GetName() << "-" << src_anchor->GetIdx() << "-";
    }
  }
}

void AppendCseKeyOutputs(const af::AscNodePtr &node, std::stringstream &ss) {
  ss << "-tensor-outputs-";
  for (size_t i = 0U; i < node->GetAllOutDataAnchorsSize(); ++i) {
    const auto &tensor_attr = node->outputs[i].attr;
    ss << "-" << ascgen_utils::VectorToStr(tensor_attr.axis) << "-";
    ss << "-" << ascgen_utils::VectorToStr(tensor_attr.repeats) << "-";
    ss << "-" << ascgen_utils::VectorToStr(tensor_attr.strides) << "-";
    ss << "-" << af::TypeUtils::DataTypeToSerialString(tensor_attr.dtype) << "-";
    ss << "-" << ascgen_utils::VectorToStr(tensor_attr.vectorized_axis) << "-";
    ss << "-" << ascgen_utils::VectorToStr(tensor_attr.vectorized_strides) << "-";
  }
}

// ir_attr 通用序列化：覆盖 Load offset / Gather axis / Scalar value / Split index，以及 LeakyRelu 的 negative_slope、
// Axpy 的 alpha 等所有 ir_attr 字段（GetAllAttrsStr 只序列化普通 attr store，不覆盖 ir_attr 这个 attr group）
void AppendCseKeyIrAttr(const af::AscNodePtr &node, std::stringstream &ss) {
  if (node->attr.ir_attr == nullptr) {
    return;
  }
  ascendc_ir::proto::AscIrAttrDef asc_ir_attr_def;
  (void)node->attr.ir_attr->Serialize(asc_ir_attr_def);
  if (asc_ir_attr_def.attr().empty()) {
    return;
  }
  ss << "-ir-attr-";
  for (const auto &pair : asc_ir_attr_def.attr()) {
    ss << pair.first << "=" << pair.second.ShortDebugString() << ";";
  }
}

void AppendCseKeyControlInputs(const af::AscNodePtr &node, std::stringstream &ss) {
  ss << "-control-inputs-";
  std::set<std::string> control_in_node_names;
  for (const auto &src_node : node->GetInControlNodes()) {
    control_in_node_names.insert(src_node->GetName());
  }
  for (const auto &name : control_in_node_names) {
    ss << name << "-";
  }
}

Status GetCseKey(const af::AscNodePtr &node, std::string &key) {
  std::stringstream ss;
  ss << node->GetType();
  AppendCseKeySched(node, ss);
  AppendCseKeyDataInputs(node, ss);
  AppendCseKeyOutputs(node, ss);
  AppendCseKeyIrAttr(node, ss);
  GELOGD("Generating partial CSE key(%s) for node(%s)", ss.str().c_str(), node->GetName().c_str());
  AppendCseKeyControlInputs(node, ss);
  ss << "attrs-" << af::AttrUtils::GetAllAttrsStr(node->GetOpDesc());
  key = ss.str();
  return af::SUCCESS;
}

Status CollectPeerCandidateNodesWithType(
    const af::OutDataAnchor *const out_data_anchor, const std::unordered_map<af::AscNodePtr, size_t> &nodes_2_topo_idx,
    std::map<std::string, std::map<size_t, af::AscNodePtr>> &node_types_to_ordered_nodes) {
  for (const auto &peer_in_data_anchor : out_data_anchor->GetPeerInDataAnchors()) {
    // GetOwnerNode 返回 af::NodePtr，这里必须转回 af::AscNodePtr（容器 key 类型），
    // 对齐 bool_select_cast_elimination_pass.cpp 的 dynamic_pointer_cast 用法。
    const auto peer_in_node = std::dynamic_pointer_cast<af::AscNode>(peer_in_data_anchor->GetOwnerNode());
    GE_ASSERT_NOTNULL(peer_in_node);
    const auto &node_type = peer_in_node->GetType();
    // GE 构图不会存在写相同内存块的多个 store，且后端不支持 store/output 输出多引用，故 CSE 不消除 store/output
    if (node_type == af::ascir_op::Output::Type || node_type == af::ascir_op::Store::Type) {
      continue;
    }
    const auto iter = nodes_2_topo_idx.find(peer_in_node);
    GE_ASSERT_TRUE(iter != nodes_2_topo_idx.cend());
    node_types_to_ordered_nodes[node_type].emplace(iter->second, peer_in_node);
  }
  return af::SUCCESS;
}

Status CollectCandidate(const af::AscNodePtr &node, const std::unordered_map<af::AscNodePtr, size_t> &nodes_2_topo_idx,
                        CandidateNodes &candidate_nodes) {
  std::map<std::string, std::map<size_t, af::AscNodePtr>> node_type_2_nodes;
  for (const auto out_data_anchor : node->GetAllOutDataAnchorsPtr()) {
    GE_ASSERT_NOTNULL(out_data_anchor);
    if (out_data_anchor->GetPeerInDataNodesSize() < 2U) {
      continue;
    }
    GE_ASSERT_SUCCESS(CollectPeerCandidateNodesWithType(out_data_anchor, nodes_2_topo_idx, node_type_2_nodes));

    for (const auto &type_2_nodes : node_type_2_nodes) {
      if (type_2_nodes.second.size() < 2U) {
        continue;
      }
      GELOGD("Node %s output %d has %zu sibling of type %s.", node->GetNamePtr(), out_data_anchor->GetIdx(),
             type_2_nodes.second.size(), type_2_nodes.first.c_str());
      for (const auto &candidate : type_2_nodes.second) {
        candidate_nodes.InsertCandidate(candidate.second);
      }
    }
    node_type_2_nodes.clear();
  }
  return af::SUCCESS;
}

Status NodeElimination(const af::AscGraph &graph, const af::AscNodePtr &node_to_replace,
                       const af::AscNodePtr &node_to_elimination) {
  std::vector<int32_t> output_map(node_to_elimination->GetAllOutDataAnchorsSize());
  for (size_t i = 0U; i < node_to_elimination->GetAllOutDataAnchorsSize(); ++i) {
    output_map[i] = static_cast<int32_t>(i);
  }

  GE_ASSERT_TRUE(
      af::GraphUtils::ReplaceNodeAnchors(node_to_replace, node_to_elimination, {}, output_map) == af::GRAPH_SUCCESS,
      "Replace node:%s(%s)'s anchor by node:%s(%s) failed", node_to_elimination->GetName().c_str(),
      node_to_elimination->GetType().c_str(), node_to_replace->GetName().c_str(), node_to_replace->GetType().c_str());

  af::NodeUtils::UnlinkAll(*node_to_elimination);
  auto owner_graph = node_to_elimination->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_graph);
  GE_ASSERT_TRUE(af::GraphUtils::RemoveNodeWithoutRelink(owner_graph, node_to_elimination) == af::GRAPH_SUCCESS,
                 "Remove node:%s(%s) without relink in graph:%s failed", node_to_elimination->GetName().c_str(),
                 node_to_elimination->GetType().c_str(), graph.GetName().c_str());
  GELOGI("Remove node %s by the CSE process, replace it with node %s", node_to_elimination->GetName().c_str(),
         node_to_replace->GetName().c_str());
  return af::SUCCESS;
}

Status CandidateNodesElimination(const af::AscGraph &graph,
                                 const std::unordered_map<af::AscNodePtr, size_t> &nodes_2_topo_idx,
                                 CandidateNodes &candidate_nodes) {
  std::unordered_map<std::string, af::AscNodePtr> keys_to_node;
  bool has_removed_node = false;
  while (!candidate_nodes.sorted_nodes.empty()) {
    const auto node = *(candidate_nodes.sorted_nodes.begin());
    candidate_nodes.sorted_nodes.erase(node);
    std::string key;
    GELOGD("Generating CSE key for node %s", node->GetName().c_str());
    GE_ASSERT_SUCCESS(GetCseKey(node, key));
    GELOGD("Generated CSE key for node %s", node->GetName().c_str());
    GE_ASSERT_TRUE(!key.empty(), "CSE key of node %s is empty", node->GetName().c_str());
    auto iter = keys_to_node.find(key);
    if (iter == keys_to_node.cend()) {
      keys_to_node[key] = node;
      continue;
    }

    if (node->GetAllOutDataAnchorsSize() != iter->second->GetAllOutDataAnchorsSize()) {
      GELOGW("The node %s and %s have the same CSE key, but different output anchor count, skip fusing them",
             iter->second->GetName().c_str(), node->GetName().c_str());
      continue;
    }

    GE_ASSERT_SUCCESS(NodeElimination(graph, iter->second, node));
    has_removed_node = true;
    GE_ASSERT_SUCCESS(CollectCandidate(iter->second, nodes_2_topo_idx, candidate_nodes));
  }
  if (has_removed_node) {
    GELOGI("CSE Pass changed graph %s", graph.GetName().c_str());
  }
  return af::SUCCESS;
}

Status AddToCandidateListIfScalar(const af::AscNodePtr &node, CandidateNodes &candidate_nodes) {
  if (node->GetType() != af::ascir_op::Scalar::Type) {
    return af::SUCCESS;
  }
  candidate_nodes.InsertCandidate(node);
  return af::SUCCESS;
}

Status CommonSubexpressionElimination(af::AscGraph &graph) {
  std::unordered_map<af::AscNodePtr, size_t> nodes_2_topo_idx;
  CandidateNodes candidate_nodes;
  for (const auto &node : graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node->GetOpDescBarePtr());
    nodes_2_topo_idx.emplace(node, node->GetOpDescBarePtr()->GetId());
    // 做 CSE 优化前先把相同 value 的 scalar 收集到候选，便于消除 scalar 后继节点拥有共同输入做 CSE
    GE_ASSERT_SUCCESS(AddToCandidateListIfScalar(node, candidate_nodes));
  }

  for (const auto &node : graph.GetAllNodes()) {
    GE_ASSERT_SUCCESS(CollectCandidate(node, nodes_2_topo_idx, candidate_nodes));
  }

  GE_ASSERT_SUCCESS(CandidateNodesElimination(graph, nodes_2_topo_idx, candidate_nodes));
  return af::SUCCESS;
}
}  // namespace

Status CsePass::RunPass(af::AscGraph &graph) {
  GE_ASSERT_SUCCESS(CommonSubexpressionElimination(graph));
  GELOGI("Graph %s completed CSE optimization successfully.", graph.GetName().c_str());
  return af::SUCCESS;
}
}  // namespace optimize
