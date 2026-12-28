/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cyclic_external_lift_pass.h"

#include <set>
#include <string>
#include <vector>

#include "broadcast_view_utils.h"
#include "common_utils.h"
#include "ascir_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/type_utils.h"

namespace optimize {
namespace {
Status GetBroadcastAxis(const AscGraph &graph, std::set<int64_t> &broadcast_axis) {
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetType() != af::ascir_op::Broadcast::Type) {
      continue;
    }
    // 不支持中间Broadcast的场景
    NodePtr peer_node = node;
    NodePtr cur_node = node;
    while ((peer_node->GetType() == af::ascir_op::Broadcast::Type) ||
           (peer_node->GetType() == af::ascir_op::Cast::Type)) {
      if (GetPeerOutNodeSafe(cur_node, peer_node, 0) != SUCCESS) {
        GELOGI("Graph %s does not support CyclicExternalLift because a broadcast node is not at the beginning.",
               graph.GetName().c_str());
        return FAILED;
      }
      cur_node = peer_node;
    }
    if ((peer_node->GetType() != af::ascir_op::Load::Type) && (peer_node->GetType() != af::ascir_op::Gather::Type)) {
      GELOGI("Graph %s does not support CyclicExternalLift because a broadcast node is not at the beginning.",
             graph.GetName().c_str());
      return FAILED;
    }
    // 广播输入节点为UbScalar时，也不做循环外提
    AscTensorAttr *output_tensor_attr = nullptr;
    GE_ASSERT_SUCCESS(GetOutputTensorAttr(peer_node, output_tensor_attr));
    if (IsUbScalar(output_tensor_attr->repeats)) {
      GELOGI("Graph %s does not support CyclicExternalLift because the broadcast node's input is a UB scalar.",
             graph.GetName().c_str());
      return FAILED;
    }
    // 收集广播链上所有 Broadcast 节点的广播轴(等价 GE BackendUtils::BackSteppingViewOp)
    cur_node = node;
    while (cur_node != peer_node) {
      if (cur_node->GetType() == af::ascir_op::Broadcast::Type) {
        std::vector<int64_t> axes;
        GE_ASSERT_SUCCESS(GetAllBroadcastAxes(cur_node, axes));
        broadcast_axis.insert(axes.begin(), axes.end());
      }
      NodePtr next_node;
      GE_ASSERT_SUCCESS(GetPeerOutNodeSafe(cur_node, next_node, 0));
      cur_node = next_node;
    }
  }
  if (broadcast_axis.empty()) {
    GELOGI("Graph %s has no broadcast node.", graph.GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status GetBroadcastAxisIndexAndRepeats(const AscGraph &graph, const std::set<int64_t> &broadcast_axis,
                                       std::set<size_t> &axis_index, std::vector<Expression> &graph_repeats) {
  const auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  const auto graph_attr = compute_graph->GetAttrsGroup<af::AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  auto index = 0;
  for (const auto &axis_info : graph_attr->axis) {
    auto it = broadcast_axis.find(axis_info->id);
    if (it != broadcast_axis.end()) {
      axis_index.insert(index);
    }
    graph_repeats.push_back(axis_info->size);
    index++;
  }
  GE_ASSERT_TRUE(broadcast_axis.size() == axis_index.size());
  return SUCCESS;
}

Status GetViewOpSpecialIndex(const AscGraph &graph, const std::vector<Expression> &graph_repeats,
                             std::set<size_t> &special_index) {
  for (const auto &node : graph.GetAllNodes()) {
    if ((node->GetType() == af::ascir_op::Data::Type) || (node->GetType() == af::ascir_op::Scalar::Type) ||
        (node->GetType() == af::ascir_op::Output::Type) || (node->GetType() == af::ascir_op::Broadcast::Type) ||
        (node->GetType() == af::ascir_op::Load::Type) || (node->GetType() == af::ascir_op::Cast::Type) ||
        (node->GetType() == af::ascir_op::Gather::Type)) {
      continue;
    }
    auto asc_node_op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(asc_node_op_desc);
    for (auto &output_desc : asc_node_op_desc->GetAllOutputsDescPtr()) {
      GE_ASSERT_NOTNULL(output_desc);
      auto output_desc_tensor_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      GE_ASSERT_NOTNULL(output_desc_tensor_attr);
      GE_ASSERT_TRUE(graph_repeats.size() == output_desc_tensor_attr->repeats.size());
      for (size_t i = 0U; i < graph_repeats.size(); ++i) {
        if (graph_repeats[i] != output_desc_tensor_attr->repeats[i]) {
          special_index.insert(i);
        }
      }
    }
  }
  return SUCCESS;
}

bool IsDtypeNotSupport(const AscGraph &graph, af::DataType &output_dtype) {
  bool is_not_support = false;
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetType() != af::ascir_op::Store::Type) {
      continue;
    }
    AscTensorAttr *output_tensor_attr = nullptr;
    GE_ASSERT_SUCCESS(GetOutputTensorAttr(node, output_tensor_attr));
    output_dtype = output_tensor_attr->dtype;
    std::vector<af::DataType> input_dtypes;
    std::vector<af::DataType> expect_output_dtypes;
    expect_output_dtypes.push_back(output_dtype);
    input_dtypes.push_back(output_dtype);
    is_not_support =
        ScheduleUtils::CallAscirInferDataType<af::ascir_op::Broadcast>(input_dtypes, expect_output_dtypes) != SUCCESS;
  }
  return is_not_support;
}

Status DelBroadcastInfo(const AscGraph &graph, const std::set<size_t> &axis_index) {
  // 删除broadcast node
  std::vector<NodePtr> del_nodes;
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetType() == af::ascir_op::Broadcast::Type) {
      del_nodes.push_back(node);
    }
  }
  for (const auto &node : del_nodes) {
    GE_ASSERT_SUCCESS(DeleteNodeWithRelink(graph, node));
  }

  // 刷新所有node的repeat和stride
  for (const auto &node : graph.GetAllNodes()) {
    if ((node->GetType() == af::ascir_op::Data::Type) || (node->GetType() == af::ascir_op::Scalar::Type) ||
        (node->GetType() == af::ascir_op::Output::Type) || (node->GetType() == af::ascir_op::Store::Type)) {
      continue;
    }
    auto asc_node_op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(asc_node_op_desc);
    for (auto &output_desc : asc_node_op_desc->GetAllOutputsDescPtr()) {
      GE_ASSERT_NOTNULL(output_desc);
      auto output_desc_tensor_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      GE_ASSERT_NOTNULL(output_desc_tensor_attr);
      GE_ASSERT_TRUE(output_desc_tensor_attr->repeats.size() >= axis_index.size());
      for (size_t i = 0U; i < axis_index.size(); ++i) {
        output_desc_tensor_attr->repeats[i] = af::sym::kSymbolOne;
        output_desc_tensor_attr->strides[i] = af::sym::kSymbolZero;
      }
    }
  }
  return SUCCESS;
}

Status InsertBroadcastNode(AscGraph &graph, std::set<int64_t> &broadcast_axis) {
  std::vector<int64_t> broadcast_info(broadcast_axis.begin(), broadcast_axis.end());
  // 先收集 Store 再插入, 避免 GetAllNodes 动态迭代期间改图
  std::vector<NodePtr> store_nodes;
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetType() == af::ascir_op::Store::Type) {
      store_nodes.push_back(node);
    }
  }
  for (const auto &node : store_nodes) {
    if (!broadcast_info.empty()) {
      GE_ASSERT_SUCCESS(InsertBroadcastBeforeNode(graph, node, broadcast_info));
    }
  }
  return SUCCESS;
}

Status CheckBroadcastAxisInputRepeat(const AscGraph &graph, const std::set<size_t> &axis_index) {
  std::vector<Expression> base_repeats;
  std::vector<Expression> cur_repeats;
  bool is_first = true;
  for (const auto &node : graph.GetAllNodes()) {
    if ((node->GetType() != af::ascir_op::Load::Type) && (node->GetType() != af::ascir_op::Gather::Type)) {
      continue;
    }
    NodePtr peer_node;
    GE_ASSERT_SUCCESS(GetPeerOutNodeSafe(node, peer_node, 0));
    if (peer_node->GetType() != af::ascir_op::Data::Type) {
      continue;
    }
    AscTensorAttr *output_tensor_attr = nullptr;
    GE_ASSERT_SUCCESS(GetOutputTensorAttr(node, output_tensor_attr));
    for (const auto axis_idx : axis_index) {
      GE_ASSERT_TRUE(output_tensor_attr->repeats.size() > axis_idx);
      if (is_first) {
        base_repeats.push_back(output_tensor_attr->repeats[axis_idx]);
      }
      cur_repeats.push_back(output_tensor_attr->repeats[axis_idx]);
    }
    if (base_repeats != cur_repeats) {
      return FAILED;
    }
    is_first = false;
    cur_repeats.clear();
  }
  return SUCCESS;
}
}  // namespace

// 1. 找到图中所有Broadcast node，只有都是load后的Broadcast才能做外提
// 2. 找出Broadcast轴的合集，只有连续外轴的Broadcast才做外提
// 3. 确认reduce、transpose、slice、split相关轴在Broadcast内轴才支持，如果有其余搬运类先不支持，再补充
// 4. 更新除Broadcast外轴repeat合strides
// 5. 移动Broadcast到store，并且跟新topo id
Status CyclicExternalLiftPass::RunPass(AscGraph &graph) {
  // 如果有reduce,不做循环外提
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node)) {
      GELOGI("Graph %s does not need CyclicExternalLift cause of reduce node name %s.", graph.GetName().c_str(),
             node->GetType().c_str());
      return SUCCESS;
    }
  }

  std::set<int64_t> broadcast_axis;
  if (GetBroadcastAxis(graph, broadcast_axis) != SUCCESS) {
    GELOGI("Graph %s does not need CyclicExternalLift.", graph.GetName().c_str());
    return SUCCESS;
  }

  // 找到轴id对应的index
  std::set<size_t> axis_index;
  std::vector<Expression> graph_repeats;
  GE_ASSERT_SUCCESS(GetBroadcastAxisIndexAndRepeats(graph, broadcast_axis, axis_index, graph_repeats));
  // 判断Broadcast轴是不是外轴连续
  if ((*axis_index.rbegin() + 1U) != axis_index.size()) {
    GELOGI("Graph %s's broadcast axis is not outer continuous.", graph.GetName().c_str());
    return SUCCESS;
  }

  // 检查Broadcast轴的输入数据repeat是否一致
  if (CheckBroadcastAxisInputRepeat(graph, axis_index) != SUCCESS) {
    GELOGI("Graph %s's broadcast axis input data repeats are not the same.", graph.GetName().c_str());
    return SUCCESS;
  }

  // 找出整图中搬运类算子的轴位置
  std::set<size_t> special_index;
  GE_ASSERT_SUCCESS(GetViewOpSpecialIndex(graph, graph_repeats, special_index));
  std::vector<size_t> vec1(axis_index.begin(), axis_index.end());
  std::vector<size_t> vec2(special_index.begin(), special_index.end());
  GELOGD("Graph %s broadcast axis index(%s), special index(%s).", graph.GetName().c_str(),
         ascgen_utils::VectorToStr(vec1).c_str(), ascgen_utils::VectorToStr(vec2).c_str());
  // 搬运类算子轴在Broadcast轴中无法循环外提
  if (!special_index.empty() && (*special_index.begin() <= *axis_index.rbegin())) {
    GELOGI("Graph %s has some view op axes in the broadcast axis.", graph.GetName().c_str());
    return SUCCESS;
  }

  af::DataType output_dtype;
  if (IsDtypeNotSupport(graph, output_dtype)) {
    // Broadcast不支持的dtype不进行外提
    GELOGI("Graph %s cannot do cyclic external lift with dtype(%s)", graph.GetName().c_str(),
           af::TypeUtils::DataTypeToSerialString(output_dtype).c_str());
    return SUCCESS;
  }

  // 删除Broadcast node和调度轴轴信息
  GE_ASSERT_SUCCESS(DelBroadcastInfo(graph, axis_index));

  // 在store前面插入Broadcast
  GE_ASSERT_SUCCESS(InsertBroadcastNode(graph, broadcast_axis));
  GE_ASSERT_SUCCESS(af::AscGraphUtils::GetComputeGraph(graph)->TopologicalSorting());
  GELOGI("Graph %s completed CyclicExternalLiftPass successfully.", graph.GetName().c_str());
  return SUCCESS;
}
}  // namespace optimize
