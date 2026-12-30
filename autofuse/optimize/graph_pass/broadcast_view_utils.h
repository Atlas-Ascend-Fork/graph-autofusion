/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_GRAPH_PASS_BROADCAST_VIEW_UTILS_H
#define OPTIMIZE_GRAPH_PASS_BROADCAST_VIEW_UTILS_H

#include <algorithm>
#include <string>
#include <unordered_set>
#include <vector>

#include "ascir_ops.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "graph_utils.h"
#include "node_utils.h"
#include "schedule_utils.h"

namespace optimize {
using af::AscGraph;
using af::AscNode;
using af::AscNodePtr;
using af::AscTensorAttr;
using af::Expression;
using af::FAILED;
using af::SUCCESS;
using NodePtr = af::AscNodePtr;

// -------------------- Broadcast 视图公共工具(下沉自 broadcast_backward_pass) --------------------

inline AscNodePtr ToAscNode(const af::NodePtr &node) {
  return std::dynamic_pointer_cast<AscNode>(node);
}

inline bool IsEqOne(const Expression &expr) {
  return af::SymbolicUtils::StaticCheckEq(expr, af::sym::kSymbolOne) == af::TriBool::kTrue;
}

inline bool IsEqZero(const Expression &expr) {
  return af::SymbolicUtils::StaticCheckEq(expr, af::sym::kSymbolZero) == af::TriBool::kTrue;
}

inline Status GetPeerInNodes(const NodePtr &node, std::vector<NodePtr> &vec, int32_t idx) {
  auto out_anchor = node->GetOutDataAnchor(idx);
  GE_ASSERT_NOTNULL(out_anchor);
  for (const auto &peer_in : out_anchor->GetPeerInDataAnchors()) {
    GE_ASSERT_NOTNULL(peer_in);
    vec.push_back(ToAscNode(peer_in->GetOwnerNode()));
  }
  return SUCCESS;
}

inline Status GetPeerOutNode(const NodePtr &node, NodePtr &peer, int32_t idx) {
  auto in_anchor = node->GetInDataAnchor(idx);
  GE_ASSERT_NOTNULL(in_anchor);
  auto out_anchor = in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(out_anchor);
  peer = ToAscNode(out_anchor->GetOwnerNode());
  return SUCCESS;
}

inline Status GetPeerOutNodes(const NodePtr &node, std::vector<NodePtr> &vec) {
  auto in_size = node->GetAllInDataAnchorsSize();
  for (uint32_t i = 0U; i < in_size; ++i) {
    auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
    if (in_anchor == nullptr) {
      continue;
    }
    auto out_anchor = in_anchor->GetPeerOutAnchor();
    if (out_anchor == nullptr) {
      continue;
    }
    vec.push_back(ToAscNode(out_anchor->GetOwnerNode()));
  }
  return SUCCESS;
}

inline Status GetPeerOutNodeSafe(const NodePtr &node, NodePtr &peer_out_node, int32_t idx) {
  GE_ASSERT_NOTNULL(node);
  if (node->GetAllInDataAnchorsSize() <= static_cast<size_t>(idx)) {
    return FAILED;
  }
  auto in_anchor = node->GetInDataAnchor(idx);
  GE_ASSERT_NOTNULL(in_anchor);
  auto out_anchor = in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(out_anchor);
  return GetPeerOutNode(node, peer_out_node, idx);
}

inline Status GetOutputTensorAttrAt(const NodePtr &node, AscTensorAttr *&attr, uint32_t output_index) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_TRUE(node->GetAllOutDataAnchorsSize() > output_index);
  attr = &node->outputs[output_index].attr;
  return SUCCESS;
}

inline Status GetOutputTensorAttr(const NodePtr &node, AscTensorAttr *&attr) {
  return GetOutputTensorAttrAt(node, attr, 0U);
}

struct BroadcastTensorInfo {
  std::vector<int64_t> axis;
  std::vector<Expression> repeats;
  std::vector<Expression> strides;
  af::DataType dtype;
  int64_t sched_axis;
  std::vector<int64_t> broadcast_info;
};

inline Status GetTensorInfoAtOutput(const NodePtr &node, uint32_t output_index, BroadcastTensorInfo &tensor_info) {
  AscTensorAttr *attr = nullptr;
  GE_ASSERT_SUCCESS(GetOutputTensorAttrAt(node, attr, output_index));
  tensor_info.axis = attr->axis;
  tensor_info.repeats = attr->repeats;
  tensor_info.strides = attr->strides;
  tensor_info.dtype = attr->dtype;
  tensor_info.sched_axis = attr->axis.back();
  return SUCCESS;
}

inline Status GetTensorInfo(const NodePtr &node, BroadcastTensorInfo &tensor_info) {
  return GetTensorInfoAtOutput(node, 0U, tensor_info);
}

inline Status FromDtypeToOtherDtype(const NodePtr &b_node, af::DataType from_dtype, af::DataType to_dtype) {
  std::vector<af::DataType> input_dtypes = {from_dtype};
  std::vector<af::DataType> expect_output_dtypes = {to_dtype};
  GE_ASSERT_SUCCESS(ScheduleUtils::CallAscirInferDataType<af::ascir_op::Broadcast>(input_dtypes, expect_output_dtypes));
  b_node->outputs[0].attr.dtype = to_dtype;
  return SUCCESS;
}

// -------------------- 循环外提专用工具(对应 GE asc_adapt:: / BackendUtils:: / AutofuseUtils::) --------------------

// 等价 GE AutofuseUtils::IsUbScalar: repeats 全 1 即 UB 标量
inline bool IsUbScalar(const std::vector<Expression> &repeats) {
  return std::all_of(repeats.begin(), repeats.end(), [](const Expression &repeat) { return IsEqOne(repeat); });
}

// 等价 GE BackendUtils::BackSteppingViewOp 在循环外提场景的语义:
// 收集 Broadcast 节点相对其输入的全部广播轴 id(输出 repeat 展开, 且输入对应轴 repeat=1&stride=0 或轴缺失)
inline Status GetAllBroadcastAxes(const NodePtr &bro_node, std::vector<int64_t> &bro_axes) {
  NodePtr pre_bro_node;
  GE_ASSERT_SUCCESS(GetPeerOutNodeSafe(bro_node, pre_bro_node, 0));
  AscTensorAttr *pre_bro_output_attr = nullptr;
  GE_ASSERT_SUCCESS(GetOutputTensorAttr(pre_bro_node, pre_bro_output_attr));
  const auto &pre_bro_repeats = pre_bro_output_attr->repeats;
  const auto &pre_bro_strides = pre_bro_output_attr->strides;
  const auto &pre_bro_axis = pre_bro_output_attr->axis;

  AscTensorAttr *bro_output_attr = nullptr;
  GE_ASSERT_SUCCESS(GetOutputTensorAttr(bro_node, bro_output_attr));
  const auto &bro_repeats = bro_output_attr->repeats;
  const auto &bro_attr_axis = bro_output_attr->axis;
  GE_ASSERT_TRUE(pre_bro_repeats.size() == pre_bro_axis.size());
  GE_ASSERT_TRUE(bro_repeats.size() == bro_attr_axis.size());
  for (size_t index = 0U; index < bro_attr_axis.size(); index++) {
    if (IsEqOne(bro_repeats[index])) {
      continue;
    }
    const auto pre_axis_iter = std::find(pre_bro_axis.begin(), pre_bro_axis.end(), bro_attr_axis[index]);
    if (pre_axis_iter == pre_bro_axis.end()) {
      // 输入缺失的轴是标量/隐式广播维
      bro_axes.push_back(bro_attr_axis[index]);
      continue;
    }
    const size_t pre_index = static_cast<size_t>(std::distance(pre_bro_axis.begin(), pre_axis_iter));
    if (IsEqOne(pre_bro_repeats[pre_index]) && IsEqZero(pre_bro_strides[pre_index])) {
      bro_axes.push_back(bro_attr_axis[index]);
    }
  }
  return SUCCESS;
}

// 等价 GE asc_adapt::DelNode: 旁路重连后删除节点
inline Status DeleteNodeWithRelink(const AscGraph &asc_graph, const NodePtr &node) {
  const auto in_data_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(in_data_anchor);
  const auto out_data_anchor = node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(out_data_anchor);
  const auto src_anchor = in_data_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_anchor);
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveEdge(src_anchor, in_data_anchor));
  for (const auto &dst_anchor : out_data_anchor->GetPeerInDataAnchors()) {
    GE_ASSERT_NOTNULL(dst_anchor);
    GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveEdge(out_data_anchor, dst_anchor));
    GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::AddEdge(src_anchor, dst_anchor));
  }
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveNodeWithoutRelink(af::AscGraphUtils::GetComputeGraph(asc_graph), node));
  af::NodeUtils::UnlinkAll(*node);
  return SUCCESS;
}

// 等价 GE asc_adapt::InsertBroadcastBeforeNode(循环外提场景):
// 在 store_node 输入前按 broadcast_axis 逐轴链式插入 Broadcast, 输出属性从 peer 的紧凑形态逐步展开到 store 形态
inline Status InsertBroadcastBeforeNode(AscGraph &asc_graph, const NodePtr &store_node,
                                        const std::vector<int64_t> &broadcast_axis) {
  NodePtr peer_node;
  GE_ASSERT_SUCCESS(GetPeerOutNodeSafe(store_node, peer_node, 0));
  BroadcastTensorInfo peer_info;
  GE_ASSERT_SUCCESS(GetTensorInfo(peer_node, peer_info));
  BroadcastTensorInfo store_info;
  GE_ASSERT_SUCCESS(GetTensorInfo(store_node, store_info));
  GE_ASSERT_TRUE(peer_info.axis.size() == store_info.axis.size());

  // 广播轴上 repeats 用 store 的展开值覆盖, 得到完整展开形态
  std::vector<int64_t> b_axis = peer_info.axis;
  std::vector<Expression> b_repeats = peer_info.repeats;
  for (size_t i = 0U; i < b_axis.size(); ++i) {
    const auto store_axis_iter = std::find(store_info.axis.begin(), store_info.axis.end(), b_axis[i]);
    if (store_axis_iter == store_info.axis.end()) {
      continue;
    }
    const auto store_index = static_cast<size_t>(std::distance(store_info.axis.begin(), store_axis_iter));
    b_repeats[i] = store_info.repeats[store_index];
  }
  std::vector<Expression> b_strides;
  GE_ASSERT_SUCCESS(ScheduleUtils::RecalculateStridesFromRepeats(b_repeats, b_strides));

  NodePtr connect_node = store_node;
  for (size_t index = 0U; index < broadcast_axis.size(); index++) {
    const std::string brc_name =
        "cyclic_broadcast_" + std::to_string(broadcast_axis.size() - 1U - index) + "_" + store_node->GetName();
    af::ascir_op::Broadcast brc_op(brc_name.c_str());
    brc_op.attr.sched = store_node->attr.sched;
    brc_op.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
    brc_op.attr.api.type = af::ApiType::kAPITypeCompute;
    auto b_node = asc_graph.AddNode(brc_op);
    GE_ASSERT_NOTNULL(b_node);

    GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::ReplaceNodeDataAnchors(b_node, connect_node, {0}, {}));
    GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::AddEdge(b_node->GetOutDataAnchor(0), connect_node->GetInDataAnchor(0)));

    AscTensorAttr *b_attr = nullptr;
    GE_ASSERT_SUCCESS(GetOutputTensorAttr(b_node, b_attr));
    b_attr->axis = b_axis;
    b_attr->repeats = b_repeats;
    b_attr->strides = b_strides;
    GE_ASSERT_SUCCESS(FromDtypeToOtherDtype(b_node, peer_info.dtype, peer_info.dtype));

    // 本轴消费掉: 置 1/0 后重算高维 stride, 供链上下一个(更靠 peer 的) Broadcast 使用
    const auto axis_iter = std::find(b_axis.begin(), b_axis.end(), broadcast_axis[index]);
    GE_ASSERT_TRUE(axis_iter != b_axis.end());
    const auto axis_index = static_cast<size_t>(std::distance(b_axis.begin(), axis_iter));
    GE_ASSERT_TRUE(!IsEqOne(b_repeats[axis_index]));
    b_repeats[axis_index] = af::sym::kSymbolOne;
    b_strides[axis_index] = af::sym::kSymbolZero;
    GE_ASSERT_SUCCESS(ScheduleUtils::RecalculateStridesFromRepeats(b_repeats, b_strides));

    connect_node = b_node;
  }
  return SUCCESS;
}
}  // namespace optimize

#endif  // OPTIMIZE_GRAPH_PASS_BROADCAST_VIEW_UTILS_H
