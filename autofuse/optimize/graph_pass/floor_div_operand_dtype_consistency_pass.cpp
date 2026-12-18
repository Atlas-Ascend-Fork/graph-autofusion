/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "floor_div_operand_dtype_consistency_pass.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

#include "graph/ascendc_ir/ascendc_ir_core/improve_precision_cast.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "optimize/graph_pass/pass_utils.h"
#include "schedule_utils.h"

namespace optimize {
namespace {
using af::AscGraph;
using af::AscNodePtr;
using af::ascir_op::Abs;
using af::ascir_op::Broadcast;
using af::ascir_op::Cast;
using af::ascir_op::Exp;
using af::ascir_op::FloorDiv;
using af::ascir_op::Load;

constexpr size_t kFloorDivInputNum = 2U;

bool HasSingleOutputReference(const AscNodePtr &node) {
  const auto out_anchor = node->GetOutDataAnchor(0);
  return (out_anchor != nullptr) && (out_anchor->GetPeerInDataAnchors().size() == 1U);
}

bool HasControlEdge(const AscNodePtr &node) {
  const auto in_control_anchor = node->GetInControlAnchor();
  const auto out_control_anchor = node->GetOutControlAnchor();
  return ((in_control_anchor != nullptr) && !in_control_anchor->GetPeerOutControlAnchors().empty()) ||
         ((out_control_anchor != nullptr) && !out_control_anchor->GetPeerInControlAnchors().empty());
}

AscNodePtr GetInputNodeAt(const AscNodePtr &node, int32_t input_idx) {
  const auto in_anchor = node->GetInDataAnchor(input_idx);
  if (in_anchor == nullptr) {
    return nullptr;
  }
  const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  if (peer_out_anchor == nullptr) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<af::AscNode>(peer_out_anchor->GetOwnerNode());
}

// 链上节点都是单输入、单输出、无控制边且只有一个消费者，修改其 dtype 不影响链外的算子。
bool IsLinearUnaryNode(const AscNodePtr &node) {
  return (node->GetAllInDataAnchorsSize() == 1U) && (node->GetAllOutDataAnchorsSize() == 1U) &&
         HasSingleOutputReference(node) && !HasControlEdge(node);
}

// 仅纳入已上板验证过 fp16 结果与逐算子执行一致的算子。
bool IsDtypeConsistencyComputeNode(const AscNodePtr &node) {
  return af::ops::IsOps<Abs>(node) || af::ops::IsOps<Exp>(node);
}

bool IsScalarLikeOutput(const AscNodePtr &node) {
  const auto &repeats = node->outputs[0].attr.repeats;
  return !repeats.empty() &&
         PassUtils::IsExprVectorEqual(repeats, std::vector<af::Expression>(repeats.size(), af::ops::One));
}

// FloorDiv 输入链的形态。
enum class OperandKind {
  kOther,            // 不参与改写
  kInterfaceScalar,  // Load(fp16) -> Cast/Broadcast，Load 输出各轴 repeat 均为 1
  kComputed,         // Load(fp16) -> Broadcast? -> Cast(fp32) -> Broadcast?/Abs/Exp，至少含一个 Abs 或 Exp
};

struct ComputedChain {
  std::vector<AscNodePtr> casts;    // 链上的升精度 Cast
  std::vector<AscNodePtr> retypes;  // Cast 之后（fp32 侧）的 Abs、Exp、Broadcast，需要改为 fp16
};

// 精度提升流程插入的 Cast 带有 IR 属性标记（见 MarkImprovePrecisionCast）。GE 前端尚未写入标记的版本，
// 这些 Cast 的节点名为 "Cast_" + Load 节点名 + "_" + 序号，与 AF 的 ImprovePrecision 使用同一格式，
// 据此回退识别。模型里显式写的 Cast 既没有标记，也不符合该命名。
bool IsPrecisionUpcastCastName(const AscNodePtr &cast_node, const AscNodePtr &load_node) {
  const std::string prefix = "Cast_" + load_node->GetName() + "_";
  const std::string &name = cast_node->GetName();
  if (name.compare(0U, prefix.size(), prefix) != 0) {
    return false;
  }
  const std::string suffix = name.substr(prefix.size());
  return !suffix.empty() && std::all_of(suffix.begin(), suffix.end(),
                                        [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
}

// 回溯链上单个节点的校验结果。
enum class TraceStep {
  kReject,  // 不属于可识别的链
  kContinue,
};

// 校验并记录链上的一个节点。passed_upcast 表示回溯到该节点时是否已越过升精度 Cast：
// 未越过时该节点在 fp32 一侧，越过后在 fp16 一侧。
TraceStep TraceChainNode(const AscNodePtr &node, bool &passed_upcast, size_t &compute_num, ComputedChain &chain) {
  const auto input_node = GetInputNodeAt(node, 0);
  if ((input_node == nullptr) || !IsLinearUnaryNode(node)) {
    return TraceStep::kReject;
  }
  const ge::DataType input_dtype = input_node->outputs[0].attr.dtype;
  const ge::DataType output_dtype = node->outputs[0].attr.dtype;
  if (af::ops::IsOps<Cast>(node)) {
    // 升精度 Cast 在链上只出现一次，输入 fp16、输出 fp32
    if (passed_upcast || (input_dtype != ge::DT_FLOAT16) || (output_dtype != ge::DT_FLOAT)) {
      return TraceStep::kReject;
    }
    passed_upcast = true;
    chain.casts.push_back(node);
    return TraceStep::kContinue;
  }
  // 其余节点的 dtype 与所在侧一致：fp32 一侧为 fp32，fp16 一侧为 fp16
  if (output_dtype != (passed_upcast ? ge::DT_FLOAT16 : ge::DT_FLOAT)) {
    return TraceStep::kReject;
  }
  if (passed_upcast) {
    // fp16 一侧只允许 Broadcast
    return af::ops::IsOps<Broadcast>(node) ? TraceStep::kContinue : TraceStep::kReject;
  }
  if (IsDtypeConsistencyComputeNode(node)) {
    if (input_dtype != ge::DT_FLOAT) {
      return TraceStep::kReject;
    }
    compute_num++;
  } else if (!af::ops::IsOps<Broadcast>(node)) {
    return TraceStep::kReject;
  }
  chain.retypes.push_back(node);
  return TraceStep::kContinue;
}

// 根据回溯终点（fp16 Load）和链的组成判断输入链的形态。
OperandKind ClassifyOperand(const AscNodePtr &load_node, bool passed_upcast, size_t compute_num) {
  if (compute_num > 0U) {
    return passed_upcast ? OperandKind::kComputed : OperandKind::kOther;
  }
  const bool is_scalar_source = IsScalarLikeOutput(load_node);
  return (passed_upcast && is_scalar_source) ? OperandKind::kInterfaceScalar : OperandKind::kOther;
}

// 从 FloorDiv 的输入沿单输入、单消费者链回溯到 fp16 Load，并判断链的形态。
OperandKind TraceOperand(const AscNodePtr &floor_div, int32_t input_idx, ComputedChain &chain) {
  auto node = GetInputNodeAt(floor_div, input_idx);
  bool passed_upcast = false;  // 回溯过程中是否已越过升精度 Cast
  size_t compute_num = 0U;
  while ((node != nullptr) && !af::ops::IsOps<Load>(node)) {
    if (TraceChainNode(node, passed_upcast, compute_num, chain) == TraceStep::kReject) {
      return OperandKind::kOther;
    }
    node = GetInputNodeAt(node, 0);
  }
  if ((node == nullptr) || (static_cast<ge::DataType>(node->outputs[0].attr.dtype) != ge::DT_FLOAT16)) {
    return OperandKind::kOther;
  }
  // 计算链上没有升精度 Cast，或升精度 Cast 不是精度提升流程插入的（模型里显式写的 Cast）时，保持 fp32 计算。
  if ((compute_num > 0U) && (chain.casts.empty() || (!IsImprovePrecisionCast(chain.casts.front()) &&
                                                     !IsPrecisionUpcastCastName(chain.casts.front(), node)))) {
    return OperandKind::kOther;
  }
  return ClassifyOperand(node, passed_upcast, compute_num);
}

Status RemoveUpcastCast(const AscNodePtr &cast_node) {
  const auto in_anchor = cast_node->GetInDataAnchor(0);
  const auto out_anchor = cast_node->GetOutDataAnchor(0);
  GE_ASSERT_NOTNULL(in_anchor);
  GE_ASSERT_NOTNULL(out_anchor);
  const auto src_anchor = in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_anchor);
  GE_ASSERT_SUCCESS(PassUtils::RelinkAllOutNodeToSrc(out_anchor, src_anchor));
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveEdge(src_anchor, in_anchor));
  const auto owner_graph = cast_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_graph);
  af::NodeUtils::UnlinkAll(*cast_node);
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveNodeWithoutRelink(owner_graph, cast_node));
  return af::SUCCESS;
}

// 输入描述取自生产节点的输出描述。
Status SyncInputDesc(const AscNodePtr &node) {
  const auto in_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(in_anchor);
  const auto src_anchor = in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_anchor);
  const auto src_node = src_anchor->GetOwnerNode();
  GE_ASSERT_NOTNULL(src_node);
  const auto op_desc = node->GetOpDesc();
  const auto src_op_desc = src_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_NOTNULL(src_op_desc);
  GE_ASSERT_GRAPH_SUCCESS(
      op_desc->UpdateInputDesc(0, src_op_desc->GetOutputDesc(static_cast<uint32_t>(src_anchor->GetIdx()))));
  return af::SUCCESS;
}

// 节点输入的 dtype 取自生产节点的输出，这里只需改输出 dtype 和输入描述。
Status SetUnaryNodeDtype(const AscNodePtr &node, ge::DataType dtype) {
  node->outputs[0].attr.dtype = dtype;
  GE_ASSERT_SUCCESS(SyncInputDesc(node));
  return af::SUCCESS;
}

void CopyLayout(const af::AscTensorAttr &src_attr, af::AscTensorAttr &dst_attr) {
  dst_attr.axis = src_attr.axis;
  dst_attr.repeats = src_attr.repeats;
  dst_attr.strides = src_attr.strides;
  dst_attr.vectorized_axis = src_attr.vectorized_axis;
  dst_attr.vectorized_strides = src_attr.vectorized_strides;
}

Status InsertUpcastBeforeInput(AscGraph &graph, const AscNodePtr &floor_div, int32_t input_idx,
                               AscNodePtr &upcast_node) {
  const auto in_anchor = floor_div->GetInDataAnchor(input_idx);
  GE_ASSERT_NOTNULL(in_anchor);
  const auto src_anchor = in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(src_anchor);
  const auto src_node = std::dynamic_pointer_cast<af::AscNode>(src_anchor->GetOwnerNode());
  GE_ASSERT_NOTNULL(src_node);

  af::ascir_op::Cast cast((floor_div->GetName() + "_DtypeCast").c_str());
  const auto cast_node = graph.AddNode(cast);
  GE_ASSERT_NOTNULL(cast_node);
  cast_node->attr.sched = floor_div->attr.sched;
  CopyLayout(src_node->outputs[0].attr, cast_node->outputs[0].attr);

  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::ReplaceEdgeSrc(src_anchor, in_anchor, cast_node->GetOutDataAnchor(0)));
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::AddEdge(src_anchor, cast_node->GetInDataAnchor(0)));
  // 新建节点的输入描述取自生产节点的输出描述。
  GE_ASSERT_SUCCESS(SyncInputDesc(cast_node));
  cast_node->outputs[0].attr.dtype = ge::DT_FLOAT;
  const auto floor_div_op_desc = floor_div->GetOpDesc();
  const auto cast_op_desc = cast_node->GetOpDesc();
  GE_ASSERT_NOTNULL(floor_div_op_desc);
  GE_ASSERT_NOTNULL(cast_op_desc);
  GE_ASSERT_GRAPH_SUCCESS(
      floor_div_op_desc->UpdateInputDesc(static_cast<uint32_t>(input_idx), cast_op_desc->GetOutputDesc(0)));
  upcast_node = cast_node;
  return af::SUCCESS;
}

struct MatchedFloorDiv {
  AscNodePtr node;
  int32_t computed_input_idx;
  ComputedChain chain;
};

Status RewriteComputedOperand(AscGraph &graph, const MatchedFloorDiv &match) {
  // 先删除链上的升精度 Cast，生产节点直接接到它的消费者。
  for (const auto &cast_node : match.chain.casts) {
    GE_ASSERT_SUCCESS(RemoveUpcastCast(cast_node));
  }
  // retypes 是从 FloorDiv 一侧回溯得到的，逆序处理使生产节点先于消费者更新。
  for (auto it = match.chain.retypes.rbegin(); it != match.chain.retypes.rend(); ++it) {
    GE_ASSERT_SUCCESS(SetUnaryNodeDtype(*it, ge::DT_FLOAT16));
  }
  AscNodePtr upcast_node;
  GE_ASSERT_SUCCESS(InsertUpcastBeforeInput(graph, match.node, match.computed_input_idx, upcast_node));
  GELOGI("FloorDiv [%s] operand is computed in fp16 and upcast by [%s] before FloorDiv.", match.node->GetNamePtr(),
         upcast_node->GetNamePtr());
  return af::SUCCESS;
}
}  // namespace

Status FloorDivOperandDtypeConsistencyPass::RunPass(AscGraph &graph) {
  std::vector<MatchedFloorDiv> matches;
  for (const auto &node : graph.GetAllNodes()) {
    if (!af::ops::IsOps<FloorDiv>(node) || (node->GetAllInDataAnchorsSize() != kFloorDivInputNum)) {
      continue;
    }
    std::array<ComputedChain, kFloorDivInputNum> chains;
    std::array<OperandKind, kFloorDivInputNum> kinds;
    for (size_t idx = 0U; idx < kFloorDivInputNum; ++idx) {
      kinds[idx] = TraceOperand(node, static_cast<int32_t>(idx), chains[idx]);
    }
    for (size_t idx = 0U; idx < kFloorDivInputNum; ++idx) {
      const auto peer_kind = kinds[kFloorDivInputNum - 1U - idx];
      if ((kinds[idx] == OperandKind::kComputed) && (peer_kind == OperandKind::kInterfaceScalar)) {
        matches.push_back({node, static_cast<int32_t>(idx), chains[idx]});
      }
    }
  }
  if (matches.empty()) {
    return af::SUCCESS;
  }
  if (!ScheduleUtils::IsNodeSupportDataType<Abs>(ge::DT_FLOAT16) ||
      !ScheduleUtils::IsNodeSupportDataType<Exp>(ge::DT_FLOAT16)) {
    GELOGW("Abs or Exp does not support fp16 on the current platform, skip FloorDiv operand dtype consistency.");
    return af::SUCCESS;
  }
  for (const auto &match : matches) {
    GE_ASSERT_SUCCESS(RewriteComputedOperand(graph, match));
  }
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(graph));
  return af::SUCCESS;
}
}  // namespace optimize
