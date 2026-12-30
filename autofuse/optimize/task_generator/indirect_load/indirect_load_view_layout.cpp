/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "task_generator/indirect_load/indirect_load_view_layout.h"
#include "task_generator/indirect_load/indirect_load_graph_utils.h"
#include "task_generator/indirect_load/indirect_load_input_path.h"
#include "task_generator/indirect_load/indirect_load_output_analysis.h"
#include "task_generator/indirect_load/indirect_load_template_plan.h"
#include "task_generator/indirect_load/indirect_load_template_annotation.h"
#include "task_generator/indirect_load/indirect_load_axis_normalize.h"
#include "task_generator/indirect_load/indirect_load_score_generator.h"
#include "task_generator/indirect_load/indirect_load_ub_feasibility.h"
#include "task_generator/indirect_load/indirect_load_sk_partition.h"
#include "task_generator/indirect_load/indirect_load_simt_emission.h"
#include "task_generator/indirect_load/indirect_load_group_candidate.h"

#include "v35/ascir/ascir_codegen_v2.h"
#include "ascgraph_info_complete.h"
#include "schedule_result.h"
#include "utils/axis_utils.h"
#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_layout.h"
#include "indirect_load/indirect_load_simd_metadata.h"
#include "indirect_load/indirect_load_template_attrs.h"

namespace optimize {
namespace indirect_load_detail {

bool IsInputDataSource(const af::AscNodePtr &node) {
  return ScheduleUtils::IsDataInput(node) || af::ops::IsOps<af::ascir_op::Scalar>(node);
}

bool IsSimtTemplateRole(const ascgen_utils::indirect_load::TemplateRole role) {
  return role == ascgen_utils::indirect_load::TemplateRole::kSimtInputBoundary ||
         role == ascgen_utils::indirect_load::TemplateRole::kSimtDirectGmBoundary ||
         role == ascgen_utils::indirect_load::TemplateRole::kSimtInlineTransform ||
         role == ascgen_utils::indirect_load::TemplateRole::kSimtFanoutBranch ||
         role == ascgen_utils::indirect_load::TemplateRole::kSimtOp;
}

af::Status ClearSimtTemplateRoles(af::AscGraph &graph) {
  size_t cleared_count = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    if (!IsSimtTemplateRole(ascgen_utils::indirect_load::GetTemplateRole(node))) {
      continue;
    }
    GE_ASSERT_SUCCESS(
        ascgen_utils::indirect_load::SetTemplateRole(node, ascgen_utils::indirect_load::TemplateRole::kNone));
    ++cleared_count;
  }
  // 普通调度节点必须保留自己的 API call；清理候选图拷贝中可能残留的 SIMT 角色，
  // 防止节点虽未被本轮重新标注，仍因 skips_api_emit 被父图静默跳过。
  GELOGD("[IndirectLoad] Cleared %zu stale SIMT roles before candidate annotation.", cleared_count);
  return af::SUCCESS;
}

af::Status ClearNormalScheduleSimtRoles(af::AscGraph &graph, const NodeSet &normal_schedule_nodes,
                                        const NodeSet &exempt_nodes) {
  size_t cleared_count = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    if (normal_schedule_nodes.count(node.get()) == 0UL || exempt_nodes.count(node.get()) != 0UL ||
        !IsSimtTemplateRole(ascgen_utils::indirect_load::GetTemplateRole(node))) {
      continue;
    }
    GE_ASSERT_SUCCESS(
        ascgen_utils::indirect_load::SetTemplateRole(node, ascgen_utils::indirect_load::TemplateRole::kNone));
    ++cleared_count;
  }
  // 普通调度区域的角色标注必须在所有 SIMT 分支标注完成后兜底清理，
  // 防止后续分支遍历再次给跨 VectorFunc 输入节点写入 skips_api_emit。
  // 豁免集即 lowering 侧 BuildSimtLoweringMetadata 会校验的 index_region：
  // 与 IndirectLoad 输出直连又汇入 post Reduce 输入的共享节点同时落在
  // normal_schedule 依赖闭包内，但 lowering 侧仍按 SIMT 区域消费并要求角色，
  // 不能被清理，否则 no scalar evaluator role。
  GELOGD("[IndirectLoad] Cleared %zu SIMT roles from normal schedule nodes, %zu exempt lowering nodes kept.",
         cleared_count, exempt_nodes.size());
  return af::SUCCESS;
}

// A retained Transpose separates two physical coordinate systems. Do not overwrite its source GM view.
bool IsInputRegionBoundary(const af::AscNodePtr &node) {
  if (IsInputDataSource(node)) {
    return true;
  }
  if (!af::ops::IsOps<af::ascir_op::Load>(node)) {
    return false;
  }
  const auto consumers = node->GetOutDataNodes();
  return std::any_of(consumers.begin(), consumers.end(), [](const af::NodePtr &consumer) {
    return af::ops::IsOps<af::ascir_op::Transpose>(std::dynamic_pointer_cast<af::AscNode>(consumer));
  });
}

// 检查已选中的 Broadcast 路径是否可以安全折叠；不支持时只淘汰当前 candidate。
bool IsSupportedBroadcastPath(const NodePath &path, size_t broadcast_index, ascir::TemplateId template_id) {
  if (broadcast_index >= path.size()) {
    GELOGI("[IndirectLoad] Reject candidate[%d]: Broadcast path index %zu is out of range [0, %zu).",
           static_cast<int32_t>(template_id), broadcast_index, path.size());
    return false;
  }
  const af::AscNodePtr &broadcast = path[broadcast_index];
  if (!IsSingleConsumerWithoutControlEdge(broadcast)) {
    GELOGI("[IndirectLoad] Reject candidate[%d]: Broadcast path node[%s] is not safely foldable.",
           static_cast<int32_t>(template_id), broadcast->GetNamePtr());
    return false;
  }
  // CollectInputPaths 只有 SK 会继续回溯 Broadcast 前的单输入链。
  for (size_t i = 0UL; i < broadcast_index; ++i) {
    const af::AscNodePtr &element = path[i];
    if (element->outputs().size() != 1UL || !IsSingleConsumerWithoutControlEdge(element) ||
        !ScheduleUtils::IsElewise(element)) {
      GELOGI("[IndirectLoad] Reject candidate[%d]: Broadcast pre element node[%s] is not safely foldable.",
             static_cast<int32_t>(template_id), element->GetNamePtr());
      return false;
    }
  }
  for (size_t i = broadcast_index + 1UL; i < path.size(); ++i) {
    const af::AscNodePtr &element = path[i];
    if (!IsSingleConsumerWithoutControlEdge(element)) {
      GELOGI("[IndirectLoad] Reject candidate[%d]: Broadcast post element node[%s] is not safely foldable.",
             static_cast<int32_t>(template_id), element->GetNamePtr());
      return false;
    }
  }
  return true;
}

af::Status GetBroadcastPhysicalAttr(const af::AscNodePtr &broadcast, ascir::TemplateId template_id,
                                    af::AscTensorAttr &physical_attr) {
  const auto input_anchor = broadcast->GetInDataAnchor(0UL);
  GE_ASSERT_NOTNULL(input_anchor, "IndirectLoad template[%d] Broadcast node[%s] input anchor is invalid.",
                    static_cast<int32_t>(template_id), broadcast->GetNamePtr());
  const auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(peer_out_anchor, "IndirectLoad template[%d] Broadcast node[%s] source anchor is invalid.",
                    static_cast<int32_t>(template_id), broadcast->GetNamePtr());
  const auto producer = std::dynamic_pointer_cast<af::AscNode>(peer_out_anchor->GetOwnerNode());
  GE_ASSERT_NOTNULL(producer, "IndirectLoad template[%d] Broadcast node[%s] source is invalid.",
                    static_cast<int32_t>(template_id), broadcast->GetNamePtr());
  const size_t output_idx = static_cast<size_t>(peer_out_anchor->GetIdx());
  const auto producer_outputs = producer->outputs();
  GE_ASSERT_TRUE(output_idx < producer_outputs.size(),
                 "IndirectLoad template[%d] Broadcast node[%s] source output index is out of range.",
                 static_cast<int32_t>(template_id), broadcast->GetNamePtr());
  GE_ASSERT_NOTNULL(producer_outputs[output_idx], "IndirectLoad template[%d] Broadcast node[%s] source output is null.",
                    static_cast<int32_t>(template_id), broadcast->GetNamePtr());
  const auto &producer_attr = producer_outputs[output_idx]->attr;
  physical_attr.axis = producer_attr.axis;
  physical_attr.repeats = producer_attr.repeats;
  physical_attr.strides = producer_attr.strides;
  return af::SUCCESS;
}

af::Status InlineBroadcastPath(NodePath &path, int64_t path_broadcast_index, ascir::TemplateId template_id) {
  GE_ASSERT_TRUE(path_broadcast_index >= 0L, "IndirectLoad Broadcast index is invalid.");
  const size_t broadcast_index = static_cast<size_t>(path_broadcast_index);
  GE_ASSERT_TRUE(broadcast_index < path.size(), "IndirectLoad Broadcast index %zu is out of range [0, %zu).",
                 broadcast_index, path.size());
  const af::AscNodePtr broadcast = path[broadcast_index];
  const auto owner_graph = broadcast->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_graph);
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::IsolateNodeOneIO(broadcast));
  GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveNodeWithoutRelink(owner_graph, broadcast));
  GELOGD("[IndirectLoad] Inline Broadcast node[%s] for template[%d] stride-aware physical source window.",
         broadcast->GetNamePtr(), static_cast<int32_t>(template_id));
  path.erase(path.begin() + static_cast<int64_t>(broadcast_index));
  return af::SUCCESS;
}

af::Status FoldBroadcastPath(InputViewPlan &plan, ascir::TemplateId template_id, bool &is_candidate_legal) {
  if (plan.path_broadcast_index == kInvalidBroadcastIndex) {
    return af::SUCCESS;
  }
  const size_t broadcast_index = static_cast<size_t>(plan.path_broadcast_index);
  if (!IsSupportedBroadcastPath(plan.path, broadcast_index, template_id)) {
    is_candidate_legal = false;
    return af::SUCCESS;
  }
  return InlineBroadcastPath(plan.path, plan.path_broadcast_index, template_id);
}

af::Status BuildBroadcastLogicalView(const af::AscTensorAttr &logical_attr, const af::AscTensorAttr &physical_attr,
                                     ascir::TemplateId template_id,
                                     ascgen_utils::indirect_load::LogicalTensorView &view) {
  view = {logical_attr.axis, logical_attr.repeats, logical_attr.strides};
  GE_ASSERT_TRUE(
      physical_attr.repeats.size() == view.sizes.size() && physical_attr.strides.size() == view.strides.size(),
      "IndirectLoad template[%d] Broadcast source layout rank mismatch.", static_cast<int32_t>(template_id));
  view.strides = physical_attr.strides;
  for (size_t dim = 0UL; dim < view.sizes.size(); ++dim) {
    if (af::SymbolicUtils::StaticCheckEq(physical_attr.repeats[dim], af::sym::kSymbolOne) == af::TriBool::kTrue &&
        af::SymbolicUtils::StaticCheckEq(view.sizes[dim], af::sym::kSymbolOne) != af::TriBool::kTrue) {
      view.strides[dim] = af::sym::kSymbolZero;
    }
  }
  return af::SUCCESS;
}

af::Status ApplyPhysicalView(const NodePath &path,
                             const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout) {
  GE_ASSERT_TRUE(
      layout.axis_ids.size() == layout.physical_repeats.size() && layout.axis_ids.size() == layout.strides.size(),
      "IndirectLoad physical execution view rank mismatch.");
  for (const af::AscNodePtr &node : path) {
    if (IsInputRegionBoundary(node)) {
      continue;
    }
    // Gather-Norm 路径可能包含保留原始 GM View 的 Load。改写的前提是调度轴与执行
    // 布局同构（下方断言）；仅 tensor 视图 rank 与布局不一致时必须强写 layout 视图
    // 加以统一，否则节点视图停留在中间态，跨边界 Broadcast/Reduce 的 in/out 视图
    // 分叉并触发 NodeCacheMarker/IsTailBroadcastNode 断言（历史回归：Preserve 条件
    // 误用 tensor rank 导致 embedding 等场景全量失败）。因此 Preserve 仅保留
    // sched rank 不匹配的防御场景（完全移除会使 layernorm 等复合场景在
    // BuildReduceContext 阶段失败）。
    if (node->attr.sched.axis.size() != layout.axis_ids.size()) {
      GELOGD("[IndirectLoad] Preserve node[%s] view: sched rank (%zu) does not match physical layout (%zu).",
             node->GetNamePtr(), node->attr.sched.axis.size(), layout.axis_ids.size());
      continue;
    }
    GE_ASSERT_EQ(node->attr.sched.axis.size(), layout.axis_ids.size());
    node->attr.sched.axis = layout.axis_ids;
    for (const auto &output : node->outputs()) {
      GE_ASSERT_NOTNULL(output);
      output->attr.axis = layout.axis_ids;
      output->attr.repeats = layout.physical_repeats;
      output->attr.strides = layout.strides;
    }
  }
  return af::SUCCESS;
}

bool NeedsAlignedUbWindow(const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout, size_t axis_index) {
  if (layout.kind != ascgen_utils::indirect_load::IndirectLoadLayoutKind::kStrided) {
    return false;
  }
  af::Expression physical_span = af::sym::kSymbolOne;
  for (size_t index = layout.sizes.size(); index > axis_index; --index) {
    const size_t dim = index - 1UL;
    if (af::SymbolicUtils::StaticCheckEq(layout.strides[dim], physical_span) != af::TriBool::kTrue) {
      return true;
    }
    physical_span = physical_span + (layout.sizes[dim] - af::sym::kSymbolOne) * layout.strides[dim];
  }
  return false;
}

// gather 轴内侧（含轴维）存在尺寸大于 1 的零步长维：该维为视图内广播（如 gather 轴
// 广播源），staging 需逐行展开广播而非批量 DMA 块，多行窗口无法批量搬运；行维
// （axis_index 之前）的零步长不受限——staging 单份、模板按零步长重读（如
// row-invariant 索引 {0,1}）。
bool HasBroadcastInsideWindow(const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout, size_t axis_index) {
  for (size_t dim = axis_index; dim < layout.strides.size(); ++dim) {
    const bool zero_stride =
        af::SymbolicUtils::StaticCheckEq(layout.strides[dim], af::sym::kSymbolZero) == af::TriBool::kTrue;
    const bool degenerate =
        af::SymbolicUtils::StaticCheckEq(layout.sizes[dim], af::sym::kSymbolOne) == af::TriBool::kTrue;
    if (zero_stride && !degenerate) {
      return true;
    }
  }
  return false;
}

af::Status AnnotateStridedUbPath(const NodePath &path) {
  for (const af::AscNodePtr &node : path) {
    if (IsInputDataSource(node) || ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    const auto role = ascgen_utils::indirect_load::GetTemplateRole(node);
    GE_ASSERT_TRUE(role == ascgen_utils::indirect_load::TemplateRole::kNone ||
                       role == ascgen_utils::indirect_load::TemplateRole::kStridedUbPath,
                   "IndirectLoad strided path node[%s] already has template role[%ld].", node->GetNamePtr(),
                   static_cast<int64_t>(role));
    GE_ASSERT_SUCCESS(
        ascgen_utils::indirect_load::SetTemplateRole(node, ascgen_utils::indirect_load::TemplateRole::kStridedUbPath));
  }
  return af::SUCCESS;
}

af::Status ApplyIndirectLoadPathLayout(const NodePath &path,
                                       const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout,
                                       bool needs_alignment) {
  if (layout.kind == ascgen_utils::indirect_load::IndirectLoadLayoutKind::kZeroStrideCompact) {
    return ApplyPhysicalView(path, layout);
  }
  // Use the rewritten path as the source of truth; Broadcast may have been folded before this point.
  const auto broadcast =
      std::find_if(path.begin(), path.end(), [](const af::AscNodePtr &node) { return IsBroadcastNode(node); });
  // 与布局分类共用动态视图判据 HasSymbolicExtent（size 或 stride 含符号）：仅 stride 含符号的 kStrided
  // 视图同样只归一 producer→Broadcast 段。
  const bool has_dynamic_shape = ascgen_utils::indirect_load::HasSymbolicExtent(layout);
  if (layout.kind == ascgen_utils::indirect_load::IndirectLoadLayoutKind::kStrided && has_dynamic_shape &&
      broadcast != path.end()) {
    // Keep the upstream producer view intact; only the rewritten producer-to-Broadcast segment is normalized.
    const NodePath broadcast_path(path.begin(), broadcast + 1);
    GE_ASSERT_SUCCESS(ApplyPhysicalView(broadcast_path, layout));
  }
  if (needs_alignment) {
    return AnnotateStridedUbPath(path);
  }
  return af::SUCCESS;
}

af::Status MergeAxesForTemplate(af::AscGraph &graph, const std::vector<af::AxisId> &axes, const std::string &name,
                                af::AxisId &merged_axis) {
  GE_ASSERT_TRUE(!axes.empty(), "IndirectLoad merge axis source is empty, name:%s.", name.c_str());
  merged_axis = axes.size() == 1UL ? axes.front() : graph.MergeAxis(axes, name)->id;
  return af::SUCCESS;
}

af::Status CreateFixedTileSplit(af::AscGraph &graph, af::AxisId axis_id, af::AxisId &outer_id, af::AxisId &inner_id,
                                int64_t group_size) {
  const auto *axis = graph.FindAxis(axis_id);
  GE_ASSERT_NOTNULL(axis, "IndirectLoad fixed tile axis %ld is not found.", axis_id);
  const af::Expression inner_size = af::Symbol(group_size);
  const af::Expression outer_size = group_size == 1L ? axis->size : af::sym::Ceiling(axis->size / inner_size);
  outer_id =
      graph.CreateAxis(axis->name + "T", ascir::Axis::Type::kAxisTypeTileOuter, outer_size, {axis_id}, af::kIdNone).id;
  inner_id =
      graph.CreateAxis(axis->name + "t", ascir::Axis::Type::kAxisTypeTileInner, inner_size, {axis_id}, outer_id).id;
  auto *outer_axis = graph.FindAxis(outer_id);
  GE_ASSERT_NOTNULL(outer_axis, "IndirectLoad fixed tile outer axis %ld is not found.", outer_id);
  outer_axis->split_pair_other_id = inner_id;
  return af::SUCCESS;
}

// [边界化列分块] 行全驻留 × 全列使下游 VF 链的 tile 块远超平台 UB（如 [4,47360] 表：
// 1 行 = 189440B，VECOUT 4 块 = 757760B）。把 IndirectLoad 输出最内层连续轴（列）拆成
// 固定 TileOut/TileInner，并同步输出链全部节点视图。
// 列块必须整除列宽：GM 布局按整行连续存储（行宽 47360），merged 轴的元素线性偏移需等于
// a0×行宽 + a1T×列块；若列块不整除列宽（如 8192），行间距与块步长不匹配会导致偏移错位/越界。
constexpr int64_t kBoundaryFusionColumnTileElems = 8192L;
constexpr int64_t kColumnTileAlign = 8L;  // 32B 对齐（fp32）

// 列块必须严格小于列宽且整除：零值/越界校验拆成独立的前置返回，便于静态检查
// （G.EXP.22-CPP）识别除数非零。
bool IsExactDivisor(const int64_t value, const int64_t divisor) {
  if (divisor == 0L) {
    return false;
  }
  if (divisor < 0L) {
    return false;
  }
  if (divisor >= value) {
    return false;
  }
  return value % divisor == 0L;
}

int64_t PickColumnTile(const int64_t col_size) {
  // 优先：≤8192 的 8 倍数（32B 对齐）且整除列宽
  for (int64_t candidate = std::min(kBoundaryFusionColumnTileElems, col_size); candidate >= kColumnTileAlign;
       candidate -= kColumnTileAlign) {
    if (IsExactDivisor(col_size, candidate)) {
      return candidate;
    }
  }
  // fallback：行宽无 8 倍数因子（如 237790）时，选 ≤8192 的最大整除因子。线性偏移
  // merged×tile 仍精确等于 a0×行宽 + a1T×tile（整除保证），仅失去 32B 对齐，
  // 由 DataCopy 的非对齐/tail 路径处理。
  for (int64_t candidate = std::min(kBoundaryFusionColumnTileElems, col_size); candidate >= 8L; --candidate) {
    if (IsExactDivisor(col_size, candidate)) {
      return candidate;
    }
  }
  return col_size;
}

// [列分块] 收集需要同步列轴的节点：输出链 backward 闭包 + index 链。返回 false 表示输出链
// 无法识别（调用方保持原图）。
bool CollectColumnTileChain(const af::AscNodePtr &indirect_load, const af::AscNodePtr &output_store,
                            const std::vector<af::AscNodePtr> &index_region, NodeSet &chain) {
  if (!CollectSimtBackwardRegion({output_store}, indirect_load, chain)) {
    return false;
  }
  chain.emplace(indirect_load.get());
  // index 链（data/load/broadcast 等）的输出作为 IL 输入也会被拆列轴，必须把其节点一并纳入，
  // 否则其 sched.axis 残留原始列轴而 output 已拆成 outer/inner，导致
  // IdentifyZeroStrideAxisIndices 的 sched ⊆ output 断言失败。
  for (const auto &region_node : index_region) {
    if (region_node != nullptr) {
      chain.emplace(region_node.get());
    }
  }
  return true;
}

// [列分块] 把单个节点的输入 producer 加入闭包（已存在则跳过）。
void AddMissingInputOwners(const af::AscNode *node, NodeSet &chain, std::vector<const af::AscNode *> &extra_nodes,
                           bool &changed) {
  if (node == nullptr) {
    return;
  }
  auto *mutable_node = const_cast<af::AscNode *>(node);
  for (const auto &input : mutable_node->inputs()) {
    if (input == nullptr || input->anchor.GetOwnerNode() == nullptr) {
      continue;
    }
    auto *owner = dynamic_cast<af::AscNode *>(input->anchor.GetOwnerNode().get());
    if (owner != nullptr && chain.count(owner) == 0UL) {
      extra_nodes.push_back(owner);
      changed = true;
    }
  }
}

// [列分块] 输入链闭包：IL 的输入 producer（表 load1、index load/broadcast 及其上游）的输出
// tensor 作为下游输入会被拆列轴，其自身 sched.axis 必须同步，否则
// IdentifyZeroStrideAxisIndices 的 sched⊆output 断言失败。
void ExpandColumnTileInputClosure(NodeSet &chain) {
  for (bool changed = true; changed;) {
    changed = false;
    std::vector<const af::AscNode *> extra_nodes;
    for (const auto *chain_node : chain) {
      AddMissingInputOwners(chain_node, chain, extra_nodes, changed);
    }
    chain.insert(extra_nodes.begin(), extra_nodes.end());
  }
}

// [列分块] 把 tensor 视图里的列轴拆成 outer/inner；不含列轴（如标量）时跳过。
void SplitTensorColumnAxis(af::AscTensor *tensor, ascir::AxisId col_axis_id, ascir::AxisId col_outer,
                           ascir::AxisId col_inner, const af::Expression &inner_size) {
  if (tensor == nullptr) {
    return;
  }
  auto &attr = tensor->attr;
  if (std::find(attr.axis.begin(), attr.axis.end(), col_axis_id) == attr.axis.end()) {
    return;
  }
  const auto view =
      af::AxisUtils::SplitView({attr.axis, attr.repeats, attr.strides}, inner_size, col_outer, col_inner, col_axis_id);
  attr.axis = view.axis_ids;
  attr.repeats = view.repeats;
  attr.strides = view.strides;
}

bool NodeOutputsCarryColumnAxis(af::AscNode &node, ascir::AxisId col_outer, ascir::AxisId col_inner) {
  for (const auto &out : node.outputs()) {
    if (out == nullptr) {
      continue;
    }
    const auto &axis = out->attr.axis;
    if (std::find(axis.begin(), axis.end(), col_outer) == axis.end() ||
        std::find(axis.begin(), axis.end(), col_inner) == axis.end()) {
      return false;
    }
  }
  return true;
}

// [列分块] 调度轴同步拆分：IdentifyZeroStrideAxisIndices 要求 sched.axis ⊆ 每个 output 的
// attr.axis。仅当所有输出都确实带列轴（已拆成 outer/inner）时同步，任一输出不含列轴
// （如标量/单元素）时保持 sched.axis 原样，避免该输出上找不到拆分后的轴而断言。
void SyncNodeScheduleColumnAxis(af::AscNode &node, ascir::AxisId col_axis_id, ascir::AxisId col_outer,
                                ascir::AxisId col_inner) {
  if (!NodeOutputsCarryColumnAxis(node, col_outer, col_inner)) {
    return;
  }
  auto &sched_axis = node.attr.sched.axis;
  const auto sched_it = std::find(sched_axis.begin(), sched_axis.end(), col_axis_id);
  if (sched_it == sched_axis.end()) {
    return;
  }
  const auto pos = std::distance(sched_axis.begin(), sched_it);
  sched_axis.erase(sched_it);
  sched_axis.insert(sched_axis.begin() + pos, col_inner);
  sched_axis.insert(sched_axis.begin() + pos, col_outer);
}

// [列分块] tmp 缓冲需容纳一个列块：算子默认 tmp（如 8KB）在图改写期固定，列分块后单块变大
// （列块元素 × dtype），固定小尺寸会越界导致结果错误。
void EnlargeNodeTmpBuffers(af::AscNode &node, int64_t min_tmp_bytes) {
  for (auto &tmp_buffer : node.attr.tmp_buffers) {
    int64_t tmp_size = 0;
    if (tmp_buffer.buf_desc.size.IsValid() && tmp_buffer.buf_desc.size.GetConstValue(tmp_size) && tmp_size > 0 &&
        tmp_size < min_tmp_bytes) {
      tmp_buffer.buf_desc.size = af::Symbol(min_tmp_bytes);
    }
  }
}

void ApplyColumnTileToNode(af::AscNode &node, ascir::AxisId col_axis_id, ascir::AxisId col_outer,
                           ascir::AxisId col_inner, const af::Expression &inner_size, int64_t min_tmp_bytes) {
  for (const auto &out : node.outputs()) {
    SplitTensorColumnAxis(out, col_axis_id, col_outer, col_inner, inner_size);
  }
  for (const auto &in : node.inputs()) {
    SplitTensorColumnAxis(in, col_axis_id, col_outer, col_inner, inner_size);
  }
  SyncNodeScheduleColumnAxis(node, col_axis_id, col_outer, col_inner);
  EnlargeNodeTmpBuffers(node, min_tmp_bytes);
}

// [列分块] 确保 IL 输入走 GM 直读（direct-GM），不按全量驻留 UB。0002 由
// AnnotateSimtTemplateRoles 完成了该标注；部分图（如含复合 index_select 链）未走到该标注时
// input 会全量计入 UB（如 0030 的 228MB），列分块无法收敛。此处按 0002 的 role 约定补齐
// （仅当 producer 尚未标注时，避免覆盖既有语义）。
void MarkColumnTileInputRoles(const af::AscNodePtr &indirect_load) {
  for (size_t input_idx = 0UL; input_idx < static_cast<size_t>(kIndirectLoadInputCount); ++input_idx) {
    const auto producer = ascgen_utils::indirect_load::GetInputProducer(indirect_load, input_idx);
    if (producer == nullptr) {
      continue;
    }
    if (ascgen_utils::indirect_load::GetTemplateRole(producer) != ascgen_utils::indirect_load::TemplateRole::kNone) {
      continue;
    }
    (void)ascgen_utils::indirect_load::SetTemplateRole(
        producer, input_idx == ascgen_utils::indirect_load::kInputTensorIndex
                      ? ascgen_utils::indirect_load::TemplateRole::kSimtInputBoundary
                      : ascgen_utils::indirect_load::TemplateRole::kSimtDirectGmBoundary);
  }
}

// [列分块] 收集多分支 Store 根与链集合：以 IL 输出前向闭包内全部 Store 为根收集
// backward 并集，并校验覆盖全部计算节点。IndirectLoad 输出可扇出到多条 Store 链：仅以
// 单个 output_store 收集 backward 闭包时，其余分支的 tensor 视图/sched 轴不会同步拆列轴，
// 调度期 GenTilingGroup 的轴组一致性校验会因 [col_outer,col_inner] 与旧列轴混用而失败
// （如 fmod 同时直出 store 与经 gt/where 分支）。任一校验不满足返回 false（放弃列分块，
// 此时尚未建轴，原图不变）。
// chain 返回完整列分块同步集合（脊 + index 链 + 输入闭包）；ub_resident 返回预算口径的
// "脊"快照（backward 输出链 + IL 本身——这些节点每家驻留一份列块，含汇入 side-input
// 的物化 tile）。其后加入的 index 链与 ExpandColumnTileInputClosure 递归收进来的输入
// producer（表 Load 等）为 GM 直读 / 寄存器级消费的"免租户"，不驻留列块缓冲。
// [数据汇点收集] backward 收集根取全部数据汇点：Store、Workspace 与 Output。融合图改
// 写期 ProcessOutputNodes 会把不直连的 Output 替换为 Workspace——其类型既不在
// IsIOBuffer 豁免集、也不是 Store；只认 Store 会让这种旁路汇点（IL→…→Workspace）的
// 整条生产链落在 backward 之外，被覆盖校验误判为"not covered"而静默放弃列分块（该图
// 若依赖拆块满足 UB，则静态 UB 过滤判死全模板）。Output 虽被 IsIOBuffer 豁免覆盖校
// 验，其生产链仍应纳入 backward 以同步拆轴（根治两根不对称，替代对旁路节点做豁免
// ——豁免判据因 tensor attr 跨节点共享会引入真实 AXIS_GROUP 失败，见检视）。
// store_count 返回真·Store 计数：多分支（≥2 条 Store 输出链）才进预算收缩——
// Store→Output 的单链图 Output 只是汇聚点，不构成"多分支"（P1-A：汇点作门禁信号
// 会让单链图也过预算模型，块被保守上界压小、性能 ratio 回归）。
void CollectDataSinkRoots(af::AscGraph &graph, const af::AscNodePtr &output_store, const NodeSet &consumer_closure,
                          NodePath &sink_roots, size_t &store_count) {
  store_count = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    const bool is_data_sink =
        node != nullptr && (ScheduleUtils::IsStore(node) || af::ops::IsOps<af::ascir_op::Workspace>(node) ||
                            af::ops::IsOps<af::ascir_op::Output>(node));
    if (is_data_sink && consumer_closure.count(node.get()) != 0UL) {
      sink_roots.emplace_back(node);
      if (ScheduleUtils::IsStore(node)) {
        ++store_count;
      }
    }
  }
  if (sink_roots.empty() && output_store != nullptr) {
    sink_roots.emplace_back(output_store);
    store_count = 1UL;
  }
}

// [P1-B 最小改动面] 覆盖校验豁免类汇点（Output，IsIOBuffer 豁免）与新引入的
// Workspace 从 chain 擦除：覆盖校验不依赖它们在链内，留在 chain 只会放大拆轴面
// （Output/Workspace 的输出张量是 GM 侧描述，视图不该被列轴改写）与预算分母。
// Store 保持原版行为留在 chain（其输入视图同步拆轴是既有语义）。
static void EraseNonStoreSinksFromChain(const NodePath &sink_roots, NodeSet &chain) {
  for (const auto &sink : sink_roots) {
    if (sink != nullptr &&
        (af::ops::IsOps<af::ascir_op::Output>(sink) || af::ops::IsOps<af::ascir_op::Workspace>(sink))) {
      chain.erase(sink.get());
    }
  }
}

// [覆盖校验] IL 前向闭包内的计算节点（非 IO/Buffer 豁免类）必须全部落在 backward 并
// 集内；任一未覆盖即拒绝列分块（此时尚未建轴，原图不变），GELOGW 带节点名/类型。
static bool ValidateConsumerCoverage(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                     const NodeSet &consumer_closure, const NodeSet &chain) {
  for (const auto &node : graph.GetAllNodes()) {
    if (node == nullptr || consumer_closure.count(node.get()) == 0UL || ScheduleUtils::IsIOBuffer(node) ||
        ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    if (chain.count(node.get()) == 0UL) {
      GELOGW(
          "[IndirectLoad] boundary fusion column tile skipped: consumer node[%s] (type[%s]) is not covered by "
          "any data-sink backward region, give up column tiling on node[%s].",
          node->GetNamePtr(), node->GetTypePtr(), indirect_load->GetNamePtr());
      return false;
    }
  }
  return true;
}

bool CollectBoundaryFusionChain(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                const af::AscNodePtr &output_store, const std::vector<af::AscNodePtr> &index_region,
                                NodePath &sink_roots, NodeSet &chain, NodeSet &ub_resident, size_t &store_count) {
  NodeSet consumer_closure;
  CollectSimtOutputConsumerClosure(indirect_load, consumer_closure);
  CollectDataSinkRoots(graph, output_store, consumer_closure, sink_roots, store_count);
  if (sink_roots.empty() || !CollectSimtBackwardRegion(sink_roots, indirect_load, chain)) {
    return false;
  }
  chain.emplace(indirect_load.get());
  EraseNonStoreSinksFromChain(sink_roots, chain);
  ub_resident = chain;
  for (const auto &region_node : index_region) {
    if (region_node != nullptr) {
      chain.emplace(region_node.get());
    }
  }
  if (!ValidateConsumerCoverage(graph, indirect_load, consumer_closure, chain)) {
    return false;
  }
  ExpandColumnTileInputClosure(chain);
  return true;
}

// [多分支 UB 预算模型] 收集预算口径输入：dtype_bytes 取脊上 tensor dtype 的最大字节
// （fp32=4B、fp16/bf16=2B，混合链取 max——每份按最大字节为上界；取不到时回退 4B）；
// tmp_orig_bytes 为链上每块 tmp 的图改写期固定值（非常量按 0 记，由候选宽 ×4B 的动态
// 口径覆盖）。
void CollectUbBudgetModel(const NodeSet &ub_resident, const NodeSet &chain, int64_t &dtype_bytes,
                          std::vector<int64_t> &tmp_orig_bytes) {
  dtype_bytes = 0L;
  for (const auto *resident : ub_resident) {
    if (resident == nullptr) {
      continue;
    }
    for (const auto &out : const_cast<af::AscNode *>(resident)->outputs()) {
      if (out == nullptr) {
        continue;
      }
      const int64_t bytes = static_cast<int64_t>(af::GetSizeByDataType(out->attr.dtype));
      if (bytes > 0) {
        dtype_bytes = std::max(dtype_bytes, bytes);
      }
    }
  }
  if (dtype_bytes <= 0) {
    dtype_bytes = 4L;
  }
  for (const auto *chain_node : chain) {
    if (chain_node == nullptr) {
      continue;
    }
    for (const auto &tmp_buffer : const_cast<af::AscNode *>(chain_node)->attr.tmp_buffers) {
      int64_t tmp_size = 0;
      if (tmp_buffer.buf_desc.size.IsValid() && tmp_buffer.buf_desc.size.GetConstValue(tmp_size) && tmp_size > 0) {
        tmp_orig_bytes.emplace_back(tmp_size);
      } else {
        tmp_orig_bytes.emplace_back(0L);
      }
    }
  }
}

// [P1-2 分母口径] 把 chain 里会物化驻留 UB 的 vectorized 侧链节点并入预算分母（脊之外）。
// 背景：ApplyColumnTileToNode 对 chain 全员的 inputs/outputs 都拆列轴，其中汇入 VF 输出链
// 的 side-input（vectorized 视图）发射走 MTE2 向量搬运，整列块物化进 UB——静态 UB 过滤
// 按模板真实用量会计入它们；预算分母若只算脊（backward 输出链 + IL），口径与终审分叉：
// 预筛放行的块偏大，终审按真实份数复核被毙，本可收缩出的可行块未被探索（融合白丢）。
// 口径（保守侧）：
// 1) gm_direct_excluded（IL 表/index 输入的直接 producer，由 caller 用 GetInputProducer
//    构造）：SIMT fused body 直接 __gm__ 寻址，不驻留，排除；
// 2) 输出视图带 vectorized_axis 的节点：按 MTE2 物化驻留计入；
// 3) 非 vectorized 侧链（标量/边界形态，寄存器级消费）：不驻留，不计；
// 4) 远端 producer 误计（实际被折叠为 GM 直读）只会让分母偏大、块偏小——安全侧。
void IncludeVectorizedSideTenants(const NodeSet &chain, const NodeSet &gm_direct_excluded, NodeSet &ub_resident) {
  for (const auto *chain_node : chain) {
    if (chain_node == nullptr || ub_resident.count(chain_node) != 0UL || gm_direct_excluded.count(chain_node) != 0UL) {
      continue;
    }
    for (const auto &out : const_cast<af::AscNode *>(chain_node)->outputs()) {
      if (out != nullptr && !out->attr.vectorized_axis.empty()) {
        ub_resident.emplace(chain_node);
        break;
      }
    }
  }
}

// [多分支 UB 预算求解] 在 usable 预算内求最大 8 对齐整除列块。需求模型（安全侧粗估，
// 非精确账本，勿据此对账）：驻留集合（脊 + vectorized 侧链租户，见
// IncludeVectorizedSideTenants）每家的窗口物化面 = 窗口行乘子 × w × dtype_bytes
// （1D 列块窗口行乘子恒 1，window_row_total = 驻留张量数，多 Store 收缩路径行为
// 不变；R5 广播窗口按视图物化面行数求和传入，见 ResplitBroadcastWindowColumnTile）
// + 每块 tmp 占
// max(固定值, w×4B)（tmp 侧 4B 为保守上界，fp16 实际 2B——保守套保守，只放大不缩小）。
// 有意未计入的口径：流水/乒乓双缓冲按单份驻留计；多输出节点按一份计；ub_size 为平台
// 整池口径（32KB 预留对齐 IL dcache）。偏保守方向最坏结果是块偏小（循环变多、性能
// 损失）；偏乐观方向（块偏大）由静态 UB 过滤按模板真实用量兜底回退，均不产生错误
// 数据。8 对齐因子死路（列宽无 8 倍数因子，如素数列宽）或 tmp 计入后预算不足时，与
// PickColumnTile 的非对齐 fallback 同口径降级 step-1：取预算内最大整除因子，仅失去
// 32B 对齐（由 DataCopy 非 8 对齐/tail 路径处理），避免静默保持超预算大块后被静态
// UB 过滤判死全模板。无解（预算容不下任何 ≥8 的整除因子）返回 0，由 caller 放弃
// 列分块走回退，不返回原大块（否则与上述 fail-safe 语义自相矛盾）。
int64_t SolveUbBudgetColumnTile(int64_t col_size, int64_t col_tile, int64_t usable, int64_t window_row_total,
                                int64_t dtype_bytes, const std::vector<int64_t> &tmp_orig_bytes) {
  const int64_t budget_elems = usable / (dtype_bytes * window_row_total);
  const auto ub_demand = [&window_row_total, &dtype_bytes, &tmp_orig_bytes](int64_t w) {
    int64_t total = window_row_total * w * dtype_bytes;
    for (const int64_t orig : tmp_orig_bytes) {
      total += std::max(orig, w * 4L);
    }
    return total;
  };
  int64_t capped = std::min(col_tile, budget_elems);
  capped -= capped % kColumnTileAlign;
  while (capped >= kColumnTileAlign && !(IsExactDivisor(col_size, capped) && ub_demand(capped) <= usable)) {
    capped -= kColumnTileAlign;
  }
  if (capped < kColumnTileAlign) {
    capped = std::min(col_tile, budget_elems);
    while (capped >= kColumnTileAlign && !(IsExactDivisor(col_size, capped) && ub_demand(capped) <= usable)) {
      --capped;
    }
  }
  return (capped >= kColumnTileAlign) ? capped : 0L;
}

// [列分块] 按生效块宽建轴并应用到链上全部节点：拆列轴（col_outer/col_inner）、tmp 扩容
// （与 applied 块宽对齐——收缩后按 applied 口径扩容，与"缩块省 UB"的初衷一致，未收缩时
// 等于原行为；4B 对 fp16/bf16 为保守上界，扩容只放大不缩小，桶大水小不会错）、标记
// IL 输入 GM 直读角色与 tile 内跨度属性。col_outer_id 非空时回写新建的列外块轴 id
// （R5 列内轴预算再切分需将其并入 outer 子集，缺省不回写）。
af::Status ApplyBoundaryFusionColumnTile(af::AscGraph &graph, const NodeSet &chain, const af::AscNodePtr &indirect_load,
                                         const ascir::AxisId col_axis_id, int64_t applied_col_tile,
                                         ascir::AxisId *col_outer_id) {
  ascir::AxisId col_outer = af::kIdNone;
  ascir::AxisId col_inner = af::kIdNone;
  GE_ASSERT_SUCCESS(CreateFixedTileSplit(graph, col_axis_id, col_outer, col_inner, applied_col_tile));
  if (col_outer_id != nullptr) {
    *col_outer_id = col_outer;
  }
  const auto *inner_axis = graph.FindAxis(col_inner);
  GE_ASSERT_NOTNULL(inner_axis);
  const int64_t min_tmp_bytes = applied_col_tile * 4L;
  for (const auto *chain_node : chain) {
    if (chain_node != nullptr) {
      ApplyColumnTileToNode(*const_cast<af::AscNode *>(chain_node), col_axis_id, col_outer, col_inner, inner_axis->size,
                            min_tmp_bytes);
    }
  }
  MarkColumnTileInputRoles(indirect_load);
  const auto il_op_desc = indirect_load->GetOpDesc();
  if (il_op_desc != nullptr) {
    // 标记单次 SIMT 调用的 tile 内跨度，供 lowering metadata 只在 boundary fusion 列分块场景
    // 把 inner span 从整列宽改为列块大小。
    (void)af::AttrUtils::SetInt(il_op_desc, "af.internal.indirect_load.column_tile_inner", applied_col_tile);
  }
  GELOGI("[IndirectLoad] boundary fusion column tile %ld applied for node[%s].", applied_col_tile,
         indirect_load->GetNamePtr());
  return af::SUCCESS;
}

constexpr int64_t kWindowDoubleBufferScale = 2L;

// 首次分块和广播窗口收缩共用同一预算：逐行对齐、双缓冲、IL 预留和链上临时空间。
static int64_t WindowUbDemand(int64_t width, int64_t rows, int64_t dtype_bytes,
                              const std::vector<int64_t> &tmp_orig_bytes) {
  constexpr int64_t kBlockBytes = 32L;
  const int64_t row_bytes = (width * dtype_bytes + kBlockBytes - 1L) / kBlockBytes * kBlockBytes;
  int64_t total = kWindowDoubleBufferScale * rows * row_bytes + kIndirectLoadUbReservedBytes;
  for (const int64_t orig : tmp_orig_bytes) {
    total += std::max(orig, width * 4L);
  }
  return total;
}

bool CanKeepWholeColumn(int64_t col_size, int64_t ub_size, int64_t resident_count, int64_t dtype_bytes,
                        const std::vector<int64_t> &tmp_orig_bytes) {
  // 保留原列宽上限。未拆列时外轴仍可按行切分，只需验证最小的一行窗口。
  return col_size <= kBoundaryFusionColumnTileElems &&
         WindowUbDemand(col_size, resident_count, dtype_bytes, tmp_orig_bytes) <= ub_size;
}

int64_t ShrinkTileByUbBudget(const NodeSet &chain, NodeSet &ub_resident, const af::AscNodePtr &indirect_load,
                             int64_t col_size, int64_t col_tile, size_t store_count) {
  int64_t ub_size = 0L;
  if (!TryGetIndirectLoadPlatformUbSize(ub_size) || ub_size <= kIndirectLoadUbReservedBytes) {
    return col_tile;
  }
  NodeSet gm_direct_excluded;
  for (size_t input_idx = 0UL; input_idx < static_cast<size_t>(kIndirectLoadInputCount); ++input_idx) {
    const auto producer = ascgen_utils::indirect_load::GetInputProducer(indirect_load, input_idx);
    if (producer != nullptr) {
      gm_direct_excluded.emplace(producer.get());
    }
  }
  IncludeVectorizedSideTenants(chain, gm_direct_excluded, ub_resident);
  int64_t dtype_bytes = 4L;
  std::vector<int64_t> tmp_orig_bytes;
  CollectUbBudgetModel(ub_resident, chain, dtype_bytes, tmp_orig_bytes);
  const int64_t window_row_total = static_cast<int64_t>(std::max<size_t>(ub_resident.size(), 1UL));
  if (CanKeepWholeColumn(col_size, ub_size, window_row_total, dtype_bytes, tmp_orig_bytes)) {
    return col_size;
  }
  if (store_count <= 1UL) {
    return col_tile;
  }
  const int64_t solved = SolveUbBudgetColumnTile(col_size, col_tile, ub_size - kIndirectLoadUbReservedBytes,
                                                 window_row_total, dtype_bytes, tmp_orig_bytes);
  if (solved <= 0) {
    // [P1-1 fail-safe] 预算容不下任何 ≥8 的整除因子：返回 0 由 caller 放弃列分块（不建
    // 轴，原图不变），形态决策交还上游调度走回退路径——避免按原大块建轴后被静态 UB
    // 过滤判死全模板（afError，根因 B 复发）。
    GELOGW(
        "[IndirectLoad] boundary fusion column tile abandoned: no feasible tile within ub=%ld, window_row_total=%ld, "
        "dtype_bytes=%ld, keep whole column and fall back, node[%s].",
        ub_size, window_row_total, dtype_bytes, indirect_load->GetNamePtr());
    return 0L;
  }
  GELOGI(
      "[IndirectLoad] boundary fusion column tile budget: ub=%ld, window_row_total=%ld, tmp_bufs=%zu, dtype_bytes=%ld, "
      "tile=%ld (picked %ld), node[%s].",
      ub_size, window_row_total, tmp_orig_bytes.size(), dtype_bytes, solved, col_tile, indirect_load->GetNamePtr());
  return solved;
}

af::Status SplitBoundaryFusionColumnTile(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                         const af::AscNodePtr &output_store,
                                         const std::vector<af::AscNodePtr> &index_region) {
  const auto &out_attr = indirect_load->outputs()[0]->attr;
  if (out_attr.axis.size() < 2UL) {
    return af::SUCCESS;
  }
  const ascir::AxisId col_axis_id = out_attr.axis.back();
  const auto *col_axis = graph.FindAxis(col_axis_id);
  GE_ASSERT_NOTNULL(col_axis);
  int64_t col_size = 0;
  if (!col_axis->size.GetConstValue(col_size)) {
    return af::SUCCESS;
  }
  const int64_t col_tile = PickColumnTile(col_size);
  if (col_tile >= col_size) {
    return af::SUCCESS;  // 找不到整除列块（或列本身很小），保持整列
  }
  NodePath sink_roots;
  NodeSet chain;
  NodeSet ub_resident;
  size_t store_count = 0UL;
  if (!CollectBoundaryFusionChain(graph, indirect_load, output_store, index_region, sink_roots, chain, ub_resident,
                                  store_count)) {
    return af::SUCCESS;
  }
  const int64_t applied_col_tile =
      ShrinkTileByUbBudget(chain, ub_resident, indirect_load, col_size, col_tile, store_count);
  if (applied_col_tile <= 0L || applied_col_tile == col_size) {
    return af::SUCCESS;  // 整列可驻留或无可行块宽，均不创建列轴。
  }
  return ApplyBoundaryFusionColumnTile(graph, chain, indirect_load, col_axis_id, applied_col_tile);
}

// [R5 列内轴预算再切分] 链与驻留集合收集：与首次列分块同口径（同参数重收集：两时点
// 间仅角色标注变化，图结构未变，收集结果一致），失败时整体不切（fail-safe）。
static bool CollectBroadcastWindowResidentSet(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                              const af::AscNodePtr &output_store,
                                              const std::vector<af::AscNodePtr> &index_region, NodeSet &chain,
                                              NodeSet &ub_resident) {
  NodePath sink_roots;
  size_t store_count = 0UL;
  if (!CollectBoundaryFusionChain(graph, indirect_load, output_store, index_region, sink_roots, chain, ub_resident,
                                  store_count)) {
    return false;
  }
  NodeSet gm_direct_excluded;
  for (size_t input_idx = 0UL; input_idx < static_cast<size_t>(kIndirectLoadInputCount); ++input_idx) {
    const auto producer = ascgen_utils::indirect_load::GetInputProducer(indirect_load, input_idx);
    if (producer != nullptr) {
      gm_direct_excluded.emplace(producer.get());
    }
  }
  IncludeVectorizedSideTenants(chain, gm_direct_excluded, ub_resident);
  return true;
}

// [R5 行乘子] 驻留张量在行维上的物化行数（按输出取 max，多输出节点计一份与旧口径
// 一致）：视图 repeat 非常量（动态 shape）或视图非法时返回 false（保守侧：整体放弃
// 再切分）；缺该轴的输出（如标量）按乘 1 计。行乘子总和 ≤ 0（驻留集合为空的异常
// 形态，预算模型无意义）同样返回 false，由 caller 按不切处理。
static bool CalcBroadcastWindowRowTotal(const NodeSet &ub_resident, const std::vector<af::AxisId> &row_axes,
                                        int64_t &window_row_total) {
  window_row_total = 0L;
  for (const auto *resident : ub_resident) {
    if (resident == nullptr) {
      continue;
    }
    int64_t node_rows = 1L;
    for (const auto &out : const_cast<af::AscNode *>(resident)->outputs()) {
      if (out == nullptr) {
        continue;
      }
      const auto &attr = out->attr;
      if (attr.axis.size() != attr.repeats.size()) {
        return false;  // 视图非法：行乘子不可判定，保持 R5 原布局
      }
      int64_t view_rows = 1L;
      for (size_t axis_index = 0UL; axis_index < attr.axis.size(); ++axis_index) {
        if (std::find(row_axes.begin(), row_axes.end(), attr.axis[axis_index]) == row_axes.end()) {
          continue;
        }
        int64_t repeat = 0L;
        if (!attr.repeats[axis_index].GetConstValue(repeat) || repeat <= 0L) {
          return false;  // 动态行乘子：预算不可静态判定，保持 R5 原布局
        }
        view_rows *= repeat;
      }
      node_rows = std::max(node_rows, view_rows);
    }
    window_row_total += node_rows;
  }
  return window_row_total > 0L;
}

// [R5 过滤器口径对齐] 需求模型按静态 UB 过滤器的真实计量口径包络（B0Y6 实测校准）：
// ① 每份驻留物化面按 32B 块对齐（w=1025 元素 ×4B=4100B → 4128B）；
// ② 队列张量双缓冲 ×2（partition 期的 queue 分配在再切分时点不可预知，保守全额
//    放大；实测 C0/nddma 放大系数 1.37/1.57，×2 包络留 ≥27% 裕量）；
// ③ IL 预留（dcache/tmp/sync）计入需求侧，usable_ub_bytes 取平台 UB 整池。
// 求解器内部需求为行乘子 × w × dtype 的未对齐式：传入等效行乘子（×2 双缓冲）与
// 扣除预留的预算，除 32B 对齐项（≤2%）外与本处需求模型等价（因子档距 ≥5 倍，
// 边界不翻转）。返回再切分后的列内轴宽；现块宽整列需求已满足（求解器只返回严格
// 小于列宽的整除因子，避免无谓缩小窗口增加列块循环）或无解（容不下任何 ≥8 的
// 整除因子）时返回 0（不切）。
static int64_t SolveBroadcastWindowInnerWidth(int64_t col_size, int64_t usable_ub_bytes, int64_t window_row_total,
                                              int64_t dtype_bytes, const std::vector<int64_t> &tmp_orig_bytes,
                                              const char *node_name) {
  if (WindowUbDemand(col_size, window_row_total, dtype_bytes, tmp_orig_bytes) <= usable_ub_bytes) {
    return 0L;
  }
  const int64_t solved =
      SolveUbBudgetColumnTile(col_size, col_size, usable_ub_bytes - kIndirectLoadUbReservedBytes,
                              kWindowDoubleBufferScale * window_row_total, dtype_bytes, tmp_orig_bytes);
  if (solved <= 0) {
    GELOGW(
        "[IndirectLoad] broadcast window column resplit abandoned: no feasible inner width within ub=%ld, "
        "window_row_total=%ld, scale=%ld, dtype_bytes=%ld, node[%s].",
        usable_ub_bytes, window_row_total, kWindowDoubleBufferScale, dtype_bytes, node_name);
    return 0L;
  }
  GELOGI(
      "[IndirectLoad] broadcast window column resplit: ub=%ld, window_row_total=%ld, scale=%ld, tmp_bufs=%zu, "
      "dtype_bytes=%ld, col=%ld, inner=%ld, node[%s].",
      usable_ub_bytes, window_row_total, kWindowDoubleBufferScale, tmp_orig_bytes.size(), dtype_bytes, col_size, solved,
      node_name);
  return solved;
}

// 列块窗口写回模板逻辑视图：input/index/output 统一为 [行, 列块, 块内列]。广播维（原
// stride 为 0）在列块与块内列上的 repeat 固定为 1，稠密维分别为块数与块宽。
static void ApplyColumnBlockWindowToView(ascgen_utils::indirect_load::TemplateLogicalView &view,
                                         const std::vector<af::AxisId> &axes, const af::Expression &blocks,
                                         const af::Expression &width) {
  for (auto *layout : {&view.input, &view.index}) {
    const auto stride = layout->strides.back();
    const bool broadcast = af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) == af::TriBool::kTrue;
    layout->axis_ids = axes;
    layout->physical_repeats = {broadcast ? af::sym::kSymbolOne : blocks, layout->physical_repeats.front(),
                                broadcast ? af::sym::kSymbolOne : width};
    layout->strides = {width * stride, layout->strides.front(), stride};
    layout->sizes = {blocks, layout->sizes.front(), width};
    layout->kind = ascgen_utils::indirect_load::IndirectLoadLayoutKind::kStrided;
  }
  // SIMT 在 UB 内线性写入窗口，GM 的原始行距只属于下游 Store 的物理视图。
  view.output.axis_ids = axes;
  view.output.sizes = {blocks, view.output.sizes.front(), width};
  view.output.strides = {view.output.sizes[1] * width, width, af::sym::kSymbolOne};
}

// 把列块窗口视图提交到 IndirectLoad 节点：回写模板视图与访存信息，并记录块内列宽
// （column_tile_inner，供下游读取）。
static af::Status CommitColumnBlockWindow(const af::AscNodePtr &indirect_load,
                                          const ascgen_utils::indirect_load::TemplateLogicalView &view, int64_t tile) {
  auto *ir = indirect_load->attr.ir_attr->DownCastTo<af::ascir_op::IndirectLoad::AscIndirectLoadIrAttrDef>();
  GE_ASSERT_NOTNULL(ir);
  GE_ASSERT_SUCCESS(ir->SetAxis(1L));
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::SetTemplateLogicalView(indirect_load, view));
  ascgen_utils::indirect_load::IndirectLoadAccessInfo access_info;
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::AnalyzeIndirectLoadAccess(indirect_load, view, access_info));
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::SetIndirectLoadAccessInfo(indirect_load, access_info));
  GE_ASSERT_TRUE(
      af::AttrUtils::SetInt(indirect_load->GetOpDesc(), "af.internal.indirect_load.column_tile_inner", tile));
  return af::SUCCESS;
}

// 仅迁移完整的列轴对。无关标量和行视图不参与迁移，不能残留部分旧列轴。
static bool CanRebuildWindowChain(af::AscGraph &graph, const NodeSet &chain, const std::vector<af::AxisId> &axes) {
  const auto uses_column = [&axes](const std::vector<af::AxisId> &ids) {
    return std::find(ids.begin(), ids.end(), axes[1]) != ids.end() ||
           std::find(ids.begin(), ids.end(), axes[2]) != ids.end();
  };
  const auto compatible = [&](const af::AscTensor *tensor) {
    if (tensor == nullptr || !uses_column(tensor->attr.axis)) {
      return true;
    }
    const auto &attr = tensor->attr;
    return attr.axis == axes && attr.strides.size() == axes.size() && attr.repeats.size() == axes.size();
  };
  for (const auto &node : graph.GetAllNodes()) {
    if (chain.count(node.get()) == 0UL) {
      continue;
    }
    const auto &sched = node->attr.sched.axis;
    if (uses_column(sched) && sched != axes) {
      return false;
    }
    for (const auto *input : node->inputs()) {
      if (!compatible(input)) {
        return false;
      }
    }
    for (const auto *output : node->outputs()) {
      if (!compatible(output) || (sched == axes && output != nullptr && output->attr.axis != axes)) {
        return false;
      }
    }
  }
  return true;
}

// 多源由 lowering 按各自视图寻址。唯一 Load 若沿列广播，必须能证明其实际行距。
static bool PrepareWindowIndex(const af::AscNodePtr &indirect_load, const NodePath &index_region,
                               const std::vector<af::AxisId> &axes,
                               ascgen_utils::indirect_load::TemplateLogicalView &view) {
  NodeSet region;
  CollectInputRegionMembers(indirect_load, ascgen_utils::indirect_load::kIndexTensorIndex, region);
  af::AscNodePtr source;
  size_t load_count = 0UL;
  for (const auto &node : index_region) {
    if (region.count(node.get()) == 0UL || !af::ops::IsOps<af::ascir_op::Load>(node)) {
      continue;
    }
    if (node->outputs().empty() || node->outputs()[0]->attr.axis != axes) {
      return false;
    }
    ++load_count;
    source = node;
  }
  if (load_count != 1UL) {
    return true;
  }
  const auto &attr = source->outputs()[0]->attr;
  const auto block_zero = af::SymbolicUtils::StaticCheckEq(attr.strides[1], af::sym::kSymbolZero);
  const auto column_zero = af::SymbolicUtils::StaticCheckEq(attr.strides[2], af::sym::kSymbolZero);
  if (block_zero == af::TriBool::kFalse && column_zero == af::TriBool::kFalse) {
    return true;
  }
  if (block_zero != af::TriBool::kTrue || column_zero != af::TriBool::kTrue) {
    return false;
  }
  view.index.strides = {attr.strides.front(), af::sym::kSymbolZero};
  view.index.physical_repeats = {attr.repeats.front(), af::sym::kSymbolOne};
  return true;
}

// 将已校验的同轴链从 [row, col_outer, col_inner] 改写为物理 [row, block, column]。
static void RewriteColumnBlockWindowChain(af::AscGraph &graph, const NodeSet &chain,
                                          const std::vector<af::AxisId> &old_axes, const std::vector<af::AxisId> &axes,
                                          const af::Expression &blocks, const af::Expression &width) {
  const auto block = axes.front();
  const auto column = axes.back();
  const auto update = [&](af::AscTensor *tensor) {
    if (tensor == nullptr || tensor->attr.axis != old_axes) {
      return;
    }
    auto &attr = tensor->attr;
    const auto stride = attr.strides.back();
    const bool broadcast = af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) == af::TriBool::kTrue;
    attr.axis = {old_axes.front(), block, column};
    attr.repeats = {attr.repeats.front(), broadcast ? af::sym::kSymbolOne : blocks,
                    broadcast ? af::sym::kSymbolOne : width};
    attr.strides = {attr.strides.front(), width * stride, stride};
  };
  for (const auto &node : graph.GetAllNodes()) {
    if (chain.count(node.get()) == 0UL) {
      continue;
    }
    for (auto *tensor : node->inputs()) {
      update(tensor);
    }
    for (auto *tensor : node->outputs()) {
      update(tensor);
    }
    if (node->attr.sched.axis == old_axes) {
      node->attr.sched.axis = axes;
    }
  }
}

// 行广播使 [行, 列块] 不可线性合并。将列块提到最外层，使 SIMT 的线性 output_index
// 与 VF 的窗口次序一致；整除分解没有尾块，不引入依赖 TileInner 的第二对调度轴。
static af::Status BuildColumnBlockWindow(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                         const NodePath &index_region, const NodeSet &chain, int64_t tile,
                                         std::vector<af::AxisId> &outer_subset, BroadcastWindowMode &mode) {
  ascgen_utils::indirect_load::TemplateLogicalView view;
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetTemplateLogicalView(indirect_load, view));
  const auto old_axes = indirect_load->outputs()[0]->attr.axis;
  // tile 是 caller 求得的块内列宽，恒为正。零值与负值校验各自做成独立的前置返回，并
  // 紧邻块数除法，便于静态检查（G.EXP.22-CPP）识别除数非零。
  if (tile == 0L) {
    GELOGE(af::FAILED, "[IndirectLoad] column block window tile is zero, node[%s].", indirect_load->GetNamePtr());
    return af::FAILED;
  }
  if (tile < 0L) {
    GELOGE(af::FAILED, "[IndirectLoad] column block window tile %ld is negative, node[%s].", tile,
           indirect_load->GetNamePtr());
    return af::FAILED;
  }
  int64_t columns = 0L;
  if (view.output.sizes.size() != 2UL || view.input.sizes.size() != 2UL || view.index.sizes.size() != 2UL ||
      !view.output.sizes.back().GetConstValue(columns) || columns <= 0L || !IsExactDivisor(columns, tile) ||
      !CanRebuildWindowChain(graph, chain, old_axes) ||
      !PrepareWindowIndex(indirect_load, index_region, old_axes, view)) {
    GELOGI("[IndirectLoad] Reject incompatible column block window for node[%s].", indirect_load->GetNamePtr());
    mode = BroadcastWindowMode::kRejected;
    return af::SUCCESS;
  }
  const auto width = af::Symbol(tile);
  // columns 已由整数 tile 整除校验；使用整数除法让除零规则能识别已校验的除数。
  const auto blocks = af::Symbol(columns / tile);
  const auto block = graph.CreateAxis("window_block", blocks).id;
  const auto column = graph.CreateAxis("window_column", width).id;
  const std::vector<af::AxisId> axes{block, old_axes.front(), column};
  // 物理视图保留 [行, 列块, 块内列]，使 Store 可以一次跨行搬运；不让未对齐的
  // 整窗字节数进入 MTE 的外层循环步长。共享 tensor 首次更新后不再匹配 old_axes。
  RewriteColumnBlockWindowChain(graph, chain, old_axes, axes, blocks, width);
  ApplyColumnBlockWindowToView(view, axes, blocks, width);
  GE_ASSERT_SUCCESS(CommitColumnBlockWindow(indirect_load, view, tile));
  outer_subset = {block};
  mode = BroadcastWindowMode::kFixed;
  return af::SUCCESS;
}

// [R5 列内轴预算再切分] 收集广播窗口的 UB 预算模型并求收缩后的列内轴宽度：链/预算
// 分母口径与首次列分块同源（同参数重收集：两时点间仅角色标注变化，图结构未变，收集
// 结果一致），收集到的链经 chain 回传给 caller 落地切分。链收集失败、行乘子非常量
// （动态 shape）或无解（容不下任何 ≥8 的整除因子）时返回 0，caller 保持 R5 原布局。
static int64_t SolveBroadcastWindowInnerWidthForGraph(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                                      const af::AscNodePtr &output_store,
                                                      const std::vector<af::AscNodePtr> &index_region,
                                                      const std::vector<af::AxisId> &row_axes, int64_t col_size,
                                                      int64_t usable_ub_bytes, NodeSet &chain) {
  NodeSet ub_resident;
  if (!CollectBroadcastWindowResidentSet(graph, indirect_load, output_store, index_region, chain, ub_resident)) {
    return 0L;
  }
  int64_t window_row_total = 0L;
  if (!CalcBroadcastWindowRowTotal(ub_resident, row_axes, window_row_total)) {
    return 0L;
  }
  int64_t dtype_bytes = 4L;
  std::vector<int64_t> tmp_orig_bytes;
  CollectUbBudgetModel(ub_resident, chain, dtype_bytes, tmp_orig_bytes);
  return SolveBroadcastWindowInnerWidth(col_size, usable_ub_bytes, window_row_total, dtype_bytes, tmp_orig_bytes,
                                        indirect_load->GetNamePtr());
}

// [R5 列内轴预算再切分] 广播投影轴留窗口后，窗口物化面从 1D 列块（w 元素）变为
// 行 × 列的二维窗口（如 [11,5125]×4B≈225KB）：首次列分块的 1D 预算模型（每驻留
// 张量一份列块，行乘子恒 1）不感知行乘子，块宽不被收缩，静态 UB 过滤按模板真实
// 用量把全部实现判死（min_ub_usage 超平台 UB，融合白丢）。挽救式收缩：R5 谓词真实
// 触发后（视图已就绪）对首个列分块的列内轴（输出轴尾轴）再做一次固定切分
// col → col_outer/col_inner：col_outer 并入 outer 子集（列块计数承载外层循环），
// 窗口宽收缩为 col_inner；merged outer（原 outer 子集 + col_outer）的连续性与既有
// 稠密路径的合并外轴同机制，调度若拒绝则本候选死（fail-safe，不劣于修复前）。
// 预算口径（静态 UB 过滤器实测校准的保守包络）：行乘子取驻留张量视图在行维（输出
// 轴上 outer 子集与列内轴之外的轴）上的 repeat 之和（广播源 repeat==1 计 1、稠密
// 计行数），需求 = 行乘子总和 ×2（队列双缓冲保守全额，实测 C0/nddma 放大 1.37/1.57）
// × 32B 块对齐的窗口字节 + IL 预留（kIndirectLoadUbReservedBytes）+ tmp 项；
// usable_ub_bytes 取平台 UB 整池（预留由需求侧扣）。fail-safe 语义与首次收缩一致：
// usable ≤ 0 /
// 输出无前缀 / 列内轴尺寸非常量或 ≤ 8 / 行乘子非常量（动态 shape）/ 现块需求已
// 满足 / 链收集失败 / 无解（容不下任何 ≥8 的整除因子）时一律不切，保持 R5 原布局
// 交静态 UB 过滤终审（与修复前行为一致，不引入新失败模式）。usable 由 caller 显式
// 注入（host UT 取不到平台 UB 尺寸，图级测试以参数注入复现求解路径）。
af::Status ResplitBroadcastWindowColumnTile(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                            const af::AscNodePtr &output_store,
                                            const std::vector<af::AscNodePtr> &index_region, int64_t usable_ub_bytes,
                                            std::vector<af::AxisId> &outer_subset, size_t &boundary,
                                            BroadcastWindowMode &mode) {
  mode = BroadcastWindowMode::kAdaptive;
  if (usable_ub_bytes <= 0L) {
    return af::SUCCESS;
  }
  const auto &out_attr = indirect_load->outputs()[0]->attr;
  if (out_attr.axis.size() < 2UL) {
    return af::SUCCESS;
  }
  // 列内轴 = 输出轴尾轴（首次列分块的 TILE_IN）。尺寸非常量（动态 shape）时预算不可
  // 静态判定，不切。
  const ascir::AxisId col_axis_id = out_attr.axis.back();
  const auto *col_axis = graph.FindAxis(col_axis_id);
  GE_ASSERT_NOTNULL(col_axis, "IndirectLoad broadcast window column axis %ld is not found.", col_axis_id);
  int64_t col_size = 0L;
  if (!col_axis->size.GetConstValue(col_size) || col_size <= kColumnTileAlign) {
    return af::SUCCESS;
  }
  // 行维 = 输出轴上 outer 子集与列内轴之外的轴（R5 剔除后留在窗口侧的广播投影维）。
  std::vector<af::AxisId> row_axes;
  for (const auto &axis_id : out_attr.axis) {
    if (axis_id != col_axis_id && std::find(outer_subset.begin(), outer_subset.end(), axis_id) == outer_subset.end()) {
      row_axes.emplace_back(axis_id);
    }
  }
  // 链/预算分母口径与首次列分块同源（同参数重收集：两时点间仅角色标注变化，图结构
  // 未变，收集结果一致）。
  NodeSet chain;
  const int64_t solved = SolveBroadcastWindowInnerWidthForGraph(graph, indirect_load, output_store, index_region,
                                                                row_axes, col_size, usable_ub_bytes, chain);
  if (solved <= 0L) {
    return af::SUCCESS;
  }
  if (out_attr.axis.size() == 3UL && outer_subset.size() == 1UL && outer_subset.front() == out_attr.axis[1] &&
      col_axis->type == ascir::Axis::Type::kAxisTypeTileInner &&
      col_axis->split_pair_other_id == outer_subset.front() && GetIndirectLoadAxisIndex(indirect_load) == 0UL) {
    return BuildColumnBlockWindow(graph, indirect_load, index_region, chain, solved, outer_subset, mode);
  }
  ascir::AxisId col_outer = af::kIdNone;
  GE_ASSERT_SUCCESS(ApplyBoundaryFusionColumnTile(graph, chain, indirect_load, col_axis_id, solved, &col_outer));
  outer_subset.push_back(col_outer);
  // 切分后输出 rank +1：boundary 覆写为新 rank-1（轴子集路径仅作合法性断言，视图构造
  // 由 subset 成员关系决定）。
  boundary = indirect_load->outputs()[0]->attr.axis.size() - 1UL;
  return af::SUCCESS;
}

af::Status BuildAxisViewByBoundary(af::AscGraph &graph, const std::vector<af::AxisId> &axes, size_t boundary,
                                   af::AxisId &outer_axis, af::AxisId &inner_axis) {
  GE_ASSERT_TRUE(!axes.empty(), "IndirectLoad output axis is empty.");
  GE_ASSERT_TRUE(boundary <= axes.size(), "IndirectLoad axis boundary %zu is out of range [0, %zu].", boundary,
                 axes.size());
  const size_t split = boundary;
  const std::vector<af::AxisId> outer_axes(axes.begin(), axes.begin() + static_cast<int64_t>(split));
  const std::vector<af::AxisId> inner_axes(axes.begin() + static_cast<int64_t>(split), axes.end());
  if (outer_axes.empty()) {
    outer_axis = graph.CreateAxis(kSingleOuterAxisName, af::sym::kSymbolOne).id;
  } else {
    GE_ASSERT_SUCCESS(MergeAxesForTemplate(graph, outer_axes, kOuterAxisName, outer_axis));
  }
  if (!inner_axes.empty()) {
    GE_ASSERT_SUCCESS(MergeAxesForTemplate(graph, inner_axes, kInnerAxisName, inner_axis));
  }
  return af::SUCCESS;
}

// ==================== [R5] 广播投影轴留窗口切分 ====================

// [R5 同源镜像] 节点是否存在会校验输入输出轴一致性的消费者。镜像 schedule.cpp
// HasShapeValidatingConsumer（豁免集与 skips_main_schedule_tiling 判定逐条对齐，
// 修改需两处同步）：Load/Store/Gather/Invalid 与 SIMT 标量域节点（跳过主 tiling）
// 不校验轴一致性；其余消费者要求生产者视图与之同轴空间。
static bool HasShapeValidatingConsumerForTensorMerge(const af::AscNodePtr &node) {
  for (const auto &out_node : node->GetOutDataNodes()) {
    const auto asc_out_node = std::dynamic_pointer_cast<af::AscNode>(out_node);
    if (asc_out_node == nullptr) {
      continue;
    }
    const auto compute_type = asc_out_node->attr.api.compute_type;
    if (compute_type == af::ComputeType::kComputeLoad || compute_type == af::ComputeType::kComputeStore ||
        compute_type == af::ComputeType::kComputeGather || compute_type == af::ComputeType::kComputeInvalid) {
      continue;
    }
    if (ascgen_utils::indirect_load::GetTemplateBehavior(asc_out_node).skips_main_schedule_tiling) {
      continue;
    }
    return true;
  }
  return false;
}

// [R5 同源镜像] 节点全部输出视图在给定轴组上的物理连续性。与 schedule.cpp IsOutputViewContinuousForMerge
// 共用 AxisUtils::IsContinuousForMerge（调度轴尺寸为 1 的退化轴不参与；轴尺寸大于 1 的广播轴仍为
// 有效轴，零步长与正跨度不相等即不连续），本包装器额外校验视图成员等长。归一化期预判与调度期拒绝
// 判定共用同一口径，保证枚举范围内"预判必败 <=> 调度拒绝"成立。
static bool IsOutputViewContinuousOnAxes(const af::AscNodePtr &node, const std::vector<af::AxisId> &axes,
                                         const std::set<int64_t> &unit_axes) {
  for (const auto &output : node->outputs()) {
    if (output == nullptr) {
      continue;
    }
    const auto &attr = output->attr;
    if (attr.axis.size() != attr.repeats.size() || attr.axis.size() != attr.strides.size()) {
      return false;
    }
    if (!af::AxisUtils::IsContinuousForMerge({attr.axis, attr.repeats, attr.strides}, axes, unit_axes)) {
      return false;
    }
  }
  return true;
}

// [R5] 节点是否走调度期 outer tensor merge 检查路径（schedule.cpp ApplyIndirectLoadNodeAxes
// 普通节点分支：merge_tensor_axis = !is_input_pre && !is_index_pre）。SIMT 标量域节点
// （skips_main_schedule_tiling）与 input/index 前置角色不参与 tensor 视图折叠，其视图
// 不连续不会触发调度拒绝（保留原轴空间由消费者侧统一处理）。
static bool JoinsOuterTensorMergeCheck(const af::AscNodePtr &node) {
  if (ascgen_utils::indirect_load::GetTemplateBehavior(node).skips_main_schedule_tiling) {
    return false;
  }
  if (ascgen_utils::indirect_load::ShouldApplyInputInnerVectorization(node)) {
    return false;
  }
  return ascgen_utils::indirect_load::GetTemplateRole(node) != ascgen_utils::indirect_load::TemplateRole::kSimdIndexPre;
}

// [R5] 前缀 outer 候选组内的广播投影轴：IL 输出视图上稠密（repeat != 1，轴承载真实
// 输出维度），且在输出链某节点视图上广播（repeat == 1 且 stride == 0，源在窗口内
// 重读同一份）。该类轴参与外轴折叠时嵌套连续性必然失败（零步长无法与正跨度相等），
// 数学上不可折叠——merged 单轴线性寻址（等差）装不下广播源的锯齿读取模式。动态
// 表达式无法静态判定时按非广播处理（保守：不剔除，维持既有切分）。
static std::set<af::AxisId> FindBroadcastProjectionAxes(const af::AscNodePtr &indirect_load,
                                                        const std::vector<af::AscNodePtr> &merge_check_nodes,
                                                        const std::vector<af::AxisId> &prefix_axes) {
  (void)indirect_load;
  const std::set<af::AxisId> prefix_set(prefix_axes.begin(), prefix_axes.end());
  std::set<af::AxisId> dense_axes;
  for (const auto &node : merge_check_nodes) {
    for (const auto &output : node->outputs()) {
      if (output == nullptr || output->attr.axis.size() != output->attr.repeats.size()) {
        continue;
      }
      for (size_t i = 0UL; i < output->attr.axis.size(); ++i) {
        if (prefix_set.count(output->attr.axis[i]) != 0UL &&
            af::SymbolicUtils::StaticCheckEq(output->attr.repeats[i], af::sym::kSymbolOne) != af::TriBool::kTrue) {
          dense_axes.emplace(output->attr.axis[i]);
        }
      }
    }
  }
  std::set<af::AxisId> broadcast_axes;
  for (const auto &node : merge_check_nodes) {
    for (const auto &output : node->outputs()) {
      if (output == nullptr) {
        continue;
      }
      const auto &attr = output->attr;
      if (attr.axis.size() != attr.repeats.size() || attr.axis.size() != attr.strides.size()) {
        continue;
      }
      for (size_t i = 0UL; i < attr.axis.size(); ++i) {
        if (dense_axes.count(attr.axis[i]) == 0UL) {
          continue;
        }
        const bool repeat_is_one =
            af::SymbolicUtils::StaticCheckEq(attr.repeats[i], af::sym::kSymbolOne) == af::TriBool::kTrue;
        const bool stride_is_zero =
            af::SymbolicUtils::StaticCheckEq(attr.strides[i], af::sym::kSymbolZero) == af::TriBool::kTrue;
        if (repeat_is_one && stride_is_zero) {
          broadcast_axes.emplace(attr.axis[i]);
        }
      }
    }
  }
  return broadcast_axes;
}

// [R5] 输出链闭包收集：backward 闭包（数据汇点为根）+ IL 本身内、参与 outer tensor
// merge 检查的节点（GetAllNodes 拓扑序，图改写确定性红线）。边界化场景下这些节点
// 处于 normal schedule 域（kSimtOp behavior 被边界化复位，见 GetTemplateBehavior），
// 调度期 outer tensor merge 检查的作用域即此闭包；闭包外独立子图节点若触发调度拒绝，
// 本预判不感知（保守方向：不切换，保持既有失败路径）。收集失败（无汇点/闭包不可得）
// 返回空集，由 caller 按不启用处理（与原路径"收集失败返回 false"语义一致）。
static std::vector<af::AscNodePtr> CollectBroadcastMergeCheckNodes(af::AscGraph &graph,
                                                                   const af::AscNodePtr &indirect_load) {
  NodeSet consumer_closure;
  CollectSimtOutputConsumerClosure(indirect_load, consumer_closure);
  NodePath sink_roots;
  size_t store_count = 0UL;
  CollectDataSinkRoots(graph, nullptr, consumer_closure, sink_roots, store_count);
  NodeSet chain;
  if (sink_roots.empty() || !CollectSimtBackwardRegion(sink_roots, indirect_load, chain)) {
    return {};
  }
  chain.emplace(indirect_load.get());
  std::vector<af::AscNodePtr> merge_check_nodes;
  for (const auto &node : graph.GetAllNodes()) {
    if (node != nullptr && chain.count(node.get()) != 0UL && JoinsOuterTensorMergeCheck(node)) {
      merge_check_nodes.emplace_back(node);
    }
  }
  return merge_check_nodes;
}

// [R5 广播投影轴留窗口切分] 前缀切分（boundary=rank-1）必然被调度拒绝时的挽救式
// 切分决策。触发硬约束（防止已成功用例行为变化，修改不得放宽）：
// 1) 输出链闭包内全部 outer-merge 检查节点在前缀组上"连续或无校验消费者"→ 返回
//    false，保持既有前缀切分（已成功用例逐字节等价）；
// 2) 前缀组内无广播投影轴（不连续由其他原因造成，如索引跨维切片）→ 返回 false，
//    维持既有 UNSUPPORTED 语义；
// 3) 剔除广播投影轴后 outer 组为空（全广播前缀）→ 返回 false，维持现状。
// 全部排除条件通过后才返回 true：outer_subset 为剔除广播投影轴后的前缀子集（按原
// 轴序），广播维留在 inner（向量化窗口）侧，outer 只含可折叠的真实维度。枚举确定性：
// 轴按 IL 输出轴序，节点按 GetAllNodes() 拓扑序（图改写确定性红线）。
bool TryExcludeBroadcastProjectionAxes(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                       std::vector<af::AxisId> &outer_subset) {
  outer_subset.clear();
  GE_ASSERT_TRUE(!indirect_load->outputs().empty(), "IndirectLoad node[%s] has no output.",
                 indirect_load->GetNamePtr());
  const auto &out_attr = indirect_load->outputs()[0]->attr;
  if (out_attr.axis.size() < 2UL) {
    return false;
  }
  const std::vector<af::AxisId> prefix_axes(out_attr.axis.begin(), out_attr.axis.end() - 1);
  const std::vector<af::AscNodePtr> merge_check_nodes = CollectBroadcastMergeCheckNodes(graph, indirect_load);
  if (merge_check_nodes.empty()) {
    return false;
  }
  // 步骤 1：前缀组折叠可行性（与调度拒绝判定同源）。全部节点可折叠 → 零改动退出。
  const auto unit_axes = af::AxisUtils::CollectUnitSizeAxes(graph, prefix_axes);
  bool prefix_fatal = false;
  for (const auto &node : merge_check_nodes) {
    if (!IsOutputViewContinuousOnAxes(node, prefix_axes, unit_axes) && HasShapeValidatingConsumerForTensorMerge(node)) {
      prefix_fatal = true;
      break;
    }
  }
  if (!prefix_fatal) {
    return false;
  }
  // 步骤 2：广播投影轴剔除（前缀组 \ 广播投影轴）。
  const std::set<af::AxisId> broadcast_axes =
      FindBroadcastProjectionAxes(indirect_load, merge_check_nodes, prefix_axes);
  for (const auto axis_id : prefix_axes) {
    if (broadcast_axes.count(axis_id) == 0UL) {
      outer_subset.emplace_back(axis_id);
    }
  }
  if (broadcast_axes.empty() || outer_subset.empty()) {
    outer_subset.clear();
    return false;
  }
  GELOGI(
      "[IndirectLoad] broadcast window split for node[%s]: excluded broadcast projection axes from outer view, "
      "outer keeps %zu of %zu prefix axes.",
      indirect_load->GetNamePtr(), outer_subset.size(), prefix_axes.size());
  return true;
}

// [R5] 按显式 outer 轴子集构造模板轴视图（inner 取补集）。BuildAxisViewByBoundary 的
// 兄弟函数：前缀切分语义与旧签名保留（SK/SIMD/SIMT 共用路径零改动），本函数仅服务
// 广播投影轴剔除切分（SIMT 边界化挽救路径）。outer 子集非空由调用方（触发硬约束）
// 保证；inner 为空时 inner_axis 保持 kIdNone（与 BuildAxisViewByBoundary 一致）。
af::Status BuildAxisViewByAxisSubset(af::AscGraph &graph, const std::vector<af::AxisId> &axes,
                                     const std::vector<af::AxisId> &outer_subset, af::AxisId &outer_axis,
                                     af::AxisId &inner_axis) {
  GE_ASSERT_TRUE(!axes.empty(), "IndirectLoad output axis is empty.");
  const std::set<af::AxisId> subset_set(outer_subset.begin(), outer_subset.end());
  GE_ASSERT_TRUE(!outer_subset.empty() && subset_set.size() == outer_subset.size(),
                 "IndirectLoad broadcast window outer subset is empty or has duplicated axes.");
  std::vector<af::AxisId> outer_axes;
  std::vector<af::AxisId> inner_axes;
  for (const auto axis_id : axes) {
    if (subset_set.count(axis_id) != 0UL) {
      outer_axes.emplace_back(axis_id);
    } else {
      inner_axes.emplace_back(axis_id);
    }
  }
  GE_ASSERT_TRUE(outer_axes.size() == outer_subset.size(),
                 "IndirectLoad broadcast window outer subset has axes outside the output view.");
  GE_ASSERT_SUCCESS(MergeAxesForTemplate(graph, outer_axes, kOuterAxisName, outer_axis));
  if (!inner_axes.empty()) {
    GE_ASSERT_SUCCESS(MergeAxesForTemplate(graph, inner_axes, kInnerAxisName, inner_axis));
  }
  return af::SUCCESS;
}

bool IsOutputViewContinuous(const af::AscNodePtr &indirect_load) {
  const auto &output = indirect_load->outputs()[0]->attr;
  const size_t rank = output.axis.size();
  if (output.repeats.size() != rank || output.strides.size() != rank) {
    return false;
  }
  for (size_t i = 0U; i + 1U < rank; ++i) {
    if (af::SymbolicUtils::StaticCheckEq(output.strides[i], output.repeats[i + 1U] * output.strides[i + 1U]) !=
        af::TriBool::kTrue) {
      return false;
    }
  }
  return true;
}

bool IsIndexScalarBroadcast(const af::AscNodePtr &indirect_load) {
  // 以 TemplateLogicalView 为准（与 GenerateSk 传给 IndirectLoadSk 的 index strides 同源）：Broadcast
  // 链节点的 attr 可能仍是 [0, 1] 等物理视图，而逻辑视图已归一为全 0 的标量广播。
  ascgen_utils::indirect_load::TemplateLogicalView view;
  if (ascgen_utils::indirect_load::GetTemplateLogicalView(indirect_load, view) != af::SUCCESS) {
    return false;
  }
  if (view.index.strides.empty()) {
    return false;
  }
  for (const auto &stride : view.index.strides) {
    if (af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) != af::TriBool::kTrue) {
      return false;
    }
  }
  return true;
}

size_t GetSkTemplateBoundary(const af::AscNodePtr &indirect_load, size_t axis_index) {
  // axis=0 时轴前缀为空，boundary=0 会让 BuildAxisViewByBoundary 生成合成单轴（size=1），
  // IL 的输入/输出整体落入 inner 全量视图，静态全量驻留估算超平台 UB，SK 被
  // StaticUbTemplateFilter 淘汰；输出视图连续时改用输出 rank，outer 为完整输出视图。
  // 不连续视图在调度期无法合并到模板 outer 轴，输出张量停留在原轴空间：actual_size 恒为整行宽，
  // 而 outer 逐元素枚举输出，单次调用的驻留与写入都会越出 tile，此时保持 boundary=axis_index。
  // 尺寸为 1 的首轴 stride 为 0 的视图在此同样判为不连续（IsOutputViewContinuous 不豁免退化轴）：
  // 调度期该轴已可合并，但 SK boundary 的取值保持既有保守行为。
  // 输出 rank 作 boundary 时 SK 的固定 tile 切分使 outer 逐元素枚举（每次 IndirectLoadSk
  // 调用 actual_size=1），而 IndirectLoadSk 要求 index 在 UB 按 gather 轴完整驻留、以
  // axis_coord 直接寻址（index.GetValue(axis_coord * stride)）。index 逻辑视图非标量广播（多行
  // embedding 的 [rows, width]/[1, 0] 广播视图，或稠密 index）时，index 边界 Load 停留在原轴空间
  // [a0, a1]，GM 偏移取逐元素坐标 (int64_t)a0、长度却取整条 gather 轴：第 a0 行加载
  // index[a0..a0+rows) 越出 index workspace，且 index[a0] 落在 local[0]，而调用侧读 local[a0]——
  // 读到 index[2*a0] 或 workspace 越界字节，Gather 偏移越出驻留表触发 VEC 访 UB 越界（errcode 341）。
  // 仅当 index 为纯标量广播（逻辑视图各轴 stride 全 0）时，任意输出位置的加载都落在同一元素、
  // 偏移恒为 0，逐元素形态才成立；否则同样回退 boundary=axis_index（单次调用覆盖整输出）。
  if (axis_index == 0UL && IsOutputViewContinuous(indirect_load) && IsIndexScalarBroadcast(indirect_load)) {
    return indirect_load->outputs()[0]->attr.axis.size();
  }
  return axis_index;
}

bool CanEmitSimtScalar(const af::AscNodePtr &node) {
  const auto impl = ascgen_utils::GetAscIrCodegenImpl(node->GetType());
  const auto *v2_impl = impl == nullptr ? nullptr : dynamic_cast<af::ascir::AscIrCodegenV2 *>(impl.get());
  return v2_impl != nullptr && v2_impl->IsSimtScalarSupported(*node);
}

bool IsSimtIndexNodeInlinable(const af::AscNodePtr &node) {
  if (GetLoadTransposeSource(node) != nullptr) {
    return true;
  }
  if (af::ops::IsOps<af::ascir_op::ScalarData>(node) || HasControlEdge(node)) {
    return false;
  }
  if (af::ops::IsOps<af::ascir_op::Load>(node) || af::ops::IsOps<af::ascir_op::Store>(node)) {
    return true;
  }
  if (af::ops::IsOps<af::ascir_op::Scalar>(node)) {
    return true;
  }
  return CanEmitSimtScalar(node);
}

// [边界化判定] 扫描 SIMT 标量求值器消费集（输出链 backward 闭包，含汇入链中的
// side-input）内节点的可发射性。豁免集与发射期 EmitSimtEvaluatorNodes 的专用路径
// 分流保持一致（单一事实源）：Load（GM 直读）/Scalar/ScalarData/Store/Transpose 的
// 专用发射路径无条件成立，直接豁免；Arange 的专用路径 EmitSimtArangeExpr 有前置
// 条件（ArangeAscIrCodegenImplV2::IsSimtScalarSupported：零输入、int32/int64、
// 单一 varying 轴），可发射性必须真实查询，不可发射时调度期即降级/拒绝，避免
// 调度通过、codegen 硬挂。其余节点与 EmitSimtScalarExpr 共用同一 V2 支持查询
// （CanEmitSimtScalar）。返回首个不可发射节点（nullptr = 全部可发射）。
af::AscNodePtr FindUnemittableSimtEvaluatorNode(const af::AscGraph &graph, const NodeSet &evaluator_nodes) {
  for (const af::AscNodePtr &node : graph.GetAllNodes()) {
    if (evaluator_nodes.count(node.get()) == 0UL) {
      continue;
    }
    // IndirectLoad 自身即模板的 gather 发射点，不进入标量求值器：post-Reduce 形态的求值器
    // 消费链从 local producer 回溯时会把它一并收进来，必须豁免，否则所有 post-Reduce 候选
    // 都会被误判为不可发射而整体降级。Reduce 节点由普通向量调度执行（不进入求值器），
    // 同样豁免——输出链检测必须与 ValidateSimtTemplateRegion 的 index 链口径保持一致。
    if (af::ops::IsOps<af::ascir_op::IndirectLoad>(node) || af::ops::IsOps<af::ascir_op::Load>(node) ||
        af::ops::IsOps<af::ascir_op::Scalar>(node) || af::ops::IsOps<af::ascir_op::ScalarData>(node) ||
        af::ops::IsOps<af::ascir_op::Store>(node) || af::ops::IsOps<af::ascir_op::Transpose>(node) ||
        node->attr.api.compute_type == af::ComputeType::kComputeReduce) {
      continue;
    }
    if (!CanEmitSimtScalar(node)) {
      return node;
    }
  }
  return nullptr;
}

static bool IsBroadcastExpandingBeyondView(const af::AscTensorAttr &brc_out, const af::AscTensorAttr &base_out) {
  if (brc_out.axis.size() != brc_out.repeats.size() || base_out.axis.size() != base_out.repeats.size()) {
    return false;
  }
  for (size_t i = 0UL; i < brc_out.axis.size(); ++i) {
    if (af::SymbolicUtils::StaticCheckEq(brc_out.repeats[i], af::ops::One) == af::TriBool::kTrue) {
      continue;
    }
    const auto it = std::find(base_out.axis.begin(), base_out.axis.end(), brc_out.axis[i]);
    if (it == base_out.axis.end()) {
      return true;
    }
    const size_t base_idx = static_cast<size_t>(std::distance(base_out.axis.begin(), it));
    if (af::SymbolicUtils::StaticCheckEq(brc_out.repeats[i], base_out.repeats[base_idx]) != af::TriBool::kTrue) {
      return true;
    }
  }
  return false;
}

af::AscNodePtr FindDomainExpandingBroadcast(const af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                            const NodeSet &evaluator_nodes) {
  if (indirect_load == nullptr || indirect_load->outputs().empty() || indirect_load->outputs()[0] == nullptr) {
    return nullptr;
  }
  const auto &il_out = indirect_load->outputs()[0]->attr;
  for (const af::AscNodePtr &node : graph.GetAllNodes()) {
    if (evaluator_nodes.count(node.get()) == 0UL || !af::ops::IsOps<af::ascir_op::Broadcast>(node) ||
        node->outputs().empty() || node->outputs()[0] == nullptr) {
      continue;
    }
    if (IsBroadcastExpandingBeyondView(node->outputs()[0]->attr, il_out)) {
      return node;
    }
  }
  return nullptr;
}
}  // namespace indirect_load_detail
}  // namespace optimize
