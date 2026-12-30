/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "task_generator/indirect_load_schedule_case_generator.h"

#include "task_generator/indirect_load/indirect_load_graph_utils.h"
#include "task_generator/indirect_load/indirect_load_axis_normalize.h"
#include "task_generator/indirect_load/indirect_load_group_candidate.h"
#include "task_generator/indirect_load/indirect_load_simt_emission.h"
#include "task_generator/indirect_load/indirect_load_sk_partition.h"
#include "task_generator/indirect_load/indirect_load_view_layout.h"
#include "task_generator/indirect_load/indirect_load_input_path.h"
#include "task_generator/indirect_load/indirect_load_template_plan.h"
#include "task_generator/indirect_load/indirect_load_score_generator.h"
#include "task_generator/indirect_load/indirect_load_ub_feasibility.h"
#include "task_generator/indirect_load/indirect_load_output_analysis.h"
#include "task_generator/indirect_load/indirect_load_types.h"

#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "v35/ascir/ascir_codegen_v2.h"
#include "ascgraph_info_complete.h"
#include "common_utils.h"
#include "graph_utils.h"
#include "graph/symbolizer/symbolic.h"
#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_lowering_metadata.h"
#include "indirect_load/indirect_load_simt_group.h"
#include "indirect_load/indirect_load_template_attrs.h"
#include "norm_utils.h"
#include "optimize/graph_pass/pass_utils.h"
#include "optimize/graph_pass/softmax_pattern_fusion_utils.h"
#include "schedule_utils.h"
#include "schedule_result.h"

#include <algorithm>
#include <functional>
#include <cctype>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace optimize {
namespace {

// —— 自 indirect_load_detail（拆分自本文件）引入的共享符号 ——

using indirect_load_detail::BuildPostReduceLayout;
using indirect_load_detail::CollectGatherNormInfo;
using indirect_load_detail::CollectRewrittenBoundaries;
// —— S3b 编排函数迁入 input_path ——
using indirect_load_detail::AnalyzeRewrittenGraph;
using indirect_load_detail::ApplyTemplatePathLayouts;
using indirect_load_detail::CollectRewrittenRegion;
using indirect_load_detail::CollectSimtBackwardRegion;

// —— S3 自 indirect_load_detail 引入 ——
using indirect_load_detail::AnnotateSimtGroupFanoutBranches;
using indirect_load_detail::ApplyGraphPassGroup;
using indirect_load_detail::ApplyGraphPassMixed;
using indirect_load_detail::ApplySkGraphPass;
using indirect_load_detail::BuildSkPartitionOrder;
using indirect_load_detail::CollectIndirectLoadEntry;
using indirect_load_detail::CopyBoundaryTensorAttr;
using indirect_load_detail::CopyWorkspaceTensorAttr;
using indirect_load_detail::FindDomainExpandingBroadcast;
using indirect_load_detail::FindUnemittableSimtEvaluatorNode;
using indirect_load_detail::GenerateGroupCandidates;
using indirect_load_detail::IndirectLoadGroup;
using indirect_load_detail::InsertWorkspaceBoundary;
using indirect_load_detail::IsGroupMemberLegal;
using indirect_load_detail::IsNormRegionDag;
using indirect_load_detail::PartitionNormReduceBoundaries;
using indirect_load_detail::PartitionSkGraph;
using indirect_load_detail::PlanSimtEmission;
using indirect_load_detail::PlanSimtFusedEmission;
using indirect_load_detail::SeedGroupMemberValueVectorizedViews;
using indirect_load_detail::SimtEmissionPlan;
using indirect_load_detail::SplitBoundaryFusionColumnTile;

// —— S1 自 indirect_load_detail 引入 ——
using indirect_load_detail::CollectGroupAccessStats;
using indirect_load_detail::GenerateGroupScoreFunc;
using indirect_load_detail::GenerateScoreFunc;
using indirect_load_detail::GroupAccessStats;
using indirect_load_detail::GroupCandidateForm;
using indirect_load_detail::IsEmbeddingFastPathCapable;
using indirect_load_detail::IsGroupSimdUbDoomed;
using indirect_load_detail::IsGroupSimtL4UbDoomed;
using indirect_load_detail::IsGroupSimtNValueTileUbDoomed;
using indirect_load_detail::IsGroupUbAbsoluteDoomed;
using indirect_load_detail::IsSimtUbInfeasible;
using indirect_load_detail::IsSkRedirectRequiredForDynamicTail;
using indirect_load_detail::IsSkWindowUbInfeasible;
using indirect_load_detail::kIndirectLoadUbReservedBytes;

// —— S2 自 indirect_load_detail 引入 ——
using indirect_load_detail::AnalyzeInputPath;
using indirect_load_detail::AnnotateSimdTemplateRoles;
using indirect_load_detail::AnnotateSimtFanoutBranches;
using indirect_load_detail::AnnotateSimtMainOutputPath;
using indirect_load_detail::AnnotateSimtSideInputClosure;
using indirect_load_detail::AnnotateStridedUbPath;
using indirect_load_detail::AnnotateTemplate;
using indirect_load_detail::ApplyIndirectLoadPathLayout;
using indirect_load_detail::ApplyPhysicalView;
using indirect_load_detail::BuildAxisViewByBoundary;
using indirect_load_detail::BuildBroadcastLogicalView;
using indirect_load_detail::BuildGroupIndexExemptSet;
using indirect_load_detail::BuildLoadTransposeSourceView;
using indirect_load_detail::BuildSimdInnerAxis;
using indirect_load_detail::BuildSkInputInnerAxis;
using indirect_load_detail::CanEmitSimtScalar;
using indirect_load_detail::CanMoveInputPreNode;
using indirect_load_detail::ClearNormalScheduleSimtRoles;
using indirect_load_detail::ClearSimtTemplateRoles;
using indirect_load_detail::CollectInputPaths;
using indirect_load_detail::CollectInputRegionMembers;
using indirect_load_detail::CollectReachableLoads;
using indirect_load_detail::CollectSimtBackwardRegion;
using indirect_load_detail::CollectSimtFusedRegionMembers;
using indirect_load_detail::CollectSimtGroupIndexRegion;
using indirect_load_detail::CollectSimtNormalScheduleNodes;
using indirect_load_detail::CollectSimtOutputConsumerClosure;
using indirect_load_detail::CompleteInputDataTensorAttrs;
using indirect_load_detail::CompletePreservedVectorizedViews;
using indirect_load_detail::CreateFixedTileSplit;
using indirect_load_detail::FillSkWindowReuseInfo;
using indirect_load_detail::FinalizeTemplate;
using indirect_load_detail::FoldBroadcastPath;
using indirect_load_detail::FoldSimtIndexChainExternalStores;
using indirect_load_detail::GetBroadcastPhysicalAttr;
using indirect_load_detail::GetSimtGroupSize;
using indirect_load_detail::HasBroadcastInsideWindow;
using indirect_load_detail::HasBroadcastMultiInputNode;
using indirect_load_detail::InlineBroadcastPath;
using indirect_load_detail::IsInputDataSource;
using indirect_load_detail::IsInputRegionBoundary;
using indirect_load_detail::IsSimdInputShapeEnlarged;
using indirect_load_detail::IsSimtTemplateRole;
using indirect_load_detail::IsSkTemplateCandidateLegal;
using indirect_load_detail::IsSupportedBroadcastPath;
using indirect_load_detail::IsSupportedIndirectLoadTopologyNode;
using indirect_load_detail::LowersToStridedSimdFacade;
using indirect_load_detail::MemberScoreLeaves;
using indirect_load_detail::MergeAxesForTemplate;
using indirect_load_detail::MoveInputPreNode;
using indirect_load_detail::NeedsAlignedUbWindow;
using indirect_load_detail::NormalizeAxesForTemplate;
using indirect_load_detail::NormalizeSimdAxesForGroupTemplate;
using indirect_load_detail::NormalizeSimdAxesForMember;
using indirect_load_detail::NormalizeSimdAxesForTemplate;
using indirect_load_detail::NormalizeSimtAxesForGroupTemplate;
using indirect_load_detail::NormalizeSimtAxesForTemplate;
using indirect_load_detail::NormalizeTemplateAxes;
using indirect_load_detail::PreparePhysicalViews;
using indirect_load_detail::ReplaceAxisPrefix;
using indirect_load_detail::ReplaceRegionAxisPrefix;
using indirect_load_detail::ResolveInputPhysicalView;
using indirect_load_detail::RestoreSkTemplateAxes;
using indirect_load_detail::RewriteBroadcastPaths;
using indirect_load_detail::RewriteInputPreNodes;
using indirect_load_detail::RewriteSimdInputLayouts;
using indirect_load_detail::RewriteSimtInputBroadcast;
using indirect_load_detail::RewriteSkInputPaths;
using indirect_load_detail::SeedCompositeReduceInputViews;
using indirect_load_detail::SeedGroupMemberValueVectorizedViews;
using indirect_load_detail::SeedPostReduceInputVectorizedView;
using indirect_load_detail::TryGetIndirectLoadPlatformUbSize;
using indirect_load_detail::TryGetTensorLogicalBytes;
using indirect_load_detail::ValidateIndirectLoadNode;
using indirect_load_detail::ValidateIndirectLoadOutputVectorizedAxes;
using indirect_load_detail::ValidateSimdCompositeLayouts;
using indirect_load_detail::ValidateSimtTemplateRegion;
using indirect_load_detail::ValidateTemplate;

using indirect_load_detail::GetFoldableLoadTransposeSource;
using indirect_load_detail::GetIndirectLoadAxisIndex;
using indirect_load_detail::GetLoadTransposeSource;
using indirect_load_detail::HasControlEdge;
using indirect_load_detail::HasReduceBeforeGatherAxis;
using indirect_load_detail::InputViewPlan;
using indirect_load_detail::IsBroadcastNode;
using indirect_load_detail::IsShapePreservingTailAxisNorm;
using indirect_load_detail::IsSimtArPostReduce;
using indirect_load_detail::IsSingleConsumerWithoutControlEdge;
using indirect_load_detail::kEmbeddingAlternateFastPathScore;
using indirect_load_detail::kEmbeddingFastPathScore;
using indirect_load_detail::kEmbeddingSimdLookupCountThreshold;
using indirect_load_detail::kEmbeddingSimdPayloadBytesThreshold;
using indirect_load_detail::kIndirectLoadInputCount;
using indirect_load_detail::kIndirectLoadInvalidAxisIndex;
using indirect_load_detail::kIndirectLoadOutputCount;
using indirect_load_detail::kIndirectLoadSimtDcacheSize;
using indirect_load_detail::kInnerAxisName;
using indirect_load_detail::kInputInnerAxisName;
using indirect_load_detail::kInvalidBroadcastIndex;
using indirect_load_detail::kOuterAxisName;
using indirect_load_detail::kSimtStridedFallbackScore;
using indirect_load_detail::kSingleOuterAxisName;
using indirect_load_detail::NodePath;
using indirect_load_detail::NodeSet;
using indirect_load_detail::PhysicalViewPreparation;
using indirect_load_detail::PostReduceLayout;
using indirect_load_detail::ReduceAxisKind;
using indirect_load_detail::RewrittenGraphAnalysis;
using indirect_load_detail::TemplateCase;
using indirect_load_detail::TraverseInputProducers;
using indirect_load_detail::TraverseOutputConsumers;
using indirect_load_detail::ValidateOutputStoreTargets;
using indirect_load_detail::ValidateSimdPostReduceLayout;
using indirect_load_detail::ValidateSimtPostReduceLayout;

// 记录候选被拒绝（post-Reduce 或区域校验失败）；已重定向的候选由调用方按
// sk_redirect_fired 回退常规 SK。
void MarkCandidateRejected(ascir::TemplateId template_id, const af::AscNodePtr &indirect_load) {
  GELOGI("[IndirectLoad] Reject template[%d] for node[%s]: post-reduce or region validation failed.",
         static_cast<int32_t>(template_id), indirect_load->GetNamePtr());
}

// 值宽度 × 模板可行性过滤：64 位值（int64/uint64）由 SIMD 8 字节 ValuePolicy
// （RegTraitNumTwo）与 SIMT 支持；1 字节值（int8/uint8/bool）当前仅 SIMT 标量路径
// 支持（SIMD b8 gather 语义待定）；SK 的 AscendC::Gather 对 8 字节与 1 字节均不
// 支持，需跳过。不可行时调用方置 is_candidate_legal=false 结束本候选。
bool IsValueDtypeSupportedByTemplate(const af::AscNodePtr &indirect_load, ascir::TemplateId template_id) {
  const auto value_dtype = indirect_load->inputs()[ascgen_utils::indirect_load::kInputTensorIndex]->attr.dtype;
  const bool is_64bit_value = value_dtype == af::DT_INT64 || value_dtype == af::DT_UINT64;
  const bool is_1byte_value = value_dtype == af::DT_INT8 || value_dtype == af::DT_UINT8 || value_dtype == af::DT_BOOL;
  if ((is_64bit_value || is_1byte_value) && template_id == ascir::TemplateId::kIndirectLoadSK) {
    GELOGI("[IndirectLoad] value dtype[%d] is unsupported by SK, skip template[%d] for node[%s].",
           static_cast<int32_t>(value_dtype), static_cast<int32_t>(template_id), indirect_load->GetNamePtr());
    return false;
  }
  if (is_1byte_value && template_id != ascir::TemplateId::kIndirectLoadSimt) {
    GELOGI("[IndirectLoad] 1-byte value dtype[%d] only supports SIMT, skip template[%d] for node[%s].",
           static_cast<int32_t>(value_dtype), static_cast<int32_t>(template_id), indirect_load->GetNamePtr());
    return false;
  }
  return true;
}

// [SK-segmented SIMT] 带 post-Reduce 且 fused SIMT 的 R 域超 UB 的形态（中间轴归约取"归约轴 ×
// 后缀"平面，尾轴归约取尾轴整行）是否由 SK 候选重定向为分段形态：整图 SIMD/SIMT 候选必被
// StaticUbTemplateFilter 淘汰，SK 分区是唯一语义载体。窗口超限 / 动态尾轴形态由各自的触发器
// 就地重定向，不在此判定。TryRedirectSkCandidateToSimt 的触发条件与 softmax 保留判定共用本函数。
// [SK 分段尾块对齐守卫] 二维、沿第 0 轴 gather 且对尾轴归约的形态：分段 SIMT 的消费段对尾轴归约时，尾 tile
// 的有效元素数不是 32 字节整数倍（float32 为 8 个元素）会使结果变成 NaN（实测行宽 129281 失败、129280
// 通过）。归约段超过 UB 的触发器只在这种形态下行宽对齐时成立；动态行宽无法静态判定，不在守卫范围内。
bool IsSkSegmentedTailReduceAligned(const af::AscNodePtr &indirect_load) {
  const auto outputs = indirect_load->outputs();
  if (outputs.empty() || outputs[0] == nullptr) {
    return true;
  }
  const auto &output_attr = outputs[0]->attr;
  int64_t gather_axis = -1L;
  if (output_attr.axis.size() != 2UL || indirect_load->attr.ir_attr == nullptr ||
      indirect_load->attr.ir_attr->GetAttrValue("axis", gather_axis) != 0 || gather_axis != 0L) {
    return true;
  }
  int64_t row_width = 0L;
  if (output_attr.repeats.size() != output_attr.axis.size() || !output_attr.repeats.back().GetConstValue(row_width) ||
      row_width <= 0L) {
    return true;
  }
  const auto post_reduce = ascgen_utils::indirect_load::GetPostReduceConsumer(indirect_load);
  size_t first_reduce = 0UL;
  size_t reduce_rank = 0UL;
  // 只有第一个归约轴就是最后一轴（对尾轴归约）时才判断对齐；归约轴在 gather 轴之前或与 gather 轴相同的
  // 形态不在守卫范围内。
  if (post_reduce == nullptr || !ScheduleUtils::IsReduce(post_reduce) ||
      !indirect_load_detail::TryGetPostReduceFirstAxis(indirect_load, first_reduce, reduce_rank) ||
      first_reduce + 1UL != reduce_rank) {
    return true;
  }
  const auto reduce_inputs = post_reduce->inputs();
  if (reduce_inputs.empty() || reduce_inputs[0] == nullptr) {
    return true;
  }
  const int64_t align = static_cast<int64_t>(32L / af::GetSizeByDataType(reduce_inputs[0]->attr.dtype));
  return align <= 0L || row_width % align == 0L;
}

bool IsPostReduceUbInfeasibleRedirect(const af::AscGraph &graph, const af::AscNodePtr &indirect_load) {
  if (ascgen_utils::indirect_load::GetPostReduceConsumer(indirect_load) == nullptr) {
    return false;
  }
  // [尾轴 Softmax 不由本触发器分段] Softmax 形态（规范化后的 Softmax 节点，或原始 Max/Sub/Exp/Sum/Div 链）
  // 的 SK 分段只由窗口超限、动态尾轴等既有触发器发起；index 收敛、窗口可行时维持本触发器引入前的行为，
  // 不重定向（原始链交给分段归约的结果未经验证）。
  softmax_pattern::MatchResult softmax_match;
  if (indirect_load_detail::IsShapePreservingTailAxisNorm(
          ascgen_utils::indirect_load::GetPostReduceConsumer(indirect_load)) ||
      softmax_pattern::FindDirectPostSoftmaxPattern(graph, indirect_load, softmax_match)) {
    return false;
  }
  if (!IsSkSegmentedTailReduceAligned(indirect_load)) {
    GELOGI("[IndirectLoad] Skip SK segmented redirect: node[%s] tail reduce is not 32B aligned.",
           indirect_load->GetNamePtr());
    return false;
  }
  return indirect_load_detail::IsSimtUbInfeasible(graph, indirect_load) &&
         !indirect_load_detail::IsSkWindowUbInfeasible(indirect_load) &&
         !indirect_load_detail::IsSkRedirectRequiredForDynamicTail(graph, indirect_load);
}

// [SK段SIMT化] index 源头不收敛且全量窗口超出单核 UB 的形态（如
// gather(axis=0) 逐元素 index + 尾轴大 R）：IndirectLoadSk 行窗口模型退化为
// 全量不可行。保留 SK 的 output workspace 边界（消费子图/Reduce 段独立调度，
// 承载 R 轴分 tile 归约），IL 段整体重定向为 SIMT 模板走全套流程（input/
// index GM 直读，输出 tile 写 output workspace）——SK 分段设计对 R 非全载
// 场景的本意。softmax 消费链在此形态下不规范化（见 Generate），以原始
// Pattern 链作为 Norm Region DAG 进入分段；复合 Norm 区域（多 Reduce）同理。
// 门禁放宽：SIMT 候选可能因布局校验被拒（如 mean(dim=-2) 中间轴归约，
// IsSimtUbInfeasible 只看尾轴 UB 下界无法覆盖）——前序 SIMD/SIMT 候选均不可行时
// SK 是最后活路，此时即使 SIMT 的 UB 下界可行也必须重定向。
// 动态尾轴（非收敛 index + 尾轴运行期符号）也需重定向；分段候选为任意
// 运行期 R 提供可解的 UB 兜底，小 R 仍保留可行的 inline 候选。
// suppress_sk_redirect 置位时跳过重定向走常规 SK 路径，供 Generate 在分段
// 候选被校验拒绝后回退重试。返回 true 表示已重定向为 SIMT 模板（template_id
// 由调用方更新）；redirect_fired 出参标记本次重定向是否来自动态尾轴 / rbg / post-Reduce
// 触发器（供被拒后回退常规 SK）。
// [SK materialize] Non-Norm SK candidate whose index chain has a Broadcast multi-input dependency and
// contains a node that cannot be inlined into SIMT scalar codegen (e.g. randint/IndexExpr): redirect to
// SIMT and materialize only the index so the gather reads a Load instead of inlining the chain.
bool TryRedirectSkCandidateToSimt(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                  ascir::TemplateId template_id, bool has_live_candidate, bool suppress_sk_redirect,
                                  bool &redirect_fired, uint32_t trigger_mask) {
  if (template_id != ascir::TemplateId::kIndirectLoadSK) {
    return false;
  }
  const bool window_redirect = (trigger_mask & kSkRedirectTriggerWindow) != 0U && !suppress_sk_redirect &&
                               indirect_load_detail::IsSkWindowUbInfeasible(indirect_load);
  const bool dynamic_tail_redirect = (trigger_mask & kSkRedirectTriggerDynamicTail) != 0U && !suppress_sk_redirect &&
                                     indirect_load_detail::IsSkRedirectRequiredForDynamicTail(graph, indirect_load);
  // [SK-segmented SIMT for R-before-gather-axis] Layouts whose post-Reduce axis precedes the gather
  // axis cannot fuse the reduce into a non-SK row window, so whole-graph SIMD/SIMT candidates stay
  // gated and the SK partition remains the semantic vehicle. This trigger turns such graphs into
  // the segmented form (SK partition kept + SIMT-executed gather segment with its native SIMT
  // tiling) so it can compete with the plain SK candidate instead of degrading to single-core SK
  // windows (measured 2113us vs no_af 34us, ratio 0.016 on the SliceEmbeddingReduce workload).
  const bool rbg_redirect = (trigger_mask & kSkRedirectTriggerReduceBeforeGatherAxis) != 0U && !suppress_sk_redirect &&
                            HasReduceBeforeGatherAxis(indirect_load);
  // [SK-segmented SIMT for post-Reduce UB infeasible] 带 post-Reduce 且 fused SIMT 的 R 域
  // 超 UB 的形态（中间轴归约取"归约轴 × 后缀"平面，尾轴归约取尾轴整行）：整图 SIMD/SIMT
  // 候选必被 StaticUbTemplateFilter 淘汰，SK 分区是唯一语义载体，按分段形态承接（IL 段
  // SIMT，Reduce 段独立调度）。index 收敛时窗口触发器不命中、归约轴在 gather 轴之后时 rbg
  // 触发器不命中（rand_fuzz_0136 形态），此前无触发器可用而全候选被 UB 过滤。
  const bool ub_redirect = (trigger_mask & kSkRedirectTriggerPostReduceUbInfeasible) != 0U && !suppress_sk_redirect &&
                           IsPostReduceUbInfeasibleRedirect(graph, indirect_load);
  const bool materialize_redirect = (trigger_mask & kSkRedirectTriggerMaterialize) != 0U && !suppress_sk_redirect &&
                                    indirect_load_detail::IsSkMaterializeRedirectRequired(indirect_load);
  if (!(window_redirect || dynamic_tail_redirect || rbg_redirect || ub_redirect || materialize_redirect) ||
      (!IsNormRegionDag(indirect_load) && !materialize_redirect)) {
    return false;
  }
  // The UB fallback preference only applies to the legacy window/dynamic-tail triggers; the
  // R-before-gather-axis segmented form is a target candidate, not a fallback, and redirects
  // unconditionally (a redirected candidate rejected by validation falls back to plain SK).
  if (!rbg_redirect && !materialize_redirect && !indirect_load_detail::IsSimtUbInfeasible(graph, indirect_load) &&
      has_live_candidate && !dynamic_tail_redirect) {
    return false;
  }
  GELOGI(
      "[IndirectLoad] SK candidate redirects IL to SIMT (window exceeds UB, R-before-gather-axis or post-Reduce "
      "UB infeasible), node[%s].",
      indirect_load->GetNamePtr());
  redirect_fired = dynamic_tail_redirect || rbg_redirect || ub_redirect;
  if (materialize_redirect) {
    GE_ASSERT_SUCCESS(indirect_load_detail::PartitionSkGraph(graph, indirect_load, false, false,
                                                             /*skip_input_boundaries=*/false,
                                                             /*skip_value_boundary=*/true));
    GE_ASSERT_SUCCESS(ascir::SetSkSegmentedSimt(indirect_load, true));
    return true;
  }
  // 先 Norm 边界化再 output 边界：闭包按 IL 下游数据流计算，output 边界插入后
  // IL 直接消费者变为边界 store，Norm 链被隔断在闭包之外（生产 9.28 复验：
  // 边界 0 个、分区 0 子图、has_none_graph）。Norm 边界先行，IL 直连 Norm 链首，
  // 闭包完整；随后 output 边界插在 IL 与 Norm 链首之间。
  GE_ASSERT_SUCCESS(indirect_load_detail::PartitionNormReduceBoundaries(graph, indirect_load));
  GE_ASSERT_SUCCESS(indirect_load_detail::PartitionSkGraph(graph, indirect_load, false, false,
                                                           /*skip_input_boundaries=*/true));
  GE_ASSERT_SUCCESS(ascir::SetSkSegmentedSimt(indirect_load, true));
  return true;
}

// [SK-segmented SIMT] SK 候选是否重定向为分段形态（就地重定向，打分仍按 SK 模板）：
// R-before-gather-axis 布局，或 post-Reduce 的 R 域超 UB 的形态（中间轴归约平面或
// 尾轴整行）。后者不属窗口超限 / 动态尾轴这两个老触发器。
bool UsesSkSegmentedSimtForm(const af::AscGraph &graph, const af::AscNodePtr &indirect_load) {
  return HasReduceBeforeGatherAxis(indirect_load) || IsPostReduceUbInfeasibleRedirect(graph, indirect_load);
}

template <typename Op>
bool IsAscOp(const af::NodePtr &node) {
  return node != nullptr && af::ops::IsOps<Op>(std::dynamic_pointer_cast<af::AscNode>(node));
}

// [组路径 SK 分段] 成员下游闭包（含共享归并/归约链）中出现 Softmax 时不重定向。
bool HasSoftmaxDownstream(const af::AscNodePtr &indirect_load) {
  std::vector<af::AscNodePtr> pending;
  std::unordered_set<const af::AscNode *> visited;
  for (const auto &consumer : indirect_load->GetOutDataNodes()) {
    pending.emplace_back(std::dynamic_pointer_cast<af::AscNode>(consumer));
  }
  for (size_t cursor = 0UL; cursor < pending.size(); ++cursor) {
    const af::AscNodePtr &node = pending[cursor];
    if (node == nullptr || !visited.emplace(node.get()).second) {
      continue;
    }
    if (af::ops::IsOps<af::ascir_op::Softmax>(node)) {
      return true;
    }
    for (const auto &consumer : node->GetOutDataNodes()) {
      pending.emplace_back(std::dynamic_pointer_cast<af::AscNode>(consumer));
    }
  }
  return false;
}

// [组路径 SK 分段] 成员的 input/index 生产链（含 GM 源 Data 节点）是否在成员间共享节点。分段形态下 gather 段
// 不经输入边界直接读生产者，共享的生产链会把多个成员连在同一段内；连通性分区对 Data 同样按输入输出双向
// 遍历，两个成员各自的 Load 读同一个 Data 时也算共享。这类组本次不重定向。
bool HasSharedInputProducer(const std::vector<af::AscNodePtr> &members) {
  std::unordered_map<const af::AscNode *, size_t> owner_counts;
  for (const af::AscNodePtr &member : members) {
    std::vector<af::AscNodePtr> pending;
    std::unordered_set<const af::AscNode *> visited;
    const size_t input_count = member->inputs().size();
    for (size_t input_idx = 0UL; input_idx < input_count; ++input_idx) {
      pending.emplace_back(ascgen_utils::indirect_load::GetInputProducer(member, input_idx));
    }
    for (size_t cursor = 0UL; cursor < pending.size(); ++cursor) {
      const af::AscNodePtr &node = pending[cursor];
      if (node == nullptr || !visited.emplace(node.get()).second) {
        continue;
      }
      if (++owner_counts[node.get()] > 1UL) {
        return true;
      }
      for (const auto &producer : node->GetInDataNodes()) {
        pending.emplace_back(std::dynamic_pointer_cast<af::AscNode>(producer));
      }
    }
  }
  return false;
}

// [组路径 SK 分段] 成员下游闭包（含共享归并/归约链）里的 Reduce 节点数。
size_t CountDownstreamReduces(const std::vector<af::AscNodePtr> &members) {
  std::vector<af::AscNodePtr> pending;
  std::unordered_set<const af::AscNode *> visited;
  for (const af::AscNodePtr &member : members) {
    for (const auto &consumer : member->GetOutDataNodes()) {
      pending.emplace_back(std::dynamic_pointer_cast<af::AscNode>(consumer));
    }
  }
  size_t reduce_count = 0UL;
  for (size_t cursor = 0UL; cursor < pending.size(); ++cursor) {
    const af::AscNodePtr &node = pending[cursor];
    if (node == nullptr || !visited.emplace(node.get()).second) {
      continue;
    }
    if (ScheduleUtils::IsReduce(node)) {
      ++reduce_count;
    }
    for (const auto &consumer : node->GetOutDataNodes()) {
      pending.emplace_back(std::dynamic_pointer_cast<af::AscNode>(consumer));
    }
  }
  return reduce_count;
}

// [组路径 SK 分段] 结构校验：每个成员恰好一个 output 边界的写侧 Store；共享链上不存在“读边界的 Load 直接
// 喂给写边界的 Store”这种叠置边界；按连通性分区后段数等于成员数加一，且每段至多一个 IndirectLoad。
bool IsSkSegmentedStructureSound(const af::AscGraph &graph, const std::vector<af::AscNodePtr> &members) {
  std::vector<size_t> output_store_counts(members.size(), 0UL);
  for (const auto &node : graph.GetAllNodes()) {
    for (size_t index = 0UL; index < members.size(); ++index) {
      if (node->GetName() == members[index]->GetName() + "_sk_output_store") {
        ++output_store_counts[index];
      }
    }
    if (!IsAscOp<af::ascir_op::Store>(node)) {
      continue;
    }
    bool feeds_workspace = false;
    for (const auto &consumer : node->GetOutDataNodes()) {
      feeds_workspace = feeds_workspace || IsAscOp<af::ascir_op::Workspace>(consumer);
    }
    if (!feeds_workspace) {
      continue;
    }
    const auto &producers = node->GetInDataNodes();
    const auto producer = producers.empty() ? nullptr : std::dynamic_pointer_cast<af::AscNode>(producers.at(0));
    if (producer == nullptr || !IsAscOp<af::ascir_op::Load>(producer)) {
      continue;
    }
    const auto &load_producers = producer->GetInDataNodes();
    if (!load_producers.empty() && IsAscOp<af::ascir_op::Workspace>(load_producers.at(0))) {
      GELOGW("[IndirectLoad] Gather group SK segmented redirect: stacked workspace boundary at store[%s].",
             node->GetName().c_str());
      return false;
    }
  }
  for (size_t index = 0UL; index < members.size(); ++index) {
    if (output_store_counts[index] != 1UL) {
      GELOGW("[IndirectLoad] Gather group SK segmented redirect: member[%s] has %zu output boundary stores.",
             members[index]->GetNamePtr(), output_store_counts[index]);
      return false;
    }
  }
  // 在可丢弃的副本上预演连通性分区：成员落在同一段说明生产链仍然相连，后续调度按“段内单 IL”处理会失败。
  ascir::ImplGraph partition_probe(graph.GetName().c_str());
  if (!partition_probe.CopyFrom(graph)) {
    return false;
  }
  // 与 GeneratorTask 的 SK 分区走同一入口：先取节点顺序，再调用带顺序的分区重载。
  std::vector<af::AscNodePtr> node_order;
  if (indirect_load_detail::BuildSkPartitionOrder(partition_probe, members.front(), node_order) != af::SUCCESS) {
    return false;
  }
  std::vector<ascir::ImplGraph> segments;
  if (ScheduleGroupGraphPartitioner::PartitionByConnectivity(partition_probe, segments, node_order) != af::SUCCESS ||
      segments.size() != members.size() + 1UL) {
    GELOGW("[IndirectLoad] Gather group SK segmented redirect: partition yields %zu segments, expected %zu.",
           segments.size(), members.size() + 1UL);
    return false;
  }
  for (const auto &segment : segments) {
    if (ascgen_utils::indirect_load::GetAllIndirectLoadNodes(segment).size() > 1UL) {
      GELOGW("[IndirectLoad] Gather group SK segmented redirect: a segment holds more than one IndirectLoad.");
      return false;
    }
  }
  return true;
}

// SIMT 候选的 normal-schedule 角色标注：豁免集即 lowering 侧
// BuildSimtLoweringMetadata 会校验的 index_region，其中与 normal_schedule
// 闭包重叠的共享节点不能被兜底清理掉角色。
af::Status AnnotateSimtScheduleRoles(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                     const RewrittenGraphAnalysis &analysis) {
  NodeSet normal_schedule_nodes;
  GE_ASSERT_SUCCESS(AnnotateSimtFanoutBranches(indirect_load, analysis, normal_schedule_nodes));
  NodeSet lowering_exempt;
  for (const auto &region_node : analysis.index_region) {
    lowering_exempt.emplace(region_node.get());
  }
  return indirect_load_detail::ClearNormalScheduleSimtRoles(graph, normal_schedule_nodes, lowering_exempt);
}

// [边界化降级收缩] 把融合区域收缩为 index 链（与多 gather 组员计划同构）：
// - 有 post-Reduce：从 index_region 擦除输出链闭包（含汇入链中的 side-input）与
//   Reduce 之前的 producer 链，Reduce 及其后置链一并退出，均转普通调度执行。
// - 无 post-Reduce：全链折叠形态的区域还含其余 Store 终态分支与共享 side-input 外部
//   store 链（CollectSimtFusedRegionMembers 的扩展），只擦首个 Store 闭包会留下持
//   skip 角色但 lowering（边界化只收 index 链 store）不建链的成员——目标 buffer 永不
//   写入。按 index 链整体重算（与组员 CollectSimtGroupIndexRegion 同构），输出侧节点
//   全部恢复普通调度发射。
// 返回 false 表示候选已被拒绝：index 链存在无法供值的外部消费者（如 ge 被 select
// 复用，边界化求值器折叠 ge 后普通 VF 读不到），边界化不可行，回退拒绝语义。
bool ShrinkSimtRegionForBoundaryFusion(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                       const NodeSet &output_chain, RewrittenGraphAnalysis &analysis,
                                       bool &is_candidate_legal) {
  if (analysis.post_reduce != nullptr) {
    analysis.index_region.erase(
        std::remove_if(analysis.index_region.begin(), analysis.index_region.end(),
                       [&output_chain](const af::AscNodePtr &node) { return output_chain.count(node.get()) != 0UL; }),
        analysis.index_region.end());
    return true;
  }
  NodePath boundary_region;
  if (!CollectSimtGroupIndexRegion(graph, indirect_load, boundary_region, NodeSet{}, nullptr)) {
    is_candidate_legal = false;
    GELOGI(
        "[IndirectLoad] Reject SIMT boundary fusion candidate: index chain has unservable external "
        "consumers, node[%s].",
        indirect_load->GetNamePtr());
    return false;
  }
  analysis.index_region = std::move(boundary_region);
  return true;
}

// [边界化两阶段判定] SIMT 求值器把 IL 前向链整体折叠为标量表达式，链上出现无 V2
// 标量实现的算子（pow/fmod/remainder 等，按 V2 能力查询判定，不设算子白名单）时
// 发射期必然断言失败——降级为边界化形态：SIMT 只做 gather，value 逐 tile 写 UB
// 局部目标（组员空链同构），输出链交普通 VF 代码在同一循环迭代内消费。
// 判定对象为“求值器消费链”：无 post-Reduce 时即整条输出链；有 post-Reduce 时为其
// Reduce 之前的 producer 链（Reduce 及其后置链本就由普通调度执行，不进入求值器）。
// 判定先于区域校验与角色注解执行：融合区域（index_region）同步收缩为 index 链，
// ValidateSimtTemplateRegion 的“求值器消费集全部可发射”校验收缩为 index 链校验
// （index 链无法退出求值器——index 计算必须折叠，不可发射时直接拒绝候选），
// AnnotateSimtTemplateRoles/AnnotateSimtFanoutBranches 在收缩后的区域上工作（输出链
// 不再获得求值器角色）。候选被拒绝时置 is_candidate_legal=false，boundary_fusion 仅在
// 降级成立时置 true。
// 第二个降级原因：post Reduce 尾链直接消费 IndirectLoad value。求值器只有一个 UB 目标
// 且留给归约输入，归约后的普通向量代码读不到 value；边界化后 value 写入局部目标。
void LogSimtBoundaryFusionFallback(const af::AscNodePtr &unemittable, const af::AscNodePtr &expanding_brc,
                                   const af::AscNodePtr &indirect_load, const af::AscNodePtr &post_reduce) {
  if (unemittable != nullptr) {
    GELOGI(
        "[IndirectLoad] SIMT evaluator chain node[%s] has no scalar emission; fall back to boundary fusion "
        "(gather-only SIMT), post_reduce[%s], node[%s].",
        unemittable->GetNamePtr(), post_reduce == nullptr ? "none" : post_reduce->GetNamePtr(),
        indirect_load->GetNamePtr());
    return;
  }
  if (expanding_brc != nullptr) {
    GELOGI(
        "[IndirectLoad] SIMT evaluator chain Broadcast[%s] expands domain beyond IndirectLoad output; fall back to "
        "boundary fusion (gather-only SIMT), post_reduce[%s], node[%s].",
        expanding_brc->GetNamePtr(), post_reduce == nullptr ? "none" : post_reduce->GetNamePtr(),
        indirect_load->GetNamePtr());
    return;
  }
  GELOGI(
      "[IndirectLoad] post Reduce tail consumes the IndirectLoad value; fall back to boundary fusion "
      "(gather-only SIMT), reduce[%s], node[%s].",
      post_reduce->GetNamePtr(), indirect_load->GetNamePtr());
}

// 归约尾链直接消费 IL value，且经典 post-Reduce 的输出重定向会把尾链改读到别的 tensor
// （归约输入链不是 IL value 本身）——此时尾链读到的是归约输入而非 value。归约直接消费
// IL value 时重定向为空操作，且该 value 有归约之外的读者、不会被原地复用，经典形态正确。
bool IsTailRedirectedFromValue(const af::AscNodePtr &indirect_load) {
  return ascgen_utils::indirect_load::IsSimtValueConsumedByPostReduceTail(indirect_load) &&
         ascgen_utils::indirect_load::GetSimtPostReduceLocalProducer(indirect_load) != indirect_load;
}

// 上述形态下唯一能供出 value 的是边界化；两处未验证的组合不走边界化，直接拒绝候选
// （回退其他模板），不生成可能静默错值的 kernel：
// - 非 AR 归约：逐 tile 局部目标布局仅与 AR（尾轴连续归约段）的归约布局同构；
// - 形状保持 Norm（Softmax）：因布局约束不降级。
bool RejectUnsupportedValueTail(const af::AscNodePtr &indirect_load, const RewrittenGraphAnalysis &analysis,
                                bool is_shape_preserving_norm, bool &is_candidate_legal) {
  if (!IsTailRedirectedFromValue(indirect_load)) {
    return false;
  }
  const char *reason = nullptr;
  if (is_shape_preserving_norm) {
    reason = "the shape-preserving Norm input differs from the IndirectLoad value";
  } else {
    bool reduce_is_ar = false;
    if (IsSimtArPostReduce(analysis.post_reduce, reduce_is_ar) != af::SUCCESS || !reduce_is_ar) {
      reason = "the reduce is not AR";
    }
  }
  if (reason == nullptr) {
    return false;
  }
  is_candidate_legal = false;
  GELOGI("[IndirectLoad] Reject SIMT candidate: post Reduce tail consumes the IndirectLoad value while %s, node[%s].",
         reason, indirect_load->GetNamePtr());
  return true;
}

af::Status TrySimtBoundaryFusionFallback(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                         RewrittenGraphAnalysis &analysis, bool &boundary_fusion,
                                         bool &is_candidate_legal) {
  // output_chain：从 Store 回溯的整条输出链，用于把输出侧闭包移出 SIMT 求值器；
  // evaluator_chain：当前形态下真正进入标量求值器的节点集，用于可发射性判定。
  NodeSet output_chain;
  NodeSet evaluator_chain;
  NodePath output_terminals{analysis.output_store};
  if (analysis.post_reduce == nullptr) {
    // All output branches enter the evaluator, regardless of which Store was visited first.
    output_terminals.clear();
    indirect_load_detail::CollectSimtOutputStoreTerminals(indirect_load, output_terminals);
  }
  bool chain_ready = CollectSimtBackwardRegion(output_terminals, indirect_load, output_chain);
  if (chain_ready) {
    if (analysis.post_reduce == nullptr) {
      evaluator_chain = output_chain;
    } else {
      const af::AscNodePtr local_producer = ascgen_utils::indirect_load::GetSimtPostReduceLocalProducer(indirect_load);
      chain_ready =
          local_producer != nullptr && CollectSimtBackwardRegion({local_producer}, indirect_load, evaluator_chain);
    }
  }
  if (!chain_ready) {
    return af::SUCCESS;
  }
  const auto unemittable = FindUnemittableSimtEvaluatorNode(graph, evaluator_chain);
  const auto expanding_brc =
      unemittable == nullptr ? FindDomainExpandingBroadcast(graph, indirect_load, evaluator_chain) : nullptr;
  // post Reduce 尾链由普通向量代码发射，只能读 UB 中的值。输出重定向会把尾链改读到归约
  // 输入链的 UB 目标时，标量求值器无法经唯一的 UB 目标同时给出 value 与归约输入，同样
  // 降级边界化。
  const bool value_consumed_by_tail = analysis.post_reduce != nullptr && IsTailRedirectedFromValue(indirect_load);
  if (unemittable == nullptr && expanding_brc == nullptr && !value_consumed_by_tail) {
    return af::SUCCESS;
  }
  const size_t output_rank = indirect_load->outputs()[0]->attr.axis.size();
  // 无 post-Reduce 时边界化轴布局要求 outer/inner 分离（boundary=rank-1）：rank-1
  // 输出无行结构可分离，逐 tile 局部目标形态退化，拒绝候选回退其他模板。有
  // post-Reduce 时 boundary 取 first_reduce，由 Reduce 布局提供行/归约段分离。
  if (analysis.post_reduce == nullptr && output_rank <= 1UL) {
    is_candidate_legal = false;
    GELOGI(
        "[IndirectLoad] Reject SIMT boundary fusion candidate: rank-%zu output has no separable row axis, "
        "node[%s].",
        output_rank, indirect_load->GetNamePtr());
    return af::SUCCESS;
  }
  boundary_fusion = true;
  LogSimtBoundaryFusionFallback(unemittable, expanding_brc, indirect_load, analysis.post_reduce);
  if (analysis.post_reduce != nullptr) {
    // Reduce 之前的 producer 链不再由求值器折叠：首个访问到的 Store 直连 IL 时，
    // 从该 Store 回溯的闭包不含这条链，需并入待擦除集合，否则它保留 SIMT 角色而无人发射。
    output_chain.insert(evaluator_chain.begin(), evaluator_chain.end());
  }
  (void)ShrinkSimtRegionForBoundaryFusion(graph, indirect_load, output_chain, analysis, is_candidate_legal);
  return af::SUCCESS;
}

af::Status ApplyGraphPass(af::AscGraph &graph, const af::AscNodePtr &indirect_load, ascir::TemplateId template_id,
                          bool &is_candidate_legal, bool has_live_candidate, bool &sk_redirect_fired,
                          bool suppress_sk_redirect = false, uint32_t redirect_trigger_mask = kSkRedirectTriggerAll,
                          bool clear_simt_roles = true) {
  GELOGD("[IndirectLoad] Apply graph pass for node[%s], template_id[%d].", indirect_load->GetNamePtr(),
         static_cast<int32_t>(template_id));
  is_candidate_legal = true;
  // [重定向回退信号] SK 候选被重定向后，在任何校验出口被拒都由调用方（Generate）基于
  // 原始图回退常规 SK 候选；sk_redirect_fired 由 TryRedirectSkCandidateToSimt 在重定向
  // 发生时置位（静态窗口超限的重定向不置位：SK 全载候选必然被 StaticUbTemplateFilter
  // 淘汰，回退无价值）。
  sk_redirect_fired = false;
  if (!IsValueDtypeSupportedByTemplate(indirect_load, template_id)) {
    is_candidate_legal = false;
    return af::SUCCESS;
  }
  if (template_id == ascir::TemplateId::kIndirectLoadSK) {
    if (TryRedirectSkCandidateToSimt(graph, indirect_load, template_id, has_live_candidate, suppress_sk_redirect,
                                     sk_redirect_fired, redirect_trigger_mask)) {
      template_id = ascir::TemplateId::kIndirectLoadSimt;
    } else {
      return indirect_load_detail::ApplySkGraphPass(graph, indirect_load, is_candidate_legal);
    }
  }
  // [组路径 SK 分段] 逐成员处理同一张图时只有首个成员清理整图角色：后续成员再次清理会抹掉
  // 前面成员已标注的 SIMT 角色。
  if (template_id == ascir::TemplateId::kIndirectLoadSimt && clear_simt_roles) {
    GE_ASSERT_SUCCESS(indirect_load_detail::ClearSimtTemplateRoles(graph));
  }
  RewrittenGraphAnalysis analysis;
  GE_ASSERT_SUCCESS(AnalyzeRewrittenGraph(graph, indirect_load, template_id, is_candidate_legal, analysis));
  if (!is_candidate_legal) {
    return af::SUCCESS;
  }
  GE_ASSERT_SUCCESS(CompleteInputDataTensorAttrs(analysis));

  // [边界化两阶段判定]（机制与收缩语义见 TrySimtBoundaryFusionFallback）：形状保持
  // Norm（Softmax）与 SK 分段重定向形态维持既有路径不参与本判定；但归约尾链直接消费
  // IL value 且无法供出 value 的组合（非 AR 归约 / Norm 输入非 IL value）先拒绝候选。
  const bool is_shape_preserving_norm =
      analysis.post_reduce != nullptr && af::ops::IsOps<af::ascir_op::Softmax>(analysis.post_reduce);
  bool boundary_fusion = false;
  if (template_id == ascir::TemplateId::kIndirectLoadSimt && !ascir::IsSkSegmentedSimt(*indirect_load) &&
      RejectUnsupportedValueTail(indirect_load, analysis, is_shape_preserving_norm, is_candidate_legal)) {
    return af::SUCCESS;
  }
  if (template_id == ascir::TemplateId::kIndirectLoadSimt && !is_shape_preserving_norm &&
      !ascir::IsSkSegmentedSimt(*indirect_load) && analysis.output_store != nullptr) {
    GE_ASSERT_SUCCESS(
        TrySimtBoundaryFusionFallback(graph, indirect_load, analysis, boundary_fusion, is_candidate_legal));
    if (!is_candidate_legal) {
      return af::SUCCESS;
    }
  }
  if (boundary_fusion && analysis.output_store != nullptr && analysis.post_reduce == nullptr) {
    // [边界化列分块] 无 post-Reduce 时下游 VF 链 tile 块 = 行 × 全列会超平台 UB，
    // 拆分列轴收敛块大小。有 post-Reduce 时 tile 已由归约段（inner=归约段×后缀）
    // 界定，拆列会改变 Reduce 的输入视图，保持原布局。
    GE_ASSERT_SUCCESS(
        SplitBoundaryFusionColumnTile(graph, indirect_load, analysis.output_store, analysis.index_region));
  }
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::SetSimtBoundaryFusion(indirect_load, boundary_fusion));

  // The SIMT template overwrites this boundary from its post-reduce layout; without a post Reduce the
  // full output rank is the boundary. The SIMD template does not use this value.
  size_t boundary = indirect_load->outputs()[0]->attr.axis.size();
  GE_ASSERT_SUCCESS(ValidateTemplate(indirect_load, template_id, analysis, boundary, is_candidate_legal));
  if (!is_candidate_legal) {
    MarkCandidateRejected(template_id, indirect_load);
    return af::SUCCESS;
  }
  GE_ASSERT_SUCCESS(AnnotateTemplate(indirect_load, template_id, analysis));
  if (template_id == ascir::TemplateId::kIndirectLoadSimt) {
    GE_ASSERT_SUCCESS(AnnotateSimtScheduleRoles(graph, indirect_load, analysis));
  }
  GE_ASSERT_SUCCESS(NormalizeTemplateAxes(graph, indirect_load, template_id, analysis, boundary, is_candidate_legal));
  if (!is_candidate_legal) {
    MarkCandidateRejected(template_id, indirect_load);
    return af::SUCCESS;
  }
  // [边界化视图播种] value tensor 的向量化视图按模板 vectorized 轴播种（与组员同构）：
  // 行为复位使 preserves_vectorized_axis 失效，调度期通用 DeriveNodeVectorizedAxes 会
  // 重算写入，播种提供调度前的中间态防护（actual_size/offset 表达式的量纲来源，
  // CalcVectorizedElementCount 读该视图）。
  if (ascgen_utils::indirect_load::IsSimtBoundaryFusion(indirect_load)) {
    GE_ASSERT_SUCCESS(SeedGroupMemberValueVectorizedViews({indirect_load}, is_candidate_legal));
    if (!is_candidate_legal) {
      return af::SUCCESS;
    }
  }
  GE_ASSERT_SUCCESS(CompletePreservedVectorizedViews(graph));
  GE_ASSERT_SUCCESS(FinalizeTemplate(indirect_load, template_id));
  bool metadata_supported = false;
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::FinalizeLoweringMetadata(indirect_load, metadata_supported));
  if (!metadata_supported) {
    is_candidate_legal = false;
    MarkCandidateRejected(template_id, indirect_load);
  }
  return af::SUCCESS;
}

// 六级降级阶梯 L2/L3/L4 判定（全部 schedule 侧编译期判定，算法与常量见设计文档
// 「六级降级阶梯（六级终态设计）」章节）：
// - L4（V2 多 evaluator）：资源压力模型超最低档配额（模型规格与常量依据见设计文档
//   「寄存器压力模型」章节）。
// - L2（寄存器归并）：归并树（成员输出前向闭包，成员为边界）全部节点可标量发射、无共享
//   Reduce 终端、side input 可整体标量发射——Scalar/ScalarData/GM load 直接支持；③ 区域外
//   elewise 链经后向闭包拉入发射（链上 Load 收为 side load）；② 视图匹配成员 index load 的
//   GM load 无需特判（use_logical_offset 坐标折叠按自身物理视图寻址）。
// - L3（UB 归并）：其余情形——各路 value 写 UB 局部目标，归并链向量代码执行。
// 防漂移：此处仅做门控与角色标注；side load 寻址分类与输出链 tensor id 由 codegen 在
// codegen 期图上用同一分类函数重建（节点名跨图副本稳定，视图/张量 id 会漂移）。
// 寄存器压力模型常数与档位映射已上移至 indirect_load/indirect_load_simt_resource_model.h（kSimtFusedRegister* /
// SimtFusedRegisterDemand / SimtFusedThreadTier，位宽感知——调度期门控与 codegen 漂移
// 防护共用；取值依据与推导见设计文档「寄存器压力模型」）。

// ==================== 调度期组候选 UB 可行性预估（硬下界，保守放行） ====================
// 与单 gather 的 IsSkWindowUbInfeasible/IsSimtUbInfeasible 同源思路：只估"再怎么缩
// tile 也省不掉的硬下界"；平台信息不可得或任一成员 shape 动态时保守放行（并存竞标下
// 漏放行的后果是 tiling 期资源否决后由 SK 兜底候选接管，误放行的后果是白白损失融合
// 机会）。定位为编译期优化（跳过资源下界超限候选的生成与求解），非正确性必需。

af::Status PartitionTaskGraph(const ascir::ImplGraph &graph, const af::AscNodePtr &indirect_load, bool is_sk_template,
                              std::vector<ascir::ImplGraph> &grouped_graphs) {
  if (!is_sk_template) {
    return ScheduleGroupGraphPartitioner::PartitionByConnectivity(graph, grouped_graphs);
  }
  std::vector<af::AscNodePtr> node_order;
  GE_ASSERT_SUCCESS(BuildSkPartitionOrder(graph, indirect_load, node_order));
  GE_ASSERT_SUCCESS(ScheduleGroupGraphPartitioner::PartitionByConnectivity(graph, grouped_graphs, node_order));
  return RestoreSkTemplateAxes(grouped_graphs);
}

af::Status RefreshTaskAxisSizes(std::vector<ascir::ImplGraph> &grouped_graphs, bool need_update_axis,
                                bool is_sk_template) {
  if ((!need_update_axis && !is_sk_template) || grouped_graphs.size() <= 1UL) {
    return af::SUCCESS;
  }
  for (auto &subgraph : grouped_graphs) {
    if (ScheduleUtils::FindFirstNodeOfType<af::ascir_op::Concat>(subgraph) != nullptr) {
      continue;
    }
    af::AscNodePtr subgraph_indirect_load;
    if (is_sk_template) {
      GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::ValidateSingleIndirectLoadNode(subgraph, subgraph_indirect_load));
    }
    if (subgraph_indirect_load == nullptr) {
      GE_ASSERT_SUCCESS(ScheduleGroupGraphPartitioner::RefreshAxisSize(subgraph));
    }
  }
  return af::SUCCESS;
}

af::Status ReduceTaskGraphCount(std::vector<ascir::ImplGraph> &grouped_graphs, const OptimizerOptions &options) {
  if (options.graph_type != GraphType::kFusedAscBackend) {
    return af::SUCCESS;
  }
  const auto backend_spec = BackendSpec::GetInstance();
  GE_ASSERT_NOTNULL(backend_spec);
  return ScheduleGroupGraphPartitioner::ReduceGraphCount(grouped_graphs, backend_spec->max_group_num_per_compile_unit);
}

af::Status FinalizeGroupedGraphLoweringMetadata(std::vector<ascir::ImplGraph> &grouped_graphs) {
  for (auto &graph : grouped_graphs) {
    // 多 gather 水平融合：同一 grouped graph 可包含组内全部 IndirectLoad，逐个校验。
    for (const af::AscNodePtr &indirect_load : ascgen_utils::indirect_load::GetAllIndirectLoadNodes(graph)) {
      const auto template_id = ascir::GetTemplateIdOrDefault(*indirect_load);
      // FinalizeLoweringMetadata 仅支持 SIMD/SIMT：SK 的分区图不含该 lowering
      // 元数据，不进入本循环的元数据检查。
      if (template_id != ascir::TemplateId::kIndirectLoadSimd && template_id != ascir::TemplateId::kIndirectLoadSimt) {
        continue;
      }
      // Norm 区域完整性：区域节点必须与 IndirectLoad 同组，否则统计分支与
      // 原始输入回流被拆到不同 Kernel。SK 除外：SK 的 workspace 分区本身就是
      // 把 Gather 与后续计算合法拆到不同 grouped graph，区域节点位于其他分区
      // 属预期形态，仅记录日志不阻断。
      ascgen_utils::norm::NormInfo norm_info;
      GE_ASSERT_SUCCESS(ascgen_utils::norm::TryGetNormInfo(indirect_load, norm_info));
      if (norm_info.kind != ascgen_utils::norm::NormInfo::Kind::kNone && !norm_info.region_node_names.empty()) {
        const bool is_sk_split = template_id == ascir::TemplateId::kIndirectLoadSK;
        for (const auto &node_name : norm_info.region_node_names) {
          if (graph.FindNode(node_name.c_str()) == nullptr) {
            GE_ASSERT_TRUE(!is_sk_split, "Norm region node[%s] is split out of grouped graph[%s], IndirectLoad[%s].",
                           node_name.c_str(), graph.GetName().c_str(), indirect_load->GetNamePtr());
            GELOGI("[IndirectLoad] Norm region node[%s] resides in another SK workspace partition of graph[%s].",
                   node_name.c_str(), graph.GetName().c_str());
          }
        }
      }
      bool metadata_supported = false;
      GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::FinalizeLoweringMetadata(indirect_load, metadata_supported));
      GE_ASSERT_TRUE(metadata_supported,
                     "IndirectLoad lowering metadata is unsupported in grouped graph[%s], node[%s].",
                     graph.GetName().c_str(), indirect_load->GetNamePtr());
    }
    // [P1-2] 组内全部成员的 lowering metadata 已终态：落定 fused primary 的 policy TBuf UB 预留
    // 上界（torch 路径的 tiling 从 UB 上限扣减它，codegen 发射侧断言实配不超过它）。
    for (const af::AscNodePtr &indirect_load : ascgen_utils::indirect_load::GetAllIndirectLoadNodes(graph)) {
      if (ascgen_utils::indirect_load::IsSimtFusedPrimary(indirect_load)) {
        GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::UpdateSimtFusedPolicyUbReserve(graph, indirect_load));
      }
    }
  }
  return af::SUCCESS;
}

// 零候选显式失败日志附带各 IndirectLoad 输入视图的 sizes/strides：候选被拒的具体原因只有
// INFO 级日志（需开 slog 才可见），ERROR 级日志带上视图数值即可直接定位不支持的输入布局。
std::string FormatIndirectLoadInputViews(const ascir::HintGraph &graph) {
  std::ostringstream views;
  for (const auto &node : ascgen_utils::indirect_load::GetAllIndirectLoadNodes(graph)) {
    for (const auto &input : node->inputs()) {
      views << " [" << node->GetNamePtr() << "] sizes=[";
      for (size_t dim = 0UL; dim < input->attr.repeats.size(); ++dim) {
        if (dim > 0UL) {
          views << ",";
        }
        views << input->attr.repeats[dim];
      }
      views << "] strides=[";
      for (size_t dim = 0UL; dim < input->attr.strides.size(); ++dim) {
        if (dim > 0UL) {
          views << ",";
        }
        views << input->attr.strides[dim];
      }
      views << "]";
    }
  }
  return views.str();
}

// 候选图副本内直接后置 Softmax Pattern 的规范化策略（主图因 Reduce Generator 遇 IndirectLoad
// 提前返回而不会执行 Softmax 替换，必须在副本内完成，使 CollectOutputBoundaries 看到的是
// 专用 Softmax 节点而非 Max/Sum 双 Reduce；仅替换原始输入直接来自本 IndirectLoad 输出的
// Pattern）。SK 候选保留原始 Pattern 的前提是“本候选会走重定向”：命中窗口不可行 / 动态
// 尾轴 / R-before-gather-axis / post-Reduce UB 不可行触发器，且下游为 Norm Region DAG 或命中
// materialize 重定向（即 TryRedirectSkCandidateToSimt 的第一道门禁）；命中触发器但第一道门禁
// 不通过的候选回落普通 SK，仍走规范化。窗口触发器下内联 SIMT 的 UB 下界可行且已有其他候选
// 时，TryRedirectSkCandidateToSimt 的第二道门禁同样不重定向，该候选保留原始链——此时窗口
// 不可行，常规 SK 必被 StaticUbTemplateFilter 淘汰，不会执行。保留的候选不规范化——规范化
// Softmax 按整行一次归一化，被分段 tiling 切 R 且无跨 tile 合并协议会产生精度错误，而原始链是
// Norm Region DAG，可按 SK 分段形态正确归约（重定向见 ApplyGraphPass）；动态尾轴下 SoftmaxAR
// 全载形态对符号 R 不可静态验证，同理。不保留的 SK 候选按普通 SK 执行，需要规范化产物（与分段
// 候选被拒后回退分支的显式规范化同语义）。SIMD/SIMT 候选不受影响，走 SoftmaxAR 内联路径。
af::Status NormalizeCandidateDirectPostSoftmax(ascir::ImplGraph &candidate_graph,
                                               const af::AscNodePtr &candidate_indirect_load,
                                               ascir::TemplateId template_id) {
  const bool keep_softmax_pattern =
      template_id == ascir::TemplateId::kIndirectLoadSK &&
      (indirect_load_detail::IsSkWindowUbInfeasible(candidate_indirect_load) ||
       indirect_load_detail::IsSkRedirectRequiredForDynamicTail(candidate_graph, candidate_indirect_load) ||
       UsesSkSegmentedSimtForm(candidate_graph, candidate_indirect_load)) &&
      (IsNormRegionDag(candidate_indirect_load) ||
       indirect_load_detail::IsSkMaterializeRedirectRequired(candidate_indirect_load));
  if (keep_softmax_pattern) {
    return af::SUCCESS;
  }
  bool softmax_normalized = false;
  GE_ASSERT_SUCCESS(
      softmax_pattern::NormalizeDirectPostSoftmax(candidate_graph, candidate_indirect_load, softmax_normalized));
  if (softmax_normalized) {
    // 替换后候选图中节点名不变（Softmax 以原 TrueDiv 名+"_softmax"重建），
    // 后续 ApplyGraphPass 按模板重新执行改写与校验。
    GELOGI("[IndirectLoad] Candidate[%d] normalized direct post Softmax for node[%s].",
           static_cast<int32_t>(template_id), candidate_indirect_load->GetNamePtr());
  }
  return af::SUCCESS;
}

// [重定向回退] 已重定向的 SK 候选被校验拒绝时，基于原始图重新生成常规 SK 全载候选：候选图
// 已被重定向改写（插入 output workspace 边界、IL 带分段标记、Norm 链被边界隔断），不能在其上
// 重建。回退图先规范化 softmax（重定向路径为保留原始 Pattern 链跳过了规范化，常规 SK 依赖
// 规范化产物），再抑制重定向走完整校验；可行时以回退图替换候选图并置 legal。
af::Status RetryPlainSkAfterSegmentedRejection(const af::AscGraph &graph, const std::string &indirect_load_name,
                                               ascir::ImplGraph &candidate_graph,
                                               af::AscNodePtr &candidate_indirect_load, bool has_live_candidate,
                                               bool &is_candidate_legal) {
  GELOGW("[IndirectLoad] Segmented candidate rejected for node[%s], retry plain SK candidate.",
         indirect_load_name.c_str());
  ascir::ImplGraph fallback_graph(graph.GetName().c_str());
  GE_ASSERT_TRUE(fallback_graph.CopyFrom(graph), "Failed to copy graph [%s] for SK fallback.", graph.GetName().c_str());
  const af::AscNodePtr fallback_il = fallback_graph.FindNode(indirect_load_name.c_str());
  GE_ASSERT_NOTNULL(fallback_il, "Failed to find IndirectLoad node[%s] in SK fallback graph.",
                    indirect_load_name.c_str());
  GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::SetImplementation(
      fallback_il, ascgen_utils::indirect_load::Implementation::kDefault));
  bool fallback_softmax_normalized = false;
  GE_ASSERT_SUCCESS(
      softmax_pattern::NormalizeDirectPostSoftmax(fallback_graph, fallback_il, fallback_softmax_normalized));
  bool fallback_legal = false;
  bool fallback_redirect_fired = false;
  GE_ASSERT_SUCCESS(ApplyGraphPass(fallback_graph, fallback_il, ascir::TemplateId::kIndirectLoadSK, fallback_legal,
                                   has_live_candidate, fallback_redirect_fired,
                                   /*suppress_sk_redirect=*/true));
  if (fallback_legal) {
    candidate_graph = std::move(fallback_graph);
    candidate_indirect_load = fallback_il;
    is_candidate_legal = true;
  }
  return af::SUCCESS;
}
}  // namespace

namespace {
// [embedding-bag 规约直出] 形态命中时把 gather 轴（IL 输出 0 轴）分块出的 tile 内轴对齐到
// payload：块边界只落在整组（样本）边界，行窗口按整组驻留、各组规约结果直接落位，不完整
// 组只可能出现在最后一个块的末尾。ATT 的变量步进与上界都按 align 取整。
void SetBagReduceTileAlign(ascir::ImplGraph &graph, const af::AscNodePtr &indirect_load) {
  ascgen_utils::indirect_load::TemplateLogicalView logical_view;
  int64_t payload = 0L;
  if (GetTemplateLogicalView(indirect_load, logical_view) != af::SUCCESS || logical_view.output.sizes.size() < 2UL ||
      !logical_view.output.sizes[1].GetConstValue(payload) || payload <= 0L ||
      indirect_load->outputs()[0]->attr.axis.empty()) {
    return;
  }
  const af::AxisId gather_axis_id = indirect_load->outputs()[0]->attr.axis[0];
  // 轴的 from 链回溯到 gather 轴即为它的分块轴（递归深度即切分层级）。
  const std::function<bool(int64_t)> descends_from_gather = [&](const int64_t axis_id) -> bool {
    if (axis_id == static_cast<int64_t>(gather_axis_id)) {
      return true;
    }
    const auto *axis = graph.FindAxis(axis_id);
    if (axis == nullptr) {
      return false;
    }
    return std::any_of(axis->from.begin(), axis->from.end(),
                       [&](const int64_t parent) { return descends_from_gather(parent); });
  };
  // gather 轴与 payload 轴在调度后合并为一个轴（Merged），每核分块/tile 轴由它再切分得到；
  // 对齐要求设置在合并轴及其切分出的 tile 轴上，ATT 的变量步进与上界都按 align 取整。
  for (const auto &axis : graph.GetAllAxis()) {
    if (axis == nullptr ||
        (axis->type != af::Axis::Type::kAxisTypeMerged && axis->type != af::Axis::Type::kAxisTypeTileInner &&
         axis->type != af::Axis::Type::kAxisTypeTileOuter)) {
      continue;
    }
    if (descends_from_gather(axis->id)) {
      axis->align = af::Symbol(payload);
    }
  }
}

// [embedding-bag 规约直出] 取 SIMT kernel 实际寻址使用的索引物理视图步长，交给形态判定：
// 逻辑视图可能解析为原始装载窗口而非广播视图，不能据其判定索引布局。
// [embedding-bag 规约直出] SIMT 默认实现候选注册后做形态判定标记（幂等）：IL 发射
// 与 reduce 发射按 implementation 读取并切换专用调用序列；命中时同步设置分块对齐。
// 单独抽函数以控制 Generate 的分支复杂度。
void MarkEmbeddingBagReduceImplementation(ascir::TemplateId template_id,
                                          const ascgen_utils::indirect_load::Implementation &implementation,
                                          const af::AscNodePtr &indirect_load, ascir::ImplGraph &graph) {
  if (template_id == ascir::TemplateId::kIndirectLoadSimt &&
      implementation == ascgen_utils::indirect_load::Implementation::kDefault &&
      ascgen_utils::indirect_load::TryMarkEmbeddingBagReduce(indirect_load)) {
    SetBagReduceTileAlign(graph, indirect_load);
  }
}
}  // namespace

Status IndirectLoadScheduleCaseGenerator::Generate(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &graphs,
                                                   std::vector<std::string> &score_functions) {
  af::AscNodePtr indirect_load;
  IndirectLoadGroup group;
  bool is_group = false;
  GE_ASSERT_SUCCESS(CollectIndirectLoadEntry(graph, indirect_load, group, is_group));
  if (indirect_load == nullptr && !is_group) {
    return af::SUCCESS;
  }
  if (is_group) {
    return GenerateGroupCandidates(graph, group, graphs, score_functions);
  }
  GE_ASSERT_SUCCESS(ValidateIndirectLoadNode(indirect_load));
  GELOGI("[IndirectLoad] Generate schedule candidates for graph[%s], node[%s].", graph.GetName().c_str(),
         indirect_load->GetNamePtr());
  const std::string indirect_load_name = indirect_load->GetName();
  const TemplateCase cases[] = {
      {ascir::TemplateId::kIndirectLoadSimd, ascgen_utils::indirect_load::Implementation::kDefault},
      {ascir::TemplateId::kIndirectLoadSimd, ascgen_utils::indirect_load::Implementation::kGatherApi},
      {ascir::TemplateId::kIndirectLoadSimt, ascgen_utils::indirect_load::Implementation::kDefault},
      {ascir::TemplateId::kIndirectLoadSK, ascgen_utils::indirect_load::Implementation::kDefault}};
  // 首个 SIMD 候选（kDefault）的 lowering facade 判定结果：退化到 strided 时给后续 SIMT
  // 候选加分。facade 判定与实现无关（kGatherApi 同样先受 strided 判定约束），故取首个 SIMD 候选。
  bool simd_lowers_to_strided = false;
  for (const TemplateCase &template_case : cases) {
    const ascir::TemplateId template_id = template_case.template_id;
    if (template_case.implementation == ascgen_utils::indirect_load::Implementation::kGatherApi &&
        !indirect_load_detail::IsGatherApiCandidateLegal(indirect_load)) {
      continue;
    }
    if (HasReduceBeforeGatherAxis(indirect_load) && template_id != ascir::TemplateId::kIndirectLoadSK) {
      GELOGI("[IndirectLoad] Skip non-SK candidate[%d] for R-before-gather-axis post-Reduce layout, node[%s].",
             static_cast<int32_t>(template_id), indirect_load->GetNamePtr());
      continue;
    }
    // [SK-segmented SIMT] R-before-gather-axis / boundary-plane UB infeasible 布局下 SK 分区是
    // 语义载体（reduce 经 workspace 分段桥接），gather 段可用 SIMT 模板按其原生 tiling 执行：
    // SK 候选就地重定向，打分仍按 SK 模板；被校验拒绝时基于原始图回退常规 SK。
    ascir::ImplGraph candidate_graph(graph.GetName().c_str());
    GE_ASSERT_TRUE(candidate_graph.CopyFrom(graph), "Failed to copy graph [%s].", graph.GetName().c_str());
    af::AscNodePtr candidate_indirect_load = candidate_graph.FindNode(indirect_load_name.c_str());
    GE_ASSERT_NOTNULL(candidate_indirect_load, "Failed to find copied IndirectLoad node[%s].",
                      indirect_load_name.c_str());
    GE_ASSERT_SUCCESS(
        ascgen_utils::indirect_load::SetImplementation(candidate_indirect_load, template_case.implementation));
    GE_ASSERT_SUCCESS(NormalizeCandidateDirectPostSoftmax(candidate_graph, candidate_indirect_load, template_id));
    bool is_candidate_legal = false;
    bool sk_redirect_fired = false;
    GE_ASSERT_SUCCESS(ApplyGraphPass(candidate_graph, candidate_indirect_load, template_id, is_candidate_legal,
                                     !graphs.empty(), sk_redirect_fired));
    if (!is_candidate_legal && sk_redirect_fired) {
      GE_ASSERT_SUCCESS(RetryPlainSkAfterSegmentedRejection(
          graph, indirect_load_name, candidate_graph, candidate_indirect_load, !graphs.empty(), is_candidate_legal));
    }
    if (!is_candidate_legal || (template_id == ascir::TemplateId::kIndirectLoadSimd &&
                                !indirect_load_detail::IsStridedSimdCandidateLegal(candidate_indirect_load))) {
      GELOGW("[IndirectLoad] Skip illegal template candidate[%d] for node[%s].", static_cast<int32_t>(template_id),
             candidate_indirect_load->GetNamePtr());
      continue;
    }
    ascgen_utils::indirect_load::IndirectLoadAccessInfo access_info;
    GE_ASSERT_SUCCESS(ascgen_utils::indirect_load::GetIndirectLoadAccessInfo(candidate_indirect_load, access_info));
    if (template_id == ascir::TemplateId::kIndirectLoadSimd &&
        template_case.implementation == ascgen_utils::indirect_load::Implementation::kDefault) {
      simd_lowers_to_strided = LowersToStridedSimdFacade(candidate_indirect_load);
    }
    graphs.emplace_back(std::move(candidate_graph));
    // 形态标记与分块对齐先于评分函数生成：候选图的全部属性就位后再派生评分函数与后续调度。
    MarkEmbeddingBagReduceImplementation(template_id, template_case.implementation, candidate_indirect_load,
                                         graphs.back());
    score_functions.emplace_back(
        GenerateScoreFunc(template_case, access_info, candidate_indirect_load, graphs.back(), simd_lowers_to_strided));
    GELOGI("[IndirectLoad] Add schedule candidate[%d, %d] for node[%s].", static_cast<int32_t>(template_id),
           static_cast<int32_t>(template_case.implementation), candidate_indirect_load->GetNamePtr());
  }
  return af::SUCCESS;
}

bool IsGroupSkSegmentedRedirectRequired(const af::AscGraph &graph, const std::vector<af::AscNodePtr> &members) {
  if (members.empty()) {
    return false;
  }
  for (const af::AscNodePtr &member : members) {
    if (member == nullptr) {
      return false;
    }
    const auto post_reduce = ascgen_utils::indirect_load::GetPostReduceConsumer(member);
    softmax_pattern::MatchResult softmax_match;
    if ((post_reduce != nullptr && indirect_load_detail::IsShapePreservingTailAxisNorm(post_reduce)) ||
        HasSoftmaxDownstream(member) || softmax_pattern::FindDirectPostSoftmaxPattern(graph, member, softmax_match)) {
      GELOGI("[IndirectLoad] Skip gather group SK segmented redirect: Softmax found for member[%s].",
             member->GetNamePtr());
      return false;
    }
  }
  if (HasSharedInputProducer(members)) {
    GELOGI("[IndirectLoad] Skip gather group SK segmented redirect: members share input/index producers.");
    return false;
  }
  // 本次只支持共享链只含一个 Reduce 的组：复合 Norm（多个 Reduce）会切出更多段，不重定向。
  const size_t reduce_count = CountDownstreamReduces(members);
  if (reduce_count != 1UL) {
    GELOGI(
        "[IndirectLoad] Skip gather group SK segmented redirect: downstream closure holds %zu Reduce nodes, only a "
        "single shared Reduce is supported.",
        reduce_count);
    return false;
  }
  for (const af::AscNodePtr &member : members) {
    if (!UsesSkSegmentedSimtForm(graph, member)) {
      return false;
    }
  }
  return true;
}

af::Status BuildGroupSkSegmentedSimt(af::AscGraph &graph, const std::vector<af::AscNodePtr> &members,
                                     bool has_live_candidate, bool &redirect_fired, bool &is_legal) {
  redirect_fired = false;
  is_legal = false;
  if (!IsGroupSkSegmentedRedirectRequired(graph, members)) {
    return af::SUCCESS;
  }
  // 直接生产者视图快照：逐成员处理前还原（与组 SIMT 分支同款），保证每个成员从候选图拷贝时的视图出发。
  struct DirectProducerViewSnapshot {
    std::string name;
    std::vector<ascir::AxisId> sched_axis;
    std::vector<ascir::AxisId> axis;
    std::vector<af::Expression> repeats;
    std::vector<af::Expression> strides;
  };
  std::vector<DirectProducerViewSnapshot> producer_snapshots;
  std::set<std::string> recorded_producers;
  for (const af::AscNodePtr &member : members) {
    const size_t input_count = member->inputs().size();
    for (size_t input_idx = 0UL; input_idx < input_count; ++input_idx) {
      const af::AscNodePtr producer = ascgen_utils::indirect_load::GetInputProducer(member, input_idx);
      if (producer == nullptr || producer->outputs().empty() || producer->outputs()[0] == nullptr ||
          !recorded_producers.insert(producer->GetName()).second) {
        continue;
      }
      const auto &output_attr = producer->outputs()[0]->attr;
      producer_snapshots.push_back(
          {producer->GetName(), producer->attr.sched.axis, output_attr.axis, output_attr.repeats, output_attr.strides});
    }
  }
  const auto restore_direct_producers = [&producer_snapshots](const af::AscNodePtr &member) {
    const size_t input_count = member->inputs().size();
    for (size_t input_idx = 0UL; input_idx < input_count; ++input_idx) {
      const af::AscNodePtr producer = ascgen_utils::indirect_load::GetInputProducer(member, input_idx);
      if (producer == nullptr || producer->outputs().empty() || producer->outputs()[0] == nullptr) {
        continue;
      }
      for (const auto &snapshot : producer_snapshots) {
        if (snapshot.name != producer->GetName()) {
          continue;
        }
        producer->attr.sched.axis = snapshot.sched_axis;
        auto &output_attr = producer->outputs()[0]->attr;
        output_attr.axis = snapshot.axis;
        output_attr.repeats = snapshot.repeats;
        output_attr.strides = snapshot.strides;
        break;
      }
    }
  };
  for (size_t index = 0UL; index < members.size(); ++index) {
    restore_direct_producers(members[index]);
    bool member_legal = false;
    bool member_fired = false;
    // 触发掩码只含组路径允许的条件；整图角色清理只由首个成员执行。
    const af::Status member_status =
        ApplyGraphPass(graph, members[index], ascir::TemplateId::kIndirectLoadSK, member_legal, has_live_candidate,
                       member_fired, false, kGroupSkSegmentedRedirectTriggers, index == 0UL);
    redirect_fired = true;
    if (member_status != af::SUCCESS) {
      // 分段尝试是可选优化：成员处理中途出错只回退普通 SK 桥接，不让整图编译失败。
      GELOGW(
          "[IndirectLoad] Reject gather group SK segmented redirect for member[%s]: pass failed (status %d); fall "
          "back to the plain SK bridge.",
          members[index]->GetNamePtr(), static_cast<int32_t>(member_status));
      return af::SUCCESS;
    }
    if (!member_fired || !member_legal) {
      // 图已被部分改写，由调用方丢弃并回退普通 SK 桥接。
      GELOGW(
          "[IndirectLoad] Reject gather group SK segmented redirect for member[%s] (member redirected: %d, member "
          "legal: "
          "%d; the graph may be partially rewritten); "
          "fall back to the plain SK bridge.",
          members[index]->GetNamePtr(), member_fired ? 1 : 0, member_legal ? 1 : 0);
      return af::SUCCESS;
    }
  }
  if (!IsSkSegmentedStructureSound(graph, members)) {
    GELOGW(
        "[IndirectLoad] Reject gather group SK segmented redirect: unexpected segmented structure; fall back to the "
        "plain SK bridge.");
    return af::SUCCESS;
  }
  is_legal = true;
  return af::SUCCESS;
}

Status IndirectLoadScheduleCaseGenerator::GeneratorTask(ascir::HintGraph &optimize_graph,
                                                        std::vector<ScheduleTask> &tasks,
                                                        const OptimizerOptions &options) {
  bool need_update_axis = false;
  GE_ASSERT_SUCCESS(ScheduleGroupGraphPartitioner::NeedRefreshAxisSize(optimize_graph, need_update_axis));
  std::vector<ascir::ImplGraph> optimize_graphs;
  std::vector<std::string> score_funcs;
  GE_CHK_STATUS_RET(Generate(optimize_graph, optimize_graphs, score_funcs), "GenerateScheduleCases failed");
  if (optimize_graphs.empty() && !ascgen_utils::indirect_load::GetAllIndirectLoadNodes(optimize_graph).empty()) {
    // 本生成器独占含 IndirectLoad 的图（其余生成器按约定跳过）。模板候选全部被拒时
    // 不存在通用调度兜底——未标注模板的 IndirectLoad 没有通用调度与发射路径，落入
    // Recomputation 兜底会在调度期触发内部断言。此处显式失败，让上层按不支持处理。
    GELOGE(af::FAILED,
           "[IndirectLoad] Graph[%s] contains IndirectLoad but no template candidate was generated; the graph is "
           "not supported by autofuse. Input views:%s",
           optimize_graph.GetName().c_str(), FormatIndirectLoadInputViews(optimize_graph).c_str());
    return af::FAILED;
  }
  for (size_t i = 0UL; i < optimize_graphs.size(); ++i) {
    const auto &graph = optimize_graphs[i];
    // [护栏] 候选产出后校验 IL 输出 vectorized 轴有效（空，或均为视图内轴），违约在
    // 生成侧报清晰错误，避免调度期以无关断言隐蔽爆炸。
    GE_ASSERT_SUCCESS(ValidateIndirectLoadOutputVectorizedAxes(graph));
    ScheduleTask task{graph, {}, score_funcs[i]};
    task.has_load_store_conversion = HasLoadStoreConversion();
    // 多 gather 候选图包含组内全部 IndirectLoad（组 SIMD/SIMT 与混模板候选经归并树连通
    // 落在同一 grouped graph；SK 桥接候选经 workspace 边界分段、各段恒单 IL）；取首个
    // 节点判定模板类型即可。
    const auto indirect_loads = ascgen_utils::indirect_load::GetAllIndirectLoadNodes(graph);
    const af::AscNodePtr indirect_load = indirect_loads.empty() ? nullptr : indirect_loads.front();
    // [SK分段SIMT] 重定向形态（template 已是 SIMT 但图含 output workspace 边界）与
    // SK 走同一分区/恢复路径（分区后子图需重新执行模板归一）。
    const bool is_sk_template =
        indirect_load != nullptr &&
        (ascir::GetTemplateIdOrDefault(*indirect_load) == ascir::TemplateId::kIndirectLoadSK ||
         (ascir::GetTemplateIdOrDefault(*indirect_load) == ascir::TemplateId::kIndirectLoadSimt &&
          ascir::IsSkSegmentedSimt(*indirect_load)));
    GE_CHK_STATUS_RET(PartitionTaskGraph(graph, indirect_load, is_sk_template, task.grouped_graphs),
                      "Failed to partition graph");
    GE_ASSERT_SUCCESS(RefreshTaskAxisSizes(task.grouped_graphs, need_update_axis, is_sk_template));
    GE_CHK_STATUS_RET(ReduceTaskGraphCount(task.grouped_graphs, options), "Failed to reduce graph count");
    GE_ASSERT_SUCCESS(FinalizeGroupedGraphLoweringMetadata(task.grouped_graphs));
    tasks.emplace_back(std::move(task));
  }
  return af::SUCCESS;
}

}  // namespace optimize
