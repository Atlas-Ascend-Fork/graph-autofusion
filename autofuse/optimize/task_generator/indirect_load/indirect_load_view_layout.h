/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_OPTIMIZE_TASK_GENERATOR_INDIRECT_LOAD_GRAPH_UTILS_EXT_H
#define AUTOFUSE_OPTIMIZE_TASK_GENERATOR_INDIRECT_LOAD_GRAPH_UTILS_EXT_H

#include "task_generator/indirect_load/indirect_load_types.h"

namespace optimize {
namespace indirect_load_detail {

// 窗口内是否存在 Broadcast（输入/索引路径布局分析）。
bool HasBroadcastInsideWindow(const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout, size_t axis_index);

// 广播视图/路径布局/轴视图等图工具扩展（第二批）（自 indirect_load_schedule_case_generator.cpp 纯搬迁，语义不变）。

bool IsInputDataSource(const af::AscNodePtr &node);

bool IsSimtTemplateRole(const ascgen_utils::indirect_load::TemplateRole role);

af::Status ClearSimtTemplateRoles(af::AscGraph &graph);

af::Status ClearNormalScheduleSimtRoles(af::AscGraph &graph, const NodeSet &normal_schedule_nodes,
                                        const NodeSet &exempt_nodes);

// A retained Transpose separates two physical coordinate systems. Do not overwrite its source GM view.
bool IsInputRegionBoundary(const af::AscNodePtr &node);

// 检查已选中的 Broadcast 路径是否可以安全折叠；不支持时只淘汰当前 candidate。
bool IsSupportedBroadcastPath(const NodePath &path, size_t broadcast_index, ascir::TemplateId template_id);

af::Status GetBroadcastPhysicalAttr(const af::AscNodePtr &broadcast, ascir::TemplateId template_id,
                                    af::AscTensorAttr &physical_attr);

af::Status InlineBroadcastPath(NodePath &path, int64_t path_broadcast_index, ascir::TemplateId template_id);

af::Status FoldBroadcastPath(InputViewPlan &plan, ascir::TemplateId template_id, bool &is_candidate_legal);

af::Status BuildBroadcastLogicalView(const af::AscTensorAttr &logical_attr, const af::AscTensorAttr &physical_attr,
                                     ascir::TemplateId template_id,
                                     ascgen_utils::indirect_load::LogicalTensorView &view);

af::Status ApplyPhysicalView(const NodePath &path, const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout);

bool NeedsAlignedUbWindow(const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout, size_t axis_index);

// gather 轴内侧（含轴维）存在尺寸大于 1 的零步长维：该维为视图内广播（如 gather 轴
// 广播源），staging 需逐行展开广播而非批量 DMA 块，多行窗口无法批量搬运；行维
// （axis_index 之前）的零步长不受限——staging 单份、模板按零步长重读（如
// row-invariant 索引;

af::Status AnnotateStridedUbPath(const NodePath &path);

af::Status ApplyIndirectLoadPathLayout(const NodePath &path,
                                       const ascgen_utils::indirect_load::IndirectLoadTensorLayout &layout,
                                       bool needs_alignment);

af::Status MergeAxesForTemplate(af::AscGraph &graph, const std::vector<af::AxisId> &axes, const std::string &name,
                                af::AxisId &merged_axis);

af::Status CreateFixedTileSplit(af::AscGraph &graph, af::AxisId axis_id, af::AxisId &outer_id, af::AxisId &inner_id,
                                int64_t group_size = 1L);

af::Status BuildAxisViewByBoundary(af::AscGraph &graph, const std::vector<af::AxisId> &axes, size_t boundary,
                                   af::AxisId &outer_axis, af::AxisId &inner_axis);

// IndirectLoad 输出视图沿全部轴行主序连续（stride[i] == repeats[i+1] * strides[i+1]，与调度期
// 张量合轴的连续性判定同口径）：只有连续视图才能合并到模板 outer 轴上。
bool IsOutputViewContinuous(const af::AscNodePtr &indirect_load);

// IndirectLoad 的 index 逻辑视图（TemplateLogicalView）为纯标量广播：沿输出各轴 stride 静态全 0
// （唯一元素广播到整个输出）。只有该形态下 SK 的逐元素 outer 枚举才与 index 边界 Load 无关（任意
// 位置加载同一元素、GM 偏移恒为 0），满足 IndirectLoadSk 对 index 的全量驻留寻址契约。
bool IsIndexScalarBroadcast(const af::AscNodePtr &indirect_load);

// SK 模板的 boundary：候选生成与分区后恢复共用，两处取值必须一致。
size_t GetSkTemplateBoundary(const af::AscNodePtr &indirect_load, size_t axis_index);

bool CanEmitSimtScalar(const af::AscNodePtr &node);

// [边界化判定] 求值器消费集中首个不可标量发射的节点（nullptr = 全部可发射）。
af::AscNodePtr FindUnemittableSimtEvaluatorNode(const af::AscGraph &graph, const NodeSet &evaluator_nodes);

// [边界化列分块] 把 IL 输出最内层连续轴拆成固定列块，并同步输出链/index 链/输入链
// 闭包的视图与 sched.axis；同时标记 column_tile_inner 供 lowering 使用列块内跨度。
af::Status SplitBoundaryFusionColumnTile(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                         const af::AscNodePtr &output_store,
                                         const std::vector<af::AscNodePtr> &index_region);

// [边界化列分块] 收集多分支数据汇点与链集合：以 IL 输出前向闭包内全部数据汇点
// （Store/Workspace/Output）为根收集 backward 并集并校验覆盖；chain 返回完整列分块同步
// 集合（Output/Workspace 汇点擦除，Store 保持原版拆轴语义），ub_resident 返回预算口径
// 的"脊"快照（不含 Output/Workspace），store_count 返回真·Store 计数（多分支门禁：
// ≥2 条 Store 输出链才进预算收缩，单链图保持原块宽）。任一校验不满足返回 false。
bool CollectBoundaryFusionChain(af::AscGraph &graph, const af::AscNodePtr &indirect_load,
                                const af::AscNodePtr &output_store, const std::vector<af::AscNodePtr> &index_region,
                                NodePath &sink_roots, NodeSet &chain, NodeSet &ub_resident, size_t &store_count);

// [多分支 UB 预算模型] 收集预算口径输入：dtype_bytes 取脊上 tensor dtype 的最大字节
// （取不到回退 4B）；tmp_orig_bytes 为链上每块 tmp 的图改写期固定值（非常量按 0 记）。
void CollectUbBudgetModel(const NodeSet &ub_resident, const NodeSet &chain, int64_t &dtype_bytes,
                          std::vector<int64_t> &tmp_orig_bytes);

// [P1-2 分母口径] 把 chain 里会物化驻留 UB 的 vectorized 侧链节点并入预算分母（脊之外）：
// gm_direct_excluded（IL 直接 producer，GM 直读不驻留）排除；输出视图带 vectorized_axis
// 的节点按 MTE2 物化驻留计入；非 vectorized 侧链不计。使预筛分母与静态 UB 过滤的模板
// 真实用量同口径。
void IncludeVectorizedSideTenants(const NodeSet &chain, const NodeSet &gm_direct_excluded, NodeSet &ub_resident);

// [多分支 UB 预算收缩] 按平台 UB 预算求收缩后的列块宽（分母 = 脊 + vectorized 侧链租
// 户，含 GM 直读排除与 tmp/dtype 口径）。返回收缩后的块宽；无解（预算容不下任何 ≥8
// 的整除因子）返回 0，由 caller 放弃列分块走 fail-safe 回退。
int64_t ShrinkTileByUbBudget(const NodeSet &chain, NodeSet &ub_resident, const af::AscNodePtr &indirect_load,
                             int64_t col_size, int64_t col_tile);

// [多分支 UB 预算求解] 在 usable 预算内求最大 8 对齐整除列块（需求 = 驻留集合逐份 ×
// dtype_bytes + 每块 tmp 占 max(固定值, w×4B)）；8 对齐死路时 step-1 降级；无解
// （预算容不下任何 ≥8 的整除因子）返回 0，由 caller 放弃列分块走回退。
int64_t SolveUbBudgetColumnTile(int64_t col_size, int64_t col_tile, int64_t usable, int64_t ub_tensors,
                                int64_t dtype_bytes, const std::vector<int64_t> &tmp_orig_bytes);

// [列分块应用] 按生效块宽建轴并应用到链上全部节点（拆列轴 / tmp 扩容 / 输入角色与
// tile 内跨度标记）。
af::Status ApplyBoundaryFusionColumnTile(af::AscGraph &graph, const NodeSet &chain, const af::AscNodePtr &indirect_load,
                                         const ascir::AxisId col_axis_id, int64_t applied_col_tile);

}  // namespace indirect_load_detail
}  // namespace optimize

#endif  // {guard}
