/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_GROUP_H
#define AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_GROUP_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "ascir.h"
#include "indirect_load_simt_metadata.h"

namespace ascgen_utils::indirect_load {
// [共享 side-input 外部 store] 调度侧 SIMT 区域折叠：输出链侧节点被 IL 前向闭包外直连
// Store 消费（融合 kernel 的另一路输出）且该 Store 消费者全部为 Output（kernel 输出汇聚
// 点）时，连同其生产链纳入区域。相交基 = terminal_stores 各生产链的求值器节点并集，随
// 折叠链扩张（真不动点）；纳入判定与 lowering 侧收链（CollectSimtSharedValueStoreBuilds）
// 共用公共谓词，两侧互为充要。生产链与基不相交的独立输出保持普通调度发射。
// region 为 in/out：既跳过已入区域的 Store（含 IL 输出各终态 Store），也把折叠的
// Store 与其生产链并入。
void FoldSimtSharedValueStores(const af::AscNodePtr &indirect_load, const af::AscNodePtr &index_root,
                               const std::vector<af::AscNodePtr> &terminal_stores,
                               std::unordered_set<const af::AscNode *> &region);

// 多 gather 水平融合（SIMT）：组成员标记。携带该标记的 IL 走组员版 SIMT lowering 计划——
// 计划仅含本路 index 链与 input 读取，输出为写 UB 局部目标（value tensor），共享归并/输出
// 链不进入 SIMT 计划（作为普通向量代码在全部 SIMT invocation 之后执行）。
af::Status SetSimtGroupMember(const af::AscNodePtr &node);
bool IsSimtGroupMember(const af::AscNodePtr &node);
// 单 gather 边界化融合标记（调度期两阶段判定决策，决策点总写以自愈陈旧值）：输出链含
// 不可标量发射算子（如 pow/fmod/remainder，无 V2 标量实现）时置位——SIMT 计划仅保留
// index 链（组员空链同构），IL 只执行 gather，value 逐 tile 写 UB 局部目标（value
// tensor），输出链作为普通 VF 代码在同一循环迭代内消费。消费方：GetTemplateBehavior
// 的行为复位（发现性/提升排除，与 post-Reduce 同一机制）、BuildSimtLoweringMetadata
// 的空链合成、codegen 的逐 tile 调用形态与 local target 分配跳过。
af::Status SetSimtBoundaryFusion(const af::AscNodePtr &node, bool enabled);
bool IsSimtBoundaryFusion(const af::AscNodePtr &node);
// [列分块] 边界化列分块的单次调用 inner 跨度（未标记或非法时返回 0）。
int64_t GetSimtColumnTileInner(const af::AscNodePtr &node);
// seq-V1 融合发射标记：组的 primary IL 携带该标记时，codegen 生成单个 fused invocation
// （IndirectLoadSimtFused，逐路串行 load + 寄存器归并）；非 primary 成员跳过发射。
af::Status SetSimtFusedPrimary(const af::AscNodePtr &node, const std::vector<std::string> &member_names);
bool IsSimtFusedPrimary(const af::AscNodePtr &node);
std::vector<std::string> GetSimtFusedMemberNames(const af::AscNodePtr &node);

// seq-V1 融合发射模式下非 primary 成员携带该标记（发射由 fused primary 统一处理，自身跳过）；
// L4（V2 多 evaluator）不设该标记——各成员走标准单 gather invocation。
af::Status SetSimtFusedMemberEmitted(const af::AscNodePtr &node);
bool IsSimtFusedMemberEmitted(const af::AscNodePtr &node);

// [归并链 DAG 宽度] 链求值任意瞬间一个线程必须同时持有的链内新产生临时数（forward
// 节点输出；不含成员 value 与 side 输入）。生命周期 = 算出至最后一个 forward 内消费者，
// 消费即释放；无 forward 消费者（终端 Store/Reduce/域外消费）活到链尾。位置序取图拓扑
// 序（保证哈希序不参与计算，宽度可复现）；同一位置先释放后生产（事件净和体现）。
// 语义示意与算例见设计文档「DAG 宽度 W 的计算」：链形恒为 1、成对树 N/2。
uint64_t ComputeMergeChainWidth(const af::AscGraph &graph, const std::vector<af::AscNodePtr> &forward_nodes,
                                const std::vector<af::AscNodePtr> &members);

// 六级降级阶梯（L2/L3）：fused primary 携带的归并信息。register_merge=true 时归并树在
// FusedEval 内按拓扑序折叠为标量表达式（寄存器归并，L2）；false 时各路 value 写各自 UB
// 局部目标、归并链由向量代码执行（UB 归并，L3），merge 字段不消费。max_thread_tier 为
// 资源压力模型推得的线程档上限（模型规格见设计文档「寄存器压力模型」）。
// 防漂移约定：节点名跨图副本稳定（唯一存储介质）；视图/分类/输出链 tensor id 由 codegen
// 在当前图上重建（见 BuildSimtMergeSideLoadMetadata 与「漂移防护」注释）。
struct SimtFusedMergeInfo {
  bool register_merge = false;
  uint32_t max_thread_tier = 2048U;
  // R_est 组件计数（位宽感知门控的输入；codegen 位宽漂移防护按 64 位基准重算档位用）。
  uint32_t member_count = 0U;
  uint32_t side_load_count = 0U;
  uint32_t chain_node_count = 0U;
  // [P1-2] policy TBuf 的 UB 预留上界（见 SimtFusedPolicyUbReserveBytes）：torch（inductor）
  // 路径的 tiling 在 UB 上限上扣减它（GE 路径不扣），codegen 发射侧断言实配不超过它。
  // 成员 lowering metadata 终态后由 UpdateSimtFusedPolicyUbReserve 写入；0 = 不做 fused 发射（不分配 TBuf）。
  uint32_t policy_ub_reserve_bytes = 0U;
  // [发射计划组件] 形态判定输入与单一真值源输出：l2_structural 为压力无关的结构性
  // L2 资格（终端/可发射性/side 约束）；forward_node_count 为归并链节点数（观测/
  // 日志）；forward_chain_width 为链 DAG 宽度（峰值模型 L2 瞬时项）；demand 为
  // 选定形态的寄存器需求、peak_model 记录生效模型（观测/对拍用，禁止消费方重算）。
  // 链发射者不由本结构决定：L3/L4 链无角色，VF/normal 由分区器自然裁决。
  bool l2_structural = false;
  uint32_t forward_node_count = 0U;
  uint32_t forward_chain_width = 0U;
  uint64_t demand = 0U;
  bool peak_model = true;
  std::vector<std::string> merge_node_names;   // 归并树闭包节点名（拓扑序，不含成员 IL 与 Store）
  std::vector<std::string> merge_store_names;  // Store 终端节点名（codegen 按名重解析输出链 tensor id）
  std::vector<std::string> side_load_names;    // side GM load 节点名（仅 L2 消费：evaluator 直读）
};
af::Status SetSimtFusedMergeInfo(const af::AscNodePtr &node, const SimtFusedMergeInfo &info);
SimtFusedMergeInfo GetSimtFusedMergeInfo(const af::AscNodePtr &node);
// [P1-2] fused 成员的策略布局（policy case / 偏移位宽 / rank / gather 轴）：fused 双发资格判定
// （codegen 同发射 u64/u32 两套 body）与 policy TBuf 的 UB 预留上界的共同输入。
struct SimtFusedMemberPolicy {
  SimtAddressPolicy policy = SimtAddressPolicy::kRecursive;
  SimtOffsetWidth offset_width = SimtOffsetWidth::kUint64;
  uint32_t rank = 0U;
  int64_t axis = -1L;
};
// [fused 组双发资格] 非全员 u32 偏移且全员 kEmbedding R2/A0。仅供 fused 组发射使用：
// GenerateSimt 用同一个判定驱动 FusedBody/FusedCtx 的变体定义与调用点，调度侧用它估
// policy UB 预留上界。与单 gather 的 SimtSupportsDualOffsetBody / DecideDualOffsetBody
// 是两套独立发射器各自的判据（后者多出 EmbeddingBag/边界化/prepass 等排除项），
// fused 组调用不经 GenerateSimtInvocation，二者无需同答案。
bool SimtFusedEmitsDualOffsetBody(const std::vector<SimtFusedMemberPolicy> &members);
// 逐 case 的 Policy/Params 布局字节数（runtime header 各 case 的字段和，不含 padding；生成侧
// static_assert 兜底公式漂移）。offset_size 为偏移体宽度（4/8）。
size_t SimtFusedPolicyBytes(SimtAddressPolicy policy_case, size_t rank, size_t offset_size);
size_t SimtFusedParamsBytes(SimtAddressPolicy policy_case, size_t rank, size_t offset_size);
// [P1-2] policy TBuf 的 UB 预留上界：内核实配 = Σ变体 Σ组 sizeof(Policy)，同组成员 Policy 类型
// 相同（组数 ≤ 成员数）；变体只有单宽度（全员 u32 → 4B，否则 8B）与双发（u64 + u32 两套）两种，
// 故上界 = Σ成员 bytes(主体宽度) + [双发] Σ成员 bytes(4B)。
uint32_t SimtFusedPolicyUbReserveBytes(const std::vector<SimtFusedMemberPolicy> &members);
// 按成员 lowering metadata（须已终态）落定 fused primary 的 policy UB 预留，写回其 merge_info。
af::Status UpdateSimtFusedPolicyUbReserve(const af::AscGraph &graph, const af::AscNodePtr &fused_primary);

// [组共享轴等价化] 多 gather 融合组成员输出视图中"同索引空间、仅 axis id 不同"的轴
// （Broadcast 副本轴、split 兄弟轴、前端重复建轴）归一到新建的组共享轴，消除
// sched_has_all_members 的覆盖误杀。判定规则（等价类）：
//   同视图位置 + 轴 size 符号相等 + 视图 repeats/strides 相等 + 被改写节点输出是新分配
//   buffer（IL 输出天然满足）。stride 不等（含 0 vs 1）或 size 不等 → 拒绝候选。
// 仅在 candidate_graph 副本上执行；不触碰 split/concat/Store 目标节点。

// 覆盖检查（从 schedule.cpp 的 sched_has_all_members 抽出，调度器与候选生成期共用）：
// 节点的 sched.axis 需包含 merged_axis.from 的全部成员轴，否则模板轴折叠不适用。
bool GroupAxesCoverable(af::AscGraph &graph, const af::AscNodePtr &node, ascir::AxisId merged_axis_id);

// 等价判定：两个成员输出视图在同一 dim 上的轴是否等价（可归一）。
bool AreAxesEquivalentInView(af::AscGraph &graph, const af::AscNodePtr &a, ascir::AxisId axis_a,
                             const af::AscNodePtr &b, ascir::AxisId axis_b);

// 主入口：逐 dim 分等价类，同类但 id 不同时新建组共享轴并替换；不等价时 is_legal=false。
// old_to_group（可选输出）：被替换的旧轴 id → 组共享轴 id 的映射，供调用方做前向闭包的
// 传递式归一化（链/Store/Reduce 视图同步迁移）。
af::Status NormalizeMemberAxes(af::AscGraph &graph, const std::vector<af::AscNodePtr> &members, bool &is_legal,
                               std::unordered_map<ascir::AxisId, ascir::AxisId> *old_to_group = nullptr);

// [传递式轴归一化] 把 NormalizeMemberAxes 的替换映射沿成员前向闭包（链/Store/Reduce）
// 传递到全部消费节点：闭包节点视图中的轴 ∈ 映射（或与成员轴同维等价——同 size/repeats/
// strides）→ 计划替换为组共享轴/成员轴；∈ 成员归一化后轴集合 → 保持；size=1 或该维
// stride=0 的广播轴 → 豁免；其余（真新维度）→ is_legal=false 拒绝候选。硬规则：只按
// 精确 id 命中（不按位置猜——Reduce 输出轴集合比输入少 R）；原子性（先算计划 + 全量
// 校验，再统一替换，失败不改图）；幂等（旧 id 全消后二跑 no-op）；vectorized_axis 必须
// 另行替换（TryApplyAxisReplace 只覆盖 sched.axis 与输出视图轴）。链节点进 tiling group
// 前必须完成本归一化——否则 GetLoopAxis 把旧 id 并进 y_group（GenTilingCase 枚举变大、
// MergeAxesGroup 可能失败、[k,R] 窗口出现两套）。
af::Status PropagateGroupAxes(af::AscGraph &graph, const std::vector<af::AscNodePtr> &members,
                              const std::unordered_map<ascir::AxisId, ascir::AxisId> &old_to_group, bool &is_legal);
}  // namespace ascgen_utils::indirect_load

#endif  // AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_GROUP_H
