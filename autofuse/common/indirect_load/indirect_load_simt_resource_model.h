/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_RESOURCE_MODEL_H
#define AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_RESOURCE_MODEL_H

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ascgen_utils::indirect_load {
enum class SimtAddressPolicy : int64_t {
  kStaticPowerOfTwo = 0,
  kStaticInner = 1,
  kStructuredMagic = 2,
  kEmbedding = 3,
  kRecursive = 4,
  kStrided = 5,
};

enum class SimtOffsetWidth : int64_t {
  kUint32,
  kUint64,
};

// [SIMT 融合寄存器压力模型] 位宽感知常数与档位映射（调度期 L4 门控/线程档封顶与
// codegen 位宽漂移防护共用）。64 位基准为既有保守值（行为不变）；全成员 uint32 时
// fused body 选 32 位 OffsetType（codegen 判定），改用 32 位细化常数（fused 成员
// 上限与线程档均放宽）。取值依据、推导与档位配额表见设计文档「寄存器压力模型」。
constexpr uint64_t kSimtFusedRegisterBase64 = 24U;
constexpr uint64_t kSimtFusedRegisterPerMember64 = 18U;
constexpr uint64_t kSimtFusedRegisterPerSideLoad64 = 5U;
constexpr uint64_t kSimtFusedRegisterPerChainNode = 3U;  // 混合宽度，两档共用
constexpr uint64_t kSimtFusedRegisterBase32 = 23U;
constexpr uint64_t kSimtFusedRegisterPerMember32 = 10U;
constexpr uint64_t kSimtFusedRegisterPerSideLoad32 = 4U;
// 最低档配额：超过即 fused 发射不可行（降级 L4/V2）。
constexpr uint64_t kSimtFusedMinTierQuota = 127U;

// [配额可行性·唯一判据] 带 5% 安全边际（防低估 spill；方向向上，禁止折算系数——见
// 设计文档标定策略）。调度期门控（PlanSimtEmission）与生成期预检
// （IsGroupSimtL4UbDoomed）必须共用本判据，禁止各自取整/位宽基准漂移——判据分裂会
// 产生"预检放行、计划拒绝"的错配窗口（候选生成后才在 tiling 期被淘汰）。
constexpr bool SimtFusedQuotaFeasible(const uint64_t demand) {
  return demand * 105U <= kSimtFusedMinTierQuota * 100U;
}

// 位宽感知寄存器需求：all_offset_uint32 用 32 位细化常数，否则 64 位基准。
inline uint64_t SimtFusedRegisterDemand(const bool all_offset_uint32, const uint64_t member_count,
                                        const uint64_t side_load_count, const uint64_t chain_node_count) {
  if (all_offset_uint32) {
    return kSimtFusedRegisterBase32 + kSimtFusedRegisterPerMember32 * member_count +
           kSimtFusedRegisterPerSideLoad32 * side_load_count + kSimtFusedRegisterPerChainNode * chain_node_count;
  }
  return kSimtFusedRegisterBase64 + kSimtFusedRegisterPerMember64 * member_count +
         kSimtFusedRegisterPerSideLoad64 * side_load_count + kSimtFusedRegisterPerChainNode * chain_node_count;
}

// [SIMT 融合峰值寄存器压力模型] 唯一决定源开关：默认 peak（按 liveness 峰值计，消除
// "每成员瞬态按 N 线性累加"的虚高）；sum 模型仅作现场应急回退与 CI 对拍（回退只切本
// 常量，决策流程不变）。禁止 gate 用 sum、tier 用 peak 之类的混用（详见设计文档
// 「寄存器压力模型」单一真值源一节）。
constexpr bool kUsePeakModel = true;

// 峰值模型常数（估计值，以 UT 锁相对关系、ST/性能用例反标绝对值）：
// - P_member×N：发射顺序产物（Eval 以 N 元组 OutputPack 整体返回，进链前 N 路全活），
//   其中仅 value 硬常驻，基址/policy 引用为循环不变量——3N 是上界非物理下界；
// - 瞬时项（单成员寻址 / 链内活跃临时）互斥取大：寻址峰值与链求值不同时达到。
constexpr uint64_t kSimtPeakBase64 = 24U;  // FusedCtx 局部体 + magic/shift + OutputPack 固定开销
constexpr uint64_t kSimtPeakBase32 = 23U;
constexpr uint64_t kSimtPeakPerMemberPersist = 3U;  // value + 成员基址/policy 引用
constexpr uint64_t kSimtPeakPerSideLoad = 2U;       // side GM 指针（循环不变量）
constexpr uint64_t kSimtPeakMemberAddr64 = 6U;      // 单成员 addr/idx/offset/索引表达式临时
constexpr uint64_t kSimtPeakMemberAddr32 = 5U;
constexpr uint64_t kSimtPeakPerChainNode = 3U;  // 链内每个活跃临时（2 入 1 出）

// L2（寄存器归并）峰值：常驻相加 + 瞬时取大。E_side 为 side 闭包节点数（就地求值、与
// 主干链临时重叠，相加），W_forward 为归并链 DAG 宽度（链内同时活跃临时数，不含成员
// value——已在 3N 常驻项内，重复计入会双重计算）。
inline uint64_t SimtPeakRegisterDemand(const bool all_offset_uint32, const uint64_t member_count,
                                       const uint64_t side_load_count, const uint64_t side_chain_count,
                                       const uint64_t forward_chain_width) {
  const uint64_t base = all_offset_uint32 ? kSimtPeakBase32 : kSimtPeakBase64;
  const uint64_t member_addr = all_offset_uint32 ? kSimtPeakMemberAddr32 : kSimtPeakMemberAddr64;
  const uint64_t transient = std::max(member_addr, kSimtPeakPerChainNode * (side_chain_count + forward_chain_width));
  return base + kSimtPeakPerMemberPersist * member_count + kSimtPeakPerSideLoad * side_load_count + transient;
}

// L3（UB 归并）峰值：evaluator 只算裸 load，side 与归并链由 VF/normal 消费，不计——
// 仅常驻项 + 单成员寻址瞬态。
inline uint64_t SimtPeakRegisterDemandL3(const bool all_offset_uint32, const uint64_t member_count) {
  const uint64_t base = all_offset_uint32 ? kSimtPeakBase32 : kSimtPeakBase64;
  const uint64_t member_addr = all_offset_uint32 ? kSimtPeakMemberAddr32 : kSimtPeakMemberAddr64;
  return base + kSimtPeakPerMemberPersist * member_count + member_addr;
}

// 线程档映射：需求可容纳的最高档。
inline uint32_t SimtFusedThreadTier(const uint64_t register_demand) {
  if (register_demand <= 16U) {
    return 2048U;
  }
  if (register_demand <= 32U) {
    return 1024U;
  }
  if (register_demand <= 64U) {
    return 512U;
  }
  return 256U;
}

// [SIMT 融合组 policy 读 volatile 阈值] 融合组的 policy 落 UB 后，编译器把元素循环内读取的
// policy 字段外提到循环外，逐成员常量以 spill 形式驻留每线程 SIMT 栈（预算 1152B，超限运行期
// errcode 354）。policy 指针声明为 volatile 可禁止外提，但每次迭代重读 UB，板级有性能代价；
// 故只在"不禁止就逼近预算"的形态上禁止。
// 成员按共享结构分三类：
//   D：独占坐标分组——index 互异（所在 index 共享组只有它自己），或 index 链含多个加载（index 由多张
//      表相加：策略里的 index 步长只是最终视图的，各成员的加载链并不相同，按互异计），或组里没有同层
//      成员的 structured / kRecursive 成员（按 kStrided 的 D 表计权，偏保守）；
//   S：只共享 index（index 共享组有别人，完全共享组只有它自己）；
//   F：完全共享（全部策略参数相同，共享整条地址解码，栈帧很小）。
// 六种地址策略的融合组全部走分层共享解码（嵌套发射），成员按所属的层分组归入上述三类；structured
// 三档与 kRecursive 没有 index 步长层（层2 组 = 层1 组），非孪生成员与同层成员共用坐标分解的按 S 计。
// 判定为线性预算（T 为各类单独出现时的阈值成员数）：
//   D / T_d + S / T_s + F / T_f + (G - 1) / T_d ≥ 1 即开 volatile，
// G 为 S 成员所在的 index 共享组数——每多一个组多一份 index 步长解码，按 1 个互异成员计。
// 阈值标定（离线 bisheng，分层形态、不带 volatile，int64 index、负索引开；T 取"栈帧到预算 90%"
// 的最小成员数"，两侧各有实测点或相邻两点线性插值），按策略分表：
//   D：只有 kStrided 有合法的 index 互异形态（取数轴在尾轴、每成员独立 index、表行距互异），rank 2–16 ×
//      1–30 路；其它策略的 D 成员（index 多表相加）按此表取；
//   S：kStrided（index 共享、表行距互异）rank 2–16、kEmbedding（全维表 + index 向量、表行数互异）
//      rank 2–16、kRecursive（宽表 + 逐元素 index、表行数互异）rank 2–9 各自标定；rank 10 以上的
//      kRecursive 融合组调度期无法生成，取 kStrided 同 rank 的值（帧更大，偏保守）；
//   structured 三档表行数互异 30 路内最大 432B，永不到阈值；
//   F：全孪生组 30 路实测 kStrided 304B–608B、kEmbedding 144B–504B、kRecursive 136B–344B。
// 表下标 = rank（16 表示 ≥16），单位：成员数。线程档 ≥1024 按 512 档取。256 档的表值是该档实测栈帧的临界
// 路数，对不足 12 路却落在 256 档的组（成对归并树、side load 把寄存器需求抬过档位）同样适用：同一形态在
// 256 档的栈帧比 512 档小，但高 rank 的组 8–11 路就过线（kStrided rank 12 的 8 路 1128B、rank 11 的 9 路插值
// 1096B、rank 10 的 10 路 1056B；kEmbedding rank 12 的 9 路 1144B）。
// 档内成员上限（512 档 11 路、256 档 30 路）够不着阈值的格子（512 档 rank 低的 D 与 S、256 档 rank 2 的 S）
// 不取"永不到阈值"：单独出现时判定不变（表值大于档内成员上限），但与其它类混合时这类成员照样占栈，按
// 外推值计——T = Nmax + ceil((预算 90% − f(Nmax)) / slope)，f 为不带 volatile 的实测栈帧，slope 取档内
// 最大两个成员数的帧差，与零基斜率 f(Nmax) / Nmax 的结果取小，并随 rank 不增。
constexpr uint64_t kSimtFusedVolatileNever = 64U;  // 超过融合组成员上限（30），表示单独出现不到阈值
constexpr size_t kSimtFusedVolatileRankSlots = 17UL;
struct SimtFusedVolatileTierThresholds {
  uint64_t tier_512;
  uint64_t tier_256;
};
constexpr SimtFusedVolatileTierThresholds kVolatileNeverTier = {kSimtFusedVolatileNever, kSimtFusedVolatileNever};
// D 类（index 互异）阈值。
constexpr SimtFusedVolatileTierThresholds kSimtFusedVolatileDistinct[kSimtFusedVolatileRankSlots] = {
    kVolatileNeverTier,  // rank 0
    kVolatileNeverTier,  // rank 1
    {18U, 22U},          // rank 2
    {13U, 18U},          // rank 3
    {12U, 15U},          // rank 4
    {10U, 10U},          // rank 5
    {8U, 8U},            // rank 6
    {7U, 7U},            // rank 7
    {6U, 6U},            // rank 8
    {5U, 5U},            // rank 9
    {5U, 5U},            // rank 10
    {4U, 4U},            // rank 11
    {4U, 4U},            // rank 12
    {3U, 3U},            // rank 13
    {3U, 3U},            // rank 14
    {2U, 2U},            // rank 15
    {2U, 2U}};           // rank 16 及以上
// S 类（index 共享、表互异）阈值，按成员策略分表。
constexpr SimtFusedVolatileTierThresholds kSimtFusedVolatileSharedStrided[kSimtFusedVolatileRankSlots] = {
    kVolatileNeverTier,  // rank 0
    kVolatileNeverTier,  // rank 1
    {19U, 36U},          // rank 2
    {19U, 28U},          // rank 3
    {17U, 23U},          // rank 4
    {15U, 21U},          // rank 5
    {14U, 18U},          // rank 6
    {12U, 16U},          // rank 7
    {10U, 13U},          // rank 8
    {9U, 12U},           // rank 9
    {7U, 10U},           // rank 10
    {6U, 9U},            // rank 11
    {5U, 8U},            // rank 12
    {5U, 5U},            // rank 13
    {4U, 4U},            // rank 14
    {3U, 3U},            // rank 15
    {3U, 3U}};           // rank 16 及以上
constexpr SimtFusedVolatileTierThresholds kSimtFusedVolatileSharedEmbedding[kSimtFusedVolatileRankSlots] = {
    kVolatileNeverTier,  // rank 0
    kVolatileNeverTier,  // rank 1
    {26U, 38U},          // rank 2
    {20U, 29U},          // rank 3
    {18U, 24U},          // rank 4
    {16U, 21U},          // rank 5
    {14U, 19U},          // rank 6
    {12U, 16U},          // rank 7
    {11U, 14U},          // rank 8
    {9U, 12U},           // rank 9
    {8U, 11U},           // rank 10
    {7U, 10U},           // rank 11
    {6U, 9U},            // rank 12
    {5U, 7U},            // rank 13
    {5U, 7U},            // rank 14
    {4U, 6U},            // rank 15
    {4U, 5U}};           // rank 16 及以上
constexpr SimtFusedVolatileTierThresholds kSimtFusedVolatileSharedRecursive[kSimtFusedVolatileRankSlots] = {
    kVolatileNeverTier,  // rank 0
    kVolatileNeverTier,  // rank 1
    {29U, 38U},          // rank 2
    {21U, 29U},          // rank 3
    {18U, 24U},          // rank 4
    {16U, 22U},          // rank 5
    {14U, 19U},          // rank 6
    {13U, 16U},          // rank 7
    {12U, 14U},          // rank 8
    {10U, 12U},          // rank 9
    {7U, 10U},           // rank 10
    {6U, 9U},            // rank 11
    {5U, 8U},            // rank 12
    {5U, 5U},            // rank 13
    {4U, 4U},            // rank 14
    {3U, 3U},            // rank 15
    {3U, 3U}};           // rank 16 及以上
constexpr uint64_t kSimtFusedVolatileFullShared = 40U;

constexpr size_t SimtFusedVolatileRankSlot(const size_t rank) {
  return rank < kSimtFusedVolatileRankSlots ? rank : kSimtFusedVolatileRankSlots - 1UL;
}

constexpr uint64_t SimtFusedVolatilePick(const SimtFusedVolatileTierThresholds &thresholds,
                                         const uint32_t thread_tier) {
  return thread_tier >= 512U ? thresholds.tier_512 : thresholds.tier_256;
}

// D 类阈值：按 rank 与线程档查表。
constexpr uint64_t SimtFusedVolatileDistinctThreshold(const size_t rank, const uint32_t thread_tier) {
  return SimtFusedVolatilePick(kSimtFusedVolatileDistinct[SimtFusedVolatileRankSlot(rank)], thread_tier);
}

// S 类阈值：按成员自己的策略、rank 与线程档查表；structured 三档永不到阈值。
constexpr uint64_t SimtFusedVolatileIndexSharedThreshold(const SimtAddressPolicy policy, const size_t rank,
                                                         const uint32_t thread_tier) {
  const size_t slot = SimtFusedVolatileRankSlot(rank);
  if (policy == SimtAddressPolicy::kStrided) {
    return SimtFusedVolatilePick(kSimtFusedVolatileSharedStrided[slot], thread_tier);
  }
  if (policy == SimtAddressPolicy::kEmbedding) {
    return SimtFusedVolatilePick(kSimtFusedVolatileSharedEmbedding[slot], thread_tier);
  }
  if (policy == SimtAddressPolicy::kRecursive) {
    return SimtFusedVolatilePick(kSimtFusedVolatileSharedRecursive[slot], thread_tier);
  }
  return kSimtFusedVolatileNever;
}

// 形态输入（codegen 由分层共享分组结果统计；见 CountSimtFusedVolatileShape）。
struct SimtFusedVolatileShape {
  size_t rank_max = 0U;                                   // 成员最大 rank
  size_t index_distinct = 0U;                             // D
  size_t index_shared = 0U;                               // S
  size_t index_shared_groups = 0U;                        // G（S 成员所在的 index 共享组数）
  size_t full_shared = 0U;                                // F
  uint32_t thread_tier = 256U;                            // 调度线程档（≥1024 按 512 档取，偏保守）
  uint64_t distinct_threshold = kSimtFusedVolatileNever;  // T_d：D 成员阈值的最小值（无 D 成员时取 rank_max 处的值）
  uint64_t index_shared_threshold = kSimtFusedVolatileNever;  // T_s：S 成员各自策略阈值的最小值
};

// 判定为线性预算：D / T_d + S / T_s + F / T_f + (G - 1) / T_d ≥ 1 即开 volatile。
// T_d、T_s 取本组成员里最早到阈值的那个（同类多策略取最小），G 为 S 成员所在的 index 共享组数——
// 每多一个组多一份 index 步长解码，按 1 个互异成员计。
constexpr bool SimtFusedNeedVolatilePolicy(const SimtFusedVolatileShape &shape) {
  const uint64_t budget = kSimtFusedVolatileFullShared;
  const uint64_t groups_extra = shape.index_shared > 0UL ? shape.index_shared_groups - 1UL : 0UL;
  const uint64_t distinct = shape.index_distinct + groups_extra;
  const uint64_t used =
      (distinct * shape.index_shared_threshold + shape.index_shared * shape.distinct_threshold) * budget +
      shape.full_shared * shape.distinct_threshold * shape.index_shared_threshold;
  return used >= shape.distinct_threshold * shape.index_shared_threshold * budget;
}
}  // namespace ascgen_utils::indirect_load

#endif  // AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_RESOURCE_MODEL_H
