/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __INDIRECT_LOAD_UTILS_H__
#define __INDIRECT_LOAD_UTILS_H__

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "ascir.h"
#include "ascir_ops_utils.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace ascgen_utils::indirect_load {
constexpr size_t kInputTensorIndex = 0UL;
constexpr size_t kIndexTensorIndex = 1UL;
constexpr char kTemplateLogicalViewAttr[] = "af.internal.indirect_load.logical_view";
constexpr char kAccessInfoAttr[] = "af.internal.indirect_load.access_info";
constexpr char kLoweringMetadataAttr[] = "af.internal.indirect_load.lowering_metadata";
constexpr char kNegativeIndexSupportAttr[] = "negative_index_support";
constexpr char kNeedCheckBoundAttr[] = "need_check_bound";

enum class TemplateRole : int64_t {
  kNone,
  kSimdInputPre,
  kSimdInputPreStridedUbPath,
  kSimdIndexPre,
  kSimtInputBoundary,
  kSimtDirectGmBoundary,
  kSimtInlineTransform,
  kSimtFanoutBranch,
  kSimtOp,
  kSkInputBoundary,
  kStridedUbPath,
};

enum class Implementation : int64_t {
  // The default SIMD implementation uses MicroAPI.
  kDefault,
  kGatherApi,
  // [embedding-bag 规约直出] Rank3 embedding-bag（gather axis=0、index 沿 payload 维
  // 广播、表行内列 dense）+ 尾轴单 Sum 的 post-Reduce 专用实现：IL 行槽制写 RA 布局
  // UB（每槽一行、行内 32 lane 并行读表，coalesced），reduce 段按 RA 分组规约。
  kEmbeddingBagReduce,
};

struct TemplateBehavior {
  bool excludes_tiling_group = false;
  bool skips_main_schedule_tiling = false;
  bool skips_api_emit = false;
  bool uses_direct_gm_pipeline = false;
  bool skips_ub_lifecycle = false;
  bool skips_input_lifecycle = false;
  bool preserves_vectorized_axis = false;
};

struct TemplateAxes {
  af::AxisId outer_axis = af::kIdNone;
  af::AxisId inner_axis = af::kIdNone;
  af::AxisId input_inner_axis = af::kIdNone;
  af::AxisId index_inner_axis = af::kIdNone;
  af::AxisId tile_outer_axis = af::kIdNone;
  af::AxisId tile_inner_axis = af::kIdNone;
  std::vector<af::AxisId> vectorized_axes;
  bool synthetic_outer = false;
  // Tile-outer units of a runtime-sized single-axis SIMT region count this many elements each
  // (the tile inner stays one element). 0 when the tile axes count elements.
  int64_t tile_group_elements = 0;
};

struct LogicalTensorView {
  std::vector<af::AxisId> axis_ids;
  std::vector<af::Expression> sizes;
  std::vector<af::Expression> strides;
};

// [动态视图判据] size 或 stride 任一含非常量表达式。Inductor 动态图里存在 size 全为常量、仅 stride
// 含符号的视图（切片源张量的行距等于动态维），其非重叠性同样只能留到运行期判定。布局分类
// （TryClassifyDynamicShapeLayout）与视图写回（ApplyIndirectLoadPathLayout）必须共用本判据，避免
// “分类走动态分支判 kStrided、写回按静态处理”的分裂。
bool IsSymbolicExpr(const af::Expression &expr);
bool HasSymbolicExtent(const LogicalTensorView &view);

enum class IndirectLoadLayoutKind : int64_t {
  kDense = 0,
  kZeroStrideCompact = 1,
  kStrided = 2,
  kUnsupported = 3,
};

enum class IndirectLoadStoreKind : int64_t {
  kDense = 0,
  kSliceStrided = 1,
  kUnsupported = 2,
};

struct IndirectLoadTensorLayout : LogicalTensorView {
  IndirectLoadLayoutKind kind = IndirectLoadLayoutKind::kUnsupported;
  std::vector<af::Expression> physical_repeats;
};

// 判定向量化视图是否可能带行间物理 padding：物理跨度（Σ(size-1)*stride+1）无法静态证明
// 等于逻辑元素积（Πsize）即视为存在。通用对齐把尾轴 pad 到对齐块时跨度含取整结构，动态
// shape 下通常不可证明相等；变位宽生产者（如 cast）的输出缓冲同样会被 pad。保守误判只会
// 把 SIMD 降级到布局参数完备的 strided facade 或改按物理步长寻址，漏判则使 dense 消费者按
// 紧凑布局读写带 padding 的缓冲产生越界。视图信息缺失、视图轴不在张量轴列表或仅单轴
// （无行间 padding 可言）时不判，维持既有行为。
template <typename AxisIdRange, typename SizeRange, typename StrideRange>
inline bool MayHaveVectorizedPadding(const AxisIdRange &axis, const SizeRange &sizes,
                                     const AxisIdRange &vectorized_axis, const StrideRange &vectorized_strides) {
  if (axis.size() != sizes.size() || vectorized_axis.size() != vectorized_strides.size() ||
      vectorized_axis.size() <= 1UL) {
    return false;
  }
  af::Expression span = af::sym::kSymbolOne;
  af::Expression product = af::sym::kSymbolOne;
  for (size_t dim = 0UL; dim < vectorized_axis.size(); ++dim) {
    const auto axis_it = std::find(axis.begin(), axis.end(), vectorized_axis[dim]);
    if (axis_it == axis.end()) {
      return false;
    }
    const size_t axis_pos = static_cast<size_t>(std::distance(axis.begin(), axis_it));
    const auto &stride = vectorized_strides[dim];
    if (af::SymbolicUtils::StaticCheckEq(stride, af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    span = span + (sizes[axis_pos] - af::sym::kSymbolOne) * stride;
    product = product * sizes[axis_pos];
  }
  return af::SymbolicUtils::StaticCheckEq(span, product) != af::TriBool::kTrue;
}

// 调度期预测：通用对齐发生在调度之后，FinalizeLoweringMetadata 序列化时
// vectorized_strides 仍为图原生稠密视图（pre-check 漏判 out_padded[0]），而codegen期
// 尾轴已被对齐 pad->dense facade 强制降级 strided。本函数按 dtype 对齐
// 32B 块有余“静态预测对齐后的padded视图，供调度评分提前感知降级（与lowring/codegen
// 两期检查同向保守）。动态shape或尾轴宽度为1，维持既有评分。
bool PredictSimdAlignmentPadding(const af::AscNodePtr &node);

struct TemplateLogicalView {
  IndirectLoadTensorLayout input;
  IndirectLoadTensorLayout index;
  LogicalTensorView output;
  // SK 窗口复用语义：单次 API 调用驻留的 outer 行数（固定 tile 尺寸，即 tile_inner 尺寸，
  // 不含每核串行循环次数）。仅当全量驻留 tmp 估算超出平台 UB 或 shape 动态不可判定时记录
  // （避免 SK 被 StaticUbTemplateFilter 误淘汰）。注意 Expression 默认构造为合法的空名符号，
  // IsValid 恒真，不能作为"未设置"哨兵；未设置判定以 window_iter_axes 为空为准（填充时两者
  // 原子设置），此时消费方按全量 outer 积兜底，与历史行为逐字节等价。
  af::Expression window_outer_count;
  // SK 窗口迭代轴（tile_outer 轴 ID），同时是窗口语义的"已设置"哨兵。窗口循环串行复用同一块
  // tmp，静态估算需跳过该轴及其派生的 block 切分轴（外/内均只承载循环计数）；为空表示无窗口
  // 复用语义。
  std::vector<af::AxisId> window_iter_axes;
};

struct IndirectLoadAccessInfo {
  enum class Kind : int64_t { kGeneric, kEmbeddingLike };

  Kind kind = Kind::kGeneric;
  int64_t axis = -1L;
  af::Expression input_slice_bytes;
  af::Expression index_varying_extent;
  // 尾轴（axis == rank-1）gather 的整行窗口口径：该形态下 gather 轴后无 payload 后缀，
  // input_slice_bytes 退化为 dtype 字节，而 SIMD dense facade 的实际 staging 单位是
  // 外层坐标固定时 gather 轴方向的整行窗口（sizes[axis]*strides[axis]*dtype）。
  // has_tail_window 是"已填充"哨兵（Expression 默认构造 IsValid 恒真，不能作哨兵，
  // 见 window_outer_count 注释）；非尾轴或窗口 stride 不可证为正时为 false，消费方
  // 按 input_slice_bytes 口径处理，行为不变。
  bool has_tail_window = false;
  af::Expression window_bytes;         // 单窗口 staging 字节
  af::Expression window_lookup_count;  // 单窗口 lookup 次数（index 沿 axis 零 stride 时为 0）
  bool can_use_simt_structured = false;
  // SIMD uses a contiguous payload suffix and a zero-stride index suffix.
  // This is stricter than the generalized SIMT structured-layout condition.
  bool can_use_simd_embedding = false;
  // [SK窗口可行性] index 源头是否物理收敛（沿生产链回溯到 Load，其原始视图在
  // gather 轴 payload 维上零贡献/退化）。源头收敛时 gather 的引用按行/列成组，
  // SK 行窗口只需装载被引用分片；源头不收敛（逐元素独立引用，如
  // index=[13,10,20000] 全轴 stride 非零）时 SK 窗口必须覆盖 axis 维全部，
  // 退化为全量。kind 为 generic 但源头收敛的形态（如尾轴 gather 无 payload
  // 后缀）不受 kind 标签影响。
  bool index_source_converged = false;
};

enum class SimdFallback : int64_t {
  kRegisterGather = 0,
  kGatherApi = 1,
  kStrided = 2,
};

struct SimdLoweringMetadata {
  SimdFallback fallback = SimdFallback::kRegisterGather;
  bool try_embedding = false;
};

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

// [归并链 DAG 宽度] 链求值任意瞬间一个线程必须同时持有的链内新产生临时数（forward
// 节点输出；不含成员 value 与 side 输入）。生命周期 = 算出至最后一个 forward 内消费者，
// 消费即释放；无 forward 消费者（终端 Store/Reduce/域外消费）活到链尾。位置序取图拓扑
// 序（保证哈希序不参与计算，宽度可复现）；同一位置先释放后生产（事件净和体现）。
// 语义示意与算例见设计文档「DAG 宽度 W 的计算」：链形恒为 1、成对树 N/2。
uint64_t ComputeMergeChainWidth(const af::AscGraph &graph, const std::vector<af::AscNodePtr> &forward_nodes,
                                const std::vector<af::AscNodePtr> &members);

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

enum class SimtLoadAddressSource : int64_t {
  kZeroOffset,
  kOutputOffset,
  kIndexOffset,
};

struct SimtPolicyMetadata {
  SimtAddressPolicy policy = SimtAddressPolicy::kRecursive;
  SimtOffsetWidth offset_width = SimtOffsetWidth::kUint64;
  uint64_t inner_span = 0U;
  uint64_t output_axis_span = 0U;
  uint64_t input_axis_stride = 0U;
  uint64_t input_axis_span = 0U;
  uint64_t input_stride_mask = 0U;
  uint64_t index_stride_mask = 0U;
  std::vector<af::Expression> runtime_params;
};

struct SimtGmTensorMetadata {
  ascir::TensorId value_tensor_id = af::kIdNone;
  ascir::TensorId gm_tensor_id = af::kIdNone;
  af::DataType dtype = af::DT_UNDEFINED;
  bool is_scalar = false;
};

struct SimtLoadMetadata {
  std::string node_name;
  SimtLoadAddressSource address_source = SimtLoadAddressSource::kOutputOffset;
  bool use_logical_offset = false;
  LogicalTensorView physical_view;
  // [行级广播 side-input] 尾轴 stride==0 且 size==1 的广播 side-input（每行读一个
  // 标量，如生产 gather+softmax 图的 load3 [8,2048,1]/strides=[2048,1,0]）：调度期
  // SIMT 边界的轴 split/merge 会把其视图改写为 rank 不匹配且尾段尺寸符号化的形态，
  // codegen 的兜底（稠密尾段取模）要求编译期常量而失效。此处保留改写前的原始
  // 视图，兜底时按原始语义重建坐标（行号定位，与 split 无关）。
  LogicalTensorView original_view;
  bool is_row_broadcast = false;
};

struct SimtOutputChainMetadata {
  std::vector<std::string> node_names;
  ascir::TensorId result_tensor_id = af::kIdNone;
  ascir::TensorId target_tensor_id = af::kIdNone;
  af::DataType dtype = af::DT_UNDEFINED;
  bool local_target = false;
  std::vector<af::Expression> target_sizes;
  std::vector<af::Expression> target_strides;
  af::Expression target_offset{af::ops::Zero};
};

struct SimtLoweringMetadata {
  bool has_post_reduce = false;
  std::vector<std::string> index_node_names;
  std::vector<std::string> output_node_names;
  std::vector<SimtLoadMetadata> index_loads;
  std::vector<SimtLoadMetadata> output_loads;
  std::vector<SimtOutputChainMetadata> output_chains;
  std::vector<SimtGmTensorMetadata> gm_tensors;
  SimtPolicyMetadata policy;
  ascir::TensorId index_result_tensor_id = af::kIdNone;
  ascir::TensorId value_tensor_id = af::kIdNone;
  ascir::TensorId output_result_tensor_id = af::kIdNone;
  af::DataType index_dtype = af::DT_UNDEFINED;
  af::DataType output_dtype = af::DT_UNDEFINED;
};

// [SIMT index 闭包预计算] SIMT body 的 Index() 逐元素求值 index 链（含软件展开的
// Ln，~25 条标量指令/元素）是 gather 形态向量管线的主要开销。当 index 链是输出
// 坐标的纯函数（无 GM Load）且值域可静态证明 fp32 精确时，可按 tile 向量化预计算
// 为 UB int32 索引表，body 的 Index() 退化为一次表读。表复用 value tensor 的存储
// （int32 视图，值 dtype ≥4B 时同宽），scratch 走 tmp buffer 协议（CalcTmpBufSize
// → b0_<id>，与 SIMD offsets buffer 同机制）。本计划由调度期（tmp 尺寸规划）与
// codegen 期（发射）共用，保证两处判定位点一致。
enum class SimtIndexPrepassNodeKind : uint8_t {
  kLeafArangeInnerRamp,    // 尾轴坐标：tile 内 ramp（每行复用 [0, inner)）
  kLeafArangeRowConstant,  // 外轴坐标：行内常量（按行 Duplicate）
  kLeafScalar,             // 编译期常量（*s 变体标量或 Duplicate 物化）
  kOpBinary,               // Add/Sub/Mul/Min/Max（含标量操作数）
  kOpUnary,                // Abs/Ln
  kOpCompare,              // Gt/Ge/Lt/Le/Eq/Ne → uint8 mask
  kOpWhere,                // Select(mask, a, b)（标量分支 Duplicate 物化）
  kCastNoop,               // 值域已证 fp32 精确：int↔float 同域透传
  kCastTruncToInt,         // float→int 截断：经 int32 槽往返两段 Cast 还原截断语义
  kPassthrough             // Store/Transpose：值透传
};

// 预计算节点的操作数描述：链内节点引用（下标）或标量字面量。
struct SimtIndexPrepassOperand {
  bool is_node = false;
  size_t node_index = 0UL;   // is_node 时：plan.nodes 下标
  std::string scalar_value;  // 标量字面量（已按值 dtype 格式化）
};

// Arange 叶的坐标参数（发射期还原坐标表达式用）。
struct SimtIndexPrepassArangeInfo {
  af::Expression view_stride;  // 逻辑输出视图上该轴的 stride
  af::Expression view_size;    // 逻辑输出视图上该轴的 size
  af::Expression base;         // Arange base 属性
  af::Expression step;         // Arange step 属性
};

struct SimtIndexPrepassNodePlan {
  SimtIndexPrepassNodeKind kind = SimtIndexPrepassNodeKind::kPassthrough;
  size_t op_code = 0UL;  // kOpBinary/kOpUnary/kOpCompare/kOpWhere 的算子分发码
  std::vector<SimtIndexPrepassOperand> operands;
  size_t slot = 0UL;  // 输出所在 4B 槽位（kOpCompare 为 mask 槽位）
  // 节点内获取即释放的临时槽：kLeafArangeInnerRamp 的 int32 ramp、kCastTruncToInt
  // 的 int32 往返、kOpWhere 的标量分支物化（Duplicate），均计入峰值。
  std::vector<size_t> temp_slots;
  SimtIndexPrepassArangeInfo arange;
};

struct SimtIndexPrepassPlan {
  bool eligible = false;
  size_t four_byte_slot_count = 0UL;            // fp32/int32 scratch 槽数峰值（含临时槽）
  size_t mask_slot_count = 0UL;                 // uint8 比较 mask 槽数
  af::Expression inner_size;                    // 逻辑输出尾轴尺寸（scratch 尺寸表达式用）
  size_t result_slot = 0UL;                     // 链结果（透传解析后）所在 4B 槽位
  std::vector<SimtIndexPrepassNodePlan> nodes;  // 拓扑序，与链节点一一对应
};

// 判定 SIMT index 链可否向量化预计算并给出发射计划。纯图结构推导（不依赖调度
// 状态）：从 IL 节点 index 输入反向收集闭包，逐节点校验算子集、Arange 叶形状
// （尾轴 ramp / 行常量）、值域区间（fp32 精确性）与 scratch 槽位需求。任一条件
// 不满足时 eligible=false，调用方回退既有逐元素路径。
af::Status BuildSimtIndexPrepassPlan(const af::AscNode &indirect_load, SimtIndexPrepassPlan &plan);

// [SIMT index 闭包预计算] 调度期 stash 的 tmp 需求：CalcTmpBufSize 所在的 impl 注册
// 库不能回调本库符号，scratch 字节数经节点 ext attr 传递；读写均为头文件内联
// （两库各自弱符号，与既有内联工具同模式）。
struct SimtIndexPrepassTmpDemand {
  bool eligible = false;
  af::Expression tmp_bytes;  // Align 后的 scratch 字节数
};
constexpr char kSimtPrepassTmpDemandAttr[] = "af.internal.indirect_load.simt_prepass_tmp_demand";

// 预计算 scratch 字节数：4B 槽与 uint8 mask 槽共用槽宽 Align(inner*4,32)（mask 槽
// 按 4B 槽宽对齐覆盖），总量 32B 对齐。调度期 stash 与 codegen 期漂移复验共用此式。
inline af::Expression CalcSimtIndexPrepassTmpBytes(const SimtIndexPrepassPlan &plan) {
  const af::Expression slot_bytes = af::sym::Align(plan.inner_size * af::Symbol(4U), 32U);
  return af::sym::Align(af::Symbol(plan.four_byte_slot_count + plan.mask_slot_count) * slot_bytes, 32U);
}

inline af::Status SetSimtIndexPrepassTmpDemand(const af::AscNodePtr &node, const SimtIndexPrepassPlan &plan) {
  const auto op_desc = node == nullptr ? nullptr : node->GetOpDesc();
  if (op_desc == nullptr || !plan.eligible) {
    return af::SUCCESS;
  }
  const SimtIndexPrepassTmpDemand demand{true, CalcSimtIndexPrepassTmpBytes(plan)};
  GE_ASSERT_TRUE(op_desc->SetExtAttr(kSimtPrepassTmpDemandAttr, demand),
                 "Set IndirectLoad SIMT prepass tmp demand failed, node = %s", node->GetNamePtr());
  return af::SUCCESS;
}

inline SimtIndexPrepassTmpDemand GetSimtIndexPrepassTmpDemand(const af::AscNode &node) {
  const auto op_desc = node.GetOpDesc();
  if (op_desc == nullptr) {
    return SimtIndexPrepassTmpDemand{};
  }
  return op_desc->TryGetExtAttr(kSimtPrepassTmpDemandAttr, SimtIndexPrepassTmpDemand{});
}

// [漂移防护] codegen 期重建 plan 后的 scratch 需求复验：预留尺寸以调度期 stash 的
// tmp_bytes 为准，两份图副本之间图可能被改写，重建链需要更多槽位时越界写会穿透
// 同 b0 的其他 tmp 用户——超出预留（含不可判定）一律回退逐元素路径。
inline bool SimtIndexPrepassPlanFitsTmpDemand(const SimtIndexPrepassPlan &plan,
                                              const SimtIndexPrepassTmpDemand &demand) {
  if (!plan.eligible || !demand.eligible) {
    return false;
  }
  return af::SymbolicUtils::StaticCheckLe(CalcSimtIndexPrepassTmpBytes(plan), demand.tmp_bytes) == af::TriBool::kTrue;
}

struct IndirectLoadLoweringMetadata {
  uint32_t version = 1U;
  int64_t axis = -1L;
  af::AxisId outer_axis = af::kIdNone;
  TemplateLogicalView logical_view;
  IndirectLoadAccessInfo access_info;
  SimdLoweringMetadata simd;
  SimtLoweringMetadata simt;
};

// SIMD 模板仅 strided 降级时消费 API 级 offsets tmp，dense 形态走寄存器寻址。
// 供 CalcTmpBufSize 决定是否分配；信息缺失保守保留（漏判踩断言，误判白分配）。
inline bool SimdOffsetsTmpRequired(const af::AscNode &node) {
  const auto op_desc = node.GetOpDesc();
  if (op_desc == nullptr) {
    return true;
  }
  auto node_inputs = node.inputs;
  if (static_cast<size_t>(node_inputs.Size()) <= kIndexTensorIndex) {
    return true;
  }
  auto node_outputs = node.outputs;
  if (node_outputs().empty()) {
    return true;
  }
  // metadata 缺失/非法：两期结论可能漂移，保守保留。
  const auto metadata = op_desc->TryGetExtAttr(kLoweringMetadataAttr, IndirectLoadLoweringMetadata{});
  if (metadata.version != 1U || metadata.axis < 0L || metadata.outer_axis == af::kIdNone ||
      metadata.simd.fallback == SimdFallback::kStrided) {
    return true;
  }
  // 防御 metadata 过期：当前视图非 dense 即保留。
  const auto logical_view = op_desc->TryGetExtAttr(kTemplateLogicalViewAttr, TemplateLogicalView{});
  if (logical_view.input.kind != IndirectLoadLayoutKind::kDense ||
      logical_view.index.kind != IndirectLoadLayoutKind::kDense) {
    return true;
  }
  // 与 GenerateSimd 兜底降级同判据：输出与索引两视图都判。
  const auto &output_attr = node_outputs[0].attr;
  if (MayHaveVectorizedPadding(output_attr.axis, output_attr.repeats, output_attr.vectorized_axis,
                               output_attr.vectorized_strides)) {
    return true;
  }
  const auto &index_attr = node_inputs[kIndexTensorIndex].attr;
  return MayHaveVectorizedPadding(index_attr.axis, index_attr.repeats, index_attr.vectorized_axis,
                                  index_attr.vectorized_strides);
}

TemplateBehavior GetTemplateBehavior(const af::AscNodePtr &node);
TemplateRole GetTemplateRole(const af::AscNodePtr &node);
af::AscNodePtr GetPostReduceConsumer(const af::AscNodePtr &node);
af::AscNodePtr GetPostReduceInputProducer(const af::AscNodePtr &node);
// Returns the SIMT/normal materialization boundary, which may precede the Reduce input.
af::AscNodePtr GetSimtPostReduceLocalProducer(const af::AscNodePtr &node);
// Returns true when a node downstream of the post Reduce consumes the IndirectLoad value itself.
bool IsSimtValueConsumedByPostReduceTail(const af::AscNodePtr &node);
// Returns the terminal tensor ID of a chain whose API emission is skipped.
ascir::TensorId FindSkippedChainResultTensor(const af::AscNodePtr &root);
bool ShouldSkipTpipeTensorCollection(const af::AscNodePtr &node);
af::Status InheritTemplateRoleIfIL(af::AscGraph &graph, const std::string &vf_node_name, const af::AscNodePtr &src);
af::Status SetTemplateRole(const af::AscNodePtr &node, TemplateRole role);
af::Status SetTemplateAxes(const af::AscNodePtr &node, const TemplateAxes &axes);
af::Status GetTemplateAxes(const af::AscNodePtr &node, TemplateAxes &axes);
af::Status SetTemplateLogicalView(const af::AscNodePtr &node, const TemplateLogicalView &view);
af::Status GetTemplateLogicalView(const af::AscNodePtr &node, TemplateLogicalView &view);
af::Status SetIndirectLoadAccessInfo(const af::AscNodePtr &node, const IndirectLoadAccessInfo &info);
af::Status GetIndirectLoadAccessInfo(const af::AscNodePtr &node, IndirectLoadAccessInfo &info);
// [SK窗口可行性] 现场判定 index 源头收敛性（不依赖候选流程构建的 attr，跨图副本安全）。
bool IsIndexSourceConverged(const af::AscNodePtr &indirect_load);
af::Status SetLoweringMetadata(const af::AscNodePtr &node, const IndirectLoadLoweringMetadata &metadata);
af::Status GetLoweringMetadata(const af::AscNodePtr &node, IndirectLoadLoweringMetadata &metadata);
bool HasLoweringMetadata(const af::AscNodePtr &node);
// [负索引支持] 读取 IndirectLoad 的 negative_index_support 开关（属性名与单算子 Gather 一致）。
// 属性缺失、ir_attr 为空或读取失败时统一按 false 处理，不中断编译（缺省零行为变化）。
bool GetNegativeIndexSupport(const af::AscNodePtr &node);
// 旧图可能只设置负索引属性，缺失的边界检查请求不能从负索引开关推导。
bool GetNeedCheckBound(const af::AscNodePtr &node);
// [负索引语义] fused 组以 primary 单 evaluator 发射全组，任一成员开启负索引即改变组级 API 集：
// 语义身份按「本节点或任一成员开启」判定（SIMT fused primary 专用；非 primary 节点退化为
// 自身开关），供 semantic_name 构造点区分 ON/OFF 变体，避免 ATT/TopN/cache/PGO 互撞。
bool HasIndirectLoadNegativeSupport(const af::AscNodePtr &node);
bool HasIndirectLoadNeedCheckBound(const af::AscNodePtr &node);
af::Status FinalizeLoweringMetadata(const af::AscNodePtr &node, bool &is_supported);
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
// SIMT 轴局部取表缓存的 UB 字节数（不适用返回 0）：取表的不同取值个数可静态确定且不超过 4KB。
uint32_t CalcSimtGatherCacheBytes(const af::AscNodePtr &node);

af::Status AnalyzeIndirectLoadAccess(const af::AscNodePtr &node, const TemplateLogicalView &logical_view,
                                     IndirectLoadAccessInfo &info);
af::Status SetImplementation(const af::AscNodePtr &node, Implementation implementation);
af::Status GetImplementation(const af::AscNodePtr &node, Implementation &implementation);
// 实现标记在节点 OpDesc 上的扩展属性 key。实现声明方（IndirectLoadAscIrCodegenImplV2 属于
// 内置算子库，不链接定义 GetImplementation 的库）按 key 直接读属性，避免跨库符号依赖。
inline constexpr char kImplementationAttr[] = "af.internal.indirect_load.implementation";
// [embedding-bag 规约直出] 判定 IL(+其 post Reduce) 是否 embedding-bag 形态并标记
// kEmbeddingBagReduce 实现（幂等）。判定要素全部来自静态可证的布局特征。
bool TryMarkEmbeddingBagReduce(const af::AscNodePtr &indirect_load);
// allow_non_overlapping_permuted：行主序单调与转置稠密（倍数链）证明均失败后，是否再按
// stride 升序逐维跨度检查证明非重叠（转置 + 切片间隙复合视图，如 gather 轴位于逻辑 dim0
// 且其余轴为非稠密切片）。该布局仅 SIMT 直读 GM 逐元素按 strides 寻址可安全消费，SIMD 的
// UB staging 与 SK workspace 的 store 段按行主序批量搬运，未验证前不得放行。
af::Status ClassifyIndirectLoadLayout(const LogicalTensorView &logical, IndirectLoadTensorLayout &layout,
                                      bool allow_non_overlapping_zero_stride = false,
                                      bool allow_transposed_zero_stride_broadcast = false,
                                      bool allow_non_overlapping_permuted = false);
af::Status ValidateIndirectLoadOutputLayout(const LogicalTensorView &output);
// 判断 load 的物理视图是否与输出逻辑视图覆盖同一 dense 连续区域（语义等价）：
// 1) load 视图各有效轴（size!=1 且 stride!=0）的 stride 满足后缀乘积连续性；
// 2) 所有有效轴 sizes 的乘积与输出视图 sizes 乘积符号相等。
// 满足时 load 的线性偏移与 output_index 相同，可直接使用线性偏移，无需坐标重建。
// 调度会把普通节点视图 merge/split 到模板轴空间（如 outer 被拆为
// [s3*s4*s5/Tb, Tb]），符号级全等比较会漏判这类等价视图。
bool IsDenseEquivalentView(const LogicalTensorView &load_view, const LogicalTensorView &output_view);
af::Status ClassifyIndirectLoadStoreTarget(const std::vector<af::Expression> &sizes,
                                           const std::vector<af::Expression> &strides, const af::Expression &offset,
                                           IndirectLoadStoreKind &kind);
bool ShouldApplyInputInnerVectorization(const af::AscNodePtr &node);
// 双 gather 水平融合：按 GetAllNodes 顺序收集图中全部 IndirectLoad 节点（确定性顺序）。
std::vector<af::AscNodePtr> GetAllIndirectLoadNodes(const af::AscGraph &graph);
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
// 归并树 side GM load 的判定与寻址元数据构建（调用方在各自当前图上执行——调度期门控与
// codegen 期重建各调一次，分类/视图取自当前节点，防两份图副本间的视图漂移）。
// IsSimtDirectGmLoadNode：Load 或 direct-gm Nddma（evaluator 可直读的 GM 边界节点）。
// BuildSimtMergeSideLoadMetadata：与单 gather 输出侧 load 同构——kZeroOffset/kOutputOffset
// 分类 + use_logical_offset 坐标折叠（物理 view 承载 strided/行广播/视图匹配成员 index
// load 的 ② 形态寻址——按自身物理视图从 output_index 分解，与单 gather 输出侧 load 行为
// 一致，无 N 路 index_offset 歧义）+ 行广播标记（改写前写入的节点 attr，跨漂移稳定）。
bool IsSimtDirectGmLoadNode(const af::AscNodePtr &node);
af::Status BuildSimtMergeSideLoadMetadata(const af::AscNodePtr &load, SimtLoadMetadata &metadata);
// seq-V1 融合发射模式下非 primary 成员携带该标记（发射由 fused primary 统一处理，自身跳过）；
// L4（V2 多 evaluator）不设该标记——各成员走标准单 gather invocation。
af::Status SetSimtFusedMemberEmitted(const af::AscNodePtr &node);
bool IsSimtFusedMemberEmitted(const af::AscNodePtr &node);
// SIMD input 区域节点携带的 per-IndirectLoad 输入内轴提示：调度期优先于全局 primary 模板轴，
// 用于区分双 gather 中各路 input 边界的向量化内轴归属；单 gather 场景提示值与全局值一致。
af::Status SetSimdInputInnerAxis(const af::AscNodePtr &node, af::AxisId axis);
af::AxisId GetSimdInputInnerAxis(const af::AscNodePtr &node);
// [per-IL index 内轴提示] 与 input 内轴 hint 同构：多 gather 组内各成员的 index 链形态
// 可不同（成员 A 有 Broadcast → index_inner_axis 有效；成员 B 计算链 → kIdNone），
// 调度器优先读节点 hint，无 hint 回退 primary 全局轴。
af::Status SetSimdIndexInnerAxis(const af::AscNodePtr &node, af::AxisId axis);
af::AxisId GetSimdIndexInnerAxis(const af::AscNodePtr &node);
af::AscNodePtr GetInputProducer(const af::AscNodePtr &node, size_t input_index);
af::AscNodePtr GetOnlyOutputConsumer(const af::AscNodePtr &node);
af::AscNodePtr FindIndirectLoadNode(const af::AscGraph &graph);
af::Status ValidateSingleIndirectLoadNode(const af::AscGraph &graph, af::AscNodePtr &node);
bool GetPrebuiltYTilingCase(const af::AscGraph &graph, af::AxisId &tile_id,
                            std::pair<af::AxisPtr, af::AxisPtr> &tiling);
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

#endif  // __INDIRECT_LOAD_UTILS_H__
