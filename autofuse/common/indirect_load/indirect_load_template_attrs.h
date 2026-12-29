/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_INDIRECT_LOAD_TEMPLATE_ATTRS_H
#define AUTOFUSE_COMMON_INDIRECT_LOAD_TEMPLATE_ATTRS_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "indirect_load_layout.h"

namespace ascgen_utils::indirect_load {
constexpr size_t kInputTensorIndex = 0UL;
constexpr size_t kIndexTensorIndex = 1UL;
constexpr char kTemplateLogicalViewAttr[] = "af.internal.indirect_load.logical_view";
constexpr char kAccessInfoAttr[] = "af.internal.indirect_load.access_info";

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

TemplateBehavior GetTemplateBehavior(const af::AscNodePtr &node);
TemplateRole GetTemplateRole(const af::AscNodePtr &node);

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
}  // namespace ascgen_utils::indirect_load

#endif  // AUTOFUSE_COMMON_INDIRECT_LOAD_TEMPLATE_ATTRS_H
