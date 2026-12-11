/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_OPTIMIZE_TASK_GENERATOR_INDIRECT_LOAD_INDIRECT_LOAD_UB_FEASIBILITY_H
#define AUTOFUSE_OPTIMIZE_TASK_GENERATOR_INDIRECT_LOAD_INDIRECT_LOAD_UB_FEASIBILITY_H

#include "task_generator/indirect_load/indirect_load_types.h"

namespace optimize {
namespace indirect_load_detail {

// [SK段SIMT化] 平台 UB 与 tensor 逻辑总量（动态 shape 返回 false）。
constexpr int64_t kIndirectLoadUbReservedBytes = 32768;  // SIMT 预留 tmp/sync/dcache 下界
// SIMT post-Reduce 的 R 域 UB 下界系数：输出 tile 双缓冲（2 份）+ Reduce 输入完整
// R 域（1 份），共 3 份 R 域驻留 UB。
constexpr int64_t kSimtRDomainUbFactor = 3;

// IndirectLoad 平台 UB 可行性：窗口 UB / SIMT UB / 组 UB 硬下界预估（自 indirect_load_schedule_case_generator.cpp
// 纯搬迁，语义不变）。
bool TryGetIndirectLoadPlatformUbSize(int64_t &ub_size);

bool TryGetTensorLogicalBytes(const af::AscTensor &tensor, int64_t &bytes);

bool IsSkWindowUbInfeasible(const af::AscNodePtr &indirect_load);

// [SK段SIMT化·动态shape] 非收敛 index 且 IL 输出尾轴尺寸为运行期符号时，SK 候选
// 必须以分段兜底形态生成（重定向）。SK 行窗口与 inline 模板对 R 的全载 UB 需求均
// 不可静态验证，任一运行期取值超出 UB 即令候选真机 tiling 失败；分段候选的 R 轴由
// tiling 自由度承载（任意运行期取值可解），与 inline 候选并存、launch 期按实际
// shape 择优。仅直接后置稳定 Softmax 的 Norm Region DAG 触发（其他 Norm DAG 保留
// 原 SK 模板选择，避免扩大既有模板契约）；收敛 index（分片窗口）与静态尾轴不受
// 此限。
bool IsSkRedirectRequiredForDynamicTail(const af::AscGraph &graph, const af::AscNodePtr &indirect_load);

// [SK materialize] SK candidate whose downstream closure has no Reduce and whose index chain has a Broadcast
// multi-input dependency plus a node not inlinable into SIMT scalar codegen (e.g. randint/IndexExpr):
// redirect to SIMT and
// materialize only the index. Shares IsSimtIndexNodeInlinable with ValidateSimtTemplateRegion.
bool IsSkMaterializeRedirectRequired(const af::AscNodePtr &indirect_load);

// [SK段SIMT化·R 域] fused SIMT 必须整段驻留 UB 的 R 域：尾轴归约时为尾轴（每个外层
// 坐标下一行 R）；归约轴不在尾轴（中间轴归约，边界化形态）时，每个外层坐标下
// "归约轴 × 后缀"整平面进 UB 才能完成归约，R 域为该平面。rank/dtype 为 IL 输出秩与
// dtype（dtype 按值持有，attr.dtype 是持有 tensor_desc 指针的代理类，不可直接存）；
// axis/extent 为 R 域首轴及其尺寸，供链上张量计数判断是否仍携带完整 R 域。
struct SimtRDomain {
  size_t rank = 0UL;
  size_t axis = 0UL;
  int64_t elements = 0L;
  af::DataType dtype = af::DT_UNDEFINED;
  af::Expression extent;
};

// 取 fused SIMT 的 R 域。IL 输出尾轴或归约平面含非静态尺寸时返回 false（动态 shape
// 保守不判）；无 post Reduce 或尾轴归约时 R 域退回尾轴。
bool TryGetSimtRDomain(const af::AscNodePtr &indirect_load, SimtRDomain &r_domain);

// 统计 Norm 闭包内仍携带完整 R 域的中间张量，作为 fused SIMT 的附加 R 域因子。
int64_t CountRDomainChainTensors(const af::AscNodePtr &indirect_load, const SimtRDomain &r_domain);

// SIMT 候选 UB 可行性硬下界：R 域（尾轴或中间轴归约平面，见 TryGetSimtRDomain）×
// (kSimtRDomainUbFactor + 闭包内 R 域中间张量数) + 预留，超平台 UB 即不可行。
bool IsSimtUbInfeasible(const af::AscGraph &graph, const af::AscNodePtr &indirect_load);

bool IsGroupSimdUbDoomed(const std::vector<af::AscNodePtr> &members);

bool IsGroupSimtNValueTileUbDoomed(const std::vector<af::AscNodePtr> &members);

bool IsGroupSimtL4UbDoomed(const std::vector<af::AscNodePtr> &members);

bool IsGroupUbAbsoluteDoomed(const std::vector<af::AscNodePtr> &members);

}  // namespace indirect_load_detail
}  // namespace optimize

#endif  // AUTOFUSE_OPTIMIZE_TASK_GENERATOR_INDIRECT_LOAD_{h_name.upper()}_H
