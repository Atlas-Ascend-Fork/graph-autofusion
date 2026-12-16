/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_INDIRECT_LOAD_SCHEDULE_CASE_GENERATOR_H_
#define ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_INDIRECT_LOAD_SCHEDULE_CASE_GENERATOR_H_

#include <cstdint>
#include <vector>
#include "task_generator/schedule_case_generator.h"

namespace optimize {
// [组路径 SK 分段] TryRedirectSkCandidateToSimt 的触发条件掩码（位或组合）。单 gather 路径全部启用；
// 组路径只启用“归约轴在 gather 轴之前”与“带 post-Reduce 且 R 域超 UB”两种。
constexpr uint32_t kSkRedirectTriggerWindow = 1U << 0U;
constexpr uint32_t kSkRedirectTriggerDynamicTail = 1U << 1U;
constexpr uint32_t kSkRedirectTriggerReduceBeforeGatherAxis = 1U << 2U;
constexpr uint32_t kSkRedirectTriggerPostReduceUbInfeasible = 1U << 3U;
constexpr uint32_t kSkRedirectTriggerMaterialize = 1U << 4U;
constexpr uint32_t kSkRedirectTriggerAll = 0x1FU;
constexpr uint32_t kGroupSkSegmentedRedirectTriggers =
    kSkRedirectTriggerReduceBeforeGatherAxis | kSkRedirectTriggerPostReduceUbInfeasible;

class IndirectLoadScheduleCaseGenerator : public FusionCaseGenerator {
 public:
  Status Generate(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &graphs,
                  std::vector<std::string> &score_functions) override;
  Status GeneratorTask(ascir::HintGraph &optimize_graph, std::vector<ScheduleTask> &tasks,
                       const OptimizerOptions &options) override;
};

// [组路径 SK 分段] 组内全部成员是否满足分段 SIMT 重定向条件：归约轴在 gather 轴之前，或带 post-Reduce
// 且 R 域超 UB。以下情况返回 false：任一成员的下游闭包含 Softmax 节点或原始 Softmax 链（Softmax 形态
// 不重定向）；成员的 input/index 生产链（含 Data 源）共享节点（分段后成员无法切开，本次不覆盖）；成员
// 下游闭包里的 Reduce 多于一个（复合 Norm 会切出更多段，本次不覆盖）。
bool IsGroupSkSegmentedRedirectRequired(const af::AscGraph &graph, const std::vector<af::AscNodePtr> &members);

// [组路径 SK 分段] 逐成员把 SK 候选就地重定向为分段 SIMT（gather 段 GM 直读，Reduce/消费段独立调度），
// 打分沿用组 SK。has_live_candidate：是否已有其他存活候选。返回状态有三种：
// - 不满足重定向条件：redirect_fired=false，is_legal=false，图未改写；
// - 条件满足但任一成员未重定向、校验不通过，或分段结构不符合预期（成员输出边界不唯一、叠置边界、
//   分区后成员落在同一段或段数不等于成员数加一）：redirect_fired=true，is_legal=false，图可能已被部分
//   改写；
// - 全部成员重定向且结构校验通过：redirect_fired=true，is_legal=true。
// is_legal 为 false 时由调用方丢弃该图并回退普通 SK 桥接。
af::Status BuildGroupSkSegmentedSimt(af::AscGraph &graph, const std::vector<af::AscNodePtr> &members,
                                     bool has_live_candidate, bool &redirect_fired, bool &is_legal);

}  // namespace optimize

#endif  // ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_INDIRECT_LOAD_SCHEDULE_CASE_GENERATOR_H_
