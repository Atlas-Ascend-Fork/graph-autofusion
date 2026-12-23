/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_V35_GRAPH_PASS_FOLD_RAND_OFFSET_ARANGE_PASS_H
#define OPTIMIZE_V35_GRAPH_PASS_FOLD_RAND_OFFSET_ARANGE_PASS_H

#include "optimize/graph_pass/base_graph_pass.h"

namespace optimize {
// 把 seeded Rand/Randn 的 offset 生产者树（由多个 Add 组成，叶子是 Arange(base=0, step=c) 或
// 其 Broadcast，中间可含 BroadcastBackwardPass 插入的透传 Broadcast）折叠为单个
// Arange(base=0, step=1) 并沿用顶层 Add 的连续视图。
// 动机：Inductor 用多个 1D Arange 的广播加构造多维逻辑扁平索引（如 0023 的 4 个 Arange 逐层
// Add）。中间 Broadcast/Add 让 offset 生产者的输出视图沿间接加载模板的 merge 轴组不连续，被
// ApplyIndirectLoadTemplateMerge 判为 unsupported，模板退化到不切分整块的形态，UB 占用超限后被
// 静态 UB 过滤丢弃。折叠成单个连续 Arange 后，该 Arange 同时满足 dense 准入（Arange(base=0,
// step=1)）与连续性判定，模板可按 tile 切分。
// 作用域严格限定在“Add 输出唯一消费者是某 Rand/Randn 的 offset 输入(第 1 号输入)”上，不影响
// 其它 Arange/Broadcast/Add 结构。
//
// 时序依赖：必须排在 BroadcastBackwardPass 之后。本 pass 通过识别 BroadcastBackwardPass 在中间
// Add 输出上插入的透传 Broadcast 来还原完整 offset 链；若提前执行，中间 Add 尚未补齐广播轴，
// 无法匹配该链。折叠后会删除中间 Add/Broadcast 并执行 TopologicalSorting，因此必须位于
// 调度与模板生成之前，且当前只能作为图级独立 pass 运行，不能与 BroadcastBackwardPass 合并或
// 提前到其之前（否则会改变广播后移的检测形态）。
class FoldRandOffsetArangePass final : public BaseGraphPass {
 public:
  FoldRandOffsetArangePass() = default;
  Status RunPass(af::AscGraph &graph) override;
  ~FoldRandOffsetArangePass() override = default;
};
}  // namespace optimize

#endif  // OPTIMIZE_V35_GRAPH_PASS_FOLD_RAND_OFFSET_ARANGE_PASS_H
