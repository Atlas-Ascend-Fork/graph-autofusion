/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_BOOL_SELECT_CAST_ELIMINATION_PASS_H
#define OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_BOOL_SELECT_CAST_ELIMINATION_PASS_H
#include "base_graph_pass.h"

namespace optimize {
// 消除前端 bool->数值 lowering 的物化链:
//   Select(cond=BOOL张量, x2=Broadcast链(Scalar 1), x3=Broadcast链(Scalar 0)) -> Cast -> Any/All
// 该链为满足 Cast 不支持 BOOL 直转的约束而生, 会物化 2 个常量广播与 select/cast 中间张量
// (tc_af_inductor_any_0019 实测占融合 kernel 约 70-80% 向量 cycles)。
// Any/All 的 codegen 已支持 BOOL 输入直连(生成 ReinterpretCast<uint8_t> + ReduceAnyExtend<uint8_t>),
// 且 select(cond, 1, 0) 与 BOOL 张量本身的 0/1 表示严格等价, 因此整链可安全删除:
//   data(bool) -> load -> select -> cast -> any -> store  ==>  data(bool) -> load -> any -> store
class BoolSelectCastEliminationPass final : public BaseGraphPass {
 public:
  BoolSelectCastEliminationPass() = default;
  ~BoolSelectCastEliminationPass() override = default;
  af::Status RunPass(af::AscGraph &graph) override;
};
}  // namespace optimize

#endif  // OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_BOOL_SELECT_CAST_ELIMINATION_PASS_H
