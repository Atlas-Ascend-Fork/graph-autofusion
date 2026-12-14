/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_GRAPH_PASS_FLOOR_DIV_OPERAND_DTYPE_CONSISTENCY_PASS_H
#define OPTIMIZE_GRAPH_PASS_FLOOR_DIV_OPERAND_DTYPE_CONSISTENCY_PASS_H

#include "optimize/graph_pass/base_graph_pass.h"

namespace optimize {
// FloorDiv 对两个操作数的舍入差异敏感。一个操作数是子图外按接口 dtype（fp16）舍入后传入的标量，
// 另一个操作数在子图内按 fp32 计算时，两者本应相等的位置会得到略小于 1 的比值，Floor 结果出错。
// 本 pass 命中"标量操作数只经过 Cast/Broadcast，另一侧为 Load(fp16) → Cast(fp32) → {Abs, Exp} 链"时，
// 把升精度 Cast 移到链尾，使 Abs、Exp 按接口 dtype 计算，与逐算子执行时的舍入结果保持一致。
// 只处理精度提升流程插入的升精度 Cast，模型里显式写的 Cast(fp16 → fp32) 不改写。
class FloorDivOperandDtypeConsistencyPass final : public BaseGraphPass {
 public:
  FloorDivOperandDtypeConsistencyPass() = default;
  Status RunPass(af::AscGraph &graph) override;
  ~FloorDivOperandDtypeConsistencyPass() override = default;
};
}  // namespace optimize

#endif  // OPTIMIZE_GRAPH_PASS_FLOOR_DIV_OPERAND_DTYPE_CONSISTENCY_PASS_H
