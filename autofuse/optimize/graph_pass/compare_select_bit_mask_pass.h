/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_COMPARE_SELECT_BIT_MASK_PASS_H
#define OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_COMPARE_SELECT_BIT_MASK_PASS_H

#include "base_graph_pass.h"

namespace optimize {
// CompareSelectBitMaskPass的标记：比较节点的输出掩码保持硬件Compare产生的bit形式，不再展开为字节掩码。
// 标记只表示图样例满足条件，掩码与Select能否按同一布局配套由codegen按tensor的真实stride判断，
// 不能配套时codegen回退为字节掩码。
inline constexpr char kCompareOutBitMaskAttr[] = "_out_bit_mask";

// 比较节点输出掩码的唯一消费者：以该掩码为条件的Where/Select节点，不存在时返回nullptr
af::AscNodePtr GetBitMaskSelectConsumer(const af::AscNodePtr &compare_node);

// Where/Select节点条件输入的生产者：输出带bit掩码标记、且以该节点为唯一条件消费者的比较节点，
// 不存在时返回nullptr
af::AscNodePtr GetBitMaskCompareProducer(const af::AscNodePtr &select_node);

class CompareSelectBitMaskPass final : public BaseGraphPass {
 public:
  CompareSelectBitMaskPass() = default;
  ~CompareSelectBitMaskPass() override = default;
  Status RunPass(af::AscGraph &graph) override;
};
}  // namespace optimize

#endif  // OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_COMPARE_SELECT_BIT_MASK_PASS_H
