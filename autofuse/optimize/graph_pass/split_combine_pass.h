/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SPLIT_COMBINE_PASS_H
#define OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SPLIT_COMBINE_PASS_H

#include "ascir_utils.h"
#include "ascgen_log.h"

namespace optimize {
// 把同一个 Load 扇出的多个单输出 Split 合并为一个多输出 Split（后端契约：一个 Load 只挂一个多输出 Split）。
// 这不是 BaseGraphPass，而是在 GraphPass 之后、任务生成之前直接调用的后端适配函数（对齐 GE 的 DoAfterPass）。
Status SplitCombineForBackend(af::AscGraph &graph);
}  // namespace optimize

#endif  // OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SPLIT_COMBINE_PASS_H
