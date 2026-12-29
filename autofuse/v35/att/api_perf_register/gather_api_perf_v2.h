/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_V35_ATT_API_PERF_REGISTER_GATHER_API_PERF_V2_H
#define AUTOFUSE_V35_ATT_API_PERF_REGISTER_GATHER_API_PERF_V2_H

#include <vector>
#include "api_perf_register/utils/api_perf_utils.h"
#include "att/gen_model_info/parser/tuning_space.h"

namespace att {
// Cost of one GatherExtend call. The branch is chosen by the parameters that the kernel dispatches on.
af::Status GatherApiV2(const std::vector<TensorShapeInfo> &inputs, const std::vector<TensorShapeInfo> &outputs,
                       const NodeInfo &node, PerfOutputInfo &perf);
}  // namespace att
#endif  // AUTOFUSE_V35_ATT_API_PERF_REGISTER_GATHER_API_PERF_V2_H
