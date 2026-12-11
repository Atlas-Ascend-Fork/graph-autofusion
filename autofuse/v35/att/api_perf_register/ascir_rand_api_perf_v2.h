/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_ASCIR_RAND_API_PERF_V2_H_
#define AUTOFUSE_ASCIR_RAND_API_PERF_V2_H_

#include <vector>

#include "api_perf_register/ascendc_api_perf.h"

namespace att {
namespace ascir_rand_v2 {

af::Status RandApi(const std::vector<TensorShapeInfo> &input_shapes, const std::vector<TensorShapeInfo> &output_shapes,
                   const NodeInfo &node, PerfOutputInfo &perf_res);
af::Status RandnApi(const std::vector<TensorShapeInfo> &input_shapes, const std::vector<TensorShapeInfo> &output_shapes,
                    const NodeInfo &node, PerfOutputInfo &perf_res);

}  // namespace ascir_rand_v2
}  // namespace att

#endif  // AUTOFUSE_ASCIR_RAND_API_PERF_V2_H_
