/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_CODEGEN_BMM_BROADCAST_TILING_H_
#define AUTOFUSE_CODEGEN_BMM_BROADCAST_TILING_H_

namespace codegen {
inline constexpr char kCvBatchBroadcastTilingDef[] = R"(
#ifndef AF_CV_BATCH_BROADCAST_TILING_DEFINED
#define AF_CV_BATCH_BROADCAST_TILING_DEFINED
#include "arch35/mat_mul_tiling_data.h"

// ops-nn !18505 changed only the BroadcastBatch payload. Older headers leave this type incomplete.
struct BatchMatMulV3BroadcastBasicTilingData;
template <class T, class = void>
struct CvBatchBroadcastTilingSelector {
  using Type = BatchMatMulV3TilingData;
};
template <class T>
struct CvBatchBroadcastTilingSelector<T, decltype(void(sizeof(T)))> {
  using Type = T;
};
using CvBatchBroadcastTiling = CvBatchBroadcastTilingSelector<BatchMatMulV3BroadcastBasicTilingData>::Type;
static_assert(sizeof(CvBatchBroadcastTiling) <= sizeof(BatchMatMulV3TilingData),
              "BMM broadcast tiling exceeds the native payload buffer");
#endif
)";
}  // namespace codegen

#endif  // AUTOFUSE_CODEGEN_BMM_BROADCAST_TILING_H_
