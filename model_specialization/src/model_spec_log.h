/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MODEL_SPEC_LOG_H
#define MODEL_SPEC_LOG_H

#include "../../common/ascendc_dlog.h"

#define MODEL_SPEC_DLOGE(format, ...) GRAPH_AUTOFUSION_DLOGE("MODEL_SPEC", format, ##__VA_ARGS__)
#define MODEL_SPEC_DLOGW(format, ...) GRAPH_AUTOFUSION_DLOGW("MODEL_SPEC", format, ##__VA_ARGS__)
#define MODEL_SPEC_DLOGI(format, ...) GRAPH_AUTOFUSION_DLOGI("MODEL_SPEC", format, ##__VA_ARGS__)
#define MODEL_SPEC_DLOGD(format, ...) GRAPH_AUTOFUSION_DLOGD("MODEL_SPEC", format, ##__VA_ARGS__)

#endif
