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

#include "../../common/dlog_format.h"

#define MODEL_SPEC_DLOGE(format, ...) DLOG_FORMAT_E("MODEL_SPEC", format, ##__VA_ARGS__)
#define MODEL_SPEC_DLOGW(format, ...) DLOG_FORMAT_W("MODEL_SPEC", format, ##__VA_ARGS__)
#define MODEL_SPEC_DLOGI(format, ...) DLOG_FORMAT_I("MODEL_SPEC", format, ##__VA_ARGS__)
#define MODEL_SPEC_DLOGD(format, ...) DLOG_FORMAT_D("MODEL_SPEC", format, ##__VA_ARGS__)

#endif
