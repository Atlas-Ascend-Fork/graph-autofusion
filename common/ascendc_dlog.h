/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GRAPH_AUTOFUSION_ASCENDC_DLOG_H
#define GRAPH_AUTOFUSION_ASCENDC_DLOG_H

#include "dlog_pub.h"

// Shared formatting for the level-specific macros.
#define GRAPH_AUTOFUSION_DLOG_IMPL(write, component, format, ...)                                                \
  do {                                                                                                           \
    write(static_cast<int32_t>(ASCENDCKERNEL), "[" component "][%s] " format "\n", __FUNCTION__, ##__VA_ARGS__); \
  } while (0)

#define GRAPH_AUTOFUSION_DLOGD(component, format, ...) \
  GRAPH_AUTOFUSION_DLOG_IMPL(dlog_debug, component, format, ##__VA_ARGS__)

#define GRAPH_AUTOFUSION_DLOGI(component, format, ...) \
  GRAPH_AUTOFUSION_DLOG_IMPL(dlog_info, component, format, ##__VA_ARGS__)

#define GRAPH_AUTOFUSION_DLOGW(component, format, ...) \
  GRAPH_AUTOFUSION_DLOG_IMPL(dlog_warn, component, format, ##__VA_ARGS__)

#define GRAPH_AUTOFUSION_DLOGE(component, format, ...) \
  GRAPH_AUTOFUSION_DLOG_IMPL(dlog_error, component, format, ##__VA_ARGS__)

#endif
