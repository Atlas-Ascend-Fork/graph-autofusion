/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Shadow header: ensures GE_FUNC_VISIBILITY is defined before the system scope_guard.h
 * is pulled in, preventing the 'ScopeGuard in namespace ge does not name a type' error.
 */
#ifndef AUTOFUSE_COMMON_GE_COMMON_SCOPE_GUARD_SHADOW_H_
#define AUTOFUSE_COMMON_GE_COMMON_SCOPE_GUARD_SHADOW_H_

#ifndef GE_FUNC_VISIBILITY
#if defined(HOST_VISIBILITY) && defined(__GNUC__)
#define GE_FUNC_VISIBILITY __attribute__((visibility("default")))
#else
#define GE_FUNC_VISIBILITY
#endif
#endif

#include_next "common/ge_common/scope_guard.h"

#endif
