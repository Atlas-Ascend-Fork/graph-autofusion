# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Backend-neutral schedule metadata belongs here. The current schema and
# fingerprint code still uses legacy schedule types, so it is built in
# AutofuseMlirScheduleLegacyAdapter.
add_library(AutofuseMlirScheduleCommon INTERFACE)

target_include_directories(AutofuseMlirScheduleCommon INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CODE_ROOT_DIR}
)
