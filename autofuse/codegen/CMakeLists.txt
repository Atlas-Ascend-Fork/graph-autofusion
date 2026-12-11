# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(CODEGEN_DIR ${CODE_ROOT_DIR}/codegen)
file(GLOB_RECURSE CODEGEN_SRCS CONFIGURE_DEPENDS "${CODEGEN_DIR}/*.cpp")

target_sources(aihac_codegen PRIVATE
        ${CODEGEN_SRCS}
)

target_include_directories(aihac_codegen PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CODE_ROOT_DIR}
        ${CODE_ROOT_DIR}/common
        ${CODE_ROOT_DIR}/att
        ${TOP_DIR}/runtime/include/external
)
