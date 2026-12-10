# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "*.cpp")

target_sources(aihac_codegen PRIVATE
        ${SOURCES}
)

target_include_directories(aihac_codegen PRIVATE
        ${CODE_ROOT_DIR}/v35/
        ${CODE_ROOT_DIR}/v35/codegen
)

target_link_libraries(aihac_codegen PUBLIC
        $<BUILD_INTERFACE:ascendc_api_regbase_extend>
        $<BUILD_INTERFACE:ascendc_api_cube_extend>
)
