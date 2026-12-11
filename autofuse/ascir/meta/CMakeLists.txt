# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

file(GLOB_RECURSE META_SRC CONFIGURE_DEPENDS "*.cpp")
add_library(ascir SHARED
        ${META_SRC}
)

target_include_directories(ascir PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(ascir PRIVATE
        google=ascend_private
)

target_compile_options(ascir PRIVATE
    -Wfloat-equal -Wextra -Wall
)

target_link_libraries(ascir
    PUBLIC
        graph_af graph_base_af
        ascir_ops_headers
        c_sec
        unified_dlog
        mmpa
        aihac_ir
        ascend_protobuf
        metadef_headers_af
        json
        metadef_headers
    PRIVATE
        $<BUILD_INTERFACE:af_intf_pub>
)
if (DEFINED RUN_TEST AND RUN_TEST EQUAL 1)
    autofuse_apply_shared_visibility(ascir)
endif ()

################################################################################
target_sources(aihac_codegen PRIVATE ${META_SRC}
)

target_include_directories(aihac_codegen PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
