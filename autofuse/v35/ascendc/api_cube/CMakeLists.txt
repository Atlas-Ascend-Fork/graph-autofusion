# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(ascendc_api_cube_src
        matmul.h
        matmul/matmul_include_headers.h
        matmul/mat_mul_tiling_key.h
        matmul/batch_mat_mul_v3_tiling_key.h
        matmul/mat_mul_basic_cv_pipeline.h
        matmul/mat_mul_pingpong_basic_cmct.h
        matmul/mat_mul_pingpong_tensor_cv.h
        matmul/mat_mul_tensor_include_headers.h
        matmul/mat_mul_tensor_common.h
        matmul/mat_mul_tensor_common_scheduler.h
        matmul/mat_mul_tensor_cv_block.h
        matmul/batch_matmul_include_headers.h
        batch_matmul.h
        matmul_dynamic.h
        matmul/mat_mul_tiling_key_dynamic.h
        matmul/batch_mat_mul_v3_tiling_key_dynamic.h
        matmul/mat_mul_pingpong_basic_cmct_dynamic.h
        batch_matmul_dynamic.h
        conv2d.h
        conv2d/conv2d_include_headers.h
        conv2d/conv2d_v2_tilingkey_cv.h
        conv2d/conv_pingpong_basic_atcos.h
)

set(generated_cube_files)

foreach(header ${ascendc_api_cube_src})
    get_filename_component(name_part ${header} NAME_WLE)
    set(str_header "${name_part}_str.h")
    add_custom_command(
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${str_header}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMAND cat ${header}
                | sed "'1i\\R\"===('"
                | sed "'$$a\\)===\"'"
                > ${CMAKE_CURRENT_BINARY_DIR}/${str_header}
        DEPENDS ${header}
    )
    list(APPEND generated_cube_files ${CMAKE_CURRENT_BINARY_DIR}/${str_header})
endforeach()

add_custom_target(generated_cube_files ALL DEPENDS ${generated_cube_files})

add_library(ascendc_api_cube_extend INTERFACE)
target_include_directories(ascendc_api_cube_extend INTERFACE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR})
add_dependencies(ascendc_api_cube_extend generated_cube_files)
