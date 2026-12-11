# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(AF_BUILTIN_TARGET_PROFILE_MANIFEST
  ${CMAKE_CURRENT_SOURCE_DIR}/Profiles/manifest.txt
)
file(GLOB AF_BUILTIN_TARGET_PROFILE_INIS CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/Profiles/platform_config/*.ini
)
set(AF_BUILTIN_TARGET_PROFILES_INC
  ${CMAKE_CURRENT_BINARY_DIR}/BuiltinTargetProfiles.inc
)

add_custom_command(
  OUTPUT ${AF_BUILTIN_TARGET_PROFILES_INC}
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/Profiles/generate_builtin_profiles.py
    ${AF_BUILTIN_TARGET_PROFILE_MANIFEST}
    ${CMAKE_CURRENT_SOURCE_DIR}/Profiles/platform_config
    ${AF_BUILTIN_TARGET_PROFILES_INC}
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/Profiles/generate_builtin_profiles.py
    ${AF_BUILTIN_TARGET_PROFILE_MANIFEST}
    ${AF_BUILTIN_TARGET_PROFILE_INIS}
  VERBATIM
)
set_source_files_properties(${AF_BUILTIN_TARGET_PROFILES_INC}
  PROPERTIES GENERATED TRUE HEADER_FILE_ONLY TRUE
)

add_mlir_library(AscendTargetProfile
  AscendTargetProfile.cpp
  TargetSelection.cpp
  TargetProfileLoader.cpp
  TargetProfileRegistry.cpp
  ${AF_BUILTIN_TARGET_PROFILES_INC}
)

target_include_directories(AscendTargetProfile PUBLIC
  ${MLIR_CODE_ROOT_DIR}
)
target_include_directories(AscendTargetProfile PRIVATE
  ${CMAKE_CURRENT_BINARY_DIR}
)

target_link_libraries(AscendTargetProfile PRIVATE
  LLVMSupport
  MLIRSupport
)

add_subdirectory(Capability)
