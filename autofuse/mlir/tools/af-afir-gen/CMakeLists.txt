# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# af-afir-gen emits AFIR from a built-in PlanInfo example using AfirBuilder.
# No production backend is required; add hand-built cases to this driver as needed.
add_executable(af-afir-gen af-afir-gen.cpp)
target_link_libraries(af-afir-gen PRIVATE
  AfirBuilder
  AFIRDialect
  AFPlanDialect
  MLIRIR
  MLIRFuncDialect
  MLIRSupport
)
if(COMMAND llvm_update_compile_flags)
  llvm_update_compile_flags(af-afir-gen)
endif()
