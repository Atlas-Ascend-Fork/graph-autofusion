# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_mlir_library(AFIRAnalysis
  BufferAlias.cpp
  CanonicalBindings.cpp
  RaceCheck.cpp
  ReduceScratchLifetime.cpp
  ReducePlan.cpp
  ResourceIds.cpp
  ComputeExtent.cpp
  TransferPlan.cpp
  VectorSegmentation.cpp

  LINK_LIBS PUBLIC
  AFIRDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRMemRefDialect
  MLIRSCFDialect
)

target_include_directories(AFIRAnalysis PUBLIC
  ${MLIR_CODE_ROOT_DIR}
)
