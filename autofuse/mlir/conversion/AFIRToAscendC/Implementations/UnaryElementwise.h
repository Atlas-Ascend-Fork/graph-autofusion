/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_MLIR_CONVERSION_AFIRTOASCENDC_IMPLEMENTATIONS_UNARYELEMENTWISE_H
#define AUTOFUSE_MLIR_CONVERSION_AFIRTOASCENDC_IMPLEMENTATIONS_UNARYELEMENTWISE_H

#include "mlir/Support/LogicalResult.h"

namespace mlir::ascend::instruction {
class ImplementationRegistry;
class SelectionPolicyRegistry;
}  // namespace mlir::ascend::instruction

namespace mlir::ascend::kernel {

// Register one implementation per unary op when both API families use the same
// AscendC call, otherwise register both variants. Select by RegBasedApiFamily and
// scheduled scratch availability, not by chip name.
LogicalResult registerUnaryElementwiseImplementations(ascend::instruction::ImplementationRegistry &registry,
                                                      ascend::instruction::SelectionPolicyRegistry *policies = nullptr);

// Register `afir.ub2ub` separately from the unary batch above so the large batch
// function stays within the CodeCheck nbnc / cyclomatic-complexity limits.
LogicalResult registerUb2ubImplementations(ascend::instruction::ImplementationRegistry &registry,
                                           ascend::instruction::SelectionPolicyRegistry *policies = nullptr);

}  // namespace mlir::ascend::kernel

#endif  // AUTOFUSE_MLIR_CONVERSION_AFIRTOASCENDC_IMPLEMENTATIONS_UNARYELEMENTWISE_H
