// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: not af-opt %s --afir-verify-symbolic-safety --afir-lower-symbolic --afir-verify-no-symbolic-eval 2>&1 | FileCheck %s

// 减法结果可能为负；把它喂给无符号除法（divu/ceildivu）会把负值当成超大正数，
// 静默算错。守卫要求除法操作数“构造性非负”，这里必须拒绝。
module {
  func.func @negative_division_operand(%lhs: index, %rhs: index) -> index {
    %half = afir.symbolic_eval %lhs, %rhs {
      expr = #afir.expr<"Ceiling(((__arg0 - __arg1) * Rational(1 , 2)))">,
      overflow_checked,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index, index) -> index
    return %half : index
  }
}

// CHECK: error: 'afir.symbolic_eval' op division numerator may be negative
