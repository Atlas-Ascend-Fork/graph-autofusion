// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: not af-opt %s --afir-verify-symbolic-safety --afir-lower-symbolic --afir-verify-no-symbolic-eval 2>&1 | FileCheck %s

// index 标量只有无符号语义，负值会回绕成超大正数。Abs 只有在操作数构造性非负时才是恒等；
// `Abs(a - b)` 必须拒绝，否则会丢掉绝对值、输出回绕后的错值。
module {
  func.func @abs_of_difference(%lhs: index, %rhs: index) -> index {
    %extent = afir.symbolic_eval %lhs, %rhs {
      expr = #afir.expr<"Abs((__arg0 - __arg1))">,
      overflow_checked,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index, index) -> index
    return %extent : index
  }
}

// CHECK: error: 'afir.symbolic_eval' op absolute value operand may be negative
