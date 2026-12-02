// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: not af-opt --split-input-file %s --afir-lower-symbolic --afir-verify-no-symbolic-eval 2>&1 | FileCheck %s

// -----
// 门禁自检：整体为负的量（负系数、无外层 Add 兜底）即使带非负声明也必须拒绝——
// 声明与表达式自相矛盾时报出来，而不是下降成静默的回绕值。
module {
  func.func @declared_size_but_whole_negative(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"Ceiling((Rational(-1 , 2) * __arg0))">,
      overflow_checked,
      safety_verified,
      afir.non_negative,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index) -> index
    return %extent : index
  }
}

// CHECK: error: 'afir.symbolic_eval' op is declared non-negative but the whole expression scales to a negative value

// -----

// Integer 形态：`-1 * x` 是 `a - b` 规范化后负号的常见长相，与 Rational 形态同等处理。
module {
  func.func @declared_size_but_integer_negative(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"(-1 * __arg0)">,
      overflow_checked,
      safety_verified,
      afir.non_negative
    } : (index) -> index
    return %extent : index
  }
}

// CHECK: error: 'afir.symbolic_eval' op is declared non-negative but the whole expression scales to a negative value

// -----

// Add 形态：`-1 - x` 的树是 `Add(-1, Mul(-1, x))`，各项整体为负 → 整体为负。
module {
  func.func @declared_size_but_all_negative_addends(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"(-1 - __arg0)">,
      overflow_checked,
      safety_verified,
      afir.non_negative
    } : (index) -> index
    return %extent : index
  }
}

// CHECK: error: 'afir.symbolic_eval' op is declared non-negative but the whole expression scales to a negative value
