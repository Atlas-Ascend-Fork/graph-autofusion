// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: not af-opt %s --afir-verify-symbolic-safety --afir-lower-symbolic --afir-verify-no-symbolic-eval 2>&1 | FileCheck %s

// 减法是否能安全下降，取决于“结果非负”这个语义事实；编译期证不出来，只能由
// afir.axis_binding（轴长/索引等非负角色）声明。没有声明的减法必须明确拒绝，
// 而不是把负值交给无符号算子当成超大正数。
module {
  func.func @unmarked_subtraction(%lhs: index, %rhs: index) -> index {
    %diff = afir.symbolic_eval %lhs, %rhs {
      expr = #afir.expr<"(__arg0 - __arg1)">,
      overflow_checked
    } : (index, index) -> index
    return %diff : index
  }
}
// CHECK: error: 'afir.symbolic_eval' op contains a negative factor or subtraction but carries no non-negative declaration
