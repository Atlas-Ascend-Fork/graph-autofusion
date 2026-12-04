// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt %s --afir-lower-symbolic --afir-verify-no-symbolic-eval | FileCheck %s

module {
  // producer 声明"这是尺寸"（afir.non_negative）但没有轴绑定：ATT 的 ceil 惯用法
  // `((a + b) - 1) / b` 会落在资源尺寸上，必须允许下降。
  func.func @declared_size_without_axis_binding(%lhs: index, %rhs: index) -> index {
    %extent = afir.symbolic_eval %lhs, %rhs {
      expr = #afir.expr<"Floor(((-1 + __arg0 + __arg1) / (__arg1)))">,
      overflow_checked,
      safety_verified,
      afir.non_negative
    } : (index, index) -> index
    return %extent : index
  }

}

// CHECK-LABEL: func.func @declared_size_without_axis_binding
// CHECK: index.constant -1
// CHECK: index.add
// CHECK: index.divu
// CHECK-NOT: afir.symbolic_eval
