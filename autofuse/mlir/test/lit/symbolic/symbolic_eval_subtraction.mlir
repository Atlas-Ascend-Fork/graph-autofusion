// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt %s --afir-simplify-symbolic --afir-verify-symbolic-safety --afir-lower-symbolic \
// RUN:   --afir-verify-no-symbolic-eval | FileCheck %s

// 减法在规范化之后没有独立节点：`a - b` 是 `Add(a, Mul(-1, b))`，`a - 5` 是
// `Add(-5, a)`。下降把负系数收进符号位，再用 `index.sub` 引入负号；负号只出现在环运算
//（+/-/*）里，除法始终作用在非负的量上。减法是否安全（结果非负）由 `afir.axis_binding`
// 的轴语义声明，见 symbolic_eval_subtraction_unmarked.mlir。
module {
  func.func @subtract_symbols(%lhs: index, %rhs: index) -> index {
    %diff = afir.symbolic_eval %lhs, %rhs {
      expr = #afir.expr<"(__arg0 - __arg1)">,
      overflow_checked,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index, index) -> index
    return %diff : index
  }

  func.func @split_second_half(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"(__arg0 - Floor((Rational(1 , 2) * __arg0)))">,
      overflow_checked,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index) -> index
    return %extent : index
  }

  func.func @subtract_constant(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"(-5 + __arg0)">,
      overflow_checked,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index) -> index
    return %extent : index
  }

  // 负系数翻转取整方向（`floor(-y) = -ceil(y)`）。裸的负缩放整体为负、会被门禁自检
  // 拒绝，所以嵌进 `a + floor(-a/2)`（= ceil(a/2) ≥ 0）验证翻转机制本身。
  func.func @floor_negative_scale(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"(Floor((Rational(-1 , 2) * __arg0)) + __arg0)">,
      overflow_checked,
      afir.non_negative
    } : (index) -> index
    return %extent : index
  }

  // 同上：`a + ceil(-a/2)` 验证 `ceil(-y) = -floor(y)` 的翻转。
  func.func @ceiling_negative_scale(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"(Ceiling((Rational(-1 , 2) * __arg0)) + __arg0)">,
      overflow_checked,
      afir.non_negative
    } : (index) -> index
    return %extent : index
  }


  // 负系数与正系数混合：`10 - 3 * x` 里 `-3` 与 `10` 相互抵消。
  func.func @mixed_signs(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"(10 - (3 * __arg0))">,
      overflow_checked,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index) -> index
    return %extent : index
  }

  // 除法在节点级守卫下不能因为 Pow(x, -1) 被误判成“可能为负”：Max/Min 的真实图里
  // 常见 `Max(a, b / c)`。
  func.func @max_with_division(%lhs: index, %rhs: index, %divisor: index) -> index {
    %extent = afir.symbolic_eval %lhs, %rhs, %divisor {
      expr = #afir.expr<"Max(__arg0, (__arg1 / (__arg2)))">,
      overflow_checked,
      positive_args = array<i64: 2>,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index, index, index) -> index
    return %extent : index
  }

  func.func @ordered_compare_with_division(%lhs: index, %rhs: index, %divisor: index) -> i1 {
    %guard = afir.symbolic_eval %lhs, %rhs, %divisor {
      expr = #afir.expr<"ExpectLe(__arg0, (__arg1 / (__arg2)))">,
      overflow_checked,
      positive_args = array<i64: 2>,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index, index, index) -> i1
    return %guard : i1
  }

  // 相等比较按位精确，允许负值参与环运算后再比较。
  func.func @equality_with_subtraction(%lhs: index, %rhs: index) -> i1 {
    %guard = afir.symbolic_eval %lhs, %rhs {
      expr = #afir.expr<"ExpectEq((__arg0 - __arg1), 0)">,
      overflow_checked,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index, index) -> i1
    return %guard : i1
  }

  // 操作数构造性非负时 Abs 是恒等下降。
  func.func @abs_of_symbol(%size: index) -> index {
    %extent = afir.symbolic_eval %size {
      expr = #afir.expr<"Abs(__arg0)">,
      overflow_checked,
      afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>
    } : (index) -> index
    return %extent : index
  }
}

// CHECK-LABEL: func.func @subtract_symbols
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : index
// CHECK: %[[NEG:.*]] = index.sub %[[ZERO]], %arg1
// CHECK: %[[DIFF:.*]] = index.add %[[NEG]], %arg0
// CHECK: return %[[DIFF]]

// CHECK-LABEL: func.func @split_second_half
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[ZERO2:.*]] = arith.constant 0 : index
// CHECK: %[[HALF:.*]] = index.divu %arg0, %[[C2]]
// CHECK: %[[NEG_HALF:.*]] = index.sub %[[ZERO2]], %[[HALF]]
// CHECK: %[[EXTENT:.*]] = index.add %[[NEG_HALF]], %arg0
// CHECK: return %[[EXTENT]]

// CHECK-LABEL: func.func @subtract_constant
// CHECK: %[[NEG5:.*]] = index.constant -5
// CHECK: %[[EXTENT2:.*]] = index.add %arg0, %[[NEG5]]
// CHECK: return %[[EXTENT2]]

// CHECK-LABEL: func.func @floor_negative_scale
// CHECK-DAG: %[[C2B:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[ZERO4:.*]] = arith.constant 0 : index
// CHECK: %[[CEIL:.*]] = index.ceildivu %arg0, %[[C2B]]
// CHECK: %[[NEG_CEIL:.*]] = index.sub %[[ZERO4]], %[[CEIL]]
// CHECK: %[[SUM4:.*]] = index.add %[[NEG_CEIL]], %arg0
// CHECK: return %[[SUM4]]

// CHECK-LABEL: func.func @ceiling_negative_scale
// CHECK-DAG: %[[C2C:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[ZERO5:.*]] = arith.constant 0 : index
// CHECK: %[[FLOOR:.*]] = index.divu %arg0, %[[C2C]]
// CHECK: %[[NEG_FLOOR:.*]] = index.sub %[[ZERO5]], %[[FLOOR]]
// CHECK: %[[SUM5:.*]] = index.add %[[NEG_FLOOR]], %arg0
// CHECK: return %[[SUM5]]

// CHECK-LABEL: func.func @mixed_signs
// CHECK-DAG: %[[C3:.*]] = arith.constant 3 : index
// CHECK-DAG: %[[C10:.*]] = arith.constant 10 : index
// CHECK-DAG: %[[ZERO6:.*]] = arith.constant 0 : index
// CHECK: %[[PROD:.*]] = index.mul %arg0, %[[C3]]
// CHECK: %[[NEG_PROD:.*]] = index.sub %[[ZERO6]], %[[PROD]]
// CHECK: %[[SUM:.*]] = index.add %[[NEG_PROD]], %[[C10]]
// CHECK: return %[[SUM]]

// CHECK-LABEL: func.func @max_with_division
// CHECK: %[[DIV:.*]] = index.divu %arg1, %arg2
// CHECK: %[[MAX:.*]] = index.maxu %arg0, %[[DIV]]
// CHECK: return %[[MAX]]

// CHECK-LABEL: func.func @ordered_compare_with_division
// CHECK: %[[DIV2:.*]] = index.divu %arg1, %arg2
// CHECK: %[[LE:.*]] = index.cmp ule(%arg0, %[[DIV2]])
// CHECK: return %[[LE]]

// CHECK-LABEL: func.func @equality_with_subtraction
// CHECK-DAG: %[[ZERO7:.*]] = arith.constant 0 : index
// CHECK: %[[NEG_RHS:.*]] = index.sub %[[ZERO7]], %arg1
// CHECK: %[[DIFF2:.*]] = index.add %[[NEG_RHS]], %arg0
// CHECK: %[[EQ:.*]] = index.cmp eq(%[[ZERO7]], %[[DIFF2]])
// CHECK: return %[[EQ]]

// CHECK-LABEL: func.func @abs_of_symbol
// CHECK: return %arg0
