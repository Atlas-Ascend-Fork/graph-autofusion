// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// 同宽视图的约束不因结果是 `ui8` 掩码而放开：行距相等照常整窗下降，行距不等仍然拒收。
// 逐元素回退只给操作数与目的地元素位宽不等的视图（`afir-compare-where-strided-elements.mlir`）。
// `logical_and` 走 mem 侧，`where` 的 `ui8` 数据只有 reg 侧支持。
// RUN: sed -E '/^  func.func @(logical_and_ui8_unequal|where_ui8_(equal|unequal))\(/,/^  }$/d' %s > %t.and.mlir
// RUN: sed -E '/^  func.func @(logical_and_ui8_(equal|unequal)|where_ui8_unequal)\(/,/^  }$/d' %s > %t.where.mlir
// RUN: sed -E '/^  func.func @(logical_and_ui8_equal|where_ui8_(equal|unequal))\(/,/^  }$/d' %s > %t.and_unequal.mlir
// RUN: sed -E '/^  func.func @(logical_and_ui8_(equal|unequal)|where_ui8_equal)\(/,/^  }$/d' %s > %t.where_unequal.mlir
// RUN: af-opt --afir-to-ascendc-pipeline --cse --target=Ascend910B1 %t.and.mlir | FileCheck %s --check-prefix=AND
// RUN: af-opt --afir-to-ascendc-pipeline --cse --target=Ascend950DT_950x %t.where.mlir | FileCheck %s --check-prefix=WHERE
// RUN: not af-opt --afir-select-implementation --target=Ascend910B1 %t.and_unequal.mlir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=REJECT_AND
// RUN: not af-opt --afir-select-implementation --target=Ascend950DT_950x %t.where_unequal.mlir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=REJECT_WHERE

// 两个元素铺在 padded 的一行上：行距 32 个或 64 个 `ui8`，最后一个向量化的 stride 为 0。
#ui8_pitch32 = #afir.tensor_desc<axis = [0, 1], repeats = [<"2">, <"1">], strides = [<"1">, <"0">],
  vectorized_axis = [0, 1], vectorized_strides = [<"32">, <"0">], role = <compute>>
#ui8_pitch64 = #afir.tensor_desc<axis = [0, 1], repeats = [<"2">, <"1">], strides = [<"1">, <"0">],
  vectorized_axis = [0, 1], vectorized_strides = [<"64">, <"0">], role = <compute>>

module {
  func.func @logical_and_ui8_unequal(%lhs: !ascendc.local_tensor<128xui8>, %rhs: !ascendc.local_tensor<64xui8>,
                                     %destination: !ascendc.local_tensor<64xui8>,
                                     %tmp: !ascendc.local_tensor<128xui8>) -> !ascendc.local_tensor<64xui8> {
    %r = afir.logical_and %lhs, %rhs outs(%destination) tmp(%tmp) {
      afir.operand_descs = [#ui8_pitch64, #ui8_pitch32],
      afir.destination_descs = [#ui8_pitch32],
      afir.result_descs = [#ui8_pitch32]
    } : (!ascendc.local_tensor<128xui8>, !ascendc.local_tensor<64xui8>), !ascendc.local_tensor<64xui8>,
        !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<64xui8>
    return %r : !ascendc.local_tensor<64xui8>
  }

  // reg-base Where 不接收 tmp buffer。
  func.func @where_ui8_unequal(%condition: !ascendc.local_tensor<128xui8>, %lhs: !ascendc.local_tensor<64xui8>,
                               %rhs: !ascendc.local_tensor<64xui8>,
                               %destination: !ascendc.local_tensor<64xui8>) -> !ascendc.local_tensor<64xui8> {
    %r = afir.where %condition, %lhs, %rhs outs(%destination) {
      afir.operand_descs = [#ui8_pitch64, #ui8_pitch32, #ui8_pitch32],
      afir.destination_descs = [#ui8_pitch32],
      afir.result_descs = [#ui8_pitch32]
    } : (!ascendc.local_tensor<128xui8>, !ascendc.local_tensor<64xui8>, !ascendc.local_tensor<64xui8>),
        !ascendc.local_tensor<64xui8> -> !ascendc.local_tensor<64xui8>
    return %r : !ascendc.local_tensor<64xui8>
  }

  func.func @logical_and_ui8_equal(%lhs: !ascendc.local_tensor<64xui8>, %rhs: !ascendc.local_tensor<64xui8>,
                                   %destination: !ascendc.local_tensor<64xui8>,
                                   %tmp: !ascendc.local_tensor<128xui8>) -> !ascendc.local_tensor<64xui8> {
    %r = afir.logical_and %lhs, %rhs outs(%destination) tmp(%tmp) {
      afir.operand_descs = [#ui8_pitch32, #ui8_pitch32],
      afir.destination_descs = [#ui8_pitch32],
      afir.result_descs = [#ui8_pitch32]
    } : (!ascendc.local_tensor<64xui8>, !ascendc.local_tensor<64xui8>), !ascendc.local_tensor<64xui8>,
        !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<64xui8>
    return %r : !ascendc.local_tensor<64xui8>
  }

  func.func @where_ui8_equal(%condition: !ascendc.local_tensor<64xui8>, %lhs: !ascendc.local_tensor<64xui8>,
                             %rhs: !ascendc.local_tensor<64xui8>,
                             %destination: !ascendc.local_tensor<64xui8>) -> !ascendc.local_tensor<64xui8> {
    %r = afir.where %condition, %lhs, %rhs outs(%destination) {
      afir.operand_descs = [#ui8_pitch32, #ui8_pitch32, #ui8_pitch32],
      afir.destination_descs = [#ui8_pitch32],
      afir.result_descs = [#ui8_pitch32]
    } : (!ascendc.local_tensor<64xui8>, !ascendc.local_tensor<64xui8>, !ascendc.local_tensor<64xui8>),
        !ascendc.local_tensor<64xui8> -> !ascendc.local_tensor<64xui8>
    return %r : !ascendc.local_tensor<64xui8>
  }
}

// AND-LABEL: func.func @logical_and_ui8_equal
// AND: ascendc.logical_and_extend
// AND-NOT: scf.for
// AND-NOT: afir.logical_and
// WHERE-LABEL: func.func @where_ui8_equal
// WHERE: ascendc.where_contiguous_reg_base
// WHERE-NOT: scf.for
// WHERE-NOT: afir.where
// REJECT_AND: 'afir.logical_and' op has no supported Ascend implementation
// REJECT_WHERE: 'afir.where' op has no supported Ascend implementation
