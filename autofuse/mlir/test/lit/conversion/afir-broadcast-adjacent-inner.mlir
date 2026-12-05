// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt --afir-to-ascendc-pipeline --target=Ascend910B1 %s | FileCheck %s
// RUN: sed -e '/repeats = .*"4"/s/"2">\],/"1">],/' -e '/strides = .*"32"/s/"1">\],/"0">],/' %s > %t.singleton.mlir
// RUN: af-opt --afir-to-ascendc-pipeline --target=Ascend910B1 %t.singleton.mlir | FileCheck %s
//
// Each scalar expands to a [4, 2] slice with an eight-element row pitch.
// The physical slices form a [2, 32] destination for one broadcast.
#src = #afir.tensor_desc<axis = [0, 1, 2],
                         repeats = [#afir.expr<"2">, #afir.expr<"1">, #afir.expr<"1">],
                         strides = [#afir.expr<"1">, #afir.expr<"0">, #afir.expr<"0">],
                         vectorized_axis = [0, 1, 2],
                         vectorized_strides = [#afir.expr<"1">, #afir.expr<"0">, #afir.expr<"0">],
                         role = <compute>>
#dst = #afir.tensor_desc<axis = [0, 1, 2],
                         repeats = [#afir.expr<"2">, #afir.expr<"4">, #afir.expr<"2">],
                         strides = [#afir.expr<"32">, #afir.expr<"8">, #afir.expr<"1">],
                         vectorized_axis = [0, 1, 2],
                         vectorized_strides = [#afir.expr<"32">, #afir.expr<"8">, #afir.expr<"1">],
                         role = <compute>>

module {
  func.func @broadcast_adjacent_inner(%src: !ascendc.local_tensor<?xf32>, %dst: !ascendc.local_tensor<?xf32>,
                                    %tmp: !ascendc.local_tensor<?xui8>) {
    %result = afir.broadcast %src outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#src],
      afir.destination_descs = [#dst],
      afir.result_descs = [#dst]
    } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xui8>
        -> !ascendc.local_tensor<?xf32>
    return
  }
}

// CHECK-LABEL: func.func @broadcast_adjacent_inner
// CHECK-NOT: scf.for
// CHECK: ascendc.broadcast_dim3
// CHECK-NOT: afir.broadcast
