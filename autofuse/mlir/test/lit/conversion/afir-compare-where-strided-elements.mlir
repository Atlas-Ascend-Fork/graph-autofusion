// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: af-opt --afir-to-ascendc-pipeline --cse --target=Ascend910B1 %s | FileCheck %s
// unaligned 变体改的 `#f32_strided` 被 le 与 where 共用，两条用例各自成文件，分别核对拒收的是哪一个 op。
// RUN: sed '/^#f32_strided = /,+1s/<"8">/<"4">/; /^  func.func @where_scalar_strided_f32/,/^  }$/d' %s > %t.le_unaligned.mlir
// RUN: not af-opt --afir-select-implementation --target=Ascend910B1 %t.le_unaligned.mlir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=REJECT_LE
// RUN: sed '/^#f32_strided = /,+1s/<"8">/<"4">/; /^  func.func @le_scalar_strided_f32/,/^  }$/d' %s > %t.where_unaligned.mlir
// RUN: not af-opt --afir-select-implementation --target=Ascend910B1 %t.where_unaligned.mlir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=REJECT_WHERE
// RUN: sed '/^  func.func @le_scalar_strided_f32/,/^  }$/d; s/afir.where/afir.clip_by_value/; s/64xui8/32xf32/g; s/vectorized_strides = \[<"32">, <"0">\]/vectorized_strides = [<"16">, <"0">]/' \
// RUN:   %s > %t.clip_unequal.mlir
// RUN: not af-opt --afir-select-implementation --target=Ascend910B1 %t.clip_unequal.mlir 2>&1 \
// RUN:   | FileCheck %s --check-prefix=REJECT_CLIP
// REJECT_LE: 'afir.le' op has no supported Ascend implementation
// REJECT_WHERE: 'afir.where' op has no supported Ascend implementation
// REJECT_CLIP: 'afir.clip_by_value' op has no supported Ascend implementation

#f32_strided = #afir.tensor_desc<axis = [0, 1], repeats = [<"2">, <"1">], strides = [<"1">, <"0">],
  vectorized_axis = [0, 1], vectorized_strides = [<"8">, <"0">], role = <compute>>
#ui8_strided = #afir.tensor_desc<axis = [0, 1], repeats = [<"2">, <"1">], strides = [<"1">, <"0">],
  vectorized_axis = [0, 1], vectorized_strides = [<"32">, <"0">], role = <compute>>
#scalar_desc = #afir.tensor_desc<role = <compute>>

module {
  func.func @le_scalar_strided_f32(%src: !ascendc.local_tensor<16xf32>, %scalar: f32,
                                   %dst: !ascendc.local_tensor<64xui8>,
                                   %tmp: !ascendc.local_tensor<128xui8>) -> !ascendc.local_tensor<64xui8> {
    %r = afir.le %src, %scalar outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#f32_strided, #scalar_desc],
      afir.destination_descs = [#ui8_strided],
      afir.result_descs = [#ui8_strided]
    } : (!ascendc.local_tensor<16xf32>, f32), !ascendc.local_tensor<64xui8>, !ascendc.local_tensor<128xui8>
        -> !ascendc.local_tensor<64xui8>
    return %r : !ascendc.local_tensor<64xui8>
  }

  func.func @where_scalar_strided_f32(%cond: !ascendc.local_tensor<64xui8>, %scalar: f32,
                                      %rhs: !ascendc.local_tensor<16xf32>, %dst: !ascendc.local_tensor<16xf32>,
                                      %tmp: !ascendc.local_tensor<128xui8>) -> !ascendc.local_tensor<16xf32> {
    %r = afir.where %cond, %scalar, %rhs outs(%dst) tmp(%tmp) {
      afir.operand_descs = [#ui8_strided, #scalar_desc, #f32_strided],
      afir.destination_descs = [#f32_strided],
      afir.result_descs = [#f32_strided]
    } : (!ascendc.local_tensor<64xui8>, f32, !ascendc.local_tensor<16xf32>), !ascendc.local_tensor<16xf32>,
        !ascendc.local_tensor<128xui8> -> !ascendc.local_tensor<16xf32>
    return %r : !ascendc.local_tensor<16xf32>
  }
}

// CHECK-LABEL: func.func @le_scalar_strided_f32
// CHECK-SAME: (%{{[^:]+}}: !ascendc.local_tensor<16xf32>, %{{[^:]+}}: f32, %[[DST:[^:]+]]: !ascendc.local_tensor<64xui8>
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: scf.for
// CHECK: ascendc.local_tensor.subindex
// CHECK: ascendc.local_tensor.subindex
// CHECK: ascendc.compare_scalar_extend_contiguous{{.*}}%[[C1]]
// CHECK-NOT: afir.le
// CHECK: return %[[DST]] : !ascendc.local_tensor<64xui8>

// CHECK-LABEL: func.func @where_scalar_strided_f32
// CHECK-SAME: (%{{[^:]+}}: !ascendc.local_tensor<64xui8>, %{{[^:]+}}: f32, %{{[^:]+}}: !ascendc.local_tensor<16xf32>, %[[DST:[^:]+]]: !ascendc.local_tensor<16xf32>
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: scf.for
// CHECK: ascendc.local_tensor.subindex
// CHECK: ascendc.local_tensor.subindex
// CHECK: ascendc.local_tensor.subindex
// CHECK: ascendc.where_contiguous{{.*}}%[[C1]]
// CHECK-NOT: afir.where
// CHECK: return %[[DST]] : !ascendc.local_tensor<16xf32>
