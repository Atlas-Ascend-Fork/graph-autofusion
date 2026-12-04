// Copyright (c) 2026 Huawei Technologies Co, Ltd.
// This program is free software and you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// You may refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// 四格反例，一格一个拒因（简单形态，`afir.abs` 的 `afir-abs-extension-api.mlir` 同款）：
//
//   - `@bf16_tile`：**dtype 的家族分界**。bf16 在 ODS 类型集内、reg 侧收（`RangeType` 按
//     位宽选索引），mem 侧不收（`TransDataTo5HD` 通路没有 bf16 形态）。reg 侧的正例在
//     `afir-transpose-reg-base-bf16.mlir`；本文件只钉「mem 拒」这一半。
//   - `@i32_non_nd2nd`：**perm 收窄（2026-12-04）**。i32/ui32 在 mem 档只收
//     ND2ND_ONLY（真机实证仅覆盖该形态）；本格用 3D perm 折成 021 钉「其余 perm 拒
//     收」。dtype 检查已放行，拒绝发生在 `queryLowering` 的 perm 收窄。详见下方分片
//     注释与 `Implementations/Transpose.cpp`。
//   - `@no_tmp`：**tmp 缺席**。两个包装的形参都要 tmp（mem 的摆位区 / reg 的 Gather 索引
//     缓冲），`checkTmpBuffer` 两档同判——950 上同样拒，所以本文件不做 950 的 run。
//   - `@no_maps`：**索引映射缺失**。简单形态下 maps 是可选的（memref 形态缺 maps 是
//     verifier 硬错，轮不到 capability 说话），能力层的 `hasTwoIndexingMaps` 挡。
//
// 三格都报 `no supported`——**这是上报不是兜底**：调用方（`GenerateForInductor`）按这个
// 结论决定整图回落 legacy，静默选错一条路才是事故。
//
// **横线注释行是分片标记**（`afir-broadcast-unsupported.mlir` 同款，标记长什么样见下面
// 模块之间的那几行）：select 对单个分片 fail-fast，不切开的话第二格永远走不到，计数就
// 钉不住。别名不跨片可见，descriptor 直接内联。

// RUN: not af-opt --split-input-file --afir-select-implementation --target=Ascend910B1 %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=NOSUPPORT
// 四格各报一次，计数钉住「一格一格拒、不是一票全否」。
// NOSUPPORT-COUNT-4: no supported

// dtype：mem 侧的 `isSupportedTransposeElementType` 家族分支。
module {
  func.func @bf16_tile(%input: !ascendc.local_tensor<?xbf16>, %destination: !ascendc.local_tensor<?xbf16>,
                       %tmp: !ascendc.local_tensor<?xui8>) {
    %result = afir.transpose %input outs(%destination) tmp(%tmp) {
      afir.operand_descs = [#afir.tensor_desc<axis = [0], role = <input>>],
      afir.destination_descs = [#afir.tensor_desc<axis = [0], role = <compute>>],
      afir.result_descs = [#afir.tensor_desc<axis = [0], role = <compute>>],
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>]
    } : !ascendc.local_tensor<?xbf16>, !ascendc.local_tensor<?xbf16>, !ascendc.local_tensor<?xui8>
        -> !ascendc.local_tensor<?xbf16>
    return
  }
}

// -----

// perm 收窄（2026-12-04）：i32 在 mem 档**只收 ND2ND_ONLY**——真机实证（MF3025）只覆盖
// 该形态；本分片用 3D perm `[0, 2, 1]`（折成 `TRANSPOSE_ND2ND_021`）钉「其余 perm 拒
// 收」：dtype 检查已放行（`isSupportedTransposeElementType`），拒绝发生在
// `queryLowering` 的 perm 收窄。f16 的同 perm 是正例（`afir-transpose-mem-extend.mlir`
// 的 `@kept_transpose_tile`），差异只剩 dtype。正例（i32 + ND2ND_ONLY）在
// `afir-transpose-mem-extend-i32.mlir`。收窄的依据与放开条件见
// `Implementations/Transpose.cpp` 的 `queryLowering` 注释。
module {
  func.func @i32_non_nd2nd(%input: !ascendc.local_tensor<?x?x?xi32>,
                           %destination: !ascendc.local_tensor<?x?x?xi32>,
                           %tmp: !ascendc.local_tensor<?xui8>) {
    %result = afir.transpose %input outs(%destination) tmp(%tmp) {
      afir.operand_descs = [#afir.tensor_desc<axis = [0, 1, 2],
          repeats = [#afir.expr<"16">, #afir.expr<"8">, #afir.expr<"4">],
          strides = [#afir.expr<"32">, #afir.expr<"4">, #afir.expr<"1">],
          vectorized_axis = [0, 1, 2],
          vectorized_strides = [#afir.expr<"32">, #afir.expr<"4">, #afir.expr<"1">],
          role = <input>>],
      afir.destination_descs = [#afir.tensor_desc<axis = [0, 2, 1],
          repeats = [#afir.expr<"16">, #afir.expr<"4">, #afir.expr<"8">],
          strides = [#afir.expr<"32">, #afir.expr<"4">, #afir.expr<"1">],
          vectorized_axis = [0, 2, 1],
          vectorized_strides = [#afir.expr<"32">, #afir.expr<"4">, #afir.expr<"1">],
          role = <compute>>],
      afir.result_descs = [#afir.tensor_desc<axis = [0, 2, 1],
          repeats = [#afir.expr<"16">, #afir.expr<"4">, #afir.expr<"8">],
          strides = [#afir.expr<"32">, #afir.expr<"4">, #afir.expr<"1">],
          vectorized_axis = [0, 2, 1],
          vectorized_strides = [#afir.expr<"32">, #afir.expr<"4">, #afir.expr<"1">],
          role = <compute>>],
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d2, d1)>]
    } : !ascendc.local_tensor<?x?x?xi32>, !ascendc.local_tensor<?x?x?xi32>,
        !ascendc.local_tensor<?xui8> -> !ascendc.local_tensor<?x?x?xi32>
    return
  }
}

// -----

// tmp：ODS 允许不写（`tmp(...)` 可选），调度没给就是 `checkTmpBuffer` 的 unsupported。
module {
  func.func @no_tmp(%input: !ascendc.local_tensor<?xf32>, %destination: !ascendc.local_tensor<?xf32>) {
    %result = afir.transpose %input outs(%destination) {
      afir.operand_descs = [#afir.tensor_desc<axis = [0], role = <input>>],
      afir.destination_descs = [#afir.tensor_desc<axis = [0], role = <compute>>],
      afir.result_descs = [#afir.tensor_desc<axis = [0], role = <compute>>],
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>]
    } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32> -> !ascendc.local_tensor<?xf32>
    return
  }
}

// -----

// 索引映射：descriptors 齐全、dtype 齐整，等量证明的原料缺席。
module {
  func.func @no_maps(%input: !ascendc.local_tensor<?xf32>, %destination: !ascendc.local_tensor<?xf32>,
                     %tmp: !ascendc.local_tensor<?xui8>) {
    %result = afir.transpose %input outs(%destination) tmp(%tmp) {
      afir.operand_descs = [#afir.tensor_desc<axis = [0], role = <input>>],
      afir.destination_descs = [#afir.tensor_desc<axis = [0], role = <compute>>],
      afir.result_descs = [#afir.tensor_desc<axis = [0], role = <compute>>]
    } : !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xf32>, !ascendc.local_tensor<?xui8>
        -> !ascendc.local_tensor<?xf32>
    return
  }
}
