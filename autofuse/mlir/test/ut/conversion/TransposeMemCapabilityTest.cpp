/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// i32/ui32 在 mem 档 transpose 的能力面（MF3025）：dtype 放行 + perm 收窄的 gtest 层钉子。
// lit（afir-transpose-mem-extend-i32 / -unsupported）覆盖选型与下降的端到端行为；本文件
// 直接查 `transpose.ub_ub_extend` 的 capability，把「放行」与「收窄」各自钉成一个断言：
//   - ND2ND_ONLY + i32 → Supported（prep 链先跑：kernel-body-signature 物化 canonical tiling
//     实参，loop-generate/memory-allocate 把操作数转成 local_tensor，否则 checkTransposeForm
//     的 LocalTensorType 转型到不了）；
//   - 3D 021 perm + i32 → Unsupported(UnsupportedShape)：scoping 的拒绝位。该形态的 fold
//     是成功的（021 在 21 项表内），UnsupportedShape 只能来自 perm 收窄；
//   - 同一 3D 形态 + f16 → Unsupported(MissingInformation)：dtype 条件性的差分钉——
//     scoping 只对 32 位整型生效，f16 走到 api tiling 字段检查才拒。若有人删掉收窄，
//     i32 的 reason 会翻成 MissingInformation，第二条立刻红。

#include "conversion/AFIRToAscendC/AFIRToAscendCPasses.h"
#include "conversion/AFIRToAscendC/RegisterAscendCImplementations.h"
#include "dialect/AFIR/IR/AFIR.h"
#include "dialect/AFIR/Transforms/AFIRPasses.h"
#include "target/Ascend/Capability/CapabilityQuery.h"
#include "target/Ascend/Capability/ImplementationRegistry.h"
#include "target/Ascend/TargetProfileLoader.h"

#include "ascir/Dialect/Asc/IR/Asc.h"
#include "ascir/Dialect/EmitAsc/IR/EmitAsc.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include <memory>
#include <string>

#include "gtest/gtest.h"

namespace mlir::ascend::kernel {
namespace {

constexpr llvm::StringLiteral kMemTransposeId = "transpose.ub_ub_extend";

void LoadDialects(MLIRContext &context) {
  context.getOrLoadDialect<afir::AFIRDialect>();
  context.getOrLoadDialect<ascendc::AscendCDialect>();
  context.getOrLoadDialect<func::FuncDialect>();
  context.getOrLoadDialect<memref::MemRefDialect>();
  context.getOrLoadDialect<bufferization::BufferizationDialect>();
  context.getOrLoadDialect<emitasc::EmitAscDialect>();
  context.getOrLoadDialect<scf::SCFDialect>();
  context.getOrLoadDialect<arith::ArithDialect>();
}

std::shared_ptr<const ascend::TargetProfile> CreateMemProfile() {
  llvm::raw_null_ostream diagnostic;
  auto profile = ascend::TargetProfileLoader::loadBuiltin("Ascend910B1", diagnostic);
  if (failed(profile)) {
    return nullptr;
  }
  return std::make_shared<const ascend::TargetProfile>(std::move(*profile));
}

std::unique_ptr<ascend::instruction::ImplementationRegistry> CreateRegistry(MLIRContext &context) {
  auto registry = std::make_unique<ascend::instruction::ImplementationRegistry>(context);
  if (failed(registerAscendCImplementations(*registry)) || failed(registry->freeze())) {
    return nullptr;
  }
  return registry;
}

// i32 的 2D ND2ND_ONLY 正格（与 lit afir-transpose-mem-extend-i32.mlir 同一张图）：
// GM 入参 + canonical kernel ABI 声明（api_tiling_fields），经 prep 链后操作数为 local_tensor。
// i32 的 2D ND2ND_ONLY 正格（与 lit afir-transpose-mem-extend-i32.mlir 同一张图）：
// GM 入参 + canonical kernel ABI 声明（api_tiling_fields）。长 IR 放命名空间作用域——
// CodeCheck 的超大函数（NBNC）按函数体计，百行字面量放函数内会被计入。
constexpr llvm::StringLiteral kND2NDOnlyModule = R"MLIR(
#axes2d = #afir.asc_graph<
  tiling_key = 0,
  axes = [<id = 0, name = "b", axis_type = Original, size = #afir.expr<"1024">, split_pair_other_id = 0>,
          <id = 1, name = "w", axis_type = Original, size = #afir.expr<"8">, split_pair_other_id = 1>,
          <id = 2, name = "bt", axis_type = TileInner, size = #afir.expr<"bt_size">, from = [0],
           split_pair_other_id = 5>,
          <id = 3, name = "bTB", axis_type = BlockOuter,
           size = #afir.expr<"Ceiling((Ceiling((1024 / (bt_size))) / (bTb_size)))">, from = [5],
           split_pair_other_id = 4>,
          <id = 4, name = "bTb", axis_type = BlockInner, size = #afir.expr<"bTb_size">, from = [5],
           split_pair_other_id = 3>,
          <id = 5, name = "bT", axis_type = TileOuter, size = #afir.expr<"Ceiling((1024 / (bt_size)))">,
           from = [0], split_pair_other_id = 2>],
  type = Compute,
  size_var = [#afir.expr<"bt_size">, #afir.expr<"bTb_size">]>

#gm2d = #afir.tensor_desc<axis = [0, 1],
    repeats = [#afir.expr<"1024">, #afir.expr<"8">],
    strides = [#afir.expr<"8">, #afir.expr<"1">], role = <input>>
#src2d = #afir.tensor_desc<axis = [3, 4, 2, 1],
    repeats = [#afir.expr<"(1024 / (bTb_size * bt_size))">, #afir.expr<"bTb_size">, #afir.expr<"bt_size">,
               #afir.expr<"8">],
    strides = [#afir.expr<"(8 * bTb_size * bt_size)">, #afir.expr<"(8 * bt_size)">, #afir.expr<"8">,
               #afir.expr<"1">],
    vectorized_axis = [2, 1],
    vectorized_strides = [#afir.expr<"8">, #afir.expr<"1">],
    role = <compute>>
#dst2d = #afir.tensor_desc<axis = [3, 4, 1, 2],
    repeats = [#afir.expr<"(1024 / (bTb_size * bt_size))">, #afir.expr<"bTb_size">, #afir.expr<"8">,
               #afir.expr<"bt_size">],
    strides = [#afir.expr<"(8 * bTb_size * bt_size)">, #afir.expr<"(8 * bt_size)">, #afir.expr<"bt_size">,
               #afir.expr<"1">],
    vectorized_axis = [1, 2],
    vectorized_strides = [#afir.expr<"bt_size">, #afir.expr<"1">],
    role = <compute>>

func.func private @i32_nd2nd_only(
    %input: memref<1024x8xi32> {afir.kernel_arg = #afir.kernel_arg<role = input, index = 0>,
                                afir.buffer_desc = #afir.buffer_desc<space = <gm>, size_bytes_expr = <"32768">,
                                                                     life_time_axis_id = -1>}) attributes {
  afir.arg_descs = [#gm2d],
  afir.asc_graph = #axes2d,
  afir.api_tiling_fields = [{field = "transpose_tilingData_0", type = "ConfusionTransposeTiling",
                             fields = ["param0", "param1", "param2", "param3", "param4", "param5",
                                       "param6", "param7", "param8", "param9", "param10", "param11"]}],
  afir.function_role = #afir.function_role<kernel_body>
} {
  %tile = afir.tiling_param "bt_size" : index
  %block = afir.tiling_param "bTb_size" : index
  %outer = afir.symbolic_eval %block, %tile {expr = #afir.expr<"(1024 / (__arg0 * __arg1))">}
      : (index, index) -> index
  %src = memref.alloc(%outer, %block, %tile) {
      afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0,
                                           size_from_resource = true, life_time_axis_id = -1>}
      : memref<?x?x?x8xi32>
  %dst = memref.alloc(%outer, %block, %tile) {
      afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 0, reuse_id = 0, slot_count = 1,
                                           queue_depth = 2, size_from_resource = true,
                                           life_time_axis_id = -1>}
      : memref<?x?x8x?xi32>
  %tmp = memref.alloc(%tile) {
      afir.buffer_desc = #afir.buffer_desc<space = <ub>, buffer_id = 1, reuse_id = 0,
                                           size_from_resource = true, life_time_axis_id = -1>}
      : memref<?xui8>
  %loaded = afir.load %input outs(%src) {
    afir.destination_descs = [#src2d],
    afir.operand_descs = [#gm2d],
    afir.result_descs = [#src2d],
    afir.sched = #afir.sched<axis = [3, 4, 2, 1], loop_axis = 4>,
    indexing_maps = [affine_map<(d0, d1, d2, d3, d4) -> (d0, d1)>,
                     affine_map<(d0, d1, d2, d3, d4) -> (d2, d3, d4, d1)>]
  } : memref<1024x8xi32>, memref<?x?x?x8xi32> -> memref<?x?x?x8xi32>
  %result = afir.transpose %loaded outs(%dst) tmp(%tmp) {
    afir.operand_descs = [#src2d],
    afir.destination_descs = [#dst2d],
    afir.result_descs = [#dst2d],
    afir.sched = #afir.sched<axis = [3, 4, 2, 1], loop_axis = 4>,
    indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                     affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>],
    api_tiling_field = "transpose_tilingData_0"
  } : memref<?x?x?x8xi32>, memref<?x?x8x?xi32>, memref<?xui8> -> memref<?x?x8x?xi32>
  return
}
)MLIR";

OwningOpRef<ModuleOp> ParseND2NDOnlyTranspose(MLIRContext &context) {
  return parseSourceString<ModuleOp>(kND2NDOnlyModule, &context);
}

// 3D 021 perm 的最小格（与 lit afir-transpose-unsupported 的 @i32_non_nd2nd 同一张图）：
// 操作数直接就是 local_tensor，capability 查询无需 prep 链；不写 api_tiling_field——
// i32 的拒绝位在 perm 收窄（先于字段检查），f16 则走到字段检查（MissingInformation），
// 两条 reason 的差分就是收窄的 dtype 条件性钉子。
// 3D 021 perm 的模板（与 lit afir-transpose-unsupported 的 @i32_non_nd2nd 同一张图）：
// {TYPE} 占位符替换为元素类型拼写。操作数直接就是 local_tensor，capability 查询无需
// prep 链；不写 api_tiling_field——i32 的拒绝位在 perm 收窄（先于字段检查），f16 则走到
// 字段检查（MissingInformation），两条 reason 的差分就是收窄的 dtype 条件性钉子。
constexpr llvm::StringLiteral kNonND2NDTemplate = R"MLIR(module {
  func.func @non_nd2nd(%input: !ascendc.local_tensor<?x?x?x{TYPE}>,
                       %destination: !ascendc.local_tensor<?x?x?x{TYPE}>,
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
    } : !ascendc.local_tensor<?x?x?x{TYPE}>, !ascendc.local_tensor<?x?x?x{TYPE}>,
        !ascendc.local_tensor<?xui8> -> !ascendc.local_tensor<?x?x?x{TYPE}>
    return
  }
}
)MLIR";
constexpr llvm::StringLiteral kTypePlaceholder = "{TYPE}";

OwningOpRef<ModuleOp> ParseNonND2NDTranspose(MLIRContext &context, llvm::StringRef elementType) {
  std::string ir = kNonND2NDTemplate.str();
  size_t position = ir.find(kTypePlaceholder.str());
  while (position != std::string::npos) {
    ir.replace(position, kTypePlaceholder.size(), elementType);
    position = ir.find(kTypePlaceholder.str(), position + elementType.size());
  }
  return parseSourceString<ModuleOp>(ir, &context);
}

const ascend::instruction::Candidate *FindMemCandidate(const ascend::instruction::Candidates &candidates) {
  for (const auto &candidate : candidates.getAll()) {
    if (candidate.key.id.value == kMemTransposeId) {
      return &candidate;
    }
  }
  return nullptr;
}

afir::TransposeOp FindTranspose(ModuleOp module) {
  afir::TransposeOp found;
  module->walk([&](afir::TransposeOp op) { found = op; });
  return found;
}

TEST(TransposeMemCapabilityTest, SupportsITensorForND2NDOnlyPermutation) {
  MLIRContext context;
  LoadDialects(context);
  auto registry = CreateRegistry(context);
  ASSERT_TRUE(registry);
  auto target = CreateMemProfile();
  ASSERT_TRUE(target);

  OwningOpRef<ModuleOp> module = ParseND2NDOnlyTranspose(context);
  ASSERT_TRUE(module);

  // prep 链与 lit 的 RUN 相同：tiling 实参物化 + 循环/资源（操作数转 local_tensor）。
  PassManager passManager(&context);
  passManager.addPass(createAFIRKernelBodySignaturePass());
  passManager.addPass(afir::createAFIRMaterializeTilingParamsPass());
  passManager.addPass(createAscendCLoopGeneratePass());
  passManager.addPass(createAFIRMemoryAllocatePass());
  ASSERT_TRUE(succeeded(passManager.run(*module)));

  afir::TransposeOp transpose = FindTranspose(*module);
  ASSERT_TRUE(transpose);
  ascend::instruction::CapabilityQuery query(*registry);
  auto candidates = query.queryLowering(transpose, ascend::instruction::QueryContext{*target});
  ASSERT_TRUE(succeeded(candidates));
  const auto *memCandidate = FindMemCandidate(*candidates);
  ASSERT_NE(memCandidate, nullptr);
  EXPECT_EQ(memCandidate->support.getState(), ascend::instruction::SupportState::Supported);
}

TEST(TransposeMemCapabilityTest, RejectsITensorForNonND2NDPermutation) {
  MLIRContext context;
  LoadDialects(context);
  auto registry = CreateRegistry(context);
  ASSERT_TRUE(registry);
  auto target = CreateMemProfile();
  ASSERT_TRUE(target);

  OwningOpRef<ModuleOp> module = ParseNonND2NDTranspose(context, "i32");
  ASSERT_TRUE(module);
  afir::TransposeOp transpose = FindTranspose(*module);
  ASSERT_TRUE(transpose);

  ascend::instruction::CapabilityQuery query(*registry);
  auto candidates = query.queryLowering(transpose, ascend::instruction::QueryContext{*target});
  ASSERT_TRUE(succeeded(candidates));
  const auto *memCandidate = FindMemCandidate(*candidates);
  ASSERT_NE(memCandidate, nullptr);
  EXPECT_EQ(memCandidate->support.getState(), ascend::instruction::SupportState::Unsupported);
  // 021 在 21 项 perm 表内、descriptor/maps/dtype 均过——UnsupportedShape 只能来自
  // perm 收窄（i32/ui32 的 mem 档仅收 ND2ND_ONLY）。
  EXPECT_EQ(memCandidate->support.getReason(), ascend::instruction::CapabilityReason::UnsupportedShape);
}

TEST(TransposeMemCapabilityTest, NonND2NDRejectionIsConditionalOnIntegerElementType) {
  MLIRContext context;
  LoadDialects(context);
  auto registry = CreateRegistry(context);
  ASSERT_TRUE(registry);
  auto target = CreateMemProfile();
  ASSERT_TRUE(target);

  // 同一张 3D 图换成 f16：收窄不适用，拒绝发生在 api tiling 字段检查。
  OwningOpRef<ModuleOp> module = ParseNonND2NDTranspose(context, "f16");
  ASSERT_TRUE(module);
  afir::TransposeOp transpose = FindTranspose(*module);
  ASSERT_TRUE(transpose);

  ascend::instruction::CapabilityQuery query(*registry);
  auto candidates = query.queryLowering(transpose, ascend::instruction::QueryContext{*target});
  ASSERT_TRUE(succeeded(candidates));
  const auto *memCandidate = FindMemCandidate(*candidates);
  ASSERT_NE(memCandidate, nullptr);
  EXPECT_EQ(memCandidate->support.getState(), ascend::instruction::SupportState::Unsupported);
  EXPECT_EQ(memCandidate->support.getReason(), ascend::instruction::CapabilityReason::MissingInformation);
}

}  // namespace
}  // namespace mlir::ascend::kernel
