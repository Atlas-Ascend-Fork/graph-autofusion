/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dialect/AFIR/IR/AFIR.h"
#include "dialect/AFIR/Transforms/AFIRPasses.h"

#include <string>

#include "gtest/gtest.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Index/IR/IndexOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace mlir::afir {
namespace {

struct LoweringResult {
  bool failed = false;
  std::string text;
  std::string diagnostics;
};

// 跑与 `af-opt --afir-verify-symbolic-safety --afir-lower-symbolic --afir-verify-no-symbolic-eval`
// 等价的流水线。失败时诊断文本留在 diagnostics，成功时 text 是下降后的 IR。
// `skipSafety` 模拟 conversion 路径：那里没有 safety 前置，直接由 pattern 守卫兜底。
LoweringResult RunLowering(const std::string &ir, bool skipSafety = false) {
  LoweringResult result;
  MLIRContext context;
  context.loadDialect<AFIRDialect, func::FuncDialect, arith::ArithDialect, index::IndexDialect, math::MathDialect>();
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(ir, &context);
  if (!module) {
    result.failed = true;
    result.diagnostics = "failed to parse the test module";
    return result;
  }
  PassManager pipeline(&context);
  if (!skipSafety) {
    pipeline.addPass(createAFIRVerifySymbolicSafetyPass());
  }
  pipeline.addPass(createAFIRLowerSymbolicPass());
  pipeline.addPass(createAFIRVerifyNoSymbolicEvalPass());
  ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diagnostic) {
    result.diagnostics += diagnostic.str();
    return success();
  });
  result.failed = failed(pipeline.run(module.get()));
  llvm::raw_string_ostream stream(result.text);
  module->print(stream);
  return result;
}

constexpr const char *kBinding = ", afir.axis_binding = #afir.axis_binding<axis = 0, role = axis_size>";

std::string F64Module(const std::string &expr) {
  return std::string(
             "module {\n  func.func @t(%arg0: f64, %arg1: f64) -> f64 {\n"
             "    %r = afir.symbolic_eval %arg0, %arg1 {expr = #afir.expr<\"") +
         expr + "\">, safety_verified} : (f64, f64) -> f64\n" + "    return %r : f64\n  }\n}\n";
}

std::string UnaryModule(const std::string &expr, const std::string &extraAttrs = "") {
  return std::string(
             "module {\n  func.func @t(%arg0: index) -> index {\n"
             "    %r = afir.symbolic_eval %arg0 {expr = #afir.expr<\"") +
         expr + "\">, overflow_checked" + extraAttrs + kBinding + "} : (index) -> index\n" +
         "    return %r : index\n  }\n}\n";
}

std::string BinaryModule(const std::string &expr, const std::string &extraAttrs = "",
                         const std::string &resultType = "index") {
  return std::string("module {\n  func.func @t(%arg0: index, %arg1: index) -> ") + resultType + " {\n" +
         "    %r = afir.symbolic_eval %arg0, %arg1 {expr = #afir.expr<\"" + expr + "\">, overflow_checked" +
         extraAttrs + kBinding + "} : (index, index) -> " + resultType + "\n    return %r : " + resultType +
         "\n  }\n}\n";
}

TEST(SymbolicLoweringTest, LowersSubtractionIntoRingSubtract) {
  LoweringResult result = RunLowering(BinaryModule("(__arg0 - __arg1)"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.sub"), std::string::npos);
  EXPECT_NE(result.text.find("index.add"), std::string::npos);
  EXPECT_EQ(result.text.find("afir.symbolic_eval"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersSplitSecondHalfLength) {
  LoweringResult result = RunLowering(UnaryModule("(__arg0 - Floor((Rational(1 , 2) * __arg0)))"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.divu"), std::string::npos);
  EXPECT_NE(result.text.find("index.sub"), std::string::npos);
  EXPECT_NE(result.text.find("index.add"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersSubtractConstantAsNegativeAddend) {
  LoweringResult result = RunLowering(UnaryModule("(-5 + __arg0)"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.constant -5"), std::string::npos);
  EXPECT_NE(result.text.find("index.add"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersNegativeFloorScaleWithCeilingDivision) {
  // `floor(-y) = -ceil(y)`：负系数翻转取整方向。裸的负缩放整体为负、会被门禁自检
  // 拒绝，所以嵌进 `a + floor(-a/2)`（= ceil(a/2) ≥ 0）验证翻转机制本身。
  LoweringResult result = RunLowering(UnaryModule("(Floor((Rational(-1 , 2) * __arg0)) + __arg0)"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.ceildivu"), std::string::npos);
  EXPECT_NE(result.text.find("index.sub"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersNegativeCeilingScaleWithFloorDivision) {
  // `ceil(-y) = -floor(y)`：同上，嵌进 `a + ceil(-a/2)`（对 a ≥ 0 恒非负）验证。
  LoweringResult result = RunLowering(UnaryModule("(Ceiling((Rational(-1 , 2) * __arg0)) + __arg0)"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.divu"), std::string::npos);
  EXPECT_NE(result.text.find("index.sub"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersMixedSignSum) {
  LoweringResult result = RunLowering(UnaryModule("(10 - (3 * __arg0))"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.mul"), std::string::npos);
  EXPECT_NE(result.text.find("index.sub"), std::string::npos);
  EXPECT_NE(result.text.find("index.add"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersConstantDenominatorWithoutSymbolFactors) {
  LoweringResult result = RunLowering(UnaryModule("Ceiling((Rational(1 , 3) * __arg0))"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.ceildivu"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersProductOfSymbols) {
  LoweringResult result = RunLowering(BinaryModule("(__arg0 * __arg1)"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.mul"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersRemainder) {
  LoweringResult result = RunLowering(BinaryModule("Mod(__arg0, __arg1)", ", positive_args = array<i64: 1>"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.remu"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersMaximumOfDivision) {
  const std::string ir =
      "module {\n  func.func @t(%arg0: index, %arg1: index, %arg2: index) -> index {\n"
      "    %r = afir.symbolic_eval %arg0, %arg1, %arg2 {expr = #afir.expr<\"Max(__arg0, (__arg1 / (__arg2)))\">, "
      "overflow_checked, positive_args = array<i64: 2>" +
      std::string(kBinding) + "} : (index, index, index) -> index\n    return %r : index\n  }\n}\n";
  LoweringResult result = RunLowering(ir);
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.divu"), std::string::npos);
  EXPECT_NE(result.text.find("index.maxu"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersOrderedCompareOfDivision) {
  const std::string ir =
      "module {\n  func.func @t(%arg0: index, %arg1: index, %arg2: index) -> i1 {\n"
      "    %r = afir.symbolic_eval %arg0, %arg1, %arg2 {expr = #afir.expr<\"ExpectLe(__arg0, (__arg1 / (__arg2)))\">, "
      "overflow_checked, positive_args = array<i64: 2>" +
      std::string(kBinding) + "} : (index, index, index) -> i1\n    return %r : i1\n  }\n}\n";
  LoweringResult result = RunLowering(ir);
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.divu"), std::string::npos);
  EXPECT_NE(result.text.find("cmp ule"), std::string::npos);
}

TEST(SymbolicLoweringTest, AllowsEqualityOfSubtraction) {
  LoweringResult result = RunLowering(BinaryModule("ExpectEq((__arg0 - __arg1), 0)", "", "i1"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("cmp eq"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersAbsOfNonNegativeSymbol) {
  LoweringResult result = RunLowering(UnaryModule("Abs(__arg0)"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_EQ(result.text.find("afir.symbolic_eval"), std::string::npos);
}

TEST(SymbolicLoweringTest, RejectsSubtractionWithoutAxisBinding) {
  // 不带 afir.axis_binding 的减法必须被门禁拒绝。
  const std::string ir =
      "module {\n  func.func @t(%arg0: index, %arg1: index) -> index {\n"
      "    %r = afir.symbolic_eval %arg0, %arg1 {expr = #afir.expr<\"(__arg0 - __arg1)\">, "
      "overflow_checked} : (index, index) -> index\n    return %r : index\n  }\n}\n";
  LoweringResult result = RunLowering(ir);
  EXPECT_TRUE(result.failed);
  EXPECT_NE(result.diagnostics.find("carries no non-negative declaration"), std::string::npos) << result.diagnostics;
}

TEST(SymbolicLoweringTest, RejectsSubtractionFedIntoUnsignedDivision) {
  LoweringResult result = RunLowering(BinaryModule("Ceiling(((__arg0 - __arg1) * Rational(1 , 2)))"));
  EXPECT_TRUE(result.failed);
  EXPECT_NE(result.diagnostics.find("division numerator may be negative"), std::string::npos) << result.diagnostics;
}

TEST(SymbolicLoweringTest, RejectsAbsOfDifference) {
  LoweringResult result = RunLowering(BinaryModule("Abs((__arg0 - __arg1))"));
  EXPECT_TRUE(result.failed);
  EXPECT_NE(result.diagnostics.find("absolute value operand may be negative"), std::string::npos) << result.diagnostics;
}

TEST(SymbolicLoweringTest, AllowsInequalityOfSubtraction) {
  LoweringResult result = RunLowering(BinaryModule("ExpectNe((__arg0 - __arg1), 0)", "", "i1"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("cmp ne"), std::string::npos);
}

TEST(SymbolicLoweringTest, RejectsRemainderOfSubtraction) {
  LoweringResult result =
      RunLowering(BinaryModule("Mod((__arg0 - __arg1), __arg0)", ", positive_args = array<i64: 0>"));
  EXPECT_TRUE(result.failed);
  EXPECT_NE(result.diagnostics.find("unsigned remainder operand may be negative"), std::string::npos)
      << result.diagnostics;
}

TEST(SymbolicLoweringTest, LowersFloorOfSubtractionAsRingIdentity) {
  // floor 对整数是恒等：无除法介入，减法只出现在环运算里，靠门禁标记放行。
  LoweringResult result = RunLowering(BinaryModule("Floor((__arg0 - __arg1))"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.sub"), std::string::npos);
  EXPECT_NE(result.text.find("index.add"), std::string::npos);
  EXPECT_EQ(result.text.find("index.divu"), std::string::npos);
  EXPECT_EQ(result.text.find("index.ceildivu"), std::string::npos);
}

TEST(SymbolicLoweringTest, RejectsSubtractionInDivisionDenominator) {
  // standalone 路径里 safety 会先拒绝（倒数分母证不出正性）；这里跳过 safety，
  // 模拟 conversion 路径，验证 lowerer 自己的分母守卫。
  LoweringResult result =
      RunLowering(BinaryModule("(__arg0 / ((__arg1 - __arg0)))", ", safety_verified"), /*skipSafety=*/true);
  EXPECT_TRUE(result.failed);
  EXPECT_NE(result.diagnostics.find("division denominator may be negative"), std::string::npos) << result.diagnostics;
}

TEST(SymbolicLoweringTest, LowersMinimum) {
  LoweringResult result = RunLowering(BinaryModule("Min(__arg0, __arg1)"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.minu"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersLessThan) {
  LoweringResult result = RunLowering(BinaryModule("ExpectLt(__arg0, __arg1)", "", "i1"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("cmp ult"), std::string::npos);
}

TEST(SymbolicLoweringTest, F64SubtractionIsNotGated) {
  // f64 剖面走浮点运算，负数天然支持：减法不需要 axis_binding，也不该被门禁拒绝。
  LoweringResult result = RunLowering(F64Module("(__arg0 - __arg1)"));
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_EQ(result.text.find("afir.symbolic_eval"), std::string::npos);
  EXPECT_NE(result.text.find("arith.mulf"), std::string::npos);
}

TEST(SymbolicLoweringTest, LowersSubtractionTimesSymbolWithoutDivision) {
  // 纯环乘法（无分母）不生成除法：负的乘积不需要“除法操作数非负”守卫，
  // 由上层（门禁标记或父节点守卫）兜底。
  const std::string ir =
      "module {\n  func.func @t(%arg0: index, %arg1: index, %arg2: index) -> index {\n"
      "    %r = afir.symbolic_eval %arg0, %arg1, %arg2 {expr = #afir.expr<\"((__arg0 - __arg1) * __arg2)\">, "
      "overflow_checked" +
      std::string(kBinding) + "} : (index, index, index) -> index\n    return %r : index\n  }\n}\n";
  LoweringResult result = RunLowering(ir);
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_NE(result.text.find("index.mul"), std::string::npos);
  EXPECT_NE(result.text.find("index.sub"), std::string::npos);
  EXPECT_EQ(result.text.find("index.divu"), std::string::npos);
  EXPECT_EQ(result.text.find("index.ceildivu"), std::string::npos);
  EXPECT_EQ(result.text.find("afir.symbolic_eval"), std::string::npos);
}

TEST(SymbolicLoweringTest, AllowsDeclaredSizeWithoutAxisBinding) {
  // ATT 的 ceil 惯用法 `((a + b) - 1) / b` 落在资源尺寸上：producer 用 afir.non_negative
  // 声明"这是尺寸"，不需要轴绑定也应允许下降。
  const std::string ir =
      "module {\n  func.func @t(%arg0: index, %arg1: index) -> index {\n"
      "    %r = afir.symbolic_eval %arg0, %arg1 {expr = #afir.expr<\"Floor(((-1 + __arg0 + __arg1) / (__arg1)))\">, "
      "overflow_checked, safety_verified, afir.non_negative} : (index, index) -> index\n"
      "    return %r : index\n  }\n}\n";
  // standalone 路径里 safety 对倒数分母 `(x + y - 1)` 证不出正性会先拒；这里跳过
  // safety 模拟 conversion 路径，验证门禁对 afir.non_negative 的放行。
  LoweringResult result = RunLowering(ir, /*skipSafety=*/true);
  ASSERT_FALSE(result.failed) << result.diagnostics;
  EXPECT_EQ(result.text.find("afir.symbolic_eval"), std::string::npos);
  EXPECT_NE(result.text.find("index.divu"), std::string::npos);
  // `-1` 既可能是 `index.sub(0, 1)`，也可能已被折叠成 `index.constant -1`（两种都要能出码）。
  EXPECT_TRUE(result.text.find("index.sub") != std::string::npos ||
              result.text.find("index.constant -1") != std::string::npos)
      << result.text;
}

TEST(SymbolicLoweringTest, RejectsDeclaredSizeThatScalesWhollyNegative) {
  // 声明非负（axis_size / afir.non_negative 都有）但表达式整体为负：
  // `Ceiling(-a/2)` 对 a>0 恒为负，声明与事实矛盾时门禁必须报出来。
  const std::string ir =
      "module {\n  func.func @t(%arg0: index) -> index {\n"
      "    %r = afir.symbolic_eval %arg0 {expr = #afir.expr<\"Ceiling((Rational(-1 , 2) * __arg0))\">, "
      "overflow_checked, safety_verified, afir.non_negative} : (index) -> index\n"
      "    return %r : index\n  }\n}\n";
  LoweringResult result = RunLowering(ir, /*skipSafety=*/true);
  EXPECT_TRUE(result.failed);
  EXPECT_NE(result.diagnostics.find("scales to a negative value"), std::string::npos) << result.diagnostics;
}

TEST(SymbolicLoweringTest, RejectsDeclaredSizeThatScalesWhollyNegativeIntegerForm) {
  // `-1 * x` 是 `a - b` 规范化后负号的常见形态，与 Rational 形态必须同等拒绝。
  const std::string ir =
      "module {\n  func.func @t(%arg0: index) -> index {\n"
      "    %r = afir.symbolic_eval %arg0 {expr = #afir.expr<\"(-1 * __arg0)\">, "
      "overflow_checked, safety_verified, afir.non_negative} : (index) -> index\n"
      "    return %r : index\n  }\n}\n";
  LoweringResult result = RunLowering(ir, /*skipSafety=*/true);
  EXPECT_TRUE(result.failed);
  EXPECT_NE(result.diagnostics.find("scales to a negative value"), std::string::npos) << result.diagnostics;
}

TEST(SymbolicLoweringTest, RejectsDeclaredSizeWithAllNegativeAddends) {
  // `-1 - a` 规范成 `Add(-1, Mul(-1, a))`：各项都整体为负，声明非负也自相矛盾。
  const std::string ir =
      "module {\n  func.func @t(%arg0: index) -> index {\n"
      "    %r = afir.symbolic_eval %arg0 {expr = #afir.expr<\"(-1 - __arg0)\">, "
      "overflow_checked, safety_verified, afir.non_negative} : (index) -> index\n"
      "    return %r : index\n  }\n}\n";
  LoweringResult result = RunLowering(ir, /*skipSafety=*/true);
  EXPECT_TRUE(result.failed);
  EXPECT_NE(result.diagnostics.find("scales to a negative value"), std::string::npos) << result.diagnostics;
}

}  // namespace
}  // namespace mlir::afir
