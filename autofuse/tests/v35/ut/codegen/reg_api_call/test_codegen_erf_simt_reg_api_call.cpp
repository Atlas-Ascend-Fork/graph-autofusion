/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include <string>
#include <vector>

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascir/generator/v2_ascir_codegen_impl.h"

using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;

namespace {

// 在 load 输出上构造 unary 节点（Data -> Load -> unary），返回该节点。
template <typename UnaryOp>
af::AscNodePtr AddUnaryNode(af::AscGraph &graph, const char *name, const Load &load_op, const ascir::AxisId &z0_id,
                            const af::Expression &s0) {
  UnaryOp op(name);
  graph.AddNode(op);
  op.x = load_op.y;
  *op.y.axis = {z0_id};
  *op.y.repeats = {s0};
  *op.y.strides = {One};
  return graph.FindNode(name);
}

// 构造 Data -> Load -> unary 测试图，返回 unary 节点。kind: 0=Erf 1=Erfc 2=Rsqrt 3=Isnan 4=Relu
af::AscNodePtr BuildUnarySimtGraph(af::AscGraph &graph, ge::DataType in_dtype, ge::DataType out_dtype, int kind) {
  auto s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  Data x_op("x", graph);
  Load load_op("load");
  graph.AddNode(load_op);

  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id};
  *load_op.y.axis = {z0.id};
  *load_op.y.repeats = {s0};
  *load_op.y.strides = {One};

  af::AscNodePtr unary = nullptr;
  switch (kind) {
    case 0:
      unary = AddUnaryNode<Erf>(graph, "Erf", load_op, z0.id, s0);
      break;
    case 1:
      unary = AddUnaryNode<Erfc>(graph, "Erfc", load_op, z0.id, s0);
      break;
    case 2:
      unary = AddUnaryNode<Rsqrt>(graph, "Rsqrt", load_op, z0.id, s0);
      break;
    case 4:
      unary = AddUnaryNode<Relu>(graph, "Relu", load_op, z0.id, s0);
      break;
    default:
      unary = AddUnaryNode<Isnan>(graph, "Isnan", load_op, z0.id, s0);
      break;
  }

  auto load = graph.FindNode("load");
  load->outputs[0].attr.dtype = in_dtype;

  unary->inputs[0].attr.dtype = in_dtype;
  unary->outputs[0].attr.dtype = out_dtype;
  return unary;
}

std::string GenSimtScalarExpr(const af::ascir::AscIrCodegenV2 &codegen, const af::AscNode &node) {
  std::string expr;
  const ge::graphStatus ret = codegen.GenerateSimtScalarExpr(node, {"v_0"}, expr);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  return expr;
}

// [检视建议] CFunc 子类的 include 必须是父类全集的超集（增量式而非覆盖式）——
// 防止将来父类加头时 CFunc 静默丢头导致 kernel 编译失败。
TEST(CodegenKernel, TestCFuncIncludeIsSupersetOfParent) {
  struct Case {
    const std::string name;
    const std::vector<std::string> cfunc_includes;
    const std::vector<std::string> parent_includes;
  };
  const std::vector<Case> cases = {
      {"Erf", af::ascir::ErfCFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::ErfAscIrCodegenImplV2().IncludeApiHeaderFiles()},
      {"Erfc", af::ascir::ErfcCFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::ErfcAscIrCodegenImplV2().IncludeApiHeaderFiles()},
      {"Sin", af::ascir::SinCFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::SinAscIrCodegenImplV2().IncludeApiHeaderFiles()},
      {"Rsqrt", af::ascir::RsqrtCFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::RsqrtAscIrCodegenImplV2().IncludeApiHeaderFiles()},
      {"Expm1", af::ascir::Expm1CFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::Expm1AscIrCodegenImplV2().IncludeApiHeaderFiles()},
      {"Ceil", af::ascir::CeilCFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::CeilAscIrCodegenImplV2().IncludeApiHeaderFiles()},
      {"Acosh", af::ascir::AcoshCFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::AcoshAscIrCodegenImplV2().IncludeApiHeaderFiles()},
      {"Atan", af::ascir::AtanCFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::AtanAscIrCodegenImplV2().IncludeApiHeaderFiles()},
      {"Relu", af::ascir::ReluCFuncAscIrCodegenImplV2().IncludeApiHeaderFiles(),
       af::ascir::ReluAscIrCodegenImplV2().IncludeApiHeaderFiles()},
  };
  for (const auto &c : cases) {
    for (const auto &parent_header : c.parent_includes) {
      EXPECT_TRUE(std::find(c.cfunc_includes.begin(), c.cfunc_includes.end(), parent_header) != c.cfunc_includes.end())
          << c.name << "CFunc missing parent header: " << parent_header;
    }
  }
}

}  // namespace

// torch.erf（950 系列 C 接口版）：ErfCFuncAscIrCodegenImplV2（按 SoC 注册分流至 3510）
// 的 SIMT 标量表达式调用 C 数学库接口 erff（精度提升版，NaN 语义正确），表达式层前置
// (x != x) 保 NaN 直通。守卫由基类 SimtFloatUnaryAscIrCodegenImplV2 统一生成。
TEST(CodegenKernel, TestErfCFuncFloatSimtExprPropagatesNaN) {
  af::AscGraph graph("test_erf_cfunc");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_FLOAT, 0);
  af::ascir::ErfCFuncAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "(v_0 != v_0) ? v_0 : (erff(static_cast<float>(v_0)))");
}

// torch.erf（非 950 平台 C++ 接口版）：ErfAscIrCodegenImplV2（注册于 5102/9201/9202）
// 走 AscendC::Simt::Erf，守卫语义不变。
TEST(CodegenKernel, TestErfCppFloatSimtExprPropagatesNaN) {
  af::AscGraph graph("test_erf_cpp");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_FLOAT, 0);
  af::ascir::ErfAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "(v_0 != v_0) ? v_0 : (AscendC::Simt::Erf(static_cast<float>(v_0)))");
}

// torch.erfc（950 系列 C 接口版）：与 erf 对称，调用 erfcf。
TEST(CodegenKernel, TestErfcCFuncFloatSimtExprPropagatesNaN) {
  af::AscGraph graph("test_erfc_cfunc");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_FLOAT, 1);
  af::ascir::ErfcCFuncAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "(v_0 != v_0) ? v_0 : (erfcf(static_cast<float>(v_0)))");
}

// torch.erfc（非 950 平台 C++ 接口版）。
TEST(CodegenKernel, TestErfcCppFloatSimtExprPropagatesNaN) {
  af::AscGraph graph("test_erfc_cpp");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_FLOAT, 1);
  af::ascir::ErfcAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "(v_0 != v_0) ? v_0 : (AscendC::Simt::Erfc(static_cast<float>(v_0)))");
}

// 基类统一守卫覆盖全族：Rsqrt 为同族代表（1/Sqrt 的纯算术形态本不吞 NaN，守卫语义
// 等价、无副作用），断言其 SIMT 标量表达式携带 NaN 前置守卫（NaN 直通返回）。
TEST(CodegenKernel, TestRsqrtFloatSimtExprPropagatesNaN) {
  af::AscGraph graph("test_rsqrt_float_simt");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_FLOAT, 2);
  af::ascir::RsqrtAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "(v_0 != v_0) ? v_0 : (AscendC::Simt::Rsqrt(static_cast<float>(v_0)))");
}

// [C 数学库接口批量切换] 0491 erf_erfc 链上游算子的 CFunc 变体断言（Rsqrt 代表，
// 其余 Ceil/Acosh/Atan/Sin/Expm1 同模式注册分流）：表达式带 NaN 守卫 + C 接口名。
TEST(CodegenKernel, TestRsqrtCFuncFloatSimtExprPropagatesNaN) {
  af::AscGraph graph("test_rsqrt_cfunc");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_FLOAT, 2);
  af::ascir::RsqrtCFuncAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "(v_0 != v_0) ? v_0 : (rsqrtf(static_cast<float>(v_0)))");
}

// 判定类负例：IsNan 直接继承 AscIrCodegenV2（不经数学基类），输出为布尔语义——
// NaN 输入的正确输出是 1 而非 NaN，表达式不得携带 NaN 直通守卫。
TEST(CodegenKernel, TestIsnanFloatSimtExprKeepsPredicateSemantics) {
  af::AscGraph graph("test_isnan_float_simt");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_UINT8, 3);
  af::ascir::IsnanAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "AscendC::Simt::IsNan(static_cast<float>(v_0))");
}

// torch.relu（950 系列 C 接口版）：ReluCFuncAscIrCodegenImplV2（按 SoC 注册分流至 3510）
// 的 SIMT 标量表达式调用 C 数学库接口 fmaxf，表达式层前置 (x != x) 保 NaN 直通（fmaxf 遇
// NaN 返回另一操作数，守卫不可省）；结果转回输入类型，表达式类型与原版一致。
TEST(CodegenKernel, TestReluCFuncFloatSimtExprPropagatesNaN) {
  af::AscGraph graph("test_relu_cfunc_float");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_FLOAT, 4);
  af::ascir::ReluCFuncAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node),
            "(v_0 != v_0) ? v_0 : static_cast<decltype(v_0)>(fmaxf(static_cast<float>(v_0), 0.0f))");
}

// torch.relu（950 系列 C 接口版，fp16）：与 float 同一表达式。
TEST(CodegenKernel, TestReluCFuncFp16SimtExprPropagatesNaN) {
  af::AscGraph graph("test_relu_cfunc_fp16");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT16, DT_FLOAT16, 4);
  af::ascir::ReluCFuncAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node),
            "(v_0 != v_0) ? v_0 : static_cast<decltype(v_0)>(fmaxf(static_cast<float>(v_0), 0.0f))");
}

// torch.relu（950 系列 C 接口版，整型）：整型无 NaN，保持父类表达式，不引入 fmaxf。
TEST(CodegenKernel, TestReluCFuncIntSimtExprKeepsParentExpr) {
  af::AscGraph graph("test_relu_cfunc_int32");
  auto node = BuildUnarySimtGraph(graph, DT_INT32, DT_INT32, 4);
  af::ascir::ReluCFuncAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "AscendC::Simt::Max(v_0, static_cast<decltype(v_0)>(0))");
}

// torch.relu（非 950 平台 C++ 接口版）：ReluAscIrCodegenImplV2（注册于 5102/9201/9202）
// 表达式保持不变。
TEST(CodegenKernel, TestReluCppFloatSimtExprUnchanged) {
  af::AscGraph graph("test_relu_cpp_float");
  auto node = BuildUnarySimtGraph(graph, DT_FLOAT, DT_FLOAT, 4);
  af::ascir::ReluAscIrCodegenImplV2 codegen;
  EXPECT_TRUE(codegen.IsSimtScalarSupported(*node));
  EXPECT_EQ(GenSimtScalarExpr(codegen, *node), "AscendC::Simt::Max(v_0, static_cast<decltype(v_0)>(0))");
}
