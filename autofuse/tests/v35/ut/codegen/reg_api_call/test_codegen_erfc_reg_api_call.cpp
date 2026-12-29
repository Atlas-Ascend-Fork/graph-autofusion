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

// 构造 Data -> Load -> Erfc 测试图，返回 Erfc 节点。
af::AscNodePtr BuildErfcGraph(af::AscGraph &graph, ge::DataType dtype) {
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

  Erfc erfc_op("Erfc");
  graph.AddNode(erfc_op);
  erfc_op.x = load_op.y;
  *erfc_op.y.axis = {z0.id};
  *erfc_op.y.repeats = {s0};
  *erfc_op.y.strides = {One};

  graph.FindNode("load")->outputs[0].attr.dtype = dtype;
  auto erfc = graph.FindNode("Erfc");
  erfc->inputs[0].attr.dtype = dtype;
  erfc->outputs[0].attr.dtype = dtype;
  return erfc;
}

}  // namespace

// 向量路径：基类（非 950 注册）发射仓内 api_regbase 入口 ErfcExtend，并加载 erfc_reg_base.h。
TEST(CodegenKernel, TestErfcExtendCodegenBasicInfo) {
  af::AscGraph graph("test_erfc_extend_graph");
  auto erfc = BuildErfcGraph(graph, DT_FLOAT);

  af::ascir::ErfcAscIrCodegenImplV2 codegen;
  EXPECT_EQ(codegen.GetApiCallName(), "UnaryApiTmpCall");
  EXPECT_EQ(codegen.GetApiName(), "ErfcExtend");

  const auto headers = codegen.LoadApiHeaderFiles(false);
  EXPECT_EQ(headers, (std::vector<std::string>{"erfc_reg_base.h"}));

  const auto include_headers = codegen.IncludeApiHeaderFiles();
  EXPECT_EQ(include_headers, (std::vector<std::string>{"basic_api/reg_compute/kernel_reg_compute_intf.h",
                                                       "adv_api/math/erfc.h", "simt_api/math_functions.h"}));

  const auto tmp_bufs = codegen.CalcTmpBufSize(*erfc);
  EXPECT_EQ(tmp_bufs.size(), 1U);
}

// 向量路径：950 注册的 C 接口版继承基类，同样发射 ErfcExtend / 加载 erfc_reg_base.h；
// 它只在 SIMT 标量路径与 include 上多出 erfcf 及其头文件。
TEST(CodegenKernel, TestErfcCFuncVectorPathUsesErfcExtend) {
  af::AscGraph graph("test_erfc_cfunc_extend_graph");
  auto erfc = BuildErfcGraph(graph, DT_FLOAT);

  af::ascir::ErfcCFuncAscIrCodegenImplV2 codegen;
  EXPECT_EQ(codegen.GetApiCallName(), "UnaryApiTmpCall");
  EXPECT_EQ(codegen.GetApiName(), "ErfcExtend");
  EXPECT_EQ(codegen.LoadApiHeaderFiles(false), (std::vector<std::string>{"erfc_reg_base.h"}));
  EXPECT_EQ(codegen.CalcTmpBufSize(*erfc).size(), 1U);

  const auto include_headers = codegen.IncludeApiHeaderFiles();
  const auto parent_headers = af::ascir::ErfcAscIrCodegenImplV2().IncludeApiHeaderFiles();
  EXPECT_EQ(include_headers.size(), parent_headers.size() + 1U);
  for (size_t i = 0; i < parent_headers.size(); ++i) {
    EXPECT_EQ(include_headers[i], parent_headers[i]);
  }
  EXPECT_EQ(include_headers.back(), "simt_api/math_functions.h");
}
