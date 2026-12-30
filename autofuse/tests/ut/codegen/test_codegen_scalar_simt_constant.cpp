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

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "codegen_kernel.h"
#include "indirect_load/indirect_load_template_attrs.h"

using namespace ge;
using namespace af::ascir_op;
using namespace codegen;

// [ST 增量覆盖] ParseGraph 对 SIMT 求值器内联发射的 Scalar 应跳过全局常量收集。
// ShouldSkipTpipeTensorCollection 为真时走 continue 分支、不纳入全局常量；用例由 UT 维护，
// ST(codegen_st) 复用同一源以满足 ST 增量覆盖率门禁。
TEST(CodegenScalarSimtConstantSt, SkipsSimtInlineScalarConstantCollection) {
  af::AscGraph graph("skips_simt_scalar_st");
  af::ascir_op::Scalar constant("constant");
  graph.AddNode(constant);
  constant.ir_attr.SetValue("100.1");
  constant.y.dtype = ge::DT_FLOAT16;

  auto constant_node = graph.FindNode("constant");
  ASSERT_NE(constant_node, nullptr);
  constant_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeInvalid;
  constant_node->outputs[0].attr.mem.tensor_id = 0;
  constant_node->outputs[0].attr.mem.position = af::Position::kPositionInvalid;
  ASSERT_EQ(ascgen_utils::indirect_load::SetTemplateRole(
                constant_node, ascgen_utils::indirect_load::TemplateRole::kSimtInlineTransform),
            af::SUCCESS);

  ::ascir::FusedScheduledResult fused_schedule_result;
  codegen::Kernel kernel(graph.GetName());
  ASSERT_EQ(codegen::Kernel::ParseGraph(graph, fused_schedule_result, kernel), af::SUCCESS);
  EXPECT_TRUE(kernel.constant_tensors.empty());
  EXPECT_EQ(kernel.tpipe.GetTensor(0), nullptr);
  std::string result;
  ASSERT_EQ(kernel.GlobalTensorInit(result), af::SUCCESS);
  EXPECT_EQ(result.find("scalar_0"), std::string::npos);
}
