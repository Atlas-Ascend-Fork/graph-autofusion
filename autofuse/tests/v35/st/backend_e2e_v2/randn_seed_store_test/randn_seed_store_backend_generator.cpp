/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <map>
#include <string>

#include "../backend_codegen_common.h"
#include "codegen.h"
#include "common/platform_context.h"
#include "optimize.h"
#include "runtime_stub.h"
#include "share_graph.h"

class TestBackendRandnSeedStoreE2e : public testing::Test {
 protected:
  void SetUp() override {
    ge::PlatformContext::GetInstance().Reset();
    af::InstallV35SocPerfRuntimeStub();
  }
  void TearDown() override {
    ge::RuntimeStub::Reset();
  }
};

namespace {
af::DataType GetRandnDtype() {
#if defined(RANDN_E2E_DTYPE_U32)
  return af::DT_UINT32;
#elif defined(RANDN_E2E_DTYPE_I32)
  return af::DT_INT32;
#elif defined(RANDN_E2E_DTYPE_FP16)
  return af::DT_FLOAT16;
#elif defined(RANDN_E2E_DTYPE_BF16)
  return af::DT_BF16;
#else
  return af::DT_FLOAT;
#endif
}

void CheckRandnSeedStoreKernel(const std::string &kernel, af::DataType dtype) {
  const size_t dense_call_pos = kernel.find("RandnSeedOffsetDense(local_");
  ASSERT_NE(dense_call_pos, std::string::npos);
  const size_t dense_call_end = kernel.find(';', dense_call_pos);
  ASSERT_NE(dense_call_end, std::string::npos);
  const std::string dense_call = kernel.substr(dense_call_pos, dense_call_end - dense_call_pos + 1U);
  const bool needs_tmp_buf = dtype == af::DT_FLOAT16 || dtype == af::DT_BF16;
  if (needs_tmp_buf) {
    EXPECT_NE(dense_call.find("tmp_buf_"), std::string::npos);
  } else {
    EXPECT_EQ(dense_call.find("tmp_buf_"), std::string::npos);
  }
  EXPECT_EQ(kernel.find("RandnSeedOffset(local_"), std::string::npos);
}
}  // namespace

TEST_F(TestBackendRandnSeedStoreE2e, RandnSeedStoreE2eCodegen) {
  const std::string tiling_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";
  std::map<std::string, std::string> shape_info({{"s0", "stub_s0"}});
  const af::DataType dtype = GetRandnDtype();
  auto graph = ascir::ShareGraph::RandnSeedStoreFusedGraph(1, dtype);
  GenerateBackendKernelWithCheck(graph, shape_info, tiling_stub,
                                 [dtype](const std::string &kernel) { CheckRandnSeedStoreKernel(kernel, dtype); });
}

TEST_F(TestBackendRandnSeedStoreE2e, RandnSeedStoreElementOffsetsCodegen) {
  std::map<std::string, std::string> shape_info({{"s0", "stub_s0"}, {"s1", "stub_s1"}});
  auto graph = ascir::ShareGraph::RandnSeedStoreFusedGraph(2, af::DT_FLOAT);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  codegen::Codegen code_generator(codegen::CodegenOptions{});
  ascir::FusedScheduledResult fused_result;
  fused_result.node_idx_to_scheduled_results.emplace_back();
  ASSERT_EQ(optimizer.Optimize(graph, fused_result), 0);
  codegen::CodegenResult result;
  ASSERT_EQ(code_generator.Generate(shape_info, fused_result, result), 0);
  // dense 方案下 Arange 留在根图, 但只物化 offset 首元素 (设备端只读 GetValue(0)),
  // 不再生成逐元素 SetValue 循环, 也不再生成寄存器 Arange 指令。
  EXPECT_NE(result.kernel.find("RandnSeedOffsetDense(local_"), std::string::npos);
  EXPECT_NE(result.kernel.find(".SetValue(static_cast<uint32_t>("), std::string::npos);
  EXPECT_EQ(result.kernel.find("for (int64_t arange_i = 0;"), std::string::npos);
  EXPECT_EQ(result.kernel.find("AscendC::Reg::Arange"), std::string::npos);
}
