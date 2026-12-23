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

class TestBackendRandSeedStoreE2e : public testing::Test {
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
af::DataType GetRandDtype() {
#if defined(RAND_E2E_DTYPE_U32)
  return af::DT_UINT32;
#elif defined(RAND_E2E_DTYPE_I32)
  return af::DT_INT32;
#elif defined(RAND_E2E_DTYPE_FP16)
  return af::DT_FLOAT16;
#elif defined(RAND_E2E_DTYPE_BF16)
  return af::DT_BF16;
#else
  return af::DT_FLOAT;
#endif
}

void CheckRandSeedStoreKernel(const std::string &kernel, af::DataType dtype) {
#if defined(RAND_STRIDED_OFFSET_ST)
  // step=2 的 Arange 不能证明 offset[i] == base + i，dense 准入必须拒绝；非 dense 的标量 seed
  // Rand 走 RandSeedOffset，设备端按每 lane 的绝对 offset 推导 counter/word。
  EXPECT_EQ(kernel.find("RandSeedOffsetDense(local_"), std::string::npos);
  EXPECT_NE(kernel.find("RandSeedOffset(local_"), std::string::npos);
  EXPECT_NE(kernel.find("AscendC::Reg::Arange"), std::string::npos);
  EXPECT_EQ(kernel.find("for (int64_t arange_i = 0;"), std::string::npos);
  return;
#endif
  const size_t dense_call_pos = kernel.find("RandSeedOffsetDense(local_");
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
  EXPECT_EQ(kernel.find("RandSeedOffset(local_"), std::string::npos);
}

af::ComputeGraphPtr BuildRandSeedStoreGraph(size_t dims_size, af::DataType dtype) {
#if defined(RAND_STRIDED_OFFSET_ST)
  return ascir::ShareGraph::RandSeedStoreStridedOffsetFusedGraph(dims_size, dtype);
#else
  return ascir::ShareGraph::RandSeedStoreFusedGraph(dims_size, dtype);
#endif
}
}  // namespace

TEST_F(TestBackendRandSeedStoreE2e, RandSeedStoreE2eCodegen) {
  const std::string tiling_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";
  std::map<std::string, std::string> shape_info({{"s0", "stub_s0"}});
  const af::DataType dtype = GetRandDtype();
  auto graph = BuildRandSeedStoreGraph(1, dtype);
  GenerateBackendKernelWithCheck(graph, shape_info, tiling_stub,
                                 [dtype](const std::string &kernel) { CheckRandSeedStoreKernel(kernel, dtype); });
}

TEST_F(TestBackendRandSeedStoreE2e, RandSeedStoreConstLargeTensorKeepsDenseCodegen) {
  // 静态折叠的 1M 元素张量远超 253952B UB 与单次 Philox 调用上限，仍必须命中 dense：
  // 设备端按 RAND_PHILOX_SEGMENT_SIZE 分段，tile 是否放进 UB 由 tiling/静态 UB 模板过滤决定。
  // 轴尺寸用常量折叠，codegen 才能走到 const 分支；符号化尺寸会绕开本用例要守的判据。
  constexpr int64_t kLargeSize = 1048576L;
  std::map<std::string, std::string> shape_info({{"s0", std::to_string(kLargeSize)}});
  auto graph = ascir::ShareGraph::RandSeedStoreConstFusedGraph(1, af::DT_FLOAT, kLargeSize);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  codegen::Codegen code_generator(codegen::CodegenOptions{});
  ascir::FusedScheduledResult fused_result;
  fused_result.node_idx_to_scheduled_results.emplace_back();
  ASSERT_EQ(optimizer.Optimize(graph, fused_result), 0);
  codegen::CodegenResult result;
  ASSERT_EQ(code_generator.Generate(shape_info, fused_result, result), 0);
  EXPECT_NE(result.kernel.find("RandSeedOffsetDense(local_"), std::string::npos);
  EXPECT_EQ(result.kernel.find("RandSeedOffset(local_"), std::string::npos);
}

TEST_F(TestBackendRandSeedStoreE2e, RandSeedStoreElementOffsetsCodegen) {
  std::map<std::string, std::string> shape_info({{"s0", "stub_s0"}, {"s1", "stub_s1"}});
  auto graph = ascir::ShareGraph::RandSeedStoreFusedGraph(2, af::DT_FLOAT);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  codegen::Codegen code_generator(codegen::CodegenOptions{});
  ascir::FusedScheduledResult fused_result;
  fused_result.node_idx_to_scheduled_results.emplace_back();
  ASSERT_EQ(optimizer.Optimize(graph, fused_result), 0);
  codegen::CodegenResult result;
  ASSERT_EQ(code_generator.Generate(shape_info, fused_result, result), 0);
  // dense 方案下 Arange 留在根图, 但只物化 offset 首元素 (设备端只读 GetValue(0)),
  // 不再生成逐元素 SetValue 循环, 也不再生成寄存器 Arange 指令。
  EXPECT_NE(result.kernel.find("RandSeedOffsetDense(local_"), std::string::npos);
  EXPECT_NE(result.kernel.find(".SetValue(static_cast<uint32_t>("), std::string::npos);
  EXPECT_EQ(result.kernel.find("for (int64_t arange_i = 0;"), std::string::npos);
  EXPECT_EQ(result.kernel.find("AscendC::Reg::Arange"), std::string::npos);
}

// tensor seed 无法命中 dense, 收窄后 Arange 不再被强留根图: 它正常参与 VF 融合,
// offset 由向量 Arange 产出, 不再整段标量 SetValue 物化。
TEST_F(TestBackendRandSeedStoreE2e, RandTensorSeedOffsetKeepsVectorArange) {
  std::map<std::string, std::string> shape_info({{"s0", "stub_s0"}, {"s1", "stub_s1"}});
  auto graph = ascir::ShareGraph::RandTensorSeedStoreFusedGraph(2, af::DT_FLOAT);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  codegen::Codegen code_generator(codegen::CodegenOptions{});
  ascir::FusedScheduledResult fused_result;
  fused_result.node_idx_to_scheduled_results.emplace_back();
  ASSERT_EQ(optimizer.Optimize(graph, fused_result), 0);
  codegen::CodegenResult result;
  ASSERT_EQ(code_generator.Generate(shape_info, fused_result, result), 0);
  EXPECT_NE(result.kernel.find("AscendC::Reg::Arange"), std::string::npos);
  EXPECT_EQ(result.kernel.find("RandSeedOffsetDense(local_"), std::string::npos);
  EXPECT_EQ(result.kernel.find("for (int64_t arange_i = 0;"), std::string::npos);
}
