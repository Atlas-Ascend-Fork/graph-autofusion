/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <fstream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "codegen.h"
#include "e2e_common.h"
#include "common/platform_context.h"
#include "optimize.h"

namespace {
// 尾轴 16384 个 FP32 元素即 64KB，AllLoad 模板下整行连同其他活跃缓冲无法全部放进 64KB 的 UB
constexpr int64_t kReduceTail = 16384L;
constexpr int64_t kUbLimit = 65536L;
constexpr char kGraphName[] = "load_native_layernorm_reduce_fallback";

void SetVectorPlatformUb(int64_t ub_size) {
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform;
  platform.soc_ver = "2201";
  platform.aiv_num = 48;
  platform.ub_size = ub_size;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform);
}

af::AscGraph CreateNativeLayerNormReduceGraph(const std::string &name, int64_t tail_size) {
  af::AscGraph graph(name.c_str());
  auto s0 = graph.CreateSizeVar("s0");
  const af::Expression tail = af::Symbol(tail_size);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", tail);

  af::ascir_op::Data x_op("x", graph);
  x_op.y.dtype = ge::DT_FLOAT;
  x_op.ir_attr.SetIndex(0);

  af::ascir_op::Load load_op("load");
  load_op.x = x_op.y;
  load_op.attr.sched.axis = {z0.id, z1.id};
  *load_op.y.axis = {z0.id, z1.id};
  *load_op.y.repeats = {s0, tail};
  *load_op.y.strides = {tail, af::ops::One};
  load_op.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Sum sum_op("sum");
  sum_op.ir_attr.SetNative_layernorm_reduce(true);
  sum_op.x = load_op.y;
  sum_op.attr.sched.axis = {z0.id, z1.id};
  *sum_op.y.axis = {z0.id, z1.id};
  *sum_op.y.repeats = {s0, af::ops::One};
  *sum_op.y.strides = {af::ops::One, af::ops::Zero};
  sum_op.y.dtype = ge::DT_FLOAT;
  sum_op.attr.tmp_buffers = {{{af::Symbol(8192), -1}, af::MemAttr(), 0}, {{af::Symbol(8192), 0}, af::MemAttr(), 1}};

  af::ascir_op::Store store_op("store");
  store_op.x = sum_op.y;
  store_op.attr.sched.axis = {z0.id, z1.id};
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.repeats = {s0, af::ops::One};
  *store_op.y.strides = {af::ops::One, af::ops::Zero};
  store_op.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output y_op("y");
  y_op.x = store_op.y;
  y_op.y.dtype = ge::DT_FLOAT;
  y_op.ir_attr.SetIndex(0);
  return graph;
}
}  // namespace

class LoadNativeLayerNormReduceFallbackSt : public testing::Test {};

TEST_F(LoadNativeLayerNormReduceFallbackSt, FallsBackToCommonWhenAllLoadExceedsUb) {
  SetVectorPlatformUb(kUbLimit);
  af::AscGraph graph = CreateNativeLayerNormReduceGraph(kGraphName, kReduceTail);
  ascir::FusedScheduledResult fused;
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  ASSERT_EQ(fused.node_idx_to_scheduled_results.size(), 1UL);
  auto &results = fused.node_idx_to_scheduled_results[0];
  ASSERT_FALSE(results.empty());
  for (const auto &result : results) {
    ASSERT_FALSE(result.is_reduce_mem_reuse);
  }
  // 生成的 kernel 按 tiling_key 分派各候选，这里只保留首个通用模板候选以便固定分派
  results.resize(1UL);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = ATT_SO_NAME, .tiling_lib_codegen_symbol = "CodegenTiling", .using_att_calc_qbt_size = false});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate(fused, result), af::SUCCESS);
  // 生成文件会内联完整的 API 源码，这里按调用点的实例化形式判断实际使用的归约 API
  EXPECT_EQ(result.kernel.find("ReduceSumOrdered64<"), std::string::npos);
  EXPECT_NE(result.kernel.find("ReduceSum<float, AscendC::Pattern::Reduce::AR"), std::string::npos);

  const std::string tilig_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";
  std::fstream kernel_file(std::string(kGraphName) + "_kernel.cpp", std::ios::out);
  std::fstream tiling_file(std::string(kGraphName) + "_tiling.cpp", std::ios::out);
  std::fstream tiling_data_file("autofuse_tiling_data.h", std::ios::out);
  kernel_file << tilig_stub << RemoveSubDirInclude(result.kernel);
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
}

TEST_F(LoadNativeLayerNormReduceFallbackSt, KeepsOrderedAllLoadWhenUbFits) {
  SetVectorPlatformUb(196608L);
  af::AscGraph graph = CreateNativeLayerNormReduceGraph("load_native_layernorm_reduce_ordered", 2048L);
  ascir::FusedScheduledResult fused;
  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  ASSERT_EQ(optimizer.Optimize(graph, fused), af::SUCCESS);
  ASSERT_EQ(fused.node_idx_to_scheduled_results.size(), 1UL);
  const auto &results = fused.node_idx_to_scheduled_results[0];
  ASSERT_EQ(results.size(), 1UL);
  ASSERT_TRUE(results[0].is_reduce_mem_reuse);

  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = ATT_SO_NAME, .tiling_lib_codegen_symbol = "CodegenTiling", .using_att_calc_qbt_size = false});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate(fused, result), af::SUCCESS);
  EXPECT_NE(result.kernel.find("ReduceSumOrdered64<float, AscendC::Pattern::Reduce::AR, false>"), std::string::npos);
}
