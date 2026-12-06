/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <fstream>
#include <algorithm>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>

#include "backend_common.h"
#include "asc_graph_builder.h"
#include "codegen.h"
#include "common/common_utils.h"
#include "common/platform_context.h"
#include "optimize.h"
#include "runtime_stub.h"
#include "share_graph.h"

namespace {
bool HasScheduleSemanticName(const ascir::FusedScheduledResult &fused_schedule_result, const std::string &name) {
  const auto &schedules = fused_schedule_result.node_idx_to_scheduled_results.front();
  return std::any_of(schedules.begin(), schedules.end(),
                     [&name](const ascir::ScheduledResult &schedule) { return schedule.semantic_name == name; });
}

af::AscGraph BuildFullyParallelBoolAnyGraph() {
  return af::testing::AscGraphBuilder("load_logical_reduce_store_test")
      .Loops({af::testing::Sym(48), af::testing::Sym(16)})
      .Data("data", 0, af::DT_BOOL)
      .Load("load", "data")
      .Reduce<af::ascir_op::Any>("any", "load", {1})
      .Store("store", "any")
      .Output("output", "store", 0, af::DT_BOOL)
      .Build();
}

void GenerateReduceAnyStoreCodegen(af::DataType dtype, const std::string &exec_dtype) {
  const std::string tiling_stub = R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)";
  const std::map<std::string, std::string> shape_info({{"s0", "stub_s0"}, {"s1", "stub_s1"}});

  optimize::Optimizer optimizer(optimize::OptimizerOptions{});
  codegen::Codegen codegen(codegen::CodegenOptions{});
#ifdef REDUCE_ANY_FULL_PARALLEL
  auto graph = BuildFullyParallelBoolAnyGraph();
  graph.SetGraphType(af::AscGraphType::kImplGraph);
#else
  const auto graph = ascir::ShareGraph::LoadAnyReduceStoreFusedGraph(dtype);
#endif
  std::vector<::ascir::ScheduledResult> schedule_results;
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);
  ASSERT_EQ(optimizer.Optimize(graph, fused_schedule_result), 0);
#ifdef REDUCE_ANY_FULL_PARALLEL
  ASSERT_FALSE(HasScheduleSemanticName(fused_schedule_result, ascgen_utils::template_semantic::kReduceRCore));
#endif

  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate(shape_info, fused_schedule_result, result), 0);
  const std::string kernel = RemoveSubDirInclude(result.kernel);
  EXPECT_NE(kernel.find("ReduceAnyExtend<" + exec_dtype + ", "), std::string::npos) << kernel;
  EXPECT_NE(kernel.find("ReduceInit<" + exec_dtype), std::string::npos) << kernel;
  if (dtype == af::DT_BOOL) {
    EXPECT_NE(kernel.find(".template ReinterpretCast<uint8_t>()"), std::string::npos) << kernel;
  }
  EXPECT_EQ(kernel.find("ReduceAnyExtend<bool"), std::string::npos) << kernel;

  const std::vector<std::string> parts = splitString(KERNEL_SRC_LIST, ':');
  ASSERT_EQ(parts.size(), 3U);
  std::fstream kernel_file(parts[0], std::ios::out);
  std::fstream tiling_file(parts[1], std::ios::out);
  std::fstream tiling_data_file(parts[2], std::ios::out);
  ASSERT_TRUE(kernel_file.is_open() && tiling_file.is_open() && tiling_data_file.is_open());
  kernel_file << tiling_stub << kernel;
  tiling_file << result.tiling;
  tiling_data_file << result.tiling_data;
  EXPECT_TRUE(kernel_file.good() && tiling_file.good() && tiling_data_file.good());
}
}  // namespace

class TestBackendReduceAnyDtypeE2e : public testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::PlatformContext::GetInstance().Reset();
    af::InstallV35SocPerfRuntimeStub();
#ifdef REDUCE_ANY_FULL_PARALLEL
    ge::PlatformInfo platform_info;
    platform_info.soc_ver = "3510";
    platform_info.ub_size = 245760;
    platform_info.aiv_num = 48;
    ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
#endif
  }

  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::RuntimeStub::Reset();
  }
};

TEST_F(TestBackendReduceAnyDtypeE2e, ReduceDtypeCodegen) {
  GenerateReduceAnyStoreCodegen(REDUCE_DTYPE, REDUCE_EXEC_DTYPE);
}
