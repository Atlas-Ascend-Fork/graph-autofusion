/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "e2e_rsum.h"
#include "e2e_common.h"

void ReplaceExpression(std::vector<af::Expression> &expressions, const af::Expression &from, const af::Expression &to) {
  for (auto &expression : expressions) {
    expression = expression.Replace({{from, to}});
  }
}

void PrepareNativeGraph(af::AscGraph &graph, int64_t reduce_size) {
  LoadRsumStore_BeforeAutofuse(graph, ge::DT_FLOAT);
  auto rsum = graph.FindNode("rsum");
  ASSERT_NE(rsum, nullptr);
  ASSERT_NE(rsum->attr.ir_attr, nullptr);
  auto *sum_attr = rsum->attr.ir_attr->DownCastTo<af::ascir_op::Sum::AscSumIrAttrDef>();
  ASSERT_NE(sum_attr, nullptr);
  ASSERT_EQ(sum_attr->SetNative_layernorm_reduce(true), af::GRAPH_SUCCESS);
  LoadRsumStore_AfterAutofuse(graph, ge::DT_FLOAT);
  auto store = graph.FindNode("store");
  ASSERT_NE(store, nullptr);
  rsum->attr.sched.loop_axis = store->attr.sched.loop_axis;

  auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);
  auto *tail_axis = graph.FindAxis(load->outputs[0].attr.vectorized_axis.back());
  ASSERT_NE(tail_axis, nullptr);
  const af::Expression old_size = tail_axis->size;
  const af::Expression new_size = af::Symbol(reduce_size);
  // 固定完整尾轴 tile，但保留原 SizeVar，以在两种尾长间复用 TilingData 布局。
  for (auto &axis : graph.GetAllAxis()) {
    axis->size = axis->size.Replace({{old_size, new_size}});
  }
  for (auto node : graph.GetAllNodes()) {
    for (auto &output : node->outputs()) {
      ReplaceExpression(output->attr.repeats, old_size, new_size);
      ReplaceExpression(output->attr.strides, old_size, new_size);
      ReplaceExpression(output->attr.vectorized_strides, old_size, new_size);
    }
  }
  for (size_t i = 0; i < load->outputs[0].attr.axis.size(); ++i) {
    // z1T 在运行时只有一次迭代，其 tensor view 不应再被识别为非尾归约轴。
    if (load->outputs[0].attr.axis[i] == tail_axis->split_pair_other_id) {
      load->outputs[0].attr.repeats[i] = af::ops::One;
      load->outputs[0].attr.strides[i] = af::ops::Zero;
    }
  }
}

bool GenerateNativeRsum(const std::string &graph_name, int64_t reduce_size, bool write_tiling) {
  af::AscGraph graph(graph_name.c_str());
  PrepareNativeGraph(graph, reduce_size);
  std::vector<af::AscGraph> impl_graphs = {af::AscGraph((graph_name + "_general_0_nil_0_nil").c_str())};
  impl_graphs[0].CopyFrom(graph);
  auto codegen = codegen::Codegen(codegen::CodegenOptions{
      .tiling_lib_path = ATT_SO_NAME, .tiling_lib_codegen_symbol = "CodegenTiling", .using_att_calc_qbt_size = false});
  std::fstream kernel_file(graph_name + "_kernel.cpp", std::ios::out);
  std::fstream tiling_file;
  std::fstream tiling_data_file;
  if (write_tiling) {
    tiling_file.open(graph_name + "_tiling.cpp", std::ios::out);
    tiling_data_file.open("autofuse_tiling_data.h", std::ios::out);
  }
  ascir::ScheduledResult schedule_result;
  ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = af::AscendString(graph_name.c_str());
  fused_schedule_result.node_idx_to_scheduled_results.push_back({schedule_result});
  InitScheduleResultsByImplGraphs(impl_graphs, fused_schedule_result);
  codegen::CodegenResult result;
  const af::Status status = codegen.Generate(fused_schedule_result, result);
  EXPECT_EQ(status, af::SUCCESS);
  if (status != af::SUCCESS) {
    return false;
  }
  EXPECT_NE(result.kernel.find("ReduceSumOrdered64<float, AscendC::Pattern::Reduce::AR, false>"), std::string::npos);
  kernel_file << R"(
#define REGISTER_TILING_DEFAULT(tiling)
#define GET_TILING_DATA(t, tiling)  AutofuseTilingData t = *(AutofuseTilingData*)tiling;
)" << RemoveSubDirInclude(result.kernel);
  if (write_tiling) {
    tiling_file << result.tiling;
    tiling_data_file << result.tiling_data;
  }
  return true;
}

class LoadNativeLayerNormReduceStoreSt : public testing::Test {};

TEST_F(LoadNativeLayerNormReduceStoreSt, GenerateOrdered64) {
  EXPECT_TRUE(GenerateNativeRsum("load_native_layernorm_reduce_store_small", 7, false));
  EXPECT_TRUE(GenerateNativeRsum("load_native_layernorm_reduce_store", 70, true));
}
