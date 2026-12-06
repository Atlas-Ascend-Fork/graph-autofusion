/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <sstream>
#include "gtest/gtest.h"

#include "ascir_ops.h"
#include "binary_api_call_v2.h"
#include "codegen/codegen_kernel.h"
#include "reg_nddma_api_call.h"

namespace {

constexpr char kAddNode[] = "add";
constexpr char kLoadNode[] = "load";
constexpr char kStoreNode[] = "store";

void SetTailLayout(const af::AscNodePtr &src, const af::AscNodePtr &dst, const std::vector<af::Axis> &axes,
                   const std::vector<af::Expression> &repeats, const std::vector<af::Expression> &ub_strides) {
  std::vector<af::AxisId> axis_ids;
  for (const auto &axis : axes) {
    axis_ids.emplace_back(axis.id);
  }
  auto &input = src->outputs[0].attr;
  input.axis = input.vectorized_axis = axis_ids;
  input.repeats = repeats;
  input.strides = {af::Symbol(4096), af::ops::One, af::ops::Zero};
  input.vectorized_strides = ub_strides;
  input.dtype = ge::DT_FLOAT;
  input.mem.position = af::Position::kPositionVecIn;
  input.mem.tensor_id = 0;
  auto &output = dst->outputs[0].attr;
  output.axis = output.vectorized_axis = axis_ids;
  output.repeats = repeats;
  output.strides = output.vectorized_strides = ub_strides;
  output.dtype = ge::DT_FLOAT;
  output.mem.position = af::Position::kPositionVecCalc;
  output.mem.tensor_id = 1;
}

void BuildElementwiseTailGraph(af::AscGraph *graph, const af::Axis &rows, const af::Axis &tile, const af::Axis &lanes,
                               const af::Expression &width, bool with_store) {
  ASSERT_NE(graph, nullptr);
  af::ascir_op::Data data("data", *graph);
  af::ascir_op::Nddma load(kLoadNode);
  af::ascir_op::Add add(kAddNode);
  graph->AddNode(load);
  graph->AddNode(add);
  load.x = data.y;
  add.x1 = load.y;
  add.x2 = load.y;
  if (with_store) {
    af::ascir_op::Store store(kStoreNode);
    graph->AddNode(store);
    store.x = load.y;
  }
  const std::vector<af::Axis> axes{rows, tile, lanes};
  const std::vector<af::Expression> repeats{rows.size, width, lanes.size};
  const std::vector<af::Expression> ub_strides{width * lanes.size, lanes.size, af::ops::One};
  const auto src = graph->FindNode(kLoadNode);
  const auto dst = graph->FindNode(kAddNode);
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  SetTailLayout(src, dst, axes, repeats, ub_strides);
  dst->attr.api.compute_type = af::ComputeType::kComputeElewise;
  if (with_store) {
    const auto store_node = graph->FindNode(kStoreNode);
    ASSERT_NE(store_node, nullptr);
    store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
  }
}

codegen::Tiler BuildTailTiler(const std::vector<af::Axis> &axes, const af::Expression &width) {
  codegen::Tiler tiler;
  for (const auto &axis : axes) {
    EXPECT_EQ(tiler.AddAxis(axis), af::SUCCESS);
  }
  tiler.sizes.emplace_back(width, af::Symbol(11));
  tiler.actual_sizes.emplace_back(width, af::Symbol(4));
  return tiler;
}

std::string GenerateNddma(const af::AscNodePtr &src, codegen::TPipe &tpipe) {
  codegen::ApiTensor operand;
  operand.id = src->outputs[0].attr.mem.tensor_id;
  codegen::NddmaApiCall call("DataCopyNddma");
  EXPECT_EQ(call.Init(src), af::SUCCESS);
  call.inputs.push_back(&operand);
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {}, result), af::SUCCESS);
  return result;
}

TEST(CodegenSt, NddmaTailElementwiseConsumerAddressesFullRowPitch) {
  af::AscGraph graph("elementwise_tail");
  const auto width = af::Symbol("tile_width");
  auto rows = graph.CreateAxis("rows", af::Symbol(64));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", af::Symbol(30));
  BuildElementwiseTailGraph(&graph, rows, tile, lanes, width, false);
  auto src = graph.FindNode(kLoadNode);
  auto dst = graph.FindNode(kAddNode);
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  const std::vector<af::Axis> axes{rows, tile, lanes};
  codegen::Tiler tiler = BuildTailTiler(axes, width);
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(src->outputs[0]);
  tpipe.AddTensor(dst->outputs[0]);

  const auto nddma_result = GenerateNddma(src, tpipe);
  EXPECT_NE(nddma_result.find("output_dims_0[5] = {1, 1, 64, 4, 30}"), std::string::npos);
  EXPECT_NE(nddma_result.find("output_stride_0[5] = {1, 1, 330, 30, 1}"), std::string::npos);

  const auto *operand_tensor = tpipe.GetTensor(src->outputs[0].attr.mem.tensor_id);
  ASSERT_NE(operand_tensor, nullptr);
  codegen::ApiTensor x1;
  codegen::ApiTensor x2;
  x1.id = src->outputs[0].attr.mem.tensor_id;
  x2.id = src->outputs[0].attr.mem.tensor_id;
  codegen::BinaryApiCallV2 add_call("AddExtend");
  ASSERT_EQ(add_call.Init(dst), 0);
  add_call.inputs.push_back(&x1);
  add_call.inputs.push_back(&x2);
  std::string add_result;
  ASSERT_EQ(add_call.Generate(tpipe, {}, add_result), af::SUCCESS);
  EXPECT_NE(add_result.find("global_0[0], global_0[0], global_0_actual_size);"), std::string::npos);
  const auto consumer_span = tpipe.tiler.TensorActualSize(*operand_tensor);
  EXPECT_NE(consumer_span.find("(64 - 1) * 330"), std::string::npos);
  EXPECT_EQ(consumer_span.find("120"), std::string::npos);
}

TEST(CodegenSt, NddmaTailElementwiseAndStoreConsumersKeepCompactPitch) {
  af::AscGraph graph("elementwise_and_store_tail");
  const auto width = af::Symbol("tile_width");
  auto rows = graph.CreateAxis("rows", af::Symbol(64));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", af::Symbol(30));
  BuildElementwiseTailGraph(&graph, rows, tile, lanes, width, true);
  auto src = graph.FindNode(kLoadNode);
  auto dst = graph.FindNode(kAddNode);
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  const std::vector<af::Axis> axes{rows, tile, lanes};
  codegen::Tiler tiler = BuildTailTiler(axes, width);
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(src->outputs[0]);
  tpipe.AddTensor(dst->outputs[0]);

  const auto result = GenerateNddma(src, tpipe);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 120, 30, 1}"), std::string::npos);
  EXPECT_EQ(result.find("output_stride_0[5] = {1, 1, 330, 30, 1}"), std::string::npos);
}

}  // namespace
