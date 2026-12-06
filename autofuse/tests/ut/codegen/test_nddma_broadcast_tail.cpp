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
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "ascir_ops.h"
#include "codegen/codegen_kernel.h"
#include "v35/codegen/reg_api_call/reg_api_call_utils.h"
#include "v35/codegen/reg_api_call/reg_nddma_api_call.h"

using namespace af::ops;
using namespace af::ascir_op;

static void SetBroadcastTailLayouts(const af::AscNodePtr &src, const af::AscNodePtr &dst, const af::Axis &rows,
                                    const af::Axis &tile, const af::Axis &lanes) {
  const auto &width = tile.size;
  const std::vector<af::AxisId> axes{rows.id, tile.id, lanes.id};
  auto &input = src->outputs[0].attr;
  input.axis = input.vectorized_axis = axes;
  input.repeats = {rows.size, width, One};
  input.strides = {af::Symbol(4096), One, Zero};
  input.vectorized_strides = {width, One, Zero};
  input.dtype = ge::DT_FLOAT;
  input.mem.position = af::Position::kPositionVecIn;
  input.mem.tensor_id = 0;
  auto &output = dst->outputs[0].attr;
  output.axis = output.vectorized_axis = axes;
  output.repeats = {rows.size, width, lanes.size};
  output.strides = output.vectorized_strides = {width * lanes.size, lanes.size, One};
  output.dtype = ge::DT_FLOAT;
  output.mem.position = af::Position::kPositionVecCalc;
  output.mem.tensor_id = 1;
}

static std::string GenerateNddmaResult(const af::AscNodePtr &src, const af::AscNodePtr &dst, const af::Axis &rows,
                                       const af::Axis &tile, const af::Axis &lanes, bool common_row_alias) {
  const auto &width = tile.size;
  codegen::Tiler tiler;
  for (const auto *axis : {&rows, &tile, &lanes}) {
    EXPECT_EQ(tiler.AddAxis(*axis), af::SUCCESS);
  }
  tiler.sizes.emplace_back(width, af::Symbol(11));
  tiler.actual_sizes.emplace_back(width, af::Symbol(4));
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(src->outputs[0]);
  tpipe.AddTensor(dst->outputs[0]);
  if (common_row_alias) {
    tpipe.common_m_row_broadcast.output_id = dst->outputs[0].attr.mem.tensor_id;
    tpipe.common_m_row_broadcast.columns = 30;
  }
  codegen::ApiTensor operand;
  operand.id = src->outputs[0].attr.mem.tensor_id;
  codegen::NddmaApiCall call("DataCopyNddma");
  EXPECT_EQ(call.Init(src), af::SUCCESS);
  call.inputs.push_back(&operand);
  std::string result;
  EXPECT_EQ(call.Generate(tpipe, {}, result), af::SUCCESS);
  return result;
}

TEST(CodegenKernel, NddmaBroadcastTailCopiesActualWidthWithFullRowPitch) {
  af::AscGraph graph("broadcast_tail");
  const auto width = af::Symbol("tile_width");
  auto rows = graph.CreateAxis("rows", af::Symbol(64));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", af::Symbol(30));
  Data data("data", graph);
  Nddma load("load");
  af::ascir_op::Broadcast broadcast("broadcast");
  load.x = data.y;
  broadcast.x = load.y;
  auto src = graph.FindNode("load");
  auto dst = graph.FindNode("broadcast");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  SetBroadcastTailLayouts(src, dst, rows, tile, lanes);

  codegen::Tiler tiler;
  for (const auto &axis : {rows, tile, lanes}) {
    ASSERT_EQ(tiler.AddAxis(axis), af::SUCCESS);
  }
  tiler.sizes.emplace_back(width, af::Symbol(11));
  tiler.actual_sizes.emplace_back(width, af::Symbol(4));
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(src->outputs[0]);
  codegen::ApiTensor operand;
  operand.id = src->outputs[0].attr.mem.tensor_id;
  codegen::NddmaApiCall call("DataCopyNddma");
  ASSERT_EQ(call.Init(src), af::SUCCESS);
  call.inputs.push_back(&operand);

  std::string result;
  ASSERT_EQ(call.Generate(tpipe, {}, result), af::SUCCESS);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 1, 4, 1}"), std::string::npos);
  tpipe.AddTensor(dst->outputs[0]);
  ASSERT_EQ(call.Generate(tpipe, {}, result), af::SUCCESS);
  EXPECT_NE(result.find("output_dims_0[5] = {1, 1, 1, 64, 4}"), std::string::npos);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 1, 11, 1}"), std::string::npos);
}

TEST(CodegenKernel, NddmaTailWithStoreConsumerKeepsCompactPitch) {
  af::AscGraph graph("store_tail");
  const auto width = af::Symbol("tile_width");
  auto rows = graph.CreateAxis("rows", af::Symbol(64));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", One);
  Data data("data", graph);
  Nddma load("load");
  af::ascir_op::Store store("store");
  load.x = data.y;
  store.x = load.y;
  auto src = graph.FindNode("load");
  auto dst = graph.FindNode("store");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  SetBroadcastTailLayouts(src, dst, rows, tile, lanes);

  codegen::Tiler tiler;
  for (const auto &axis : {rows, tile, lanes}) {
    ASSERT_EQ(tiler.AddAxis(axis), af::SUCCESS);
  }
  tiler.sizes.emplace_back(width, af::Symbol(11));
  tiler.actual_sizes.emplace_back(width, af::Symbol(4));
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(src->outputs[0]);
  codegen::ApiTensor operand;
  operand.id = src->outputs[0].attr.mem.tensor_id;
  codegen::NddmaApiCall call("DataCopyNddma");
  ASSERT_EQ(call.Init(src), af::SUCCESS);
  call.inputs.push_back(&operand);
  std::string result;
  ASSERT_EQ(call.Generate(tpipe, {}, result), af::SUCCESS);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 1, 4, 1}"), std::string::npos);
}

TEST(CodegenKernel, NddmaTailWithAdditionalBroadcastAxisKeepsCompactPitch) {
  af::AscGraph graph("additional_broadcast_axis");
  const auto width = af::Symbol("tile_width");
  auto rows = graph.CreateAxis("rows", af::Symbol(64));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", af::Symbol(30));
  Data data("data", graph);
  Nddma load("load");
  af::ascir_op::Broadcast broadcast("broadcast");
  load.x = data.y;
  broadcast.x = load.y;
  auto src = graph.FindNode("load");
  auto dst = graph.FindNode("broadcast");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  SetBroadcastTailLayouts(src, dst, rows, tile, lanes);

  const auto broadcast_width = width * af::Symbol(2);
  auto &output = dst->outputs[0].attr;
  output.repeats = {rows.size, broadcast_width, lanes.size};
  output.strides = output.vectorized_strides = {broadcast_width * lanes.size, lanes.size, One};
  const auto result = GenerateNddmaResult(src, dst, rows, tile, lanes, false);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 1, 4, 1}"), std::string::npos);
  EXPECT_EQ(result.find("output_stride_0[5] = {1, 1, 1, 11, 1}"), std::string::npos);
}

TEST(CodegenKernel, NddmaTailWithCommonRowBroadcastAliasKeepsCompactPitch) {
  af::AscGraph graph("common_row_broadcast_alias");
  const auto width = af::Symbol("tile_width");
  auto rows = graph.CreateAxis("rows", af::Symbol(64));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", af::Symbol(30));
  Data data("data", graph);
  Nddma load("load");
  af::ascir_op::Broadcast broadcast("broadcast");
  load.x = data.y;
  broadcast.x = load.y;
  auto src = graph.FindNode("load");
  auto dst = graph.FindNode("broadcast");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  SetBroadcastTailLayouts(src, dst, rows, tile, lanes);

  const auto result = GenerateNddmaResult(src, dst, rows, tile, lanes, true);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 1, 4, 1}"), std::string::npos);
  EXPECT_EQ(result.find("output_stride_0[5] = {1, 1, 1, 11, 1}"), std::string::npos);
}

TEST(CodegenKernel, NddmaTailWithElementwiseConsumerKeepsFullRowPitch) {
  af::AscGraph graph("elementwise_tail");
  const auto width = af::Symbol("tile_width");
  auto rows = graph.CreateAxis("rows", af::Symbol(64));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", af::Symbol(30));
  Data data("data", graph);
  Nddma load("load");
  af::ascir_op::Add add("add");
  graph.AddNode(load);
  graph.AddNode(add);
  load.x = data.y;
  add.x1 = load.y;
  add.x2 = load.y;
  auto src = graph.FindNode("load");
  auto dst = graph.FindNode("add");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  SetBroadcastTailLayouts(src, dst, rows, tile, lanes);
  dst->attr.api.compute_type = af::ComputeType::kComputeElewise;

  const auto result = GenerateNddmaResult(src, dst, rows, tile, lanes, false);
  EXPECT_NE(result.find("output_dims_0[5] = {1, 1, 1, 64, 4}"), std::string::npos);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 1, 11, 1}"), std::string::npos);
  EXPECT_EQ(result.find("output_stride_0[5] = {1, 1, 1, 4, 1}"), std::string::npos);
}

TEST(CodegenKernel, NddmaTailWithElementwiseAndStoreConsumersKeepsCompactPitch) {
  af::AscGraph graph("elementwise_and_store_tail");
  const auto width = af::Symbol("tile_width");
  auto rows = graph.CreateAxis("rows", af::Symbol(64));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", af::Symbol(30));
  Data data("data", graph);
  Nddma load("load");
  af::ascir_op::Add add("add");
  af::ascir_op::Store store("store");
  graph.AddNode(load);
  graph.AddNode(add);
  graph.AddNode(store);
  load.x = data.y;
  add.x1 = load.y;
  add.x2 = load.y;
  store.x = load.y;
  auto src = graph.FindNode("load");
  auto dst = graph.FindNode("add");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  SetBroadcastTailLayouts(src, dst, rows, tile, lanes);
  dst->attr.api.compute_type = af::ComputeType::kComputeElewise;
  auto store_node = graph.FindNode("store");
  ASSERT_NE(store_node, nullptr);
  store_node->attr.api.compute_type = af::ComputeType::kComputeStore;

  const auto result = GenerateNddmaResult(src, dst, rows, tile, lanes, false);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 1, 4, 1}"), std::string::npos);
  EXPECT_EQ(result.find("output_stride_0[5] = {1, 1, 1, 11, 1}"), std::string::npos);
}

TEST(CodegenKernel, NddmaBroadcastAxesTailWithElementwiseConsumerKeepsFullRowPitch) {
  af::AscGraph graph("broadcast_axes_tail");
  const auto width = af::Symbol("tile_width");
  auto cols = graph.CreateAxis("cols", af::Symbol(8));
  auto tile = graph.CreateAxis("tile", af::Axis::kAxisTypeTileInner, width, {}, -1);
  auto lanes = graph.CreateAxis("lanes", af::Symbol(32));
  Data data("data", graph);
  Nddma load("load");
  af::ascir_op::Add add("add");
  graph.AddNode(load);
  graph.AddNode(add);
  load.x = data.y;
  add.x1 = load.y;
  add.x2 = load.y;
  auto src = graph.FindNode("load");
  auto dst = graph.FindNode("add");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  const auto cols_size = af::Symbol(8);
  const auto lanes_size = af::Symbol(32);
  const std::vector<af::AxisId> axes{cols.id, tile.id, lanes.id};
  auto &input = src->outputs[0].attr;
  input.axis = input.vectorized_axis = axes;
  input.repeats = {cols_size, width, lanes_size};
  input.strides = {Zero, One, Zero};
  input.vectorized_strides = {width * lanes_size, lanes_size, One};
  input.dtype = ge::DT_FLOAT;
  input.mem.position = af::Position::kPositionVecIn;
  input.mem.tensor_id = 0;
  auto &output = dst->outputs[0].attr;
  output.axis = output.vectorized_axis = axes;
  output.repeats = {cols_size, width, lanes_size};
  output.strides = output.vectorized_strides = {width * lanes_size, lanes_size, One};
  output.dtype = ge::DT_FLOAT;
  output.mem.position = af::Position::kPositionVecCalc;
  output.mem.tensor_id = 1;
  dst->attr.api.compute_type = af::ComputeType::kComputeElewise;

  const auto result = GenerateNddmaResult(src, dst, cols, tile, lanes, false);
  EXPECT_NE(result.find("output_dims_0[5] = {1, 1, 8, 4, 32}"), std::string::npos);
  EXPECT_NE(result.find("output_stride_0[5] = {1, 1, 352, 32, 1}"), std::string::npos);
  EXPECT_EQ(result.find("output_stride_0[5] = {1, 1, 128, 32, 1}"), std::string::npos);
}

static std::vector<af::Axis> CreateLoopedTailAxes(af::AscGraph &graph, const af::Expression &width) {
  const auto two = af::Symbol(2);
  std::vector<af::Axis> axes;
  for (size_t idx = 0UL; idx < 8UL; idx++) {
    const auto name = "z" + std::to_string(idx);
    axes.emplace_back(idx == 4UL ? graph.CreateAxis(name, af::Axis::kAxisTypeTileInner, width, {}, -1)
                                 : graph.CreateAxis(name, two));
  }
  return axes;
}

static void SetLoopedTailLayout(const af::AscNodePtr &node, const std::vector<af::Axis> &axes,
                                const af::Expression &width, af::Position position, int64_t tensor_id) {
  const auto two = af::Symbol(2);
  std::vector<af::AxisId> vectorized_axes;
  for (size_t idx = 1UL; idx < axes.size(); idx++) {
    vectorized_axes.emplace_back(axes[idx].id);
  }
  const std::vector<af::Expression> strides{
      width * af::Symbol(64), width * af::Symbol(16), width * af::Symbol(8), af::Symbol(8), af::Symbol(4), two, One};
  auto &attr = node->outputs[0].attr;
  attr.axis = attr.vectorized_axis = vectorized_axes;
  attr.repeats = {two, two, two, width, two, two, two};
  attr.strides = strides;
  attr.vectorized_strides = strides;
  attr.dtype = ge::DT_FLOAT;
  attr.mem.position = position;
  attr.mem.tensor_id = tensor_id;
}

static codegen::DataCopyParams CreateLoopedTailDataCopyParams(const af::Expression &width) {
  const auto two = af::Symbol(2);
  codegen::DataCopyParams param;
  param.repeats = {two, two, two, width, two, two, two};
  param.gm_strides = {
      width * af::Symbol(64), width * af::Symbol(16), width * af::Symbol(8), af::Symbol(8), af::Symbol(4), two, One};
  param.ub_strides = param.gm_strides;
  return param;
}

static std::string GenerateLoopedNddma(codegen::TPipe &tpipe, const codegen::DataCopyParams &param,
                                       const std::string &padding_mode) {
  const auto *gm_tensor = tpipe.GetTensor(1);
  const auto *ub_tensor = tpipe.GetTensor(0);
  if (gm_tensor == nullptr || ub_tensor == nullptr) {
    ADD_FAILURE() << "Looped tail tensors are not registered in tpipe.";
    return "";
  }
  std::stringstream ss;
  codegen::CreateNddmaCall(tpipe, *gm_tensor, *ub_tensor, "0", param, af::ops::Zero, padding_mode, ss);
  return ss.str();
}

TEST(CodegenKernel, NddmaLoopedCallUsesResolvedPaddingMode) {
  af::AscGraph graph("looped_tail");
  const auto width = af::Symbol("tile_width");
  const auto axes = CreateLoopedTailAxes(graph, width);
  Data data("data", graph);
  Nddma load("load");
  af::ascir_op::Add add("add");
  graph.AddNode(load);
  graph.AddNode(add);
  load.x = data.y;
  add.x1 = load.y;
  add.x2 = load.y;
  auto src = graph.FindNode("load");
  auto dst = graph.FindNode("add");
  auto data_node = graph.FindNode("data");
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  ASSERT_NE(data_node, nullptr);
  SetLoopedTailLayout(src, axes, width, af::Position::kPositionVecIn, 0);
  SetLoopedTailLayout(dst, axes, width, af::Position::kPositionVecCalc, 1);
  dst->attr.api.compute_type = af::ComputeType::kComputeElewise;
  auto &data_output = data_node->outputs[0].attr;
  data_output.mem.position = af::Position::kPositionGM;
  data_output.mem.tensor_id = 1;
  data_output.dtype = ge::DT_FLOAT;

  codegen::Tiler tiler;
  for (const auto &axis : axes) {
    ASSERT_EQ(tiler.AddAxis(axis), af::SUCCESS);
  }
  tiler.sizes.emplace_back(width, af::Symbol(8));
  tiler.actual_sizes.emplace_back(width, af::Symbol(3));
  codegen::TPipe tpipe("tpipe", tiler);
  tpipe.AddTensor(src->outputs[0]);
  tpipe.AddTensor(data_node->outputs[0]);
  const auto param = CreateLoopedTailDataCopyParams(width);
  const auto compact = GenerateLoopedNddma(tpipe, param, "AscendC::PaddingMode::Compact");
  const auto normal = GenerateLoopedNddma(tpipe, param, "AscendC::PaddingMode::Normal");
  EXPECT_NE(compact.find("output_stride_0[5] = {24, 8, 4, 2, 1};"), std::string::npos);
  EXPECT_NE(normal.find("output_stride_0[5] = {64, 8, 4, 2, 1};"), std::string::npos);
}
