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
#include "ascir_ops.h"
#include "codegen_kernel.h"

namespace {
class CvBroadcastTmp : public testing::Test {
 protected:
  void SetUp() override {
    af::Axis batch{
        .id = 0, .name = "batch", .type = af::Axis::Type::kAxisTypeOriginal, .size = af::Symbol(2), .from = {}};
    af::Axis m{.id = 1, .name = "m", .type = af::Axis::Type::kAxisTypeOriginal, .size = af::Symbol(17), .from = {}};
    af::Axis n{.id = 2, .name = "n", .type = af::Axis::Type::kAxisTypeOriginal, .size = af::Symbol(37), .from = {}};
    af::Axis outer{
        .id = 3, .name = "nT", .type = af::Axis::Type::kAxisTypeTileOuter, .size = af::Symbol(1), .from = {}};
    af::Axis inner{.id = 4, .name = "nt", .type = af::Axis::Type::kAxisTypeTileInner, .size = tile, .from = {}};
    outer.from = inner.from = {n.id};
    outer.split_pair_other_id = inner.id;
    inner.split_pair_other_id = outer.id;
    for (const auto &axis : {batch, m, n, outer, inner}) {
      ASSERT_EQ(kernel.tiler.AddAxis(axis), af::SUCCESS);
    }
    kernel.tiler.AddSizeVar(af::SizeVar(tile));
    kernel.tiler.AddSizeVar(af::SizeVar(af::Symbol("unused_size")));
    kernel.root_loop.AddLoop(new codegen::Loop(batch.id));
    auto *batch_loop = kernel.root_loop.bodys.back().loop;
    batch_loop->AddLoop(new codegen::Loop(m.id));
    batch_loop->bodys.back().loop->AddLoop(new codegen::Loop(outer.id));
    kernel.tpipe.cv_fusion_type = ascir::CubeTemplateType::kUBFuse;
    kernel.tpipe.cv_output_broadcast = true;
    kernel.tpipe.cv_batch_axes = {batch.id};
    kernel.tpipe.cv_m_axis = m.id;
    kernel.tpipe.cv_n_axis = n.id;
  }

  af::Expression tile = af::Symbol("nt_size");
  codegen::Kernel kernel{"cv_broadcast_tmp"};
};

TEST_F(CvBroadcastTmp, NestedTileCapacityCoversNAndMBroadcastWithoutDoubleCountingRows) {
  for (bool m_broadcast : {false, true}) {
    kernel.tpipe.cv_m_broadcast = m_broadcast;
    std::string generated;
    ASSERT_EQ(kernel.root_loop.ActualSizeDefine(kernel.tiler, kernel.tpipe, "float", generated), af::SUCCESS);
    const auto expected = m_broadcast ? "stage_size / KernelUtils::Max(int64_t{1}, cv_m_size)" : "stage_size";
    EXPECT_NE(generated.find("int64_t nt_actual_size = " + std::string(expected) + ";"), std::string::npos);
    EXPECT_EQ(kernel.tiler.ActualSize(tile), "nt_actual_size");
  }
}

TEST_F(CvBroadcastTmp, CallbackUsesCapacityAliasInInitAndFragmentAliasInStage) {
  af::AscGraph graph("cv_broadcast_tmp");
  af::ascir_op::Data data("data", graph);
  af::ascir_op::Load load("load");
  graph.AddNode(load);
  load.x = data.y;
  auto node = graph.FindNode("load");
  auto &tensor = node->outputs[0].attr;
  tensor.dtype = ge::DT_FLOAT;
  tensor.axis = {0, 1, 2};
  tensor.repeats = {af::Symbol(2), af::Symbol(17), af::Symbol(1)};
  tensor.strides = {af::Symbol(17), af::Symbol(1), af::Symbol(0)};
  tensor.mem.tensor_id = 0;
  ASSERT_EQ(kernel.tpipe.AddTensor(node->outputs[0]), af::SUCCESS);
  kernel.tpipe.cube_output_tensor_id = 0;
  std::string position = "TPosition::VECCALC";
  auto &buffer = kernel.tpipe.bufs.emplace(0, codegen::TBuf(0, af::Position::kPositionVecCalc, position)).first->second;
  buffer.tmp_buf_size_list = {tile * af::Symbol(12), af::Symbol(256)};
  buffer.tmp_buf_reuse = true;
  std::stringstream generated;
  ASSERT_EQ(kernel.GenerateVecFuncOfCVFusion(generated, false, false, true, true), af::SUCCESS);
  EXPECT_EQ(generated.str().find("t->nt_size"), std::string::npos);
  EXPECT_NE(generated.str().find("int64_t nt_actual_size = stage_size;"), std::string::npos);
  EXPECT_NE(generated.str().find("int64_t nt_actual_size = curAivN;"), std::string::npos);
  EXPECT_EQ(kernel.tiler.Size(tile), "t->nt_size");
  EXPECT_EQ(kernel.tiler.Size(af::Symbol("unused_size")), "t->unused_size");
}

TEST_F(CvBroadcastTmp, OrdinaryVectorAndConvRetainTheirExistingSizeMapping) {
  for (bool conv : {false, true}) {
    kernel.tpipe.cv_output_broadcast = conv;
    kernel.tpipe.is_conv2d = conv;
    std::string generated;
    ASSERT_EQ(kernel.root_loop.ActualSizeDefine(kernel.tiler, kernel.tpipe, "float", generated), af::SUCCESS);
    EXPECT_TRUE(generated.empty());
    EXPECT_EQ(kernel.tiler.ActualSize(tile), "t->nt_size");
    EXPECT_EQ(kernel.tiler.Size(tile), "t->nt_size");
  }
}
class RecordAxes : public codegen::ApiCall {
 public:
  RecordAxes() : ApiCall("RecordAxes") {}
  using ApiCall::Generate;
  af::Status Generate(const codegen::TPipe &, const std::vector<ascir::AxisId> &axes,
                      const std::vector<std::reference_wrapper<const codegen::Tensor>> &,
                      const std::vector<std::reference_wrapper<const codegen::Tensor>> &,
                      std::string &) const override {
    generated_axes = axes;
    return af::SUCCESS;
  }
  mutable std::vector<ascir::AxisId> generated_axes;
};

TEST_F(CvBroadcastTmp, LocalVectorOffsetsOmitOnlyCallbackRebasedAxes) {
  RecordAxes call;
  call.unit = af::ComputeUnit::kUnitVector;
  std::string generated;
  ASSERT_EQ(call.Generate(kernel.tpipe, {0, 1, 3, 4}, generated), af::SUCCESS);
  EXPECT_EQ(call.generated_axes, (std::vector<ascir::AxisId>{4}));
  EXPECT_EQ(kernel.tiler.Size(tile), "t->nt_size");
}

TEST_F(CvBroadcastTmp, TransferOffsetsAndNonBroadcastPathsKeepTheirOriginalAxes) {
  for (bool is_conv : {false, true}) {
    for (auto unit : {af::ComputeUnit::kUnitMTE2, af::ComputeUnit::kUnitMTE3, af::ComputeUnit::kUnitVector}) {
      kernel.tpipe.is_conv2d = is_conv;
      kernel.tpipe.cv_output_broadcast = unit != af::ComputeUnit::kUnitVector;
      RecordAxes call;
      call.unit = unit;
      std::string generated;
      ASSERT_EQ(call.Generate(kernel.tpipe, {0, 1, 3, 4}, generated), af::SUCCESS);
      EXPECT_EQ(call.generated_axes, (std::vector<ascir::AxisId>{0, 1, 3, 4}));
    }
  }
}
}  // namespace
