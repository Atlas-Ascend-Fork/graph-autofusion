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

#include "asc_graph_builder.h"
#include "ascendc_ir.h"
#include "graph/ascendc_ir/ascendc_ir_core/improve_precision_cast.h"
#include "common/platform_context.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "optimize/graph_pass/floor_div_operand_dtype_consistency_pass.h"
#include "optimize/pre_process/improve_precision.h"

using namespace ge;
using namespace af::testing;

namespace af {
namespace {
constexpr const char *kUpcastNodeName = "floordiv0_DtypeCast";
// 精度提升流程在 Load 后插入升精度 Cast 时使用的命名格式
constexpr const char *kUpcastAfterLoadName = "Cast_load0_7";
const Expression kZero = Symbol(0);
const Expression kOne = Symbol(1);

class TestFloorDivOperandDtypeConsistencyPass : public ::testing::Test {
 protected:
  void SetUp() override {
    ge::PlatformContext::GetInstance().SetPlatform("2201");
  }

  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
  }
};

void ExpectSingleDataEdge(AscGraph &graph, const std::string &src_name, const std::string &dst_name) {
  const auto src_node = graph.FindNode(src_name.c_str());
  ASSERT_NE(src_node, nullptr);
  const auto out_anchor = src_node->GetOutDataAnchor(0);
  ASSERT_NE(out_anchor, nullptr);
  const auto peer_in_anchors = out_anchor->GetPeerInDataAnchors();
  ASSERT_EQ(peer_in_anchors.size(), 1U);
  ASSERT_NE(peer_in_anchors.at(0), nullptr);
  ASSERT_NE(peer_in_anchors.at(0)->GetOwnerNode(), nullptr);
  EXPECT_EQ(peer_in_anchors.at(0)->GetOwnerNode()->GetName(), dst_name);
}

// 单输入节点的输入、输出 dtype：输入取自生产节点的输出
void ExpectUnaryNodeDtype(AscGraph &graph, const std::string &name, DataType input_dtype, DataType output_dtype) {
  const auto node = graph.FindNode(name.c_str());
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(static_cast<DataType>(node->outputs[0].attr.dtype), output_dtype);
  EXPECT_EQ(static_cast<DataType>(node->inputs[0].attr.dtype), input_dtype);
  EXPECT_EQ(node->GetOpDesc()->GetOutputDesc(0).GetDataType(), output_dtype);
}

// 被 pass 改写过的节点，其输入描述与生产节点的输出描述保持一致
void ExpectInputDescDtype(AscGraph &graph, const std::string &name, uint32_t input_idx, DataType dtype) {
  const auto node = graph.FindNode(name.c_str());
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(node->GetOpDesc()->GetInputDesc(input_idx).GetDataType(), dtype);
}

Status RunPass(AscGraph &graph) {
  optimize::FloorDivOperandDtypeConsistencyPass pass;
  return pass.RunPass(graph);
}

// floor_div(scalar, exp(abs(x)))：scalar 是 shape 全 1 的 fp16 输入，exp(abs(x)) 在子图内按 fp32 计算
AscGraph BuildScalarFloorDivGraph() {
  return AscGraphBuilder("scalar_floor_div")
      .Loops({Sym(4), Sym(8)})
      .Data("data0", 0, DT_FLOAT16)
      .Load("load0", "data0")
      .Cast(kUpcastAfterLoadName, "load0", DT_FLOAT)
      .Abs("abs0", kUpcastAfterLoadName)
      .Exp("exp0", "abs0")
      .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
      .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
      .Cast("cast1", "load1", DT_FLOAT)
      .Broadcast("brc0", "cast1", {0, 1})
      .FloorDiv("floordiv0", "brc0", "exp0")
      .Store("store0", "floordiv0")
      .Output("output0", "store0", 0, DT_FLOAT)
      .Build();
}

// 图保持原状：升精度 Cast 仍在 Load 之后，Abs、Exp 仍按 fp32 计算
void ExpectGraphUntouched(AscGraph &graph) {
  EXPECT_NE(graph.FindNode(kUpcastAfterLoadName), nullptr);
  ExpectSingleDataEdge(graph, "load0", kUpcastAfterLoadName);
  ExpectSingleDataEdge(graph, kUpcastAfterLoadName, "abs0");
  ExpectSingleDataEdge(graph, "abs0", "exp0");
  ExpectUnaryNodeDtype(graph, kUpcastAfterLoadName, DT_FLOAT16, DT_FLOAT);
  ExpectUnaryNodeDtype(graph, "abs0", DT_FLOAT, DT_FLOAT);
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT, DT_FLOAT);
}
}  // namespace

TEST_F(TestFloorDivOperandDtypeConsistencyPass, ScalarOperandMovesUpcastAfterExp) {
  auto graph = BuildScalarFloorDivGraph();
  const auto exp_repeats = graph.FindNode("exp0")->outputs[0].attr.repeats;
  const auto exp_strides = graph.FindNode("exp0")->outputs[0].attr.strides;

  ASSERT_EQ(RunPass(graph), SUCCESS);

  // 节点数不变：Load 后的 Cast 被移到 Exp 之后
  EXPECT_EQ(graph.FindNode(kUpcastAfterLoadName), nullptr);
  ExpectSingleDataEdge(graph, "load0", "abs0");
  ExpectSingleDataEdge(graph, "abs0", "exp0");
  ExpectSingleDataEdge(graph, "exp0", kUpcastNodeName);
  ExpectSingleDataEdge(graph, kUpcastNodeName, "floordiv0");
  ExpectUnaryNodeDtype(graph, "abs0", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, kUpcastNodeName, DT_FLOAT16, DT_FLOAT);
  ExpectInputDescDtype(graph, "abs0", 0, DT_FLOAT16);
  ExpectInputDescDtype(graph, "exp0", 0, DT_FLOAT16);
  ExpectInputDescDtype(graph, kUpcastNodeName, 0, DT_FLOAT16);
  const auto upcast_node = graph.FindNode(kUpcastNodeName);
  ASSERT_NE(upcast_node, nullptr);
  EXPECT_EQ(upcast_node->outputs[0].attr.repeats, exp_repeats);
  EXPECT_EQ(upcast_node->outputs[0].attr.strides, exp_strides);

  // 标量操作数一侧不受影响
  ExpectSingleDataEdge(graph, "load1", "cast1");
  ExpectSingleDataEdge(graph, "cast1", "brc0");
  ExpectUnaryNodeDtype(graph, "cast1", DT_FLOAT16, DT_FLOAT);
  ExpectUnaryNodeDtype(graph, "brc0", DT_FLOAT, DT_FLOAT);
  ExpectInputDescDtype(graph, "floordiv0", 1, DT_FLOAT);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, ComputedOperandAtFirstInputIsRewritten) {
  auto graph = BuildScalarFloorDivGraph();
  const auto floor_div = graph.FindNode("floordiv0");
  ASSERT_NE(floor_div, nullptr);
  const auto scalar_in_anchor = floor_div->GetInDataAnchor(0);
  const auto exp_in_anchor = floor_div->GetInDataAnchor(1);
  ASSERT_NE(scalar_in_anchor, nullptr);
  ASSERT_NE(exp_in_anchor, nullptr);
  ASSERT_EQ(af::GraphUtils::RemoveEdge(scalar_in_anchor->GetPeerOutAnchor(), scalar_in_anchor), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::RemoveEdge(exp_in_anchor->GetPeerOutAnchor(), exp_in_anchor), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(graph.FindNode("exp0")->GetOutDataAnchor(0), scalar_in_anchor), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(graph.FindNode("brc0")->GetOutDataAnchor(0), exp_in_anchor), af::GRAPH_SUCCESS);

  ASSERT_EQ(RunPass(graph), SUCCESS);

  ExpectSingleDataEdge(graph, "exp0", kUpcastNodeName);
  ExpectSingleDataEdge(graph, kUpcastNodeName, "floordiv0");
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, kUpcastNodeName, DT_FLOAT16, DT_FLOAT);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, BroadcastAfterExpIsComputedInFp16) {
  auto graph = AscGraphBuilder("broadcast_after_exp")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, {kOne, Sym(8)}, {kZero, kOne}, DT_FLOAT16)
                   .Load("load0", "data0", {kOne, Sym(8)}, {kZero, kOne})
                   .Cast(kUpcastAfterLoadName, "load0", DT_FLOAT)
                   .Abs("abs0", kUpcastAfterLoadName)
                   .Exp("exp0", "abs0")
                   .Broadcast("brc1", "exp0", {0})
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "brc1")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();

  ASSERT_EQ(RunPass(graph), SUCCESS);

  EXPECT_EQ(graph.FindNode(kUpcastAfterLoadName), nullptr);
  ExpectSingleDataEdge(graph, "exp0", "brc1");
  ExpectSingleDataEdge(graph, "brc1", kUpcastNodeName);
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, "brc1", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, kUpcastNodeName, DT_FLOAT16, DT_FLOAT);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, FullShapeOperandIsNotRewritten) {
  // 另一个操作数是普通张量而不是 shape 全 1 的标量
  auto graph = AscGraphBuilder("tensor_floor_div")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast(kUpcastAfterLoadName, "load0", DT_FLOAT)
                   .Abs("abs0", kUpcastAfterLoadName)
                   .Exp("exp0", "abs0")
                   .Data("data1", 1, DT_FLOAT16)
                   .Load("load1", "data1")
                   .Cast("cast1", "load1", DT_FLOAT)
                   .FloorDiv("floordiv0", "cast1", "exp0")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();

  ASSERT_EQ(RunPass(graph), SUCCESS);

  ExpectGraphUntouched(graph);
  EXPECT_EQ(graph.FindNode(kUpcastNodeName), nullptr);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, UnsupportedOpInChainIsNotRewritten) {
  auto graph = AscGraphBuilder("chain_with_neg")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast(kUpcastAfterLoadName, "load0", DT_FLOAT)
                   .Abs("abs0", kUpcastAfterLoadName)
                   .Neg("neg0", "abs0")
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "neg0")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();

  ASSERT_EQ(RunPass(graph), SUCCESS);

  EXPECT_NE(graph.FindNode(kUpcastAfterLoadName), nullptr);
  ExpectSingleDataEdge(graph, "load0", kUpcastAfterLoadName);
  ExpectSingleDataEdge(graph, kUpcastAfterLoadName, "abs0");
  ExpectUnaryNodeDtype(graph, "abs0", DT_FLOAT, DT_FLOAT);
  ExpectUnaryNodeDtype(graph, "neg0", DT_FLOAT, DT_FLOAT);
  EXPECT_EQ(graph.FindNode(kUpcastNodeName), nullptr);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, SharedChainNodeIsNotRewritten) {
  // Exp 同时被 FloorDiv 和另一个 Store 使用，改 dtype 会影响链外的算子
  auto graph = AscGraphBuilder("shared_exp")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast(kUpcastAfterLoadName, "load0", DT_FLOAT)
                   .Abs("abs0", kUpcastAfterLoadName)
                   .Exp("exp0", "abs0")
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "exp0")
                   .Cast("cast2", "exp0", DT_FLOAT16)
                   .Store("store0", "floordiv0")
                   .Store("store1", "cast2")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Output("output1", "store1", 1, DT_FLOAT16)
                   .Build();

  ASSERT_EQ(RunPass(graph), SUCCESS);

  ExpectGraphUntouched(graph);
  EXPECT_EQ(graph.FindNode(kUpcastNodeName), nullptr);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, ChainAlreadyInInterfaceDtypeIsNotRewritten) {
  auto graph = AscGraphBuilder("already_fp16")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Exp("exp0", "abs0")
                   .Cast("Cast_exp0_1", "exp0", DT_FLOAT)
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "Cast_exp0_1")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();

  ASSERT_EQ(RunPass(graph), SUCCESS);

  ExpectSingleDataEdge(graph, "exp0", "Cast_exp0_1");
  ExpectSingleDataEdge(graph, "Cast_exp0_1", "floordiv0");
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, "Cast_exp0_1", DT_FLOAT16, DT_FLOAT);
  EXPECT_EQ(graph.FindNode(kUpcastNodeName), nullptr);
}
TEST_F(TestFloorDivOperandDtypeConsistencyPass, UpcastCastAfterBroadcastIsRewritten) {
  // 升精度 Cast 被挪到 Broadcast 之后时，节点名仍按 Load 命名
  auto graph = AscGraphBuilder("upcast_after_broadcast")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, {kOne, Sym(8)}, {kZero, kOne}, DT_FLOAT16)
                   .Load("load0", "data0", {kOne, Sym(8)}, {kZero, kOne})
                   .Broadcast("brc1", "load0", {0})
                   .Cast(kUpcastAfterLoadName, "brc1", DT_FLOAT)
                   .Abs("abs0", kUpcastAfterLoadName)
                   .Exp("exp0", "abs0")
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "exp0")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();

  ASSERT_EQ(RunPass(graph), SUCCESS);

  EXPECT_EQ(graph.FindNode(kUpcastAfterLoadName), nullptr);
  ExpectSingleDataEdge(graph, "load0", "brc1");
  ExpectSingleDataEdge(graph, "brc1", "abs0");
  ExpectSingleDataEdge(graph, "exp0", kUpcastNodeName);
  ExpectUnaryNodeDtype(graph, "brc1", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, "abs0", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT16, DT_FLOAT16);
  ExpectUnaryNodeDtype(graph, kUpcastNodeName, DT_FLOAT16, DT_FLOAT);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, ExplicitUpcastCastIsNotRewritten) {
  // 模型里显式写的 Cast(fp16 -> fp32)：不开 AutoFuse 时 Abs、Exp 按 fp32 计算，改写成 fp16 反而会与不开 AutoFuse
  // 的结果不一致
  auto graph = AscGraphBuilder("explicit_upcast")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("upcast_in_model/Cast_0", "load0", DT_FLOAT)
                   .Abs("abs0", "upcast_in_model/Cast_0")
                   .Exp("exp0", "abs0")
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "exp0")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();

  ASSERT_EQ(RunPass(graph), SUCCESS);

  ExpectSingleDataEdge(graph, "load0", "upcast_in_model/Cast_0");
  ExpectSingleDataEdge(graph, "upcast_in_model/Cast_0", "abs0");
  ExpectUnaryNodeDtype(graph, "abs0", DT_FLOAT, DT_FLOAT);
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT, DT_FLOAT);
  EXPECT_EQ(graph.FindNode(kUpcastNodeName), nullptr);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, UpcastCastNamedAfterOtherNodeIsNotRewritten) {
  // 节点名只认“Cast_ + 该链 Load 的名字 + _ + 序号”，按其他节点命名的 Cast 不改写
  auto graph = AscGraphBuilder("upcast_named_after_other")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("Cast_load1_7", "load0", DT_FLOAT)
                   .Abs("abs0", "Cast_load1_7")
                   .Exp("exp0", "abs0")
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "exp0")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();

  ASSERT_EQ(RunPass(graph), SUCCESS);

  ExpectSingleDataEdge(graph, "load0", "Cast_load1_7");
  ExpectSingleDataEdge(graph, "Cast_load1_7", "abs0");
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT, DT_FLOAT);
  EXPECT_EQ(graph.FindNode(kUpcastNodeName), nullptr);
}
TEST_F(TestFloorDivOperandDtypeConsistencyPass, MarkedCastIsRewritten) {
  // 带 IR 属性标记的 Cast 一定是精度提升流程插入的，与节点名无关
  auto graph = AscGraphBuilder("marked_upcast")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("upcast_marked/Cast_0", "load0", DT_FLOAT)
                   .Abs("abs0", "upcast_marked/Cast_0")
                   .Exp("exp0", "abs0")
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "exp0")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();
  af::MarkImprovePrecisionCast(graph.FindNode("upcast_marked/Cast_0"));

  ASSERT_EQ(RunPass(graph), SUCCESS);

  EXPECT_EQ(graph.FindNode("upcast_marked/Cast_0"), nullptr);
  ExpectSingleDataEdge(graph, "load0", "abs0");
  ExpectSingleDataEdge(graph, "exp0", kUpcastNodeName);
  ExpectUnaryNodeDtype(graph, "exp0", DT_FLOAT16, DT_FLOAT16);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, MarkerSurvivesGraphSerialization) {
  // GE 前端插入的 Cast 经 AscGraph 序列化后交给 AF，标记需要随图保留
  auto graph = AscGraphBuilder("marked_roundtrip")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("cast_marked", "load0", DT_FLOAT)
                   .Data("data1", 1, DT_FLOAT16)
                   .Load("load1", "data1")
                   .Cast("cast_plain", "load1", DT_FLOAT)
                   .FloorDiv("floordiv0", "cast_marked", "cast_plain")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();
  af::MarkImprovePrecisionCast(graph.FindNode("cast_marked"));
  std::string serialized;
  ASSERT_EQ(af::AscGraphUtils::SerializeToReadable(graph, serialized), af::SUCCESS);
  AscGraph deserialized("marked_roundtrip_copy");
  ASSERT_EQ(af::AscGraphUtils::DeserializeFromReadable(serialized, deserialized), af::SUCCESS);

  EXPECT_TRUE(af::IsImprovePrecisionCast(deserialized.FindNode("cast_marked")));
  EXPECT_FALSE(af::IsImprovePrecisionCast(deserialized.FindNode("cast_plain")));
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, ImprovePrecisionMarksInsertedCast) {
  auto graph = AscGraphBuilder("improve_precision_marks_cast")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Exp("exp0", "abs0")
                   .Store("store0", "exp0")
                   .Output("output0", "store0", 0, DT_FLOAT16)
                   .Build();

  ASSERT_EQ(af::pre_process::ImprovePrecisionForAscGraph(graph), af::SUCCESS);

  size_t cast_count = 0U;
  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetType() != "Cast") {
      continue;
    }
    cast_count++;
    EXPECT_TRUE(af::IsImprovePrecisionCast(node)) << node->GetName();
  }
  EXPECT_GT(cast_count, 0U);
}
TEST_F(TestFloorDivOperandDtypeConsistencyPass, ChainWithoutUpcastCastIsNotRewritten) {
  // 计算链上没有升精度 Cast：Broadcast 直接把 fp16 的 Load 结果标成 fp32，链上没有可识别的升精度 Cast
  auto graph = AscGraphBuilder("chain_without_upcast")
                   .Loops({Sym(4), Sym(8)})
                   .Data("data0", 0, {kOne, Sym(8)}, {kZero, kOne}, DT_FLOAT16)
                   .Load("load0", "data0", {kOne, Sym(8)}, {kZero, kOne})
                   .Broadcast("brc1", "load0", {0})
                   .Abs("abs0", "brc1")
                   .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
                   .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
                   .Cast("cast1", "load1", DT_FLOAT)
                   .Broadcast("brc0", "cast1", {0, 1})
                   .FloorDiv("floordiv0", "brc0", "abs0")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT)
                   .Build();
  graph.FindNode("brc1")->outputs[0].attr.dtype = DT_FLOAT;
  graph.FindNode("abs0")->outputs[0].attr.dtype = DT_FLOAT;

  ASSERT_EQ(RunPass(graph), SUCCESS);

  ExpectSingleDataEdge(graph, "load0", "brc1");
  ExpectSingleDataEdge(graph, "brc1", "abs0");
  ExpectUnaryNodeDtype(graph, "abs0", DT_FLOAT, DT_FLOAT);
  EXPECT_EQ(graph.FindNode(kUpcastNodeName), nullptr);
}

TEST_F(TestFloorDivOperandDtypeConsistencyPass, MarkerHelpersTolerateNullNode) {
  ASSERT_NO_FATAL_FAILURE(af::MarkImprovePrecisionCast(nullptr));
  EXPECT_FALSE(af::IsImprovePrecisionCast(nullptr));
}
}  // namespace af
