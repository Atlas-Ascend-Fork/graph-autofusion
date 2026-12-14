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

#include "ascir.h"
#include "ascir_ops.h"
#include "ascgraph_info_complete.h"
#include "common/platform_context.h"
#include "optimize/graph_pass/pass_runner_handler.h"
#include "optimize/pre_process/pre_process.h"
#include "runtime_stub.h"
#include "tests/framework/easy_asc_graph/asc_graph_builder.h"

using namespace ge;
using namespace af::testing;

namespace {
const af::Expression kZero = af::Symbol(0);
const af::Expression kOne = af::Symbol(1);

class TestFloorDivOperandDtypeConsistencyST : public ::testing::Test {
 protected:
  void SetUp() override {
    ge::PlatformContext::GetInstance().Reset();
    ge::RuntimeStub::SetInstance(std::make_shared<ge::RuntimeStub>());
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }

  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
};

// floor_div(scalar, exp(abs(x)))，接口 dtype 为 fp16
AscGraph BuildFp16ScalarFloorDivGraph() {
  return AscGraphBuilder("st_fp16_scalar_floor_div")
      .Loops({Sym(64), Sym(64)})
      .Data("data0", 0, DT_FLOAT16)
      .Load("load0", "data0")
      .Abs("abs0", "load0")
      .Exp("exp0", "abs0")
      .Data("scalar", 1, {kOne, kOne}, {kZero, kZero}, DT_FLOAT16)
      .Load("load1", "scalar", {kOne, kOne}, {kZero, kZero})
      .Broadcast("brc0", "load1", {0, 1})
      .FloorDiv("floordiv0", "brc0", "exp0")
      .Store("store0", "floordiv0")
      .Output("output0", "store0", 0, DT_FLOAT16)
      .Build();
}

DataType GetOutputDtype(const af::AscNodePtr &node) {
  return node->outputs[0].attr.dtype;
}

// FloorDiv 的第 input_idx 个输入的生产节点
af::AscNodePtr GetProducer(const af::AscNodePtr &node, int32_t input_idx) {
  const auto in_anchor = node->GetInDataAnchor(input_idx);
  EXPECT_NE(in_anchor, nullptr);
  if (in_anchor == nullptr) {
    return nullptr;
  }
  const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  EXPECT_NE(peer_out_anchor, nullptr);
  if (peer_out_anchor == nullptr) {
    return nullptr;
  }
  return std::dynamic_pointer_cast<af::AscNode>(peer_out_anchor->GetOwnerNode());
}

Status RunPassRunner(AscGraph &graph) {
  GE_ASSERT_SUCCESS(optimize::AscGraphInfoComplete::CompleteApiInfo(graph));
  return optimize::autoschedule::PassRunnerHandler::RunPasses(graph);
}

// 升精度 Cast 位于 Exp 与 FloorDiv 之间，Abs、Exp 按 fp16 计算
void ExpectOperandUpcastBeforeFloorDiv(AscGraph &graph) {
  const auto floor_div = graph.FindNode("floordiv0");
  const auto exp_node = graph.FindNode("exp0");
  const auto abs_node = graph.FindNode("abs0");
  ASSERT_NE(floor_div, nullptr);
  ASSERT_NE(exp_node, nullptr);
  ASSERT_NE(abs_node, nullptr);
  EXPECT_EQ(GetOutputDtype(exp_node), DT_FLOAT16);
  EXPECT_EQ(GetOutputDtype(abs_node), DT_FLOAT16);
  const auto upcast_node = GetProducer(floor_div, 1);
  ASSERT_NE(upcast_node, nullptr);
  EXPECT_TRUE(af::ops::IsOps<af::ascir_op::Cast>(upcast_node));
  EXPECT_EQ(GetOutputDtype(upcast_node), DT_FLOAT);
  EXPECT_EQ(GetProducer(upcast_node, 0), exp_node);
  EXPECT_EQ(GetProducer(floor_div, 0)->GetOutDataAnchor(0)->GetPeerInDataAnchors().size(), 1U);
}
}  // namespace

// 两个平台的 pass runner 都注册了 FloorDiv 操作数 dtype 一致性 pass
class TestFloorDivOperandDtypeConsistencyRunnerSt : public TestFloorDivOperandDtypeConsistencyST,
                                                    public ::testing::WithParamInterface<const char *> {};

TEST_P(TestFloorDivOperandDtypeConsistencyRunnerSt, PassRunnerRewritesScalarFloorDiv) {
  ge::PlatformContext::GetInstance().SetPlatform(GetParam());
  auto graph = BuildFp16ScalarFloorDivGraph();
  ASSERT_EQ(af::pre_process::PreProcess::Run(graph), af::SUCCESS);

  ASSERT_EQ(RunPassRunner(graph), af::SUCCESS);

  ExpectOperandUpcastBeforeFloorDiv(graph);
}

INSTANTIATE_TEST_SUITE_P(Platform, TestFloorDivOperandDtypeConsistencyRunnerSt, ::testing::Values("2201", "3510"));

TEST_F(TestFloorDivOperandDtypeConsistencyST, PassRunnerKeepsGraphWithoutScalarOperand) {
  // 两个操作数都在子图内计算：Abs、Exp 仍按 fp32 计算
  auto graph = AscGraphBuilder("st_fp16_tensor_floor_div")
                   .Loops({Sym(64), Sym(64)})
                   .Data("data0", 0, DT_FLOAT16)
                   .Load("load0", "data0")
                   .Abs("abs0", "load0")
                   .Exp("exp0", "abs0")
                   .Data("data1", 1, DT_FLOAT16)
                   .Load("load1", "data1")
                   .Abs("abs1", "load1")
                   .FloorDiv("floordiv0", "abs1", "exp0")
                   .Store("store0", "floordiv0")
                   .Output("output0", "store0", 0, DT_FLOAT16)
                   .Build();
  ASSERT_EQ(af::pre_process::PreProcess::Run(graph), af::SUCCESS);

  ASSERT_EQ(RunPassRunner(graph), af::SUCCESS);

  const auto floor_div = graph.FindNode("floordiv0");
  ASSERT_NE(floor_div, nullptr);
  EXPECT_EQ(GetProducer(floor_div, 1), graph.FindNode("exp0"));
  EXPECT_EQ(GetOutputDtype(graph.FindNode("exp0")), DT_FLOAT);
}
