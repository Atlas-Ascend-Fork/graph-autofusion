/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>

#include "gtest/gtest.h"
#include "ascir_ops.h"
#include "codegen_kernel.h"
#include "codegen_kernel_loop.h"
#include "common/platform_context.h"

namespace codegen {
namespace {
class ReaderApiCall : public ApiCall {
 public:
  explicit ReaderApiCall(const std::string &name) : ApiCall(name) {}

  Status Generate(const TPipe &tpipe, const std::vector<af::AxisId> &, std::string &result) const override {
    std::stringstream ss;
    ss << node_name << "(";
    for (const auto *input : inputs) {
      const auto *tensor = tpipe.GetTensor(input->id);
      ss << tensor->name << "[0], " << tensor->actual_size.Str() << ", ";
    }
    ss << ");" << std::endl;
    result = ss.str();
    return af::SUCCESS;
  }
};

class CrossScopeTensorTest : public testing::Test {
 protected:
  af::AscGraph graph{"cross_scope_tensor"};
  Tiler tiler;
  TPipe pipe{"tpipe", tiler};
  ReaderApiCall load{"parameter"};
  ReaderApiCall consume{"consume"};
  ReaderApiCall outer{"outer"};
  Loop loop{0};
  Loop root{af::kIdNone};

  void SetUp() override {
    ge::PlatformContext::GetInstance().SetPlatform("2201");
  }

  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
  }

  // 搭图：Data 输入 + Load（parameter）+ 两个跨作用域消费 Abs（loop 内 consume / loop 外 outer）
  void BuildCrossScopeOps() {
    using namespace af::ascir_op;
    Data data("input", graph);
    Load parameter("parameter");
    graph.AddNode(parameter);
    parameter.x = data.y;
    Abs abs("consume");
    graph.AddNode(abs);
    abs.x = parameter.y;
    Abs abs_outer("outer");
    graph.AddNode(abs_outer);
    abs_outer.x = parameter.y;
    const af::Axis a0{.id = 0, .name = "a0", .type = af::Axis::Type::kAxisTypeOriginal, .size = af::Symbol(8)};
    ASSERT_EQ(tiler.AddAxis(a0), af::SUCCESS);
  }

  // 为图中各节点补齐 api/布局/内存注记：Data 挂 GM，Load 挂队列，向量节点挂 VecCalc buffer
  void AnnotateCrossScopeNodes() {
    int64_t id = 0;
    for (const auto &node : graph.GetAllNodes()) {
      const bool is_load = node->GetType() == "Load";
      node->attr.api.unit = node->GetType() == "Data" ? af::ComputeUnit::kUnitNone
                            : is_load                 ? af::ComputeUnit::kUnitMTE2
                                                      : af::ComputeUnit::kUnitVector;
      node->attr.api.compute_type = is_load ? af::ComputeType::kComputeLoad : af::ComputeType::kComputeElewise;
      node->attr.api.type = af::ApiType::kAPITypeCompute;
      node->attr.sched.axis = {0};
      node->attr.sched.loop_axis = node->GetName() == "outer" ? af::kIdNone : 0;
      auto &attr = node->outputs[0].attr;
      attr.dtype = ge::DT_FLOAT;
      attr.axis = {0};
      attr.repeats = {af::Symbol(8)};
      attr.strides = {af::Symbol(1)};
      attr.vectorized_axis = {0};
      attr.vectorized_strides = {af::Symbol(1)};
      attr.mem.tensor_id = id;
      attr.mem.reuse_id = id;
      attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
      attr.mem.position = af::Position::kPositionVecCalc;
      attr.buf.id = id;
      attr.opt.merge_scope = af::kIdNone;
      if (node->GetType() == "Data") {
        attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
        attr.mem.position = af::Position::kPositionGM;
        node->attr.sched.loop_axis = af::kIdNone;
      }
      if (is_load) {
        attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
        attr.que.id = 0;
        attr.que.buf_num = 1;
        attr.mem.position = af::Position::kPositionVecIn;
      }
      id++;
    }
  }

  void Prepare() {
    BuildCrossScopeOps();
    AnnotateCrossScopeNodes();
    ASSERT_EQ(pipe.CollectQues(graph), af::SUCCESS);
    for (const auto &node : graph.GetAllNodes()) {
      ASSERT_EQ(pipe.AddTensor(node->outputs[0]), af::SUCCESS);
    }
    ASSERT_EQ(load.Init(graph.FindNode("parameter")), af::SUCCESS);
    ASSERT_EQ(consume.Init(graph.FindNode("consume")), af::SUCCESS);
    ASSERT_EQ(outer.Init(graph.FindNode("outer")), af::SUCCESS);
    for (auto *call : {&load, &consume, &outer}) {
      call->exec_condition = af::ExecuteCondition::kNoCache;
    }
    for (auto *call : {&load, &consume}) {
      call->axis = 0;
      call->depth = 1;
    }
    outer.axis = af::kIdNone;
    outer.depth = 0;
    for (auto *reader : {&consume, &outer}) {
      reader->inputs.push_back(&load.outputs[0]);
      load.outputs[0].reads.push_back(reader);
    }

    root.AddLoop(&loop);
    loop.AddCall(&load);
    loop.AddCall(&consume);
    root.AddCall(&outer);
  }

  static int BraceDepth(const std::string &text, size_t begin, size_t end) {
    const auto opened = std::count(text.begin() + begin, text.begin() + end, '{');
    const auto closed = std::count(text.begin() + begin, text.begin() + end, '}');
    return opened - closed;
  }
};

TEST_F(CrossScopeTensorTest, TensorAllocatedInLoopAndReadOutsideResolvesToHeadDeclaration) {
  ASSERT_NO_FATAL_FAILURE(Prepare());
  std::string body;
  ASSERT_EQ(root.Generate(tiler, pipe, body), af::SUCCESS);
  std::string head;
  ASSERT_EQ(pipe.LocalTensorQueBufAlloc(head), af::SUCCESS);

  const auto *loaded = pipe.GetTensor(load.outputs[0].id);
  ASSERT_NE(loaded, nullptr);
  const std::string name = loaded->name;
  const std::string actual_size = loaded->actual_size.Str();

  EXPECT_NE(head.find("LocalTensor<float> " + name + ";\n"), std::string::npos);
  EXPECT_NE(head.find("uint32_t " + actual_size + ";\n"), std::string::npos);
  EXPECT_EQ(body.find("LocalTensor<float> " + name + ";"), std::string::npos);
  EXPECT_EQ(body.find("const uint32_t " + actual_size), std::string::npos);

  const auto loop_pos = body.find("for (");
  const auto alloc_pos = body.find(name + " = q0_buf[");
  const auto inner_pos = body.find("consume(" + name + "[0], " + actual_size);
  const auto outer_pos = body.find("outer(" + name + "[0], " + actual_size);
  ASSERT_NE(loop_pos, std::string::npos);
  ASSERT_NE(alloc_pos, std::string::npos);
  ASSERT_NE(inner_pos, std::string::npos);
  ASSERT_NE(outer_pos, std::string::npos);
  EXPECT_GT(BraceDepth(body, loop_pos, alloc_pos), 0);
  EXPECT_GT(BraceDepth(body, loop_pos, inner_pos), 0);
  EXPECT_EQ(BraceDepth(body, loop_pos, outer_pos), 0);
}
}  // namespace
}  // namespace codegen
