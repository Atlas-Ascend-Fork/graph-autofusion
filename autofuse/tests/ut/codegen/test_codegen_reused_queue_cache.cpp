/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <tuple>

#include "gtest/gtest.h"
#include "ascir_ops.h"
#include "codegen_kernel.h"
#include "common_utils.h"
#include "ascir_node_param/ascir_node_param.h"

using namespace ge;
using namespace af::ascir_op;
using namespace codegen;
using af::ops::One;
using af::ops::Zero;

namespace {
class CacheApiCall : public codegen::ApiCall {
 public:
  explicit CacheApiCall(const std::string &name) : codegen::ApiCall(name) {}

  Status Generate(const codegen::TPipe &, const std::vector<af::AxisId> &, std::string &result) const override {
    result = type + "();\n";
    return af::SUCCESS;
  }
};

class ReusedQueueCacheTest : public ::testing::TestWithParam<std::tuple<bool, int>> {
 protected:
  af::AscGraph graph{"reused_parameter_cache"};
  codegen::Tiler tiler;
  codegen::TPipe tpipe{"tpipe", tiler};
  CacheApiCall load_call{"parameter"};
  CacheApiCall abs_call{"consumer"};
  CacheApiCall overwrite_call{"overwrite"};
  CacheApiCall unrelated{"unrelated"};
  codegen::ApiTensor alias;
  codegen::Loop loop{0};
  codegen::Loop sibling{0};
  codegen::Loop root{af::kIdNone};

  void InitAxes(int reuse_case) {
    af::Axis axis{.id = 0, .name = "batch", .size = af::Symbol(7)};
    ASSERT_EQ(tiler.AddAxis(axis), af::SUCCESS);
    tiler.axis_map.at(axis.id).is_split_b = true;
    if (reuse_case == 7) {
      for (int64_t id : {1, 2}) {
        af::Axis inner{.id = id,
                       .name = id == 1 ? "ai" : "ri",
                       .type = af::Axis::Type::kAxisTypeTileInner,
                       .size = af::Symbol(16)};
        ASSERT_EQ(tiler.AddAxis(inner), af::SUCCESS);
      }
    }
  }

  void InitTensor(const af::AscNodePtr &node, int64_t id, int reuse_case) {
    auto &attr = node->outputs[0].attr;
    attr.dtype = ge::DT_FLOAT;
    attr.axis = {0};
    attr.repeats = {af::Symbol(128)};
    attr.strides = {Zero};
    attr.mem.tensor_id = id;
    attr.mem.reuse_id = id;
    attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    attr.mem.position = af::Position::kPositionVecIn;
    attr.que = {.id = 0, .depth = 2, .buf_num = 1};
    node->attr.api.unit = af::ComputeUnit::kUnitMTE2;
    node->attr.api.compute_type = af::ComputeType::kComputeLoad;
    if (reuse_case == 7) {
      attr.axis = {0, 1, 2};
      attr.repeats = {One, af::Symbol(16), af::Symbol(16)};
      attr.strides = {Zero, af::Symbol(16), One};
      attr.vectorized_axis = {1, 2};
      attr.vectorized_strides = {af::Symbol(16), One};
    }
  }

  void InitGraph(int reuse_case) {
    Data data("input", graph);
    Load load("parameter");
    graph.AddNode(load);
    load.x = data.y;
    Abs abs("consumer");
    graph.AddNode(abs);
    abs.x = load.y;
    Load overwrite("overwrite");
    graph.AddNode(overwrite);
    overwrite.x = data.y;
    const auto load_node = graph.FindNode("parameter");
    const auto abs_node = graph.FindNode("consumer");
    const auto overwrite_node = graph.FindNode("overwrite");
    InitTensor(load_node, 0, reuse_case);
    InitTensor(abs_node, 1, reuse_case);
    InitTensor(overwrite_node, 2, reuse_case);
    abs_node->attr.api.unit = af::ComputeUnit::kUnitVector;
    abs_node->attr.api.compute_type = af::ComputeType::kComputeElewise;
    abs_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeBuffer;
    abs_node->outputs[0].attr.mem.position = af::Position::kPositionVecCalc;
    abs_node->outputs[0].attr.buf.id = 0;
    if (reuse_case < 2) {
      overwrite_node->outputs[0].attr.que.id = 1;
    }
    if (reuse_case == 5) {
      tpipe.cv_fusion_type = ascir::CubeTemplateType::kCommon;
    }
    ASSERT_EQ(tpipe.CollectQues(graph), af::SUCCESS);
    for (const auto &node : {load_node, abs_node, overwrite_node}) {
      ASSERT_EQ(tpipe.AddTensor(node->outputs[0]), af::SUCCESS);
    }
    ASSERT_EQ(load_call.Init(load_node), af::SUCCESS);
    ASSERT_EQ(abs_call.Init(abs_node), af::SUCCESS);
    ASSERT_EQ(overwrite_call.Init(overwrite_node), af::SUCCESS);
  }

  void InitCalls(int reuse_case) {
    unrelated.node = graph.FindNode("input");
    unrelated.type = "Unrelated";
    unrelated.unit = af::ComputeUnit::kUnitVector;
    unrelated.compute_type = af::ComputeType::kComputeElewise;
    for (auto *call : {&load_call, &abs_call, &overwrite_call, &unrelated}) {
      call->axis = 0;
      call->depth = 0;
    }
    overwrite_call.exec_condition = af::ExecuteCondition::kNoCache;
    for (auto *call : {&load_call, &abs_call, &unrelated}) {
      call->enable_cache = true;
      call->exec_condition = af::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis;
    }
    abs_call.inputs.push_back(&load_call.outputs[0]);
    load_call.outputs[0].reads.push_back(&abs_call);
    alias.id = load_call.outputs[0].id;
    alias.reuse_id = load_call.outputs[0].reuse_id;
    alias.write = &load_call;
    if (reuse_case == 1 || reuse_case == 4) {
      load_call.outputs[0].share_next = &alias;
      alias.share_prev = &load_call.outputs[0];
    }
    if (reuse_case == 2) {
      load_call.outputs[0].reuse_from = &overwrite_call.outputs[0];
    } else if (reuse_case == 3 || reuse_case >= 5) {
      load_call.outputs[0].reuse_next = &overwrite_call.outputs[0];
    } else if (reuse_case == 4) {
      alias.reuse_next = &overwrite_call.outputs[0];
    }
  }

  void InitLoops(bool has_reduce, int reuse_case) {
    root.is_graph_has_reduce_node = has_reduce;
    root.AddLoop(&loop);
    root.AddLoop(&sibling);
    if (reuse_case == 2) {
      loop.AddCall(&overwrite_call);
    }
    loop.AddCall(&load_call);
    loop.AddCall(&abs_call);
    loop.AddCall(&unrelated);
    if (reuse_case == 6) {
      sibling.AddCall(&overwrite_call);
    } else if (reuse_case != 2) {
      loop.AddCall(&overwrite_call);
    }
  }

  void CheckGuards(bool reload) {
    using Mode = ascir_param::CacheExecutionMode;
    std::string source;
    ASSERT_EQ(root.Generate(tiler, tpipe, source), af::SUCCESS);
    for (const auto *call : {&load_call, &abs_call}) {
      const auto params = ascir_param::GetAscirNodeParams(call->node);
      ASSERT_NE(params, nullptr);
      ASSERT_EQ(params->cache_executions.size(), 1U);
      EXPECT_EQ(params->cache_executions.front().mode, reload ? Mode::kNoGuard : Mode::kFusedBroadcast);
      const auto guarded_call = "if (enable_cache_fused_brc_axis) {\n" + call->type + "();\n}";
      EXPECT_EQ(source.find(guarded_call) == std::string::npos, reload);
    }
    EXPECT_NE(source.find("if (enable_cache_fused_brc_axis) {\nUnrelated();\n}"), std::string::npos);
    EXPECT_EQ(tpipe.GetTensor(0)->que_buf_num_value, 1U);
  }
};

TEST_P(ReusedQueueCacheTest, GuardIsLimitedToOrdinaryReduceDependencies) {
  const auto has_reduce = std::get<0>(GetParam());
  const auto reuse_case = std::get<1>(GetParam());
  ASSERT_NO_FATAL_FAILURE(InitAxes(reuse_case));
  ASSERT_NO_FATAL_FAILURE(InitGraph(reuse_case));
  InitCalls(reuse_case);
  InitLoops(has_reduce, reuse_case);
  CheckGuards(has_reduce && reuse_case >= 2 && reuse_case < 5);
}

// Exclusive, shared-only, reused-before/after, alias reuse, CV, sibling loops, and double tile.
INSTANTIATE_TEST_SUITE_P(CacheReuse, ReusedQueueCacheTest,
                         ::testing::Combine(::testing::Bool(), ::testing::Range(0, 8)));
}  // namespace
