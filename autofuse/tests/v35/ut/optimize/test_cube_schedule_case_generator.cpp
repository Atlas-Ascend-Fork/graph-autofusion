/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "ascendc_ir.h"
#include "ascir_ops_utils.h"
#include "ascir_utils.h"
#include "ascir/generator/ascir_common.h"
#include "asc_graph_utils.h"
#include "graph_utils.h"
#include "ascir_ops.h"
#include "ascgraph_info_complete.h"
#include "task_generator/schedule_case_generator.h"
#include "task_generator/cube_schedule_case_generator.h"
#include "autoschedule/tiling_group.h"
#include "common_utils.h"
#include "schedule_utils.h"

namespace schedule {
using namespace optimize;
using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;

class CubeScheduleCaseGeneratorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    setenv("DUMP_GE_GRAPH", "2", false);
    setenv("DUMP_GRAPH_LEVEL", "1", false);
    setenv("DUMP_GRAPH_PATH", "/home/tl", false);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
};

struct TwoDimGraphVars {
  af::Expression s0;
  af::Expression s1;
  int64_t z0_id;
  int64_t z1_id;
};

TwoDimGraphVars CreateTwoDimGraphVars(af::AscGraph &graph, int64_t dim0, int64_t dim1) {
  auto s0 = graph.CreateSizeVar(dim0);
  auto s1 = graph.CreateSizeVar(dim1);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  return {s0, s1, z0.id, z1.id};
}

template <typename Op>
void SetSchedAxis2D(Op &op, const TwoDimGraphVars &vars) {
  op.attr.sched.axis = {vars.z0_id, vars.z1_id};
}

template <typename Tensor>
void SetTensor2D(Tensor &tensor, ge::DataType dtype, const TwoDimGraphVars &vars,
                 const std::vector<af::Expression> &strides, const std::vector<af::Expression> &repeats) {
  tensor.dtype = dtype;
  *tensor.axis = {vars.z0_id, vars.z1_id};
  *tensor.strides = strides;
  *tensor.repeats = repeats;
}

void InitData2D(Data &data, ge::DataType dtype, const TwoDimGraphVars &vars, const std::vector<af::Expression> &strides,
                const std::vector<af::Expression> &repeats, int64_t index) {
  SetSchedAxis2D(data, vars);
  SetTensor2D(data.y, dtype, vars, strides, repeats);
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data.ir_attr.SetIndex(index);
}

template <typename Tensor>
void InitLoad2D(Load &load, const Tensor &input, ge::DataType dtype, const TwoDimGraphVars &vars,
                const std::vector<af::Expression> &strides, const std::vector<af::Expression> &repeats) {
  load.x = input;
  SetSchedAxis2D(load, vars);
  SetTensor2D(load.y, dtype, vars, strides, repeats);
}

template <typename Op, typename Lhs, typename Rhs>
void InitBinary2D(Op &op, const Lhs &lhs, const Rhs &rhs, const TwoDimGraphVars &vars) {
  SetSchedAxis2D(op, vars);
  op.x1 = lhs;
  op.x2 = rhs;
  SetTensor2D(op.y, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1});
}

template <typename MatMulOp, typename Lhs, typename Rhs>
void InitMatMul2D(MatMulOp &matmul, const Lhs &lhs, const Rhs &rhs, const TwoDimGraphVars &vars) {
  InitBinary2D(matmul, lhs, rhs, vars);
  matmul.attr.api.compute_type = af::ComputeType::kComputeCube;
}

template <typename Tensor>
void InitStoreOutput2D(Store &store_op, Output &output_op, const Tensor &input, const TwoDimGraphVars &vars) {
  SetSchedAxis2D(store_op, vars);
  store_op.x = input;
  SetTensor2D(store_op.y, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1});

  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

void ConstructJustMatMul(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT16;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT16;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT16;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT16;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.attr.api.compute_type = af::ComputeType::kComputeCube;
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};
  matmul.ir_attr.SetTranspose_x1(1);
  matmul.ir_attr.SetTranspose_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(0);
  matmul.ir_attr.SetOffset_x(0);

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  store_op.attr.api.compute_type = af::ComputeType::kComputeStore;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

template <typename MatMulOp = MatMul>
void ConstructMatMulAndAdd(af::AscGraph &graph) {
  const auto vars = CreateTwoDimGraphVars(graph, 64, 64);

  Data data0("data0", graph);
  Load load0("load0");
  InitData2D(data0, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1}, 0);
  InitLoad2D(load0, data0.y, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1});

  Data data1("data1", graph);
  Load load1("load1");
  InitData2D(data1, af::DT_FLOAT, vars, {Zero, Zero}, {One, One}, 1);
  InitLoad2D(load1, data1.y, af::DT_FLOAT, vars, {Zero, Zero}, {One, One});

  Data data2("data2", graph);
  Load load2("load2");
  InitData2D(data2, af::DT_FLOAT, vars, {Zero, Zero}, {One, One}, 1);
  InitLoad2D(load2, data2.y, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1});

  MatMulOp matmul("matmul");
  InitMatMul2D(matmul, load0.y, load1.y, vars);

  af::ascir_op::Add add_op("add");
  InitBinary2D(add_op, matmul.y, load2.y, vars);

  Store store_op("store");
  Output output_op("output");
  InitStoreOutput2D(store_op, output_op, add_op.y, vars);
}

size_t CountDataNodeByNameAndIndex(const ascir::ImplGraph &graph, const std::string &name, int64_t index) {
  size_t count = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    if (!af::ops::IsOps<af::ascir_op::Data>(node) || node->GetName() != name) {
      continue;
    }
    if (node->attr.ir_attr == nullptr) {
      continue;
    }
    auto ir_attr = node->attr.ir_attr->DownCastTo<af::AscDataIrAttrDef>();
    if (ir_attr == nullptr) {
      continue;
    }
    int64_t data_index = -1;
    if (ir_attr->GetIndex(data_index) == af::SUCCESS && data_index == index) {
      ++count;
    }
  }
  return count;
}

size_t CountLoadsFromData(const ascir::ImplGraph &graph, const std::string &data_name) {
  size_t load_count = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    if (!af::ops::IsOps<af::ascir_op::Data>(node) || node->GetName() != data_name) {
      continue;
    }
    for (const auto &out_node : node->GetOutDataNodes()) {
      auto load_asc_node = std::dynamic_pointer_cast<af::AscNode>(out_node);
      if (load_asc_node != nullptr && ScheduleUtils::IsLoad(load_asc_node)) {
        ++load_count;
      }
    }
  }
  return load_count;
}

void ConstructMatMulAddSharedInput(af::AscGraph &graph) {
  const auto vars = CreateTwoDimGraphVars(graph, 64, 64);

  Data data0("data0", graph);
  Load load0("load0");
  Load load2("load2");
  Load load3("load3");
  InitData2D(data0, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1}, 0);
  InitLoad2D(load0, data0.y, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1});
  InitLoad2D(load2, data0.y, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1});
  InitLoad2D(load3, data0.y, af::DT_FLOAT, vars, {vars.s1, af::ops::One}, {vars.s0, vars.s1});

  Data data1("data1", graph);
  Load load1("load1");
  InitData2D(data1, af::DT_FLOAT, vars, {af::ops::Zero, af::ops::Zero}, {af::ops::One, af::ops::One}, 1);
  InitLoad2D(load1, data1.y, af::DT_FLOAT, vars, {af::ops::Zero, af::ops::Zero}, {af::ops::One, af::ops::One});

  MatMul matmul("matmul");
  InitMatMul2D(matmul, load0.y, load1.y, vars);

  af::ascir_op::Add add_op("add");
  InitBinary2D(add_op, matmul.y, load2.y, vars);

  af::ascir_op::Mul mul_op("mul");
  InitBinary2D(mul_op, add_op.y, load3.y, vars);

  Store store_op("store");
  Output output_op("output");
  InitStoreOutput2D(store_op, output_op, mul_op.y, vars);
}

void ConstructJustMatMulBias(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(31);
  auto s1 = graph.CreateSizeVar(1);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT16;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT16;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT16;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT16;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.attr.sched.axis = {z0.id, z1.id};
  data2.y.dtype = af::DT_FLOAT;
  *data2.y.axis = {z0.id, z1.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.strides = {af::ops::Zero, af::ops::One};
  *data2.y.repeats = {af::ops::One, s1};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.attr.sched.axis = {z0.id, z1.id};
  load2.x = data2.y;
  *load2.y.axis = {z0.id, z1.id};
  load2.y.dtype = af::DT_FLOAT;
  *load2.y.strides = {af::ops::Zero, af::ops::One};
  *load2.y.repeats = {af::ops::One, s1};

  MatMulBias matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.bias = load2.y;
  matmul.attr.api.compute_type = af::ComputeType::kComputeCube;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};
  matmul.ir_attr.SetTranspose_x1(1);
  matmul.ir_attr.SetTranspose_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(0);
  matmul.ir_attr.SetOffset_x(0);

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  store_op.attr.api.compute_type = af::ComputeType::kComputeStore;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

TEST_F(CubeScheduleCaseGeneratorTest, Test_Just_Matmul_Store) {
  af::AscGraph graph("just_matmul");
  ConstructJustMatMul(graph);
  std::vector<ScheduleTask> tasks;
  optimize::CubeFusionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  ASSERT_EQ(tasks.size(), 1UL);
  ASSERT_EQ(tasks[0].grouped_graphs.size(), 1UL);
}

static void AddSecondCubeOutput(af::AscGraph &graph, bool shared_store) {
  const auto cube = graph.FindNode("matmul");
  const auto original_store = graph.FindNode("store");
  ASSERT_NE(cube, nullptr);
  ASSERT_NE(original_store, nullptr);
  auto writeback = original_store;
  if (!shared_store) {
    Store store2("store2");
    graph.AddNode(store2);
    ASSERT_EQ(af::GraphUtils::AddEdge(cube->GetOutDataAnchor(0), graph.FindNode("store2")->GetInDataAnchor(0)),
              af::GRAPH_SUCCESS);
    store2.attr.sched = original_store->attr.sched;
    store2.attr.api = original_store->attr.api;
    store2.y.dtype = original_store->outputs[0].attr.dtype;
    *store2.y.axis = original_store->outputs[0].attr.axis;
    *store2.y.repeats = original_store->outputs[0].attr.repeats;
    *store2.y.strides = original_store->outputs[0].attr.strides;
    store2.ir_attr.SetOffset(af::ops::Zero);
    writeback = graph.FindNode("store2");
  }
  Output output2("output2");
  graph.AddNode(output2);
  ASSERT_EQ(af::GraphUtils::AddEdge(writeback->GetOutDataAnchor(0), graph.FindNode("output2")->GetInDataAnchor(0)),
            af::GRAPH_SUCCESS);
  output2.y.dtype = original_store->outputs[0].attr.dtype;
  output2.ir_attr.SetIndex(1);
}

TEST_F(CubeScheduleCaseGeneratorTest, MultipleCubeOutputsRequireVectorWriteback) {
  for (const bool shared_store : {false, true}) {
    SCOPED_TRACE(shared_store);
    af::AscGraph graph("matmul_two_outputs");
    ConstructJustMatMul(graph);
    ASSERT_NO_FATAL_FAILURE(AddSecondCubeOutput(graph, shared_store));
    const auto original_store = graph.FindNode("store");
    std::vector<ScheduleTask> tasks;
    optimize::CubeFusionCaseGenerator generator;
    ASSERT_EQ(generator.GeneratorTask(graph, tasks, OptimizerOptions{}), af::SUCCESS);
    bool has_common = false;
    for (const auto &task : tasks) {
      if (shared_store) {
        ASSERT_NE(task.optimize_graph.FindNode("store_for_output2"), nullptr);
      }
      EXPECT_NE(task.cube_type, ascir::CubeTemplateType::kFixpip);
      if (task.cube_type == ascir::CubeTemplateType::kCommon) {
        has_common = true;
        EXPECT_GT(task.grouped_graphs.size(), 1U);
        const auto first = *task.optimize_graph.FindNode("output")->GetInDataNodes().begin();
        const auto second = *task.optimize_graph.FindNode("output2")->GetInDataNodes().begin();
        EXPECT_NE(first, second);
        EXPECT_EQ(*first->GetInDataNodes().begin(), *second->GetInDataNodes().begin());
      }
    }
    EXPECT_TRUE(has_common);
    // Candidate normalization must not modify the caller's graph.
    EXPECT_EQ(original_store->GetOutDataNodes().size(), shared_store ? 2U : 1U);
  }
}

TEST_F(CubeScheduleCaseGeneratorTest, SharedCubeStorePreservesControlEdges) {
  af::AscGraph graph("matmul_shared_store_control");
  ConstructJustMatMul(graph);
  ASSERT_NO_FATAL_FAILURE(AddSecondCubeOutput(graph, true));
  const auto original_store = graph.FindNode("store");
  ASSERT_EQ(
      af::GraphUtils::AddEdge(graph.FindNode("data0")->GetOutControlAnchor(), original_store->GetInControlAnchor()),
      af::GRAPH_SUCCESS);
  ASSERT_EQ(
      af::GraphUtils::AddEdge(original_store->GetOutControlAnchor(), graph.FindNode("output2")->GetInControlAnchor()),
      af::GRAPH_SUCCESS);
  // Check control preservation independently of connectivity-based candidate grouping.
  std::vector<ScheduleTask> controlled_tasks;
  optimize::CubeFusionCaseGenerator controlled_generator;
  ASSERT_EQ(controlled_generator.GeneratorTask(graph, controlled_tasks, OptimizerOptions{}), af::SUCCESS);
  ASSERT_FALSE(controlled_tasks.empty());
  for (const auto &candidate : controlled_tasks) {
    const auto copy = candidate.optimize_graph.FindNode("store_for_output2");
    ASSERT_NE(copy, nullptr);
    EXPECT_EQ(copy->attr.name, copy->GetName());
    ASSERT_EQ(copy->GetInControlNodes().size(), 1U);
    ASSERT_EQ(copy->GetOutControlNodes().size(), 1U);
    EXPECT_EQ((*copy->GetInControlNodes().begin())->GetName(), "data0");
    EXPECT_EQ((*copy->GetOutControlNodes().begin())->GetName(), "output2");
  }
  EXPECT_EQ(original_store->GetOutDataNodes().size(), 2U);
}

TEST_F(CubeScheduleCaseGeneratorTest, Test_MatMul_Add_Store) {
  af::AscGraph graph("matmul_add_store");
  ConstructMatMulAndAdd(graph);
  std::vector<ScheduleTask> tasks;
  optimize::CubeFusionCaseGenerator generator;
  OptimizerOptions options;
  generator.GeneratorTask(graph, tasks, options);
  ASSERT_EQ(tasks.size(), 2UL);
  ASSERT_EQ(tasks[0].grouped_graphs.size(), 2UL);
  ASSERT_EQ(tasks[1].grouped_graphs.size(), 2UL);
}

TEST_F(CubeScheduleCaseGeneratorTest, PartitionCreatedNodesHaveCompleteApiInfo) {
  af::AscGraph graph("matmul_partition_api_info");
  ConstructMatMulAndAdd(graph);
  ASSERT_EQ(optimize::AscGraphInfoComplete::CompleteApiInfo(graph), af::SUCCESS);
  std::vector<ScheduleTask> tasks;
  optimize::CubeFusionCaseGenerator generator;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, OptimizerOptions{}), af::SUCCESS);

  size_t workspace_count = 0UL;
  size_t cube_load_count = 0UL;
  for (const auto &task : tasks) {
    for (const auto &subgraph : task.grouped_graphs) {
      for (const auto &node : subgraph.GetAllNodes()) {
        if (af::ops::IsOps<af::ascir_op::Workspace>(node)) {
          ++workspace_count;
          EXPECT_EQ(node->attr.api.type, af::ApiType::kAPITypeBuffer);
          EXPECT_EQ(node->attr.api.compute_type, af::ComputeType::kComputeInvalid);
        } else if (node->GetName().find("Cube_Load_") == 0UL) {
          ++cube_load_count;
          EXPECT_EQ(node->attr.api.type, af::ApiType::kAPITypeCompute);
          EXPECT_EQ(node->attr.api.compute_type, af::ComputeType::kComputeLoad);
        }
      }
    }
  }
  EXPECT_GT(workspace_count, 0UL);
  EXPECT_GT(cube_load_count, 0UL);
}

void AddMBroadcastNode(af::AscGraph &graph, const af::AscNodePtr &mm, const af::AscNodePtr &broadcast,
                       const std::vector<af::Expression> &full_shape) {
  af::ascir_op::Broadcast first_op("cube_m_broadcast");
  graph.AddNode(first_op);
  auto first = graph.FindNode("cube_m_broadcast");
  first->outputs[0].attr = broadcast->outputs[0].attr;
  first->outputs[0].attr.repeats = {full_shape[0], af::ops::One};
  first->outputs[0].attr.strides = {af::ops::One, af::ops::Zero};
  first->attr.sched = broadcast->attr.sched;
  first->attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  ASSERT_EQ(af::GraphUtils::RemoveEdge(mm->GetOutDataAnchor(0), broadcast->GetInDataAnchor(0)), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(mm->GetOutDataAnchor(0), first->GetInDataAnchor(0)), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(first->GetOutDataAnchor(0), broadcast->GetInDataAnchor(0)), af::GRAPH_SUCCESS);
}

void CheckCommonTradeoffScope(const std::vector<ScheduleTask> &tasks, bool broadcast_m) {
  for (const auto &task : tasks) {
    const bool expect_tradeoff = task.cube_type == ascir::CubeTemplateType::kCommon && broadcast_m;
    if (expect_tradeoff) {
      // The Common task contains the broadcast vector group and its paired cube group.
      EXPECT_EQ(task.matmul_m_common_group_ids.size(), 2UL);
    } else {
      EXPECT_TRUE(task.matmul_m_common_group_ids.empty());
    }
  }
}

void PrependBatchPrefixToBroadcastGraph(af::AscGraph &graph, const std::vector<int64_t> &batch_shape) {
  std::vector<af::AxisId> batch_axes;
  std::vector<af::Expression> batch_repeats;
  for (size_t i = 0UL; i < batch_shape.size(); ++i) {
    batch_axes.push_back(graph.CreateAxis("batch" + std::to_string(i), af::Symbol(batch_shape[i])).id);
    batch_repeats.push_back(af::Symbol(batch_shape[i]));
  }
  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis.insert(node->attr.sched.axis.begin(), batch_axes.begin(), batch_axes.end());
    for (auto &tensor : node->outputs()) {
      auto &attr = tensor->attr;
      af::Expression stride = af::Symbol(1);
      for (const auto &repeat : attr.repeats) {
        stride = stride * repeat;
      }
      std::vector<af::Expression> batch_strides(batch_shape.size());
      for (size_t i = batch_shape.size(); i > 0UL; --i) {
        // Frontend hints may use zero stride on a singleton batch axis.
        batch_strides[i - 1UL] = batch_shape[i - 1UL] == 1 ? af::ops::Zero : stride;
        stride = stride * batch_repeats[i - 1UL];
      }
      attr.axis.insert(attr.axis.begin(), batch_axes.begin(), batch_axes.end());
      attr.repeats.insert(attr.repeats.begin(), batch_repeats.begin(), batch_repeats.end());
      attr.strides.insert(attr.strides.begin(), batch_strides.begin(), batch_strides.end());
    }
  }
}

void AddOutputBroadcastBias(af::AscGraph &graph, const af::AscNodePtr &mm) {
  constexpr int32_t kBiasDataIndex = 3;
  constexpr int32_t kBiasInputIndex = 2;
  constexpr int32_t kTensorOutputIndex = 0;
  const auto &attr = mm->outputs[kTensorOutputIndex].attr;
  Data bias("bias", graph);
  bias.ir_attr.SetIndex(kBiasDataIndex);
  // Frontend hints declare the common batch/M/N scheduling domain even for
  // rank-1 bias tensors. Preserve that domain when partitioning renumbers axes.
  bias.attr.sched.axis = attr.axis;
  bias.y.dtype = af::DT_FLOAT;
  *bias.y.axis = {attr.axis.back()};
  *bias.y.repeats = {attr.repeats.back()};
  *bias.y.strides = {af::ops::One};
  Load bias_load("bias_load");
  bias_load.x = bias.y;
  *bias_load.y.axis = {attr.axis.back()};
  *bias_load.y.repeats = {attr.repeats.back()};
  *bias_load.y.strides = {af::ops::One};
  bias_load.y.dtype = af::DT_FLOAT;
  bias_load.attr.sched.axis = attr.axis;
  ASSERT_EQ(af::GraphUtils::AddEdge(graph.FindNode("bias_load")->GetOutDataAnchor(kTensorOutputIndex),
                                    mm->GetInDataAnchor(kBiasInputIndex)),
            af::GRAPH_SUCCESS);
}

void BuildOutputBroadcastGraph(af::AscGraph &graph, int mask, const std::vector<int64_t> &batch_shape = {},
                               bool with_bias = false) {
  const bool broadcast_m = (mask & 2) != 0;
  const bool broadcast_n = (mask & 1) != 0;
  if (batch_shape.empty()) {
    ConstructMatMulAndAdd(graph);
  } else if (with_bias) {
    ConstructMatMulAndAdd<BatchMatMulBias>(graph);
  } else {
    ConstructMatMulAndAdd<BatchMatMul>(graph);
  }
  auto mm = graph.FindNode("matmul");
  auto add = graph.FindNode("add");
  ASSERT_NE(mm, nullptr);
  ASSERT_NE(add, nullptr);
  const auto full_shape = add->outputs[0].attr.repeats;
  mm->outputs[0].attr.repeats = {broadcast_m ? af::ops::One : full_shape[0],
                                 broadcast_n ? af::ops::One : full_shape[1]};
  mm->outputs[0].attr.strides = {broadcast_m ? af::ops::Zero : mm->outputs[0].attr.repeats[1],
                                 broadcast_n ? af::ops::Zero : af::ops::One};
  af::ascir_op::Broadcast broadcast_op("cube_n_broadcast");
  graph.AddNode(broadcast_op);
  auto broadcast = graph.FindNode("cube_n_broadcast");
  broadcast->outputs[0].attr = add->outputs[0].attr;
  broadcast->attr.sched = add->attr.sched;
  broadcast->attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  ASSERT_EQ(af::GraphUtils::RemoveEdge(mm->GetOutDataAnchor(0), add->GetInDataAnchor(0)), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(mm->GetOutDataAnchor(0), broadcast->GetInDataAnchor(0)), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(broadcast->GetOutDataAnchor(0), add->GetInDataAnchor(0)), af::GRAPH_SUCCESS);
  if (mask == 3) {
    AddMBroadcastNode(graph, mm, broadcast, full_shape);
  }
  if (!batch_shape.empty()) {
    PrependBatchPrefixToBroadcastGraph(graph, batch_shape);
  }
  if (with_bias) {
    ASSERT_NO_FATAL_FAILURE(AddOutputBroadcastBias(graph, mm));
  }
  ASSERT_EQ(optimize::AscGraphInfoComplete::CompleteApiInfo(graph), af::SUCCESS);
}

void CheckOutputBroadcastBatchAxes(const af::AscNodePtr &brc, const std::vector<af::Expression> &full_shape) {
  const auto &axes = brc->outputs[0].attr.axis;
  ASSERT_EQ(axes.size(), full_shape.size());
  EXPECT_EQ(ascir::GetCvBroadcastBatchAxes(*brc), std::vector<af::AxisId>(axes.begin(), axes.end() - 2));
}

void CheckOutputBroadcastTasks(const std::vector<ScheduleTask> &tasks, af::AscGraph &graph, int mask) {
  const bool broadcast_m = (mask & 2) != 0;
  auto mm = graph.FindNode("matmul");
  auto broadcast = graph.FindNode("cube_n_broadcast");
  ASSERT_NE(mm, nullptr);
  ASSERT_NE(broadcast, nullptr);
  const auto full_shape = broadcast->outputs[0].attr.repeats;
  const std::vector<af::Expression> matrix_shape(full_shape.end() - 2, full_shape.end());
  bool found_ub_broadcast = false;
  bool found_common_broadcast = false;
  // The existing static MatMul tradeoff marker is specific to the non-batched graph.
  CheckCommonTradeoffScope(tasks, broadcast_m && full_shape.size() == 2UL);
  for (const auto &task : tasks) {
    if (task.cube_type != ascir::CubeTemplateType::kUBFuse && task.cube_type != ascir::CubeTemplateType::kCommon) {
      continue;
    }
    for (const auto &subgraph : task.grouped_graphs) {
      const auto brc = subgraph.FindNode("cube_n_broadcast");
      if (brc == nullptr) {
        continue;
      }
      // The real Broadcast stays visible to allocation and resource solving.
      EXPECT_EQ(brc->outputs[0].attr.repeats, full_shape);
      if (task.cube_type == ascir::CubeTemplateType::kUBFuse) {
        found_ub_broadcast = true;
        EXPECT_EQ(ascir::GetCvBroadcastShape(*brc), matrix_shape);
        ASSERT_NO_FATAL_FAILURE(CheckOutputBroadcastBatchAxes(brc, full_shape));
        EXPECT_EQ(ascir::IsCvMBroadcast(*brc), broadcast_m);
        if (mask == 3) {
          EXPECT_EQ(subgraph.FindNode("cube_m_broadcast"), nullptr);
          EXPECT_EQ(ascgen_utils::GetTemplateSemanticTransform(*brc), ascgen_utils::template_semantic::kBroadcastFold);
        }
        if (broadcast_m) {
          optimize::autoschedule::AxisGroup group;
          ASSERT_EQ(optimize::autoschedule::TilingGroup::GenTilingGroup(subgraph, group, false), af::SUCCESS);
          const auto m_axis = ascir::GetCvBroadcastMAxis(*brc);
          EXPECT_NE(std::find(group.n_group.begin(), group.n_group.end(), m_axis), group.n_group.end());
          EXPECT_EQ(std::find(group.y_group.begin(), group.y_group.end(), m_axis), group.y_group.end());
        }
      } else {
        found_common_broadcast = true;
        EXPECT_TRUE(ascir::GetCvBroadcastShape(*brc).empty());
        if (mask == 3) {
          EXPECT_NE(subgraph.FindNode("cube_m_broadcast"), nullptr);
        }
      }
    }
  }
  EXPECT_TRUE(found_ub_broadcast);
  EXPECT_TRUE(found_common_broadcast);
  EXPECT_TRUE(ascir::GetCvBroadcastShape(*broadcast).empty());
  EXPECT_EQ(mm->outputs[0].attr.repeats[full_shape.size() - (broadcast_m ? 2 : 1)], af::ops::One);
}

TEST_F(CubeScheduleCaseGeneratorTest, OutputBroadcastKeepsExplicitBufferAndCommonCandidate) {
  for (const auto &batch_shape : {std::vector<int64_t>{}, std::vector<int64_t>{2}, std::vector<int64_t>{2, 3},
                                  std::vector<int64_t>{2, 1, 3, 1}}) {
    for (const int mask : {1, 2, 3}) {
      SCOPED_TRACE(::testing::Message() << batch_shape.size() << ":" << mask);
      af::AscGraph graph("matmul_output_broadcast");
      BuildOutputBroadcastGraph(graph, mask, batch_shape);
      std::vector<ScheduleTask> tasks;
      optimize::CubeFusionCaseGenerator generator;
      ASSERT_EQ(generator.GeneratorTask(graph, tasks, OptimizerOptions{}), af::SUCCESS);
      CheckOutputBroadcastTasks(tasks, graph, mask);
    }
  }
}

void AddBroadcastSideInput(af::AscGraph &graph, int mask, bool strided) {
  const auto load = graph.FindNode("load2");
  const auto add = graph.FindNode("add");
  Broadcast broadcast("side_broadcast");
  const auto node = graph.AddNode(broadcast);
  node->attr.sched = add->attr.sched;
  node->outputs[0].attr = add->outputs[0].attr;
  auto shape = load->outputs[0].attr.repeats;
  shape[shape.size() - 2UL] = (mask & 2) != 0 ? af::ops::One : shape[shape.size() - 2UL];
  shape.back() = (mask & 1) != 0 ? af::ops::One : shape.back();
  std::vector<af::Expression> strides(shape.size());
  auto stride = strided ? af::Symbol(2) : af::ops::One;
  for (size_t i = shape.size(); i > 0UL; --i) {
    strides[i - 1UL] = shape[i - 1UL] == af::ops::One ? af::ops::Zero : stride;
    stride = stride * shape[i - 1UL];
  }
  for (const auto &source : {load, graph.FindNode("data2")}) {
    source->outputs[0].attr.repeats = shape;
    source->outputs[0].attr.strides = strides;
  }
  ASSERT_EQ(af::GraphUtils::RemoveEdge(load->GetOutDataAnchor(0), add->GetInDataAnchor(1)), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(load->GetOutDataAnchor(0), node->GetInDataAnchor(0)), af::GRAPH_SUCCESS);
  ASSERT_EQ(af::GraphUtils::AddEdge(node->GetOutDataAnchor(0), add->GetInDataAnchor(1)), af::GRAPH_SUCCESS);
  ASSERT_EQ(optimize::AscGraphInfoComplete::CompleteApiInfo(graph), af::SUCCESS);
}

TEST_F(CubeScheduleCaseGeneratorTest, OutputBroadcastAcceptsDenseNddmaAndRejectsInvalidLayouts) {
  enum class Layout { kDense, kStridedSource, kStridedOutput, kMismatchedAxes, kBatchBroadcastSource };
  for (const int mask : {1, 2, 3}) {
    for (const auto layout : {Layout::kDense, Layout::kStridedSource, Layout::kStridedOutput, Layout::kMismatchedAxes,
                              Layout::kBatchBroadcastSource}) {
      af::AscGraph graph("cube_broadcast_nddma");
      ASSERT_NO_FATAL_FAILURE(BuildOutputBroadcastGraph(graph, 1, {2, 3}));
      ASSERT_NO_FATAL_FAILURE(AddBroadcastSideInput(graph, mask, layout == Layout::kStridedSource));
      if (layout == Layout::kStridedOutput) {
        graph.FindNode("side_broadcast")->outputs[0].attr.strides.back() = af::Symbol(2);
      }
      if (layout == Layout::kMismatchedAxes) {
        graph.FindNode("data2")->outputs[0].attr.axis.pop_back();
      }
      if (layout == Layout::kBatchBroadcastSource) {
        for (const auto &source : {graph.FindNode("data2"), graph.FindNode("load2")}) {
          source->outputs[0].attr.repeats.front() = af::ops::One;
          source->outputs[0].attr.strides.front() = af::ops::Zero;
        }
      }
      std::vector<ScheduleTask> tasks;
      optimize::CubeFusionCaseGenerator generator;
      ASSERT_EQ(generator.GeneratorTask(graph, tasks, OptimizerOptions{}), af::SUCCESS);
      bool has_ub = false;
      for (const auto &task : tasks) {
        if (task.cube_type != ascir::CubeTemplateType::kUBFuse) {
          continue;
        }
        has_ub = true;
        for (const auto &subgraph : task.grouped_graphs) {
          const auto load = subgraph.FindNode("load2");
          if (load != nullptr) {
            EXPECT_TRUE(af::ops::IsOps<Nddma>(load));
          }
        }
      }
      EXPECT_EQ(has_ub, layout == Layout::kDense);
    }
  }
}

TEST_F(CubeScheduleCaseGeneratorTest, ConsumerInsertedAxisDoesNotBecomeBmmBatchAxis) {
  constexpr int64_t kFirstBatchExtent = 2;
  constexpr int64_t kSecondBatchExtent = 3;
  constexpr int kBroadcastNMask = 1;
  constexpr int32_t kTensorOutputIndex = 0;
  for (const auto &batch_shape :
       {std::vector<int64_t>{kFirstBatchExtent}, std::vector<int64_t>{kFirstBatchExtent, kSecondBatchExtent}}) {
    SCOPED_TRACE(batch_shape.size());
    for (const bool with_bias : {false, true}) {
      SCOPED_TRACE(with_bias);
      af::AscGraph graph("bmm_consumer_inserted_axis");
      BuildOutputBroadcastGraph(graph, kBroadcastNMask, batch_shape, with_bias);
      auto &native_output = graph.FindNode("matmul")->outputs[kTensorOutputIndex].attr;
      // The consumer has an extra trailing axis, not a native Cube batch/M/N axis.
      native_output.axis.pop_back();
      native_output.repeats.pop_back();
      native_output.strides.pop_back();
      std::vector<ScheduleTask> tasks;
      optimize::CubeFusionCaseGenerator generator;
      ASSERT_EQ(generator.GeneratorTask(graph, tasks, OptimizerOptions{}), af::SUCCESS);
      bool has_common = false;
      for (const auto &task : tasks) {
        has_common = has_common || task.cube_type == ascir::CubeTemplateType::kCommon;
        for (const auto &subgraph : task.grouped_graphs) {
          for (const auto &node : subgraph.GetAllNodes()) {
            EXPECT_TRUE(ascir::GetCvBroadcastShape(*node).empty());
          }
        }
      }
      EXPECT_TRUE(has_common);
    }
  }
}

TEST_F(CubeScheduleCaseGeneratorTest, BatchMatMulBiasStaticMBroadcastKeepsUbAndCommonCandidates) {
  constexpr int kBroadcastMMask = 2;
  constexpr int kBroadcastMNMask = 3;
  constexpr int64_t kBatchExtent = 4;
  for (const int mask : {kBroadcastMMask, kBroadcastMNMask}) {
    af::AscGraph graph("baddbmm_output_broadcast");
    ASSERT_NO_FATAL_FAILURE(BuildOutputBroadcastGraph(graph, mask, {kBatchExtent}, true));
    std::vector<ScheduleTask> tasks;
    optimize::CubeFusionCaseGenerator generator;
    ASSERT_EQ(generator.GeneratorTask(graph, tasks, OptimizerOptions{}), af::SUCCESS);
    CheckOutputBroadcastTasks(tasks, graph, mask);
  }
}

TEST_F(CubeScheduleCaseGeneratorTest, HighRankBatchExpansionDoesNotSelectUbBroadcastCandidate) {
  af::AscGraph graph("highrank_batch_broadcast");
  BuildOutputBroadcastGraph(graph, 1, {2, 3});
  // Only the second batch axis grows in the epilogue. It must not be mistaken for N broadcast.
  graph.FindNode("matmul")->outputs[0].attr.repeats[1] = af::Symbol(1);
  std::vector<ScheduleTask> tasks;
  optimize::CubeFusionCaseGenerator generator;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, OptimizerOptions{}), af::SUCCESS);
  for (const auto &task : tasks) {
    EXPECT_NE(task.cube_type, ascir::CubeTemplateType::kUBFuse);
  }
}

void ConnectHalfBinaryOutput(Cast &cast_out, Abs &abs, Load &load2, Cast &cast_v, const TwoDimGraphVars &vars,
                             int variant, bool single_mul) {
  if (single_mul) {
    Mul mul("mul");
    InitBinary2D(mul, abs.y, variant == 2 ? load2.y : cast_v.y, vars);
    cast_out.x = mul.y;
  } else {
    Sub sub("sub");
    if (variant == 2) {
      InitBinary2D(sub, abs.y, load2.y, vars);
    } else if (variant == 1) {
      Mul mul("mul");
      InitBinary2D(mul, abs.y, cast_v.y, vars);
      InitBinary2D(sub, mul.y, cast_v.y, vars);
    } else {
      InitBinary2D(sub, abs.y, cast_v.y, vars);
    }
    cast_out.x = sub.y;
  }
}

void ConvertHalfBroadcastGraphToFloat(af::AscGraph &graph) {
  // Reuse the matrix/epilogue topology with Float inputs and outputs.
  for (const auto &node : graph.GetAllNodes()) {
    for (auto &tensor : node->outputs()) {
      tensor->attr.dtype = af::DT_FLOAT;
    }
    const auto desc = node->GetOpDesc();
    for (uint32_t i = 0U; i < desc->GetAllInputsSize(); ++i) {
      desc->MutableInputDesc(i)->SetDataType(af::DT_FLOAT);
    }
    for (uint32_t i = 0U; i < desc->GetAllOutputsDescSize(); ++i) {
      desc->MutableOutputDesc(i)->SetDataType(af::DT_FLOAT);
    }
  }
  for (const auto *name : {"cast_mm", "cast_out", "abs"}) {
    const auto node = graph.FindNode(name);
    ASSERT_NE(node, nullptr);
    ASSERT_EQ(ScheduleUtils::RemoveNode(graph, node, node->GetInDataAnchor(0)->GetPeerOutAnchor()), af::SUCCESS);
  }
  ASSERT_EQ(optimize::AscGraphInfoComplete::CompleteApiInfo(graph), af::SUCCESS);
}

void CheckHalfBinaryBroadcastTasks(const std::vector<ScheduleTask> &tasks,
                                   const std::vector<af::Expression> &full_shape, bool multiply, int variant,
                                   int mask) {
  bool found_ub = false, found_common = false;
  const bool half = variant == 0;
  for (const auto &task : tasks) {
    const bool ub = task.cube_type == ascir::CubeTemplateType::kUBFuse;
    for (const auto &subgraph : task.grouped_graphs) {
      const auto binary = subgraph.FindNode(multiply ? "mul" : "sub");
      if (binary == nullptr) {
        continue;
      }
      found_ub = found_ub || ub;
      found_common = found_common || task.cube_type == ascir::CubeTemplateType::kCommon;
      const bool folded_half = ub && half;
      EXPECT_EQ(binary->outputs[0].attr.dtype, folded_half ? af::DT_FLOAT16 : af::DT_FLOAT);
      EXPECT_EQ(subgraph.FindNode("cast_out") == nullptr, folded_half || variant == 3);
      EXPECT_EQ(subgraph.FindNode("cast_mm") == nullptr, folded_half || variant == 3);
      EXPECT_EQ(subgraph.FindNode("cast_v") == nullptr, folded_half || variant >= 2);
      const bool inline_n = ub && mask == 1;
      EXPECT_EQ(subgraph.FindNode("broadcast") == nullptr, inline_n);
      if (!inline_n) {
        const auto broadcast = subgraph.FindNode("broadcast");
        ASSERT_NE(broadcast, nullptr);
        EXPECT_EQ(broadcast->outputs[0].attr.repeats, full_shape);
        EXPECT_EQ(broadcast->outputs[0].attr.dtype, folded_half ? af::DT_FLOAT16 : af::DT_FLOAT);
        EXPECT_EQ(ascir::GetCvBroadcastShape(*broadcast).empty(), !ub);
      }
      if (half) {
        EXPECT_EQ(subgraph.FindNode("abs")->outputs[0].attr.dtype, folded_half ? af::DT_FLOAT16 : af::DT_FLOAT);
      } else if (variant == 1) {
        EXPECT_EQ(subgraph.FindNode("mul")->outputs[0].attr.dtype, af::DT_FLOAT);
      }
    }
  }
  EXPECT_TRUE(found_ub);
  EXPECT_TRUE(found_common);
}

void BuildHalfBinaryOutputBroadcastGraph(af::AscGraph &graph, int variant, bool single_mul = false,
                                         int broadcast_mask = 1) {
  const auto vars = CreateTwoDimGraphVars(graph, 64, 64);
  const auto source_m = (broadcast_mask & 2) != 0 ? One : vars.s0;
  const auto source_n = (broadcast_mask & 1) != 0 ? One : vars.s1;
  const std::vector<af::Expression> source_shape{source_m, source_n};
  const std::vector<af::Expression> source_strides{(broadcast_mask & 2) != 0 ? Zero : source_n,
                                                   (broadcast_mask & 1) != 0 ? Zero : One};
  Data data0("data0", graph), data1("data1", graph), data2("data2", graph);
  Load load0("load0"), load1("load1"), load2("load2");
  InitData2D(data0, af::DT_FLOAT16, vars, {vars.s1, One}, {source_m, vars.s1}, 0);
  InitData2D(data1, af::DT_FLOAT16, vars, {source_n, One}, {vars.s1, source_n}, 1);
  InitData2D(data2, variant == 2 ? af::DT_FLOAT : af::DT_FLOAT16, vars, {vars.s1, One}, {vars.s0, vars.s1}, 2);
  InitLoad2D(load0, data0.y, af::DT_FLOAT16, vars, {vars.s1, One}, {source_m, vars.s1});
  InitLoad2D(load1, data1.y, af::DT_FLOAT16, vars, {source_n, One}, {vars.s1, source_n});
  InitLoad2D(load2, data2.y, variant == 2 ? af::DT_FLOAT : af::DT_FLOAT16, vars, {vars.s1, One}, {vars.s0, vars.s1});
  MatMul mm("matmul");
  InitMatMul2D(mm, load0.y, load1.y, vars);
  SetTensor2D(mm.y, af::DT_FLOAT16, vars, source_strides, source_shape);
  Cast cast_mm("cast_mm");
  cast_mm.x = mm.y;
  SetSchedAxis2D(cast_mm, vars);
  SetTensor2D(cast_mm.y, af::DT_FLOAT, vars, source_strides, source_shape);
  Broadcast brc("broadcast");
  brc.x = cast_mm.y;
  SetSchedAxis2D(brc, vars);
  SetTensor2D(brc.y, af::DT_FLOAT, vars, {vars.s1, One}, {vars.s0, vars.s1});
  Abs abs("abs");
  abs.x = brc.y;
  SetSchedAxis2D(abs, vars);
  SetTensor2D(abs.y, af::DT_FLOAT, vars, {vars.s1, One}, {vars.s0, vars.s1});
  Cast cast_v("cast_v");
  if (variant != 2) {
    cast_v.x = load2.y;
    SetSchedAxis2D(cast_v, vars);
    SetTensor2D(cast_v.y, af::DT_FLOAT, vars, {vars.s1, One}, {vars.s0, vars.s1});
  }
  Cast cast_out("cast_out");
  ConnectHalfBinaryOutput(cast_out, abs, load2, cast_v, vars, variant, single_mul);
  SetSchedAxis2D(cast_out, vars);
  SetTensor2D(cast_out.y, af::DT_FLOAT16, vars, {vars.s1, One}, {vars.s0, vars.s1});
  Store store("store");
  Output output("output");
  InitStoreOutput2D(store, output, cast_out.y, vars);
  store.y.dtype = af::DT_FLOAT16;
  output.y.dtype = af::DT_FLOAT16;
  ASSERT_EQ(optimize::AscGraphInfoComplete::CompleteApiInfo(graph), af::SUCCESS);
}

TEST_F(CubeScheduleCaseGeneratorTest, BroadcastPreservesArithmeticAndCandidateLayouts) {
  for (bool multiply : {false, true}) {
    for (int variant : {0, 1, 2, 3}) {
      if (multiply && variant == 1) {
        continue;
      }  // Variant 1 is a Mul/Sub chain.
      for (int mask : {1, 2, 3}) {
        SCOPED_TRACE(::testing::Message() << multiply << ":" << variant << ":" << mask);
        af::AscGraph graph("half_binary_broadcast");
        BuildHalfBinaryOutputBroadcastGraph(graph, variant == 3 ? 2 : variant, multiply, mask);
        if (variant == 3) {
          ASSERT_NO_FATAL_FAILURE(ConvertHalfBroadcastGraphToFloat(graph));
        }
        const auto full_shape = graph.FindNode("broadcast")->outputs[0].attr.repeats;
        const auto narrow_shape = graph.FindNode("matmul")->outputs[0].attr.repeats;
        std::vector<ScheduleTask> tasks;
        optimize::CubeFusionCaseGenerator generator;
        ASSERT_EQ(generator.GeneratorTask(graph, tasks, OptimizerOptions{}), af::SUCCESS);
        ASSERT_NO_FATAL_FAILURE(CheckHalfBinaryBroadcastTasks(tasks, full_shape, multiply, variant, mask));
        EXPECT_EQ(graph.FindNode("cast_out") == nullptr, variant == 3);
        EXPECT_NE(graph.FindNode("broadcast"), nullptr);
        EXPECT_EQ(graph.FindNode(multiply ? "mul" : "sub")->outputs[0].attr.dtype, af::DT_FLOAT);
        EXPECT_EQ(graph.FindNode("matmul")->outputs[0].attr.repeats, narrow_shape);
      }
    }
  }
}

TEST_F(CubeScheduleCaseGeneratorTest, Test_MatMul_Add_Shared_Data_Split) {
  af::AscGraph graph("matmul_add_shared_data_split");
  ConstructMatMulAddSharedInput(graph);
  std::vector<ScheduleTask> tasks;
  optimize::CubeFusionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  ASSERT_EQ(tasks.size(), 2UL);
  ASSERT_EQ(tasks[0].grouped_graphs.size(), 2UL);
  ASSERT_EQ(tasks[1].grouped_graphs.size(), 2UL);

  size_t data0_graph_count = 0UL;
  size_t data0_cube_graph_count = 0UL;
  size_t data0_vector_graph_load_count = 0UL;
  for (const auto &grouped_graph : tasks[0].grouped_graphs) {
    const auto count = CountDataNodeByNameAndIndex(grouped_graph, "data0", 0);
    if (count == 0UL) {
      continue;
    }
    ++data0_graph_count;
    if (ScheduleUtils::HasComputeType(grouped_graph, af::ComputeType::kComputeCube)) {
      ++data0_cube_graph_count;
    } else {
      data0_vector_graph_load_count = CountLoadsFromData(grouped_graph, "data0");
    }
  }
  EXPECT_EQ(data0_graph_count, 2UL);
  EXPECT_EQ(data0_cube_graph_count, 1UL);
  EXPECT_EQ(data0_vector_graph_load_count, 2UL);
}

TEST_F(CubeScheduleCaseGeneratorTest, Test_MatMul_Bias_Store) {
  af::AscGraph graph("matmul_bias_store");
  ConstructJustMatMulBias(graph);
  std::vector<ScheduleTask> tasks;
  optimize::CubeFusionCaseGenerator generator;
  OptimizerOptions options;
  generator.GeneratorTask(graph, tasks, options);
  ASSERT_EQ(tasks.size(), 1UL);
  ASSERT_EQ(tasks[0].grouped_graphs.size(), 1UL);
}
}  // namespace schedule
