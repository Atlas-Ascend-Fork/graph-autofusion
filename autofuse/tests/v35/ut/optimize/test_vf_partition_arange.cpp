/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "vf_partition_test_fixture.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace af::ops;
using namespace optimize::autoschedule;

namespace optimize {
using namespace ge;

TEST_F(VfPartition, brc_only_revert) {
  af::AscGraph graph("brc_abs");
  auto s0 = af::Symbol(10);
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Scalar scalar0("scalar0", graph);
  *scalar0.y.repeats = {af::sym::kSymbolOne, af::sym::kSymbolOne};
  *scalar0.y.strides = {af::sym::kSymbolZero, af::sym::kSymbolZero};
  scalar0.ir_attr.SetValue("888");
  scalar0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Broadcast brc("brc");
  brc.x = scalar0.y;
  brc.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc.attr.sched.axis = {z0.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.axis = {z0.id};
  *brc.y.repeats = {s0};
  *brc.y.strides = {One};
  *brc.y.vectorized_axis = {z0.id};

  af::ascir_op::Store store("store");
  store.x = brc.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.sched.axis = {z0.id};
  store.y.dtype = af::DT_FLOAT;
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {One};
  *store.y.vectorized_axis = {z0.id};

  ASSERT_EQ(AlignmentHandler::AlignVectorizedStrides(graph), af::SUCCESS);

  VectorFuncPartitioner partitioner(graph);
  ASSERT_EQ(partitioner.Partition(), af::SUCCESS);
  std::vector<af::AscGraph> sub_graphs;
  graph.GetAllSubGraphs(sub_graphs);
  EXPECT_TRUE(sub_graphs.empty());
}

TEST_F(VfPartition, ArangeStoreControlEdgeRejectsSingletonPartition) {
  af::AscGraph graph("arange_store_control");
  const auto size = af::Symbol(32);
  const auto axis = graph.CreateAxis("z0", size);
  af::ascir_op::Arange arange("arange");
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT32;
  af::ascir_op::Store store("store");
  store.y.dtype = af::DT_INT32;
  af::ascir_op::Output output("output");
  ASSERT_NE(graph.AddNode(arange), nullptr);
  ASSERT_NE(graph.AddNode(store), nullptr);
  ASSERT_NE(graph.AddNode(output), nullptr);
  store.x = arange.y;
  output.x = store.y;
  output.ir_attr.SetIndex(0);
  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis = {axis.id};
    for (auto &node_output : node->outputs()) {
      node_output->attr.axis = {axis.id};
      node_output->attr.repeats = {size};
      node_output->attr.strides = {One};
      node_output->attr.vectorized_axis = {axis.id};
      node_output->attr.vectorized_strides = {One};
    }
  }
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ASSERT_EQ(af::GraphUtils::AddEdge(graph.FindNode("arange")->GetOutControlAnchor(),
                                    graph.FindNode("store")->GetInControlAnchor()),
            af::GRAPH_SUCCESS);

  auto cluster = std::make_shared<Cluster>(graph.FindNode("arange"), 0UL);
  cluster->meta_data_.enable_vf = true;
  cluster->out_nodes_.insert(graph.FindNode("arange"));
  VectorFuncPartitioner partitioner(graph);
  partitioner.cluster_dict_.AddCluster(cluster);
  ASSERT_NE(partitioner.BuildSubgraphs(), af::SUCCESS);
  std::vector<af::AscGraph> subgraphs;
  ASSERT_EQ(graph.GetAllSubGraphs(subgraphs), af::SUCCESS);
  EXPECT_TRUE(subgraphs.empty());
  EXPECT_EQ(graph.FindNode("arange")->GetOutControlNodesSize(), 1UL);
  EXPECT_EQ(graph.FindNode("store")->GetInControlNodesSize(), 1UL);
}

TEST_F(VfPartition, ArangeWithMismatchedVectorizedLayoutIsNotPartitioned) {
  af::AscGraph graph("arange_invalid_vectorized_layout");
  const auto size = af::Symbol(32);
  const auto axis = graph.CreateAxis("z0", size);
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT32;
  af::ascir_op::Store store("store");
  store.x = arange.y;
  store.y.dtype = af::DT_INT32;
  af::ascir_op::Output output("output");
  output.x = store.y;
  output.ir_attr.SetIndex(0);
  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis = {axis.id};
    for (auto &node_output : node->outputs()) {
      node_output->attr.axis = {axis.id};
      node_output->attr.repeats = {size};
      node_output->attr.strides = {One};
      node_output->attr.vectorized_axis = {axis.id};
      node_output->attr.vectorized_strides = {One};
    }
  }
  graph.FindNode("arange")->outputs[0].attr.vectorized_strides.clear();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  VectorFuncPartitioner partitioner(graph);
  ASSERT_EQ(partitioner.Partition(), af::SUCCESS);

  std::vector<af::AscGraph> subgraphs;
  ASSERT_EQ(graph.GetAllSubGraphs(subgraphs), af::SUCCESS);
  EXPECT_TRUE(subgraphs.empty());
  EXPECT_NE(graph.FindNode("arange"), nullptr);
}

TEST_F(VfPartition, ArangeVectorFunctionRequiresUnitStride) {
  af::AscGraph graph("arange_vf_capability");
  const auto size = af::Symbol(32);
  const auto axis = graph.CreateAxis("z0", size);
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT32;
  *arange.y.vectorized_axis = {axis.id};
  *arange.y.vectorized_strides = {One};
  auto arange_node = graph.FindNode("arange");
  ASSERT_NE(arange_node, nullptr);
  auto codegen_impl = ascgen_utils::GetAscIrCodegenImpl(arange_node->GetType());
  ASSERT_NE(codegen_impl, nullptr);
  EXPECT_TRUE(codegen_impl->IsVectorFunctionSupported(*arange_node));

  arange_node->outputs[0].attr.vectorized_strides = {Zero};
  EXPECT_FALSE(codegen_impl->IsVectorFunctionSupported(*arange_node));
  arange_node->outputs[0].attr.vectorized_strides = {af::Symbol(2)};
  EXPECT_FALSE(codegen_impl->IsVectorFunctionSupported(*arange_node));
  arange_node->outputs[0].attr.vectorized_strides.clear();
  EXPECT_FALSE(codegen_impl->IsVectorFunctionSupported(*arange_node));
}

TEST_F(VfPartition, ArangeVectorFunctionSupportsContiguousMultiAxisLayout) {
  af::AscGraph graph("arange_contiguous_multi_axis");
  const auto rows = af::Symbol(4);
  const auto cols = af::Symbol(8);
  const auto row_axis = graph.CreateAxis("row", rows);
  const auto col_axis = graph.CreateAxis("col", cols);
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT64;
  *arange.y.axis = {row_axis.id, col_axis.id};
  *arange.y.repeats = {rows, cols};
  *arange.y.strides = {cols, One};
  *arange.y.vectorized_axis = {row_axis.id, col_axis.id};
  *arange.y.vectorized_strides = {cols, One};

  auto arange_node = graph.FindNode("arange");
  ASSERT_NE(arange_node, nullptr);
  auto codegen_impl = ascgen_utils::GetAscIrCodegenImpl(arange_node->GetType());
  ASSERT_NE(codegen_impl, nullptr);
  EXPECT_TRUE(codegen_impl->IsVectorFunctionSupported(*arange_node));
}

TEST_F(VfPartition, ArangeVectorFunctionSupportsAlignedOuterVectorizedStride) {
  af::AscGraph graph("arange_aligned_outer_stride");
  const auto rows = af::Symbol(4);
  const auto cols = af::Symbol(8);
  const auto row_axis = graph.CreateAxis("row", rows);
  const auto col_axis = graph.CreateAxis("col", cols);
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT64;
  *arange.y.axis = {row_axis.id, col_axis.id};
  *arange.y.repeats = {rows, cols};
  *arange.y.strides = {cols, One};
  *arange.y.vectorized_axis = {row_axis.id, col_axis.id};
  *arange.y.vectorized_strides = {af::Symbol(16), One};

  auto arange_node = graph.FindNode("arange");
  ASSERT_NE(arange_node, nullptr);
  auto codegen_impl = ascgen_utils::GetAscIrCodegenImpl(arange_node->GetType());
  ASSERT_NE(codegen_impl, nullptr);
  EXPECT_TRUE(codegen_impl->IsVectorFunctionSupported(*arange_node));
}

TEST_F(VfPartition, ArangeVectorFunctionUsesLastNonZeroStride) {
  af::AscGraph graph("arange_trailing_singleton");
  const auto rows = af::Symbol(8);
  const auto row_axis = graph.CreateAxis("row", rows);
  const auto singleton_axis = graph.CreateAxis("singleton", One);
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT64;
  *arange.y.axis = {row_axis.id, singleton_axis.id};
  *arange.y.repeats = {rows, One};
  *arange.y.strides = {One, Zero};
  *arange.y.vectorized_axis = {row_axis.id, singleton_axis.id};
  *arange.y.vectorized_strides = {One, Zero};

  auto arange_node = graph.FindNode("arange");
  ASSERT_NE(arange_node, nullptr);
  auto codegen_impl = ascgen_utils::GetAscIrCodegenImpl(arange_node->GetType());
  ASSERT_NE(codegen_impl, nullptr);
  EXPECT_TRUE(codegen_impl->IsVectorFunctionSupported(*arange_node));

  arange_node->outputs[0].attr.vectorized_strides = {af::Symbol(2), Zero};
  EXPECT_FALSE(codegen_impl->IsVectorFunctionSupported(*arange_node));
  arange_node->outputs[0].attr.vectorized_strides = {Zero, Zero};
  EXPECT_FALSE(codegen_impl->IsVectorFunctionSupported(*arange_node));
}

// 前端显式 Arange 视图：lane(取值)轴在中间、尾部为退化轴(size=1/stride=0)时,
// NormalizeArangeBroadcastViews 应正常归一化, 不得误判为非法(Optimize fail)。
TEST_F(VfPartition, NormalizeArangeBroadcastAcceptsDegenerateTail) {
  af::AscGraph graph("arange_normalize_degenerate_tail");
  const auto a0_size = af::Symbol(128);
  const auto a2_size = af::Symbol(50);
  const auto a1_size = af::Symbol(32);
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);
  const auto a1 = graph.CreateAxis("a1", a1_size);

  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT64;
  af::ascir_op::Broadcast brc("brc");
  brc.x = arange.y;
  brc.y.dtype = af::DT_INT64;

  auto arange_node = graph.FindNode("arange");
  auto brc_node = graph.FindNode("brc");
  ASSERT_NE(arange_node, nullptr);
  ASSERT_NE(brc_node, nullptr);
  const std::vector<af::AxisId> axes = {a0.id, a2.id, a1.id};
  arange_node->attr.sched.axis = axes;
  arange_node->outputs[0].attr.axis = axes;
  arange_node->outputs[0].attr.repeats = {One, a2_size, One};
  arange_node->outputs[0].attr.strides = {Zero, One, Zero};
  brc_node->attr.sched.axis = axes;
  brc_node->outputs[0].attr.axis = axes;
  brc_node->outputs[0].attr.repeats = {a0_size, a2_size, One};
  brc_node->outputs[0].attr.strides = {a2_size, One, Zero};

  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::SUCCESS);
}

// 取值轴之后若存在非退化广播轴(size>1/stride=0), 线性 Arange 无法表达沿该轴的重复取值,
// 必须继续拒绝。
TEST_F(VfPartition, NormalizeArangeBroadcastRejectsBroadcastTail) {
  af::AscGraph graph("arange_normalize_broadcast_tail");
  const auto a0_size = af::Symbol(128);
  const auto a2_size = af::Symbol(50);
  const auto a1_size = af::Symbol(32);
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);
  const auto a1 = graph.CreateAxis("a1", a1_size);

  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT64;
  af::ascir_op::Broadcast brc("brc");
  brc.x = arange.y;
  brc.y.dtype = af::DT_INT64;

  auto arange_node = graph.FindNode("arange");
  auto brc_node = graph.FindNode("brc");
  ASSERT_NE(arange_node, nullptr);
  ASSERT_NE(brc_node, nullptr);
  const std::vector<af::AxisId> axes = {a0.id, a2.id, a1.id};
  arange_node->attr.sched.axis = axes;
  arange_node->outputs[0].attr.axis = axes;
  arange_node->outputs[0].attr.repeats = {One, a2_size, One};
  arange_node->outputs[0].attr.strides = {Zero, One, Zero};
  brc_node->attr.sched.axis = axes;
  brc_node->outputs[0].attr.axis = axes;
  brc_node->outputs[0].attr.repeats = {a0_size, a2_size, a1_size};
  brc_node->outputs[0].attr.strides = {a2_size, One, Zero};

  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::FAILED);
}

// 原有 Pattern A(取值轴为尾轴且 stride==1)必须保持通过, 防止回归。
TEST_F(VfPartition, NormalizeArangeBroadcastAcceptsUnitTailStride) {
  af::AscGraph graph("arange_normalize_unit_tail");
  const auto a0_size = af::Symbol(128);
  const auto a2_size = af::Symbol(50);
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);

  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT64;
  af::ascir_op::Broadcast brc("brc");
  brc.x = arange.y;
  brc.y.dtype = af::DT_INT64;

  auto arange_node = graph.FindNode("arange");
  auto brc_node = graph.FindNode("brc");
  ASSERT_NE(arange_node, nullptr);
  ASSERT_NE(brc_node, nullptr);
  const std::vector<af::AxisId> axes = {a0.id, a2.id};
  arange_node->attr.sched.axis = axes;
  arange_node->outputs[0].attr.axis = axes;
  arange_node->outputs[0].attr.repeats = {One, a2_size};
  arange_node->outputs[0].attr.strides = {Zero, One};
  brc_node->attr.sched.axis = axes;
  brc_node->outputs[0].attr.axis = axes;
  brc_node->outputs[0].attr.repeats = {a0_size, a2_size};
  brc_node->outputs[0].attr.strides = {a2_size, One};

  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::SUCCESS);
}

// Arange 作为 Rand/Randn 的 offset(输入下标 1)时保留在根图的前提是 dense 确实可能被选中:
// 标量 seed + dense 支持的输出 dtype + Arange(base=0, step=1)。此时 dense 判定依赖
// Arange 节点上的属性, 融合进 VectorFunc 后属性不可达。
TEST_F(VfPartition, ArangeConsumedAsScalarSeededRandOffsetIsNotPartitioned) {
  af::AscGraph graph("arange_rand_offset");
  const auto size = af::Symbol(32);
  const auto axis = graph.CreateAxis("z0", size);
  af::ascir_op::Data seed("seed", graph);
  seed.y.dtype = af::DT_INT64;
  *seed.y.repeats = {One};
  *seed.y.strides = {Zero};
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT32;
  af::ascir_op::Rand rand_op("rand", graph);
  rand_op.seed = seed.y;
  rand_op.offset = arange.y;
  rand_op.y.dtype = af::DT_FLOAT;
  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis = {axis.id};
    for (auto &node_output : node->outputs()) {
      node_output->attr.axis = {axis.id};
      node_output->attr.repeats = {size};
      node_output->attr.strides = {One};
      node_output->attr.vectorized_axis = {axis.id};
      node_output->attr.vectorized_strides = {One};
    }
  }
  // 覆盖上面的统一布局设置: 标量 seed 保持全退化轴, 否则会被当成 tensor seed。
  graph.FindNode("seed")->outputs[0].attr.repeats = {One};
  graph.FindNode("seed")->outputs[0].attr.strides = {Zero};

  VectorFuncPartitioner partitioner(graph);
  EXPECT_TRUE(partitioner.ShouldDisableArangeVF(graph.FindNode("arange")));
}

// tensor seed 不可能走 dense, 保留 Arange 只会把整段 offset 退化成标量物化, 因此不保留。
TEST_F(VfPartition, ArangeConsumedAsTensorSeededRandOffsetKeepsVfSupport) {
  af::AscGraph graph("arange_tensor_seed_rand_offset");
  const auto size = af::Symbol(32);
  const auto axis = graph.CreateAxis("z0", size);
  af::ascir_op::Data seed("seed", graph);
  seed.y.dtype = af::DT_INT64;
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT32;
  af::ascir_op::Rand rand_op("rand", graph);
  rand_op.seed = seed.y;
  rand_op.offset = arange.y;
  rand_op.y.dtype = af::DT_FLOAT;
  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis = {axis.id};
    for (auto &node_output : node->outputs()) {
      node_output->attr.axis = {axis.id};
      node_output->attr.repeats = {size};
      node_output->attr.strides = {One};
      node_output->attr.vectorized_axis = {axis.id};
      node_output->attr.vectorized_strides = {One};
    }
  }

  VectorFuncPartitioner partitioner(graph);
  EXPECT_FALSE(partitioner.ShouldDisableArangeVF(graph.FindNode("arange")));
}

// 非 (0,1) Arange 不满足 dense 的 start+i 证明, 保留它也不会命中 dense。
TEST_F(VfPartition, ArangeWithNonUnitStepForRandOffsetKeepsVfSupport) {
  af::AscGraph graph("arange_non_unit_step_rand_offset");
  const auto size = af::Symbol(32);
  const auto axis = graph.CreateAxis("z0", size);
  af::ascir_op::Data seed("seed", graph);
  seed.y.dtype = af::DT_INT64;
  *seed.y.repeats = {One};
  *seed.y.strides = {Zero};
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(2));
  arange.y.dtype = af::DT_INT32;
  af::ascir_op::Rand rand_op("rand", graph);
  rand_op.seed = seed.y;
  rand_op.offset = arange.y;
  rand_op.y.dtype = af::DT_FLOAT;
  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis = {axis.id};
    for (auto &node_output : node->outputs()) {
      node_output->attr.axis = {axis.id};
      node_output->attr.repeats = {size};
      node_output->attr.strides = {One};
      node_output->attr.vectorized_axis = {axis.id};
      node_output->attr.vectorized_strides = {One};
    }
  }

  VectorFuncPartitioner partitioner(graph);
  EXPECT_FALSE(partitioner.ShouldDisableArangeVF(graph.FindNode("arange")));
}

// 非 Rand/Randn 消费的 Arange 不受该规则影响, 保持既有 VF 能力。
TEST_F(VfPartition, ArangeConsumedByNonRandKeepsVfSupport) {
  af::AscGraph graph("arange_non_rand_consumer");
  const auto size = af::Symbol(32);
  const auto axis = graph.CreateAxis("z0", size);
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT32;
  af::ascir_op::Abs abs("abs");
  graph.AddNode(abs);
  abs.x = arange.y;
  abs.y.dtype = af::DT_INT32;
  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis = {axis.id};
    for (auto &node_output : node->outputs()) {
      node_output->attr.axis = {axis.id};
      node_output->attr.repeats = {size};
      node_output->attr.strides = {One};
      node_output->attr.vectorized_axis = {axis.id};
      node_output->attr.vectorized_strides = {One};
    }
  }

  VectorFuncPartitioner partitioner(graph);
  EXPECT_FALSE(partitioner.ShouldDisableArangeVF(graph.FindNode("arange")));
}

namespace {
void ConfigureArangeBroadcast(af::AscGraph &graph, const std::vector<af::AxisId> &in_axes,
                              const std::vector<af::Expression> &in_sizes,
                              const std::vector<af::Expression> &in_strides, const std::vector<af::AxisId> &out_axes,
                              const std::vector<af::Expression> &out_sizes,
                              const std::vector<af::Expression> &out_strides,
                              const std::vector<af::Expression> &out_vectorized_strides = {}) {
  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = af::DT_INT64;
  af::ascir_op::Broadcast brc("brc");
  brc.x = arange.y;
  brc.y.dtype = af::DT_INT64;
  auto arange_node = graph.FindNode("arange");
  auto brc_node = graph.FindNode("brc");
  arange_node->attr.sched.axis = in_axes;
  arange_node->outputs[0].attr.axis = in_axes;
  arange_node->outputs[0].attr.repeats = in_sizes;
  arange_node->outputs[0].attr.strides = in_strides;
  brc_node->attr.sched.axis = out_axes;
  brc_node->outputs[0].attr.axis = out_axes;
  brc_node->outputs[0].attr.repeats = out_sizes;
  brc_node->outputs[0].attr.strides = out_strides;
  if (!out_vectorized_strides.empty()) {
    brc_node->outputs[0].attr.vectorized_axis = out_axes;
    brc_node->outputs[0].attr.vectorized_strides = out_vectorized_strides;
  }
}
}  // namespace

// 1D Arange(轴数少于 Broadcast 输出)走补齐路径: 覆盖 PadArangeViewToBroadcast。
TEST_F(VfPartition, NormalizeArangeBroadcastPads1DArange) {
  af::AscGraph graph("arange_norm_pad");
  const auto a0_size = af::Symbol(128);
  const auto a2_size = af::Symbol(50);
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);
  ConfigureArangeBroadcast(graph, {a2.id}, {a2_size}, {One}, {a0.id, a2.id}, {a0_size, a2_size}, {a2_size, One},
                           {a2_size, One});
  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::SUCCESS);
}

TEST_F(VfPartition, NormalizeArangeBroadcastRejectsTailMismatch) {
  af::AscGraph graph("arange_norm_tail_mismatch");
  const auto a0_size = af::Symbol(128);
  const auto a1_size = af::Symbol(32);
  const auto a2_size = af::Symbol(50);
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a1 = graph.CreateAxis("a1", a1_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);
  ConfigureArangeBroadcast(graph, {a2.id}, {a2_size}, {One}, {a0.id, a1.id}, {a0_size, a1_size}, {a1_size, One});
  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::FAILED);
}

TEST_F(VfPartition, NormalizeArangeBroadcastRejectsNonUnitVaryingStride) {
  af::AscGraph graph("arange_norm_non_unit_varying");
  const auto a0_size = af::Symbol(128);
  const auto a2_size = af::Symbol(50);
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);
  ConfigureArangeBroadcast(graph, {a0.id, a2.id}, {One, a2_size}, {Zero, af::Symbol(2)}, {a0.id, a2.id},
                           {a0_size, a2_size}, {a2_size, One});
  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::FAILED);
}

// 尾轴一致但取值轴不在 Broadcast 输出中。
TEST_F(VfPartition, NormalizeArangeBroadcastRejectsVaryingAxisMissing) {
  af::AscGraph graph("arange_norm_varying_missing");
  const auto a0_size = af::Symbol(128);
  const auto a1_size = af::Symbol(32);
  const auto a2_size = af::Symbol(50);
  const auto a3_size = af::Symbol(50);
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a1 = graph.CreateAxis("a1", a1_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);
  const auto a3 = graph.CreateAxis("a3", a3_size);
  ConfigureArangeBroadcast(graph, {a0.id, a2.id, a1.id}, {One, a2_size, One}, {Zero, One, Zero}, {a0.id, a3.id, a1.id},
                           {a0_size, a3_size, One}, {a3_size, One, Zero});
  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::FAILED);
}

// 退化尾轴场景下, 取值轴在 Broadcast 输出中 stride 非 1。
TEST_F(VfPartition, NormalizeArangeBroadcastRejectsDegenerateTailNonUnitVarying) {
  af::AscGraph graph("arange_norm_degenerate_non_unit");
  const auto a0_size = af::Symbol(128);
  const auto a2_size = af::Symbol(50);
  const auto a1 = graph.CreateAxis("a1", af::Symbol(1));
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);
  ConfigureArangeBroadcast(graph, {a0.id, a2.id, a1.id}, {One, a2_size, One}, {Zero, One, Zero}, {a0.id, a2.id, a1.id},
                           {a0_size, a2_size, One}, {af::Symbol(100), af::Symbol(2), Zero});
  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::FAILED);
}

// 退化尾轴场景下, 取值轴之后仍有非退化广播轴。
TEST_F(VfPartition, NormalizeArangeBroadcastRejectsDegenerateTailTrailingBroadcast) {
  af::AscGraph graph("arange_norm_degenerate_trailing");
  const auto a0_size = af::Symbol(128);
  const auto a2_size = af::Symbol(50);
  const auto a1_size = af::Symbol(32);
  const auto a0 = graph.CreateAxis("a0", a0_size);
  const auto a2 = graph.CreateAxis("a2", a2_size);
  const auto a1 = graph.CreateAxis("a1", a1_size);
  const auto a3 = graph.CreateAxis("a3", af::Symbol(1));
  ConfigureArangeBroadcast(graph, {a0.id, a2.id, a1.id, a3.id}, {One, a2_size, One, One}, {Zero, One, Zero, Zero},
                           {a0.id, a2.id, a1.id, a3.id}, {a0_size, a2_size, a1_size, One},
                           {af::Symbol(1600), One, Zero, Zero});
  EXPECT_EQ(NormalizeArangeBroadcastViews(graph), af::FAILED);
}

}  // namespace optimize
