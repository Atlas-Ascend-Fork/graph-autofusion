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

}  // namespace optimize
