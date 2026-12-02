/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "schedule_utils.h"

namespace optimize {
namespace {

int64_t GetNodeId(af::AscGraph &graph, const char *node_name) {
  auto node = graph.FindNode(node_name);
  EXPECT_NE(node, nullptr);
  return (node == nullptr) ? -1 : node->GetOpDescBarePtr()->GetId();
}

void SetNodeLoopAxis(af::AscGraph &graph, const char *node_name, const int64_t loop_axis) {
  auto node = graph.FindNode(node_name);
  ASSERT_NE(node, nullptr);
  node->attr.sched.loop_axis = loop_axis;
}

// reduce->brc->reduce链且brc所在组先于两侧reduce编组：R0(A)链经add0连接brc的输出侧，
// brc(C)填充时向输入/输出双向扩散，同时发现reduceA(B)与reduceB(B)两个同轴种子：
// {data0 -> load0 -> abs0(A) -> r0(A,reduce) -> p0(A) -> add0(A) <- brc(C) <- loadA <- dataA,
//  reduceA(B,reduce) -> brc(C) -> reduceB(B,reduce) -> storeB -> outputB,
//  add0(A) -> storeP -> outputP}
af::AscGraph CreateReduceBrcReduceGraph(const char *name) {
  af::AscGraph graph(name);
  af::ascir_op::Data data0("data0", graph);
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load0.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Max r0("r0");
  r0.x = abs0.y;
  r0.attr.api.compute_type = af::ComputeType::kComputeReduce;
  r0.attr.api.type = af::ApiType::kAPITypeCompute;
  r0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Abs p0("p0");
  p0.x = r0.y;
  p0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  p0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Data dataA("dataA", graph);
  dataA.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  dataA.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load loadA("loadA");
  loadA.x = dataA.y;
  loadA.attr.api.compute_type = af::ComputeType::kComputeLoad;
  loadA.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Max reduceA("reduceA");
  reduceA.x = loadA.y;
  reduceA.attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduceA.attr.api.type = af::ApiType::kAPITypeCompute;
  reduceA.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Broadcast brc("brc");
  brc.x = reduceA.y;
  brc.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc.attr.api.type = af::ApiType::kAPITypeCompute;
  brc.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Add add0("add0");
  add0.x1 = p0.y;
  add0.x2 = brc.y;
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.attr.api.type = af::ApiType::kAPITypeCompute;
  add0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Max reduceB("reduceB");
  reduceB.x = brc.y;
  reduceB.attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduceB.attr.api.type = af::ApiType::kAPITypeCompute;
  reduceB.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Store storeB("storeB");
  storeB.x = reduceB.y;
  storeB.attr.api.compute_type = af::ComputeType::kComputeStore;
  storeB.attr.api.type = af::ApiType::kAPITypeCompute;
  storeB.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output outputB("outputB");
  outputB.x = storeB.y;
  outputB.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  outputB.attr.api.type = af::ApiType::kAPITypeBuffer;
  outputB.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Store storeP("storeP");
  storeP.x = add0.y;
  storeP.attr.api.compute_type = af::ComputeType::kComputeStore;
  storeP.attr.api.type = af::ApiType::kAPITypeCompute;
  storeP.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output outputP("outputP");
  outputP.x = storeP.y;
  outputP.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  outputP.attr.api.type = af::ApiType::kAPITypeBuffer;
  outputP.y.dtype = ge::DT_FLOAT;
  return graph;
}

// 端到端组排序ST：修复前brc组先编组时，两侧reduce同轮同key被错误并入同一分组，组级成环使
// RenumberLoopGroupsByDependency保序回退、组排序失效（排序结果退为基础拓扑序，R0链在前）；
// 修复后两侧reduce独立成组，组序按依赖重排为reduceA组->brc组->R0组->reduceB组，
// 排序后组间不穿插。断言brc组整体先于R0组可直接区分修复前后行为。
TEST(LoopGroupSortingSt, ReduceBrcReduceSortsByGroupOrder) {
  auto graph = CreateReduceBrcReduceGraph("reduce_brc_reduce_sorting");
  const auto axis_a = graph.CreateAxis("z_a", af::Symbol(4)).id;
  const auto axis_b = graph.CreateAxis("z_b", af::Symbol(8)).id;
  const auto axis_c = graph.CreateAxis("z_c", af::Symbol(2)).id;
  SetNodeLoopAxis(graph, "abs0", axis_a);
  SetNodeLoopAxis(graph, "r0", axis_a);
  SetNodeLoopAxis(graph, "p0", axis_a);
  SetNodeLoopAxis(graph, "add0", axis_a);
  SetNodeLoopAxis(graph, "reduceA", axis_b);
  SetNodeLoopAxis(graph, "reduceB", axis_b);
  SetNodeLoopAxis(graph, "brc", axis_c);

  ASSERT_TRUE(ScheduleUtils::IsNeedLoopGrouping(graph));
  ASSERT_EQ(ScheduleUtils::TopologicalSorting(graph, true), af::SUCCESS);

  // reduceA组（组0）链内依赖拓扑序
  EXPECT_TRUE(GetNodeId(graph, "dataA") < GetNodeId(graph, "loadA"));
  EXPECT_TRUE(GetNodeId(graph, "loadA") < GetNodeId(graph, "reduceA"));
  // reduceA组 -> brc组（组1）依赖序
  EXPECT_TRUE(GetNodeId(graph, "reduceA") < GetNodeId(graph, "brc"));
  // brc组整体先于R0组（组2）：组间不穿插（修复前组级成环回退基础序，data0在前）
  EXPECT_TRUE(GetNodeId(graph, "brc") < GetNodeId(graph, "data0"));
  // R0组（组2）链内依赖拓扑序
  EXPECT_TRUE(GetNodeId(graph, "data0") < GetNodeId(graph, "load0"));
  EXPECT_TRUE(GetNodeId(graph, "load0") < GetNodeId(graph, "abs0"));
  EXPECT_TRUE(GetNodeId(graph, "abs0") < GetNodeId(graph, "r0"));
  EXPECT_TRUE(GetNodeId(graph, "r0") < GetNodeId(graph, "p0"));
  EXPECT_TRUE(GetNodeId(graph, "p0") < GetNodeId(graph, "add0"));
  EXPECT_TRUE(GetNodeId(graph, "brc") < GetNodeId(graph, "add0"));
  EXPECT_TRUE(GetNodeId(graph, "add0") < GetNodeId(graph, "storeP"));
  // R0组整体先于reduceB组（组3）：组间不穿插
  EXPECT_TRUE(GetNodeId(graph, "outputP") < GetNodeId(graph, "reduceB"));
  // reduceB组（组3）链内依赖拓扑序
  EXPECT_TRUE(GetNodeId(graph, "brc") < GetNodeId(graph, "reduceB"));
  EXPECT_TRUE(GetNodeId(graph, "reduceB") < GetNodeId(graph, "storeB"));
}

}  // namespace
}  // namespace optimize
