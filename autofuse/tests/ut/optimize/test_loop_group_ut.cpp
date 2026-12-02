/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "schedule_utils.h"

namespace optimize {
namespace {
// 水平融合双reduce（真实业务场景）：load0同输入分叉两路，两路reduce规约轴相同、各自输出。
// loop_axis赋值模拟真实调度分布：reduce及其前置节点同轴(B)，reduce后继节点异轴(A)。
// data -> load -> {abs0(B) -> max1(B,reduce) -> relu0(A) -> store0 -> output0,
//                  abs1(B) -> max2(B,reduce) -> relu1(A) -> store1 -> output1}
af::AscGraph CreateHorizontalFusionTwoReduce(const char *name) {
  af::AscGraph graph(name);
  af::ascir_op::Data data("data", graph);
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs1("abs1");
  abs1.x = load.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Max max1("max1");
  max1.x = abs0.y;
  max1.attr.api.compute_type = af::ComputeType::kComputeReduce;
  max1.attr.api.type = af::ApiType::kAPITypeCompute;
  max1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Max max2("max2");
  max2.x = abs1.y;
  max2.attr.api.compute_type = af::ComputeType::kComputeReduce;
  max2.attr.api.type = af::ApiType::kAPITypeCompute;
  max2.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Relu relu0("relu0");
  relu0.x = max1.y;
  relu0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  relu0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Relu relu1("relu1");
  relu1.x = max2.y;
  relu1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  relu1.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Store store0("store0");
  store0.x = relu0.y;
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.attr.api.type = af::ApiType::kAPITypeCompute;
  store0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output0("output0");
  output0.x = store0.y;
  output0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output0.attr.api.type = af::ApiType::kAPITypeBuffer;
  output0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Store store1("store1");
  store1.x = relu1.y;
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.attr.api.type = af::ApiType::kAPITypeCompute;
  store1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output1("output1");
  output1.x = store1.y;
  output1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output1.attr.api.type = af::ApiType::kAPITypeBuffer;
  output1.y.dtype = ge::DT_FLOAT;
  return graph;
}

// 同轴区域被异轴分支隔断：max1(A)的输出分叉，relu0支与max1同轴连通，
// exp0(B)支下游回到A轴形成第二个reduce区域（第2轮发现，与组0同轴但不连通）：
// data -> load -> abs0(A) -> max1(A,reduce) -> {relu0(A) -> store0 -> output0,
//                                               exp0(B) -> abs2(A) -> max2(A,reduce) -> store1 -> output1}
af::AscGraph CreateSameAxisDisconnectedBranch(const char *name) {
  af::AscGraph graph(name);
  af::ascir_op::Data data("data", graph);
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Max max1("max1");
  max1.x = abs0.y;
  max1.attr.api.compute_type = af::ComputeType::kComputeReduce;
  max1.attr.api.type = af::ApiType::kAPITypeCompute;
  max1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Relu relu0("relu0");
  relu0.x = max1.y;
  relu0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  relu0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Store store0("store0");
  store0.x = relu0.y;
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.attr.api.type = af::ApiType::kAPITypeCompute;
  store0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output0("output0");
  output0.x = store0.y;
  output0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output0.attr.api.type = af::ApiType::kAPITypeBuffer;
  output0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Exp exp0("exp0");
  exp0.x = max1.y;
  exp0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  exp0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs2("abs2");
  abs2.x = exp0.y;
  abs2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs2.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Max max2("max2");
  max2.x = abs2.y;
  max2.attr.api.compute_type = af::ComputeType::kComputeReduce;
  max2.attr.api.type = af::ApiType::kAPITypeCompute;
  max2.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Store store1("store1");
  store1.x = max2.y;
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.attr.api.type = af::ApiType::kAPITypeCompute;
  store1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output1("output1");
  output1.x = store1.y;
  output1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output1.attr.api.type = af::ApiType::kAPITypeBuffer;
  output1.y.dtype = ge::DT_FLOAT;
  return graph;
}

// 独立双reduce链：两路各自独立读输入，无多引用结构，IsNeedFixTopo不触发：
// {data0 -> load0 -> abs0(B) -> max1(B,reduce) -> relu0(A) -> store0 -> output0,
//  data1 -> load1 -> abs1(B) -> max2(B,reduce) -> relu1(A) -> store1 -> output1}
af::AscGraph CreateIndependentTwoReduceChains(const char *name) {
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

  af::ascir_op::Max max1("max1");
  max1.x = abs0.y;
  max1.attr.api.compute_type = af::ComputeType::kComputeReduce;
  max1.attr.api.type = af::ApiType::kAPITypeCompute;
  max1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Relu relu0("relu0");
  relu0.x = max1.y;
  relu0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  relu0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Store store0("store0");
  store0.x = relu0.y;
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.attr.api.type = af::ApiType::kAPITypeCompute;
  store0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output0("output0");
  output0.x = store0.y;
  output0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output0.attr.api.type = af::ApiType::kAPITypeBuffer;
  output0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Data data1("data1", graph);
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data1.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs1("abs1");
  abs1.x = load1.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Max max2("max2");
  max2.x = abs1.y;
  max2.attr.api.compute_type = af::ComputeType::kComputeReduce;
  max2.attr.api.type = af::ApiType::kAPITypeCompute;
  max2.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Relu relu1("relu1");
  relu1.x = max2.y;
  relu1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  relu1.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Store store1("store1");
  store1.x = relu1.y;
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.attr.api.type = af::ApiType::kAPITypeCompute;
  store1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output1("output1");
  output1.x = store1.y;
  output1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output1.attr.api.type = af::ApiType::kAPITypeBuffer;
  output1.y.dtype = ge::DT_FLOAT;
  return graph;
}

// 同轮同轴双种子：max1(A)的一轮扩散同时发现exp0(B)/abs1(C)/exp1(B)三个不连通分支种子：
// data -> load -> abs0(A) -> max1(A,reduce) -> {exp0(B) -> store0 -> output0,
//                                               abs1(C) -> store1 -> output1,
//                                               exp1(B) -> store2 -> output2}
af::AscGraph CreateSameRoundSameAxisSeeds(const char *name) {
  af::AscGraph graph(name);
  af::ascir_op::Data data("data", graph);
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Max max1("max1");
  max1.x = abs0.y;
  max1.attr.api.compute_type = af::ComputeType::kComputeReduce;
  max1.attr.api.type = af::ApiType::kAPITypeCompute;
  max1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Exp exp0("exp0");
  exp0.x = max1.y;
  exp0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  exp0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs1("abs1");
  abs1.x = max1.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Exp exp1("exp1");
  exp1.x = max1.y;
  exp1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  exp1.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Store store0("store0");
  store0.x = exp0.y;
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.attr.api.type = af::ApiType::kAPITypeCompute;
  store0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output0("output0");
  output0.x = store0.y;
  output0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output0.attr.api.type = af::ApiType::kAPITypeBuffer;
  output0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Store store1("store1");
  store1.x = abs1.y;
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.attr.api.type = af::ApiType::kAPITypeCompute;
  store1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output1("output1");
  output1.x = store1.y;
  output1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output1.attr.api.type = af::ApiType::kAPITypeBuffer;
  output1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Store store2("store2");
  store2.x = exp1.y;
  store2.attr.api.compute_type = af::ComputeType::kComputeStore;
  store2.attr.api.type = af::ApiType::kAPITypeCompute;
  store2.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output2("output2");
  output2.x = store2.y;
  output2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output2.attr.api.type = af::ApiType::kAPITypeBuffer;
  output2.y.dtype = ge::DT_FLOAT;
  return graph;
}

// reduce->brc->reduce链且brc所在组先于两侧reduce编组：R0(W)链经add0连接brc的输出侧，
// brc(B)填充时向输入/输出双向扩散，同时发现reduceA(B2)与reduceB(B2)两个同轴种子：
// {data0 -> load0 -> abs0(W) -> r0(W,reduce) -> p0(W) -> add0(W) <- brc(B) <- loadA <- dataA,
//  reduceA(B2,reduce) -> brc(B) -> reduceB(B2,reduce) -> storeB -> outputB,
//  add0(W) -> storeP -> outputP}
af::AscGraph CreateReduceBrcReduceChain(const char *name) {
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

// 组级依赖环：abs0(A)与首个reduce add1(A)同组，exp0(B)独立成组，两组间存在双向数据边
// （abs0->exp0 与 exp0->add1），RenumberLoopGroupsByDependency应检测成环并保持原分组：
// data -> load -> abs0(A) -> exp0(B) -> add1(A,reduce,双输入abs0/exp0) -> store0 -> output0
af::AscGraph CreateCrossGroupCycle(const char *name) {
  af::AscGraph graph(name);
  af::ascir_op::Data data("data", graph);
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Exp exp0("exp0");
  exp0.x = abs0.y;
  exp0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  exp0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Add add1("add1");
  add1.x1 = abs0.y;
  add1.x2 = exp0.y;
  add1.attr.api.compute_type = af::ComputeType::kComputeReduce;
  add1.attr.api.type = af::ApiType::kAPITypeCompute;
  add1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Store store0("store0");
  store0.x = add1.y;
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.attr.api.type = af::ApiType::kAPITypeCompute;
  store0.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Output output0("output0");
  output0.x = store0.y;
  output0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output0.attr.api.type = af::ApiType::kAPITypeBuffer;
  output0.y.dtype = ge::DT_FLOAT;
  return graph;
}

struct LoopAxisIds {
  int64_t axis_a;
  int64_t axis_b;
};

LoopAxisIds CreateLoopAxisIds(af::AscGraph &graph) {
  return {graph.CreateAxis("z_a", af::Symbol(4)).id, graph.CreateAxis("z_b", af::Symbol(8)).id};
}

void SetNodeLoopAxis(af::AscGraph &graph, const char *node_name, const int64_t loop_axis) {
  auto node = graph.FindNode(node_name);
  ASSERT_NE(node, nullptr);
  node->attr.sched.loop_axis = loop_axis;
}

int64_t GetNodeId(af::AscGraph &graph, const char *node_name) {
  auto node = graph.FindNode(node_name);
  EXPECT_NE(node, nullptr);
  return (node == nullptr) ? -1 : node->GetOpDescBarePtr()->GetId();
}

af::Node *GetNodePtr(af::AscGraph &graph, const char *node_name) {
  auto node = graph.FindNode(node_name);
  EXPECT_NE(node, nullptr);
  return (node == nullptr) ? nullptr : node.get();
}

// 为水平融合图赋loop_axis：reduce及其前置节点为axis_b，reduce后继节点为axis_a
void SetHorizontalFusionLoopAxis(af::AscGraph &graph, const LoopAxisIds &axes) {
  SetNodeLoopAxis(graph, "load", axes.axis_b);
  SetNodeLoopAxis(graph, "abs0", axes.axis_b);
  SetNodeLoopAxis(graph, "abs1", axes.axis_b);
  SetNodeLoopAxis(graph, "max1", axes.axis_b);
  SetNodeLoopAxis(graph, "max2", axes.axis_b);
  SetNodeLoopAxis(graph, "relu0", axes.axis_a);
  SetNodeLoopAxis(graph, "relu1", axes.axis_a);
}

// 为水平融合图赋loop_axis（依赖反向版）：reduce链为axis_a、其前置生产链（load/abs）为axis_b，
// 发现序组0=A(reduce链)先于组1=B(生产链)，与组间依赖方向(B->A)相反，用于构造需要交换组号的场景
void SetReversedDependencyLoopAxis(af::AscGraph &graph, const LoopAxisIds &axes) {
  SetNodeLoopAxis(graph, "load", axes.axis_b);
  SetNodeLoopAxis(graph, "abs0", axes.axis_b);
  SetNodeLoopAxis(graph, "abs1", axes.axis_b);
  SetNodeLoopAxis(graph, "max1", axes.axis_a);
  SetNodeLoopAxis(graph, "max2", axes.axis_a);
  SetNodeLoopAxis(graph, "relu0", axes.axis_a);
  SetNodeLoopAxis(graph, "relu1", axes.axis_a);
}

TEST(LoopGroupTest, IsNeedLoopGroupingNotNeedSingleReduce) {
  af::AscGraph graph("single_reduce");
  af::ascir_op::Data data("data", graph);
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.type = af::ApiType::kAPITypeCompute;

  af::ascir_op::Max max1("max1");
  max1.x = abs0.y;
  max1.attr.api.compute_type = af::ComputeType::kComputeReduce;
  max1.attr.api.type = af::ApiType::kAPITypeCompute;
  max1.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Store store("store");
  store.x = max1.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.type = af::ApiType::kAPITypeCompute;
  store.y.dtype = ge::DT_FLOAT;

  const auto axes = CreateLoopAxisIds(graph);
  SetNodeLoopAxis(graph, "max1", axes.axis_a);
  EXPECT_FALSE(ScheduleUtils::IsNeedLoopGrouping(graph));
}

TEST(LoopGroupTest, IsNeedLoopGroupingNotNeedUnassignedLoopAxis) {
  auto graph = CreateHorizontalFusionTwoReduce("two_reduce_one_unassigned");
  const auto axes = CreateLoopAxisIds(graph);
  // max2保持-1（未经过AutoScheduler），存在未赋值reduce节点，不应进入分组
  SetNodeLoopAxis(graph, "load", axes.axis_b);
  SetNodeLoopAxis(graph, "abs0", axes.axis_b);
  SetNodeLoopAxis(graph, "abs1", axes.axis_b);
  SetNodeLoopAxis(graph, "max1", axes.axis_b);
  SetNodeLoopAxis(graph, "relu0", axes.axis_a);
  SetNodeLoopAxis(graph, "relu1", axes.axis_a);
  EXPECT_FALSE(ScheduleUtils::IsNeedLoopGrouping(graph));
}

TEST(LoopGroupTest, IsNeedLoopGroupingNeedMultipleUniqueAxis) {
  auto graph = CreateHorizontalFusionTwoReduce("two_reduce_valid");
  const auto axes = CreateLoopAxisIds(graph);
  // 双reduce均已赋值，且全图有效loop_axis种类数>1（reduce链B轴+后继A轴）
  SetHorizontalFusionLoopAxis(graph, axes);
  EXPECT_TRUE(ScheduleUtils::IsNeedLoopGrouping(graph));
}

TEST(LoopGroupTest, IsNeedLoopGroupingNotNeedSingleUniqueAxis) {
  auto graph = CreateHorizontalFusionTwoReduce("two_reduce_single_axis");
  const auto axes = CreateLoopAxisIds(graph);
  // 全图仅一种有效loop_axis，无需分组
  SetHorizontalFusionLoopAxis(graph, axes);
  SetNodeLoopAxis(graph, "relu0", axes.axis_b);
  SetNodeLoopAxis(graph, "relu1", axes.axis_b);
  EXPECT_FALSE(ScheduleUtils::IsNeedLoopGrouping(graph));
}

TEST(LoopGroupTest, BuildLoopGroupsHorizontalFusionReduceSameGroup) {
  auto graph = CreateHorizontalFusionTwoReduce("horizontal_fusion");
  const auto axes = CreateLoopAxisIds(graph);
  SetHorizontalFusionLoopAxis(graph, axes);

  std::vector<LoopGroup> loop_groups;
  std::unordered_map<af::Node *, size_t> node_to_group;
  ASSERT_EQ(ScheduleUtils::BuildLoopGroups(graph, loop_groups, node_to_group), af::SUCCESS);

  // 组0（B轴）：两路reduce经共同输入load连通吸收进同一分组，data/load等-1节点随组扩散并入
  ASSERT_EQ(loop_groups.size(), 3UL);
  EXPECT_EQ(loop_groups[0].loop_axis, axes.axis_b);
  EXPECT_EQ(loop_groups[0].nodes.size(), 6UL);
  EXPECT_EQ(loop_groups[0].nodes[0], GetNodePtr(graph, "max1"));  // 首个reduce为种子
  const size_t reduce_group = node_to_group[GetNodePtr(graph, "max1")];
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "max2")], reduce_group);  // 水平融合：双reduce同组
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "abs0")], reduce_group);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "abs1")], reduce_group);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "load")], reduce_group);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "data")], reduce_group);

  // 组1/组2（A轴）：两路reduce后继种子不再合并，各自独立成组；两组同轴且相邻，
  // 排序中仍连续排列，不会被其他轴节点穿插
  EXPECT_EQ(loop_groups[1].loop_axis, axes.axis_a);
  EXPECT_EQ(loop_groups[1].nodes.size(), 3UL);
  EXPECT_EQ(loop_groups[2].loop_axis, axes.axis_a);
  EXPECT_EQ(loop_groups[2].nodes.size(), 3UL);
  const size_t post_group0 = node_to_group[GetNodePtr(graph, "relu0")];
  const size_t post_group1 = node_to_group[GetNodePtr(graph, "relu1")];
  EXPECT_NE(post_group0, post_group1);
  EXPECT_NE(post_group0, reduce_group);
  EXPECT_NE(post_group1, reduce_group);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "store0")], post_group0);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "store1")], post_group1);
}

TEST(LoopGroupTest, BuildLoopGroupsSameAxisDisconnectedSplitGroups) {
  auto graph = CreateSameAxisDisconnectedBranch("same_axis_disconnected");
  const auto axes = CreateLoopAxisIds(graph);
  SetNodeLoopAxis(graph, "abs0", axes.axis_a);
  SetNodeLoopAxis(graph, "max1", axes.axis_a);
  SetNodeLoopAxis(graph, "relu0", axes.axis_a);
  SetNodeLoopAxis(graph, "exp0", axes.axis_b);
  SetNodeLoopAxis(graph, "abs2", axes.axis_a);
  SetNodeLoopAxis(graph, "max2", axes.axis_a);

  std::vector<LoopGroup> loop_groups;
  std::unordered_map<af::Node *, size_t> node_to_group;
  ASSERT_EQ(ScheduleUtils::BuildLoopGroups(graph, loop_groups, node_to_group), af::SUCCESS);

  // 同轴但不连通的区域拆分为不同编号：组0和组2同为axis_a，组1为axis_b
  // （abs2/max2在exp0分支下游第2轮发现，与组0同轴但不连通，不并入组0）
  ASSERT_EQ(loop_groups.size(), 3UL);
  EXPECT_EQ(loop_groups[0].loop_axis, axes.axis_a);
  EXPECT_EQ(loop_groups[1].loop_axis, axes.axis_b);
  EXPECT_EQ(loop_groups[2].loop_axis, axes.axis_a);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "max1")], 0UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "relu0")], 0UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "exp0")], 1UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "abs2")], 2UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "max2")], 2UL);
}

TEST(LoopGroupTest, BuildLoopGroupsSameRoundSameAxisSeedsSplit) {
  auto graph = CreateSameRoundSameAxisSeeds("same_round_same_axis_seeds");
  const auto axes = CreateLoopAxisIds(graph);
  const int64_t axis_c = graph.CreateAxis("z_c", af::Symbol(2)).id;
  SetNodeLoopAxis(graph, "abs0", axes.axis_a);
  SetNodeLoopAxis(graph, "max1", axes.axis_a);
  SetNodeLoopAxis(graph, "exp0", axes.axis_b);
  SetNodeLoopAxis(graph, "abs1", axis_c);
  SetNodeLoopAxis(graph, "exp1", axes.axis_b);

  std::vector<LoopGroup> loop_groups;
  std::unordered_map<af::Node *, size_t> node_to_group;
  ASSERT_EQ(ScheduleUtils::BuildLoopGroups(graph, loop_groups, node_to_group), af::SUCCESS);

  // 组0的一轮扩散发现exp0/abs1/exp1三个种子：同轮同轴的exp0与exp1不再并入同一分组，
  // 各自独立成组（避免经其他组相连的同轴区域合并后在组级依赖上成环）
  ASSERT_EQ(loop_groups.size(), 4UL);
  const size_t exp0_group = node_to_group[GetNodePtr(graph, "exp0")];
  const size_t exp1_group = node_to_group[GetNodePtr(graph, "exp1")];
  EXPECT_NE(exp0_group, exp1_group);
  EXPECT_EQ(loop_groups[exp0_group].loop_axis, axes.axis_b);
  EXPECT_EQ(loop_groups[exp1_group].loop_axis, axes.axis_b);
  EXPECT_EQ(loop_groups[exp0_group].nodes.size(), 3UL);
  EXPECT_EQ(loop_groups[exp1_group].nodes.size(), 3UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "store0")], exp0_group);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "store2")], exp1_group);
  EXPECT_NE(node_to_group[GetNodePtr(graph, "abs1")], exp0_group);
  EXPECT_NE(node_to_group[GetNodePtr(graph, "abs1")], exp1_group);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "max1")], 0UL);
}

// reduce->brc->reduce链：brc所在组先于两侧reduce编组，其填充双向扩散同时发现reduceA/reduceB
// 两个同轴种子——修复前两种子同轮同key被错误并入同一分组（两reduce同组且组级成环，
// RenumberLoopGroupsByDependency返回false保序回退），修复后各自独立成组、组级无环
TEST(LoopGroupTest, BuildLoopGroupsReduceBrcReduceSplitWhenBrcGroupedFirst) {
  auto graph = CreateReduceBrcReduceChain("reduce_brc_reduce");
  const auto axes = CreateLoopAxisIds(graph);
  const int64_t axis_c = graph.CreateAxis("z_c", af::Symbol(2)).id;
  SetNodeLoopAxis(graph, "abs0", axes.axis_a);
  SetNodeLoopAxis(graph, "r0", axes.axis_a);
  SetNodeLoopAxis(graph, "p0", axes.axis_a);
  SetNodeLoopAxis(graph, "add0", axes.axis_a);
  SetNodeLoopAxis(graph, "reduceA", axes.axis_b);
  SetNodeLoopAxis(graph, "reduceB", axes.axis_b);
  SetNodeLoopAxis(graph, "brc", axis_c);

  std::vector<LoopGroup> loop_groups;
  std::unordered_map<af::Node *, size_t> node_to_group;
  ASSERT_EQ(ScheduleUtils::BuildLoopGroups(graph, loop_groups, node_to_group), af::SUCCESS);

  const size_t reduce_a_group = node_to_group[GetNodePtr(graph, "reduceA")];
  const size_t reduce_b_group = node_to_group[GetNodePtr(graph, "reduceB")];
  EXPECT_NE(reduce_a_group, reduce_b_group);
  EXPECT_EQ(loop_groups[reduce_a_group].loop_axis, axes.axis_b);
  EXPECT_EQ(loop_groups[reduce_b_group].loop_axis, axes.axis_b);
  const size_t brc_group = node_to_group[GetNodePtr(graph, "brc")];
  EXPECT_NE(brc_group, reduce_a_group);
  EXPECT_NE(brc_group, reduce_b_group);

  // 组级依赖为链式（reduceA组 -> brc组 -> reduceB组），无环，重编号成功而非保序回退
  EXPECT_TRUE(ScheduleUtils::RenumberLoopGroupsByDependency(graph, loop_groups, node_to_group));
}

TEST(LoopGroupTest, RenumberLoopGroupsDependencyAlignedKeepOrder) {
  auto graph = CreateHorizontalFusionTwoReduce("renumber_aligned");
  const auto axes = CreateLoopAxisIds(graph);
  SetHorizontalFusionLoopAxis(graph, axes);

  std::vector<LoopGroup> loop_groups;
  std::unordered_map<af::Node *, size_t> node_to_group;
  ASSERT_EQ(ScheduleUtils::BuildLoopGroups(graph, loop_groups, node_to_group), af::SUCCESS);
  ASSERT_EQ(loop_groups.size(), 3UL);

  // 发现序与依赖方向一致（组0=B生产链 -> 组1/组2=A后继），重编号为恒等映射
  EXPECT_TRUE(ScheduleUtils::RenumberLoopGroupsByDependency(graph, loop_groups, node_to_group));
  EXPECT_EQ(loop_groups[0].loop_axis, axes.axis_b);
  EXPECT_EQ(loop_groups[1].loop_axis, axes.axis_a);
  EXPECT_EQ(loop_groups[2].loop_axis, axes.axis_a);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "max1")], 0UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "relu0")], 1UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "relu1")], 2UL);
}

TEST(LoopGroupTest, RenumberLoopGroupsProducerGroupFirst) {
  auto graph = CreateHorizontalFusionTwoReduce("renumber_reversed_dep");
  const auto axes = CreateLoopAxisIds(graph);
  SetReversedDependencyLoopAxis(graph, axes);

  std::vector<LoopGroup> loop_groups;
  std::unordered_map<af::Node *, size_t> node_to_group;
  ASSERT_EQ(ScheduleUtils::BuildLoopGroups(graph, loop_groups, node_to_group), af::SUCCESS);

  // 发现序：组0=A(reduce链max1)，组1=B(生产链abs0/load/data/abs1)，组2=A(max2分支，异轮同轴拆分)
  ASSERT_EQ(loop_groups.size(), 3UL);
  ASSERT_EQ(node_to_group[GetNodePtr(graph, "max1")], 0UL);
  ASSERT_EQ(node_to_group[GetNodePtr(graph, "abs0")], 1UL);
  ASSERT_EQ(node_to_group[GetNodePtr(graph, "max2")], 2UL);

  // 组间依赖为1->0与1->2（生产组B发现序靠后），重编号后B组为0、A组按原相对序为1/2
  EXPECT_TRUE(ScheduleUtils::RenumberLoopGroupsByDependency(graph, loop_groups, node_to_group));
  EXPECT_EQ(loop_groups[0].loop_axis, axes.axis_b);
  EXPECT_EQ(loop_groups[1].loop_axis, axes.axis_a);
  EXPECT_EQ(loop_groups[2].loop_axis, axes.axis_a);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "abs0")], 0UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "load")], 0UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "max1")], 1UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "relu0")], 1UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "max2")], 2UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "relu1")], 2UL);
  // 组内成员仅随组重排，不丢失
  EXPECT_EQ(loop_groups[0].nodes.size(), 4UL);
  EXPECT_EQ(loop_groups[1].nodes.size(), 4UL);
  EXPECT_EQ(loop_groups[2].nodes.size(), 4UL);
}

TEST(LoopGroupTest, RenumberLoopGroupsCycleKeepOriginalOrder) {
  auto graph = CreateCrossGroupCycle("renumber_cycle");
  const auto axes = CreateLoopAxisIds(graph);
  SetNodeLoopAxis(graph, "abs0", axes.axis_a);
  SetNodeLoopAxis(graph, "add1", axes.axis_a);
  SetNodeLoopAxis(graph, "exp0", axes.axis_b);

  std::vector<LoopGroup> loop_groups;
  std::unordered_map<af::Node *, size_t> node_to_group;
  ASSERT_EQ(ScheduleUtils::BuildLoopGroups(graph, loop_groups, node_to_group), af::SUCCESS);

  // 发现序：组0=A(abs0/add1及其-1前驱后继)，组1=B(exp0)
  ASSERT_EQ(loop_groups.size(), 2UL);
  ASSERT_EQ(node_to_group[GetNodePtr(graph, "add1")], 0UL);
  ASSERT_EQ(node_to_group[GetNodePtr(graph, "exp0")], 1UL);
  EXPECT_EQ(loop_groups[0].nodes.size(), 6UL);
  EXPECT_EQ(loop_groups[1].nodes.size(), 1UL);

  // 组间双向数据边（abs0->exp0与exp0->add1）构成组级环：返回false且分组保持不变
  EXPECT_FALSE(ScheduleUtils::RenumberLoopGroupsByDependency(graph, loop_groups, node_to_group));
  EXPECT_EQ(loop_groups[0].loop_axis, axes.axis_a);
  EXPECT_EQ(loop_groups[1].loop_axis, axes.axis_b);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "add1")], 0UL);
  EXPECT_EQ(node_to_group[GetNodePtr(graph, "exp0")], 1UL);
  EXPECT_EQ(loop_groups[0].nodes.size(), 6UL);
  EXPECT_EQ(loop_groups[1].nodes.size(), 1UL);
}

TEST(LoopGroupTest, TopologicalSortingLoopGroupRuleApplied) {
  auto graph = CreateHorizontalFusionTwoReduce("loop_group_sort");
  const auto axes = CreateLoopAxisIds(graph);
  SetHorizontalFusionLoopAxis(graph, axes);
  // 前置条件：load多引用触发IsNeedFixTopo，双reduce有效且多轴触发IsNeedLoopGrouping
  ASSERT_TRUE(ScheduleUtils::IsNeedLoopGrouping(graph));

  ASSERT_EQ(ScheduleUtils::TopologicalSorting(graph, true), af::SUCCESS);

  // 组内保持依赖topo序
  EXPECT_TRUE(GetNodeId(graph, "load") < GetNodeId(graph, "abs0"));
  EXPECT_TRUE(GetNodeId(graph, "abs0") < GetNodeId(graph, "max1"));
  EXPECT_TRUE(GetNodeId(graph, "relu0") < GetNodeId(graph, "store0"));
  // 两路reduce同组且整体先于reduce后继组：同级for循环不互相穿插
  EXPECT_TRUE(GetNodeId(graph, "max1") < GetNodeId(graph, "relu0"));
  EXPECT_TRUE(GetNodeId(graph, "max2") < GetNodeId(graph, "relu0"));
  EXPECT_TRUE(GetNodeId(graph, "max2") < GetNodeId(graph, "relu1"));
}

TEST(LoopGroupTest, TopologicalSortingRenumberedProducerGroupFirst) {
  auto graph = CreateHorizontalFusionTwoReduce("loop_group_sort_renumber");
  const auto axes = CreateLoopAxisIds(graph);
  SetReversedDependencyLoopAxis(graph, axes);
  // 前置条件：load多引用触发IsNeedFixTopo，双reduce多轴触发IsNeedLoopGrouping
  ASSERT_TRUE(ScheduleUtils::IsNeedLoopGrouping(graph));

  ASSERT_EQ(ScheduleUtils::TopologicalSorting(graph, true), af::SUCCESS);

  // 生产组(B轴data/load/abs)重编号为组0整体在前：修复前comparator按发现序强排reduce链组在前，
  // abs->max组间反向边产生拓扑违例（生产者排在消费者之后）
  EXPECT_TRUE(GetNodeId(graph, "data") < GetNodeId(graph, "load"));
  EXPECT_TRUE(GetNodeId(graph, "load") < GetNodeId(graph, "abs0"));
  EXPECT_TRUE(GetNodeId(graph, "abs0") < GetNodeId(graph, "max1"));
  EXPECT_TRUE(GetNodeId(graph, "abs1") < GetNodeId(graph, "max2"));
  // 组间不穿插：B组节点整体先于A组reduce链与后继链
  EXPECT_TRUE(GetNodeId(graph, "abs0") < GetNodeId(graph, "relu0"));
  EXPECT_TRUE(GetNodeId(graph, "abs1") < GetNodeId(graph, "relu1"));
  EXPECT_TRUE(GetNodeId(graph, "max1") < GetNodeId(graph, "relu0"));
  EXPECT_TRUE(GetNodeId(graph, "max2") < GetNodeId(graph, "relu1"));
  // 同轴两个A组保持原相对序（max1链组先于max2链组）
  EXPECT_TRUE(GetNodeId(graph, "max1") < GetNodeId(graph, "max2"));
  EXPECT_TRUE(GetNodeId(graph, "store0") < GetNodeId(graph, "store1"));
}

TEST(LoopGroupTest, TopologicalSortingLoopGroupRuleAppliedWithoutMulConsumer) {
  auto graph = CreateIndependentTwoReduceChains("loop_group_sort_applied");
  const auto axes = CreateLoopAxisIds(graph);
  SetNodeLoopAxis(graph, "load0", axes.axis_b);
  SetNodeLoopAxis(graph, "abs0", axes.axis_b);
  SetNodeLoopAxis(graph, "max1", axes.axis_b);
  SetNodeLoopAxis(graph, "relu0", axes.axis_a);
  SetNodeLoopAxis(graph, "load1", axes.axis_b);
  SetNodeLoopAxis(graph, "abs1", axes.axis_b);
  SetNodeLoopAxis(graph, "max2", axes.axis_b);
  SetNodeLoopAxis(graph, "relu1", axes.axis_a);
  ASSERT_TRUE(ScheduleUtils::IsNeedLoopGrouping(graph));

  // 门控修复后 loop grouping 判定先于 IsNeedFixTopo 早退: 无多引用结构也走组排序;
  // 未与首reduce连通的独立链不入组(按topo序参与), 排序结果仍为合法拓扑序
  ASSERT_EQ(ScheduleUtils::TopologicalSorting(graph, true), af::SUCCESS);
  EXPECT_TRUE(GetNodeId(graph, "load0") < GetNodeId(graph, "abs0"));
  EXPECT_TRUE(GetNodeId(graph, "abs0") < GetNodeId(graph, "max1"));
  EXPECT_TRUE(GetNodeId(graph, "max1") < GetNodeId(graph, "relu0"));
  EXPECT_TRUE(GetNodeId(graph, "load1") < GetNodeId(graph, "abs1"));
  EXPECT_TRUE(GetNodeId(graph, "abs1") < GetNodeId(graph, "max2"));
  EXPECT_TRUE(GetNodeId(graph, "relu1") < GetNodeId(graph, "store1"));
}
}  // namespace
}  // namespace optimize
