/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "optimize/graph_pass/xor_sum_decompose_pass.h"
#include "optimize/schedule_utils.h"

namespace optimize {
namespace {
using af::ascir_op::Data;
using af::ascir_op::Load;
using af::ascir_op::Output;
using af::ascir_op::Store;
using af::ascir_op::Sum;
using af::ascir_op::Xor;
using af::ascir_op::XorSum;

// AscIR 的 IR index 连边依赖算子对象存活，动态造节点时需要在图生命周期内持有算子对象。
struct OwnedOps {
  std::vector<std::unique_ptr<Data>> datas;
  std::vector<std::unique_ptr<Load>> loads;
  std::vector<std::unique_ptr<XorSum>> xor_sums;
  std::vector<std::unique_ptr<Store>> stores;
  std::vector<std::unique_ptr<Output>> outputs;
};

struct XorSumGraph {
  af::AscGraph graph{"xor_sum_decompose"};
  OwnedOps ops;
  af::Expression rows;
  af::Expression columns;
  af::AscNodePtr load0;
  af::AscNodePtr load1;
  af::AscNodePtr xor_sum;
  af::AscNodePtr store;
};

void SetTensorAttr(af::AscOpOutput &tensor, const std::vector<af::AxisId> &axes,
                   const std::vector<af::Expression> &repeats, const std::vector<af::Expression> &strides,
                   ge::DataType dtype = ge::DT_INT16) {
  tensor.dtype = dtype;
  *tensor.axis = axes;
  *tensor.repeats = repeats;
  *tensor.strides = strides;
  *tensor.vectorized_axis = axes;
  *tensor.vectorized_strides = strides;
}

template <typename Op>
void SetComputeAttr(Op &op, const std::vector<af::AxisId> &axes, af::ComputeType compute_type) {
  op.attr.sched.axis = axes;
  op.attr.sched.loop_axis = axes.front();
  op.attr.api.compute_type = compute_type;
  op.attr.api.type = af::ApiType::kAPITypeCompute;
}

af::AscOpOutput AddDataLoad(af::AscGraph &graph, OwnedOps &ops, const std::string &data_name,
                            const std::string &load_name, int64_t index, const std::vector<af::AxisId> &axes,
                            const std::vector<af::Expression> &repeats, const std::vector<af::Expression> &strides) {
  auto data = std::make_unique<Data>(data_name.c_str(), graph);
  data->ir_attr.SetIndex(index);
  data->attr.api.type = af::ApiType::kAPITypeBuffer;
  data->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  SetTensorAttr(data->y, axes, repeats, strides);
  auto load = std::make_unique<Load>(load_name.c_str());
  load->x = data->y;
  SetComputeAttr(*load, axes, af::ComputeType::kComputeLoad);
  SetTensorAttr(load->y, axes, repeats, strides);
  const auto load_out = load->y;
  ops.datas.emplace_back(std::move(data));
  ops.loads.emplace_back(std::move(load));
  return load_out;
}

af::AscOpOutput AddXorSumNode(af::AscGraph &graph, OwnedOps &ops, const af::AscOpOutput &x1, const af::AscOpOutput &x2,
                              const std::vector<af::AxisId> &axes) {
  auto xor_sum = std::make_unique<XorSum>("xor_sum");
  xor_sum->x1 = x1;
  xor_sum->x2 = x2;
  SetComputeAttr(*xor_sum, axes, af::ComputeType::kComputeReduce);
  SetTensorAttr(xor_sum->y, axes, {af::sym::kSymbolOne, af::sym::kSymbolOne},
                {af::sym::kSymbolZero, af::sym::kSymbolZero});
  const auto xor_sum_out = xor_sum->y;
  ops.xor_sums.emplace_back(std::move(xor_sum));
  return xor_sum_out;
}

void AddStoreOutput(af::AscGraph &graph, OwnedOps &ops, const std::vector<af::AxisId> &axes,
                    const af::AscOpOutput &value, const std::vector<af::Expression> &repeats,
                    const std::vector<af::Expression> &strides) {
  auto store = std::make_unique<Store>("store");
  store->x = value;
  SetComputeAttr(*store, axes, af::ComputeType::kComputeStore);
  SetTensorAttr(store->y, axes, repeats, strides);
  auto output = std::make_unique<Output>("output");
  output->x = store->y;
  output->ir_attr.SetIndex(0);
  output->attr.api.type = af::ApiType::kAPITypeBuffer;
  output->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  SetTensorAttr(output->y, axes, repeats, strides);
  ops.stores.emplace_back(std::move(store));
  ops.outputs.emplace_back(std::move(output));
}

XorSumGraph BuildXorSumGraph() {
  XorSumGraph result;
  result.rows = result.graph.CreateSizeVar(16);
  result.columns = result.graph.CreateSizeVar(128);
  const auto row_axis = result.graph.CreateAxis("row", result.rows);
  const auto reduce_axis = result.graph.CreateAxis("reduce", result.columns);
  const std::vector<af::AxisId> axes{row_axis.id, reduce_axis.id};
  const std::vector<af::Expression> input_repeats{result.rows, result.columns};
  const std::vector<af::Expression> input_strides{result.columns, af::sym::kSymbolOne};

  const auto x1 = AddDataLoad(result.graph, result.ops, "data0", "load0", 0, axes, input_repeats, input_strides);
  const auto x2 = AddDataLoad(result.graph, result.ops, "data1", "load1", 1, axes, input_repeats, input_strides);
  const auto xor_sum_out = AddXorSumNode(result.graph, result.ops, x1, x2, axes);
  const auto reduce_repeats = std::vector<af::Expression>{af::sym::kSymbolOne, af::sym::kSymbolOne};
  const auto reduce_strides = std::vector<af::Expression>{af::sym::kSymbolZero, af::sym::kSymbolZero};
  AddStoreOutput(result.graph, result.ops, axes, xor_sum_out, reduce_repeats, reduce_strides);

  result.load0 = result.graph.FindNode("load0");
  result.load1 = result.graph.FindNode("load1");
  result.xor_sum = result.graph.FindNode("xor_sum");
  result.store = result.graph.FindNode("store");
  EXPECT_NE(result.load0, nullptr);
  EXPECT_NE(result.load1, nullptr);
  EXPECT_NE(result.xor_sum, nullptr);
  EXPECT_NE(result.store, nullptr);
  EXPECT_EQ(ScheduleUtils::TopologicalSorting(result.graph), af::SUCCESS);
  return result;
}

void ExpectOutputShape(const af::AscNodePtr &node, const af::Expression &repeat0, const af::Expression &repeat1,
                       const af::Expression &stride0, const af::Expression &stride1) {
  EXPECT_EQ(node->outputs[0].attr.dtype, ge::DT_INT16);
  ASSERT_EQ(node->outputs[0].attr.repeats.size(), 2UL);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(node->outputs[0].attr.repeats[0], repeat0), af::TriBool::kTrue);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(node->outputs[0].attr.repeats[1], repeat1), af::TriBool::kTrue);
  ASSERT_EQ(node->outputs[0].attr.strides.size(), 2UL);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(node->outputs[0].attr.strides[0], stride0), af::TriBool::kTrue);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(node->outputs[0].attr.strides[1], stride1), af::TriBool::kTrue);
}
}  // namespace

TEST(XorSumDecomposePassTest, DecomposesXorSumGraphStructure) {
  auto test_graph = BuildXorSumGraph();
  XorSumDecomposePass pass;
  ASSERT_EQ(pass.RunPass(test_graph.graph), af::SUCCESS);

  EXPECT_EQ(test_graph.graph.FindNode("xor_sum"), nullptr);
  auto xor_node = test_graph.graph.FindNode("xor_sum_Xor");
  auto sum_node = test_graph.graph.FindNode("xor_sum_Sum");
  ASSERT_NE(xor_node, nullptr);
  ASSERT_NE(sum_node, nullptr);
  ASSERT_EQ(xor_node->GetType(), Xor::Type);
  ASSERT_EQ(sum_node->GetType(), Sum::Type);

  // 两个输入保持顺序重连到 Xor；Xor -> Sum -> Store
  EXPECT_EQ(xor_node->GetInDataAnchor(0)->GetPeerOutAnchor(), test_graph.load0->GetOutDataAnchor(0));
  EXPECT_EQ(xor_node->GetInDataAnchor(1)->GetPeerOutAnchor(), test_graph.load1->GetOutDataAnchor(0));
  EXPECT_EQ(sum_node->GetInDataAnchor(0)->GetPeerOutAnchor(), xor_node->GetOutDataAnchor(0));
  EXPECT_EQ(test_graph.store->GetInDataAnchor(0)->GetPeerOutAnchor(), sum_node->GetOutDataAnchor(0));
}

TEST(XorSumDecomposePassTest, DecomposesXorSumNodeAttrs) {
  auto test_graph = BuildXorSumGraph();
  XorSumDecomposePass pass;
  ASSERT_EQ(pass.RunPass(test_graph.graph), af::SUCCESS);
  auto xor_node = test_graph.graph.FindNode("xor_sum_Xor");
  auto sum_node = test_graph.graph.FindNode("xor_sum_Sum");
  ASSERT_NE(xor_node, nullptr);
  ASSERT_NE(sum_node, nullptr);

  // 新建节点需要携带完整的 api 信息，避免 Xor 被误判为 buffer/搬运类节点
  EXPECT_EQ(xor_node->attr.api.compute_type, af::ComputeType::kComputeElewise);
  EXPECT_EQ(xor_node->attr.api.type, af::ApiType::kAPITypeCompute);
  EXPECT_EQ(xor_node->attr.api.unit, af::ComputeUnit::kUnitVector);
  EXPECT_EQ(sum_node->attr.api.compute_type, af::ComputeType::kComputeReduce);
  EXPECT_EQ(sum_node->attr.api.type, af::ApiType::kAPITypeCompute);
  EXPECT_EQ(sum_node->attr.api.unit, af::ComputeUnit::kUnitVector);

  // Xor 输出沿用输入形状 [rows, columns]；Sum 输出沿用 XorSum 输出 [1, 1]
  ExpectOutputShape(xor_node, test_graph.rows, test_graph.columns, test_graph.columns, af::sym::kSymbolOne);
  ExpectOutputShape(sum_node, af::sym::kSymbolOne, af::sym::kSymbolOne, af::sym::kSymbolZero, af::sym::kSymbolZero);
}

TEST(XorSumDecomposePassTest, SkipsGraphWithoutXorSum) {
  af::AscGraph graph("no_xor_sum");
  OwnedOps ops;
  const auto rows = graph.CreateSizeVar(16);
  const auto row_axis = graph.CreateAxis("row", rows);
  const std::vector<af::AxisId> axes{row_axis.id};
  const std::vector<af::Expression> repeats{rows};
  const std::vector<af::Expression> strides{af::sym::kSymbolOne};
  const auto value = AddDataLoad(graph, ops, "data", "load", 0, axes, repeats, strides);
  AddStoreOutput(graph, ops, axes, value, repeats, strides);
  ASSERT_EQ(ScheduleUtils::TopologicalSorting(graph), af::SUCCESS);
  ASSERT_NE(graph.FindNode("store"), nullptr);

  XorSumDecomposePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  EXPECT_NE(graph.FindNode("load"), nullptr);
  EXPECT_NE(graph.FindNode("store"), nullptr);
}

}  // namespace optimize
