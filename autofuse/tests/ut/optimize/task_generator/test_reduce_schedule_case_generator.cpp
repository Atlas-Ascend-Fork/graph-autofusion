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
#include "asc_graph_utils.h"
#include "ascgraph_info_complete.h"
#include "ascir_ops.h"
#include "common_utils.h"
#include "task_generator/schedule_case_generator.h"
#include "task_generator/reduce_schedule_case_generator.h"
#include "asc_graph_builder.h"
#include "common/platform_context.h"
#include <algorithm>

namespace schedule {
using namespace optimize;
using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using af::testing::AscGraphBuilder;
using af::testing::Sym;

class ReduceScheduleCaseGeneratorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
  }

  static std::string ExpressToStr(std::vector<af::Expression> exprs) {
    std::stringstream ss;
    for (auto &size_expr : exprs) {
      ss << std::string(size_expr.Str().get()) << ", ";
    }
    return ss.str();
  }

  static std::string RepeatsToStr(const af::AscGraph &graph, const char *node_name) {
    auto node = graph.FindNode(node_name);
    if (node == nullptr) {
      return "";
    }
    return ExpressToStr(node->outputs[0].attr.repeats);
  }

  static std::string StridesToStr(const af::AscGraph &graph, const char *node_name) {
    auto node = graph.FindNode(node_name);
    if (node == nullptr) {
      return "";
    }
    return ExpressToStr(node->outputs[0].attr.strides);
  }

  static std::string AxisToStr(af::AscGraph &graph, const char *node_name) {
    auto node = graph.FindNode(node_name);
    if (node == nullptr) {
      return "";
    }
    std::stringstream ss;
    for (auto axis_id : node->outputs[0].attr.axis) {
      ss << graph.FindAxis(axis_id)->name << ", ";
    }
    return ss.str();
  }
};

bool HasReduceTemplateType(const std::vector<ScheduleTask> &tasks, ReduceTemplateType reduce_type) {
  for (const auto &task : tasks) {
    if (task.reduce_type == reduce_type) {
      return true;
    }
  }
  return false;
}

class PlatformContextReset {
 public:
  ~PlatformContextReset() {
    ge::PlatformContext::GetInstance().Reset();
  }
};

// 统计公共任务(kCommon)各子图内指定名字的节点个数: 子图划分与子图内合并动作都作用在
// 公共任务上, RCore/AllLoad 任务由其派生, 不计入避免重复统计
size_t CountCommonTaskNodesByName(const std::vector<ScheduleTask> &tasks, const std::string &node_name) {
  size_t count = 0UL;
  for (const auto &task : tasks) {
    if (task.reduce_type != ReduceTemplateType::kCommon) {
      continue;
    }
    for (const auto &grouped_graph : task.grouped_graphs) {
      for (const auto &node : grouped_graph.GetAllNodes()) {
        if (node->GetName() == node_name) {
          ++count;
        }
      }
    }
  }
  return count;
}

// 在任务列表中按语义名查找任务, 未找到返回 nullptr
const ScheduleTask *FindTaskBySemanticName(const std::vector<ScheduleTask> &tasks, const std::string &semantic_name) {
  for (const auto &task : tasks) {
    if (task.semantic_name == semantic_name) {
      return &task;
    }
  }
  return nullptr;
}

// 在任务全部子图中按名字前缀收集节点
std::vector<af::AscNodePtr> FindTaskNodesByPrefix(const ScheduleTask &task, const std::string &prefix) {
  std::vector<af::AscNodePtr> nodes;
  for (const auto &grouped_graph : task.grouped_graphs) {
    for (const auto &node : grouped_graph.GetAllNodes()) {
      if (node->GetName().rfind(prefix, 0UL) == 0UL) {
        nodes.emplace_back(node);
      }
    }
  }
  return nodes;
}

// 在任务全部子图中按名字精确查找节点, 未找到返回 nullptr
af::AscNodePtr FindTaskNodeByName(const ScheduleTask &task, const std::string &name) {
  for (const auto &grouped_graph : task.grouped_graphs) {
    for (const auto &node : grouped_graph.GetAllNodes()) {
      if (node->GetName() == name) {
        return node;
      }
    }
  }
  return nullptr;
}

// 返回节点第 in_idx 个数据输入的源节点名, 无边时返回空串
std::string GetInputSourceName(const af::AscNodePtr &node, size_t in_idx) {
  const auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(in_idx));
  if (in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
    return "";
  }
  const auto owner = in_anchor->GetPeerOutAnchor()->GetOwnerNodeBarePtr();
  return owner == nullptr ? "" : owner->GetName();
}

struct ArgminFusionLayout {
  std::vector<af::AxisId> input_axes;
  std::vector<af::Expression> input_repeats;
  std::vector<af::Expression> input_strides;
  std::vector<af::AxisId> output_axes;
  std::vector<af::Expression> output_repeats;
  std::vector<af::Expression> output_strides;
};

ArgminFusionLayout CreateArgminFusionLayout(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  ArgminFusionLayout layout;
  layout.input_axes = {z0.id, z1.id};
  layout.input_repeats = {s0, s1};
  layout.input_strides = {s1, af::ops::One};
  layout.output_axes = {z0.id, z1.id};
  layout.output_repeats = {s0, af::ops::One};
  layout.output_strides = {af::ops::One, af::ops::Zero};
  return layout;
}

void SetFusionTensorAttr(af::AscOpOutput &tensor, const std::vector<af::AxisId> &axes,
                         const std::vector<af::Expression> &repeats, const std::vector<af::Expression> &strides,
                         ge::DataType dtype) {
  tensor.dtype = dtype;
  *tensor.axis = axes;
  *tensor.repeats = repeats;
  *tensor.strides = strides;
}

void AddFusionStoreOutput(const ArgminFusionLayout &layout, const af::AscOpOutput &src, const std::string &store_name,
                          const std::string &output_name, int64_t output_index) {
  Store store(store_name.c_str());
  store.attr.sched.axis = layout.input_axes;
  store.x = src;
  SetFusionTensorAttr(store.y, layout.output_axes, layout.output_repeats, layout.output_strides, ge::DT_INT64);
  Output output(output_name.c_str());
  output.x = store.y;
  output.y.dtype = ge::DT_INT64;
  output.ir_attr.SetIndex(output_index);
}

af::AscGraph BuildArgminWithValuePostFusionGraph() {
  af::AscGraph graph("argmin_with_value_post_fusion");
  const auto layout = CreateArgminFusionLayout(graph);

  Data data("data", graph);
  data.y.dtype = ge::DT_INT64;
  data.ir_attr.SetIndex(0);
  Load load("load");
  load.attr.sched.axis = layout.input_axes;
  load.x = data.y;
  SetFusionTensorAttr(load.y, layout.input_axes, layout.input_repeats, layout.input_strides, ge::DT_INT64);

  ArgminWithValue reduce("argminwithvalue");
  reduce.attr.sched.axis = layout.input_axes;
  reduce.attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduce.x = load.y;
  SetFusionTensorAttr(reduce.value, layout.output_axes, layout.output_repeats, layout.output_strides, ge::DT_INT64);
  SetFusionTensorAttr(reduce.index, layout.output_axes, layout.output_repeats, layout.output_strides, ge::DT_INT64);

  Data fallback_data("fallback_data", graph);
  fallback_data.y.dtype = ge::DT_INT64;
  fallback_data.ir_attr.SetIndex(1);
  Load fallback_load("fallback_load");
  fallback_load.attr.sched.axis = layout.input_axes;
  fallback_load.x = fallback_data.y;
  SetFusionTensorAttr(fallback_load.y, layout.output_axes, layout.output_repeats, layout.output_strides, ge::DT_INT64);

  Le le("le");
  le.attr.sched.axis = layout.input_axes;
  le.x1 = reduce.index;
  le.x2 = fallback_load.y;
  SetFusionTensorAttr(le.y, layout.output_axes, layout.output_repeats, layout.output_strides, ge::DT_BOOL);

  Where where("where1");
  where.attr.sched.axis = layout.input_axes;
  where.x1 = le.y;
  where.x2 = reduce.value;
  where.x3 = fallback_load.y;
  SetFusionTensorAttr(where.y, layout.output_axes, layout.output_repeats, layout.output_strides, ge::DT_INT64);

  AddFusionStoreOutput(layout, reduce.value, "value_store", "value_output", 0);
  AddFusionStoreOutput(layout, reduce.index, "index_store", "index_output", 1);
  AddFusionStoreOutput(layout, where.y, "where_store", "where_output", 2);
  return graph;
}

void ConstructFourAxisReduce(af::AscGraph &graph, bool tail_reduce, int32_t native_attr = -1) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto s2 = graph.CreateSizeVar(32);
  auto s3 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);
  std::vector<af::AxisId> axes = {z0.id, z1.id, z2.id, z3.id};

  Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.attr.sched.axis = axes;
  load.x = data.y;
  *load.y.axis = axes;
  load.y.dtype = ge::DT_FLOAT;
  *load.y.strides = {s1 * s2 * s3, s2 * s3, s3, af::ops::One};
  *load.y.repeats = {s0, s1, s2, s3};

  Sum sum("sum");
  if (native_attr >= 0) {
    EXPECT_EQ(sum.ir_attr.SetNative_layernorm_reduce(native_attr != 0), af::GRAPH_SUCCESS);
  }
  sum.attr.sched.axis = axes;
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.x = load.y;
  *sum.y.axis = axes;
  sum.y.dtype = ge::DT_FLOAT;
  if (tail_reduce) {
    *sum.y.repeats = {s0, s1, s2, af::ops::One};
    *sum.y.strides = {s1 * s2, s2, af::ops::One, af::ops::Zero};
  } else {
    *sum.y.repeats = {s0, s1, s2, s3};
    *sum.y.strides = {s1 * s2 * s3, s2 * s3, s3, af::ops::One};
  }

  Store store_op("store");
  store_op.attr.sched.axis = axes;
  store_op.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op.x = sum.y;
  *store_op.y.axis = *sum.y.axis;
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = *sum.y.strides;
  *store_op.y.repeats = *sum.y.repeats;

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

void ConstructEmptyRepeatReduce(af::AscGraph &graph) {
  Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.x = data.y;
  load.y.dtype = ge::DT_FLOAT;

  Sum sum("sum");
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.x = load.y;
  sum.y.dtype = ge::DT_FLOAT;

  Store store_op("store");
  store_op.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op.x = sum.y;
  store_op.y.dtype = ge::DT_FLOAT;

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

void ConstructFourAxisSoftmax(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto s2 = graph.CreateSizeVar(32);
  auto s3 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);
  std::vector<af::AxisId> axes = {z0.id, z1.id, z2.id, z3.id};

  Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.attr.sched.axis = axes;
  load.x = data.y;
  *load.y.axis = axes;
  load.y.dtype = ge::DT_FLOAT;
  *load.y.strides = {s1 * s2 * s3, s2 * s3, s3, af::ops::One};
  *load.y.repeats = {s0, s1, s2, s3};

  Softmax softmax("softmax");
  softmax.attr.sched.axis = axes;
  softmax.attr.api.compute_type = af::ComputeType::kComputeReduce;
  softmax.x = load.y;
  *softmax.y.axis = axes;
  softmax.y.dtype = ge::DT_FLOAT;
  *softmax.y.repeats = {s0, s1, s2, s3};
  *softmax.y.strides = {s1 * s2 * s3, s2 * s3, s3, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = axes;
  store_op.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op.x = softmax.y;
  *store_op.y.axis = *softmax.y.axis;
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.strides = *softmax.y.strides;
  *store_op.y.repeats = *softmax.y.repeats;

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

void ConstructNormStruct3Elewise(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s0);

  Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.attr.sched.axis = {z0.id, z1.id};
  load.x = data.y;
  *load.y.axis = {z0.id, z1.id};
  load.y.dtype = ge::DT_FLOAT;
  *load.y.strides = {s1, af::ops::One};
  *load.y.repeats = {s0, s1};

  Sum sum("sum");
  sum.attr.sched.axis = {z0.id, z1.id};
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.x = load.y;
  *sum.y.axis = {z0.id, z1.id};
  sum.y.dtype = ge::DT_FLOAT;
  *sum.y.repeats = {af::ops::One, af::ops::One};
  *sum.y.strides = {af::ops::Zero, af::ops::Zero};

  Abs abs("abs");
  abs.x = sum.y;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;
  *abs.y.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.strides = {af::ops::Zero, af::ops::Zero};
  *abs.y.repeats = {af::ops::One, af::ops::One};

  Exp exp("exp");
  exp.x = abs.y;
  exp.attr.sched.axis = {z0.id, z1.id};
  exp.attr.api.compute_type = af::ComputeType::kComputeElewise;
  *exp.y.axis = {z0.id, z1.id};
  exp.y.dtype = ge::DT_FLOAT;
  *exp.y.strides = {af::ops::Zero, af::ops::Zero};
  *exp.y.repeats = {af::ops::One, af::ops::One};

  af::ascir_op::Relu b0_relu("b0_relu");
  b0_relu.x = exp.y;
  b0_relu.attr.sched.axis = {z0.id, z1.id};
  b0_relu.attr.api.compute_type = af::ComputeType::kComputeElewise;
  b0_relu.y.dtype = ge::DT_FLOAT;
  *b0_relu.y.axis = {z0.id, z1.id};
  *b0_relu.y.repeats = {af::ops::One, af::ops::One};
  *b0_relu.y.strides = {af::ops::Zero, af::ops::Zero};

  Store store_op1("store1");
  store_op1.attr.sched.axis = {z0.id, z1.id};
  store_op1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op1.x = b0_relu.y;
  *store_op1.y.axis = {z0.id, z1.id};
  store_op1.y.dtype = ge::DT_FLOAT;
  *store_op1.y.strides = {af::ops::Zero, af::ops::Zero};
  *store_op1.y.repeats = {af::ops::One, af::ops::One};

  Output output_op("output");
  output_op.x = store_op1.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

void ConstructNormStruct1Elewise(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s0);

  Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.attr.sched.axis = {z0.id, z1.id};
  load.x = data.y;
  *load.y.axis = {z0.id, z1.id};
  load.y.dtype = ge::DT_FLOAT;
  *load.y.strides = {s1, af::ops::One};
  *load.y.repeats = {s0, s1};

  Sum sum("sum");
  sum.attr.sched.axis = {z0.id, z1.id};
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.x = load.y;
  *sum.y.axis = {z0.id, z1.id};
  sum.y.dtype = ge::DT_FLOAT;
  *sum.y.repeats = {af::ops::One, af::ops::One};
  *sum.y.strides = {af::ops::Zero, af::ops::Zero};

  Abs abs("abs");
  abs.x = sum.y;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;
  *abs.y.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.strides = {af::ops::Zero, af::ops::Zero};
  *abs.y.repeats = {af::ops::One, af::ops::One};

  Store store_op1("store1");
  store_op1.attr.sched.axis = {z0.id, z1.id};
  store_op1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op1.x = abs.y;
  *store_op1.y.axis = {z0.id, z1.id};
  store_op1.y.dtype = ge::DT_FLOAT;
  *store_op1.y.strides = {af::ops::Zero, af::ops::Zero};
  *store_op1.y.repeats = {af::ops::One, af::ops::One};

  Output output_op("output");
  output_op.x = store_op1.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

void ConstructNormStructMultiplyCitations(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s0);

  Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.attr.sched.axis = {z0.id, z1.id};
  load.x = data.y;
  *load.y.axis = {z0.id, z1.id};
  load.y.dtype = ge::DT_FLOAT;
  *load.y.strides = {s1, af::ops::One};
  *load.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = ge::DT_FLOAT;
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.x = data.y;
  *load1.y.axis = {z0.id, z1.id};
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.strides = {s1, af::ops::One};
  *load1.y.repeats = {s0, s1};

  Sum sum("sum");
  sum.attr.sched.axis = {z0.id, z1.id};
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.x = load.y;
  *sum.y.axis = {z0.id, z1.id};
  sum.y.dtype = ge::DT_FLOAT;
  *sum.y.repeats = {af::ops::One, af::ops::One};
  *sum.y.strides = {af::ops::Zero, af::ops::Zero};

  Add add("add");
  add.x1 = sum.y;
  add.x2 = load1.y;
  add.attr.sched.axis = {z0.id, z1.id};
  add.attr.api.compute_type = af::ComputeType::kComputeElewise;
  *add.y.axis = {z0.id, z1.id};
  add.y.dtype = ge::DT_FLOAT;
  *add.y.strides = {s1, One};
  *add.y.repeats = {s0, s1};

  Store store_op1("store1");
  store_op1.attr.sched.axis = {z0.id, z1.id};
  store_op1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op1.x = add.y;
  *store_op1.y.axis = {z0.id, z1.id};
  store_op1.y.dtype = ge::DT_FLOAT;
  *store_op1.y.strides = {s1, One};
  *store_op1.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op1.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

void ConstructNormStruct4Elewise(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s0);

  Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.attr.sched.axis = {z0.id, z1.id};
  load.x = data.y;
  *load.y.axis = {z0.id, z1.id};
  load.y.dtype = ge::DT_FLOAT;
  *load.y.strides = {s1, af::ops::One};
  *load.y.repeats = {s0, s1};

  Sum sum("sum");
  sum.attr.sched.axis = {z0.id, z1.id};
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.x = load.y;
  *sum.y.axis = {z0.id, z1.id};
  sum.y.dtype = ge::DT_FLOAT;
  *sum.y.repeats = {af::ops::One, af::ops::One};
  *sum.y.strides = {af::ops::Zero, af::ops::Zero};

  Abs abs("abs");
  abs.x = sum.y;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;
  *abs.y.axis = {z0.id, z1.id};
  abs.y.dtype = ge::DT_FLOAT;
  *abs.y.strides = {af::ops::Zero, af::ops::Zero};
  *abs.y.repeats = {af::ops::One, af::ops::One};

  Tanh tanh("tanh");
  tanh.x = abs.y;
  tanh.attr.sched.axis = {z0.id, z1.id};
  tanh.attr.api.compute_type = af::ComputeType::kComputeElewise;
  *tanh.y.axis = {z0.id, z1.id};
  tanh.y.dtype = ge::DT_FLOAT;
  *tanh.y.strides = {af::ops::Zero, af::ops::Zero};
  *tanh.y.repeats = {af::ops::One, af::ops::One};

  Exp exp("exp");
  exp.x = tanh.y;
  exp.attr.sched.axis = {z0.id, z1.id};
  exp.attr.api.compute_type = af::ComputeType::kComputeElewise;
  *exp.y.axis = {z0.id, z1.id};
  exp.y.dtype = ge::DT_FLOAT;
  *exp.y.strides = {af::ops::Zero, af::ops::Zero};
  *exp.y.repeats = {af::ops::One, af::ops::One};

  af::ascir_op::Relu b0_relu("b0_relu");
  b0_relu.x = exp.y;
  b0_relu.attr.sched.axis = {z0.id, z1.id};
  b0_relu.attr.api.compute_type = af::ComputeType::kComputeElewise;
  b0_relu.y.dtype = ge::DT_FLOAT;
  *b0_relu.y.axis = {z0.id, z1.id};
  *b0_relu.y.repeats = {af::ops::One, af::ops::One};
  *b0_relu.y.strides = {af::ops::Zero, af::ops::Zero};

  Store store_op1("store1");
  store_op1.attr.sched.axis = {z0.id, z1.id};
  store_op1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store_op1.x = b0_relu.y;
  *store_op1.y.axis = {z0.id, z1.id};
  store_op1.y.dtype = ge::DT_FLOAT;
  *store_op1.y.strides = {af::ops::Zero, af::ops::Zero};
  *store_op1.y.repeats = {af::ops::One, af::ops::One};

  Output output_op("output");
  output_op.x = store_op1.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Three_Elewise_Store) {
  af::AscGraph graph("reduce_Three_elewise_store");
  ConstructNormStruct3Elewise(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  // Sum 对 z0/z1 两轴全归约属多 R 轴, 但单 reduce 非 norm 图放行进入 R-core 模板, 由
  // AppendReduceFirstStageGroup 一致性判定后打包或回退, Common/RCore/AllLoad 三任务齐全
  ASSERT_EQ(tasks.size(), 3UL);
  ASSERT_EQ(tasks[0].grouped_graphs.size(), 1UL);
  ASSERT_EQ(tasks[1].grouped_graphs.size(), 2UL);
  ASSERT_EQ(tasks[2].grouped_graphs.size(), 1UL);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_One_Elewise_Store) {
  af::AscGraph graph("reduce_one_elewise_store");
  ConstructNormStruct1Elewise(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  generator.GeneratorTask(graph, tasks, options);
  // 同 TestReduce_Three_Elewise_Store: 单 reduce 多 R 轴放行, Common/RCore/AllLoad 三任务齐全
  ASSERT_EQ(tasks.size(), 3UL);
  ASSERT_EQ(tasks[0].grouped_graphs.size(), 1UL);
  ASSERT_EQ(tasks[1].grouped_graphs.size(), 2UL);
  ASSERT_EQ(tasks[2].grouped_graphs.size(), 1UL);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Four_Elewise_Store) {
  af::AscGraph graph("reduce_four_elewise_store");
  ConstructNormStruct4Elewise(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  generator.GeneratorTask(graph, tasks, options);
  // 同 TestReduce_Three_Elewise_Store: 单 reduce 多 R 轴放行, Common/RCore/AllLoad 三任务齐全
  ASSERT_EQ(tasks.size(), 3UL);
  ASSERT_EQ(tasks[0].grouped_graphs.size(), 2UL);
  ASSERT_EQ(tasks[1].grouped_graphs.size(), 3UL);
  ASSERT_EQ(tasks[2].grouped_graphs.size(), 1UL);
}

std::vector<std::string> GetSortedInputNodeNames(const af::AscNodePtr &node) {
  std::vector<std::string> input_names;
  for (const auto &in_node : node->GetInDataNodes()) {
    input_names.emplace_back(in_node->GetName());
  }
  std::sort(input_names.begin(), input_names.end());
  return input_names;
}

af::AscNodePtr FindCommonTaskNode(const std::vector<ScheduleTask> &tasks, const char *node_name) {
  for (const auto &task : tasks) {
    if (task.reduce_type != ReduceTemplateType::kCommon) {
      continue;
    }
    for (const auto &grouped_graph : task.grouped_graphs) {
      const auto node = grouped_graph.FindNode(node_name);
      if (node != nullptr) {
        return node;
      }
    }
  }
  return nullptr;
}

void ExpectNodeInputs(const std::vector<ScheduleTask> &tasks, const char *node_name,
                      const std::vector<std::string> &expected_inputs) {
  const auto node = FindCommonTaskNode(tasks, node_name);
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(GetSortedInputNodeNames(node), expected_inputs);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NormLoop_AllInputsAfterReduceSkipsPartition) {
  auto graph = AscGraphBuilder("reduce_norm_loop_all_inputs_after_reduce")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data0", 0)
                   .Load("load0", "data0")
                   .Max("max0", "load0", {1})
                   .Abs("abs0", "max0")
                   .Lt("lt0", "abs0", "abs0")
                   .Where("where0", "lt0", "abs0", "max0")
                   .Store("store0", "where0")
                   .Output("output0", "store0", 0)
                   .Build();
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kRCore));
  ExpectNodeInputs(tasks, "where0", {"abs0", "lt0", "max0"});
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NormLoop_InputBeforeReduceKeepsPartition) {
  auto graph = AscGraphBuilder("reduce_norm_loop_input_before_reduce")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data0", 0)
                   .Load("load0", "data0")
                   .Load("load1", "data0")
                   .Sum("sum0", "load0", {1})
                   .Add("add0", "load1", "sum0")
                   .Store("store0", "add0")
                   .Output("output0", "store0", 0)
                   .Build();
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_load1"), 1UL);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_AllLoadTailReduceFourAxis) {
  af::AscGraph graph("reduce_all_load_tail_reduce_four_axis");
  ConstructFourAxisReduce(graph, true);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

void ExpectGeneralReduceFallback(af::AscGraph &graph) {
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_GT(tasks.size(), 1UL);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NativeLayerNormFullTailKeepsCommonFallback) {
  af::AscGraph graph("native_layernorm_full_tail_common_fallback");
  ConstructFourAxisReduce(graph, true, 1);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NativeLayerNormMissingOrFalseFallsBack) {
  for (int32_t native_attr : {-1, 0}) {
    SCOPED_TRACE(native_attr);
    af::AscGraph graph("native_layernorm_missing_or_false_fallback");
    ConstructFourAxisReduce(graph, true, native_attr);
    ExpectGeneralReduceFallback(graph);
  }
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NativeLayerNormNonContiguousTailFallsBack) {
  af::AscGraph graph("native_layernorm_non_contiguous_tail_fallback");
  ConstructFourAxisReduce(graph, true, 1);
  auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);
  load->outputs[0].attr.strides.back() = af::Symbol(2);
  ExpectGeneralReduceFallback(graph);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NativeLayerNormNonZeroOutputTailStrideFallsBack) {
  af::AscGraph graph("native_layernorm_non_zero_output_tail_stride_fallback");
  ConstructFourAxisReduce(graph, true, 1);
  auto sum = graph.FindNode("sum");
  ASSERT_NE(sum, nullptr);
  sum->outputs[0].attr.strides.back() = af::ops::One;
  ExpectGeneralReduceFallback(graph);
}

ascir::ScheduledResult MakeReduceTemplateResult(const af::AscGraph &graph, bool is_all_load) {
  ascir::ScheduledResult result;
  result.is_reduce_mem_reuse = is_all_load;
  ascir::ScheduleGroup group;
  group.impl_graphs.emplace_back(graph.GetName().c_str());
  EXPECT_TRUE(group.impl_graphs.back().CopyFrom(graph));
  result.schedule_groups.emplace_back(std::move(group));
  return result;
}

void AppendReduceTemplates(ascir::FusedScheduledResult &fused, const af::AscGraph &graph, size_t common_count,
                           size_t all_load_count) {
  std::vector<ascir::ScheduledResult> results;
  for (size_t i = 0U; i < common_count; ++i) {
    results.emplace_back(MakeReduceTemplateResult(graph, false));
  }
  for (size_t i = 0U; i < all_load_count; ++i) {
    results.emplace_back(MakeReduceTemplateResult(graph, true));
  }
  fused.node_idx_to_scheduled_results.emplace_back(std::move(results));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestPreferAllLoadForOrderedLayerNorm_DropsOtherTemplatesWhenAllLoadSurvives) {
  af::AscGraph graph("native_layernorm_prefer_all_load");
  ConstructFourAxisReduce(graph, true, 1);
  ascir::FusedScheduledResult fused;
  AppendReduceTemplates(fused, graph, 2U, 1U);
  ASSERT_EQ(ReducePartitionCaseGenerator::PreferAllLoadForOrderedLayerNorm(fused), af::SUCCESS);
  const auto &kept = fused.node_idx_to_scheduled_results[0];
  ASSERT_EQ(kept.size(), 1UL);
  EXPECT_TRUE(kept[0].is_reduce_mem_reuse);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestPreferAllLoadForOrderedLayerNorm_KeepsFallbackWithoutAllLoad) {
  af::AscGraph graph("native_layernorm_without_all_load");
  ConstructFourAxisReduce(graph, true, 1);
  ascir::FusedScheduledResult fused;
  AppendReduceTemplates(fused, graph, 2U, 0U);
  ASSERT_EQ(ReducePartitionCaseGenerator::PreferAllLoadForOrderedLayerNorm(fused), af::SUCCESS);
  const auto &kept = fused.node_idx_to_scheduled_results[0];
  ASSERT_EQ(kept.size(), 2UL);
  EXPECT_FALSE(kept[0].is_reduce_mem_reuse);
  EXPECT_FALSE(kept[1].is_reduce_mem_reuse);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestPreferAllLoadForOrderedLayerNorm_IgnoresGraphsWithoutNativeLayerNorm) {
  af::AscGraph plain_graph("plain_reduce_prefer_all_load");
  ConstructFourAxisReduce(plain_graph, true);
  af::AscGraph graph("native_layernorm_prefer_all_load_second_node");
  ConstructFourAxisReduce(graph, true, 1);
  ascir::FusedScheduledResult fused;
  AppendReduceTemplates(fused, plain_graph, 1U, 1U);
  AppendReduceTemplates(fused, graph, 1U, 1U);
  ASSERT_EQ(ReducePartitionCaseGenerator::PreferAllLoadForOrderedLayerNorm(fused), af::SUCCESS);
  EXPECT_EQ(fused.node_idx_to_scheduled_results[0].size(), 2UL);
  ASSERT_EQ(fused.node_idx_to_scheduled_results[1].size(), 1UL);
  EXPECT_TRUE(fused.node_idx_to_scheduled_results[1][0].is_reduce_mem_reuse);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_AllLoadForFourAxisNonTailReduce) {
  af::AscGraph graph("reduce_no_all_load_for_four_axis_non_tail_reduce");
  ConstructFourAxisReduce(graph, false);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NoAllLoadForEmptyRepeats) {
  af::AscGraph graph("reduce_no_all_load_for_empty_repeats");
  ConstructEmptyRepeatReduce(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_FALSE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_SkipRCoreForFullyParallelAny) {
  PlatformContextReset platform_reset;
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.aiv_num = 48;
  platform_info.ub_size = 245760;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  auto graph = AscGraphBuilder("reduce_skip_rcore_for_fully_parallel_any")
                   .Loops({Sym(48), Sym(64)})
                   .Data("data", 0, ge::DT_UINT8)
                   .Load("load", "data")
                   .Reduce<af::ascir_op::Any>("any", "load", {1})
                   .Store("store", "any")
                   .Output("output", "store", 0, ge::DT_UINT8)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));
  EXPECT_FALSE(HasReduceTemplateType(tasks, ReduceTemplateType::kRCore));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_KeepsRCoreWhenAnyOutputIsSmall) {
  PlatformContextReset platform_reset;
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.aiv_num = 48;
  platform_info.ub_size = 245760;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  auto graph = AscGraphBuilder("reduce_keeps_rcore_when_any_output_is_small")
                   .Loops({Sym(16), Sym(64)})
                   .Data("data", 0, ge::DT_UINT8)
                   .Load("load", "data")
                   .Reduce<af::ascir_op::Any>("any", "load", {1})
                   .Store("store", "any")
                   .Output("output", "store", 0, ge::DT_UINT8)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kRCore));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_KeepsRCoreWhenAnyIsDynamic) {
  PlatformContextReset platform_reset;
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.aiv_num = 48;
  platform_info.ub_size = 245760;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  auto output_size = Sym("output_size");
  auto graph = AscGraphBuilder("reduce_keeps_rcore_when_any_is_dynamic")
                   .Loops({output_size, Sym(64)})
                   .Data("data", 0, ge::DT_UINT8)
                   .Load("load", "data")
                   .Reduce<af::ascir_op::Any>("any", "load", {1})
                   .Store("store", "any")
                   .Output("output", "store", 0, ge::DT_UINT8)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kRCore));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_KeepsRCoreForInt64Any) {
  PlatformContextReset platform_reset;
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.aiv_num = 48;
  platform_info.ub_size = 245760;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  auto graph = AscGraphBuilder("reduce_keeps_rcore_for_int64_any")
                   .Loops({Sym(48), Sym(64)})
                   .Data("data", 0, ge::DT_INT64)
                   .Load("load", "data")
                   .Reduce<af::ascir_op::Any>("any", "load", {1})
                   .Store("store", "any")
                   .Output("output", "store", 0, ge::DT_INT64)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kRCore));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_KeepsRCoreWhenPlatformInfoIsUnavailable) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();

  auto graph = AscGraphBuilder("reduce_keeps_rcore_when_platform_info_unavailable")
                   .Loops({Sym(48), Sym(64)})
                   .Data("data", 0, ge::DT_UINT8)
                   .Load("load", "data")
                   .Reduce<af::ascir_op::Any>("any", "load", {1})
                   .Store("store", "any")
                   .Output("output", "store", 0, ge::DT_UINT8)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kRCore));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_AllLoadForSoftmaxWithUnchangedTailRepeat) {
  af::AscGraph graph("reduce_all_load_for_softmax_with_unchanged_tail_repeat");
  ConstructFourAxisSoftmax(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Multi_Cita_Store) {
  af::AscGraph graph("reduce_multi_citation_store");
  ConstructNormStructMultiplyCitations(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  generator.GeneratorTask(graph, tasks, options);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Multi_Cita_Multi_Out_NoDependencyCycle) {
  // 双 source 多输出交叉链：shared0/shared1 各自的 citation group 共享 sum0（经 merge0 汇聚），
  // 触发并查集合并；sum0 为最小 id 的 anchor。非 anchor citation（branch01→sum2、branch11→sum1）
  // 被切分，且断边后 source 与 citation 不再连通，满足 CheckDuplicateWorkspaceNodes 对
  // workspace 读写端必须分属不同子图的约束（PR !1914 引入）。
  auto graph = AscGraphBuilder("reduce_multi_citation_multi_out")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data0", 0)
                   .Load("load0", "data0")
                   .Data("data1", 1)
                   .Load("load1", "data1")
                   .Abs("shared0", "load0")
                   .Relu("branch00", "shared0")
                   .Op<af::ascir_op::Tanh>("branch01", {"shared0"})
                   .Abs("shared1", "load1")
                   .Relu("branch10", "shared1")
                   .Op<af::ascir_op::Tanh>("branch11", {"shared1"})
                   .Add("merge0", "branch00", "branch10")
                   .Sum("sum0", "merge0", {0, 1})
                   .Sum("sum1", "branch11", {0, 1})
                   .Sum("sum2", "branch01", {0, 1})
                   .Store("store0", "sum0")
                   .Output("output0", "store0", 0)
                   .Store("store1", "sum1")
                   .Output("output1", "store1", 1)
                   .Store("store2", "sum2")
                   .Output("output2", "store2", 2)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;

  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));

  size_t shared0_workspace_count = 0UL;
  size_t shared1_workspace_count = 0UL;
  // RCore 任务由 kCommon 任务派生并复制其子图, workspace 节点会随拷贝重复出现,
  // 故仅在 kCommon 任务内计数
  for (const auto &task : tasks) {
    if (task.reduce_type != ReduceTemplateType::kCommon) {
      continue;
    }
    for (const auto &grouped_graph : task.grouped_graphs) {
      for (const auto &node : grouped_graph.GetAllNodes()) {
        if (!af::ops::IsOps<af::ascir_op::Workspace>(node)) {
          continue;
        }
        if (node->GetName().find("shared0_to_branch") != std::string::npos) {
          ++shared0_workspace_count;
        }
        if (node->GetName().find("shared1_to_branch") != std::string::npos) {
          ++shared1_workspace_count;
        }
      }
    }
  }
  // Both citation groups share sum0 and must be merged; sum0 is the lowest-id anchor.
  // Each non-anchor source/reduce pair is partitioned once, producing one workspace pair.
  EXPECT_EQ(shared0_workspace_count, 2UL);
  EXPECT_EQ(shared1_workspace_count, 2UL);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Multi_Cita_SameReduce_NoDuplicatePartition) {
  auto graph = AscGraphBuilder("reduce_multi_citation_same_reduce")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data", 0)
                   .Load("load", "data")
                   .Abs("shared", "load")
                   .Relu("branch0", "shared")
                   .Op<af::ascir_op::Tanh>("branch1", {"shared"})
                   .Add("merge", "branch0", "branch1")
                   .Sum("sum0", "merge", {0, 1})
                   .Relu("branch2", "shared")
                   .Sum("sum1", "branch2", {0, 1})
                   .Store("store0", "sum0")
                   .Output("output0", "store0", 0)
                   .Store("store1", "sum1")
                   .Output("output1", "store1", 1)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;

  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  size_t shared_workspace_count = 0UL;
  // RCore 任务由 kCommon 任务派生并复制其子图, workspace 节点会随拷贝重复出现,
  // 故仅在 kCommon 任务内计数
  for (const auto &task : tasks) {
    if (task.reduce_type != ReduceTemplateType::kCommon) {
      continue;
    }
    for (const auto &grouped_graph : task.grouped_graphs) {
      for (const auto &node : grouped_graph.GetAllNodes()) {
        if (af::ops::IsOps<af::ascir_op::Workspace>(node) &&
            node->GetName().find("shared_to_branch") != std::string::npos) {
          ++shared_workspace_count;
        }
      }
    }
  }
  // One partition creates a workspace pair; duplicate citation partitioning would create two pairs.
  EXPECT_EQ(shared_workspace_count, 2UL);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Multi_Cita_Data_Source) {
  // 单 Data 多引用：data 同时被 load0/load1 引用，两路分别到达 sum0/sum1 两个不同 reduce，
  // 非锚点 citation（load1→sum1）触发对 Data 源的切分。Data 是 GM 输入占位符（kAPITypeBuffer），
  // 不能走通用路径物化（Data 直连 Store 会生成非法的 DataCopyPadExtend(GlobalTensor, ...)），
  // 应复制 copy_from_ Data 并重定向 citation 边，两个子图各自重读同一 GM 输入。
  auto graph = AscGraphBuilder("reduce_multi_citation_data_source")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data", 0)
                   .Load("load0", "data")
                   .Load("load1", "data")
                   .Sum("sum0", "load0", {0, 1})
                   .Sum("sum1", "load1", {0, 1})
                   .Store("store0", "sum0")
                   .Output("output0", "store0", 0)
                   .Store("store1", "sum1")
                   .Output("output1", "store1", 1)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;

  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  bool has_copy_from_data = false;
  bool has_data_to_store = false;
  bool load1_redirected = false;
  for (const auto &task : tasks) {
    for (const auto &grouped_graph : task.grouped_graphs) {
      for (const auto &node : grouped_graph.GetAllNodes()) {
        if (af::ops::IsOps<af::ascir_op::Data>(node) && node->GetName() == "copy_from_data") {
          has_copy_from_data = true;
        }
        if (af::ops::IsOps<af::ascir_op::Store>(node)) {
          for (const auto &in_node : node->GetInDataNodes()) {
            has_data_to_store = has_data_to_store || af::ops::IsOps<af::ascir_op::Data>(in_node);
          }
        }
      }
      auto load1_node = grouped_graph.FindNode("load1");
      if (load1_node != nullptr && load1_node->GetInDataNodesSize() == 1UL &&
          std::string(load1_node->GetInDataNodes().at(0UL)->GetName()) == "copy_from_data") {
        load1_redirected = true;
      }
    }
  }
  EXPECT_TRUE(has_copy_from_data);
  EXPECT_FALSE(has_data_to_store);
  EXPECT_TRUE(load1_redirected);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_MultiReduceGroupSkipsRCore) {
  // 双 reduce 经直连链落入同一连通分量: 中间的 workspace 为 buffer 类节点
  // (IsNotPartitionReduce 的遍历在 buffer 类节点处截断, 两个 reduce 均不触发 reduce 后
  // 融合切分), 图内也无多输出节点可供多引用切分。该分量不满足 R-core 模板"每分量至多
  // 一个 reduce"的结构前提, 应跳过 R-core 模板生成而非报错, 图由 Common/AllLoad 模板兜底。
  auto graph = AscGraphBuilder("reduce_multi_reduce_group_skip_r_core")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data", 0)
                   .Load("load", "data")
                   .Sum("sum0", "load", {1})
                   .Workspace("ws", "sum0")
                   .Sum("sum1", "ws", {0})
                   .Store("store", "sum1")
                   .Output("output", "store", 0)
                   .Build();
  auto sum0_node = graph.FindNode("sum0");
  ASSERT_NE(sum0_node, nullptr);
  auto ws_node = graph.FindNode("ws");
  ASSERT_NE(ws_node, nullptr);
  auto sum1_node = graph.FindNode("sum1");
  ASSERT_NE(sum1_node, nullptr);
  // builder 的 Workspace 不补输出视图, 构建期 sum1 从空视图继承: 手动补齐 ws(转发 sum0
  // 的输出)与 sum1(沿 axis0 再归约)的输出视图, 并按真实流水线将 ws 标记为 buffer 类节点
  ws_node->attr.api.type = af::ApiType::kAPITypeBuffer;
  ws_node->outputs[0].attr.axis = sum0_node->outputs[0].attr.axis;
  ws_node->outputs[0].attr.repeats = sum0_node->outputs[0].attr.repeats;
  ws_node->outputs[0].attr.dtype = sum0_node->outputs[0].attr.dtype;
  sum1_node->outputs[0].attr.axis = sum0_node->outputs[0].attr.axis;
  sum1_node->outputs[0].attr.repeats = {af::ops::One, af::ops::One};
  sum1_node->outputs[0].attr.dtype = sum0_node->outputs[0].attr.dtype;
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;

  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
  EXPECT_FALSE(HasReduceTemplateType(tasks, ReduceTemplateType::kRCore));
}

void ConstructReduceWithScalarData(AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s0);

  Data data("data", graph);
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.attr.sched.axis = {z0.id, z1.id};
  load.x = data.y;
  *load.y.axis = {z0.id, z1.id};
  *load.y.strides = {s1, af::ops::One};
  *load.y.repeats = {s0, s1};

  Sum sum("sum");
  sum.attr.sched.axis = {z0.id, z1.id};
  sum.x = load.y;
  *sum.y.axis = {z0.id, z1.id};
  *sum.y.repeats = {af::ops::One, af::ops::One};
  *sum.y.strides = {af::ops::Zero, af::ops::Zero};

  af::ascir_op::ScalarData scalar_data("scalar_data", graph);
  scalar_data.ir_attr.SetIndex(1);

  Abs abs("abs");
  abs.x = sum.y;
  abs.attr.sched.axis = {z0.id, z1.id};
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.strides = {af::ops::Zero, af::ops::Zero};
  *abs.y.repeats = {af::ops::One, af::ops::One};

  Add add("add");
  add.x1 = abs.y;
  add.x2 = scalar_data.y;
  add.attr.sched.axis = {z0.id, z1.id};
  *add.y.axis = {z0.id, z1.id};
  *add.y.strides = {af::ops::Zero, af::ops::Zero};
  *add.y.repeats = {af::ops::One, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = add.y;
  *store_op.y.axis = {z0.id, z1.id};
  *store_op.y.strides = {af::ops::Zero, af::ops::Zero};
  *store_op.y.repeats = {af::ops::One, af::ops::One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.ir_attr.SetIndex(0);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_ScalarData_Input) {
  af::AscGraph graph("reduce_scalar_data_input");
  ConstructReduceWithScalarData(graph);
  std::vector<ScheduleTask> tasks;
  optimize::ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  // Sum 对两轴全归约属多 R 轴, 但单 reduce 非 norm 图放行进入 R-core 模板, Common/RCore/AllLoad 三任务齐全
  ASSERT_EQ(tasks.size(), 3UL);
  // ScalarData直连算子，reduce拆分时ScalarData走PartitionScalar分支，保持ScalarData类型
  for (const auto &task : tasks) {
    for (const auto &grouped_graph : task.grouped_graphs) {
      auto scalar_data_node = grouped_graph.FindNode("copy_from_scalar_data");
      if (scalar_data_node != nullptr) {
        EXPECT_EQ(std::string(scalar_data_node->GetTypePtr()), "ScalarData");
      }
    }
  }
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Multi_Cita_MergeCopiesInSubGraph) {
  // 同一 source(load) 的两条非锚点引用(c1/c2) 经 join 汇聚到同一个 reduce(sum2), 两次切分
  // 产生的同名 copy_from_load/copy_from_data 副本落在同一子图, 应合并为一份
  auto graph = AscGraphBuilder("reduce_multi_citation_merge_copies")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data", 0)
                   .Load("load", "data")
                   .Abs("c0", "load")
                   .Sum("sum0", "c0", {0, 1})
                   .Relu("c1", "load")
                   .Op<af::ascir_op::Tanh>("c2", {"load"})
                   .Add("join", "c1", "c2")
                   .Sum("sum2", "join", {0, 1})
                   .Store("store0", "sum0")
                   .Output("output0", "store0", 0)
                   .Store("store2", "sum2")
                   .Output("output2", "store2", 1)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));

  // 合并后公共任务内同名副本各只剩一份
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_load"), 1UL);
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_data"), 1UL);

  // 保留下来的副本同时服务 c1 与 c2
  bool feeds_both = false;
  for (const auto &task : tasks) {
    if (task.reduce_type != ReduceTemplateType::kCommon) {
      continue;
    }
    for (const auto &grouped_graph : task.grouped_graphs) {
      auto copy_node = grouped_graph.FindNode("copy_from_load");
      if (copy_node == nullptr) {
        continue;
      }
      bool has_c1 = false;
      bool has_c2 = false;
      for (const auto &out_node : copy_node->GetOutDataNodes()) {
        has_c1 = has_c1 || (out_node->GetName() == "c1");
        has_c2 = has_c2 || (out_node->GetName() == "c2");
      }
      feeds_both = feeds_both || (has_c1 && has_c2);
    }
  }
  EXPECT_TRUE(feeds_both);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Multi_Cita_RemoveOrphanSourceKeepCrossSubGraphCopies) {
  // src0 的两条引用 c1/c2 都是非锚点(并查集合并后锚点取自 src1 的 sum_small), 两条边都被切走后
  // src0 失去全部消费者: 整图清扫应摘除 src0 及其失去消费者的输入 d0, 并剔除切分根序列中的
  // src0(否则会被重建成孤立子图); src0 的两份副本分属不同子图, 不做合并
  auto graph = AscGraphBuilder("reduce_multi_citation_orphan_source")
                   .Loops({Sym(128), Sym(64)})
                   .Data("d0", 0)
                   .Load("src0", "d0")
                   .Data("d1", 1)
                   .Load("src1", "d1")
                   .Relu("c1", "src0")
                   .Op<af::ascir_op::Tanh>("c2", {"src0"})
                   .Relu("t1", "src1")
                   .Op<af::ascir_op::Tanh>("t2", {"src1"})
                   .Sum("sum_small", "t1", {0, 1})
                   .Add("shared_in", "c1", "t2")
                   .Sum("sum_shared", "shared_in", {0, 1})
                   .Sum("sum_other", "c2", {0, 1})
                   .Store("store0", "sum_small")
                   .Output("output0", "store0", 0)
                   .Store("store1", "sum_shared")
                   .Output("output1", "store1", 1)
                   .Store("store2", "sum_other")
                   .Output("output2", "store2", 2)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  EXPECT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));

  // 悬空源节点及其已失去消费者的输入被摘除, 且不残留在切分根序列中(否则会重建出孤立子图)
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "src0"), 0UL);
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "d0"), 0UL);

  // src1 保留锚点引用(t1->sum_small), 原节点与副本正常保留
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "src1"), 1UL);
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_src1"), 1UL);
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_d1"), 1UL);

  // src0 的两份副本分属不同子图, 各自保留(不做跨子图合并)
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_src0"), 2UL);
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_d0"), 2UL);
  size_t subgraphs_with_src0_copy = 0UL;
  for (const auto &task : tasks) {
    if (task.reduce_type != ReduceTemplateType::kCommon) {
      continue;
    }
    for (const auto &grouped_graph : task.grouped_graphs) {
      if (grouped_graph.FindNode("copy_from_src0") != nullptr) {
        ++subgraphs_with_src0_copy;
      }
    }
  }
  EXPECT_EQ(subgraphs_with_src0_copy, 2UL);
}
// Workspace 源的多引用切分: 副本必须沿用源 workspace 的名字。
// workspace 的 GM 身份就是节点名(BufQueAllocator::AllocateForIoNodes 按名字分配 tensor_id,
// tiling 再按 tensor_id 给每个 id 一段互不相交的偏移)。副本改名会多分出一块谁也没写过的
// GM, 读到的是未初始化数据。
TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Multi_Cita_Workspace_Source_KeepsName) {
  auto graph = AscGraphBuilder("reduce_multi_citation_ws_source")
                   .Loops({Sym(128), Sym(64)})
                   .Workspace("ws")
                   .Load("load", "ws")
                   .Relu("branch0", "load")
                   .Sum("sum0", "branch0", {0, 1})
                   .Relu("branch1", "load")
                   .Sum("sum1", "branch1", {0, 1})
                   .Store("store0", "sum0")
                   .Output("output0", "store0", 0)
                   .Store("store1", "sum1")
                   .Output("output1", "store1", 1)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  size_t subgraphs_reading_ws = 0UL;
  size_t renamed_workspace_copies = 0UL;
  for (const auto &task : tasks) {
    if (task.reduce_type != ReduceTemplateType::kCommon) {
      continue;
    }
    for (const auto &grouped_graph : task.grouped_graphs) {
      bool reads_ws = false;
      for (const auto &node : grouped_graph.GetAllNodes()) {
        if (!af::ops::IsOps<af::ascir_op::Workspace>(node)) {
          continue;
        }
        if (node->GetName() == "ws") {
          reads_ws = true;
        } else {
          ++renamed_workspace_copies;
        }
      }
      if (reads_ws) {
        ++subgraphs_reading_ws;
      }
    }
    break;
  }
  // 切分后两个 reduce 子图各自重读同一块 GM, 两边的 workspace 节点都叫 ws。
  EXPECT_EQ(subgraphs_reading_ws, 2UL);
  EXPECT_EQ(renamed_workspace_copies, 0UL);
}
TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_Multi_Cita_Workspace_Source_MergesInSubGraph) {
  // 源是 Workspace 的同一形状: 两条非锚点引用(c1/c2) 经 join 汇聚到同一个 reduce, 两次切分
  // 产生的 workspace 副本沿用源名字, 同名副本落在同一子图。合并必须跑在
  // CheckDuplicateWorkspaceNodes 之前, 否则整批子图被当成切分出错清空, 公共候选整个丢失。
  auto graph = AscGraphBuilder("reduce_multi_citation_ws_merge_copies")
                   .Loops({Sym(128), Sym(64)})
                   .Workspace("ws")
                   .Load("load", "ws")
                   .Abs("c0", "load")
                   .Sum("sum0", "c0", {0, 1})
                   .Relu("c1", "load")
                   .Op<af::ascir_op::Tanh>("c2", {"load"})
                   .Add("join", "c1", "c2")
                   .Sum("sum2", "join", {0, 1})
                   .Store("store0", "sum0")
                   .Output("output0", "store0", 0)
                   .Store("store2", "sum2")
                   .Output("output2", "store2", 1)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);
  // 候选还在, 说明重名检查没有把它清空
  ASSERT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));

  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_load"), 1UL);
  EXPECT_EQ(CountCommonTaskNodesByName(tasks, "copy_from_ws"), 0UL);

  size_t max_ws_per_sub_graph = 0UL;
  for (const auto &task : tasks) {
    if (task.reduce_type != ReduceTemplateType::kCommon) {
      continue;
    }
    for (const auto &grouped_graph : task.grouped_graphs) {
      size_t ws_in_sub_graph = 0UL;
      for (const auto &node : grouped_graph.GetAllNodes()) {
        if (af::ops::IsOps<af::ascir_op::Workspace>(node) && (node->GetName() == "ws")) {
          ++ws_in_sub_graph;
        }
      }
      if (ws_in_sub_graph > max_ws_per_sub_graph) {
        max_ws_per_sub_graph = ws_in_sub_graph;
      }
    }
    break;
  }
  // 同一子图内同名 workspace 只应剩一份
  EXPECT_EQ(max_ws_per_sub_graph, 1UL);
}

TEST_F(ReduceScheduleCaseGeneratorTest, TestArgminWithValuePostFusionPartitionsOutputWorkspacesTogether) {
  auto graph = BuildArgminWithValuePostFusionGraph();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;

  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  const ScheduleTask *common_task = nullptr;
  for (const auto &task : tasks) {
    if (task.reduce_type == ReduceTemplateType::kCommon) {
      common_task = &task;
      break;
    }
  }
  ASSERT_NE(common_task, nullptr);

  size_t value_pre_group = common_task->grouped_graphs.size();
  size_t index_pre_group = common_task->grouped_graphs.size();
  size_t value_post_group = common_task->grouped_graphs.size();
  size_t index_post_group = common_task->grouped_graphs.size();
  for (size_t group_idx = 0UL; group_idx < common_task->grouped_graphs.size(); ++group_idx) {
    const auto &grouped_graph = common_task->grouped_graphs[group_idx];
    for (const auto &node : grouped_graph.GetAllNodes()) {
      if (!af::ops::IsOps<af::ascir_op::Workspace>(node)) {
        continue;
      }
      const bool is_pre_workspace = node->GetInDataNodesSize() != 0UL;
      if (node->GetName() == "argminwithvalue_Workspace_0") {
        (is_pre_workspace ? value_pre_group : value_post_group) = group_idx;
      } else if (node->GetName() == "argminwithvalue_Workspace_1") {
        (is_pre_workspace ? index_pre_group : index_post_group) = group_idx;
      }
    }
  }

  EXPECT_LT(value_pre_group, common_task->grouped_graphs.size());
  EXPECT_LT(index_pre_group, common_task->grouped_graphs.size());
  EXPECT_LT(value_post_group, common_task->grouped_graphs.size());
  EXPECT_LT(index_post_group, common_task->grouped_graphs.size());
  EXPECT_EQ(value_pre_group, index_pre_group);
  EXPECT_EQ(value_post_group, index_post_group);
  EXPECT_NE(value_pre_group, value_post_group);
}

// pow(x, 2) 被 lowering 成 mul(x, x) 后, a 有两条出边但都落在 sq 的两个输入口上(单消费者)。
// NormRecompute 的多输出判定若按出边数, BFS 从 var 向上会在 a 上提前终止, 真正的分叉点 center
// 找不到, 一条边都不会改接; 按唯一消费者数判定时应越过 a 找到 center, 并把非发现侧的 z 边改接
// 到 center 的重计算副本:
//   load0 ──► mean ───────────────┐
//                                  ▼
//   load1 ─────────────► center ──► a ──0──► sq ──► var ──┐
//                           │            └──1───┘          ├──► merge
//                           └──────────────► z ───────────┘
TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NormRecompute_PowLoweredMulFindsRealMultiOutput) {
  auto graph = AscGraphBuilder("reduce_norm_recompute_pow_lowered_mul")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data0", 0)
                   .Load("load0", "data0")
                   .Sum("mean", "load0", {1})
                   .Data("data1", 1)
                   .Load("load1", "data1")
                   .Sub("center", "load1", "mean")
                   .Abs("a", "center")
                   .Mul("sq", "a", "a")
                   .Sum("var", "sq", {1})
                   .Relu("z", "center")
                   .Mul("merge", "z", "var")
                   .Store("store", "merge")
                   .Output("output", "store", 0)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  const ScheduleTask *recompute_task =
      FindTaskBySemanticName(tasks, ascgen_utils::template_semantic::kReduceNormRecompute);
  ASSERT_NE(recompute_task, nullptr);
  // BFS 越过了单消费者的 a, 分叉点 center 被复制一份给 z 分支; a 自身未被当成多输出节点复制
  const auto center_copies = FindTaskNodesByPrefix(*recompute_task, "center_recompute_");
  ASSERT_EQ(center_copies.size(), 1UL);
  EXPECT_TRUE(FindTaskNodesByPrefix(*recompute_task, "a_recompute_").empty());
  // 发现侧 var 路径保留原始计算: sq 的两个输入仍来自原 a; 非发现侧 z 改接 center 的副本
  const auto a_node = FindTaskNodeByName(*recompute_task, "a");
  const auto sq_node = FindTaskNodeByName(*recompute_task, "sq");
  const auto z_node = FindTaskNodeByName(*recompute_task, "z");
  ASSERT_NE(a_node, nullptr);
  ASSERT_NE(sq_node, nullptr);
  ASSERT_NE(z_node, nullptr);
  EXPECT_EQ(GetInputSourceName(a_node, 0UL), "center");
  EXPECT_EQ(GetInputSourceName(sq_node, 0UL), "a");
  EXPECT_EQ(GetInputSourceName(sq_node, 1UL), "a");
  EXPECT_EQ(GetInputSourceName(z_node, 0UL), center_copies[0]->GetName());
}

// 分叉点 q 同时被 sq 的两个输入口引用和 z 单独引用, 且 BFS 经 z 发现 q(from_node = z), sq 的
// 两条边都属于非发现侧。同一消费者只复制一份 q 的重计算链, sq 的两个输入口都接到该副本;
// 逐边复制会得到两条等价链。r2 所在分支不经过 q, 其 BFS 不会影响 q 的处理次序:
//   load0 ──► q ──0──► sq ──► merge ──► out ──► store ──► output
//             │ └──1───┘         ▲       ▲
//             │                   │       │
//             └──────► z ──► r1 ──┘       r2 ◄── load1
TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NormRecompute_SameConsumerEdgesShareOneRecomputeCopy) {
  auto graph = AscGraphBuilder("reduce_norm_recompute_same_consumer_one_copy")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data0", 0)
                   .Load("load0", "data0")
                   .Abs("q", "load0")
                   .Relu("z", "q")
                   .Sum("r1", "z", {1})
                   .Mul("sq", "q", "q")
                   .Add("merge", "r1", "sq")
                   .Data("data1", 1)
                   .Load("load1", "data1")
                   .Sum("r2", "load1", {1})
                   .Mul("out", "merge", "r2")
                   .Store("store", "out")
                   .Output("output", "store", 0)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  const ScheduleTask *recompute_task =
      FindTaskBySemanticName(tasks, ascgen_utils::template_semantic::kReduceNormRecompute);
  ASSERT_NE(recompute_task, nullptr);
  // sq 是唯一的非发现侧消费者, q 及其上游各只复制一份
  const auto q_copies = FindTaskNodesByPrefix(*recompute_task, "q_recompute_");
  ASSERT_EQ(q_copies.size(), 1UL);
  EXPECT_EQ(FindTaskNodesByPrefix(*recompute_task, "load0_recompute_").size(), 1UL);
  // sq 的两个输入口接到同一副本, 发现侧 z 仍接原 q
  const auto sq_node = FindTaskNodeByName(*recompute_task, "sq");
  const auto z_node = FindTaskNodeByName(*recompute_task, "z");
  ASSERT_NE(sq_node, nullptr);
  ASSERT_NE(z_node, nullptr);
  EXPECT_EQ(GetInputSourceName(sq_node, 0UL), q_copies[0]->GetName());
  EXPECT_EQ(GetInputSourceName(sq_node, 1UL), q_copies[0]->GetName());
  EXPECT_EQ(GetInputSourceName(z_node, 0UL), "q");
}

// 嵌套分叉结构: 外层 load0 分叉 {element0, element1}, 内层 element1 分叉 {reduce0, reduce1},
// element0 分支与 reduce0 分支在 merge 汇聚(存在经过 load0 的 norm 环):
//   load0 ──► element0 ─────────────────► merge ──► store0 ──► output0
//     │                                       ▲
//     └──► element1 ──► reduce0 ──────────────┘
//                 └──► reduce1 ──► store1 ──► output1
// FindInputMultiOutputNode 从 reduce0 沿输入方向 BFS 命中最近的(内层)多输出节点 element1 即止,
// 外层分叉点 load0 被遮蔽: 重计算切分只拆散 element1 的分叉(reduce1 改接副本链), 原 load0 的
// 两个消费者 element0/原 element1 均未改接, 经 load0 的 fork-reconverge 环残留。
// 兜底校验检出残留环, 判定不符合重计算模板生成条件, 丢弃该模板, 图由 Common/AllLoad 兜底。
TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NormRecompute_NestedForkResidualLoopDropsTask) {
  auto graph = AscGraphBuilder("reduce_norm_recompute_nested_fork_residual_loop")
                   .Loops({Sym(128), Sym(64)})
                   .Data("data0", 0)
                   .Load("load0", "data0")
                   .Abs("element0", "load0")
                   .Relu("element1", "load0")
                   .Sum("reduce0", "element1", {1})
                   .Sum("reduce1", "element1", {1})
                   .Mul("merge", "element0", "reduce0")
                   .Store("store0", "merge")
                   .Output("output0", "store0", 0)
                   .Store("store1", "reduce1")
                   .Output("output1", "store1", 1)
                   .Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  // 残留环未消解, NormRecompute 模板被兜底丢弃
  EXPECT_EQ(FindTaskBySemanticName(tasks, ascgen_utils::template_semantic::kReduceNormRecompute), nullptr);
  // 图仍由其余模板兜底
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kCommon));
  EXPECT_TRUE(HasReduceTemplateType(tasks, ReduceTemplateType::kAllLoad));
}

// 在已登记循环轴的 builder 上补齐 norm 环(mean/var 两个 reduce 的输入均为 fp32 [轴0, 轴1], 规约轴 1):
//   load0 ──► mean ──► center = load1 - mean ──► a = abs ──► sq = a * a ──► var ──┐
//                                       └──► z = relu ──► merge = z * var ◄────────┘ ──► store ──► output
void AddNormRecomputeScoreBody(AscGraphBuilder &builder) {
  builder.Data("data0", 0)
      .Load("load0", "data0")
      .Sum("mean", "load0", {1})
      .Data("data1", 1)
      .Load("load1", "data1")
      .Sub("center", "load1", "mean")
      .Abs("a", "center")
      .Mul("sq", "a", "a")
      .Sum("var", "sq", {1})
      .Relu("z", "center")
      .Mul("merge", "z", "var")
      .Store("store", "merge")
      .Output("output", "store", 0);
}

// 强制选择条件里的字节数(元素数 * sizeof(dtype))必须按 64 位相乘: 输入 fp32 [256, 2^21] 时张量为
// 2^29 元素(2 GiB), 发射成 `536870912 * 4` 则两个 int 字面量相乘溢出 int32, host 侧编译带 -Werror
// (含 -Woverflow)直接报错, 整图编译失败; 放行后也是未定义行为, 条件恒假使强制选择静默失效。
// dtype 字面量带 LL 后缀后乘法提升为 64 位, 条件按真值求值为 1
TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NormRecompute_ScoreFuncMultipliesBytesInInt64) {
  AscGraphBuilder builder("reduce_norm_recompute_score_int64_bytes");
  builder.Loops({Sym(256), Sym(2097152)});
  AddNormRecomputeScoreBody(builder);
  auto graph = builder.Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  const ScheduleTask *recompute_task =
      FindTaskBySemanticName(tasks, ascgen_utils::template_semantic::kReduceNormRecompute);
  ASSERT_NE(recompute_task, nullptr);
  // 重计算图的每个 reduce 各产生一个条件: R 轴 2^21 > 6655, 张量 2^21 * 256 = 2^29 元素, R 轴 2^21 * 4 字节 < 192 MiB
  const std::string condition =
      "(2097152 > 6655LL) && (536870912 * 4LL >= 100663296LL) && (2097152 * 4LL < 201326592LL)";
  const std::string expected =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  return (" +
      condition + " && " + condition + " && " + condition + ") ? 1 : 0;\n}\n";
  EXPECT_EQ(recompute_task->score_func, expected);
}

// 动态 R 轴: 元素数取本组 tiling data 的运行期值(static_cast<int64_t>), 字节数同样带 LL 后缀按 64 位
// 相乘; 条件含动态轴时才绑定组 tiling data(全常量的上一用例不绑定)
TEST_F(ReduceScheduleCaseGeneratorTest, TestReduce_NormRecompute_ScoreFuncDynamicAxisSizeUsesInt64Bytes) {
  AscGraphBuilder builder("reduce_norm_recompute_score_dynamic_r");
  const af::Expression r_size = builder.SizeVar("ks_r");
  builder.Loops({Sym(256), r_size});
  AddNormRecomputeScoreBody(builder);
  auto graph = builder.Build();
  std::vector<ScheduleTask> tasks;
  ReducePartitionCaseGenerator generator;
  OptimizerOptions options;
  ASSERT_EQ(generator.GeneratorTask(graph, tasks, options), af::SUCCESS);

  const ScheduleTask *recompute_task =
      FindTaskBySemanticName(tasks, ascgen_utils::template_semantic::kReduceNormRecompute);
  ASSERT_NE(recompute_task, nullptr);
  const std::string condition =
      "(static_cast<int64_t>(t.ks_r) > 6655LL) && "
      "((256 * static_cast<int64_t>(t.ks_r)) * 4LL >= 100663296LL) && "
      "(static_cast<int64_t>(t.ks_r) * 4LL < 201326592LL)";
  const std::string expected =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  const auto &t = tiling_data." +
      std::string(ascgen_utils::kGroupTilingDataPlaceholder) +
      ";\n"
      "  return (" +
      condition + " && " + condition + " && " + condition + ") ? 1 : 0;\n}\n";
  EXPECT_EQ(recompute_task->score_func, expected);
}
}  // namespace schedule
