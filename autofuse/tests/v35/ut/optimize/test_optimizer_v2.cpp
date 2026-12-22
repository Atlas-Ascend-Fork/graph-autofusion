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
#include <string>

#include <ascendc_ir.h>
#include "ascir.h"
#include <ascir_ops.h>
#include <ascir_utils.h>
#include "asc_graph_builder.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "runtime_stub.h"

#define private public
#include "optimize.h"
#include "platform_context.h"
#undef private
#include "asc_tensor_utils.h"
#include "ascgraph_info_complete.h"
#include "ascir_ops_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/debug/ge_op_types.h"
#include "graph/normal_graph/ge_tensor_impl.h"
#include "codegen.h"
#include "fusion/autofuse_attrs.h"
#include "task_generator/transpose_schedule_case_generator.h"
#include "ascgraph_info_complete.h"
#include "schedule_result.h"
#include "attribute_group/attr_group_shape_env.h"
#include "autoschedule/tiling_group.h"
#include "expression/testcase/source_stub.h"
#include "util/mem_utils.h"
#include "platform/platform_factory.h"
#include "platform_context.h"
#include "platformv2.h"
#include "optimize/graph_pass/pass_runner_handler.h"
#include "common/rand_offset_attrs.h"
#include "autoschedule/autoschedule.h"
#include "base/att_const_values.h"
#include "base/arch_param.h"
#include "graph_pass/pow_equiv_substitution_pass.h"
#include "optimize/graph_pass/softmax_pattern_fusion_pass.h"
#include "optimize/graph_pass/scalar_broadcast_optimization.h"
#include "v35/optimize/graph_pass/fold_rand_offset_arange_pass.h"
#include "template/nddma_template.h"
#include "common/autofuse_backend_spec_api.h"
#define protected public
#include "un_alignment_strategy.h"
#undef protected

using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace optimize;
using namespace af::testing;

class TestOptimizerV2 : public ::testing::Test {
 protected:
  void SetUp() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::PlatformContext::GetInstance().Reset();
    auto stub_v2 = std::make_shared<af::RuntimeStubV2>();
    ge::RuntimeStub::SetInstance(stub_v2);
  }
  void TearDown() override {
    dlog_setlevel(ASCGEN_MODULE_NAME, DLOG_ERROR, 0);
    ge::RuntimeStub::Reset();
    ge::PlatformContext::GetInstance().Reset();
  }
  optimize::Optimizer optimizer;

  TestOptimizerV2() : optimizer(optimize::OptimizerOptions{}) {}

  static std::stringstream &SizeExprListStr(std::stringstream &ss, const af::AscGraph &graph,
                                            const std::vector<af::Expression> &size_expr_list) {
    for (auto &size_expr : size_expr_list) {
      ss << std::string(size_expr.Str().get()) << ", ";
    }
    return ss;
  }

  static std::stringstream &AxisListStr(std::stringstream &ss, af::AscGraph &graph,
                                        const std::vector<af::AxisId> &axis_list) {
    for (auto axis_id : axis_list) {
      ss << graph.FindAxis(axis_id)->name << ", ";
    }
    return ss;
  }
};

namespace {
enum class SoftmaxGraphVariant { kNormal, kExpExtraConsumer, kInputSourceMismatch, kReduceAxisMismatch };

template <typename Tensor>
void SetTensorAttr(Tensor &tensor, const std::vector<af::AxisId> &axis, const std::vector<af::Expression> &strides,
                   const af::Expression &s0, const af::Expression &s1) {
  tensor.dtype = af::DT_FLOAT;
  *tensor.axis = axis;
  *tensor.repeats = {s0, s1};
  *tensor.strides = strides;
}

template <typename Op>
void SetComputeAttr(Op &op, const std::vector<af::AxisId> &axis, const af::ComputeType compute_type) {
  op.attr.sched.axis = axis;
  op.attr.api.compute_type = compute_type;
}

template <typename DataOp>
void SetDataAttr(DataOp &data, const std::vector<af::AxisId> &axis) {
  data.attr.sched.axis = axis;
  data.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data.attr.api.type = af::ApiType::kAPITypeBuffer;
}

void BuildExtraExpConsumer(const Exp &exp0, const std::vector<af::AxisId> &axis, const af::Expression &s0,
                           const af::Expression &s1) {
  Abs abs_extra("graph_hint/abs_extra");
  abs_extra.x = exp0.y;
  SetComputeAttr(abs_extra, axis, af::ComputeType::kComputeElewise);
  SetTensorAttr(abs_extra.y, axis, {s1, One}, s0, s1);

  Store store_extra("graph_hint/store_extra");
  store_extra.x = abs_extra.y;
  SetComputeAttr(store_extra, axis, af::ComputeType::kComputeStore);
  SetTensorAttr(store_extra.y, axis, {s1, One}, s0, s1);

  Output output_extra("graph_hint/output_extra");
  output_extra.ir_attr.SetIndex(1);
  output_extra.x = store_extra.y;
  SetDataAttr(output_extra, axis);
  SetTensorAttr(output_extra.y, axis, {s1, One}, s0, s1);
}

void BuildSoftmaxInputs(af::ascir_op::Data &data0, Load &load0, af::ascir_op::Data &data1, Load &load1,
                        const std::vector<af::AxisId> &axis, const af::Expression &s0, const af::Expression &s1) {
  data0.ir_attr.SetIndex(0);
  SetDataAttr(data0, axis);
  SetTensorAttr(data0.y, axis, {s1, One}, s0, s1);

  load0.x = data0.y;
  SetComputeAttr(load0, axis, af::ComputeType::kComputeLoad);
  SetTensorAttr(load0.y, axis, {s1, One}, s0, s1);

  data1.ir_attr.SetIndex(1);
  SetDataAttr(data1, axis);
  SetTensorAttr(data1.y, axis, {s1, One}, s0, s1);

  load1.x = data1.y;
  SetComputeAttr(load1, axis, af::ComputeType::kComputeLoad);
  SetTensorAttr(load1.y, axis, {s1, One}, s0, s1);
}

void BuildSoftmaxMaxSubExp(const Load &load0, const Load &load1, Max &max0, Broadcast &broadcast0, Sub &sub0, Exp &exp0,
                           const std::vector<af::AxisId> &axis, const af::Expression &s0, const af::Expression &s1,
                           const SoftmaxGraphVariant variant) {
  max0.x = load0.y;
  SetComputeAttr(max0, axis, af::ComputeType::kComputeReduce);
  SetTensorAttr(max0.y, axis, {One, Zero}, s0, s1);
  *max0.y.repeats = {s0, One};

  broadcast0.x = max0.y;
  SetComputeAttr(broadcast0, axis, af::ComputeType::kComputeBroadcast);
  SetTensorAttr(broadcast0.y, axis, {s1, One}, s0, s1);

  sub0.x1 = (variant == SoftmaxGraphVariant::kInputSourceMismatch) ? load1.y : load0.y;
  sub0.x2 = broadcast0.y;
  SetComputeAttr(sub0, axis, af::ComputeType::kComputeElewise);
  SetTensorAttr(sub0.y, axis, {s1, One}, s0, s1);

  exp0.x = sub0.y;
  SetComputeAttr(exp0, axis, af::ComputeType::kComputeElewise);
  SetTensorAttr(exp0.y, axis, {s1, One}, s0, s1);
}

void BuildSoftmaxSumDivOutput(const Exp &exp0, Sum &sum0, Broadcast &broadcast1, TrueDiv &true_div0, Store &store0,
                              Output &output0, const std::vector<af::AxisId> &axis, const af::Expression &s0,
                              const af::Expression &s1, const SoftmaxGraphVariant variant) {
  sum0.x = exp0.y;
  SetComputeAttr(sum0, axis, af::ComputeType::kComputeReduce);
  SetTensorAttr(sum0.y, axis, {One, Zero}, s0, s1);
  *sum0.y.repeats = {s0, One};
  *sum0.y.strides = (variant == SoftmaxGraphVariant::kReduceAxisMismatch) ? std::vector<af::Expression>{Zero, One}
                                                                          : std::vector<af::Expression>{One, Zero};

  broadcast1.x = sum0.y;
  SetComputeAttr(broadcast1, axis, af::ComputeType::kComputeBroadcast);
  SetTensorAttr(broadcast1.y, axis, {s1, One}, s0, s1);

  true_div0.x1 = exp0.y;
  true_div0.x2 = broadcast1.y;
  SetComputeAttr(true_div0, axis, af::ComputeType::kComputeElewise);
  SetTensorAttr(true_div0.y, axis, {s1, One}, s0, s1);

  store0.x = true_div0.y;
  SetComputeAttr(store0, axis, af::ComputeType::kComputeStore);
  SetTensorAttr(store0.y, axis, {s1, One}, s0, s1);

  output0.ir_attr.SetIndex(0);
  output0.x = store0.y;
  SetDataAttr(output0, axis);
  SetTensorAttr(output0.y, axis, {s1, One}, s0, s1);
}

void BuildStableSoftmaxGraph(af::AscGraph &graph, const SoftmaxGraphVariant variant = SoftmaxGraphVariant::kNormal) {
  auto s0 = graph.CreateSizeVar(76800);
  auto s1 = graph.CreateSizeVar(150);
  auto a0 = graph.CreateAxis("a0", s0);
  auto a1 = graph.CreateAxis("a1", s1);
  auto axis = std::vector<af::AxisId>{a0.id, a1.id};

  af::ascir_op::Data data0("graph_hint/data", graph);
  Load load0("graph_hint/load");
  af::ascir_op::Data data1("graph_hint/data1", graph);
  Load load1("graph_hint/load1");
  BuildSoftmaxInputs(data0, load0, data1, load1, axis, s0, s1);

  Max max0("graph_hint/max");
  Broadcast broadcast0("graph_hint/broadcast");
  Sub sub0("graph_hint/sub");
  Exp exp0("graph_hint/exp");
  BuildSoftmaxMaxSubExp(load0, load1, max0, broadcast0, sub0, exp0, axis, s0, s1, variant);

  if (variant == SoftmaxGraphVariant::kExpExtraConsumer) {
    BuildExtraExpConsumer(exp0, axis, s0, s1);
  }

  Sum sum0("graph_hint/sum");
  Broadcast broadcast1("graph_hint/broadcast1");
  TrueDiv true_div0("graph_hint/truediv");
  Store store0("graph_hint/store");
  Output output0("graph_hint/output");
  BuildSoftmaxSumDivOutput(exp0, sum0, broadcast1, true_div0, store0, output0, axis, s0, s1, variant);
}

void BuildIncompleteTrueDivGraph(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(76800);
  auto s1 = graph.CreateSizeVar(150);
  auto a0 = graph.CreateAxis("a0", s0);
  auto a1 = graph.CreateAxis("a1", s1);
  auto axis = std::vector<af::AxisId>{a0.id, a1.id};

  af::ascir_op::Data data0("graph_hint/data", graph);
  data0.ir_attr.SetIndex(0);
  SetDataAttr(data0, axis);
  SetTensorAttr(data0.y, axis, {s1, One}, s0, s1);

  Load load0("graph_hint/load");
  load0.x = data0.y;
  SetComputeAttr(load0, axis, af::ComputeType::kComputeLoad);
  SetTensorAttr(load0.y, axis, {s1, One}, s0, s1);

  TrueDiv true_div0("graph_hint/truediv");
  true_div0.x1 = load0.y;
  SetComputeAttr(true_div0, axis, af::ComputeType::kComputeElewise);
  SetTensorAttr(true_div0.y, axis, {s1, One}, s0, s1);

  Store store0("graph_hint/store");
  store0.x = true_div0.y;
  SetComputeAttr(store0, axis, af::ComputeType::kComputeStore);
  SetTensorAttr(store0.y, axis, {s1, One}, s0, s1);

  Output output0("graph_hint/output");
  output0.ir_attr.SetIndex(0);
  output0.x = store0.y;
  SetDataAttr(output0, axis);
  SetTensorAttr(output0.y, axis, {s1, One}, s0, s1);
}

void ExpectSoftmaxNotFused(af::AscGraph &graph) {
  Status res = optimize::autoschedule::PassRunnerHandler().RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->FindNode("graph_hint/truediv_softmax"), nullptr);
  EXPECT_NE(compute_graph->FindNode("graph_hint/truediv"), nullptr);
  EXPECT_NE(compute_graph->FindNode("graph_hint/exp"), nullptr);
}

af::AscGraph BuildReduceSumCrossScopeGraph(const char *name, bool with_broadcast_add, bool contiguous = true) {
  auto rows = Sym(1024);
  auto cols = Sym(2050);
  auto inner = Sym(10);
  auto row_stride = contiguous ? cols * inner : cols * (inner + One);
  auto col_stride = contiguous ? inner : inner + One;

  AscGraphBuilder builder(name);
  builder.Loops({rows, cols, inner})
      .Data("reduce_data", 0, {rows, cols, inner}, {row_stride, col_stride, One})
      .Load("reduce_load", "reduce_data", {rows, cols, inner}, {row_stride, col_stride, One})
      .Sum("reduce_sum", "reduce_load", {0});
  if (with_broadcast_add) {
    builder.Data("bias_data", 1, {One, cols, One}, {Zero, One, Zero})
        .Load("bias_load", "bias_data", {One, cols, One}, {Zero, One, Zero})
        .Broadcast("bias_broadcast", "bias_load", {2})
        .Add("add", "reduce_sum", "bias_broadcast")
        .Store("store", "add")
        .Output("output", "store", 0);
  } else {
    builder.Store("store", "reduce_sum").Output("output", "store", 0);
  }
  return builder.Build();
}

size_t CountReduceGraphAxesWithSize(const ascir::ImplGraph &impl_graph, const af::Expression &expected_size) {
  bool has_reduce = false;
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node)) {
      has_reduce = true;
      break;
    }
  }
  if (!has_reduce) {
    return 0UL;
  }

  size_t count = 0UL;
  for (const auto &axis : impl_graph.GetAllAxis()) {
    if (af::SymbolicUtils::StaticCheckEq(axis->size, expected_size) == af::TriBool::kTrue) {
      ++count;
    }
  }
  return count;
}

size_t CountIndependentReduceGraphAxesWithSize(const ascir::FusedScheduledResult &result,
                                               const af::Expression &expected_size) {
  size_t count = 0UL;
  for (const auto &scheduled_results : result.node_idx_to_scheduled_results) {
    for (const auto &scheduled_result : scheduled_results) {
      if (!scheduled_result.var_relations.empty()) {
        continue;
      }
      if (scheduled_result.is_reduce_mem_reuse) {
        continue;  // 新增：跳过 kAllLoad 全载模板 result，统计口径限定在 kCommon
      }
      for (const auto &schedule_group : scheduled_result.schedule_groups) {
        for (const auto &impl_graph : schedule_group.impl_graphs) {
          count += CountReduceGraphAxesWithSize(impl_graph, expected_size);
        }
      }
    }
  }
  return count;
}
}  // namespace

TEST_F(TestOptimizerV2, SoftmaxPatternFusion_StableSoftmax_Success) {
  af::AscGraph graph("SoftmaxPatternFusion_StableSoftmax_Success");
  BuildStableSoftmaxGraph(graph);

  optimize::SoftmaxPatternFusionPass softmax_pattern_fusion_pass;
  Status res = softmax_pattern_fusion_pass.RunPass(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);

  auto load = compute_graph->FindNode("graph_hint/load");
  auto softmax = compute_graph->FindNode("graph_hint/truediv_softmax");
  auto store = compute_graph->FindNode("graph_hint/store");
  ASSERT_NE(load, nullptr);
  ASSERT_NE(softmax, nullptr);
  ASSERT_NE(store, nullptr);
  EXPECT_EQ(softmax->GetType(), "Softmax");
  EXPECT_EQ(softmax->GetInDataAnchor(0)->GetPeerOutAnchor(), load->GetOutDataAnchor(0));
  EXPECT_EQ(store->GetInDataAnchor(0)->GetPeerOutAnchor(), softmax->GetOutDataAnchor(0));
  EXPECT_EQ(compute_graph->FindNode("graph_hint/max"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("graph_hint/broadcast"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("graph_hint/sub"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("graph_hint/exp"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("graph_hint/sum"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("graph_hint/broadcast1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("graph_hint/truediv"), nullptr);
}

TEST_F(TestOptimizerV2, SoftmaxPatternFusion_ExpExtraConsumer_Skip) {
  af::AscGraph graph("SoftmaxPatternFusion_ExpExtraConsumer_Skip");
  BuildStableSoftmaxGraph(graph, SoftmaxGraphVariant::kExpExtraConsumer);
  ExpectSoftmaxNotFused(graph);
}

TEST_F(TestOptimizerV2, SoftmaxPatternFusion_InputSourceMismatch_Skip) {
  af::AscGraph graph("SoftmaxPatternFusion_InputSourceMismatch_Skip");
  BuildStableSoftmaxGraph(graph, SoftmaxGraphVariant::kInputSourceMismatch);
  ExpectSoftmaxNotFused(graph);
}

TEST_F(TestOptimizerV2, SoftmaxPatternFusion_ReduceAxisMismatch_Skip) {
  af::AscGraph graph("SoftmaxPatternFusion_ReduceAxisMismatch_Skip");
  BuildStableSoftmaxGraph(graph, SoftmaxGraphVariant::kReduceAxisMismatch);
  ExpectSoftmaxNotFused(graph);
}

TEST_F(TestOptimizerV2, SoftmaxPatternFusion_IncompleteTrueDiv_Skip) {
  af::AscGraph graph("SoftmaxPatternFusion_IncompleteTrueDiv_Skip");
  BuildIncompleteTrueDivGraph(graph);

  Status res = optimize::autoschedule::PassRunnerHandler().RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->FindNode("graph_hint/truediv_softmax"), nullptr);
  EXPECT_NE(compute_graph->FindNode("graph_hint/truediv"), nullptr);
}

TEST_F(TestOptimizerV2, platform_reg_test) {
  af::AscGraph graph("tmp");
  std::string platform_str;
  ge::PlatformContext::GetInstance().GetCurrentPlatformString(platform_str);
  EXPECT_EQ(platform_str, "3510");
  const auto platform_v2 = optimize::PlatformFactory::GetInstance().GetPlatform();
  EXPECT_NE(platform_v2, nullptr);
  EXPECT_EQ(platform_v2->PartitionSubFunctions(graph), af::SUCCESS);
  EXPECT_NE(platform_v2->GetAlignmentStrategy(), nullptr);
  EXPECT_NE(platform_v2->GetTemplateGenerator(), nullptr);
}

TEST_F(TestOptimizerV2, platform_config_test) {
  // "3510" -> PlatformV2, is_default_enabled = true
  std::string platform_str;
  ge::PlatformContext::GetInstance().GetCurrentPlatformString(platform_str);
  EXPECT_EQ(platform_str, "3510");
  const auto platform_3510 = optimize::PlatformFactory::GetInstance().GetPlatform();
  ASSERT_NE(platform_3510, nullptr);
  const auto &config_3510 = platform_3510->GetPlatformConfig();
  EXPECT_TRUE(config_3510.is_default_enabled);
  EXPECT_TRUE(config_3510.is_support_compat_mode);
  EXPECT_EQ(config_3510.max_que_num, 14UL);

  // "5102" -> PlatformV2, is_default_enabled = false
  ge::PlatformContext::GetInstance().SetPlatform("5102");
  const auto platform_5102 = optimize::PlatformFactory::GetInstance().GetPlatform();
  ASSERT_NE(platform_5102, nullptr);
  const auto &config_5102 = platform_5102->GetPlatformConfig();
  EXPECT_FALSE(config_5102.is_default_enabled);
  EXPECT_TRUE(config_5102.is_support_compat_mode);
  EXPECT_EQ(config_5102.max_que_num, 14UL);
}

TEST_F(TestOptimizerV2, NotRemovePad) {
  af::AscGraph graph("Autoschedule_autoschedule_removepad_broadcast");
  auto s0 = graph.CreateSizeVar(2);
  auto s1 = graph.CreateSizeVar(3);
  auto s2 = graph.CreateSizeVar(3);

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  af::ascir_op::Data data0("data0", graph);
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id, z2.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data0.attr.api.type = af::ApiType::kAPITypeBuffer;
  data0.y.dtype = af::DT_FLOAT16;
  *data0.y.axis = {z0.id, z1.id, z2.id};
  *data0.y.repeats = {One, s1, s2};
  *data0.y.strides = {Zero, s2, One};

  af::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.y.dtype = af::DT_FLOAT16;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  *load0.y.repeats = {One, s1, s2};
  *load0.y.strides = {Zero, s2, One};

  af::ascir_op::Broadcast brc0("brc0");
  brc0.x = load0.y;
  brc0.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc0.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc0.y.dtype = af::DT_FLOAT16;
  *brc0.y.axis = {z0.id, z1.id, z2.id};
  *brc0.y.repeats = {s0, s1, s2};
  *brc0.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Data data1("data1", graph);
  data1.ir_attr.SetIndex(1);
  data1.attr.sched.axis = {z0.id, z1.id, z2.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data1.attr.api.type = af::ApiType::kAPITypeBuffer;
  data1.y.dtype = af::DT_FLOAT16;
  *data1.y.axis = {z0.id, z1.id, z2.id};
  *data1.y.repeats = {s0, s1, s2};
  *data1.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.y.dtype = af::DT_FLOAT16;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Add add0("add0");
  add0.x1 = brc0.y;
  add0.x2 = load1.y;
  add0.attr.sched.axis = {z0.id, z1.id, z2.id};
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.y.dtype = af::DT_FLOAT16;
  *add0.y.axis = {z0.id, z1.id, z2.id};
  *add0.y.repeats = {s0, s1, s2};
  *add0.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Store store0("store0");
  store0.x = add0.y;
  store0.attr.sched.axis = {z0.id, z1.id, z2.id};
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.y.dtype = af::DT_FLOAT16;
  *store0.y.axis = {z0.id, z1.id, z2.id};
  *store0.y.repeats = {s0, s1, s2};
  *store0.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Output y0("y0");
  y0.ir_attr.SetIndex(0);
  y0.x = store0.y;
  y0.attr.sched.axis = {z0.id, z1.id, z2.id};
  y0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y0.attr.api.type = af::ApiType::kAPITypeBuffer;
  y0.y.dtype = af::DT_FLOAT16;
  *y0.y.axis = {z0.id, z1.id, z2.id};
  *y0.y.repeats = {s0, s1, s2};
  *y0.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Data data2("data2", graph);
  data2.ir_attr.SetIndex(2);
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data2.attr.api.type = af::ApiType::kAPITypeBuffer;
  data2.y.dtype = af::DT_FLOAT16;
  *data2.y.axis = {z0.id, z1.id, z2.id};
  *data2.y.repeats = {One, s1, s2};
  *data2.y.strides = {Zero, s2, One};

  af::ascir_op::Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load2.y.dtype = af::DT_FLOAT16;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.repeats = {One, s1, s2};
  *load2.y.strides = {Zero, s2, One};

  af::ascir_op::Broadcast brc2("brc2");
  brc2.x = load2.y;
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc2.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc2.y.dtype = af::DT_FLOAT16;
  *brc2.y.axis = {z0.id, z1.id, z2.id};
  *brc2.y.repeats = {s0, s1, s2};
  *brc2.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Mul mul0("mul0");
  mul0.x1 = load1.y;
  mul0.x2 = brc2.y;
  mul0.attr.sched.axis = {z0.id, z1.id, z2.id};
  mul0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  mul0.y.dtype = af::DT_FLOAT16;
  *mul0.y.axis = {z0.id, z1.id, z2.id};
  *mul0.y.repeats = {s0, s1, s2};
  *mul0.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Store store1("store1");
  store1.x = mul0.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id};
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.y.dtype = af::DT_FLOAT16;
  *store1.y.axis = {z0.id, z1.id, z2.id};
  *store1.y.repeats = {s0, s1, s2};
  *store1.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Output y1("y1");
  y1.ir_attr.SetIndex(1);
  y1.x = store1.y;
  y1.attr.sched.axis = {z0.id, z1.id, z2.id};
  y1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y1.attr.api.type = af::ApiType::kAPITypeBuffer;
  y1.y.dtype = af::DT_FLOAT16;
  *y1.y.axis = {z0.id, z1.id, z2.id};
  *y1.y.repeats = {s0, s1, s2};
  *y1.y.strides = {s1 * s2, s2, One};
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 3);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "Autoschedule_autoschedule_removepad_broadcast_B0Y0");
}

/**
 * load0
 *   \
 * brc0
 *   \
 * brc1
 *   \
 *  brc2   load1
 *     \    /
 *      add
 *       |
 *     store
 */
TEST_F(TestOptimizerV2, ContinuesBroadcastOptimization_3Brc) {
  af::AscGraph graph("ContinuesBroadcastOptimization");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto s3 = graph.CreateSizeVar("s3");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  af::ascir_op::Data data0("data0", graph);
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id, z2.id};
  data0.y.dtype = af::DT_FLOAT16;
  *data0.y.axis = {z0.id, z1.id, z2.id};

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {One, One, One, s3};
  *load0.y.strides = {Zero, Zero, Zero, One};

  af::ascir_op::Broadcast brc0("brc0");
  brc0.x = load0.y;
  brc0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  brc0.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc0.y.dtype = af::DT_FLOAT16;
  *brc0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *brc0.y.repeats = {One, One, s2, s3};
  *brc0.y.strides = {Zero, Zero, s3, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = brc0.y;
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  brc1.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc1.y.dtype = af::DT_FLOAT16;
  *brc1.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *brc1.y.repeats = {One, s1, s2, s3};
  *brc1.y.strides = {Zero, s2 * s3, s3, One};

  af::ascir_op::Broadcast brc2("brc2");
  brc2.x = brc1.y;
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  brc2.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc2.y.dtype = af::DT_FLOAT16;
  *brc2.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *brc2.y.repeats = {s0, s1, s2, s3};
  *brc2.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  af::ascir_op::Data data1("data1", graph);
  data1.ir_attr.SetIndex(0);
  data1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  data1.y.dtype = af::DT_FLOAT16;
  *data1.y.axis = {z0.id, z1.id, z2.id, z3.id};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.repeats = {s0, s1, s2, s3};
  *load1.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Add add("add");
  add.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  add.x1 = brc2.y;
  add.x2 = load1.y;
  *add.y.axis = {z0.id, z1.id, z2.id, z3.id};
  add.y.dtype = af::DT_FLOAT;
  *add.y.repeats = {s0, s1, s2, s3};
  *add.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  af::ascir_op::Store store("store");
  store.x = add.y;
  store.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.y.dtype = af::DT_FLOAT16;
  *store.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store.y.repeats = {s0, s1, s2, s3};
  *store.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  af::ascir_op::Output y("y");
  y.ir_attr.SetIndex(0);
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;
  y.y.dtype = af::DT_FLOAT16;

  Status res = optimize::autoschedule::PassRunnerHandler().RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);

  EXPECT_EQ(compute_graph->FindNode("brc0"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc1"), nullptr);

  EXPECT_NE(compute_graph->FindNode("brc2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc2")->GetInDataAnchor(0)->GetPeerOutAnchor(),
            compute_graph->FindNode("load0")->GetOutDataAnchor(0));
}

TEST_F(TestOptimizerV2, PowScalar0) {
  af::AscGraph graph("PowBrc");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data data0("data0", graph);
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id};
  *data0.y.axis = {z0.id, z1.id};

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, One};

  af::ascir_op::Scalar pow_input("pow_input", graph);
  pow_input.ir_attr.SetValue("0.0");

  af::ascir_op::Broadcast brc0("brc0");
  brc0.x = pow_input.y;
  brc0.attr.sched.axis = {z0.id, z1.id};
  brc0.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  *brc0.y.axis = {z0.id, z1.id};
  *brc0.y.repeats = {One, s1};
  *brc0.y.strides = {Zero, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = brc0.y;
  brc1.attr.sched.axis = {z0.id, z1.id};
  brc1.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  *brc1.y.axis = {z0.id, z1.id};
  *brc1.y.repeats = {s0, s1};
  *brc1.y.strides = {s1, One};

  af::ascir_op::Pow pow("pow");
  pow.x1 = load0.y;
  pow.x2 = brc1.y;
  pow.attr.sched.axis = {z0.id, z1.id};
  *pow.y.axis = {z0.id, z1.id};
  *pow.y.repeats = {s0, s1};
  *pow.y.strides = {s1, One};

  af::ascir_op::Add add("add0");
  add.x1 = pow.y;
  add.x2 = load0.y;
  add.attr.sched.axis = {z0.id, z1.id};
  *add.y.axis = {z0.id, z1.id};
  *add.y.repeats = {s0, s1};
  *add.y.strides = {s1, One};

  af::ascir_op::Scalar pow_input1("pow_input1", graph);
  pow_input1.ir_attr.SetValue("haha");

  af::ascir_op::Pow pow1("pow1");
  pow1.x1 = pow.y;
  pow1.x2 = pow_input1.y;
  pow1.attr.sched.axis = {z0.id, z1.id};
  *pow1.y.axis = {z0.id, z1.id};
  *pow1.y.repeats = {s0, s1};
  *pow1.y.strides = {s1, One};

  af::ascir_op::Add add1("add1");
  add1.x1 = add.y;
  add1.x2 = pow1.y;
  add1.attr.sched.axis = {z0.id, z1.id};
  *add1.y.axis = {z0.id, z1.id};
  *add1.y.repeats = {s0, s1};
  *add1.y.strides = {s1, One};

  af::ascir_op::Scalar pow_input2("pow_input2", graph);
  pow_input2.ir_attr.SetValue("0.6");

  af::ascir_op::Pow pow2("pow2");
  pow2.x1 = add1.y;
  pow2.x2 = pow_input2.y;
  pow2.attr.sched.axis = {z0.id, z1.id};
  *pow2.y.axis = {z0.id, z1.id};
  *pow2.y.repeats = {s0, s1};
  *pow2.y.strides = {s1, One};

  af::ascir_op::Scalar pow_input3("pow_input3", graph);
  pow_input3.ir_attr.SetValue("0.000000001");

  af::ascir_op::Pow pow3("pow3");
  pow3.x1 = pow2.y;
  pow3.x2 = pow_input3.y;
  pow3.attr.sched.axis = {z0.id, z1.id};
  *pow3.y.axis = {z0.id, z1.id};
  *pow3.y.repeats = {s0, s1};
  *pow3.y.strides = {s1, One};

  af::ascir_op::Store store("store");
  store.x = pow3.y;
  store.attr.sched.axis = {z0.id, z1.id};
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};

  af::ascir_op::Output y("y");
  y.ir_attr.SetIndex(0);
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;
  y.y.dtype = af::DT_FLOAT16;
  ::ascir::utils::DumpGraph(graph, "BEFORE");
  PowEquivSubstitutionPass pass;
  EXPECT_EQ(pass.RunPass(graph), af::SUCCESS);
  ::ascir::utils::DumpGraph(graph, "AFTER");
  auto pow0_node = graph.FindNode("pow");
  EXPECT_EQ(pow0_node, nullptr);
  auto pow1_node = graph.FindNode("pow1");
  EXPECT_NE(pow1_node, nullptr);
  auto pow2_node = graph.FindNode("pow2");
  EXPECT_NE(pow2_node, nullptr);
  auto pow3_node = graph.FindNode("pow3");
  EXPECT_NE(pow3_node, nullptr);
}

TEST_F(TestOptimizerV2, PowScalar1) {
  af::AscGraph graph("PowRemove");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data data0("data0", graph);
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id};
  *data0.y.axis = {z0.id, z1.id};

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, One};

  af::ascir_op::Scalar pow_input("pow_input", graph);
  pow_input.ir_attr.SetValue("1.00000000000000000000e+00");

  af::ascir_op::Broadcast brc0("brc0");
  brc0.x = pow_input.y;
  brc0.attr.sched.axis = {z0.id, z1.id};
  brc0.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  *brc0.y.axis = {z0.id, z1.id};
  *brc0.y.repeats = {One, s1};
  *brc0.y.strides = {Zero, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = brc0.y;
  brc1.attr.sched.axis = {z0.id, z1.id};
  brc1.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  *brc1.y.axis = {z0.id, z1.id};
  *brc1.y.repeats = {s0, s1};
  *brc1.y.strides = {s1, One};

  af::ascir_op::Pow pow("pow");
  pow.x1 = load0.y;
  pow.x2 = brc1.y;
  pow.attr.sched.axis = {z0.id, z1.id};
  *pow.y.axis = {z0.id, z1.id};
  *pow.y.repeats = {s0, s1};
  *pow.y.strides = {s1, One};

  af::ascir_op::Store store("store");
  store.x = pow.y;
  store.attr.sched.axis = {z0.id, z1.id};
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};

  af::ascir_op::Output y("y");
  y.ir_attr.SetIndex(0);
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;
  y.y.dtype = af::DT_FLOAT16;
  ::ascir::utils::DumpGraph(graph, "BEFORE");
  Status res = optimize::autoschedule::PassRunnerHandler().RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  ::ascir::utils::DumpGraph(graph, "AFTER");
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
}

TEST_F(TestOptimizerV2, PowScalarSqrt) {
  af::AscGraph graph("PowSqrt");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data data0("data0", graph);
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id};
  *data0.y.axis = {z0.id, z1.id};

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, One};

  af::ascir_op::Scalar pow_input("pow_input", graph);
  pow_input.ir_attr.SetValue("0.5");

  af::ascir_op::Broadcast brc0("brc0");
  brc0.x = pow_input.y;
  brc0.attr.sched.axis = {z0.id, z1.id};
  brc0.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  *brc0.y.axis = {z0.id, z1.id};
  *brc0.y.repeats = {One, s1};
  *brc0.y.strides = {Zero, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = brc0.y;
  brc1.attr.sched.axis = {z0.id, z1.id};
  brc1.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  *brc1.y.axis = {z0.id, z1.id};
  *brc1.y.repeats = {s0, s1};
  *brc1.y.strides = {s1, One};

  af::ascir_op::Pow pow("pow");
  pow.x1 = load0.y;
  pow.x2 = brc1.y;
  pow.attr.sched.axis = {z0.id, z1.id};
  *pow.y.axis = {z0.id, z1.id};
  *pow.y.repeats = {s0, s1};
  *pow.y.strides = {s1, One};

  af::ascir_op::Scalar pow_input1("pow_input1", graph);
  pow_input1.ir_attr.SetValue("2.0000000");

  af::ascir_op::Pow pow1("pow1");
  pow1.x1 = pow.y;
  pow1.x2 = pow_input1.y;
  pow1.attr.sched.axis = {z0.id, z1.id};
  *pow1.y.axis = {z0.id, z1.id};
  *pow1.y.repeats = {s0, s1};
  *pow1.y.strides = {s1, One};

  af::ascir_op::Store store("store");
  store.x = pow1.y;
  store.attr.sched.axis = {z0.id, z1.id};
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};

  af::ascir_op::Output y("y");
  y.ir_attr.SetIndex(0);
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;
  y.y.dtype = af::DT_FLOAT16;
  ::ascir::utils::DumpGraph(graph, "BEFORE");
  Status res = optimize::autoschedule::PassRunnerHandler().RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  ::ascir::utils::DumpGraph(graph, "AFTER");
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  auto pow1_node = graph.FindNode("pow1");
  EXPECT_EQ(pow1_node, nullptr);
}

// 验证Pow等价替换后，CreateOneScalarBrc创建的Scalar节点dtype正确继承自Pow节点
TEST_F(TestOptimizerV2, PowScalarDtypeCheck) {
  auto s0 = Sym(128);
  auto s1 = Sym(256);

  // pow(x, -1) -> 1/x，触发 CreateOneScalarBrc 创建 Scalar(1) 节点
  // Data/Load 使用 DT_FLOAT16（非默认 DT_FLOAT），验证新节点 dtype 正确继承
  auto graph = AscGraphBuilder("PowDtypeCheck")
                   .Loops({s0, s1})
                   .Data("data0", 0, ge::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Scalar("pow_input", "-1.0")
                   .Broadcast("brc_scalar", "pow_input", {s0, s1})
                   .Op<af::ascir_op::Pow>("pow", {"load0", "brc_scalar"})
                   .Store("store", "pow")
                   .Output("y", "store", 0, ge::DT_FLOAT16)
                   .Build();

  PowEquivSubstitutionPass pass;
  EXPECT_EQ(pass.RunPass(graph), af::SUCCESS);

  // pow 节点应被替换
  auto pow_node = graph.FindNode("pow");
  EXPECT_EQ(pow_node, nullptr);

  // 验证 CreateOneScalarBrc 创建的 Scalar 节点 dtype 为 DT_FLOAT16（非默认 DT_FLOAT）
  auto scalar_node = graph.FindNode("pow_One");
  ASSERT_NE(scalar_node, nullptr);
  EXPECT_EQ(static_cast<ge::DataType>(scalar_node->outputs[0].attr.dtype), ge::DT_FLOAT16);
  // 动态创建的 Scalar 必须显式设置 api.type 为 kAPITypeBuffer，否则保持默认 kAPITypeInvalid，
  // 会导致后续 CloneNonConcatNodes 中 IsBuffer() 返回 false，Scalar 错误进入 ReplaceAxis 触发断言
  EXPECT_EQ(scalar_node->attr.api.type, af::ApiType::kAPITypeBuffer);

  // 验证 Brc 节点 dtype 为 DT_FLOAT16
  auto brc_node = graph.FindNode("pow_Brc");
  ASSERT_NE(brc_node, nullptr);
  EXPECT_EQ(static_cast<ge::DataType>(brc_node->outputs[0].attr.dtype), ge::DT_FLOAT16);

  // 验证 Div 节点存在且 dtype 为 DT_FLOAT16
  auto div_node = graph.FindNode("pow_Div");
  ASSERT_NE(div_node, nullptr);
  EXPECT_EQ(static_cast<ge::DataType>(div_node->outputs[0].attr.dtype), ge::DT_FLOAT16);
}

// 验证负指数模式对非浮点类型不执行替换，防止除法语义异常
TEST_F(TestOptimizerV2, PowNegScalarNonFloatSkip) {
  auto s0 = Sym(128);
  auto s1 = Sym(256);

  // pow(x, -1) 但 dtype 为 DT_INT32（非浮点），不应被替换为 Div
  auto graph = AscGraphBuilder("PowNegNonFloat")
                   .Loops({s0, s1})
                   .Data("data0", 0, ge::DT_INT32)
                   .Load("load0", "data0")
                   .Scalar("pow_input", "-1.0")
                   .Broadcast("brc_scalar", "pow_input", {s0, s1})
                   .Op<af::ascir_op::Pow>("pow", {"load0", "brc_scalar"})
                   .Store("store", "pow")
                   .Output("y", "store", 0, ge::DT_INT32)
                   .Build();

  PowEquivSubstitutionPass pass;
  EXPECT_EQ(pass.RunPass(graph), af::SUCCESS);

  // 非浮点类型，pow 节点应保留不替换
  auto pow_node = graph.FindNode("pow");
  EXPECT_NE(pow_node, nullptr);

  // 不应创建除法相关的新节点
  EXPECT_EQ(graph.FindNode("pow_One"), nullptr);
  EXPECT_EQ(graph.FindNode("pow_Brc"), nullptr);
  EXPECT_EQ(graph.FindNode("pow_Div"), nullptr);
}

TEST_F(TestOptimizerV2, GatherReduceFuse) {
  af::AscGraph graph("gather_reduce");

  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  const af::Expression s2 = graph.CreateSizeVar("s2");
  const af::Expression s3 = graph.CreateSizeVar("s3");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  af::ascir_op::Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data0.attr.api.type = af::ApiType::kAPITypeBuffer;
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data0.y.axis = {z0.id, z1.id, z2.id};
  *data0.y.repeats = {s0, s1, s2};
  *data0.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data1.attr.api.type = af::ApiType::kAPITypeBuffer;
  data1.ir_attr.SetIndex(1);
  data1.attr.sched.axis = {z3.id};
  *data1.y.axis = {z3.id};
  *data1.y.repeats = {s3};
  *data1.y.strides = {One};

  af::ascir_op::Gather gather("gather");
  gather.attr.api.compute_type = af::ComputeType::kComputeGather;
  gather.x1 = data0.y;
  gather.x2 = data1.y;
  gather.ir_attr.SetAxis(2);
  gather.ir_attr.SetNegative_index_support(false);
  gather.attr.sched.axis = {z0.id, z1.id, z3.id};
  gather.y.dtype = af::DT_FLOAT;
  *gather.y.axis = {z0.id, z1.id, z3.id};
  *gather.y.repeats = {s0, s1, s3};
  *gather.y.strides = {s1 * s3, s3, One};

  af::ascir_op::Sum sum("sum");
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.x = gather.y;
  sum.attr.sched.axis = {z0.id, z1.id, z3.id};
  sum.y.dtype = af::DT_FLOAT16;
  *sum.y.axis = {z0.id, z1.id, z3.id};
  *sum.y.repeats = {s0, s1, One};
  *sum.y.strides = {s1, One, Zero};

  af::ascir_op::Output y("y");
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;
  y.x = sum.y;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;
  y.y.dtype = af::DT_FLOAT16;
  y.ir_attr.SetIndex(0);

  Status res = optimize::autoschedule::PassRunnerHandler().RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);

  auto gather_node = graph.FindNode("gather");
  EXPECT_EQ(gather_node->attr.api.compute_type, af::ComputeType::kComputeLoad);
}

/**
 *       load0
 *         |
 *       brc0
 *         |
 *       brc1
 *      /    \
 *  store0  brc2   load1
 *            \    /
 *             add
 *              |
 *             store1
 */
TEST_F(TestOptimizerV2, ContinuesBroadcastOptimization_Brc1MultiOut) {
  af::AscGraph graph("ContinuesBroadcastOptimization");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto s3 = graph.CreateSizeVar("s3");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  af::ascir_op::Data data0("data0", graph);
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  data0.y.dtype = af::DT_FLOAT16;
  *data0.y.axis = {z0.id, z1.id, z2.id, z3.id};

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {One, One, One, s3};
  *load0.y.strides = {Zero, Zero, Zero, One};

  af::ascir_op::Broadcast brc0("brc0");
  brc0.x = load0.y;
  brc0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  brc0.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc0.y.dtype = af::DT_FLOAT16;
  *brc0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *brc0.y.repeats = {One, One, s2, s3};
  *brc0.y.strides = {Zero, Zero, s3, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = brc0.y;
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  brc1.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc1.y.dtype = af::DT_FLOAT16;
  *brc1.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *brc1.y.repeats = {One, s1, s2, s3};
  *brc1.y.strides = {Zero, s2 * s3, s3, One};

  af::ascir_op::Store store0("store0");
  store0.x = brc1.y;
  store0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.y.dtype = af::DT_FLOAT16;
  *store0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store0.y.repeats = {One, s1, s2, s3};
  *store0.y.strides = {Zero, s2 * s3, s3, One};

  af::ascir_op::Output y0("y0");
  y0.ir_attr.SetIndex(0);
  y0.x = store0.y;
  y0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y0.attr.api.type = af::ApiType::kAPITypeBuffer;
  y0.y.dtype = af::DT_FLOAT16;

  af::ascir_op::Broadcast brc2("brc2");
  brc2.x = brc1.y;
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  brc2.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc2.y.dtype = af::DT_FLOAT16;
  *brc2.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *brc2.y.repeats = {s0, s1, s2, s3};
  *brc2.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  af::ascir_op::Data data1("data1", graph);
  data1.ir_attr.SetIndex(1);
  data1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  data1.y.dtype = af::DT_FLOAT16;
  *data1.y.axis = {z0.id, z1.id, z2.id, z3.id};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.repeats = {s0, s1, s2, s3};
  *load1.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Add add("add");
  add.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  add.x1 = brc2.y;
  add.x2 = load1.y;
  *add.y.axis = {z0.id, z1.id, z2.id, z3.id};
  add.y.dtype = af::DT_FLOAT;
  *add.y.repeats = {s0, s1, s2, s3};
  *add.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  af::ascir_op::Store store1("store1");
  store1.x = add.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.y.dtype = af::DT_FLOAT16;
  *store1.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store1.y.repeats = {s0, s1, s2, s3};
  *store1.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  af::ascir_op::Output y1("y1");
  y1.ir_attr.SetIndex(1);
  y1.x = store1.y;
  y1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y1.attr.api.type = af::ApiType::kAPITypeBuffer;
  y1.y.dtype = af::DT_FLOAT16;

  Status res = optimize::autoschedule::PassRunnerHandler().RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  EXPECT_EQ(compute_graph->FindNode("brc0"), nullptr);
  EXPECT_NE(compute_graph->FindNode("brc1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc1")->GetInDataAnchor(0)->GetPeerOutAnchor(),
            compute_graph->FindNode("load0")->GetOutDataAnchor(0));
}

/**
 *       load0
 *         \
 *       brc0
 *         \
 *       brc1
 *      /    \
 *    abs   brc2   load1
 *     |      \    /
 *   brc3      add
 *     |         |
 *   brc4    store1
 *     |
 *  store0
 */
TEST_F(TestOptimizerV2, ContinuesBroadcastOptimization_MultiBrcPath_Brc1MultiOut) {
  af::AscGraph graph("ContinuesBroadcastOptimization");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto s3 = graph.CreateSizeVar("s3");
  auto s4 = graph.CreateSizeVar("s4");

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);
  auto z4 = graph.CreateAxis("z4", s4);

  af::ascir_op::Data data0("data0", graph);
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  data0.y.dtype = af::DT_FLOAT16;
  *data0.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {One, One, One, One, s4};
  *load0.y.strides = {Zero, Zero, Zero, Zero, One};

  af::ascir_op::Broadcast brc0("brc0");
  brc0.x = load0.y;
  brc0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  brc0.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc0.y.dtype = af::DT_FLOAT16;
  *brc0.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  *brc0.y.repeats = {One, One, One, s3, s4};
  *brc0.y.strides = {Zero, Zero, Zero, s4, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = brc0.y;
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  brc1.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc1.y.dtype = af::DT_FLOAT16;
  *brc1.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  *brc1.y.repeats = {One, One, s2, s3, s4};
  *brc1.y.strides = {Zero, Zero, s3 * s4, s4, One};

  af::ascir_op::Abs abs("abs");
  abs.x = brc1.y;
  abs.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs.y.dtype = af::DT_FLOAT16;
  *abs.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  *abs.y.repeats = {One, One, s2, s3, s4};
  *abs.y.strides = {Zero, Zero, s3 * s4, s4, One};

  af::ascir_op::Broadcast brc3("brc3");
  brc3.x = abs.y;
  brc3.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  brc3.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc3.y.dtype = af::DT_FLOAT16;
  *brc3.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  *brc3.y.repeats = {One, s1, s2, s3, s4};
  *brc3.y.strides = {Zero, s2 * s3 * s4, s3 * s4, s4, One};

  af::ascir_op::Broadcast brc4("brc4");
  brc4.x = brc3.y;
  brc4.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  brc4.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc4.y.dtype = af::DT_FLOAT16;
  *brc4.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  *brc4.y.repeats = {s0, s1, s2, s3, s4};
  *brc4.y.strides = {s1 * s2 * s3 * s4, s2 * s3 * s4, s3 * s4, s4, One};

  af::ascir_op::Store store0("store0");
  store0.x = brc4.y;
  store0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.y.dtype = af::DT_FLOAT16;
  *store0.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  *store0.y.repeats = {s0, s1, s2, s3, s4};
  *store0.y.strides = {s1 * s2 * s3 * s4, s2 * s3 * s4, s3 * s4, s4, One};

  af::ascir_op::Output y0("y0");
  y0.ir_attr.SetIndex(0);
  y0.x = store0.y;
  y0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y0.attr.api.type = af::ApiType::kAPITypeBuffer;
  y0.y.dtype = af::DT_FLOAT16;

  af::ascir_op::Broadcast brc2("brc2");
  brc2.x = brc1.y;
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  brc2.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc2.y.dtype = af::DT_FLOAT16;
  *brc2.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  *brc2.y.repeats = {One, s1, s2, s3, s4};
  *brc2.y.strides = {Zero, s2 * s3 * s4, s3 * s4, s4, One};

  af::ascir_op::Data data1("data1", graph);
  data1.ir_attr.SetIndex(1);
  data1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  data1.y.dtype = af::DT_FLOAT16;
  *data1.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.repeats = {One, s1, s2, s3, s4};
  *load1.y.strides = {Zero, s2 * s3 * s4, s3 * s4, s4, One};

  Add add("add");
  add.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  add.x1 = brc2.y;
  add.x2 = load1.y;
  *add.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  add.y.dtype = af::DT_FLOAT;
  *add.y.repeats = {One, s1, s2, s3, s4};
  *add.y.strides = {Zero, s2 * s3 * s4, s3 * s4, s4, One};

  af::ascir_op::Store store1("store1");
  store1.x = add.y;
  store1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.y.dtype = af::DT_FLOAT16;
  *store1.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id};
  *store1.y.repeats = {One, s1, s2, s3, s4};
  *store1.y.strides = {Zero, s2 * s3 * s4, s3 * s4, s4, One};

  af::ascir_op::Output y1("y1");
  y1.ir_attr.SetIndex(1);
  y1.x = store1.y;
  y1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y1.attr.api.type = af::ApiType::kAPITypeBuffer;
  y1.y.dtype = af::DT_FLOAT16;

  Status res = optimize::autoschedule::PassRunnerHandler().RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);

  // 多消费拆分解除 brc1 共享后，abs 分支链整体沉过 abs（abs 在紧凑视图上计算），
  // brc2 分支保持独立链；ContinuesBroadcast 将两条链各自折叠为单节点：
  // load0→abs→brc4→store0 与 load0→brc2→add→store1。
  EXPECT_EQ(compute_graph->FindNode("brc0"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc3"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("load0")->GetOutDataAnchor(0),
            compute_graph->FindNode("abs")->GetInDataAnchor(0)->GetPeerOutAnchor());
  EXPECT_EQ(compute_graph->FindNode("abs")->GetOutDataAnchor(0),
            compute_graph->FindNode("brc4")->GetInDataAnchor(0)->GetPeerOutAnchor());
  EXPECT_EQ(compute_graph->FindNode("load0")->GetOutDataAnchor(0),
            compute_graph->FindNode("brc2")->GetInDataAnchor(0)->GetPeerOutAnchor());
}

/**
 *         scalar (Scalar节点)
 *             |
 *           brc1
 *             |
 *           brc2
 *             |
 *           brc3
 *             |
 *      data2  |
 *        |    |
 *      load1  |
 *        |    |
 *         add
 *          |
 *        store
 *          |
 *        output
 *
 * Scalar场景：brc输入是Scalar节点（repeats为空的标量值）
 * 预期：支持scalar broadcast优化，brc节点被移除，add直接接收scalar输入
 */
TEST_F(TestOptimizerV2, ScalarBroadcastOptimization_Scalar_Support_Add) {
  af::AscGraph graph("ScalarBroadcastOptimization_Scalar_Support_Add");

  auto s0 = graph.CreateSizeVar(4);
  auto s1 = graph.CreateSizeVar(5);
  auto s2 = graph.CreateSizeVar(6);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Scalar scalar("scalar", graph);
  scalar.ir_attr.SetValue("1.0");
  scalar.y.dtype = ge::DT_FLOAT;

  Broadcast brc1("brc1");
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc1.x = scalar.y;
  *brc1.y.repeats = {af::ops::One, af::ops::One, s2};
  *brc1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::One};

  Broadcast brc2("brc2");
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc2.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc2.x = brc1.y;
  *brc2.y.axis = {z0.id, z1.id, z2.id};
  brc2.y.dtype = ge::DT_FLOAT;
  *brc2.y.repeats = {af::ops::One, s1, s2};
  *brc2.y.strides = {af::ops::Zero, s2, af::ops::One};

  Broadcast brc3("brc3");
  brc3.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc3.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc3.x = brc2.y;
  *brc3.y.axis = {z0.id, z1.id, z2.id};
  brc3.y.dtype = ge::DT_FLOAT;
  *brc3.y.repeats = {s0, s1, s2};
  *brc3.y.strides = {s1 * s2, s2, af::ops::One};

  Data data2("data2", graph);
  data2.ir_attr.SetIndex(1);
  data2.y.dtype = ge::DT_FLOAT;

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data2.y;
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, af::ops::One};

  Add add("add");
  add.attr.sched.axis = {z0.id, z1.id, z2.id};
  add.x1 = brc3.y;
  add.x2 = load1.y;
  add.y.dtype = ge::DT_FLOAT;
  *add.y.axis = {z0.id, z1.id, z2.id};
  *add.y.repeats = {s0, s1, s2};
  *add.y.strides = {s1 * s2, s2, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};

  Output output_op("output");
  output_op.ir_attr.SetIndex(0);
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;

  Status res = optimize::autoschedule::PassRunnerHandler::RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 6);
  EXPECT_EQ(compute_graph->FindNode("brc1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc3"), nullptr);
  EXPECT_NE(compute_graph->FindNode("add"), nullptr);
}

/**
 *           data
 *             |
 *           load (UbScalar: repeats={1,1,1})
 *             |
 *           brc1
 *             |
 *           brc2
 *             |
 *           brc3
 *             |
 *      data2  |
 *        |    |
 *      load1  |
 *        |    |
 *         add
 *          |
 *        store
 *          |
 *        output
 *
 * UbScalar场景：brc输入是UbScalar（通过Data+Load输入的shape为[1,1,1]的tensor）
 * 预期：不支持scalar broadcast优化，brc节点不会被移除
 */
TEST_F(TestOptimizerV2, ScalarBroadcastOptimization_UbScalar_Unsupported_Add) {
  af::AscGraph graph("ScalarBroadcastOptimization_UbScalar_Unsupported_Add");

  auto s0 = graph.CreateSizeVar(4);
  auto s1 = graph.CreateSizeVar(5);
  auto s2 = graph.CreateSizeVar(6);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data("data", graph);
  data.ir_attr.SetIndex(0);
  data.y.dtype = af::DT_FLOAT;

  Load load("load");
  load.attr.sched.axis = {z0.id, z1.id, z2.id};
  load.x = data.y;
  *load.y.axis = {z0.id, z1.id, z2.id};
  load.y.dtype = af::DT_FLOAT;
  *load.y.repeats = {af::ops::One, af::ops::One, af::ops::One};
  *load.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero};

  Broadcast brc1("brc1");
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc1.x = load.y;
  *brc1.y.axis = {z0.id, z1.id, z2.id};
  brc1.y.dtype = af::DT_FLOAT;
  *brc1.y.repeats = {af::ops::One, af::ops::One, s2};
  *brc1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::One};

  Broadcast brc2("brc2");
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc2.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc2.x = brc1.y;
  *brc2.y.axis = {z0.id, z1.id, z2.id};
  brc2.y.dtype = af::DT_FLOAT;
  *brc2.y.repeats = {af::ops::One, s1, s2};
  *brc2.y.strides = {af::ops::Zero, s2, af::ops::One};

  Broadcast brc3("brc3");
  brc3.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc3.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc3.x = brc2.y;
  *brc3.y.axis = {z0.id, z1.id, z2.id};
  brc3.y.dtype = af::DT_FLOAT;
  *brc3.y.repeats = {s0, s1, s2};
  *brc3.y.strides = {s1 * s2, s2, af::ops::One};

  Data data2("data2", graph);
  data2.ir_attr.SetIndex(1);
  data2.y.dtype = af::DT_FLOAT;

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data2.y;
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, af::ops::One};

  Add add("add");
  add.attr.sched.axis = {z0.id, z1.id, z2.id};
  add.x1 = brc3.y;
  add.x2 = load1.y;
  add.y.dtype = af::DT_FLOAT;
  *add.y.axis = {z0.id, z1.id, z2.id};
  *add.y.repeats = {s0, s1, s2};
  *add.y.strides = {s1 * s2, s2, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};

  Output output_op("output");
  output_op.ir_attr.SetIndex(0);
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;

  Status res = optimize::autoschedule::PassRunnerHandler::RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 8);
  EXPECT_EQ(compute_graph->FindNode("brc1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc2"), nullptr);
  EXPECT_NE(compute_graph->FindNode("brc3"), nullptr);
  EXPECT_NE(compute_graph->FindNode("add"), nullptr);
}

/**
 *           data
 *             |
 *           load
 *             |
 *           brc1
 *             |
 *           brc2
 *             |
 *           brc3
 *             |
 *      data2  |
 *        |    |
 *      load1  |
 *        |    |
 *       Minimum
 *          |
 *        store
 *          |
 *        output
 */
TEST_F(TestOptimizerV2, ScalarBroadcastOptimization_Scalar_Support_Min) {
  af::AscGraph graph("ScalarBroadcastOptimization_Scalar_Support_Min");

  auto s0 = graph.CreateSizeVar(4);
  auto s1 = graph.CreateSizeVar(5);
  auto s2 = graph.CreateSizeVar(6);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Scalar scalar("scalar", graph);
  scalar.ir_attr.SetValue("1.0");
  scalar.y.dtype = ge::DT_FLOAT;

  Broadcast brc1("brc1");
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc1.x = scalar.y;
  *brc1.y.axis = {z0.id, z1.id, z2.id};
  brc1.y.dtype = ge::DT_FLOAT;
  *brc1.y.repeats = {af::ops::One, af::ops::One, s2};
  *brc1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::One};

  Broadcast brc2("brc2");
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc2.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc2.x = brc1.y;
  *brc2.y.axis = {z0.id, z1.id, z2.id};
  brc2.y.dtype = ge::DT_FLOAT;
  *brc2.y.repeats = {af::ops::One, s1, s2};
  *brc2.y.strides = {af::ops::Zero, s2, af::ops::One};

  Broadcast brc3("brc3");
  brc3.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc3.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc3.x = brc2.y;
  *brc3.y.axis = {z0.id, z1.id, z2.id};
  brc3.y.dtype = ge::DT_FLOAT;
  *brc3.y.repeats = {s0, s1, s2};
  *brc3.y.strides = {s1 * s2, s2, af::ops::One};

  Data data2("data2", graph);
  data2.ir_attr.SetIndex(1);
  data2.y.dtype = ge::DT_FLOAT;

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data2.y;
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, af::ops::One};

  Minimum minimum("minimum");
  minimum.attr.sched.axis = {z0.id, z1.id, z2.id};
  minimum.x1 = brc3.y;
  minimum.x2 = load1.y;
  minimum.y.dtype = ge::DT_FLOAT;
  *minimum.y.axis = {z0.id, z1.id, z2.id};
  *minimum.y.repeats = {s0, s1, s2};
  *minimum.y.strides = {s1 * s2, s2, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = minimum.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};

  Output output_op("output");
  output_op.ir_attr.SetIndex(0);
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;

  Status res = optimize::autoschedule::PassRunnerHandler::RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 6);
  EXPECT_EQ(compute_graph->FindNode("brc1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc3"), nullptr);
  EXPECT_NE(compute_graph->FindNode("minimum"), nullptr);
}

/**
 *           data
 *             |
 *           load (UbScalar: repeats={1,1,1})
 *             |
 *           brc1
 *             |
 *           brc2
 *             |
 *           brc3
 *             |
 *      data2  |
 *        |    |
 *      load1  |
 *        |    |
 *       minimum
 *          |
 *        store
 *          |
 *        output
 *
 * UbScalar场景：brc输入是UbScalar（通过Data+Load输入的shape为[1,1,1]的tensor）
 * 预期：不支持scalar broadcast优化，brc节点不会被移除
 */
TEST_F(TestOptimizerV2, ScalarBroadcastOptimization_UbScalar_Unsupported_Min) {
  af::AscGraph graph("ScalarBroadcastOptimization_UbScalar_Unsupported_Min");

  auto s0 = graph.CreateSizeVar(4);
  auto s1 = graph.CreateSizeVar(5);
  auto s2 = graph.CreateSizeVar(6);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data("data", graph);
  data.ir_attr.SetIndex(0);
  data.y.dtype = ge::DT_FLOAT;

  Load load("load");
  load.attr.sched.axis = {z0.id, z1.id, z2.id};
  load.x = data.y;
  *load.y.axis = {z0.id, z1.id, z2.id};
  load.y.dtype = ge::DT_FLOAT;
  *load.y.repeats = {af::ops::One, af::ops::One, af::ops::One};
  *load.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero};

  Broadcast brc1("brc1");
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc1.x = load.y;
  *brc1.y.axis = {z0.id, z1.id, z2.id};
  brc1.y.dtype = ge::DT_FLOAT;
  *brc1.y.repeats = {af::ops::One, af::ops::One, s2};
  *brc1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::One};

  Broadcast brc2("brc2");
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc2.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc2.x = brc1.y;
  *brc2.y.axis = {z0.id, z1.id, z2.id};
  brc2.y.dtype = ge::DT_FLOAT;
  *brc2.y.repeats = {af::ops::One, s1, s2};
  *brc2.y.strides = {af::ops::Zero, s2, af::ops::One};

  Broadcast brc3("brc3");
  brc3.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc3.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc3.x = brc2.y;
  *brc3.y.axis = {z0.id, z1.id, z2.id};
  brc3.y.dtype = ge::DT_FLOAT;
  *brc3.y.repeats = {s0, s1, s2};
  *brc3.y.strides = {s1 * s2, s2, af::ops::One};

  Data data2("data2", graph);
  data2.ir_attr.SetIndex(1);
  data2.y.dtype = ge::DT_FLOAT;

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data2.y;
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, af::ops::One};

  Minimum minimum("minimum");
  minimum.attr.sched.axis = {z0.id, z1.id, z2.id};
  minimum.x1 = brc3.y;
  minimum.x2 = load1.y;
  minimum.y.dtype = ge::DT_FLOAT;
  *minimum.y.axis = {z0.id, z1.id, z2.id};
  *minimum.y.repeats = {s0, s1, s2};
  *minimum.y.strides = {s1 * s2, s2, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = minimum.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};

  Output output_op("output");
  output_op.ir_attr.SetIndex(0);
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;

  Status res = optimize::autoschedule::PassRunnerHandler::RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  // UbScalar场景：不支持scalar broadcast优化，brc节点保留
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 8);
  EXPECT_EQ(compute_graph->FindNode("brc1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc2"), nullptr);
  EXPECT_NE(compute_graph->FindNode("brc3"), nullptr);
  EXPECT_NE(compute_graph->FindNode("minimum"), nullptr);
}

/**
 *           data
 *             |
 *           load
 *             |
 *           brc1
 *             |
 *           brc2
 *             |
 *           brc3
 *             |
 *      data2  |
 *        |    |
 *      load1  |
 *        |    |
 *       maximum
 *          |
 *        store
 *          |
 *        output
 */
TEST_F(TestOptimizerV2, ScalarBroadcastOptimization_Scalar_Support_Max) {
  af::AscGraph graph("ScalarBroadcastOptimization_Scalar_Support_Max");

  auto s0 = graph.CreateSizeVar(4);
  auto s1 = graph.CreateSizeVar(5);
  auto s2 = graph.CreateSizeVar(6);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Scalar scalar("scalar", graph);
  scalar.ir_attr.SetValue("1.0");
  scalar.y.dtype = ge::DT_FLOAT;

  Broadcast brc1("brc1");
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc1.x = scalar.y;
  *brc1.y.axis = {z0.id, z1.id, z2.id};
  brc1.y.dtype = ge::DT_FLOAT;
  *brc1.y.repeats = {af::ops::One, af::ops::One, s2};
  *brc1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::One};

  Broadcast brc2("brc2");
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc2.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc2.x = brc1.y;
  *brc2.y.axis = {z0.id, z1.id, z2.id};
  brc2.y.dtype = ge::DT_FLOAT;
  *brc2.y.repeats = {af::ops::One, s1, s2};
  *brc2.y.strides = {af::ops::Zero, s2, af::ops::One};

  Broadcast brc3("brc3");
  brc3.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc3.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc3.x = brc2.y;
  *brc3.y.axis = {z0.id, z1.id, z2.id};
  brc3.y.dtype = ge::DT_FLOAT;
  *brc3.y.repeats = {s0, s1, s2};
  *brc3.y.strides = {s1 * s2, s2, af::ops::One};

  Data data2("data2", graph);
  data2.ir_attr.SetIndex(1);
  data2.y.dtype = ge::DT_FLOAT;

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data2.y;
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, af::ops::One};

  Maximum maximum("maximum");
  maximum.attr.sched.axis = {z0.id, z1.id, z2.id};
  maximum.x1 = brc3.y;
  maximum.x2 = load1.y;
  maximum.y.dtype = ge::DT_FLOAT;
  *maximum.y.axis = {z0.id, z1.id, z2.id};
  *maximum.y.repeats = {s0, s1, s2};
  *maximum.y.strides = {s1 * s2, s2, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = maximum.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};

  Output output_op("output");
  output_op.ir_attr.SetIndex(0);
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;

  Status res = optimize::autoschedule::PassRunnerHandler::RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 6);
  EXPECT_EQ(compute_graph->FindNode("brc1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc3"), nullptr);
  EXPECT_NE(compute_graph->FindNode("maximum"), nullptr);
}

/**
 *           data
 *             |
 *           load (UbScalar: repeats={1,1,1})
 *             |
 *           brc1
 *             |
 *           brc2
 *             |
 *           brc3
 *             |
 *      data2  |
 *        |    |
 *      load1  |
 *        |    |
 *       maximum
 *          |
 *        store
 *          |
 *        output
 *
 * UbScalar场景：brc输入是UbScalar（通过Data+Load输入的shape为[1,1,1]的tensor）
 * 预期：不支持scalar broadcast优化，brc节点不会被移除
 */
TEST_F(TestOptimizerV2, ScalarBroadcastOptimization_UbScalar_Unsupported_Max) {
  af::AscGraph graph("ScalarBroadcastOptimization_UbScalar_Unsupported_Max");

  auto s0 = graph.CreateSizeVar(4);
  auto s1 = graph.CreateSizeVar(5);
  auto s2 = graph.CreateSizeVar(6);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data("data", graph);
  data.ir_attr.SetIndex(0);
  data.y.dtype = ge::DT_FLOAT;

  Load load("load");
  load.attr.sched.axis = {z0.id, z1.id, z2.id};
  load.x = data.y;
  *load.y.axis = {z0.id, z1.id, z2.id};
  load.y.dtype = ge::DT_FLOAT;
  *load.y.repeats = {af::ops::One, af::ops::One, af::ops::One};
  *load.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::Zero};

  Broadcast brc1("brc1");
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc1.x = load.y;
  *brc1.y.axis = {z0.id, z1.id, z2.id};
  brc1.y.dtype = ge::DT_FLOAT;
  *brc1.y.repeats = {af::ops::One, af::ops::One, s2};
  *brc1.y.strides = {af::ops::Zero, af::ops::Zero, af::ops::One};

  Broadcast brc2("brc2");
  brc2.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc2.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc2.x = brc1.y;
  *brc2.y.axis = {z0.id, z1.id, z2.id};
  brc2.y.dtype = ge::DT_FLOAT;
  *brc2.y.repeats = {af::ops::One, s1, s2};
  *brc2.y.strides = {af::ops::Zero, s2, af::ops::One};

  Broadcast brc3("brc3");
  brc3.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc3.attr.api.compute_type = ComputeType::kComputeBroadcast;
  brc3.x = brc2.y;
  *brc3.y.axis = {z0.id, z1.id, z2.id};
  brc3.y.dtype = ge::DT_FLOAT;
  *brc3.y.repeats = {s0, s1, s2};
  *brc3.y.strides = {s1 * s2, s2, af::ops::One};

  Data data2("data2", graph);
  data2.ir_attr.SetIndex(1);
  data2.y.dtype = ge::DT_FLOAT;

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data2.y;
  load1.y.dtype = ge::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, af::ops::One};

  Maximum maximum("maximum");
  maximum.attr.sched.axis = {z0.id, z1.id, z2.id};
  maximum.x1 = brc3.y;
  maximum.x2 = load1.y;
  maximum.y.dtype = ge::DT_FLOAT;
  *maximum.y.axis = {z0.id, z1.id, z2.id};
  *maximum.y.repeats = {s0, s1, s2};
  *maximum.y.strides = {s1 * s2, s2, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = maximum.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};

  Output output_op("output");
  output_op.ir_attr.SetIndex(0);
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;

  Status res = optimize::autoschedule::PassRunnerHandler::RunPasses(graph);
  EXPECT_EQ(res, af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  // UbScalar场景：不支持scalar broadcast优化，brc节点保留
  EXPECT_EQ(compute_graph->GetAllNodesSize(), 8);
  EXPECT_EQ(compute_graph->FindNode("brc1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("brc2"), nullptr);
  EXPECT_NE(compute_graph->FindNode("brc3"), nullptr);
  EXPECT_NE(compute_graph->FindNode("maximum"), nullptr);
}

/**
 *           data0
 *             |
 *           load0
 *             |
 *         broadcast
 *             |
 *            store
 *              |
 *           output
 */
TEST_F(TestOptimizerV2, NddmaCaseBrcOutputWithSingleRef) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {One, One};
  *load0.y.repeats = {One, One};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 2);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_B0Y0");
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");
}

namespace {
// 判断调度结果中是否存在NddmaTemplate生成的图(名字以_nddma结尾, 排除_load_to_nddma后缀)
bool HasNddmaSuffixedGraph(const std::vector<autoschedule::AutoScheduleOutput> &impl_graphs) {
  for (const auto &impl_graph : impl_graphs) {
    const std::string name = impl_graph.scheduled_graph.GetName();
    if (name.size() >= 6U && name.compare(name.size() - 6U, 6U, "_nddma") == 0U &&
        name.find("_load_to_nddma") == std::string::npos) {
      return true;
    }
  }
  return false;
}
}  // namespace

// slice load: GM向量化轴非连续, 尾轴连续且尾轴字节数(256*4)超过128B, 保持Load不转Nddma
TEST_F(TestOptimizerV2, SliceLoadKeepsLoadWhenTailContinuousAndLarge) {
  af::AscGraph graph("slice_to_nddma");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(256);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(512), af::ops::One};  // 512 != 256, GM向量化轴非连续
  *load0.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = load0.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {af::Symbol(512), af::ops::One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_FALSE(impl_graphs.empty());
  EXPECT_FALSE(HasNddmaSuffixedGraph(impl_graphs));
}

// slice load: GM向量化轴非连续, 尾轴连续但尾轴字节数(8*4)不超过128B, 转为Nddma
TEST_F(TestOptimizerV2, SliceLoadConvertsToNddmaWhenTailSmall) {
  af::AscGraph graph("slice_to_nddma");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(16), af::ops::One};  // 16 != 64, GM向量化轴非连续
  *load0.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = load0.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {af::Symbol(16), af::ops::One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_TRUE(HasNddmaSuffixedGraph(impl_graphs));
}

TEST_F(TestOptimizerV2, LargeTailBrcToNddmaLowScoreFunc) {
  af::AscGraph graph("gen_nddma");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(2012);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_B0Y0");
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0Y1");
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[2].scheduled_graph);
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  return -1;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, LargeTailBrcToNddmaLowScoreFunc_Dynaminc) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_B0Y0");
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0Y1");
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[2].scheduled_graph);
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  const auto tail_size = static_cast<int64_t>((4 * tiling_data.__AUTOFUSE_GROUP_TILING_DATA__.s1));\n"
      "  if (tail_size > 4096) { return -1; }\n"
      "  return 0;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, NddmaScoreFuncTailAxisSplitted_Dynamic) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  ASSERT_EQ(impl_graphs.size(), 4);
  // B0Y1 的尾轴 z1 被 TileSplit，nddma 输出尾轴为求解变量 z1t_size，即打分 bug 场景
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[3].scheduled_graph);
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  const auto tail_size = static_cast<int64_t>((4 * tiling_data.__AUTOFUSE_GROUP_TILING_DATA__.s1));\n"
      "  if (tail_size > 4096) { return -1; }\n"
      "  return 0;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, NddmaScoreFuncTailAxisSplitted_Static) {
  af::AscGraph graph("gen_nddma");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(2012);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  ASSERT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[3].scheduled_graph);
  // 原始尾轴 2012 * 4B = 8048B > 4096B，case2 应打低分；修复前因 z1t_size 非常量恒打 0
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  return -1;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, NddmaScoreFuncTailAxisOverflow_Static) {
  af::AscGraph graph("gen_nddma");
  auto s0 = graph.CreateSizeVar(64);
  // 尾轴 2^30 * 4B = 2^32，旧实现先截断到 uint32 再乘法会回绕为 0
  auto s1 = graph.CreateSizeVar(1LL << 30);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  ASSERT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[3].scheduled_graph);
  // 真实尾轴字节数 2^32 > 4096B，case2 应打低分
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  return -1;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, NddmaScoreFuncTailAxisBacktrackFallback) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  ASSERT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  // 破坏 nddma 节点输出尾轴 id，使回溯失败，验证回退到 repeats.back() 的既有行为
  auto &sched_graph = impl_graphs[3].scheduled_graph;
  bool corrupted = false;
  for (auto node : sched_graph.GetAllNodes()) {
    if (node->attr.type == "Nddma") {
      node->outputs[0].attr.axis.back() = -1;
      corrupted = true;
      break;
    }
  }
  ASSERT_TRUE(corrupted);

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, sched_graph);
  EXPECT_NE(score_func.find("tiling_data.__AUTOFUSE_GROUP_TILING_DATA__.z1t_size"), std::string::npos);
  EXPECT_EQ(score_func.find("tiling_data.__AUTOFUSE_GROUP_TILING_DATA__.s1"), std::string::npos);
}

TEST_F(TestOptimizerV2, LoadBrcToNddmaAlignLowScoreFunc) {
  const auto dtype = af::DT_FLOAT16;
  af::AscGraph graph("gen_nddma");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = dtype;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = dtype;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = dtype;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = dtype;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = dtype;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_B0Y0");
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0Y1");
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[2].scheduled_graph);
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  return -1;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, LoadBrcToNddmaAlignLowScoreFunc_NotContinue) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(32);
  auto s1 = graph.CreateSizeVar(64);
  auto s2 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {af::Symbol(0), af::Symbol(128), af::Symbol(1)};
  *load0.y.repeats = {af::Symbol(1), s1, s2};
  *load0.y.vectorized_axis = {z0.id, z1.id, z2.id};
  *load0.y.vectorized_strides = {af::Symbol(0), af::Symbol(128), af::Symbol(1)};

  Broadcast brc("brc");
  brc.x = load0.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  *brc.y.axis = {z0.id, z2.id, z1.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.strides = {s1 * af::Symbol(128), af::Symbol(128), One};
  *brc.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = brc.y;
  *store_op.y.axis = {z0.id, z2.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * af::Symbol(128), af::Symbol(128), One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();

  EXPECT_EQ(impl_graphs.size(), 5);
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[3].scheduled_graph);
  const auto res = "";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, LoadBrcToNddmaAlignScoreFunc_Dynamic) {
  const auto dtype = af::DT_FLOAT16;
  af::AscGraph graph("gen_nddma");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = dtype;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = dtype;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = dtype;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = dtype;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = dtype;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_B0Y0");
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0Y1");
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[2].scheduled_graph);
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  const auto tail_size = static_cast<int64_t>((2 * tiling_data.__AUTOFUSE_GROUP_TILING_DATA__.s1));\n"
      "  if (tail_size % 32 == 0) { return -1; }\n"
      "  if (tail_size > 4096) { return -1; }\n"
      "  return 0;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, LoadBrcToNddmaNotAlignHighScoreFunc) {
  const auto dtype = af::DT_FLOAT16;
  af::AscGraph graph("gen_nddma");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(31);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = dtype;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = dtype;
  *load0.y.strides = {af::Symbol(1), af::Symbol(0)};
  *load0.y.repeats = {s0, af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = dtype;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = dtype;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = dtype;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_B0Y0");
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0Y1");
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[2].scheduled_graph);
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  return 0;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, LoadBrcToNddmaHighScoreFunc_Dynamic) {
  const auto dtype = af::DT_FLOAT;
  af::AscGraph graph("gen_nddma");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = dtype;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = dtype;
  *load0.y.strides = {af::Symbol(0), af::Symbol(1)};
  *load0.y.repeats = {af::Symbol(1), s1};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = dtype;
  *broadcast.y.strides = {s1, One};
  *broadcast.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = dtype;
  *store_op.y.strides = {s1, One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = dtype;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 3);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_B0Y0");
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0Y1");
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");

  const auto nddma_template = af::ComGraphMakeUnique<NddmaTemplate>();
  const auto score_func = nddma_template->GetScoreFunc(graph, impl_graphs[2].scheduled_graph);
  const auto res =
      "int32_t CalcScore(const AutofuseTilingData &tiling_data) {\n"
      "  const auto tail_size = static_cast<int64_t>((4 * tiling_data.__AUTOFUSE_GROUP_TILING_DATA__.s1));\n"
      "  return 0;\n"
      "}\n";
  EXPECT_EQ(score_func, res);
}

TEST_F(TestOptimizerV2, NddmaCaseTranspose10OutputWithSingleRef) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, One};
  *load0.y.repeats = {s0, s1};

  Transpose transpose("transpose");
  transpose.x = load0.y;
  transpose.attr.sched.axis = {z0.id, z1.id};
  *transpose.y.axis = {z1.id, z0.id};
  transpose.y.dtype = af::DT_FLOAT;
  *transpose.y.strides = {s0, One};
  *transpose.y.repeats = {s1, s0};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = transpose.y;
  *store_op.y.axis = {z1.id, z0.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s0, One};
  *store_op.y.repeats = {s1, s0};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 2);
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0X1Y0_nddma");
}

TEST_F(TestOptimizerV2, NddmaCaseTranspose021OutputWithSingleRef) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(32);
  auto s1 = graph.CreateSizeVar(64);
  auto s2 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1 * s2, s2, One};
  *load0.y.repeats = {s0, s1, s2};

  Transpose transpose("transpose");
  transpose.x = load0.y;
  transpose.attr.sched.axis = {z0.id, z1.id, z2.id};
  *transpose.y.axis = {z0.id, z2.id, z1.id};
  transpose.y.dtype = af::DT_FLOAT;
  *transpose.y.strides = {s2 * s1, s1, One};
  *transpose.y.repeats = {s0, s2, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = transpose.y;
  *store_op.y.axis = {z0.id, z2.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s2 * s1, s1, One};
  *store_op.y.repeats = {s0, s2, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "gen_nddma_B0X2Y0_nddma");
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0X2Y1_nddma");
}

TEST_F(TestOptimizerV2, LoadBrcTransposeCase) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {One, One};
  *load0.y.strides = {Zero, Zero};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.repeats = {s0, s1};
  *broadcast.y.strides = {s1, One};

  Transpose transpose("transpose");
  transpose.x = broadcast.y;
  transpose.attr.sched.axis = {z0.id, z1.id};
  *transpose.y.axis = {z1.id, z0.id};
  transpose.y.dtype = af::DT_FLOAT;
  *transpose.y.strides = {s0, One};
  *transpose.y.repeats = {s1, s0};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = transpose.y;
  *store_op.y.axis = {z1.id, z0.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s0, One};
  *store_op.y.repeats = {s1, s0};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 2);
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0X1Y0_nddma");
}

TEST_F(TestOptimizerV2, LoadCastBrcCase) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(256);
  auto s1 = graph.CreateSizeVar(50);
  auto s2 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Data data1("data1", graph);
  data1.y.dtype = af::DT_UINT8;
  data1.ir_attr.SetIndex(1);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1, s2};
  *load0.y.strides = {s1 * s2, s2, One};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = af::DT_UINT8;
  *load1.y.repeats = {s0, s1, One};
  *load1.y.strides = {s1, One, Zero};

  Cast cast1("cast1");
  cast1.x = load1.y;
  cast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *cast1.y.axis = {z0.id, z1.id, z2.id};
  cast1.y.dtype = af::DT_FLOAT;
  *cast1.y.repeats = {s0, s1, One};
  *cast1.y.strides = {s1, One, Zero};

  Broadcast broadcast1("broadcast1");
  broadcast1.x = cast1.y;
  broadcast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *broadcast1.y.axis = {z0.id, z1.id, z2.id};
  broadcast1.y.dtype = af::DT_FLOAT;
  *broadcast1.y.repeats = {s0, s1, s2};
  *broadcast1.y.strides = {s1 * s2, s2, One};

  Mul mul0("mul0");
  mul0.attr.sched.axis = {z0.id, z1.id, z2.id};
  mul0.x1 = load0.y;
  mul0.x2 = broadcast1.y;
  mul0.y.dtype = af::DT_FLOAT;
  *mul0.y.axis = {z0.id, z1.id, z2.id};
  *mul0.y.repeats = {s0, s1, s2};
  *mul0.y.strides = {s1 * s2, s2, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = mul0.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  EXPECT_EQ(autoschedule.DoAutoSchedule(), af::SUCCESS);
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "gen_nddma_B0Y0_nddma");
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0Y1_nddma");
}

TEST_F(TestOptimizerV2, LoadCastAndTailAxisBrcCase) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(256);
  auto s1 = graph.CreateSizeVar(50);
  auto s2 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Data data1("data1", graph);
  data1.y.dtype = af::DT_UINT8;
  data1.ir_attr.SetIndex(1);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1, One};
  *load0.y.strides = {s1, One, Zero};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = af::DT_UINT8;
  *load1.y.repeats = {s0, One, One};
  *load1.y.strides = {One, Zero, Zero};

  Cast cast1("cast1");
  cast1.x = load1.y;
  cast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *cast1.y.axis = {z0.id, z1.id, z2.id};
  cast1.y.dtype = af::DT_FLOAT;
  *cast1.y.repeats = {s0, One, One};
  *cast1.y.strides = {One, Zero, Zero};

  Broadcast broadcast1("broadcast1");
  broadcast1.x = cast1.y;
  broadcast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *broadcast1.y.axis = {z0.id, z1.id, z2.id};
  broadcast1.y.dtype = af::DT_FLOAT;
  *broadcast1.y.repeats = {s0, s1, One};
  *broadcast1.y.strides = {s1, One, Zero};

  Mul mul0("mul0");
  mul0.attr.sched.axis = {z0.id, z1.id, z2.id};
  mul0.x1 = load0.y;
  mul0.x2 = broadcast1.y;
  mul0.y.dtype = af::DT_FLOAT;
  *mul0.y.axis = {z0.id, z1.id, z2.id};
  *mul0.y.repeats = {s0, s1, One};
  *mul0.y.strides = {s1, One, Zero};

  Broadcast broadcast2("broadcast2");
  broadcast2.x = mul0.y;
  broadcast2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *broadcast2.y.axis = {z0.id, z1.id, z2.id};
  broadcast2.y.dtype = af::DT_FLOAT;
  *broadcast2.y.repeats = {s0, s1, s2};
  *broadcast2.y.strides = {s1 * s2, s2, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = broadcast2.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[3].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 1) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Nddma");
    }
    if (node->GetOpDesc()->GetId() == 2) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Cast");
    }
  }
}

TEST_F(TestOptimizerV2, LoadCastBrcTransposeCase) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {One, One};
  *load0.y.strides = {Zero, Zero};

  Cast cast1("cast1");
  cast1.x = load0.y;
  cast1.attr.sched.axis = {z0.id, z1.id};
  *cast1.y.axis = {z0.id, z1.id};
  cast1.y.dtype = af::DT_FLOAT16;
  *cast1.y.repeats = {One, One};
  *cast1.y.strides = {Zero, Zero};

  Broadcast broadcast("broadcast");
  broadcast.x = cast1.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT16;
  *broadcast.y.repeats = {s0, s1};
  *broadcast.y.strides = {s1, One};

  Transpose transpose("transpose");
  transpose.x = broadcast.y;
  transpose.attr.sched.axis = {z0.id, z1.id};
  *transpose.y.axis = {z1.id, z0.id};
  transpose.y.dtype = af::DT_FLOAT16;
  *transpose.y.repeats = {s1, s0};
  *transpose.y.strides = {s0, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = transpose.y;
  *store_op.y.axis = {z1.id, z0.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s1, s0};
  *store_op.y.strides = {s0, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 2);
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0X1Y0_nddma");
}

TEST_F(TestOptimizerV2, LoadCastTransposeCase) {
  af::AscGraph graph("gen_nddma");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT16;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT16;
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, One};

  Cast cast1("cast1");
  cast1.x = load0.y;
  cast1.attr.sched.axis = {z0.id, z1.id};
  *cast1.y.axis = {z0.id, z1.id};
  cast1.y.dtype = af::DT_FLOAT;
  *cast1.y.repeats = {s0, s1};
  *cast1.y.strides = {s1, One};

  Transpose transpose("transpose");
  transpose.x = cast1.y;
  transpose.attr.sched.axis = {z0.id, z1.id};
  *transpose.y.axis = {z1.id, z0.id};
  transpose.y.dtype = af::DT_FLOAT;
  *transpose.y.repeats = {s1, s0};
  *transpose.y.strides = {s0, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = transpose.y;
  *store_op.y.axis = {z1.id, z0.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s1, s0};
  *store_op.y.strides = {s0, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(5);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 2);
  EXPECT_EQ(impl_graphs[1].scheduled_graph.GetName(), "gen_nddma_B0X1Y0_nddma");
  for (auto node : impl_graphs[1].scheduled_graph.GetAllNodes()) {
    if (node->GetType() == "Nddma") {
      EXPECT_EQ(att::Str(node->outputs[0].attr.vectorized_strides[0]), "(16 * Ceiling((Rational(1 , 16) * z0t_size)))");
    }
    if (node->GetType() == att::kCast) {
      EXPECT_EQ(att::Str(node->outputs[0].attr.vectorized_strides[0]), "(8 * Ceiling((Rational(1 , 8) * z0t_size)))");
    }
  }
}

TEST_F(TestOptimizerV2, LoadGEWhereTransposeCase) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(41);
  auto s1 = graph.CreateSizeVar(54);
  auto s2 = graph.CreateSizeVar(38);
  auto s3 = graph.CreateSizeVar(55);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1, s2, s3};
  *load0.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.repeats = {s0, s1, s2, s3};
  *load1.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Ge ge("ge");
  ge.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  ge.x1 = load0.y;
  ge.x2 = load1.y;
  *ge.y.axis = {z0.id, z1.id, z2.id, z3.id};
  ge.y.dtype = af::DT_UINT8;
  *ge.y.repeats = {s0, s1, s2, s3};
  *ge.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Where where("where");
  where.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  where.x1 = ge.y;
  where.x2 = load0.y;
  where.x3 = load1.y;
  *where.y.axis = {z0.id, z1.id, z2.id, z3.id};
  where.y.dtype = af::DT_FLOAT;
  *where.y.repeats = {s0, s1, s2, s3};
  *where.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Transpose transpose("transpose");
  transpose.x = where.y;
  transpose.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *transpose.y.axis = {z0.id, z3.id, z1.id, z2.id};
  transpose.y.dtype = af::DT_FLOAT;
  *transpose.y.repeats = {s0, s3, s1, s2};
  *transpose.y.strides = {s3 * s1 * s2, s1 * s2, s2, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  store_op.x = transpose.y;
  *store_op.y.axis = {z0.id, z3.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s3, s1, s2};
  *store_op.y.strides = {s3 * s1 * s2, s1 * s2, s2, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 6);
  EXPECT_EQ(impl_graphs[3].scheduled_graph.GetName(), "gen_nddma_B0X3Y0_nddma");
  for (auto node : impl_graphs[3].scheduled_graph.GetAllNodes()) {
    if (node->GetType() == "Nddma") {
      // 次内维行距图级垫整：z2 轴 38 -> Align(38, 8)=40（fp32 粒度），外层 z1(54)*40=2160
      EXPECT_EQ(att::Str(node->outputs[0].attr.vectorized_strides[0]), "(2160 * z3t_size)");
    }
    if (node->GetType() == att::kGe) {
      // GE(uint8) 垫整粒度 32：z2 轴 38 -> Align(38, 32)=64，外层 z1(54)*64=3456
      EXPECT_EQ(att::Str(node->outputs[0].attr.vectorized_strides[0]), "(3456 * z3t_size)");
    }
  }
}

TEST_F(TestOptimizerV2, LoadCastBrcMulMinCase) {
  af::AscGraph graph("nddma_alignment");

  auto s0 = graph.CreateSizeVar(256);
  auto s1 = graph.CreateSizeVar(50);
  auto s2 = graph.CreateSizeVar(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Data data1("data1", graph);
  data1.y.dtype = af::DT_UINT8;
  data1.ir_attr.SetIndex(1);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1, s2};
  *load0.y.strides = {s1 * s2, s2, One};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = af::DT_UINT8;
  *load1.y.repeats = {s0, s1, One};
  *load1.y.strides = {s1, One, Zero};

  Cast cast1("cast1");
  cast1.x = load1.y;
  cast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *cast1.y.axis = {z0.id, z1.id, z2.id};
  cast1.y.dtype = af::DT_FLOAT;
  *cast1.y.repeats = {s0, s1, One};
  *cast1.y.strides = {s1, One, Zero};

  Broadcast broadcast1("broadcast1");
  broadcast1.x = cast1.y;
  broadcast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *broadcast1.y.axis = {z0.id, z1.id, z2.id};
  broadcast1.y.dtype = af::DT_FLOAT;
  *broadcast1.y.repeats = {s0, s1, s2};
  *broadcast1.y.strides = {s1 * s2, s2, One};

  Mul mul0("mul0");
  mul0.attr.sched.axis = {z0.id, z1.id, z2.id};
  mul0.x1 = load0.y;
  mul0.x2 = broadcast1.y;
  mul0.y.dtype = af::DT_FLOAT;
  *mul0.y.axis = {z0.id, z1.id, z2.id};
  *mul0.y.repeats = {s0, s1, s2};
  *mul0.y.strides = {s1 * s2, s2, One};

  Min min0("min0");
  min0.attr.sched.axis = {z0.id, z1.id, z2.id};
  min0.x = mul0.y;
  min0.y.dtype = af::DT_FLOAT;
  *min0.y.axis = {z0.id, z1.id, z2.id};
  *min0.y.repeats = {One, s1, s2};
  *min0.y.strides = {Zero, s2, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = min0.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {One, s1, s2};
  *store_op.y.strides = {Zero, s2, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  EXPECT_EQ(autoschedule.DoAutoSchedule(), af::SUCCESS);
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[2].scheduled_graph.GetName(), "nddma_alignment_B0Y1R0_load_to_nddma");
}

static bool IsLoadToNddmaBroadcastMerged(const ascir::ImplGraph &impl_graph) {
  const auto merged_load = impl_graph.FindNode("load1");
  return merged_load != nullptr && merged_load->GetType() == "Nddma" && impl_graph.FindNode("broadcast1") == nullptr;
}

TEST_F(TestOptimizerV2, LoadToNddmaCase) {
  af::AscGraph graph("gen_transpose_load");

  auto s0 = graph.CreateSizeVar(129);
  auto s1 = graph.CreateSizeVar(32);
  auto s2 = graph.CreateSizeVar(32);
  auto s3 = graph.CreateSizeVar(68);

  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.ir_attr.SetIndex(1);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1, s2, s3};
  *load0.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.repeats = {s0, s1, s2, One};
  *load1.y.strides = {s1 * s2, s2, One, Zero};

  Broadcast broadcast1("broadcast1");
  broadcast1.x = load1.y;
  broadcast1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  *broadcast1.y.axis = {z0.id, z1.id, z2.id, z3.id};
  broadcast1.y.dtype = af::DT_FLOAT;
  *broadcast1.y.repeats = {s0, s1, s2, s3};
  *broadcast1.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Mul mul0("mul0");
  mul0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  mul0.x1 = load0.y;
  mul0.x2 = broadcast1.y;
  mul0.y.dtype = af::DT_FLOAT;
  *mul0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *mul0.y.repeats = {s0, s1, s2, s3};
  *mul0.y.strides = {s1 * s2 * s3, s2 * s3, s3, One};

  Sum sum0("sum0");
  sum0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  sum0.x = mul0.y;
  sum0.y.dtype = af::DT_FLOAT;
  *sum0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *sum0.y.repeats = {s0, One, One, s3};
  *sum0.y.strides = {s3, Zero, Zero, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  store_op.x = sum0.y;
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  *store_op.y.repeats = {s0, One, One, s3};
  *store_op.y.strides = {s3, Zero, Zero, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  bool ret = false;
  for (long unsigned int i = 0; i < impl_graphs.size(); i++) {
    size_t pos = impl_graphs[i].scheduled_graph.GetName().find("load_to_nddma");
    if (pos != std::string::npos) {
      ret = ret || IsLoadToNddmaBroadcastMerged(impl_graphs[i].scheduled_graph);
    }
  }
  EXPECT_EQ(ret, true);
}

TEST_F(TestOptimizerV2, LoadCastStoreCase) {
  af::AscGraph graph("gen_nddma");

  auto s0 = graph.CreateSizeVar(256);
  auto s1 = graph.CreateSizeVar(50);
  auto s2 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Data data1("data1", graph);
  data1.y.dtype = af::DT_UINT8;
  data1.ir_attr.SetIndex(1);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1, s2};
  *load0.y.strides = {s1 * s2, s2, One};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = af::DT_UINT8;
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};

  Cast cast1("cast1");
  cast1.x = load1.y;
  cast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *cast1.y.axis = {z0.id, z1.id, z2.id};
  cast1.y.dtype = af::DT_FLOAT;
  *cast1.y.repeats = {s0, s1, s2};
  *cast1.y.strides = {s1 * s2, s2, One};

  Mul mul0("mul0");
  mul0.attr.sched.axis = {z0.id, z1.id, z2.id};
  mul0.x1 = load0.y;
  mul0.x2 = cast1.y;
  mul0.y.dtype = af::DT_FLOAT;
  *mul0.y.axis = {z0.id, z1.id, z2.id};
  *mul0.y.repeats = {s0, s1, s2};
  *mul0.y.strides = {s1 * s2, s2, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = mul0.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  EXPECT_EQ(Optimizer::MergeContinuousAxis(graph), af::SUCCESS);

  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  ASSERT_EQ(autoschedule.DoAutoSchedule(), af::SUCCESS);
  EXPECT_EQ(impl_graphs.size(), 1);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_B0Y0");
}

TEST_F(TestOptimizerV2, LoadOpSequenceAdjustCase1) {
  af::AscGraph graph("reorder_load_op");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  af::ascir_op::Abs abs("abs");
  graph.AddNode(abs);
  abs.x = load0.y;
  abs.attr.sched.axis = {z0.id, z1.id};
  abs.y.dtype = af::DT_FLOAT16;
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {s0, s1};
  *abs.y.strides = {s1, One};
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.ir_attr.SetIndex(3);

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.strides = {af::ops::One, af::ops::One};
  *load1.y.repeats = {af::ops::One, af::ops::One};

  Broadcast broadcast("broadcast");
  broadcast.x = load1.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, af::ops::One};
  *broadcast.y.repeats = {s0, s1};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id};
  add_op.x1 = abs.y;
  add_op.x2 = broadcast.y;
  add_op.y.dtype = af::DT_FLOAT16;
  *add_op.y.axis = {z0.id, z1.id};
  *add_op.y.strides = {s1, af::ops::One};
  *add_op.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  for (const auto &node : graph.GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 3) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Data");
    }
  }

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  std::set<std::string> supported_types = {"Data", "Output", "VectorFunc", "Load", "Store", "Nddma"};
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    EXPECT_TRUE(supported_types.count(node->GetType()) > 0UL);
  }
}

TEST_F(TestOptimizerV2, ReduceFuseWithBrc) {
  auto s0 = Sym(128);
  auto s1 = Sym(112);
  auto s2 = Sym(256);
  auto s3 = Sym(3);

  // data0 [128,112,256,3] FP16 -> load0 -> cast0 (FP16->FP32)
  // data1 [128,112,256,1] FP16 -> load1 -> cast1 (FP16->FP32) -> brc (broadcast 轴3 to 3)
  // div(cast0, brc) -> reduce_max(axes=[0,1,3]) -> cast2 (FP32->FP16) -> store -> out1
  auto graph = AscGraphBuilder("test")
                   .Loops({s0, s1, s2, s3})
                   // 第一个输入路径：data0(index=0, FP16)
                   .Data("data0", 0, af::DT_FLOAT16)
                   .Load("load0", "data0")
                   .Cast("cast0", "load0", af::DT_FLOAT)
                   // 第二个输入路径：data1(index=1, FP16)，需要broadcast
                   .Data("data1", 1, af::DT_FLOAT16)
                   .Load("load1", "data1", {s0, s1, s2, af::sym::kSymbolOne},
                         {s1 * s2, s2, af::sym::kSymbolOne, af::sym::kSymbolZero})
                   .Cast("cast1", "load1", af::DT_FLOAT)
                   .Broadcast("brc", "cast1", {3})
                   .Op<af::ascir_op::TrueDiv>("div", {"cast0", "brc"})
                   .Max("max", "div", {0, 1, 3})
                   // Cast 回 FP16
                   .Cast("cast2", "max", af::DT_FLOAT16)
                   // Store -> Output(index=0)
                   .Store("store", "cast2")
                   .Output("out1", "store", 0)
                   .Build();

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), af::SUCCESS);
}

TEST_F(TestOptimizerV2, ReduceSumCrossScopeBroadcastAddMergesContinuousInnerAxes) {
  auto full_graph = BuildReduceSumCrossScopeGraph("reduce_sum_cross_scope", true);
  auto reduce_only_graph = BuildReduceSumCrossScopeGraph("reduce_sum_only", false);
  auto non_contiguous_graph = BuildReduceSumCrossScopeGraph("reduce_sum_non_contiguous", true, false);
  ascir::FusedScheduledResult full_result;
  ascir::FusedScheduledResult reduce_only_result;
  ascir::FusedScheduledResult non_contiguous_result;

  ASSERT_EQ(optimizer.Optimize(full_graph, full_result), af::SUCCESS);
  ASSERT_EQ(optimizer.Optimize(reduce_only_graph, reduce_only_result), af::SUCCESS);
  ASSERT_EQ(optimizer.Optimize(non_contiguous_graph, non_contiguous_result), af::SUCCESS);

  const auto merged_inner_size = Sym(2050) * Sym(10);
  const auto reduce_only_merged_axis_count =
      CountIndependentReduceGraphAxesWithSize(reduce_only_result, merged_inner_size);
  EXPECT_GT(reduce_only_merged_axis_count, 0UL);
  EXPECT_EQ(CountIndependentReduceGraphAxesWithSize(full_result, merged_inner_size), reduce_only_merged_axis_count);
  EXPECT_EQ(CountIndependentReduceGraphAxesWithSize(non_contiguous_result, merged_inner_size), 0UL);
}

TEST_F(TestOptimizerV2, SumRCoreWithoutArgmaxDisablesWorkspaceAlignment) {
  for (const auto a_extent : {1, 3}) {
    SCOPED_TRACE(a_extent);
    auto graph = AscGraphBuilder("sum_workspace_alignment")
                     .Loops({Sym(a_extent), Sym(129280)})
                     .Data("data", 0, af::DT_FLOAT)
                     .Load("load", "data")
                     .Sum("sum", "load", {1})
                     .Store("store", "sum")
                     .Output("output", "store")
                     .Build();
    ascir::FusedScheduledResult fused_result;
    ASSERT_EQ(optimizer.Optimize(graph, fused_result), af::SUCCESS);
    size_t r_core_results = 0UL;
    for (const auto &node_results : fused_result.node_idx_to_scheduled_results) {
      for (const auto &result : node_results) {
        if (!result.var_relations.empty()) {
          ++r_core_results;
          EXPECT_FALSE(result.enable_workspace_alignment);
        }
      }
    }
    EXPECT_GT(r_core_results, 0UL);
  }
}

TEST_F(TestOptimizerV2, FusedScalarSumRCoreAlignsPartialWorkspace) {
  for (const auto rows : {1, 3}) {
    SCOPED_TRACE(rows);
    const auto extent = Sym(129280);
    auto graph = AscGraphBuilder("fused_sum_workspace_alignment")
                     .Loops({Sym(rows), extent})
                     .Data("data", 0, af::DT_FLOAT)
                     .Load("load", "data")
                     .Op<af::ascir_op::Abs>("abs", {"load"}, {Sym(rows), extent}, {extent, One}, af::DT_FLOAT)
                     .Sum("sum", "abs", {1})
                     .Store("store", "sum")
                     .Output("output", "store")
                     .Build();
    ascir::FusedScheduledResult fused_result;
    ASSERT_EQ(optimizer.Optimize(graph, fused_result), af::SUCCESS);
    size_t r_core_results = 0U;
    for (const auto &node_results : fused_result.node_idx_to_scheduled_results) {
      for (const auto &result : node_results) {
        if (!result.var_relations.empty()) {
          ++r_core_results;
          EXPECT_EQ(result.enable_workspace_alignment, rows == 1);
        }
      }
    }
    EXPECT_GT(r_core_results, 0U);
  }
}

TEST_F(TestOptimizerV2, ArgmaxAndSumRCoreEnableWorkspaceAlignment) {
  auto graph = AscGraphBuilder("argmax_sum_workspace_alignment")
                   .Loops({Sym(3), Sym(129280)})
                   .Data("data", 0, af::DT_FLOAT)
                   .Load("load", "data")
                   .Sum("sum", "load", {1})
                   .Store("sum_store", "sum")
                   .Output("sum_output", "sum_store", 0)
                   .Op<af::ascir_op::Argmax>("argmax", {"load"}, {Sym(3), One}, {One, Zero}, af::DT_INT64)
                   .Store("argmax_store", "argmax")
                   .Output("argmax_output", "argmax_store", 1, af::DT_INT64)
                   .Build();
  ascir::FusedScheduledResult fused_result;
  ASSERT_EQ(optimizer.Optimize(graph, fused_result), af::SUCCESS);
  size_t mixed_r_core_results = 0UL;
  for (const auto &node_results : fused_result.node_idx_to_scheduled_results) {
    for (const auto &result : node_results) {
      if (result.var_relations.empty()) {
        EXPECT_FALSE(result.enable_workspace_alignment);
        continue;
      }
      ASSERT_EQ(result.var_relations.size(), 2UL);
      ++mixed_r_core_results;
      EXPECT_TRUE(result.enable_workspace_alignment);
    }
  }
  EXPECT_GT(mixed_r_core_results, 0UL);
}

class TestOptimizerArgmaxWorkspaceV2 : public TestOptimizerV2, public ::testing::WithParamInterface<bool> {};

INSTANTIATE_TEST_SUITE_P(ArgmaxVariants, TestOptimizerArgmaxWorkspaceV2, ::testing::Bool());

TEST_P(TestOptimizerArgmaxWorkspaceV2, ArgmaxRCoreSingleReduceAxisWorkspaceStridesMatchStores) {
  const std::vector<af::DataType> value_cases = {af::DT_FLOAT16, af::DT_INT32, af::DT_INT64};
  const std::vector<af::Expression> a_cases = {Sym(1), Sym(3), Sym(33), Sym("workspace_a")};
  for (const auto value_dtype : value_cases) {
    SCOPED_TRACE(static_cast<int>(value_dtype));
    for (const auto &expected_a_size : a_cases) {
      SCOPED_TRACE(af::SymbolicUtils::ToString(expected_a_size));
      auto graph = [&]() {
        if (!GetParam()) {
          return AscGraphBuilder("argmax_single_r_workspace")
              .Loops({expected_a_size, Sym(129280)})
              .Data("data", 0, value_dtype)
              .Load("load", "data")
              .Op<af::ascir_op::Argmax>("argmax", {"load"}, {expected_a_size, One}, {One, Zero}, af::DT_INT64)
              .Store("store", "argmax")
              .Output("output", "store", 0, af::DT_INT64)
              .Build();
        }
        auto graph = AscGraphBuilder("argmax_with_value_single_r_workspace")
                         .Loops({expected_a_size, Sym(129280)})
                         .Data("data", 0, value_dtype)
                         .Load("load", "data")
                         .Build();
        auto load = graph.FindNode("load");
        af::ascir_op::ArgmaxWithValue argmax_op("argmax");
        auto argmax = graph.AddNode(argmax_op);
        argmax->attr.sched.axis = load->attr.sched.axis;
        (void)af::GraphUtils::AddEdge(load->GetOutDataAnchor(0), argmax->GetInDataAnchor(0));
        for (size_t i = 0UL; i < 2UL; ++i) {
          const auto dtype = i == 0UL ? value_dtype : af::DT_INT64;
          auto &attr = argmax->outputs[i].attr;
          attr.dtype = dtype;
          attr.axis = load->outputs[0].attr.axis;
          attr.repeats = {expected_a_size, One};
          attr.strides = {One, Zero};
          af::ascir_op::Store store_op(("store_" + std::to_string(i)).c_str());
          auto store = graph.AddNode(store_op);
          store->attr.sched.axis = argmax->attr.sched.axis;
          store->outputs[0].attr = attr;
          (void)af::GraphUtils::AddEdge(argmax->GetOutDataAnchor(i), store->GetInDataAnchor(0));
          af::ascir_op::Output output(("output_" + std::to_string(i)).c_str());
          output.ir_attr.SetIndex(i);
          auto output_node = graph.AddNode(output);
          output_node->outputs[0].attr.dtype = dtype;
          (void)af::GraphUtils::AddEdge(store->GetOutDataAnchor(0), output_node->GetInDataAnchor(0));
        }
        return graph;
      }();
      ascir::FusedScheduledResult fused_result;
      ASSERT_EQ(optimizer.Optimize(graph, fused_result), af::SUCCESS);

      size_t r_core_results = 0UL;
      for (auto &node_results : fused_result.node_idx_to_scheduled_results) {
        for (auto &result : node_results) {
          if (result.var_relations.empty()) {
            continue;
          }
          ++r_core_results;
          EXPECT_TRUE(result.enable_workspace_alignment);
          for (const auto &dst_relation : result.var_relations) {
            ASSERT_LT(dst_relation.first, result.schedule_groups.size());
            auto &phase2_group = result.schedule_groups[dst_relation.first];
            ASSERT_FALSE(phase2_group.impl_graphs.empty());
            for (const auto &src_relation : dst_relation.second) {
              ASSERT_LT(src_relation.first, result.schedule_groups.size());
              const auto &phase1_group = result.schedule_groups[src_relation.first];
              ASSERT_FALSE(phase1_group.impl_graphs.empty());
              const auto a_size = src_relation.second.find("A_org_size");
              const auto r_size = src_relation.second.find("Rm_org_size");
              ASSERT_NE(a_size, src_relation.second.end());
              ASSERT_NE(r_size, src_relation.second.end());
              EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(a_size->second, expected_a_size), af::TriBool::kTrue);
              const std::vector<std::pair<af::Expression, af::Expression>> bindings = {
                  {af::Expression::Parse("A_org_size"), a_size->second},
                  {af::Expression::Parse("Rm_org_size"), r_size->second}};

              for (auto &phase2_graph : phase2_group.impl_graphs) {
                SCOPED_TRACE(phase2_graph.GetName());
                size_t workspace_count = 0UL;
                size_t index_workspace_count = 0UL;
                for (const auto &workspace : phase2_graph.GetAllNodes()) {
                  if (workspace->GetType() != "Workspace") {
                    continue;
                  }
                  ++workspace_count;
                  SCOPED_TRACE(workspace->GetName());
                  const bool is_index = workspace->GetName().find("_workspace_index") != std::string::npos;
                  index_workspace_count += is_index ? 1UL : 0UL;
                  const auto expected_dtype = is_index ? af::DT_INT32 : value_dtype;
                  const auto alignment =
                      att::arch_param::kV2ArchHardwareConfig.cache_line_size / ge::GetSizeByDataType(expected_dtype);
                  int64_t a_extent = 0;
                  const auto expected_stride = expected_a_size.GetConstValue(a_extent)
                                                   ? Sym((a_extent + alignment - 1) / alignment * alignment)
                                                   : af::sym::Align(expected_a_size, alignment);
                  const auto &workspace_attr = workspace->outputs[0].attr;
                  EXPECT_EQ(workspace_attr.dtype, expected_dtype);
                  ASSERT_EQ(workspace_attr.strides.size(), 2UL);
                  ASSERT_EQ(workspace_attr.repeats.size(), 2UL);
                  ASSERT_EQ(workspace_attr.axis.size(), 2UL);
                  const auto workspace_stride = workspace_attr.strides[0].Replace(bindings);
                  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(workspace_stride, expected_stride), af::TriBool::kTrue);
                  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(workspace_attr.strides[1], One), af::TriBool::kTrue);
                  EXPECT_EQ(
                      af::SymbolicUtils::StaticCheckEq(workspace_attr.repeats[0].Replace(bindings), r_size->second),
                      af::TriBool::kTrue);
                  EXPECT_EQ(
                      af::SymbolicUtils::StaticCheckEq(workspace_attr.repeats[1].Replace(bindings), expected_a_size),
                      af::TriBool::kTrue);

                  size_t load_count = 0UL;
                  for (const auto &consumer : workspace->GetOutDataNodes()) {
                    auto load = std::dynamic_pointer_cast<af::AscNode>(consumer);
                    ASSERT_NE(load, nullptr);
                    ASSERT_EQ(load->attr.api.compute_type, af::ComputeType::kComputeLoad);
                    ++load_count;
                    EXPECT_EQ(load->outputs[0].attr.dtype, expected_dtype);
                    ASSERT_EQ(load->inputs[0].attr.repeats.size(), 2UL);
                    ASSERT_EQ(load->inputs[0].attr.strides.size(), 2UL);
                    EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(load->inputs[0].attr.strides[0].Replace(bindings),
                                                               expected_stride),
                              af::TriBool::kTrue);
                    EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(load->inputs[0].attr.repeats[0].Replace(bindings),
                                                               r_size->second),
                              af::TriBool::kTrue);
                    EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(load->inputs[0].attr.repeats[1].Replace(bindings),
                                                               expected_a_size),
                              af::TriBool::kTrue);

                    // The innermost split of R retains the per-element GM stride after autoscheduling.
                    const auto &load_attr = load->outputs[0].attr;
                    ASSERT_EQ(load_attr.axis.size(), load_attr.strides.size());
                    bool found_r_axis = false;
                    for (size_t i = load_attr.axis.size(); i > 0UL; --i) {
                      auto axis = phase2_graph.FindAxis(load_attr.axis[i - 1UL]);
                      ASSERT_NE(axis, nullptr);
                      while (!axis->from.empty()) {
                        ASSERT_EQ(axis->from.size(), 1UL);
                        axis = phase2_graph.FindAxis(axis->from[0]);
                        ASSERT_NE(axis, nullptr);
                      }
                      if (axis->id == workspace_attr.axis[0]) {
                        EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(load_attr.strides[i - 1UL].Replace(bindings),
                                                                   expected_stride),
                                  af::TriBool::kTrue);
                        found_r_axis = true;
                        break;
                      }
                    }
                    EXPECT_TRUE(found_r_axis);
                  }
                  EXPECT_EQ(load_count, 1UL);

                  for (const auto &phase1_graph : phase1_group.impl_graphs) {
                    SCOPED_TRACE(phase1_graph.GetName());
                    auto phase1_workspace = phase1_graph.FindNode(workspace->GetName().c_str());
                    ASSERT_NE(phase1_workspace, nullptr);
                    auto store_anchor = phase1_workspace->GetInDataAnchor(0)->GetPeerOutAnchor();
                    ASSERT_NE(store_anchor, nullptr);
                    auto store = std::dynamic_pointer_cast<af::AscNode>(store_anchor->GetOwnerNode());
                    ASSERT_NE(store, nullptr);
                    ASSERT_EQ(store->GetType(), "Store");
                    const auto &store_attr = store->outputs[0].attr;
                    EXPECT_EQ(store_attr.dtype, expected_dtype);
                    ASSERT_EQ(store_attr.repeats.size(), store_attr.strides.size());
                    size_t r_axis_count = 0UL;
                    auto non_r_repeats = One;
                    for (size_t i = 0UL; i < store_attr.repeats.size(); ++i) {
                      if (af::SymbolicUtils::StaticCheckEq(store_attr.repeats[i], r_size->second) ==
                          af::TriBool::kTrue) {
                        ++r_axis_count;
                        EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(store_attr.strides[i], expected_stride),
                                  af::TriBool::kTrue);
                        EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(store_attr.strides[i], workspace_stride),
                                  af::TriBool::kTrue);
                      } else {
                        non_r_repeats = non_r_repeats * store_attr.repeats[i];
                      }
                    }
                    EXPECT_EQ(r_axis_count, 1UL);
                    // Split A repeats may be symbolic; their product must preserve the unpadded extent.
                    EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(non_r_repeats, expected_a_size), af::TriBool::kTrue);
                  }
                }
                EXPECT_EQ(workspace_count, 2UL);
                EXPECT_EQ(index_workspace_count, 1UL);
              }
            }
          }
        }
      }
      EXPECT_GT(r_core_results, 0UL);
    }
  }
}

TEST_F(TestOptimizerV2, BackendSpec) {
  auto spec = optimize::BackendSpec::GetInstance();
  ASSERT_TRUE(spec != nullptr);
  ASSERT_EQ(spec->concat_max_input_num, 512);
  ASSERT_TRUE(spec->is_default_enabled);
}

TEST_F(TestOptimizerV2, AutofuseBackendSpecTest) {
  // "3510" -> is_default_enabled = true
  auto spec_3510 = ge::GetAutofuseBackendSpec();
  ASSERT_NE(spec_3510, nullptr);
  EXPECT_TRUE(spec_3510->is_default_enabled);

  // "5102" -> is_default_enabled = false
  ge::PlatformContext::GetInstance().SetPlatform("5102");
  auto spec_5102 = ge::GetAutofuseBackendSpec();
  ASSERT_NE(spec_5102, nullptr);
  EXPECT_FALSE(spec_5102->is_default_enabled);
}

TEST_F(TestOptimizerV2, PlatformV2LocalMemorySizeFollowsPlatformUbSize) {
  ge::PlatformInfo platform_info{"9201", 64, 385024, 0};
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  PlatformV2 platform(false);
  auto spec = platform.GetBackendSpec();
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->set_local_memory_size, 344064U);

  platform_info = ge::PlatformInfo{"3510", 48, 253952, 0};
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  spec = platform.GetBackendSpec();
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->set_local_memory_size, 212992U);
}

TEST_F(TestOptimizerV2, PlatformV2LocalMemorySizeFollowsUbSizeOverride) {
  ge::PlatformContext::GetInstance().SetUbSizeOverride(262144);
  PlatformV2 platform(false);
  auto spec = platform.GetBackendSpec();
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->set_local_memory_size, 221184U);

  ge::PlatformContext::GetInstance().SetUbSizeOverride(2048);
  spec = platform.GetBackendSpec();
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->set_local_memory_size, 212992U);
}

TEST_F(TestOptimizerV2, PlatformV2LocalMemorySizeFallsBackToLegacyA5) {
  PlatformV2 platform(false);
  auto spec = platform.GetBackendSpec();
  ASSERT_NE(spec, nullptr);
  EXPECT_EQ(spec->set_local_memory_size, 212992U);
}

TEST_F(TestOptimizerV2, TestNddmaReAlignVectorizedStrides) {
  af::AscGraph graph("test");
  auto s0 = graph.CreateSizeVar(128);

  auto z0 = graph.CreateAxis("z0", s0);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT16;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id};
  *load0.y.axis = {z0.id};
  load0.y.dtype = af::DT_FLOAT16;
  *load0.y.repeats = {s0};
  *load0.y.strides = {One};

  Abs abs("abs");
  graph.AddNode(abs);
  abs.x = load0.y;
  abs.attr.sched.axis = {z0.id};
  abs.y.dtype = af::DT_FLOAT16;
  *abs.y.axis = {z0.id};
  *abs.y.repeats = {s0};
  *abs.y.strides = {One};
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;

  Store store("store");
  store.attr.sched.axis = {z0.id};
  store.x = abs.y;
  *store.y.axis = {z0.id};
  store.y.dtype = af::DT_FLOAT16;
  *store.y.repeats = {s0};
  *store.y.strides = {One};

  Output out1("out1");
  out1.x = store.y;
  out1.ir_attr.SetIndex(0);

  for (const auto &node : graph.GetAllNodes()) {
    EXPECT_EQ(optimize::NddmaTemplate::ReAlignVectorizedStrides(node), af::SUCCESS);
  }
}

// 单根向量化轴：修复前会落入"其他轴"分支将stride置为1，修复后按 dtype 对齐（uint8 -> 32B/1B = 32）。
TEST_F(TestOptimizerV2, NddmaReAlignVectorizedStridesSingleVectorizedAxis) {
  af::AscGraph graph("test_single_axis");
  auto s0 = graph.CreateSizeVar(128);
  auto z0 = graph.CreateAxis("z0", s0);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_UINT8;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id};
  load0.y.dtype = af::DT_UINT8;
  *load0.y.repeats = {s0};
  *load0.y.strides = {One};
  *load0.y.vectorized_axis = {z0.id};
  *load0.y.vectorized_strides = {af::Symbol(16)};

  auto load_node = graph.FindNode("load0");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(optimize::NddmaTemplate::ReAlignVectorizedStrides(load_node), af::SUCCESS);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(load_node->outputs[0].attr.vectorized_strides[0],
                                             af::sym::Align(af::Symbol(16), 32)),
            af::TriBool::kTrue);
}

// load(uint8)-cast(uint8->fp16)-brc 调序生成 nddma，brc 输出仅单根向量化轴且 stride=16
// 未按 cast 之前的 dtype(uint8) 对齐，需在 swap 后重新对齐到 32。
TEST_F(TestOptimizerV2, LoadCastBrcSingleVecAxisUnalignedRealign) {
  af::AscGraph graph("load_cast_brc_realign");
  auto s0 = graph.CreateSizeVar(50);
  auto z0 = graph.CreateAxis("z0", s0);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_UINT8;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id};
  load0.y.dtype = af::DT_UINT8;
  *load0.y.repeats = {s0};
  *load0.y.strides = {One};
  *load0.y.vectorized_axis = {z0.id};

  Cast cast1("cast1");
  cast1.x = load0.y;
  cast1.attr.sched.axis = {z0.id};
  *cast1.y.axis = {z0.id};
  cast1.y.dtype = af::DT_FLOAT16;
  *cast1.y.repeats = {s0};
  *cast1.y.strides = {One};

  Broadcast brc("brc");
  brc.x = cast1.y;
  brc.attr.sched.axis = {z0.id};
  *brc.y.axis = {z0.id};
  brc.y.dtype = af::DT_FLOAT16;
  *brc.y.repeats = {s0};
  *brc.y.strides = {One};
  *brc.y.vectorized_axis = {z0.id};
  *brc.y.vectorized_strides = {af::Symbol(16)};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id};
  store_op.x = brc.y;
  *store_op.y.axis = {z0.id};
  store_op.y.dtype = af::DT_FLOAT16;
  *store_op.y.repeats = {s0};
  *store_op.y.strides = {One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT16;
  output_op.ir_attr.SetIndex(8);

  auto load_node = graph.FindNode("load0");
  auto cast_node = graph.FindNode("cast1");
  ASSERT_NE(load_node, nullptr);
  ASSERT_NE(cast_node, nullptr);

  EXPECT_EQ(optimize::NddmaTemplate::SwapCastBrcAndGenNddma(cast_node, load_node, graph), af::SUCCESS);
  EXPECT_EQ(load_node->GetType(), "Nddma");
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(load_node->outputs[0].attr.vectorized_strides[0],
                                             af::sym::Align(af::Symbol(16), 32)),
            af::TriBool::kTrue);
}

TEST_F(TestOptimizerV2, SliceConcat) {
  af::AscGraph graph("slice_concat");
  auto s0 = graph.CreateSizeVar(256);
  auto s1 = graph.CreateSizeVar(50);
  auto s2 = graph.CreateSizeVar(16);
  auto s2_sliced = graph.CreateSizeVar(7);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);

  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1, s2_sliced};
  *load0.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Concat concat_op("concat");
  concat_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  concat_op.x = {load0.y, load0.y, load0.y, load0.y, load0.y, load0.y, load0.y, load0.y,
                 load0.y, load0.y, load0.y, load0.y, load0.y, load0.y, load0.y, load0.y,
                 load0.y, load0.y, load0.y, load0.y, load0.y, load0.y, load0.y, load0.y};
  concat_op.y.dtype = af::DT_FLOAT;
  *concat_op.y.axis = {z0.id, z1.id, z2.id};
  *concat_op.y.repeats = {s0, s1, s2_sliced + s2_sliced};
  *concat_op.y.strides = {s1 * (s2_sliced + s2_sliced), s2_sliced + s2_sliced, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = concat_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s1, s2_sliced + s2_sliced};
  *store_op.y.strides = {s1 * (s2_sliced + s2_sliced), s2_sliced + s2_sliced, af::ops::One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), af::SUCCESS);
  EXPECT_FALSE(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.empty());
  auto concat_node =
      fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].FindNode("concat");
  ASSERT_TRUE(concat_node != nullptr);
  EXPECT_EQ(ToString(concat_node->outputs[0].attr.vectorized_strides), "[14, 1]");
}

TEST_F(TestOptimizerV2, SplitAndFirstDimConcat) {
  af::AscGraph graph("slice_concat");
  auto s0 = graph.CreateSizeVar(16);
  auto s1 = graph.CreateSizeVar(32);
  auto s1_0 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);

  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, One};

  Split split0("split");
  split0.InstanceOutputy(2U);  // 需要先指定输出个数
  split0.attr.sched.axis = {z0.id, z1.id};
  split0.x = load0.y;
  split0.y[0].dtype = af::DT_FLOAT;
  *split0.y[0].axis = {z0.id, z1.id};
  *split0.y[0].repeats = {s0, s1_0};
  *split0.y[0].strides = {s1_0, One};
  split0.y[1].dtype = af::DT_FLOAT;
  *split0.y[1].axis = {z0.id, z1.id};
  *split0.y[1].repeats = {s0, s1_0};
  *split0.y[1].strides = {s1_0, One};

  af::ascir_op::Concat concat_op("concat");
  concat_op.attr.sched.axis = {z0.id, z1.id};
  concat_op.x = {split0.y[0], split0.y[1]};
  concat_op.y.dtype = af::DT_FLOAT;
  *concat_op.y.axis = {z0.id, z1.id};
  *concat_op.y.repeats = {s0 + s0, s1_0};
  *concat_op.y.strides = {s1_0, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = concat_op.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0 + s0, s1_0};
  *store_op.y.strides = {s1_0, af::ops::One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), af::SUCCESS);
  auto &impl_graph = fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  EXPECT_TRUE(impl_graph.FindNode("concat") == nullptr);
  ;
  EXPECT_TRUE(impl_graph.FindNode("split") != nullptr);
  ;
}

TEST_F(TestOptimizerV2, FirstDimSplitAndConcat) {
  af::AscGraph graph("slice_concat");
  auto s0 = graph.CreateSizeVar(16);
  auto s1 = graph.CreateSizeVar(32);
  auto s0_0 = graph.CreateSizeVar(8);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);

  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, One};

  Split split0("split");
  split0.InstanceOutputy(2U);  // 需要先指定输出个数
  split0.attr.sched.axis = {z0.id, z1.id};
  split0.x = load0.y;
  split0.y[0].dtype = af::DT_FLOAT;
  *split0.y[0].axis = {z0.id, z1.id};
  *split0.y[0].repeats = {s0_0, s1};
  *split0.y[0].strides = {s1, One};
  split0.y[1].dtype = af::DT_FLOAT;
  *split0.y[1].axis = {z0.id, z1.id};
  *split0.y[1].repeats = {s0_0, s1};
  *split0.y[1].strides = {s1, One};

  af::ascir_op::Concat concat_op("concat");
  concat_op.attr.sched.axis = {z0.id, z1.id};
  concat_op.x = {split0.y[0], split0.y[1]};
  concat_op.y.dtype = af::DT_FLOAT;
  *concat_op.y.axis = {z0.id, z1.id};
  *concat_op.y.repeats = {s0_0, s1 + s1};
  *concat_op.y.strides = {s1 + s1, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = concat_op.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0_0, s1 + s1};
  *store_op.y.strides = {s1 + s1, af::ops::One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), af::SUCCESS);
  auto &impl_graph = fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  EXPECT_TRUE(impl_graph.FindNode("concat") != nullptr);
  ;
  EXPECT_TRUE(impl_graph.FindNode("split") == nullptr);
  ;
}

TEST_F(TestOptimizerV2, ConcatSingleDim) {
  af::AscGraph graph("slice_concat");
  auto s1 = graph.CreateSizeVar(2);
  auto s1_0 = graph.CreateSizeVar(1);
  auto s1_1 = graph.CreateSizeVar(1);
  auto stride_1_0 = af::ops::Zero;
  auto stride_1_1 = af::ops::Zero;
  auto z1 = graph.CreateAxis("z1", s1);
  auto z1_0 = graph.CreateAxis("z1_0", s1_0);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.ir_attr.SetIndex(1);

  Load load0("load0");
  load0.attr.sched.axis = {z1_0.id};
  load0.x = data0.y;
  *load0.y.axis = {z1_0.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s1_0};
  *load0.y.strides = {stride_1_0};

  Load load1("load1");
  load1.attr.sched.axis = {z1_0.id};
  load1.x = data1.y;
  *load1.y.axis = {z1_0.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.repeats = {s1_1};
  *load1.y.strides = {stride_1_1};

  af::ascir_op::Concat concat_op("concat");
  concat_op.attr.sched.axis = {z1.id};
  concat_op.x = {load0.y, load1.y};
  concat_op.y.dtype = af::DT_FLOAT;
  *concat_op.y.axis = {z1.id};
  *concat_op.y.repeats = {s1_0 + s1_1};
  *concat_op.y.strides = {af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z1.id};
  store_op.x = concat_op.y;
  *store_op.y.axis = {z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s1_0 + s1_1};
  *store_op.y.strides = {af::ops::One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), af::SUCCESS);
}

TEST_F(TestOptimizerV2, SliceSliceConcatD) {
  af::AscGraph graph("slice_concat");
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(90);
  auto s2 = graph.CreateSizeVar(1);
  auto s1_0 = graph.CreateSizeVar(60);
  auto s1_1 = graph.CreateSizeVar(30);
  auto s3 = graph.CreateSizeVar(97);
  auto s4 = graph.CreateSizeVar(65);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z1_1 = graph.CreateAxis("z1_1", s1_1);
  auto z1_0 = graph.CreateAxis("z1_0", s1_0);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data0.y.axis = {z0.id, z1.id, z2.id};
  *data0.y.repeats = {s0, s1_1, One};
  *data0.y.strides = {s1_1, One, One};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.ir_attr.SetIndex(1);
  data1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data1.y.axis = {z0.id, z1.id, z2.id};
  *data1.y.repeats = {s0, s1_0, One};
  *data1.y.strides = {s1_0, One, One};

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data1.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1_0};
  *load0.y.strides = {s3 * s1_0, s3};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.x = data0.y;
  *load1.y.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.repeats = {s0, s1_1};
  *load1.y.strides = {s4 * s1_1, s4};

  af::ascir_op::Concat concat_op("concat");
  concat_op.attr.sched.axis = {z0.id, z1.id};
  concat_op.x = {load0.y, load1.y};
  concat_op.y.dtype = af::DT_FLOAT;
  *concat_op.y.axis = {z0.id, z1.id};
  *concat_op.y.repeats = {s0, s1};
  *concat_op.y.strides = {s1, af::ops::One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = concat_op.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s1};
  *store_op.y.strides = {s1, af::ops::One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), af::SUCCESS);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 2UL);
  for (auto impl_graph : fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs) {
    auto load0_remove_pad_0 = impl_graph.FindNode("load0_remove_pad_0");
    EXPECT_EQ(load0_remove_pad_0, nullptr);
    auto load1_remove_pad_0 = impl_graph.FindNode("load1_remove_pad_0");
    EXPECT_EQ(load1_remove_pad_0, nullptr);
  }
}

TEST_F(TestOptimizerV2, LoadAlignmentInferFunc_multiple_axis_discontine) {
  af::AscGraph graph("slice_concat");
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(90);
  auto s1_0 = graph.CreateSizeVar(45);
  auto s1_1 = graph.CreateSizeVar(45);
  auto s2 = graph.CreateSizeVar(16);
  auto s3 = graph.CreateSizeVar(32);
  auto s3_0 = graph.CreateSizeVar(16);
  auto s4 = graph.CreateSizeVar(32);
  auto s4_0 = graph.CreateSizeVar(16);
  auto s5 = graph.CreateSizeVar(8);
  static af::Expression Two = af::Symbol(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z1_0 = graph.CreateAxis("z1_0", s1_0);
  auto z1_1 = graph.CreateAxis("z1_1", s1_1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);
  auto z3_0 = graph.CreateAxis("z3_0", s3_0);
  auto z4 = graph.CreateAxis("z4", s4);
  auto z4_0 = graph.CreateAxis("z4_0", s4_0);
  auto z5 = graph.CreateAxis("z5", s5);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);
  data0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  *data0.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  *data0.y.repeats = {s0, s1, s2, s3, s4, s5};
  *data0.y.strides = {s5 * s4 * s3 * s2 * s1, s5 * s4 * s3 * s2, s5 * s4 * s3, s5 * s4, s5, One};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.ir_attr.SetIndex(1);
  data1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  *data1.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  *data1.y.repeats = {s0, s1, s2, s3, s4, s5};
  *data1.y.strides = {s5 * s4 * s3 * s2 * s1, s5 * s4 * s3 * s2, s5 * s4 * s3, s5 * s4, s5, One};

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1_0, s2, s3_0, s4_0, s5};
  *load0.y.strides = {s5 * s4_0 * s3_0 * s2 * s1_0 * Two * Two,
                      s5 * s4_0 * s3_0 * s2 * Two * Two,
                      s5 * s4_0 * s3_0 * Two * Two,
                      s5 * s4_0 * Two * Two,
                      s5 * Two * Two,
                      Two};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.repeats = {s0, s1_1, s2, s3_0, s4_0, s5};
  *load1.y.strides = {s5 * s4_0 * s3_0 * s2 * s1_1 * Two * Two,
                      s5 * s4_0 * s3_0 * s2 * Two * Two,
                      s5 * s4_0 * s3_0 * Two * Two,
                      s5 * s4_0 * Two * Two,
                      s5 * Two * Two,
                      Two};

  af::ascir_op::Concat concat_op("concat");
  concat_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  concat_op.x = {load0.y, load1.y};
  concat_op.y.dtype = af::DT_FLOAT;
  *concat_op.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  *concat_op.y.repeats = {s0, s1, s2, s3, s4, s5};
  *concat_op.y.strides = {s5 * s4 * s3 * s2 * s1, s5 * s4 * s3 * s2, s5 * s4 * s3, s5 * s4, s5, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  store_op.x = concat_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id, z4.id, z5.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s1, s2, s3, s4, s5};
  *store_op.y.strides = {s5 * s4 * s3 * s2 * s1, s5 * s4 * s3 * s2, s5 * s4 * s3, s5 * s4, s5, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  auto unalign = optimize::UnAlignmentStrategy();
  auto concat_node = graph.FindNode("concat");
  EXPECT_NE(concat_node, nullptr);
  EXPECT_EQ(unalign.LoadAlignmentInferFunc(concat_node), af::SUCCESS);
  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), af::SUCCESS);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  size_t load_to_nddma_graph_num = 0UL;
  for (const auto &schedule_group : fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups) {
    for (auto impl_graph : schedule_group.impl_graphs) {
      if (impl_graph.GetName().find("load_to_nddma") == std::string::npos) {
        continue;
      }
      ++load_to_nddma_graph_num;
      bool has_nddma_node = false;
      for (const auto &node : impl_graph.GetAllNodes()) {
        if (node != nullptr && node->GetType() == "Nddma") {
          has_nddma_node = true;
          break;
        }
      }
      EXPECT_TRUE(has_nddma_node) << impl_graph.GetName();
    }
  }
  EXPECT_EQ(load_to_nddma_graph_num, 2UL);
}

namespace {
// 构造一路尾部带长度1、步长0轴的跨步读取: 行间距为s1*2(规则的步长2序列), 行内步长2
void AddTrailingSingletonStrideLoad(af::AscGraph &graph, const char *data_name, const uint32_t input_index, Load &load,
                                    const std::vector<af::AxisId> &axes, const af::Expression &s0,
                                    const af::Expression &s1) {
  Data data(data_name, graph);
  data.y.dtype = af::DT_FLOAT;
  data.ir_attr.SetIndex(input_index);

  load.attr.sched.axis = axes;
  load.x = data.y;
  *load.y.axis = axes;
  load.y.dtype = af::DT_FLOAT;
  *load.y.repeats = {s0, s1, One};
  *load.y.strides = {s1 * af::Symbol(2), af::Symbol(2), Zero};
}

void BuildSliceConcatTrailingSingletonGraph(af::AscGraph &graph) {
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(32);
  auto s2 = graph.CreateSizeVar(2);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  const std::vector<af::AxisId> axes = {z0.id, z1.id, z2.id};

  Load load0("load0");
  AddTrailingSingletonStrideLoad(graph, "data0", 0U, load0, axes, s0, s1);
  Load load1("load1");
  AddTrailingSingletonStrideLoad(graph, "data1", 1U, load1, axes, s0, s1);

  // 沿尾轴z2拼接, 输出交错排列
  af::ascir_op::Concat concat_op("concat");
  concat_op.attr.sched.axis = axes;
  concat_op.x = {load0.y, load1.y};
  concat_op.y.dtype = af::DT_FLOAT;
  *concat_op.y.axis = axes;
  *concat_op.y.repeats = {s0, s1, s2};
  *concat_op.y.strides = {s1 * s2, s2, One};

  Store store_op("store");
  store_op.attr.sched.axis = axes;
  store_op.x = concat_op.y;
  *store_op.y.axis = axes;
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
}
}  // namespace

// 跨步读取尾部带有长度为1、步长为0的轴(由concat/unsqueeze引入)时, IsTailAxisTranspose会将其误判为尾轴转置;
// 修复后仅用IsTailAxisTransposeV2判定, 行内步长为2不连续, 两路读取均应转为Nddma
TEST_F(TestOptimizerV2, SliceLoadWithTrailingSingletonAxisConvertsToNddma) {
  af::AscGraph graph("slice_concat_trailing_singleton");
  BuildSliceConcatTrailingSingletonGraph(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), af::SUCCESS);
  ASSERT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  // NddmaTemplate生成的图名形如<name>_nddma_S<x>G<y>C<z>, 需排除LoadToNddmaTemplate生成的load_to_nddma图
  size_t slice_nddma_graph_num = 0UL;
  for (const auto &schedule_group : fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups) {
    for (auto &impl_graph : schedule_group.impl_graphs) {
      const std::string name = impl_graph.GetName();
      if (name.find("_nddma") == std::string::npos || name.find("load_to_nddma") != std::string::npos) {
        continue;
      }
      ++slice_nddma_graph_num;
      for (const char *load_name : {"load0", "load1"}) {
        const auto load_node = impl_graph.FindNode(load_name);
        ASSERT_NE(load_node, nullptr) << name;
        EXPECT_EQ(load_node->GetType(), "Nddma") << name << ", " << load_name;
      }
    }
  }
  EXPECT_GT(slice_nddma_graph_num, 0UL);
}

// 真正的尾轴转置: 最后一个承载数据的向量化轴z1之后还有承载数据的轴z2(未向量化), 尾部再附加长度1、步长0的轴z3;
// 这种读取即使尾部带有长度为1的轴也不能转为Nddma, 应保持Load
TEST_F(TestOptimizerV2, TailAxisTransposeWithTrailingSingletonAxisKeepsLoad) {
  af::AscGraph graph("tail_transpose_trailing_singleton");
  auto s0 = graph.CreateSizeVar(128);
  auto s1 = graph.CreateSizeVar(64);
  auto s2 = graph.CreateSizeVar(16);
  auto s3 = graph.CreateSizeVar(1);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  auto z3 = graph.CreateAxis("z3", s3);

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id, z3.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.repeats = {s0, s1, s2, One};
  *load0.y.strides = {s1 * s2, s2, One, Zero};
  // 最内层数据轴z2未向量化
  *load0.y.vectorized_axis = {z0.id, z1.id, z3.id};
  *load0.y.vectorized_strides = {s1 * s2, s2, Zero};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id, z3.id};
  store_op.x = load0.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id, z3.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.repeats = {s0, s1, s2, One};
  *store_op.y.strides = {s1 * s2, s2, One, Zero};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);

  const auto load_node = graph.FindNode("load0");
  ASSERT_NE(load_node, nullptr);
  // 前置条件: 确认该读取是IsTailAxisTransposeV2判定的尾轴转置
  EXPECT_TRUE(IsTailAxisTransposeV2(load_node));

  bool is_nddma_generated = false;
  EXPECT_EQ(NddmaTemplate::ProcessSliceToNddma(load_node, is_nddma_generated, graph), af::SUCCESS);
  EXPECT_FALSE(is_nddma_generated);
  EXPECT_EQ(load_node->GetType(), "Load");
}

TEST_F(TestOptimizerV2, JustMutmul) {
  af::AscGraph graph("mutmul");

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
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }

  auto codegen = codegen::Codegen(
      codegen::CodegenOptions{.tiling_lib_path = "gen_tiling.so", .tiling_lib_codegen_symbol = "CodegenTiling"});
  codegen::CodegenResult result;
  codegen.Generate(fused_scheduled_result, result);

  std::fstream tiling_func("JustMutmul_tiling_func.cpp", std::ios::out);
  std::fstream tiling_data("JustMutmul_tiling_data.h", std::ios::out);
  std::fstream kernel_func("JustMutmul_kernel_func.cpp", std::ios::out);

  tiling_func << result.tiling;
  tiling_data << result.tiling_data;
  kernel_func << result.kernel;
}

TEST_F(TestOptimizerV2, MutmulAndAdd) {
  af::AscGraph graph("mutmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT;
  data2.attr.sched.axis = {z0.id, z1.id};
  *data2.y.axis = {z0.id, z1.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One};
  *data2.y.strides = {Zero, Zero};
  data2.ir_attr.SetIndex(1);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id};
  load2.y.dtype = af::DT_FLOAT;
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.strides = {s1, af::ops::One};
  *load2.y.repeats = {s0, s1};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id};
  add_op.x1 = matmul.y;
  add_op.x2 = load2.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id};
  *add_op.y.strides = {s1, af::ops::One};
  *add_op.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Add");
    }
  }
}

TEST_F(TestOptimizerV2, MutmulAndBroadcastAdd) {
  af::AscGraph graph("mutmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT;
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data2.y.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One, One};
  *data2.y.strides = {Zero, Zero, Zero};
  data2.ir_attr.SetIndex(1);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.y.dtype = af::DT_FLOAT;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.strides = {s1 * s2, s2, af::ops::One};
  *load2.y.repeats = {s0, s1, s2};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Broadcast brc("brc");
  brc.x = matmul.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc.y.dtype = af::DT_FLOAT16;
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};
  *brc.y.strides = {s1 * s2, s2, af::ops::One};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = brc.y;
  add_op.x2 = load2.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Add");
    }
  }
}

TEST_F(TestOptimizerV2, JustMutmulBias) {
  af::AscGraph graph("mutmul");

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
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 6) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMulBias");
    }
  }

  auto codegen = codegen::Codegen(
      codegen::CodegenOptions{.tiling_lib_path = "gen_tiling.so", .tiling_lib_codegen_symbol = "CodegenTiling"});
  codegen::CodegenResult result;
  codegen.Generate(fused_scheduled_result, result);

  std::fstream tiling_func("JustMutmul_tiling_func.cpp", std::ios::out);
  std::fstream tiling_data("JustMutmul_tiling_data.h", std::ios::out);
  std::fstream kernel_func("JustMutmul_kernel_func.cpp", std::ios::out);

  tiling_func << result.tiling;
  tiling_data << result.tiling_data;
  kernel_func << result.kernel;
}

TEST_F(TestOptimizerV2, JustMutmulOffset) {
  af::AscGraph graph("mutmul");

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
  data2.y.dtype = af::DT_INT8;
  *data2.y.axis = {z0.id, z1.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.strides = {af::ops::Zero, af::ops::One};
  *data2.y.repeats = {af::ops::One, s1};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.attr.sched.axis = {z0.id, z1.id};
  load2.x = data2.y;
  *load2.y.axis = {z0.id, z1.id};
  load2.y.dtype = af::DT_INT8;
  *load2.y.strides = {af::ops::Zero, af::ops::One};
  *load2.y.repeats = {af::ops::One, s1};

  MatMulOffset matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.offset_w = load2.y;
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
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 6) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMulOffset");
    }
  }

  auto codegen = codegen::Codegen(
      codegen::CodegenOptions{.tiling_lib_path = "gen_tiling.so", .tiling_lib_codegen_symbol = "CodegenTiling"});
  codegen::CodegenResult result;
  codegen.Generate(fused_scheduled_result, result);

  std::fstream tiling_func("JustMutmul_tiling_func.cpp", std::ios::out);
  std::fstream tiling_data("JustMutmul_tiling_data.h", std::ios::out);
  std::fstream kernel_func("JustMutmul_kernel_func.cpp", std::ios::out);

  tiling_func << result.tiling;
  tiling_data << result.tiling_data;
  kernel_func << result.kernel;
}

TEST_F(TestOptimizerV2, JustMutmulBaisOffset) {
  af::AscGraph graph("mutmul");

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

  Data data3("data3", graph);
  data3.attr.sched.axis = {z0.id, z1.id};
  data3.y.dtype = af::DT_INT8;
  *data3.y.axis = {z0.id, z1.id};
  data3.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data3.y.strides = {af::ops::Zero, af::ops::One};
  *data3.y.repeats = {af::ops::One, s1};
  data3.ir_attr.SetIndex(2);

  Load load3("load3");
  load3.attr.sched.axis = {z0.id, z1.id};
  load3.x = data3.y;
  *load3.y.axis = {z0.id, z1.id};
  load3.y.dtype = af::DT_INT8;
  *load3.y.strides = {af::ops::Zero, af::ops::One};
  *load3.y.repeats = {af::ops::One, s1};

  MatMulOffsetBias matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.offset_w = load3.y;
  matmul.bias = load2.y;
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
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 8) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMulOffsetBias");
    }
  }

  auto codegen = codegen::Codegen(
      codegen::CodegenOptions{.tiling_lib_path = "gen_tiling.so", .tiling_lib_codegen_symbol = "CodegenTiling"});
  codegen::CodegenResult result;
  codegen.Generate(fused_scheduled_result, result);

  std::fstream tiling_func("JustMutmul_tiling_func.cpp", std::ios::out);
  std::fstream tiling_data("JustMutmul_tiling_data.h", std::ios::out);
  std::fstream kernel_func("JustMutmul_kernel_func.cpp", std::ios::out);

  tiling_func << result.tiling;
  tiling_data << result.tiling_data;
  kernel_func << result.kernel;
}

TEST_F(TestOptimizerV2, JustBatchMutmul) {
  af::AscGraph graph("mutmul");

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

  BatchMatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};
  matmul.ir_attr.SetAdj_x1(1);
  matmul.ir_attr.SetAdj_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(0);
  matmul.ir_attr.SetOffset_x(0);

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "BatchMatMul");
    }
  }

  auto codegen = codegen::Codegen(
      codegen::CodegenOptions{.tiling_lib_path = "gen_tiling.so", .tiling_lib_codegen_symbol = "CodegenTiling"});
  codegen::CodegenResult result;
  codegen.Generate(fused_scheduled_result, result);

  std::fstream tiling_func("JustMutmul_tiling_func.cpp", std::ios::out);
  std::fstream tiling_data("JustMutmul_tiling_data.h", std::ios::out);
  std::fstream kernel_func("JustMutmul_kernel_func.cpp", std::ios::out);

  tiling_func << result.tiling;
  tiling_data << result.tiling_data;
  kernel_func << result.kernel;
}

TEST_F(TestOptimizerV2, BatchMutmulAndAdd) {
  af::AscGraph graph("mutmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT;
  data2.attr.sched.axis = {z0.id, z1.id};
  *data2.y.axis = {z0.id, z1.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One};
  *data2.y.strides = {Zero, Zero};
  data2.ir_attr.SetIndex(1);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id};
  load2.y.dtype = af::DT_FLOAT;
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.strides = {s1, af::ops::One};
  *load2.y.repeats = {s0, s1};

  BatchMatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id};
  add_op.x1 = matmul.y;
  add_op.x2 = load2.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id};
  *add_op.y.strides = {s1, af::ops::One};
  *add_op.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "BatchMatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Add");
    }
  }
}

TEST_F(TestOptimizerV2, BatchMutmulAndBroadcastAdd) {
  af::AscGraph graph("mutmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT;
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data2.y.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One, One};
  *data2.y.strides = {Zero, Zero, Zero};
  data2.ir_attr.SetIndex(1);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.y.dtype = af::DT_FLOAT;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.strides = {s1 * s2, s2, af::ops::One};
  *load2.y.repeats = {s0, s1, s2};

  BatchMatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Broadcast brc("brc");
  brc.x = matmul.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc.y.dtype = af::DT_FLOAT16;
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};
  *brc.y.strides = {s1 * s2, s2, af::ops::One};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = brc.y;
  add_op.x2 = load2.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "BatchMatMul");
    }
  }
}

TEST_F(TestOptimizerV2, MatmulAndCastBroadcastAdd) {
  af::AscGraph graph("matmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT16;
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data2.y.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One, One};
  *data2.y.strides = {Zero, Zero, Zero};
  data2.ir_attr.SetIndex(1);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.y.dtype = af::DT_FLOAT16;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.strides = {s1 * s2, s2, af::ops::One};
  *load2.y.repeats = {s0, s1, s2};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Cast cast("cast");
  cast.x = matmul.y;
  cast.attr.sched.axis = {z0.id, z1.id, z2.id};
  cast.y.dtype = af::DT_FLOAT16;
  *cast.y.axis = {z0.id, z1.id, z2.id};
  *cast.y.repeats = {s0, s1, One};
  *cast.y.strides = {s1, af::ops::One, Zero};

  af::ascir_op::Broadcast brc("brc");
  brc.x = cast.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc.y.dtype = af::DT_FLOAT16;
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};
  *brc.y.strides = {s1 * s2, s2, af::ops::One};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = brc.y;
  add_op.x2 = load2.y;
  add_op.y.dtype = af::DT_FLOAT16;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT16;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT16;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetName(),
            "matmul_0_ub_S0G1C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_ub_Y3_non_db_S0G0C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName(),
            "matmul_1_ub_Y3_S0G0C1");
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 5) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Add");
    }
  }
}

TEST_F(TestOptimizerV2, JustBatchMutmulBias) {
  af::AscGraph graph("mutmul");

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

  BatchMatMulBias matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.bias = load2.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};
  matmul.ir_attr.SetAdj_x1(1);
  matmul.ir_attr.SetAdj_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(0);
  matmul.ir_attr.SetOffset_x(0);

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 6) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "BatchMatMulBias");
    }
  }

  auto codegen = codegen::Codegen(
      codegen::CodegenOptions{.tiling_lib_path = "gen_tiling.so", .tiling_lib_codegen_symbol = "CodegenTiling"});
  codegen::CodegenResult result;
  codegen.Generate(fused_scheduled_result, result);

  std::fstream tiling_func("JustMutmul_tiling_func.cpp", std::ios::out);
  std::fstream tiling_data("JustMutmul_tiling_data.h", std::ios::out);
  std::fstream kernel_func("JustMutmul_kernel_func.cpp", std::ios::out);

  tiling_func << result.tiling;
  tiling_data << result.tiling_data;
  kernel_func << result.kernel;
}

TEST_F(TestOptimizerV2, JustBatchMutmulOffset) {
  af::AscGraph graph("mutmul");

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
  data2.y.dtype = af::DT_INT8;
  *data2.y.axis = {z0.id, z1.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.strides = {af::ops::Zero, af::ops::One};
  *data2.y.repeats = {af::ops::One, s1};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.attr.sched.axis = {z0.id, z1.id};
  load2.x = data2.y;
  *load2.y.axis = {z0.id, z1.id};
  load2.y.dtype = af::DT_INT8;
  *load2.y.strides = {af::ops::Zero, af::ops::One};
  *load2.y.repeats = {af::ops::One, s1};

  BatchMatMulOffset matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.offset_w = load2.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};
  matmul.ir_attr.SetAdj_x1(1);
  matmul.ir_attr.SetAdj_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(0);
  matmul.ir_attr.SetOffset_x(0);

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 6) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "BatchMatMulOffset");
    }
  }

  auto codegen = codegen::Codegen(
      codegen::CodegenOptions{.tiling_lib_path = "gen_tiling.so", .tiling_lib_codegen_symbol = "CodegenTiling"});
  codegen::CodegenResult result;
  codegen.Generate(fused_scheduled_result, result);

  std::fstream tiling_func("JustMutmul_tiling_func.cpp", std::ios::out);
  std::fstream tiling_data("JustMutmul_tiling_data.h", std::ios::out);
  std::fstream kernel_func("JustMutmul_kernel_func.cpp", std::ios::out);

  tiling_func << result.tiling;
  tiling_data << result.tiling_data;
  kernel_func << result.kernel;
}

TEST_F(TestOptimizerV2, JustBatchMutmulBaisOffset) {
  af::AscGraph graph("mutmul");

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

  Data data3("data3", graph);
  data3.attr.sched.axis = {z0.id, z1.id};
  data3.y.dtype = af::DT_INT8;
  *data3.y.axis = {z0.id, z1.id};
  data3.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data3.y.strides = {af::ops::Zero, af::ops::One};
  *data3.y.repeats = {af::ops::One, s1};
  data3.ir_attr.SetIndex(2);

  Load load3("load3");
  load3.attr.sched.axis = {z0.id, z1.id};
  load3.x = data3.y;
  *load3.y.axis = {z0.id, z1.id};
  load3.y.dtype = af::DT_INT8;
  *load3.y.strides = {af::ops::Zero, af::ops::One};
  *load3.y.repeats = {af::ops::One, s1};

  BatchMatMulOffsetBias matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.offset_w = load3.y;
  matmul.bias = load2.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};
  matmul.ir_attr.SetAdj_x1(1);
  matmul.ir_attr.SetAdj_x2(0);
  matmul.ir_attr.SetHas_relu(0);
  matmul.ir_attr.SetEnable_hf32(0);
  matmul.ir_attr.SetOffset_x(0);

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = matmul.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};
  store_op.ir_attr.SetOffset(af::ops::One);

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(0);
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);

  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 8) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "BatchMatMulOffsetBias");
    }
  }

  auto codegen = codegen::Codegen(
      codegen::CodegenOptions{.tiling_lib_path = "gen_tiling.so", .tiling_lib_codegen_symbol = "CodegenTiling"});
  codegen::CodegenResult result;
  codegen.Generate(fused_scheduled_result, result);

  std::fstream tiling_func("JustMutmul_tiling_func.cpp", std::ios::out);
  std::fstream tiling_data("JustMutmul_tiling_data.h", std::ios::out);
  std::fstream kernel_func("JustMutmul_kernel_func.cpp", std::ios::out);

  tiling_func << result.tiling;
  tiling_data << result.tiling_data;
  kernel_func << result.kernel;
}

TEST_F(TestOptimizerV2, MatmulAddExpAddAdd) {
  af::AscGraph graph("matmul");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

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
  data2.y.dtype = af::DT_FLOAT16;
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data2.y.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One, One};
  *data2.y.strides = {Zero, Zero, Zero};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.y.dtype = af::DT_FLOAT16;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.strides = {s1 * s2, s2, af::ops::One};
  *load2.y.repeats = {s0, s1, s2};

  Data data3("data3", graph);
  data3.y.dtype = af::DT_FLOAT16;
  data3.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data3.y.axis = {z0.id, z1.id, z2.id};
  data3.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data3.y.repeats = {One, One, One};
  *data3.y.strides = {Zero, Zero, Zero};
  data3.ir_attr.SetIndex(3);

  Load load3("load3");
  load3.x = data3.y;
  load3.attr.sched.axis = {z0.id, z1.id, z2.id};
  load3.y.dtype = af::DT_FLOAT16;
  *load3.y.axis = {z0.id, z1.id, z2.id};
  *load3.y.strides = {s1 * s2, s2, af::ops::One};
  *load3.y.repeats = {s0, s1, s2};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT16;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = matmul.y;
  add_op.x2 = load2.y;
  add_op.y.dtype = af::DT_FLOAT16;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  af::ascir_op::Exp exp("exp");
  exp.attr.sched.axis = {z0.id, z1.id, z2.id};
  exp.x = add_op.y;
  exp.y.dtype = af::DT_FLOAT16;
  *exp.y.axis = {z0.id, z1.id, z2.id};
  *exp.y.strides = {s1 * s2, s2, af::ops::One};
  *exp.y.repeats = {s0, s1, s2};

  af::ascir_op::Add add_op1("add1");
  add_op1.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op1.x1 = matmul.y;
  add_op1.x2 = load3.y;
  add_op1.y.dtype = af::DT_FLOAT16;
  *add_op1.y.axis = {z0.id, z1.id, z2.id};
  *add_op1.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op1.y.repeats = {s0, s1, s2};

  af::ascir_op::Add add_op2("add2");
  add_op2.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op2.x1 = exp.y;
  add_op2.x2 = add_op1.y;
  add_op2.y.dtype = af::DT_FLOAT16;
  *add_op2.y.axis = {z0.id, z1.id, z2.id};
  *add_op2.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op2.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op2.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT16;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT16;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 4UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_ub_Y3_non_db_S0G0C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName(),
            "matmul_1_ub_Y2_non_db_S0G0C1");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[2].GetName(),
            "matmul_1_ub_Y3_S0G0C2");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[3].GetName(),
            "matmul_1_ub_Y2_S0G0C3");
}

TEST_F(TestOptimizerV2, MatmulAndCastAdd) {
  af::AscGraph graph("matmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT16;
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data2.y.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One, One};
  *data2.y.strides = {Zero, Zero, Zero};
  data2.ir_attr.SetIndex(1);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.y.dtype = af::DT_FLOAT16;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.strides = {s1 * s2, s2, af::ops::One};
  *load2.y.repeats = {s0, s1, s2};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Cast cast("cast");
  cast.x = matmul.y;
  cast.attr.sched.axis = {z0.id, z1.id, z2.id};
  cast.y.dtype = af::DT_FLOAT16;
  *cast.y.axis = {z0.id, z1.id, z2.id};
  *cast.y.repeats = {s0, s1, One};
  *cast.y.strides = {s1, af::ops::One, Zero};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = cast.y;
  add_op.x2 = load2.y;
  add_op.y.dtype = af::DT_FLOAT16;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT16;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT16;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 4UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetName(),
            "matmul_0_ub_S0G1C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_ub_Y3_non_db_S0G0C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName(),
            "matmul_1_ub_Y2_non_db_S0G0C1");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[2].GetName(),
            "matmul_1_ub_Y3_S0G0C2");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[3].GetName(),
            "matmul_1_ub_Y2_S0G0C3");
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 5) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "VectorFunc");
    }
  }
}

TEST_F(TestOptimizerV2, MatmulAndCastMultiRefsAdd) {
  af::AscGraph graph("matmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Cast cast("cast");
  cast.x = matmul.y;
  cast.attr.sched.axis = {z0.id, z1.id, z2.id};
  cast.y.dtype = af::DT_FLOAT16;
  *cast.y.axis = {z0.id, z1.id, z2.id};
  *cast.y.repeats = {s0, s1, One};
  *cast.y.strides = {s1, af::ops::One, Zero};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = cast.y;
  add_op.x2 = cast.y;
  add_op.y.dtype = af::DT_FLOAT16;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT16;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT16;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 4UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_ub_Y3_non_db_S0G0C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName(),
            "matmul_1_ub_Y2_non_db_S0G0C1");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[2].GetName(),
            "matmul_1_ub_Y3_S0G0C2");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[3].GetName(),
            "matmul_1_ub_Y2_S0G0C3");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetName(),
            "matmul_0_ub_S0G1C0");
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 3) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Add");
    }
  }
}

TEST_F(TestOptimizerV2, MatmulAndBrcLoadMultiRefsAdd) {
  af::AscGraph graph("matmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT;
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data2.y.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One, One};
  *data2.y.strides = {Zero, Zero, Zero};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.y.dtype = af::DT_FLOAT;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.strides = {s1 * s2, s2, af::ops::One};
  *load2.y.repeats = {s0, s1, s2};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Broadcast brc("brc");
  brc.x = matmul.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};
  *brc.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Abs abs("abs");
  abs.x = load2.y;
  abs.attr.sched.axis = {z0.id, z1.id, z2.id};
  abs.y.dtype = af::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id, z2.id};
  *abs.y.strides = {s1 * s2, s2, af::ops::One};
  *abs.y.repeats = {s0, s1, s2};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = brc.y;
  add_op.x2 = abs.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  af::ascir_op::Add add_op1("add1");
  add_op1.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op1.x1 = add_op.y;
  add_op1.x2 = load2.y;
  add_op1.y.dtype = af::DT_FLOAT;
  *add_op1.y.axis = {z0.id, z1.id, z2.id};
  *add_op1.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op1.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op1.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetName(),
            "matmul_0_ub_S0G1C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_ub_Y3_non_db_S0G0C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName(),
            "matmul_1_ub_Y3_S0G0C1");
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "VectorFunc");
    }
  }
}

TEST_F(TestOptimizerV2, MatmulAndCastBrcMultiRefsAdd) {
  af::AscGraph graph("matmul");

  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Cast cast("cast");
  cast.x = matmul.y;
  cast.attr.sched.axis = {z0.id, z1.id, z2.id};
  cast.y.dtype = af::DT_FLOAT16;
  *cast.y.axis = {z0.id, z1.id, z2.id};
  *cast.y.repeats = {s0, s1, One};
  *cast.y.strides = {s1, af::ops::One, Zero};

  af::ascir_op::Broadcast brc("brc");
  brc.x = cast.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};
  *brc.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Abs abs("abs");
  abs.x = cast.y;
  abs.attr.sched.axis = {z0.id, z1.id, z2.id};
  abs.y.dtype = af::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id, z2.id};
  *abs.y.strides = {s1 * s2, s2, af::ops::One};
  *abs.y.repeats = {s0, s1, s2};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = brc.y;
  add_op.x2 = abs.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ("matmul_0_S0G1C0",
            fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetName());
  EXPECT_EQ("matmul_1_Y0_S0G0C0",
            fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName());
  EXPECT_EQ("matmul_1_Y1_S0G0C1",
            fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName());
}

TEST_F(TestOptimizerV2, MatmulStoreAddExpAddAdd) {
  af::AscGraph graph("matmul");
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

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT16;
  data2.attr.sched.axis = {z0.id, z1.id};
  *data2.y.axis = {z0.id, z1.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One};
  *data2.y.strides = {Zero, Zero};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id};
  load2.y.dtype = af::DT_FLOAT16;
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.strides = {s1, af::ops::One};
  *load2.y.repeats = {s0, s1};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT16;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  Store store_op1("store1");
  store_op1.attr.sched.axis = {z0.id, z1.id};
  store_op1.x = matmul.y;
  *store_op1.y.axis = {z0.id, z1.id};
  store_op1.y.dtype = af::DT_FLOAT16;
  *store_op1.y.strides = {s1, af::ops::One};
  *store_op1.y.repeats = {s0, s1};

  Output output_op1("output1");
  output_op1.x = store_op1.y;
  output_op1.y.dtype = af::DT_FLOAT16;
  output_op1.ir_attr.SetIndex(0);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id};
  add_op.x1 = matmul.y;
  add_op.x2 = load2.y;
  add_op.y.dtype = af::DT_FLOAT16;
  *add_op.y.axis = {z0.id, z1.id};
  *add_op.y.strides = {s1, af::ops::One};
  *add_op.y.repeats = {s0, s1};

  af::ascir_op::Exp exp("exp");
  exp.attr.sched.axis = {z0.id, z1.id};
  exp.x = add_op.y;
  exp.y.dtype = af::DT_FLOAT16;
  *exp.y.axis = {z0.id, z1.id};
  *exp.y.strides = {s1, af::ops::One};
  *exp.y.repeats = {s0, s1};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = exp.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT16;
  *store_op.y.strides = {s1, af::ops::One};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT16;
  output_op.ir_attr.SetIndex(8);

  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_ub_Y2_non_db_S0G0C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName(),
            "matmul_1_ub_Y2_S0G0C1");
}

TEST_F(TestOptimizerV2, MatmulAndBrcLoadScalarAdd) {
  af::AscGraph graph("matmul");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Scalar data2("scalar", graph);
  data2.y.dtype = af::DT_FLOAT;
  data2.ir_attr.SetIndex(2);

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Broadcast brc("brc");
  brc.x = matmul.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};
  *brc.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = data2.y;
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.y.dtype = af::DT_FLOAT;
  *brc1.y.axis = {z0.id, z1.id, z2.id};
  *brc1.y.repeats = {s0, s1, s2};
  *brc1.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Abs abs("abs");
  abs.x = brc1.y;
  abs.attr.sched.axis = {z0.id, z1.id, z2.id};
  abs.y.dtype = af::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id, z2.id};
  *abs.y.strides = {s1 * s2, s2, af::ops::One};
  *abs.y.repeats = {s0, s1, s2};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = brc.y;
  add_op.x2 = abs.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetName(),
            "matmul_0_ub_S0G1C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_ub_Y3_non_db_S0G0C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName(),
            "matmul_1_ub_Y3_S0G0C1");
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 1) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Nddma");
    }
  }
}

TEST_F(TestOptimizerV2, MatmulAndLoadMultiBrcAdd) {
  af::AscGraph graph("matmul");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT;
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data2.y.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One, One};
  *data2.y.strides = {Zero, Zero, Zero};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.y.dtype = af::DT_FLOAT;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.strides = {s1, One, Zero};
  *load2.y.repeats = {s0, s1, One};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Broadcast brc("brc");
  brc.x = matmul.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};
  *brc.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = load2.y;
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.y.dtype = af::DT_FLOAT;
  *brc1.y.axis = {z0.id, z1.id, z2.id};
  *brc1.y.repeats = {s0, s1, s2};
  *brc1.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Abs abs("abs");
  abs.x = brc1.y;
  abs.attr.sched.axis = {z0.id, z1.id, z2.id};
  abs.y.dtype = af::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id, z2.id};
  *abs.y.strides = {s1 * s2, s2, af::ops::One};
  *abs.y.repeats = {s0, s1, s2};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = brc.y;
  add_op.x2 = abs.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetName(),
            "matmul_0_ub_S0G1C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_ub_Y3_non_db_S0G0C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[1].GetName(),
            "matmul_1_ub_Y3_S0G0C1");
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 1) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Nddma");
    }
    if (node->GetOpDesc()->GetId() == 3) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Nddma");
    }
  }
}

TEST_F(TestOptimizerV2, MatmulAndLoadBrcAndAbsBrcAdd) {
  af::AscGraph graph("matmul");
  auto s0 = graph.CreateSizeVar(64);
  auto s1 = graph.CreateSizeVar(64);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto s2 = graph.CreateSizeVar(64);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.attr.sched.axis = {z0.id, z1.id};
  data0.y.dtype = af::DT_FLOAT;
  *data0.y.axis = {z0.id, z1.id};
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data0.y.strides = {s1, af::ops::One};
  *data0.y.repeats = {s0, s1};
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::ops::One};
  *load0.y.repeats = {s0, s1};

  Data data1("data1", graph);
  data1.y.dtype = af::DT_FLOAT;
  data1.attr.sched.axis = {z0.id, z1.id};
  *data1.y.axis = {z0.id, z1.id};
  data1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data1.y.repeats = {One, One};
  *data1.y.strides = {Zero, Zero};
  data1.ir_attr.SetIndex(1);

  Load load1("load1");
  load1.x = data1.y;
  load1.attr.sched.axis = {z0.id, z1.id};
  load1.y.dtype = af::DT_FLOAT;
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.strides = {Zero, Zero};
  *load1.y.repeats = {One, One};

  Data data2("data2", graph);
  data2.y.dtype = af::DT_FLOAT;
  data2.attr.sched.axis = {z0.id, z1.id, z2.id};
  *data2.y.axis = {z0.id, z1.id, z2.id};
  data2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  *data2.y.repeats = {One, One, One};
  *data2.y.strides = {Zero, Zero, Zero};
  data2.ir_attr.SetIndex(2);

  Load load2("load2");
  load2.x = data2.y;
  load2.attr.sched.axis = {z0.id, z1.id, z2.id};
  load2.y.dtype = af::DT_FLOAT;
  *load2.y.axis = {z0.id, z1.id, z2.id};
  *load2.y.strides = {s1, One, Zero};
  *load2.y.repeats = {s0, s1, One};

  MatMul matmul("matmul");
  matmul.attr.sched.axis = {z0.id, z1.id};
  matmul.x1 = load0.y;
  matmul.x2 = load1.y;
  matmul.y.dtype = af::DT_FLOAT;
  *matmul.y.axis = {z0.id, z1.id};
  *matmul.y.repeats = {s0, s1};
  *matmul.y.strides = {s1, af::ops::One};

  af::ascir_op::Broadcast brc("brc");
  brc.x = matmul.y;
  brc.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc.y.dtype = af::DT_FLOAT;
  *brc.y.axis = {z0.id, z1.id, z2.id};
  *brc.y.repeats = {s0, s1, s2};
  *brc.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Abs abs("abs");
  abs.x = load2.y;
  abs.attr.sched.axis = {z0.id, z1.id, z2.id};
  abs.y.dtype = af::DT_FLOAT;
  *abs.y.axis = {z0.id, z1.id, z2.id};
  *abs.y.strides = {s1, One, Zero};
  *abs.y.repeats = {s0, s1, One};

  af::ascir_op::Broadcast brc1("brc1");
  brc1.x = abs.y;
  brc1.attr.sched.axis = {z0.id, z1.id, z2.id};
  brc1.y.dtype = af::DT_FLOAT;
  *brc1.y.axis = {z0.id, z1.id, z2.id};
  *brc1.y.repeats = {s0, s1, s2};
  *brc1.y.strides = {s1 * s2, s2, One};

  af::ascir_op::Add add_op("add");
  add_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  add_op.x1 = brc.y;
  add_op.x2 = brc1.y;
  add_op.y.dtype = af::DT_FLOAT;
  *add_op.y.axis = {z0.id, z1.id, z2.id};
  *add_op.y.strides = {s1 * s2, s2, af::ops::One};
  *add_op.y.repeats = {s0, s1, s2};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = add_op.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * s2, s2, af::ops::One};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
  ::optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ::ascir::FusedScheduledResult fused_scheduled_result;
  EXPECT_EQ(optimizer.Optimize(graph, fused_scheduled_result), 0);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups.size(), 2UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs.size(), 1UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs.size(), 4UL);
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetName(),
            "matmul_0_S0G1C0");
  EXPECT_EQ(fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetName(),
            "matmul_1_Y0_S0G0C0");
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[1].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "MatMul");
    }
  }
  for (const auto &node :
       fused_scheduled_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0].GetAllNodes()) {
    if (node->GetOpDesc()->GetId() == 4) {
      EXPECT_EQ(node->GetOpDesc()->GetType(), "Broadcast");
    }
  }
}

TEST_F(TestOptimizerV2, LoadSliceCase) {
  AscGraph graph("gen_nddma_slice");
  // s1*s2*4B=64B, GM连续尾块不超过128B以触发Nddma转换
  auto s0 = graph.CreateSizeVar(256);
  auto s1 = graph.CreateSizeVar(2);
  auto s2 = graph.CreateSizeVar(8);
  auto s1_orign = graph.CreateSizeVar(100);
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data data0("data0", graph);
  data0.y.dtype = ge::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Data data1("data1", graph);
  data1.y.dtype = ge::DT_UINT8;
  data1.ir_attr.SetIndex(1);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = ge::DT_FLOAT;
  *load0.y.repeats = {s0, s1, s2};
  *load0.y.strides = {s1_orign * s2, s2, One};

  Load load1("load1");
  load1.attr.sched.axis = {z0.id, z1.id, z2.id};
  load1.x = data1.y;
  *load1.y.axis = {z0.id, z1.id, z2.id};
  load1.y.dtype = ge::DT_UINT8;
  *load1.y.repeats = {s0, s1, s2};
  *load1.y.strides = {s1 * s2, s2, One};

  Cast cast1("cast1");
  cast1.x = load1.y;
  cast1.attr.sched.axis = {z0.id, z1.id, z2.id};
  *cast1.y.axis = {z0.id, z1.id, z2.id};
  cast1.y.dtype = ge::DT_FLOAT;
  *cast1.y.repeats = {s0, s1, s2};
  *cast1.y.strides = {s1 * s2, s2, One};

  Mul mul0("mul0");
  mul0.attr.sched.axis = {z0.id, z1.id, z2.id};
  mul0.x1 = load0.y;
  mul0.x2 = cast1.y;
  mul0.y.dtype = ge::DT_FLOAT;
  *mul0.y.axis = {z0.id, z1.id, z2.id};
  *mul0.y.repeats = {s0, s1, s2};
  *mul0.y.strides = {s1 * s2, s2, One};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = mul0.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = ge::DT_FLOAT;
  *store_op.y.repeats = {s0, s1, s2};
  *store_op.y.strides = {s1 * s2, s2, One};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = ge::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  std::vector<autoschedule::AutoScheduleOutput> impl_graphs;
  optimize::autoschedule::AutoSchedule autoschedule(graph, impl_graphs);
  autoschedule.DoAutoSchedule();
  EXPECT_EQ(impl_graphs.size(), 4);
  EXPECT_EQ(impl_graphs[0].scheduled_graph.GetName(), "gen_nddma_slice_B0Y0");
}

TEST_F(TestOptimizerV2, FoldAlignedOuterTransposeUsesLoadAndPreservesMapping) {
  struct Scenario {
    af::DataType dtype;
    int64_t tail_bytes;
    bool dynamic_tail;
    int64_t gm_tail_stride;
    bool padded_ub_row;
    bool expect_load;
  };
  const std::vector<Scenario> scenarios = {
      {af::DT_UINT8, 128, false, 1, false, true},  {af::DT_UINT16, 512, false, 1, false, true},
      {af::DT_FLOAT, 2048, false, 1, false, true}, {af::DT_UINT64, 256, false, 1, false, true},
      {af::DT_FLOAT, 64, false, 1, false, false},  {af::DT_FLOAT, 132, false, 1, false, false},
      {af::DT_FLOAT, 512, true, 1, false, false},  {af::DT_FLOAT, 512, false, 2, false, false},
      {af::DT_FLOAT, 512, false, 0, false, false}, {af::DT_FLOAT, 512, false, 1, true, false},
  };
  for (size_t i = 0; i < scenarios.size(); ++i) {
    SCOPED_TRACE(i);
    const auto &s = scenarios[i];
    af::AscGraph graph("outer_transpose_load");
    const auto elem_bytes = af::GetSizeByDataType(s.dtype);
    const auto tail = s.dynamic_tail ? graph.CreateSizeVar("tail") : graph.CreateSizeVar(s.tail_bytes / elem_bytes);
    const auto outer0 = graph.CreateAxis("outer0", af::Symbol(3));
    const auto outer1 = graph.CreateAxis("outer1", af::Symbol(5));
    const auto inner = graph.CreateAxis("inner", tail);
    Data data("data", graph);
    data.y.dtype = s.dtype;
    data.ir_attr.SetIndex(0);
    Load load("load");
    load.x = data.y;
    load.y.dtype = s.dtype;
    load.attr.sched.axis = {outer0.id, outer1.id, inner.id};
    *load.y.axis = {outer0.id, outer1.id, inner.id};
    *load.y.repeats = {af::Symbol(3), af::Symbol(5), tail};
    *load.y.strides = {af::Symbol(5) * tail, tail, af::Symbol(s.gm_tail_stride)};
    *load.y.vectorized_axis = {outer0.id, outer1.id, inner.id};
    *load.y.vectorized_strides = {af::Symbol(5) * tail, tail, One};
    Transpose transpose("transpose");
    transpose.x = load.y;
    transpose.y.dtype = s.dtype;
    transpose.attr.sched.axis = {outer1.id, outer0.id, inner.id};
    *transpose.y.axis = {outer1.id, outer0.id, inner.id};
    *transpose.y.repeats = {af::Symbol(5), af::Symbol(3), tail};
    *transpose.y.strides = {af::Symbol(3) * tail, tail, One};
    *transpose.y.vectorized_axis = {outer1.id, outer0.id, inner.id};
    const auto row = s.padded_ub_row ? tail + af::Symbol(32 / elem_bytes) : tail;
    *transpose.y.vectorized_strides = {af::Symbol(3) * row, row, One};
    Store store("store");
    store.x = transpose.y;
    Output output("output");
    output.x = store.y;
    output.ir_attr.SetIndex(0);
    auto load_node = graph.FindNode("load");
    auto store_node = graph.FindNode("store");
    ASSERT_NE(load_node, nullptr);
    ASSERT_NE(store_node, nullptr);
    const auto original = load_node->outputs[0].attr;
    const auto transposed = graph.FindNode("transpose")->outputs[0].attr;
    ASSERT_EQ(NddmaTemplate::MergeLoadAndTranspose(load_node, graph), af::SUCCESS);
    EXPECT_EQ(load_node->GetType(), s.expect_load ? "Load" : "Nddma");
    EXPECT_EQ(load_node->attr.type, load_node->GetType());
    EXPECT_EQ(graph.FindNode("transpose"), nullptr);
    EXPECT_EQ(store_node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode(), load_node);
    EXPECT_EQ(load_node->outputs[0].attr.axis, original.axis);
    EXPECT_EQ(load_node->outputs[0].attr.repeats, original.repeats);
    EXPECT_EQ(load_node->outputs[0].attr.strides, original.strides);
    EXPECT_EQ(load_node->outputs[0].attr.vectorized_axis, transposed.vectorized_axis);
    EXPECT_EQ(load_node->outputs[0].attr.vectorized_strides, transposed.vectorized_strides);
    EXPECT_EQ(ascgen_utils::GetTemplateSemanticTransform(*load_node), ascgen_utils::template_semantic::kTranspose);
  }
}

TEST_F(TestOptimizerV2, PadNddmaOutputVectorizedStridesForStaticUnalignedInnerAxis) {
  af::AscGraph graph("pad_nddma_output");
  auto z0 = graph.CreateAxis("z0", af::Symbol(52));
  auto z1 = graph.CreateAxis("z1", af::Symbol(89));

  Data data("data", graph);
  data.y.dtype = af::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.x = data.y;
  load.y.dtype = af::DT_FLOAT;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {af::Symbol(52), af::Symbol(89)};
  *load.y.strides = {af::Symbol(89), One};
  *load.y.vectorized_axis = {z0.id, z1.id};
  *load.y.vectorized_strides = {af::Symbol(89), One};

  auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  ASSERT_EQ(PadNddmaOutputVectorizedStrides(graph), af::SUCCESS);
  // 89 * 4 = 356B 非 32B 对齐，内层行宽补齐到 96
  EXPECT_EQ(load_node->outputs[0].attr.vectorized_strides, (std::vector<af::Expression>{af::Symbol(96), One}));
}

TEST_F(TestOptimizerV2, KeepNddmaOutputVectorizedStridesWhenInnerAxisSymbolic) {
  af::AscGraph graph("pad_nddma_output_dynamic");
  auto z0 = graph.CreateAxis("z0", af::Symbol(52));
  auto z1 = graph.CreateAxis("z1", graph.CreateSizeVar("dynamic_tail"));

  Data data("data", graph);
  data.y.dtype = af::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.x = data.y;
  load.y.dtype = af::DT_FLOAT;
  load.attr.sched.axis = {z0.id, z1.id};
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {af::Symbol(52), z1.size};
  *load.y.strides = {z1.size, One};
  *load.y.vectorized_axis = {z0.id, z1.id};
  *load.y.vectorized_strides = {z1.size, One};

  auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  const auto original = load_node->outputs[0].attr.vectorized_strides;
  ASSERT_EQ(PadNddmaOutputVectorizedStrides(graph), af::SUCCESS);
  // 符号 stride 无法静态判定，保持原样，避免误伤动态 shape
  EXPECT_EQ(load_node->outputs[0].attr.vectorized_strides, original);
}

TEST_F(TestOptimizerV2, KeepNddmaOutputVectorizedStridesWhenOuterAxisDiscontinuous) {
  af::AscGraph graph("pad_nddma_output_outer_discontinuous");
  auto z0 = graph.CreateAxis("z0", af::Symbol(52));
  auto z1 = graph.CreateAxis("z1", af::Symbol(2));
  auto z2 = graph.CreateAxis("z2", af::Symbol(89));

  Data data("data", graph);
  data.y.dtype = af::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.x = data.y;
  load.y.dtype = af::DT_FLOAT;
  load.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load.y.axis = {z0.id, z1.id, z2.id};
  *load.y.repeats = {af::Symbol(52), af::Symbol(2), af::Symbol(89)};
  *load.y.strides = {af::Symbol(400), af::Symbol(89), One};
  *load.y.vectorized_axis = {z0.id, z1.id, z2.id};
  // 外层 400 为 batch/slice 跳变，非紧致连续值（2*89=178）
  *load.y.vectorized_strides = {af::Symbol(400), af::Symbol(89), One};

  auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  const auto original = load_node->outputs[0].attr.vectorized_strides;
  ASSERT_EQ(PadNddmaOutputVectorizedStrides(graph), af::SUCCESS);
  // 外层非稠密时不可按垫整后跨距重写，放弃该节点垫整，保持原样
  EXPECT_EQ(load_node->outputs[0].attr.vectorized_strides, original);
}

TEST_F(TestOptimizerV2, PadNddmaOutputVectorizedStridesWithDenseOuterAxis) {
  af::AscGraph graph("pad_nddma_output_dense_outer");
  auto z0 = graph.CreateAxis("z0", af::Symbol(52));
  auto z1 = graph.CreateAxis("z1", af::Symbol(2));
  auto z2 = graph.CreateAxis("z2", af::Symbol(89));

  Data data("data", graph);
  data.y.dtype = af::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.x = data.y;
  load.y.dtype = af::DT_FLOAT;
  load.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load.y.axis = {z0.id, z1.id, z2.id};
  *load.y.repeats = {af::Symbol(52), af::Symbol(2), af::Symbol(89)};
  *load.y.strides = {af::Symbol(2) * af::Symbol(89), af::Symbol(89), One};
  *load.y.vectorized_axis = {z0.id, z1.id, z2.id};
  // 紧致连续布局：次内维 89 非对齐触发垫整，外层为稠密乘积 2*89
  *load.y.vectorized_strides = {af::Symbol(2) * af::Symbol(89), af::Symbol(89), One};

  auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  ASSERT_EQ(PadNddmaOutputVectorizedStrides(graph), af::SUCCESS);
  // 89 * 4 = 356B 非 32B 对齐，次内维垫整到 96，外层按垫整后行距重写为 2*96
  EXPECT_EQ(load_node->outputs[0].attr.vectorized_strides,
            (std::vector<af::Expression>{af::Symbol(2) * af::Symbol(96), af::Symbol(96), One}));
}

TEST_F(TestOptimizerV2, PadNddmaOutputVectorizedStridesKeepBroadcastZeroStride) {
  af::AscGraph graph("pad_nddma_output_broadcast_outer");
  auto z0 = graph.CreateAxis("z0", af::Symbol(52));
  auto z1 = graph.CreateAxis("z1", af::Symbol(2));
  auto z2 = graph.CreateAxis("z2", af::Symbol(89));

  Data data("data", graph);
  data.y.dtype = af::DT_FLOAT;
  data.ir_attr.SetIndex(0);

  Load load("load");
  load.x = data.y;
  load.y.dtype = af::DT_FLOAT;
  load.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load.y.axis = {z0.id, z1.id, z2.id};
  *load.y.repeats = {af::Symbol(52), af::Symbol(2), af::Symbol(89)};
  *load.y.strides = {af::ops::Zero, af::Symbol(89), One};
  *load.y.vectorized_axis = {z0.id, z1.id, z2.id};
  // 外层为广播零 stride 轴，次内维 89 非对齐触发垫整
  *load.y.vectorized_strides = {af::ops::Zero, af::Symbol(89), One};

  auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  ASSERT_EQ(PadNddmaOutputVectorizedStrides(graph), af::SUCCESS);
  // 广播零 stride 轴保持为零，次内维垫整到 96
  EXPECT_EQ(load_node->outputs[0].attr.vectorized_strides,
            (std::vector<af::Expression>{af::ops::Zero, af::Symbol(96), One}));

  // Broadcasting the middle axis leaves the outer axis as the physical row stride.
  *load.y.strides = {af::Symbol(89), af::ops::Zero, One};
  *load.y.vectorized_strides = {af::Symbol(89), af::ops::Zero, One};
  ASSERT_EQ(PadNddmaOutputVectorizedStrides(graph), af::SUCCESS);
  EXPECT_EQ(load_node->outputs[0].attr.vectorized_strides,
            (std::vector<af::Expression>{af::Symbol(96), af::ops::Zero, One}));
}

namespace {
void BuildNddmaSplitBranch(af::AscGraph &graph, const std::vector<af::AxisId> &axes) {
  Data split_data("split_data", graph);
  split_data.y.dtype = af::DT_FLOAT;
  split_data.ir_attr.SetIndex(0);

  Load split_input("split_input");
  split_input.x = split_data.y;
  split_input.y.dtype = af::DT_FLOAT;
  split_input.attr.sched.axis = axes;
  *split_input.y.axis = axes;
  *split_input.y.repeats = {af::Symbol(52), af::Symbol(89)};
  *split_input.y.strides = {af::Symbol(89), One};
  *split_input.y.vectorized_axis = axes;
  *split_input.y.vectorized_strides = {af::Symbol(89), One};

  Split split("split");
  split.InstanceOutputy(2U);
  split.x = split_input.y;
  split.attr.sched.axis = axes;
  for (uint32_t i = 0U; i < 2U; ++i) {
    split.y[i].dtype = af::DT_FLOAT;
    *split.y[i].axis = axes;
    *split.y[i].repeats = {af::Symbol(52), af::Symbol(45)};
    *split.y[i].strides = {af::Symbol(45), One};
    *split.y[i].vectorized_axis = axes;
    *split.y[i].vectorized_strides = {af::Symbol(45), One};
  }

  Abs abs("abs");
  abs.x = split.y[0];
  abs.y.dtype = af::DT_FLOAT;
  abs.attr.sched.axis = axes;
  *abs.y.axis = axes;
  *abs.y.repeats = {af::Symbol(52), af::Symbol(45)};
  *abs.y.strides = {af::Symbol(45), One};
  *abs.y.vectorized_axis = axes;
  *abs.y.vectorized_strides = {af::Symbol(45), One};
}

void AddNddmaOtherLoad(af::AscGraph &graph, const std::vector<af::AxisId> &axes) {
  Data other_data("other_data", graph);
  other_data.y.dtype = af::DT_FLOAT;
  other_data.ir_attr.SetIndex(1);
  Load other_load("other_load");
  other_load.x = other_data.y;
  other_load.y.dtype = af::DT_FLOAT;
  other_load.attr.sched.axis = axes;
  *other_load.y.axis = axes;
  *other_load.y.repeats = {af::Symbol(52), af::Symbol(89)};
  *other_load.y.strides = {af::Symbol(89), One};
  *other_load.y.vectorized_axis = axes;
  *other_load.y.vectorized_strides = {af::Symbol(89), One};
}
}  // namespace

TEST_F(TestOptimizerV2, PadNddmaOutputVectorizedStridesSkipsSplitBoundary) {
  af::AscGraph graph("pad_nddma_output_split_boundary");
  auto z0 = graph.CreateAxis("z0", af::Symbol(52));
  auto z1 = graph.CreateAxis("z1", af::Symbol(89));
  const std::vector<af::AxisId> axes = {z0.id, z1.id};
  BuildNddmaSplitBranch(graph, axes);
  AddNddmaOtherLoad(graph, axes);

  ASSERT_EQ(PadNddmaOutputVectorizedStrides(graph), af::SUCCESS);

  // Split 的直接输入生产者不能被垫整，否则 Split 源带 padding。
  EXPECT_EQ(graph.FindNode("split_input")->outputs[0].attr.vectorized_strides,
            (std::vector<af::Expression>{af::Symbol(89), One}));
  // Split 两个输出都保持紧凑，避免只垫 outputs[0] 造成 y[0]/y[1] 布局不一致。
  EXPECT_EQ(graph.FindNode("split")->outputs[0].attr.vectorized_strides,
            (std::vector<af::Expression>{af::Symbol(45), One}));
  EXPECT_EQ(graph.FindNode("split")->outputs[1].attr.vectorized_strides,
            (std::vector<af::Expression>{af::Symbol(45), One}));
  // 参考 Reduce：Split 输出保持紧凑，在需要 padded 的消费边上插 Pad，下游继续按 padded 布局走。
  auto abs_node = graph.FindNode("abs");
  ASSERT_NE(abs_node, nullptr);
  auto pad_node = std::dynamic_pointer_cast<af::AscNode>(abs_node->inputs[0].anchor.GetOwnerNode());
  ASSERT_NE(pad_node, nullptr);
  EXPECT_EQ(pad_node->GetType(), af::ascir_op::Pad::Type);
  const std::vector<af::Expression> padded = {af::Symbol(48), One};
  EXPECT_EQ(pad_node->outputs[0].attr.vectorized_strides, padded);
  EXPECT_EQ(abs_node->outputs[0].attr.vectorized_strides, padded);
  // 非 Split 边界节点仍按 NDDMA 目的侧要求垫整。
  EXPECT_EQ(graph.FindNode("other_load")->outputs[0].attr.vectorized_strides,
            (std::vector<af::Expression>{af::Symbol(96), One}));
}

namespace {
// 构造 Data->Load->Broadcast->Store->Output 图，窗口轴为{z0, z1(TileInner)}，
// z1 位于 i=1>0 触发 IsVectorizedAxisDoubleCut；input_vec_strides 为 Load 输出的向量化步长
// 构建transpose+brc双切分图（Data→load0→broadcast→store→Output，z1为TileInner双切分轴）。
// input_vec_strides指定load0输出窗口的vectorized_strides；为空时取"多行紧凑"形态
// （非尾轴stride=尾轴逻辑大小，行间无padding）。multi_row=true时窗口含多行（非尾轴
// repeats取s0），否则单行（非尾轴repeats为1）。返回load0尾轴逻辑大小表达式。
af::Expression BuildTransposeBrcDropGraph(af::AscGraph &graph, const std::vector<af::Expression> &input_vec_strides,
                                          const bool multi_row = false) {
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  graph.FindAxis(z1.id)->type = af::Axis::Type::kAxisTypeTileInner;

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::Symbol(1)};
  af::Expression non_tail_repeat = af::Symbol(1);
  if (multi_row) {
    non_tail_repeat = s0;
  }
  *load0.y.repeats = {non_tail_repeat, s1};
  *load0.y.vectorized_axis = {z0.id, z1.id};
  if (input_vec_strides.empty()) {
    *load0.y.vectorized_strides = {s1, af::Symbol(1)};
  } else {
    *load0.y.vectorized_strides = input_vec_strides;
  }

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id};
  *broadcast.y.axis = {z0.id, z1.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1, af::Symbol(1)};
  *broadcast.y.repeats = {s0, s1};
  *broadcast.y.vectorized_axis = {z0.id, z1.id};
  *broadcast.y.vectorized_strides = {s1, af::Symbol(1)};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::Symbol(1)};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);

  return s1;
}

// 双切分+非scalar输入，但输入仅剩尾轴一行真实数据（非尾轴全广播）：src连续，不drop
TEST_F(TestOptimizerV2, TransposeBrcDrop_KeepTemplateWhenInputSingleContiguousRow) {
  af::AscGraph graph("brc_single_row");
  BuildTransposeBrcDropGraph(graph, {af::Symbol(0), af::Symbol(1)});
  bool is_need_drop = true;
  EXPECT_EQ(NddmaTemplate::IsNeedDropTransposeBrcFuse(graph, is_need_drop), af::SUCCESS);
  EXPECT_FALSE(is_need_drop);
}

// 双切分+非scalar输入，输入多行且行间存在32B对齐padding跳写（行stride不等于尾轴逻辑大小）：src不连续，drop
TEST_F(TestOptimizerV2, TransposeBrcDrop_DropTemplateWhenInputRowsPadded) {
  af::AscGraph graph("brc_padded_rows");
  BuildTransposeBrcDropGraph(graph, {af::Symbol(16), af::Symbol(1)}, true);
  bool is_need_drop = false;
  EXPECT_EQ(NddmaTemplate::IsNeedDropTransposeBrcFuse(graph, is_need_drop), af::SUCCESS);
  EXPECT_TRUE(is_need_drop);
}

// 双切分+非scalar输入，输入多行紧凑排布（行stride等于尾轴逻辑大小，无padding）：src连续，不drop
TEST_F(TestOptimizerV2, TransposeBrcDrop_KeepTemplateWhenInputRowsCompact) {
  af::AscGraph graph("brc_compact_rows");
  BuildTransposeBrcDropGraph(graph, {}, true);
  bool is_need_drop = true;
  EXPECT_EQ(NddmaTemplate::IsNeedDropTransposeBrcFuse(graph, is_need_drop), af::SUCCESS);
  EXPECT_FALSE(is_need_drop);
}

// 双切分+输入全广播（scalar形态）：维持原有不drop行为
TEST_F(TestOptimizerV2, TransposeBrcDrop_KeepTemplateWhenInputScalar) {
  af::AscGraph graph("brc_scalar");
  BuildTransposeBrcDropGraph(graph, {af::Symbol(0), af::Symbol(0)});
  bool is_need_drop = true;
  EXPECT_EQ(NddmaTemplate::IsNeedDropTransposeBrcFuse(graph, is_need_drop), af::SUCCESS);
  EXPECT_FALSE(is_need_drop);
}

// 双切分+非scalar输入，窗口内存在多根非尾轴真实数据：保守视为不连续，drop
TEST_F(TestOptimizerV2, TransposeBrcDrop_DropTemplateWhenMultipleRealNonTailAxes) {
  af::AscGraph graph("brc_multi_real_axes");
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);
  graph.FindAxis(z1.id)->type = af::Axis::Type::kAxisTypeTileInner;

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id, z2.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id, z2.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s2, s2, af::Symbol(1)};
  *load0.y.repeats = {af::Symbol(1), af::Symbol(1), s2};
  *load0.y.vectorized_axis = {z0.id, z1.id, z2.id};
  *load0.y.vectorized_strides = {af::Symbol(1), af::Symbol(1), af::Symbol(1)};

  Broadcast broadcast("broadcast");
  broadcast.x = load0.y;
  broadcast.attr.sched.axis = {z0.id, z1.id, z2.id};
  *broadcast.y.axis = {z0.id, z1.id, z2.id};
  broadcast.y.dtype = af::DT_FLOAT;
  *broadcast.y.strides = {s1 * s2, s2, af::Symbol(1)};
  *broadcast.y.repeats = {s0, s1, s2};
  *broadcast.y.vectorized_axis = {z0.id, z1.id, z2.id};
  *broadcast.y.vectorized_strides = {s1 * s2, s2, af::Symbol(1)};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id, z2.id};
  store_op.x = broadcast.y;
  *store_op.y.axis = {z0.id, z1.id, z2.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1 * s2, s2, af::Symbol(1)};
  *store_op.y.repeats = {s0, s1, s2};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);

  bool is_need_drop = false;
  EXPECT_EQ(NddmaTemplate::IsNeedDropTransposeBrcFuse(graph, is_need_drop), af::SUCCESS);
  EXPECT_TRUE(is_need_drop);
}

// 构建链式广播图（Data→load0→brc1→brc2→store→Output，z1为TileInner双切分轴）：
// load0窗口为"非尾轴全广播"的单行连续形态；brc1输出窗口由brc1_contiguous决定
// （true=多行紧凑，行stride=尾轴逻辑大小；false=行间padding跳写，行stride≠尾轴逻辑大小）。
void BuildTransposeBrcChainedDropGraph(af::AscGraph &graph, const bool brc1_contiguous) {
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  graph.FindAxis(z1.id)->type = af::Axis::Type::kAxisTypeTileInner;

  Data data0("data0", graph);
  data0.y.dtype = af::DT_FLOAT;
  data0.ir_attr.SetIndex(0);

  Load load0("load0");
  load0.attr.sched.axis = {z0.id, z1.id};
  load0.x = data0.y;
  *load0.y.axis = {z0.id, z1.id};
  load0.y.dtype = af::DT_FLOAT;
  *load0.y.strides = {s1, af::Symbol(1)};
  *load0.y.repeats = {af::Symbol(1), s1};
  *load0.y.vectorized_axis = {z0.id, z1.id};
  *load0.y.vectorized_strides = {af::Symbol(0), af::Symbol(1)};

  Broadcast broadcast1("broadcast1");
  broadcast1.x = load0.y;
  broadcast1.attr.sched.axis = {z0.id, z1.id};
  *broadcast1.y.axis = {z0.id, z1.id};
  broadcast1.y.dtype = af::DT_FLOAT;
  *broadcast1.y.strides = {s1, af::Symbol(1)};
  *broadcast1.y.repeats = {s0, s1};
  *broadcast1.y.vectorized_axis = {z0.id, z1.id};
  if (brc1_contiguous) {
    *broadcast1.y.vectorized_strides = {s1, af::Symbol(1)};
  } else {
    *broadcast1.y.vectorized_strides = {af::Symbol(16), af::Symbol(1)};
  }

  Broadcast broadcast2("broadcast2");
  broadcast2.x = broadcast1.y;
  broadcast2.attr.sched.axis = {z0.id, z1.id};
  *broadcast2.y.axis = {z0.id, z1.id};
  broadcast2.y.dtype = af::DT_FLOAT;
  *broadcast2.y.strides = {s1, af::Symbol(1)};
  *broadcast2.y.repeats = {s0, s1};
  *broadcast2.y.vectorized_axis = {z0.id, z1.id};
  *broadcast2.y.vectorized_strides = {s1, af::Symbol(1)};

  Store store_op("store");
  store_op.attr.sched.axis = {z0.id, z1.id};
  store_op.x = broadcast2.y;
  *store_op.y.axis = {z0.id, z1.id};
  store_op.y.dtype = af::DT_FLOAT;
  *store_op.y.strides = {s1, af::Symbol(1)};
  *store_op.y.repeats = {s0, s1};

  Output output_op("output");
  output_op.x = store_op.y;
  output_op.y.dtype = af::DT_FLOAT;
  output_op.ir_attr.SetIndex(8);
}

// 链式广播下brc2的src是brc1的输出缓冲：最深load窗口连续而brc1输出不连续时，
// 连续性按直接输入（brc1输出）判定，src不连续，模板drop
TEST_F(TestOptimizerV2, TransposeBrcDrop_DropTemplateWhenChainedBrcInputNotContiguous) {
  af::AscGraph graph("brc_chained_not_contiguous");
  BuildTransposeBrcChainedDropGraph(graph, false);
  bool is_need_drop = false;
  EXPECT_EQ(NddmaTemplate::IsNeedDropTransposeBrcFuse(graph, is_need_drop), af::SUCCESS);
  EXPECT_TRUE(is_need_drop);
}

// 链式广播且brc1输出为多行紧凑连续：brc1与brc2的直接输入均连续，不drop
TEST_F(TestOptimizerV2, TransposeBrcDrop_KeepTemplateWhenChainedBrcInputContiguous) {
  af::AscGraph graph("brc_chained_contiguous");
  BuildTransposeBrcChainedDropGraph(graph, true);
  bool is_need_drop = true;
  EXPECT_EQ(NddmaTemplate::IsNeedDropTransposeBrcFuse(graph, is_need_drop), af::SUCCESS);
  EXPECT_FALSE(is_need_drop);
}

// axis与repeats不等长（ReorderRepeats重排后可能出现的形态）：尾轴下标越出repeats范围时
// 保守视为不连续，模板drop（且不产生越界读）
TEST_F(TestOptimizerV2, TransposeBrcDrop_DropTemplateWhenRepeatsShorterThanAxis) {
  af::AscGraph graph("brc_repeats_shorter");
  const auto tail_size = BuildTransposeBrcDropGraph(graph, {}, true);
  for (const auto &node : graph.GetAllNodes()) {
    if (std::string(node->GetNamePtr()) != "load0") {
      continue;
    }
    node->outputs[0].attr.repeats = {tail_size};
  }
  bool is_need_drop = false;
  EXPECT_EQ(NddmaTemplate::IsNeedDropTransposeBrcFuse(graph, is_need_drop), af::SUCCESS);
  EXPECT_TRUE(is_need_drop);
}

// 给 op 的输出设置完整的 schedule/tensor attr（repeats 非全 1，表示张量视图）
template <typename Op>
void SetFullTensorAttrs(Op &op, const std::vector<af::AxisId> &axes, const std::vector<af::Expression> &repeats,
                        const std::vector<af::Expression> &strides, af::ComputeType compute_type, ge::DataType dtype) {
  op.attr.sched.axis = axes;
  op.attr.sched.loop_axis = axes.front();
  op.attr.api.compute_type = compute_type;
  op.attr.api.type = af::ApiType::kAPITypeCompute;
  op.y.dtype = dtype;
  *op.y.axis = axes;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
  *op.y.vectorized_axis = axes;
  *op.y.vectorized_strides = strides;
}

// 断言：RandInt low 直连专属克隆标量（快路径）、广播留给 Mul；high（单输出）折叠成原标量
void ExpectRandIntLowHighScalar(af::AscGraph &graph) {
  const auto rand_node = graph.FindNode("rand");
  const auto mul_node = graph.FindNode("mul");
  ASSERT_NE(rand_node, nullptr);
  ASSERT_NE(mul_node, nullptr);
  auto peer_owner_name = [](const af::AscNodePtr &node, int idx) -> std::string {
    const auto in_anchor = node->GetInDataAnchor(idx);
    if (in_anchor == nullptr || in_anchor->GetPeerOutAnchor() == nullptr) {
      return "";
    }
    return std::string(in_anchor->GetPeerOutAnchor()->GetOwnerNode()->GetNamePtr());
  };
  // low 与 Mul 共享广播：RandInt 改读专属克隆标量（走快路径），广播留给 Mul
  EXPECT_EQ(peer_owner_name(rand_node, 2), "low_s_for_brc_low");
  // high 只被 RandInt 使用（单输出），整体折叠成原标量
  EXPECT_EQ(peer_owner_name(rand_node, 3), "high_s");
  EXPECT_NE(graph.FindNode("brc_low"), nullptr);
  EXPECT_EQ(graph.FindNode("brc_high"), nullptr);
  EXPECT_EQ(peer_owner_name(mul_node, 0), "brc_low");
}

// 回归：共享标量广播无法整体折叠时，RandInt 走专属克隆标量（快路径），不与被保留的广播共用同一个 Scalar。
// low 广播同时喂 RandInt.x3 与 Mul（Mul 是 VF 且不在 Micro-Scalar 白名单，无法整体折叠）。
TEST_F(TestOptimizerV2, ScalarBroadcastOptimization_RandIntLowHighStayScalarWithOtherConsumer) {
  // 直接跑单 pass，需显式指定 v2 平台以解析 codegen impl
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("randint_scalar_low_high_with_other_consumer");
  const auto s0 = graph.CreateSizeVar(16);
  const auto s1 = graph.CreateSizeVar(32);
  const auto z0 = graph.CreateAxis("z0", s0);
  const auto z1 = graph.CreateAxis("z1", s1);
  const std::vector<af::AxisId> axes{z0.id, z1.id};
  const std::vector<af::Expression> rep{s0, s1};
  const std::vector<af::Expression> str{s1, af::ops::One};

  af::ascir_op::Scalar seed_s("seed_s", graph);
  seed_s.ir_attr.SetValue("42");
  seed_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Scalar low_s("low_s", graph);
  low_s.ir_attr.SetValue("0");
  low_s.y.dtype = ge::DT_INT64;
  af::ascir_op::Scalar high_s("high_s", graph);
  high_s.ir_attr.SetValue("24");
  high_s.y.dtype = ge::DT_INT64;

  af::ascir_op::Broadcast brc_low("brc_low");
  brc_low.x = low_s.y;
  SetFullTensorAttrs(brc_low, axes, rep, str, af::ComputeType::kComputeBroadcast, ge::DT_INT64);
  af::ascir_op::Broadcast brc_high("brc_high");
  brc_high.x = high_s.y;
  SetFullTensorAttrs(brc_high, axes, rep, str, af::ComputeType::kComputeBroadcast, ge::DT_INT64);

  af::ascir_op::Data counter_d("counter_d", graph);
  counter_d.ir_attr.SetIndex(0);
  counter_d.y.dtype = ge::DT_INT32;
  af::ascir_op::Load counter_l("counter_l");
  counter_l.x = counter_d.y;
  SetFullTensorAttrs(counter_l, axes, rep, str, af::ComputeType::kComputeLoad, ge::DT_INT32);

  af::ascir_op::Data other_d("other_d", graph);
  other_d.ir_attr.SetIndex(1);
  other_d.y.dtype = ge::DT_INT64;
  af::ascir_op::Load other_l("other_l");
  other_l.x = other_d.y;
  SetFullTensorAttrs(other_l, axes, rep, str, af::ComputeType::kComputeLoad, ge::DT_INT64);

  af::ascir_op::RandInt rand_op("rand");
  rand_op.x1 = seed_s.y;
  rand_op.x2 = counter_l.y;
  rand_op.x3 = brc_low.y;
  rand_op.x4 = brc_high.y;
  SetFullTensorAttrs(rand_op, axes, rep, str, af::ComputeType::kComputeElewise, ge::DT_INT64);

  // Mul 也消费 brc_low：作为"其它算子"，阻断整体折叠
  af::ascir_op::Mul mul_op("mul");
  mul_op.x1 = brc_low.y;
  mul_op.x2 = other_l.y;
  SetFullTensorAttrs(mul_op, axes, rep, str, af::ComputeType::kComputeElewise, ge::DT_INT64);

  optimize::ScalarBroadcastOptimizationPass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  ExpectRandIntLowHighScalar(graph);
}

// ---------------------------------------------------------------------------
// FoldRandOffsetArangePass：把 seeded Rand/Randn 的
//   Add(Broadcast(Arange(0,1)), Broadcast(Arange(0,cols)))
// offset 链折叠成单个连续性 Arange，使间接加载模板可通过 merge 连续性判定。
// ---------------------------------------------------------------------------
namespace {

void SetOffsetChainAttrs(af::ascir_op::Arange &arange, af::ascir_op::Broadcast &brc,
                         const std::vector<af::AxisId> &axes, const std::vector<af::Expression> &repeats,
                         const std::vector<af::Expression> &strides, ge::DataType dtype) {
  arange.attr.sched.axis = axes;
  arange.attr.sched.loop_axis = axes.front();
  arange.attr.api.compute_type = af::ComputeType::kComputeElewise;
  arange.y.dtype = dtype;
  *arange.y.axis = axes;
  *arange.y.repeats = repeats;
  *arange.y.strides = strides;
  *arange.y.vectorized_axis = axes;
  *arange.y.vectorized_strides = strides;

  brc.attr.sched.axis = axes;
  brc.attr.sched.loop_axis = axes.front();
  brc.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc.y.dtype = dtype;
  *brc.y.axis = axes;
  *brc.y.repeats = repeats;
  *brc.y.strides = strides;
  *brc.y.vectorized_axis = axes;
  *brc.y.vectorized_strides = strides;
}

struct RandOffsetGraphNodes {
  af::AscNodePtr rand;
  af::AscNodePtr add;
  af::AscNodePtr inner_arange;
  af::AscNodePtr outer_arange;
};

struct RandOffset4DGraphNodes {
  af::AscNodePtr rand;
  af::AscNodePtr add;
  af::AscNodePtr add1;
  af::AscNodePtr add2;
  af::AscNodePtr arange;
  af::AscNodePtr arange1;
  af::AscNodePtr arange2;
  af::AscNodePtr arange3;
};

void SetupRandSeedLoad(af::ascir_op::Data &data, af::ascir_op::Load &seed_load, const std::vector<af::AxisId> &axes) {
  data.ir_attr.SetIndex(0);
  data.y.dtype = ge::DT_INT64;
  seed_load.x = data.y;
  const std::vector<af::Expression> ones(axes.size(), af::ops::One);
  const std::vector<af::Expression> zeros(axes.size(), af::ops::Zero);
  SetFullTensorAttrs(seed_load, axes, ones, zeros, af::ComputeType::kComputeLoad, ge::DT_INT64);
}

void SetupOffsetArangePair(af::ascir_op::Arange &inner_arange, af::ascir_op::Broadcast &inner_brc,
                           af::ascir_op::Arange &outer_arange, af::ascir_op::Broadcast &outer_brc,
                           const std::vector<af::AxisId> &axes, const std::vector<af::Expression> &full_rep,
                           const std::vector<af::Expression> &full_str, const af::Expression &outer_step) {
  inner_arange.ir_attr.SetBase(af::Symbol(0));
  inner_arange.ir_attr.SetStep(af::Symbol(1));
  inner_brc.x = inner_arange.y;
  SetOffsetChainAttrs(inner_arange, inner_brc, axes, full_rep, full_str, ge::DT_INT32);
  // inner：只沿最内层取值，外层为广播轴。
  *inner_arange.y.repeats = {af::ops::One, full_rep.back()};
  *inner_arange.y.strides = {af::ops::Zero, af::ops::One};

  outer_arange.ir_attr.SetBase(af::Symbol(0));
  outer_arange.ir_attr.SetStep(outer_step);
  outer_brc.x = outer_arange.y;
  SetOffsetChainAttrs(outer_arange, outer_brc, axes, full_rep, full_str, ge::DT_INT32);
  // outer：只沿最外层取值，最内层为广播轴。
  *outer_arange.y.repeats = {full_rep.front(), af::ops::One};
  *outer_arange.y.strides = {af::ops::One, af::ops::Zero};
}

void SetupRandOrRandn(af::AscGraph &graph, const bool is_randn, const std::vector<af::AxisId> &axes,
                      const std::vector<af::Expression> &full_rep, const std::vector<af::Expression> &full_str,
                      const af::AscOpOutput &seed, const af::AscOpOutput &offset) {
  if (is_randn) {
    af::ascir_op::Randn rand_op("rand");
    rand_op.seed = seed;
    rand_op.offset = offset;
    SetFullTensorAttrs(rand_op, axes, full_rep, full_str, af::ComputeType::kComputeElewise, ge::DT_FLOAT);
    return;
  }
  af::ascir_op::Rand rand_op("rand");
  rand_op.seed = seed;
  rand_op.offset = offset;
  SetFullTensorAttrs(rand_op, axes, full_rep, full_str, af::ComputeType::kComputeElewise, ge::DT_FLOAT);
}

struct RandOffset4DView {
  std::vector<af::AxisId> axes;
  std::vector<af::Expression> full_rep;
  std::vector<af::Expression> full_str;
};

struct RandOffsetLeafView {
  std::vector<af::Expression> repeats;
  std::vector<af::Expression> strides;
};

RandOffsetLeafView MakeRandOffsetLeafView(size_t axis_count, size_t active_axis, const af::Expression &axis_size) {
  std::vector<af::Expression> repeats(axis_count, af::ops::One);
  std::vector<af::Expression> strides(axis_count, af::ops::Zero);
  repeats[active_axis] = axis_size;
  strides[active_axis] = af::ops::One;
  return {repeats, strides};
}

void BuildRandOffset4DLeaf(af::AscGraph &graph, const RandOffset4DView &view, const char *arange_name,
                           const char *brc_name, const af::Expression &step,
                           const std::vector<af::Expression> &chain_rep, const std::vector<af::Expression> &chain_str,
                           const RandOffsetLeafView &leaf_view, const std::vector<af::Expression> &brc_rep,
                           const std::vector<af::Expression> &brc_str) {
  af::ascir_op::Arange arange(arange_name, graph);
  af::ascir_op::Broadcast brc(brc_name);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(step);
  brc.x = arange.y;
  SetOffsetChainAttrs(arange, brc, view.axes, chain_rep, chain_str, ge::DT_INT32);
  *arange.y.repeats = leaf_view.repeats;
  *arange.y.strides = leaf_view.strides;
  *brc.y.repeats = brc_rep;
  *brc.y.strides = brc_str;
}

void BuildRandOffset4DAdd(af::AscGraph &graph, const RandOffset4DView &view, const char *add_name, const char *x1_name,
                          const char *x2_name, const std::vector<af::Expression> &repeats,
                          const std::vector<af::Expression> &strides) {
  af::ascir_op::Add add(add_name);
  af::Operator x1 = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(x1_name));
  af::Operator x2 = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(x2_name));
  add.x1 = af::AscOpOutput(&x1, 0U);
  add.x2 = af::AscOpOutput(&x2, 0U);
  SetFullTensorAttrs(add, view.axes, repeats, strides, af::ComputeType::kComputeElewise, ge::DT_INT32);
}

void BuildRandOffset4DBroadcast(af::AscGraph &graph, const RandOffset4DView &view, const char *brc_name,
                                const char *x_name, const std::vector<af::Expression> &repeats,
                                const std::vector<af::Expression> &strides) {
  af::ascir_op::Broadcast brc(brc_name);
  af::Operator x = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(x_name));
  brc.x = af::AscOpOutput(&x, 0U);
  SetFullTensorAttrs(brc, view.axes, repeats, strides, af::ComputeType::kComputeBroadcast, ge::DT_INT32);
}

void SetupRandOrRandnFromNodes(af::AscGraph &graph, const RandOffset4DView &view, const char *seed_name,
                               const char *offset_name, const bool is_randn) {
  af::Operator seed = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(seed_name));
  af::Operator offset = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(offset_name));
  SetupRandOrRandn(graph, is_randn, view.axes, view.full_rep, view.full_str, af::AscOpOutput(&seed, 0U),
                   af::AscOpOutput(&offset, 0U));
}

void CollectRandOffset4DGraphNodes(const af::AscGraph &graph, RandOffset4DGraphNodes &nodes) {
  nodes.rand = graph.FindNode("rand");
  nodes.add = graph.FindNode("add");
  nodes.add1 = graph.FindNode("add1");
  nodes.add2 = graph.FindNode("add2");
  nodes.arange = graph.FindNode("arange");
  nodes.arange1 = graph.FindNode("arange1");
  nodes.arange2 = graph.FindNode("arange2");
  nodes.arange3 = graph.FindNode("arange3");
  EXPECT_NE(nodes.rand, nullptr);
  EXPECT_NE(nodes.add, nullptr);
}

// 构造 2D [16, 4096] 场景与 0021 一致的 offset 链：
//   arange(0,1) 视图 (1,4096) strides (0,1)
//   arange1(0,4096) 视图 (16,1) strides (1,0)
//   两者各自 Broadcast 到 (16,4096) strides (4096,1)，再 Add。
RandOffsetGraphNodes BuildRandOffsetGraph(af::AscGraph &graph, const char *rand_type = "Rand") {
  const auto s0 = graph.CreateSizeVar("s0");
  const auto s1 = graph.CreateSizeVar("s1");
  const auto z0 = graph.CreateAxis("z0", s0);
  const auto z1 = graph.CreateAxis("z1", s1);
  const std::vector<af::AxisId> axes{z0.id, z1.id};
  const std::vector<af::Expression> full_rep{s0, s1};
  const std::vector<af::Expression> full_str{s1, af::ops::One};

  af::ascir_op::Data data("data", graph);
  af::ascir_op::Load seed_load("seed_load");
  SetupRandSeedLoad(data, seed_load, axes);
  af::ascir_op::Arange inner_arange("arange", graph);
  af::ascir_op::Broadcast inner_brc("broadcast2");
  af::ascir_op::Arange outer_arange("arange1", graph);
  af::ascir_op::Broadcast outer_brc("broadcast3");
  SetupOffsetArangePair(inner_arange, inner_brc, outer_arange, outer_brc, axes, full_rep, full_str, s1);

  af::ascir_op::Add add("add");
  add.x1 = inner_brc.y;
  add.x2 = outer_brc.y;
  SetFullTensorAttrs(add, axes, full_rep, full_str, af::ComputeType::kComputeElewise, ge::DT_INT32);
  SetupRandOrRandn(graph, std::string(rand_type) == "Randn", axes, full_rep, full_str, seed_load.y, add.y);

  RandOffsetGraphNodes nodes;
  nodes.rand = graph.FindNode("rand");
  nodes.add = graph.FindNode("add");
  nodes.inner_arange = graph.FindNode("arange");
  nodes.outer_arange = graph.FindNode("arange1");
  EXPECT_NE(nodes.rand, nullptr);
  EXPECT_NE(nodes.add, nullptr);
  EXPECT_NE(nodes.inner_arange, nullptr);
  EXPECT_NE(nodes.outer_arange, nullptr);
  return nodes;
}

// 构造与 0023 一致的 4D offset 树（4 个 Arange 逐层 Add，BroadcastBackward 在中间 Add 后插入 Broadcast）：
//   arange(0,1)             视图 (1,1,1,s3)     strides (0,0,0,1)
//   arange1(0,s2*s3)        视图 (1,s1,1,1)     strides (0,1,0,0)
//   arange2(0,s3)           视图 (1,1,s2,1)     strides (0,0,1,0)
//   arange3(0,s1*s2*s3)     视图 (s0,1,1,1)     strides (1,0,0,0)
// 顶层 add2 输出视图 (s0,s1,s2,s3) strides (s1*s2*s3,s2*s3,s3,1)。
RandOffset4DGraphNodes BuildRandOffset4DGraph(af::AscGraph &graph, const char *rand_type = "Rand") {
  const auto s0 = graph.CreateSizeVar("s0");
  const auto s1 = graph.CreateSizeVar("s1");
  const auto s2 = graph.CreateSizeVar("s2");
  const auto s3 = graph.CreateSizeVar("s3");
  const auto z0 = graph.CreateAxis("z0", s0);
  const auto z1 = graph.CreateAxis("z1", s1);
  const auto z2 = graph.CreateAxis("z2", s2);
  const auto z3 = graph.CreateAxis("z3", s3);
  const RandOffset4DView view{{z0.id, z1.id, z2.id, z3.id},
                              {s0, s1, s2, s3},
                              {af::sym::Mul(af::sym::Mul(s1, s2), s3), af::sym::Mul(s2, s3), s3, af::ops::One}};
  // add 输出 (1,s1,1,s3) 与 broadcast_backward 展开后的 (1,s1,s2,s3) 视图，与 0023 的中间形态一致。
  const std::vector<af::Expression> add0_rep{af::ops::One, s1, af::ops::One, s3};
  const std::vector<af::Expression> add0_str{af::ops::Zero, s3, af::ops::Zero, af::ops::One};
  const std::vector<af::Expression> add1_rep{af::ops::One, s1, s2, s3};
  const std::vector<af::Expression> add1_str{af::ops::Zero, af::sym::Mul(s2, s3), s3, af::ops::One};

  af::ascir_op::Data data("data", graph);
  af::ascir_op::Load seed_load("seed_load");
  SetupRandSeedLoad(data, seed_load, view.axes);

  // 4 个叶 Arange：各自仅沿一个轴推进，其它轴 repeat=1/stride=0。
  BuildRandOffset4DLeaf(graph, view, "arange", "broadcast5", af::Symbol(1), view.full_rep, view.full_str,
                        MakeRandOffsetLeafView(4U, 3U, s3), add0_rep, add0_str);
  BuildRandOffset4DLeaf(graph, view, "arange1", "broadcast9", af::sym::Mul(s2, s3), view.full_rep, view.full_str,
                        MakeRandOffsetLeafView(4U, 1U, s1), add0_rep, add0_str);
  BuildRandOffset4DAdd(graph, view, "add", "broadcast5", "broadcast9", add0_rep, add0_str);
  // BroadcastBackward 在中间 Add 输出上插入的透传 Broadcast（8 轴展开）。
  BuildRandOffset4DBroadcast(graph, view, "backward_broadcast_graph_hint/add_2", "add", add1_rep, add1_str);
  BuildRandOffset4DLeaf(graph, view, "arange2", "broadcast11", s3, view.full_rep, view.full_str,
                        MakeRandOffsetLeafView(4U, 2U, s2), add1_rep, add1_str);
  BuildRandOffset4DAdd(graph, view, "add1", "backward_broadcast_graph_hint/add_2", "broadcast11", add1_rep, add1_str);
  BuildRandOffset4DBroadcast(graph, view, "backward_broadcast_graph_hint/add1_0", "add1", view.full_rep, view.full_str);
  BuildRandOffset4DLeaf(graph, view, "arange3", "broadcast13", af::sym::Mul(af::sym::Mul(s1, s2), s3), view.full_rep,
                        view.full_str, MakeRandOffsetLeafView(4U, 0U, s0), view.full_rep, view.full_str);
  BuildRandOffset4DAdd(graph, view, "add2", "backward_broadcast_graph_hint/add1_0", "broadcast13", view.full_rep,
                       view.full_str);
  SetupRandOrRandnFromNodes(graph, view, "seed_load", "add2", std::string(rand_type) == "Randn");

  RandOffset4DGraphNodes nodes;
  CollectRandOffset4DGraphNodes(graph, nodes);
  EXPECT_NE(nodes.add1, nullptr);
  EXPECT_NE(nodes.add2, nullptr);
  return nodes;
}

// 0023 形态：输出轴序被置换为 (a0, a2, a1, a3)，四个叶 Arange 的常量 step 依次为 1/128/8192/65536，
// 输出 strides 为未置换的物理顺序，因此不能折叠为连续 Arange，只能写成 dense-row 注解。
RandOffset4DGraphNodes BuildPermutedRandOffset4DGraph(af::AscGraph &graph, const char *rand_type = "Rand") {
  const auto s0 = graph.CreateSizeVar(4L);
  const auto s1 = graph.CreateSizeVar(8L);
  const auto s2 = graph.CreateSizeVar(64L);
  const auto s3 = graph.CreateSizeVar(128L);
  const auto z0 = graph.CreateAxis("z0", s0);
  const auto z1 = graph.CreateAxis("z1", s1);
  const auto z2 = graph.CreateAxis("z2", s2);
  const auto z3 = graph.CreateAxis("z3", s3);
  const RandOffset4DView view{{z0.id, z2.id, z1.id, z3.id},
                              {s0, s2, s1, s3},
                              {af::Symbol(65536L), af::Symbol(128L), af::Symbol(8192L), af::ops::One}};
  // 输出视图按未置换的物理布局排列，strides 与置换后的 offset 系数不一致。
  const std::vector<af::Expression> out_rep{s0, s1, s2, s3};
  const std::vector<af::Expression> out_str{af::Symbol(65536L), af::Symbol(8192L), af::Symbol(128L), af::ops::One};

  af::ascir_op::Data data("data", graph);
  af::ascir_op::Load seed_load("seed_load");
  SetupRandSeedLoad(data, seed_load, view.axes);

  BuildRandOffset4DLeaf(graph, view, "arange", "broadcast0", af::ops::One, out_rep, out_str,
                        MakeRandOffsetLeafView(4U, 3U, s3), view.full_rep, view.full_str);
  BuildRandOffset4DLeaf(graph, view, "arange1", "broadcast1", af::Symbol(8192L), out_rep, out_str,
                        MakeRandOffsetLeafView(4U, 2U, s1), view.full_rep, view.full_str);
  BuildRandOffset4DLeaf(graph, view, "arange2", "broadcast2", af::Symbol(128L), out_rep, out_str,
                        MakeRandOffsetLeafView(4U, 1U, s2), view.full_rep, view.full_str);
  BuildRandOffset4DLeaf(graph, view, "arange3", "broadcast3", af::Symbol(65536L), out_rep, out_str,
                        MakeRandOffsetLeafView(4U, 0U, s0), view.full_rep, view.full_str);
  BuildRandOffset4DAdd(graph, view, "add0", "broadcast0", "broadcast1", view.full_rep, view.full_str);
  BuildRandOffset4DAdd(graph, view, "add1", "add0", "broadcast2", view.full_rep, view.full_str);
  BuildRandOffset4DAdd(graph, view, "add", "add1", "broadcast3", view.full_rep, view.full_str);
  SetupRandOrRandnFromNodes(graph, view, "seed_load", "add", std::string(rand_type) == "Randn");

  RandOffset4DGraphNodes nodes;
  CollectRandOffset4DGraphNodes(graph, nodes);
  return nodes;
}

}  // namespace

TEST_F(TestOptimizerV2, FoldRandOffsetArange_FoldsBroadcastAddChainIntoContiguousArange) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_rand_offset_arange");
  auto nodes = BuildRandOffsetGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  const int64_t expected_tensor_id = nodes.rand->inputs[1].attr.mem.tensor_id;

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  // offset 链的中间节点全部消失，Rand 的 offset 直连一个 Arange。
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->FindNode("add"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("broadcast2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("broadcast3"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("arange1"), nullptr);
  const auto folded = graph.FindNode("arange");
  ASSERT_NE(folded, nullptr);

  auto offset_anchor = nodes.rand->GetInDataAnchor(1);
  ASSERT_NE(offset_anchor, nullptr);
  ASSERT_NE(offset_anchor->GetPeerOutAnchor(), nullptr);
  EXPECT_EQ(offset_anchor->GetPeerOutAnchor()->GetOwnerNode(), folded);

  // 折叠后 Arange 沿用 Add 的连续视图，并保持 base/step = (0, 1)。
  af::Expression base;
  af::Expression step;
  ASSERT_EQ(folded->attr.ir_attr->GetAttrValue("base", base), af::GRAPH_SUCCESS);
  ASSERT_EQ(folded->attr.ir_attr->GetAttrValue("step", step), af::GRAPH_SUCCESS);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(base, af::sym::kSymbolZero), af::TriBool::kTrue);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(step, af::sym::kSymbolOne), af::TriBool::kTrue);
  const auto &view = folded->outputs[0].attr;
  EXPECT_EQ(view.repeats.size(), 2U);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(view.strides[0], af::sym::Mul(view.repeats[1], view.strides[1])),
            af::TriBool::kTrue);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(view.strides[1], af::sym::kSymbolOne), af::TriBool::kTrue);

  // 张量 id 沿用被替换的 offset，使 dense 判定与生产侧始终指向同一张量。
  EXPECT_EQ(folded->outputs[0].attr.mem.tensor_id, expected_tensor_id);
  EXPECT_EQ(nodes.rand->inputs[1].attr.mem.tensor_id, expected_tensor_id);
}

TEST_F(TestOptimizerV2, FoldRandOffsetArange_FoldsForRandn) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_randn_offset_arange");
  auto nodes = BuildRandOffsetGraph(graph, "Randn");
  ASSERT_NE(nodes.rand, nullptr);

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->FindNode("add"), nullptr);
  EXPECT_NE(graph.FindNode("arange"), nullptr);
}

TEST_F(TestOptimizerV2, FoldRandOffsetArange_Folds4DAddTreeWithIntermediateBroadcast) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_rand_offset_arange_4d");
  auto nodes = BuildRandOffset4DGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  const int64_t expected_tensor_id = nodes.rand->inputs[1].attr.mem.tensor_id;

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_EQ(compute_graph->FindNode("add"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("add1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("add2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("backward_broadcast_graph_hint/add_2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("backward_broadcast_graph_hint/add1_0"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("broadcast5"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("broadcast9"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("broadcast11"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("broadcast13"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("arange1"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("arange2"), nullptr);
  EXPECT_EQ(compute_graph->FindNode("arange3"), nullptr);

  const auto folded = graph.FindNode("arange");
  ASSERT_NE(folded, nullptr);
  auto offset_anchor = nodes.rand->GetInDataAnchor(1);
  ASSERT_NE(offset_anchor, nullptr);
  ASSERT_NE(offset_anchor->GetPeerOutAnchor(), nullptr);
  EXPECT_EQ(offset_anchor->GetPeerOutAnchor()->GetOwnerNode(), folded);

  af::Expression base;
  af::Expression step;
  ASSERT_EQ(folded->attr.ir_attr->GetAttrValue("base", base), af::GRAPH_SUCCESS);
  ASSERT_EQ(folded->attr.ir_attr->GetAttrValue("step", step), af::GRAPH_SUCCESS);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(base, af::sym::kSymbolZero), af::TriBool::kTrue);
  EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(step, af::sym::kSymbolOne), af::TriBool::kTrue);

  const auto &view = folded->outputs[0].attr;
  EXPECT_EQ(view.repeats.size(), 4U);
  EXPECT_EQ(view.strides.size(), 4U);
  EXPECT_EQ(view.axis, nodes.add2->outputs[0].attr.axis);
  for (size_t i = 0UL; i < view.repeats.size(); ++i) {
    EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(view.repeats[i], nodes.add2->outputs[0].attr.repeats[i]),
              af::TriBool::kTrue);
    EXPECT_EQ(af::SymbolicUtils::StaticCheckEq(view.strides[i], nodes.add2->outputs[0].attr.strides[i]),
              af::TriBool::kTrue);
  }
  EXPECT_EQ(folded->outputs[0].attr.mem.tensor_id, expected_tensor_id);
  EXPECT_EQ(nodes.rand->inputs[1].attr.mem.tensor_id, expected_tensor_id);
}

// 反例：4D 树中某个叶 Arange 的 step 与输出 stride 不匹配时不能折叠。
TEST_F(TestOptimizerV2, FoldRandOffsetArange_Skips4DTreeWhenCoefficientMismatches) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_rand_offset_arange_4d_bad_step");
  auto nodes = BuildRandOffset4DGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  auto *arange2_ir = nodes.arange2->attr.ir_attr->DownCastTo<af::ascir_op::Arange::AscArangeIrAttrDef>();
  ASSERT_NE(arange2_ir, nullptr);
  ASSERT_EQ(arange2_ir->SetStep(af::Symbol(3)), af::GRAPH_SUCCESS);

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_NE(compute_graph->FindNode("add2"), nullptr);
}

// 反例：Add 输出还有第二个消费者时不能折叠，否则会切断该分支。
TEST_F(TestOptimizerV2, FoldRandOffsetArange_SkipsWhenAddHasOtherConsumer) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_rand_offset_arange_shared_add");
  auto nodes = BuildRandOffsetGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  const auto s0 = graph.CreateSizeVar("s0");
  const auto s1 = graph.CreateSizeVar("s1");
  const auto z0 = graph.CreateAxis("z0", s0);
  const auto z1 = graph.CreateAxis("z1", s1);
  af::ascir_op::Data data2("data2", graph);
  data2.ir_attr.SetIndex(1);
  data2.y.dtype = ge::DT_INT32;
  af::ascir_op::Load load2("load2");
  load2.x = data2.y;
  SetFullTensorAttrs(load2, {z0.id, z1.id}, {s0, s1}, {s1, af::ops::One}, af::ComputeType::kComputeLoad, ge::DT_INT32);
  af::ascir_op::Mul mul("mul");
  mul.x2 = load2.y;
  SetFullTensorAttrs(mul, {z0.id, z1.id}, {s0, s1}, {s1, af::ops::One}, af::ComputeType::kComputeElewise, ge::DT_INT32);
  auto mul_node = graph.FindNode("mul");
  ASSERT_NE(mul_node, nullptr);
  ASSERT_EQ(af::GraphUtils::AddEdge(nodes.add->GetOutDataAnchor(0), mul_node->GetInDataAnchor(0)), af::GRAPH_SUCCESS);

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_NE(compute_graph->FindNode("add"), nullptr);
  EXPECT_NE(compute_graph->FindNode("broadcast2"), nullptr);
}

// 反例：step 与最内层轴长度不匹配（不是 i*cols+j 形态）时不能折叠。
TEST_F(TestOptimizerV2, FoldRandOffsetArange_SkipsWhenOuterStepMismatchesInnerRepeat) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_rand_offset_arange_bad_step");
  auto nodes = BuildRandOffsetGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  auto *outer_ir = nodes.outer_arange->attr.ir_attr->DownCastTo<af::ascir_op::Arange::AscArangeIrAttrDef>();
  ASSERT_NE(outer_ir, nullptr);
  ASSERT_EQ(outer_ir->SetStep(af::Symbol(3)), af::GRAPH_SUCCESS);

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_NE(compute_graph->FindNode("add"), nullptr);
}

// 反例：base 非 0 时不能折叠（折叠后只能表达 base=0 的扁平索引）。
TEST_F(TestOptimizerV2, FoldRandOffsetArange_SkipsWhenBaseNonZero) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_rand_offset_arange_bad_base");
  auto nodes = BuildRandOffsetGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  auto *inner_ir = nodes.inner_arange->attr.ir_attr->DownCastTo<af::ascir_op::Arange::AscArangeIrAttrDef>();
  ASSERT_NE(inner_ir, nullptr);
  ASSERT_EQ(inner_ir->SetBase(af::Symbol(1)), af::GRAPH_SUCCESS);

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_NE(compute_graph->FindNode("add"), nullptr);
}

TEST_F(TestOptimizerV2, FoldRandOffsetArange_AnnotatesPermutedDenseRowRand) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("annotate_permuted_rand_offset_4d");
  auto nodes = BuildPermutedRandOffset4DGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  auto before = nodes.add;

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  // 图结构不变：offset 链仍保持原样，由 codegen 消费注解。
  EXPECT_EQ(graph.FindNode("add"), before);
  EXPECT_NE(graph.FindNode("arange"), nullptr);
  EXPECT_NE(graph.FindNode("arange1"), nullptr);

  auto op_desc = nodes.rand->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);
  const auto axes = op_desc->TryGetExtAttr(af::kRandOffsetDenseRowAxesAttr, std::vector<af::AxisId>{});
  const auto coeffs = op_desc->TryGetExtAttr(af::kRandOffsetDenseRowCoeffsAttr, std::vector<int64_t>{});
  ASSERT_EQ(axes.size(), 4U);
  ASSERT_EQ(coeffs.size(), 4U);
  EXPECT_EQ(axes, nodes.add->outputs[0].attr.axis);
  EXPECT_EQ(coeffs, (std::vector<int64_t>{65536L, 128L, 8192L, 1L}));
}

TEST_F(TestOptimizerV2, FoldRandOffsetArange_DoesNotAnnotateRandn) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("annotate_permuted_randn_offset_4d");
  auto nodes = BuildPermutedRandOffset4DGraph(graph, "Randn");
  ASSERT_NE(nodes.rand, nullptr);

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  auto asc_node = std::dynamic_pointer_cast<af::AscNode>(nodes.rand);
  ASSERT_NE(asc_node, nullptr);
  std::vector<af::AxisId> axes;
  std::vector<int64_t> coeffs;
  EXPECT_FALSE(af::GetRandOffsetDenseRowAttrs(*asc_node, axes, coeffs));
}

// 反例：中间透传 Broadcast 改写非广播轴 repeats 时，offset 链不再是原样透传，不能折叠也不能注解。
TEST_F(TestOptimizerV2, FoldRandOffsetArange_SkipsWhenIntermediateBroadcastChangesRepeat) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_rand_offset_arange_bad_intermediate_brc_repeat");
  auto nodes = BuildRandOffset4DGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  auto brc = graph.FindNode("backward_broadcast_graph_hint/add_2");
  ASSERT_NE(brc, nullptr);
  ASSERT_GE(brc->outputs[0].attr.repeats.size(), 2U);
  brc->outputs[0].attr.repeats[1] = af::sym::Mul(brc->outputs[0].attr.repeats[1], af::Symbol(2L));

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_NE(compute_graph->FindNode("add"), nullptr);
  EXPECT_NE(compute_graph->FindNode("add1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("add2"), nullptr);
  auto asc_node = std::dynamic_pointer_cast<af::AscNode>(nodes.rand);
  ASSERT_NE(asc_node, nullptr);
  std::vector<af::AxisId> axes;
  std::vector<int64_t> coeffs;
  EXPECT_FALSE(af::GetRandOffsetDenseRowAttrs(*asc_node, axes, coeffs));
}

// 反例：中间透传 Broadcast 重排输出轴序时，同样不能折叠也不能注解。
TEST_F(TestOptimizerV2, FoldRandOffsetArange_SkipsWhenIntermediateBroadcastReordersAxis) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("fold_rand_offset_arange_bad_intermediate_brc_axis");
  auto nodes = BuildRandOffset4DGraph(graph, "Rand");
  ASSERT_NE(nodes.rand, nullptr);
  auto brc = graph.FindNode("backward_broadcast_graph_hint/add_2");
  ASSERT_NE(brc, nullptr);
  auto &view = brc->outputs[0].attr;
  ASSERT_GE(view.axis.size(), 3U);
  ASSERT_GE(view.repeats.size(), 3U);
  ASSERT_GE(view.strides.size(), 3U);
  std::swap(view.axis[1], view.axis[2]);
  std::swap(view.repeats[1], view.repeats[2]);
  std::swap(view.strides[1], view.strides[2]);

  optimize::FoldRandOffsetArangePass pass;
  ASSERT_EQ(pass.RunPass(graph), af::SUCCESS);

  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  EXPECT_NE(compute_graph->FindNode("add"), nullptr);
  EXPECT_NE(compute_graph->FindNode("add1"), nullptr);
  EXPECT_NE(compute_graph->FindNode("add2"), nullptr);
  auto asc_node = std::dynamic_pointer_cast<af::AscNode>(nodes.rand);
  ASSERT_NE(asc_node, nullptr);
  std::vector<af::AxisId> axes;
  std::vector<int64_t> coeffs;
  EXPECT_FALSE(af::GetRandOffsetDenseRowAttrs(*asc_node, axes, coeffs));
}
}  // namespace
