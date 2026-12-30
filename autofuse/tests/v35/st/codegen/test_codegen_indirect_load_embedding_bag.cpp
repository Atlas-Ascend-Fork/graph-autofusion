/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// [IndirectLoad embedding-bag ST 覆盖] 直驱 IndirectLoadRegApiCall / RegReduceApiCall
// 的 kEmbeddingBagReduce 特化发射，并覆盖 TryMarkEmbeddingBagReduce 的形态判定分支
// （合法标记 + 各拒判据）。fixture 与 test_codegen_indirect_load_simt.cpp 的
// embedding / post-reduce 用例同构：Rank3 embedding-bag（表 rows×128、索引 128×50、
// IL 输出 [batch, payload, tail] 尾轴规约）。
#include <gtest/gtest.h>

#include <sstream>
#include <string>

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
#include "common/platform_context.h"
#include "indirect_load/indirect_load_layout.h"
#include "indirect_load/indirect_load_template_attrs.h"
#include "platform_context.h"
#include "runtime_stub.h"
#include "v35/codegen/reg_api_call/reg_indirect_load_api_call.h"
#include "v35/codegen/reg_api_call/reg_reduce_api_call.h"

namespace {
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;
using namespace ascgen_utils::indirect_load;

class EmbeddingBagStContext {
 public:
  EmbeddingBagStContext() {
    ge::PlatformContext::GetInstance().Reset();
    ge::PlatformContext::GetInstance().SetPlatform("3510");
    ge::RuntimeStub::SetInstance(std::make_shared<ge::RuntimeStubV2Common>());
  }

  ~EmbeddingBagStContext() {
    ge::RuntimeStub::Reset();
    ge::PlatformContext::GetInstance().Reset();
  }
};

// 轴：z0 表行数（rows）、z1 payload（128 列）、z2 batch（128）、z3 tail（50）。
struct EmbeddingBagStGraph {
  af::AscGraph graph;
  af::Expression s0;
  af::Expression s1;
  af::Expression s2;
  af::Expression s3;
  af::Axis z0;
  af::Axis z1;
  af::Axis z2;
  af::Axis z3;

  EmbeddingBagStGraph(const char *name, int64_t rows, int64_t payload, int64_t batch, int64_t tail)
      : graph(name),
        s0(af::Symbol(rows)),
        s1(af::Symbol(payload)),
        s2(af::Symbol(batch)),
        s3(af::Symbol(tail)),
        z0(graph.CreateAxis("z0", s0)),
        z1(graph.CreateAxis("z1", s1)),
        z2(graph.CreateAxis("z2", s2)),
        z3(graph.CreateAxis("z3", s3)) {}
};

// 数据与负载节点：表（rows×payload）、索引（batch×tail）及其 load 边界。
void BuildBagDataNodes(EmbeddingBagStGraph &g) {
  const af::Expression One = af::sym::kSymbolOne;

  Data x_data("x", g.graph);
  x_data.ir_attr.SetIndex(0);
  x_data.y.dtype = ge::DT_FLOAT;
  x_data.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_data.y.axis = {g.z0.id, g.z1.id};
  *x_data.y.repeats = {g.s0, g.s1};
  *x_data.y.strides = {g.s1, One};

  Data idx_data("idx", g.graph);
  idx_data.ir_attr.SetIndex(1);
  idx_data.y.dtype = ge::DT_INT32;
  idx_data.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_data.y.axis = {g.z2.id, g.z3.id};
  *idx_data.y.repeats = {g.s2, g.s3};
  *idx_data.y.strides = {g.s3, One};

  Load x_load("x_load");
  g.graph.AddNode(x_load);
  x_load.x = x_data.y;
  x_load.y.dtype = ge::DT_FLOAT;
  x_load.attr.sched.axis = {g.z0.id, g.z1.id};
  *x_load.y.axis = {g.z0.id, g.z1.id};
  *x_load.y.repeats = {g.s0, g.s1};
  *x_load.y.strides = {g.s1, One};

  Load idx_load("idx_load");
  g.graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT32;
  idx_load.attr.sched.axis = {g.z2.id, g.z3.id};
  *idx_load.y.axis = {g.z2.id, g.z3.id};
  *idx_load.y.repeats = {g.s2, g.s3};
  *idx_load.y.strides = {g.s3, One};
}

// 可选掩码节点（非直接消费者场景）：输入接 IL 输出；Sum 改为消费掩码输出
// 在 BuildBagComputeNodes 内完成（AscOpOutput 不可赋值，输出重定向走
// OpDescUtils::CreateOperatorFromNode + AscOpOutput 的既有模式）。
void StampBagMaskNode(EmbeddingBagStGraph &g) {
  const af::Expression One = af::sym::kSymbolOne;
  Eq mask_eq("mask_eq");
  g.graph.AddNode(mask_eq);
  af::Operator il_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("indirect_load"));
  mask_eq.x1 = af::AscOpOutput(&il_op, 0U);
  mask_eq.x2 = af::AscOpOutput(&il_op, 0U);
  mask_eq.y.dtype = ge::DT_BOOL;
  mask_eq.attr.sched.axis = {g.z2.id, g.z1.id, g.z3.id};
  *mask_eq.y.axis = {g.z2.id, g.z1.id, g.z3.id};
  *mask_eq.y.repeats = {g.s2, g.s1, g.s3};
  *mask_eq.y.strides = {g.s1 * g.s3, g.s3, One};
}

// 计算与输出节点：IL（axis=0）、尾轴 Sum、Store、Output；可选掩码插在 IL 与
// Sum 之间（Sum 改消费掩码输出）。
void StampBagSumInput(EmbeddingBagStGraph &g, Sum &sum, bool with_mask) {
  if (with_mask) {
    af::Operator mask_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("mask_eq"));
    sum.x = af::AscOpOutput(&mask_op, 0U);
  } else {
    af::Operator il_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("indirect_load"));
    sum.x = af::AscOpOutput(&il_op, 0U);
  }
}

void BuildBagComputeNodes(EmbeddingBagStGraph &g, bool with_mask) {
  const af::Expression One = af::sym::kSymbolOne;
  const af::Expression Zero = af::ops::Zero;

  IndirectLoad il("indirect_load");
  g.graph.AddNode(il);
  af::Operator x_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("x_load"));
  af::Operator idx_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("idx_load"));
  il.x1 = af::AscOpOutput(&x_op, 0U);
  il.x2 = af::AscOpOutput(&idx_op, 0U);
  il.ir_attr.SetAxis(0);
  il.attr.sched.axis = {g.z2.id, g.z1.id, g.z3.id};
  *il.y.axis = {g.z2.id, g.z1.id, g.z3.id};
  *il.y.repeats = {g.s2, g.s1, g.s3};
  *il.y.strides = {g.s1 * g.s3, g.s3, One};

  if (with_mask) {
    StampBagMaskNode(g);
  }

  Sum sum("sum");
  g.graph.AddNode(sum);
  StampBagSumInput(g, sum, with_mask);
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.attr.sched.axis = {g.z2.id, g.z1.id, g.z3.id};
  *sum.y.axis = {g.z2.id, g.z1.id, g.z3.id};
  *sum.y.repeats = {g.s2, g.s1, One};
  *sum.y.strides = {g.s1, One, Zero};

  Store store("store");
  g.graph.AddNode(store);
  af::Operator sum_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("sum"));
  store.x = af::AscOpOutput(&sum_op, 0U);
  store.y.dtype = ge::DT_FLOAT;
  store.attr.sched.axis = {g.z2.id, g.z1.id};
  *store.y.axis = {g.z2.id, g.z1.id};
  *store.y.repeats = {g.s2, g.s1};
  *store.y.strides = {g.s1, One};

  Output y_out("y");
  g.graph.AddNode(y_out);
  y_out.ir_attr.SetIndex(0);
  af::Operator store_op = af::OpDescUtils::CreateOperatorFromNode(g.graph.FindNode("store"));
  y_out.x = af::AscOpOutput(&store_op, 0U);
  y_out.y.dtype = ge::DT_FLOAT;
}

void BuildEmbeddingBagNodes(EmbeddingBagStGraph &g, bool with_mask) {
  BuildBagDataNodes(g);
  BuildBagComputeNodes(g, with_mask);
}

void StampBagApiTypes(EmbeddingBagStGraph &g) {
  for (const char *name : {"x", "idx"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeInvalid;
    n->attr.api.type = af::ApiType::kAPITypeBuffer;
    n->attr.api.unit = af::ComputeUnit::kUnitNone;
  }
  for (const char *name : {"x_load", "idx_load"}) {
    auto n = g.graph.FindNode(name);
    n->attr.api.compute_type = af::ComputeType::kComputeLoad;
    n->attr.api.type = af::ApiType::kAPITypeCompute;
    n->attr.api.unit = af::ComputeUnit::kUnitMTE2;
  }
  auto il_node = g.graph.FindNode("indirect_load");
  il_node->attr.api.compute_type = af::ComputeType::kComputeLoad;
  il_node->attr.api.type = af::ApiType::kAPITypeCompute;
  il_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  auto sum_node = g.graph.FindNode("sum");
  sum_node->attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum_node->attr.api.type = af::ApiType::kAPITypeCompute;
  sum_node->attr.api.unit = af::ComputeUnit::kUnitVector;
  auto store_node = g.graph.FindNode("store");
  store_node->attr.api.compute_type = af::ComputeType::kComputeStore;
  store_node->attr.api.type = af::ApiType::kAPITypeCompute;
  store_node->attr.api.unit = af::ComputeUnit::kUnitMTE3;
  auto y_node = g.graph.FindNode("y");
  y_node->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y_node->attr.api.type = af::ApiType::kAPITypeBuffer;
  y_node->attr.api.unit = af::ComputeUnit::kUnitNone;
}

void StampBagAxisLayout(EmbeddingBagStGraph &g) {
  // 真实 ESMM 图的 outer 轴 = batch×payload（a0*a1=16384），tile 轴 = tail（50）。
  auto z2z1 = g.graph.MergeAxis({g.z2.id, g.z1.id});
  auto [z2z1T, z2z1t] = g.graph.TileSplit(z2z1->id);
  auto [z2z1TB, z2z1Tb] = g.graph.BlockSplit(z2z1T->id);
  for (auto n : g.graph.GetAllNodes()) {
    if (IsOps<Data>(n) || IsOps<Output>(n) || n->GetName() == "x_load" || n->GetName() == "idx_load") continue;
    g.graph.ApplyMerge(n, z2z1->id);
    g.graph.ApplySplit(n, z2z1T->id, z2z1t->id);
    g.graph.ApplySplit(n, z2z1TB->id, z2z1Tb->id);
    g.graph.ApplyReorder(n, {z2z1TB->id, z2z1Tb->id, z2z1t->id, g.z3.id});
  }
  auto il_node = g.graph.FindNode("indirect_load");
  il_node->attr.sched.loop_axis = z2z1Tb->id;
  il_node->outputs[0].attr.vectorized_axis = {g.z3.id};
  il_node->outputs[0].attr.vectorized_strides = {af::sym::kSymbolOne};
  g.graph.FindNode("sum")->attr.sched.loop_axis = z2z1Tb->id;
  g.graph.FindNode("store")->attr.sched.loop_axis = z2z1Tb->id;
}

void StampBagMemoryLayout(EmbeddingBagStGraph &g) {
  auto x_data_node = g.graph.FindNode("x");
  auto idx_data_node = g.graph.FindNode("idx");
  x_data_node->outputs[0].attr.mem.tensor_id = 0;
  idx_data_node->outputs[0].attr.mem.tensor_id = 1;
  auto x_load_node = g.graph.FindNode("x_load");
  x_load_node->outputs[0].attr.mem.tensor_id = 2;
  x_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  x_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  x_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  x_load_node->outputs[0].attr.que.id = 1;
  auto idx_load_node = g.graph.FindNode("idx_load");
  idx_load_node->outputs[0].attr.mem.tensor_id = 3;
  idx_load_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  idx_load_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  idx_load_node->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  idx_load_node->outputs[0].attr.que.id = 2;
  auto il_node = g.graph.FindNode("indirect_load");
  il_node->outputs[0].attr.dtype = ge::DT_FLOAT;
  il_node->outputs[0].attr.mem.tensor_id = 4;
  il_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  il_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  il_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  il_node->outputs[0].attr.que.id = 0;
  auto sum_node = g.graph.FindNode("sum");
  sum_node->outputs[0].attr.mem.tensor_id = 5;
  sum_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  sum_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  sum_node->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  sum_node->outputs[0].attr.que.id = 6;
  auto store_node = g.graph.FindNode("store");
  store_node->outputs[0].attr.mem.tensor_id = 6;
  store_node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  store_node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  store_node->outputs[0].attr.mem.position = af::Position::kPositionGM;
}

// axis_layout：是否执行 codegen 阶段的 merge/split/reorder。TryMark 在调度阶段
// （merge/split 之前）执行，其用例须传 false 以保持 IL 输出/Reduce 输出的秩 3
// 布局；发射用例模拟 codegen 阶段传 true。
void BuildEmbeddingBagGraph(EmbeddingBagStGraph &g, bool with_mask = false, bool axis_layout = true) {
  BuildEmbeddingBagNodes(g, with_mask);
  StampBagApiTypes(g);
  if (axis_layout) {
    StampBagAxisLayout(g);
  }
  StampBagMemoryLayout(g);
}

// 形态视图：input 按 IL 输出轴（a0, a1, a2）投影——a0 行 stride=s1、a1 payload
// stride=1、a2 尾轴 stride=0；index（a0, a2）；output（a0, a1, a2）连续。
TemplateLogicalView BuildBagLogicalView(const EmbeddingBagStGraph &g) {
  TemplateLogicalView view;
  const af::Expression One = af::sym::kSymbolOne;
  const af::Expression Zero = af::ops::Zero;
  view.input.axis_ids = {g.z0.id, g.z1.id, g.z3.id};
  view.input.sizes = {g.s0, g.s1, g.s3};
  view.input.strides = {g.s1, One, Zero};
  // 索引视图按 IL 输出轴投影 [batch, payload, 尾轴]：沿 payload 广播（stride 0），行距 = 尾轴长度。
  view.index.axis_ids = {g.z2.id, g.z1.id, g.z3.id};
  view.index.sizes = {g.s2, g.s1, g.s3};
  view.index.strides = {g.s3, Zero, One};
  view.output.axis_ids = {g.z2.id, g.z1.id, g.z3.id};
  view.output.sizes = {g.s2, g.s1, g.s3};
  view.output.strides = {g.s1 * g.s3, g.s3, One};
  return view;
}

void AnnotateEmbeddingBagTemplate(EmbeddingBagStGraph &g, Implementation implementation) {
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_NE(il, nullptr);
  ASSERT_EQ(::ascir::SetTemplateId(il, ::ascir::TemplateId::kIndirectLoadSimt), af::SUCCESS);
  ASSERT_EQ(SetImplementation(il, implementation), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("x_load"), TemplateRole::kSimtInputBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("idx_load"), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);
  ASSERT_EQ(SetTemplateRole(g.graph.FindNode("store"), TemplateRole::kSimtDirectGmBoundary), af::SUCCESS);

  auto view = BuildBagLogicalView(g);
  af::AxisId outer_id = g.z2.id;
  for (const auto &axis : g.graph.GetAllAxis()) {
    if (axis != nullptr && axis->name == "z2z1") {
      outer_id = axis->id;
    }
  }
  TemplateAxes t{outer_id, af::kIdNone, af::kIdNone};
  ASSERT_EQ(SetTemplateAxes(il, t), af::SUCCESS);
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.input, view.input), af::SUCCESS);
  ASSERT_EQ(ClassifyIndirectLoadLayout(view.index, view.index), af::SUCCESS);
  ASSERT_EQ(SetTemplateLogicalView(il, view), af::SUCCESS);
  IndirectLoadAccessInfo access_info;
  access_info.can_use_simt_structured = true;
  access_info.kind = IndirectLoadAccessInfo::Kind::kEmbeddingLike;
  ASSERT_EQ(SetIndirectLoadAccessInfo(il, access_info), af::SUCCESS);
}

// 形态判定含行窗口的 UB 可行性判据，需要已初始化的平台信息；用例结束复位。
class BagPlatformEnv {
 public:
  BagPlatformEnv() {
    ge::PlatformContext::GetInstance().Reset();
    ge::PlatformInfo platform_info;
    platform_info.soc_ver = "3510";
    platform_info.ub_size = 256UL * 1024UL;
    platform_info.aiv_num = 48;
    ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  }
  ~BagPlatformEnv() {
    ge::PlatformContext::GetInstance().Reset();
  }
};

void SetupBagTiler(const af::AscGraph &graph, Tiler &tiler) {
  for (const auto &axis : graph.GetAllAxis()) {
    if (axis != nullptr) {
      tiler.AddAxis(*axis);
      tiler.AddSizeVar(af::SizeVar(axis->size));
    }
  }
}

}  // namespace

// 判定：合法 embedding-bag 形态标记 kEmbeddingBagReduce。
TEST(EmbeddingBagReduceSt, TryMarkValidBagMarksImplementation) {
  BagPlatformEnv platform_env;
  EmbeddingBagStGraph g("bag_mark_valid", 11734, 128, 128, 50);
  BuildEmbeddingBagGraph(g, /*with_mask=*/false, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  auto il = g.graph.FindNode("indirect_load");
  ASSERT_TRUE(TryMarkEmbeddingBagReduce(il));
  Implementation implementation = Implementation::kDefault;
  ASSERT_EQ(GetImplementation(il, implementation), af::SUCCESS);
  EXPECT_EQ(implementation, Implementation::kEmbeddingBagReduce);
  EXPECT_TRUE(TryMarkEmbeddingBagReduce(il)) << "mark must be idempotent";
}

// 判定：非直接消费者（IL 与 Sum 之间插入变换）拒绝标记。
TEST(EmbeddingBagReduceSt, TryMarkRejectsNonDirectConsumer) {
  BagPlatformEnv platform_env;
  EmbeddingBagStGraph g("bag_reject_non_direct", 11734, 128, 128, 50);
  BuildEmbeddingBagGraph(g, /*with_mask=*/true, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  auto il = g.graph.FindNode("indirect_load");
  EXPECT_FALSE(TryMarkEmbeddingBagReduce(il));
  Implementation implementation = Implementation::kDefault;
  ASSERT_EQ(GetImplementation(il, implementation), af::SUCCESS);
  EXPECT_EQ(implementation, Implementation::kDefault);
}

// 判定：IL 双出边（并行 store 分支）拒绝标记。
TEST(EmbeddingBagReduceSt, TryMarkRejectsMultipleOutEdges) {
  BagPlatformEnv platform_env;
  EmbeddingBagStGraph g("bag_reject_multi_out", 11734, 128, 128, 50);
  BuildEmbeddingBagGraph(g, /*with_mask=*/false, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  auto il = g.graph.FindNode("indirect_load");
  const auto view = il->outputs[0].attr;
  Store side_store("side_store");
  side_store.y.dtype = ge::DT_FLOAT;
  side_store.attr.sched.axis = view.axis;
  *side_store.y.axis = view.axis;
  *side_store.y.repeats = view.repeats;
  *side_store.y.strides = view.strides;
  g.graph.AddNode(side_store);
  af::Operator il_op = af::OpDescUtils::CreateOperatorFromNode(il);
  side_store.x = af::AscOpOutput(&il_op, 0U);
  EXPECT_FALSE(TryMarkEmbeddingBagReduce(il));
}

// 判定：非 float dtype（fp16 表）拒绝标记。
TEST(EmbeddingBagReduceSt, TryMarkRejectsNonFloatDtype) {
  BagPlatformEnv platform_env;
  EmbeddingBagStGraph g("bag_reject_fp16", 11734, 128, 128, 50);
  BuildEmbeddingBagGraph(g, /*with_mask=*/false, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  auto il = g.graph.FindNode("indirect_load");
  auto x_load = g.graph.FindNode("x_load");
  x_load->outputs[0].attr.dtype = ge::DT_FLOAT16;
  il->outputs[0].attr.dtype = ge::DT_FLOAT16;
  EXPECT_FALSE(TryMarkEmbeddingBagReduce(il));
}

// 判定：非静态 payload（动态符号）拒绝标记。
TEST(EmbeddingBagReduceSt, TryMarkRejectsDynamicPayload) {
  BagPlatformEnv platform_env;
  af::AscGraph graph("bag_reject_dyn_payload");
  EmbeddingBagStGraph g("bag_reject_dyn", 11734, 128, 128, 50);
  BuildEmbeddingBagGraph(g, /*with_mask=*/false, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  auto il = g.graph.FindNode("indirect_load");
  TemplateLogicalView view;
  ASSERT_EQ(GetTemplateLogicalView(il, view), af::SUCCESS);
  TemplateLogicalView dyn = view;
  dyn.output.sizes[1] = g.graph.CreateSizeVar("payload_dyn");
  ASSERT_EQ(SetTemplateLogicalView(il, dyn), af::SUCCESS);
  EXPECT_FALSE(TryMarkEmbeddingBagReduce(il));
}

// 发射：Reduce 搬运段（RegReduceApiCall）在 bag 生产者下退化为输出区拷贝。
// 直接调 BuildApiParam（RegReduceApiCall 公有）取 CodegenApiParam，校验 pre_process。
TEST(EmbeddingBagReduceSt, ReduceBuildsBagCopyParam) {
  EmbeddingBagStContext context;
  EmbeddingBagStGraph g("bag_emit_reduce", 11734, 128, 128, 50);
  BuildEmbeddingBagGraph(g);
  AnnotateEmbeddingBagTemplate(g, Implementation::kEmbeddingBagReduce);

  Tiler tiler;
  SetupBagTiler(g.graph, tiler);
  TPipe tpipe("tpipe", tiler);
  tpipe.CollectQues(g.graph);
  auto sum_node = g.graph.FindNode("sum");
  ASSERT_NE(sum_node, nullptr);
  RegReduceApiCall call("ReduceSum");
  ASSERT_EQ(call.Init(sum_node), af::SUCCESS);

  std::string dtype_name;
  Tensor::DtypeName(sum_node->outputs[0].attr.dtype, dtype_name);
  std::vector<std::reference_wrapper<const Tensor>> inputs;
  std::vector<std::reference_wrapper<const Tensor>> outputs;
  Tensor in_tensor(sum_node->inputs[0], dtype_name);
  Tensor out_tensor(sum_node->outputs[0], dtype_name);
  // 与生产流程一致：张量创建后初始化，向量化轴的位置在此由 attr.vectorized_axis 求得。
  ASSERT_EQ(in_tensor.Init(), af::SUCCESS);
  ASSERT_EQ(out_tensor.Init(), af::SUCCESS);
  inputs.push_back(std::ref(in_tensor));
  outputs.push_back(std::ref(out_tensor));

  ASSERT_EQ(call.BuildApiParam(tpipe, {}, inputs, outputs), af::SUCCESS);
  const auto api_param = CodegenApiParam::TryGetNodeApiParam(sum_node);
  ASSERT_TRUE(api_param != nullptr);
  std::string emission;
  for (const auto &line : api_param->api_pre_process) {
    emission += line;
  }
  // IL 段已把各组规约结果按块内输出对序紧凑写入 local target，Reduce 退化为整段搬运：
  // 32B 对齐部分走向量 DataCopy，尾部逐元素。
  EXPECT_NE(emission.find("AscendC::DataCopy("), std::string::npos) << "aligned part must use vector DataCopy";
  // 搬运长度取输入张量除尾轴以外的向量化轴尺寸之积（块内输出对数）：本夹具的 value 张量
  // 只带尾轴一个向量化轴，输出对数恒为 1；不得写死 IndirectLoad 节点名派生的变量。
  EXPECT_NE(emission.find("bag_cp_aligned; bag_cp_i < "), std::string::npos)
      << "tail must be copied element-wise up to the derived pair count";
  EXPECT_EQ(emission.find("indirect_load_outert_actual_size"), std::string::npos)
      << "copy count must be derived from the value tensor, not from a node-name based symbol";
  EXPECT_EQ(emission.find("bag_rd_group_size"), std::string::npos) << "no per-group offset remapping is needed";
}

// 判定：行宽为 4 的倍数且不超过 128 时命中（整行搬运按 payload/4 个 lane 一行展开）。
TEST(EmbeddingBagReduceSt, TryMarkAcceptsPayloadMultipleOfFour) {
  BagPlatformEnv platform_env;
  EmbeddingBagStGraph g("bag_mark_p64", 10001, 64, 128, 50);
  BuildEmbeddingBagGraph(g, /*with_mask=*/false, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  ASSERT_TRUE(TryMarkEmbeddingBagReduce(g.graph.FindNode("indirect_load")));
}

// 判定：行宽不是 4 的倍数（128 位读无法整行展开）拒绝标记。
TEST(EmbeddingBagReduceSt, TryMarkRejectsPayloadNotMultipleOfFour) {
  BagPlatformEnv platform_env;
  EmbeddingBagStGraph g("bag_reject_p10", 10001, 10, 128, 50);
  BuildEmbeddingBagGraph(g, /*with_mask=*/false, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  EXPECT_FALSE(TryMarkEmbeddingBagReduce(g.graph.FindNode("indirect_load")));
}

// 判定：行宽超过 128（一个 warp 的 32 个 lane 各读 16 字节的上限）拒绝标记。
TEST(EmbeddingBagReduceSt, TryMarkRejectsPayloadOverWarp) {
  BagPlatformEnv platform_env;
  EmbeddingBagStGraph g("bag_reject_p256", 10001, 256, 128, 50);
  BuildEmbeddingBagGraph(g, /*with_mask=*/false, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  EXPECT_FALSE(TryMarkEmbeddingBagReduce(g.graph.FindNode("indirect_load")));
}

// 判定：行窗口最小占用（两组行）超出平台 UB 预算时拒绝标记（否则 tiling 无解）。
TEST(EmbeddingBagReduceSt, TryMarkRejectsWindowOverUbBudget) {
  BagPlatformEnv platform_env;
  EmbeddingBagStGraph g("bag_reject_window", 10001, 128, 128, 2048);
  BuildEmbeddingBagGraph(g, /*with_mask=*/false, /*axis_layout=*/false);
  AnnotateEmbeddingBagTemplate(g, Implementation::kDefault);
  EXPECT_FALSE(TryMarkEmbeddingBagReduce(g.graph.FindNode("indirect_load")));
}
