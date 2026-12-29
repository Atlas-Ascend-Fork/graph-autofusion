/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <ascendc_ir.h>
#include <ascir_ops.h>
#include <ascir_utils.h>
#include <array>
#include <iostream>
#include <sstream>
#include <utility>

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_utils.h"
#include "runtime_stub.h"
#include "graph_utils_ex.h"

#define private public
#include "buffer_allocate/buf_que_allocator.h"
#include "buffer_allocate/mem_reuse_manager.h"
#include "asc_graph_builder.h"
#include "ascgraph_info_complete.h"
#undef private
#include "ascir_ops_utils.h"
#include "autoschedule/tiling_group.h"
#include "autofuse_config/auto_fuse_config.h"
#include "common_utils.h"
#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_simt_group.h"
#include "indirect_load/indirect_load_template_attrs.h"
#include "graph/utils/op_desc_utils.h"
#include "schedule_utils.h"
#include "ascir_utils.h"
#include "platform_context.h"
#include "platform/v1/platformv1.h"

using namespace std;
using namespace ascir;
using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace optimize;

namespace optimize {
class BufQueAllocatorUT : public ::testing::Test {
 protected:
  void SetUp() override {
    ge::PlatformContext::GetInstance().Reset();
    auto stub_v1 = std::make_shared<RuntimeStub>();
    RuntimeStub::SetInstance(stub_v1);
  }
  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
  }
};
}  // namespace optimize

static af::AscGraph MakeStaticLoadStoreGraph(const std::string &name, int64_t size, int64_t data_index = 0) {
  af::AscGraph graph(name.c_str());
  const af::Expression s0 = graph.CreateSizeVar(size);
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data data(("data" + std::to_string(data_index)).c_str(), graph);
  data.ir_attr.SetIndex(data_index);
  data.y.dtype = ge::DT_UINT8;

  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load.y.dtype = ge::DT_UINT8;
  *load.y.axis = {z0.id};
  *load.y.repeats = {s0};
  *load.y.strides = {af::ops::One};

  af::ascir_op::Store store("store");
  store.x = load.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  store.y.dtype = ge::DT_UINT8;
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {af::ops::One};

  af::ascir_op::Output output(("output" + std::to_string(data_index)).c_str());
  output.x = store.y;
  output.ir_attr.SetIndex(data_index);
  return graph;
}

static ascir::FusedScheduledResult MakeFusedScheduledResultWithGraphs(std::vector<af::AscGraph> &&impl_graphs) {
  ascir::FusedScheduledResult fused_result;
  fused_result.node_idx_to_scheduled_results.resize(1UL);
  auto &scheduled_result = fused_result.node_idx_to_scheduled_results[0].emplace_back();
  auto &group = scheduled_result.schedule_groups.emplace_back();
  group.impl_graphs = std::move(impl_graphs);
  return fused_result;
}

// Broadcast 输入标记不可复用的单链图：Data → Load → Broadcast → Store → Output
static af::AscGraph MakeBroadcastInputGraph(const std::string &name) {
  af::AscGraph graph(name.c_str());
  const af::Expression s0 = graph.CreateSizeVar(8);
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data data("data", graph);
  data.ir_attr.SetIndex(0);
  data.y.dtype = ge::DT_UINT8;

  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.type = af::ApiType::kAPITypeCompute;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load.attr.sched.axis = {z0.id};
  load.y.dtype = ge::DT_UINT8;
  *load.y.axis = {z0.id};
  *load.y.repeats = {s0};
  *load.y.strides = {af::ops::One};

  af::ascir_op::Broadcast brc("brc");
  brc.x = load.y;
  brc.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc.attr.api.type = af::ApiType::kAPITypeCompute;
  brc.attr.api.unit = af::ComputeUnit::kUnitVector;
  brc.attr.sched.axis = {z0.id};
  brc.y.dtype = ge::DT_UINT8;
  *brc.y.axis = {z0.id};
  *brc.y.repeats = {s0};
  *brc.y.strides = {af::ops::Zero};

  af::ascir_op::Store store("store");
  store.x = brc.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  store.y.dtype = ge::DT_UINT8;
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {af::ops::One};

  af::ascir_op::Output output("output");
  output.x = store.y;
  output.y.dtype = ge::DT_UINT8;
  output.ir_attr.SetIndex(0);
  return graph;
}

static std::vector<int64_t> GetNoReuseOutputIndices(const af::AscNodePtr &node) {
  std::vector<int64_t> indices;
  (void)af::AttrUtils::GetListInt(node->GetOpDesc(), optimize::kAttrNameNoReuseOutputIndices, indices);
  return indices;
}

// Broadcast 节点输入张量一律标记为不可复用：load 输出（索引 0）应被写 _no_reuse_output_indices
TEST_F(BufQueAllocatorUT, MarkUnreusableTensorsMarksBroadcastInputs) {
  af::AscGraph graph = MakeBroadcastInputGraph("broadcast_input_unreusable");
  ASSERT_EQ(optimize::BufQueAllocator::MarkUnreusableTensors(graph), af::SUCCESS);

  const auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);
  EXPECT_EQ(GetNoReuseOutputIndices(load), (std::vector<int64_t>{0}));

  // 未被 Broadcast 消费的节点不携带标记
  const auto data = graph.FindNode("data");
  ASSERT_NE(data, nullptr);
  EXPECT_TRUE(GetNoReuseOutputIndices(data).empty());
}

// 非 Broadcast 且未显式携带 no_reuse_inputs 属性的节点，其输入不标记（既有行为）
TEST_F(BufQueAllocatorUT, MarkUnreusableTensorsKeepsPlainNodeInputsReusable) {
  af::AscGraph graph = MakeBroadcastInputGraph("plain_node_reusable");
  auto brc = graph.FindNode("brc");
  ASSERT_NE(brc, nullptr);
  brc->GetOpDesc()->SetType("Add");

  ASSERT_EQ(optimize::BufQueAllocator::MarkUnreusableTensors(graph), af::SUCCESS);
  const auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);
  EXPECT_TRUE(GetNoReuseOutputIndices(load).empty());
}

// 显式 no_reuse_inputs 属性的节点保持既有标记路径；与 Broadcast 双路径同时生效时标记正确
TEST_F(BufQueAllocatorUT, MarkUnreusableTensorsKeepsExplicitAttrPath) {
  af::AscGraph graph = MakeBroadcastInputGraph("explicit_attr_unreusable");
  auto store = graph.FindNode("store");
  ASSERT_NE(store, nullptr);
  ASSERT_TRUE(af::AttrUtils::SetBool(store->GetOpDesc(), optimize::kAttrNameNoReuseInputs, true));

  ASSERT_EQ(optimize::BufQueAllocator::MarkUnreusableTensors(graph), af::SUCCESS);
  const auto brc = graph.FindNode("brc");
  ASSERT_NE(brc, nullptr);
  EXPECT_EQ(GetNoReuseOutputIndices(brc), (std::vector<int64_t>{0}));
  const auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);
  EXPECT_EQ(GetNoReuseOutputIndices(load), (std::vector<int64_t>{0}));
}

// P2：Broadcast 输入 is_can_reuse_others 保持 true（可复用他人 buffer），life_end 有限
// （扩展到广播输出消费者而非 INT64_MAX），广播完成后 buffer 可被后续张量共享
TEST_F(BufQueAllocatorUT, BroadcastInputRetainsReuseOthersAndFiniteLifeEnd) {
  af::AscGraph graph = MakeBroadcastInputGraph("broadcast_input_finite_life");
  ASSERT_EQ(optimize::BufQueAllocator::MarkUnreusableTensors(graph), af::SUCCESS);

  optimize::TensorInfoMap tensor_info_map;
  optimize::BufQueAllocator allocator;
  ASSERT_EQ(allocator.InitTensorInfo(graph, tensor_info_map, true), af::SUCCESS);

  const auto load = graph.FindNode("load");
  ASSERT_NE(load, nullptr);
  const auto load_iter = tensor_info_map.find(&load->outputs[0].attr);
  ASSERT_NE(load_iter, tensor_info_map.end());
  const auto &tensor_info = load_iter->second;

  // Broadcast 输入：不可复用给他人（is_reusable = false），但可复用他人 buffer
  EXPECT_FALSE(tensor_info.is_reusable);
  EXPECT_TRUE(tensor_info.is_can_reuse_others);

  // life_end 有限（非 INT64_MAX），且覆盖广播输出的消费者（store）
  EXPECT_NE(tensor_info.life_end, std::numeric_limits<int64_t>::max());
  const auto store = graph.FindNode("store");
  ASSERT_NE(store, nullptr);
  const auto store_id = store->GetOpDescBarePtr()->GetId();
  EXPECT_GE(tensor_info.life_end, store_id);

  // 对照：非 Broadcast 消费的节点（如 data）不受影响
  const auto data = graph.FindNode("data");
  ASSERT_NE(data, nullptr);
  const auto data_iter = tensor_info_map.find(&data->outputs[0].attr);
  ASSERT_NE(data_iter, tensor_info_map.end());
  EXPECT_TRUE(data_iter->second.is_can_reuse_others);
}

TEST_F(BufQueAllocatorUT, CachedIntermediateSurvivesCachedConsumer) {
  for (const auto condition : {af::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis,
                               af::ExecuteCondition::kCacheBlockSplitOriginBroadcastAxis}) {
    af::AscGraph graph("cached_chain_lifetime");
    const auto size = graph.CreateSizeVar(20);
    const auto axis = graph.CreateAxis("axis", size);
    af::ascir_op::Data input("input", graph);
    af::ascir_op::Cast cast("cast");
    cast.x = input.y;
    cast.y.dtype = af::DT_FLOAT;
    *cast.y.axis = {axis.id};
    *cast.y.repeats = {size};
    *cast.y.strides = {af::ops::One};
    af::ascir_op::Abs consumer("consumer");
    consumer.x = cast.y;
    const auto producer_node = graph.FindNode("cast");
    const auto consumer_node = graph.FindNode("consumer");
    ASSERT_NE(producer_node, nullptr);
    ASSERT_NE(consumer_node, nullptr);
    producer_node->attr.sched.exec_condition = condition;
    consumer_node->attr.sched.exec_condition = condition;
    auto &output = producer_node->outputs[0];
    output.attr.mem.position = af::Position::kPositionVecCalc;

    TensorInfoMap tensor_infos;
    auto &info = tensor_infos[&output.attr];
    info.mem_position = af::Position::kPositionVecCalc;
    BufQueAllocator allocator;
    allocator.InitTensorReuseInfoAndLifeTime(producer_node, &output, info, true, false);

    EXPECT_FALSE(info.is_reusable);
    EXPECT_FALSE(info.is_can_reuse_others);
    EXPECT_EQ(info.life_end, std::numeric_limits<int64_t>::max());
    // The cached source must not become an in-place destination even when its
    // direct consumer carries the same static cache annotation.
    TensorInfo consumer_info;
    EXPECT_EQ(BufQueAllocator::FindBestInplaceSource(consumer_node, consumer_info, tensor_infos), nullptr);
  }
}

TEST_F(BufQueAllocatorUT, UncachedIntermediateRetainsInplaceReuse) {
  af::AscGraph graph("uncached_chain_reuse");
  const auto size = graph.CreateSizeVar(20);
  const auto axis = graph.CreateAxis("axis", size);
  af::ascir_op::Data input("input", graph);
  af::ascir_op::Cast cast("cast");
  cast.x = input.y;
  cast.y.dtype = af::DT_FLOAT;
  *cast.y.axis = {axis.id};
  *cast.y.repeats = {size};
  *cast.y.strides = {af::ops::One};
  af::ascir_op::Abs consumer("consumer");
  consumer.x = cast.y;
  const auto producer_node = graph.FindNode("cast");
  const auto consumer_node = graph.FindNode("consumer");
  ASSERT_NE(producer_node, nullptr);
  ASSERT_NE(consumer_node, nullptr);
  producer_node->attr.sched.exec_condition = af::ExecuteCondition::kNoCache;
  auto &output = producer_node->outputs[0];
  output.attr.mem.position = af::Position::kPositionVecCalc;

  TensorInfoMap tensor_infos;
  auto &info = tensor_infos[&output.attr];
  info.mem_position = af::Position::kPositionVecCalc;
  BufQueAllocator allocator;
  allocator.InitTensorReuseInfoAndLifeTime(producer_node, &output, info, true, false);

  EXPECT_TRUE(info.is_reusable);
  EXPECT_TRUE(info.is_can_reuse_others);
  EXPECT_EQ(info.life_end, consumer_node->GetOpDescBarePtr()->GetId());
  TensorInfo consumer_info;
  EXPECT_EQ(BufQueAllocator::FindBestInplaceSource(consumer_node, consumer_info, tensor_infos), &info);
}

TEST_F(BufQueAllocatorUT, CachedQueueLifetimeKeepsSingleBuffer) {
  for (const auto position : {af::Position::kPositionVecIn, af::Position::kPositionVecOut}) {
    for (const bool cached : {false, true}) {
      af::AscGraph graph("cache_queue_lifetime");
      const auto size = graph.CreateSizeVar(20);
      const auto axis = graph.CreateAxis("axis", size);
      af::ascir_op::Data input("input", graph);
      af::ascir_op::Load load("load");
      load.x = input.y;
      *load.y.axis = {axis.id};
      *load.y.repeats = {size};
      *load.y.strides = {af::ops::One};
      const auto node = graph.FindNode("load");
      ASSERT_NE(node, nullptr);
      node->attr.sched.exec_condition =
          cached ? af::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis : af::ExecuteCondition::kNoCache;
      auto &output = node->outputs[0];
      output.attr.mem.position = position;
      TensorInfo info;
      BufQueAllocator allocator;
      allocator.InitTensorReuseInfoAndLifeTime(node, &output, info, true, false);
      EXPECT_EQ(info.buf_num, cached ? 1 : kDbBufNum);
      EXPECT_EQ(info.is_reusable, !cached);
      EXPECT_EQ(info.is_can_reuse_others, !cached);
      if (cached) {
        EXPECT_EQ(info.life_end, std::numeric_limits<int64_t>::max());
      }
    }
  }
}

TEST_F(BufQueAllocatorUT, ArangeOutputUsesNormalUbBufferAllocation) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("arange_ub_allocation");
  const auto size = graph.CreateSizeVar("size");
  const auto axis = graph.CreateAxis("axis", size);

  af::ascir_op::Arange arange("arange");
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.attr.api.unit = af::ComputeUnit::kUnitVector;
  arange.attr.sched.axis = {axis.id};
  arange.y.dtype = af::DT_INT32;
  *arange.y.axis = {axis.id};
  *arange.y.repeats = {size};
  *arange.y.strides = {af::ops::One};

  ASSERT_NE(graph.AddNode(arange), nullptr);
  ASSERT_EQ(BufQueAllocator().SetOutputTensorAttr(graph), af::SUCCESS);

  const auto arange_node = graph.FindNode("arange");
  ASSERT_NE(arange_node, nullptr);
  EXPECT_EQ(arange_node->outputs[0].attr.mem.hardware, af::MemHardware::kMemHardwareUB);
  EXPECT_EQ(arange_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeBuffer);
  EXPECT_EQ(arange_node->outputs[0].attr.mem.position, af::Position::kPositionVecCalc);
}

TEST_F(BufQueAllocatorUT, IndexExprKeepsScalarNoUbAllocation) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  af::AscGraph graph("index_expr_no_ub");
  (void)af::ascir::cg::IndexExpr("index", graph, af::DT_INT32, {}, {}, {}, af::Symbol(3));
  ASSERT_EQ(BufQueAllocator().SetOutputTensorAttr(graph), af::SUCCESS);

  const auto index_node = graph.FindNode("index");
  ASSERT_NE(index_node, nullptr);
  EXPECT_NE(index_node->outputs[0].attr.mem.hardware, af::MemHardware::kMemHardwareUB);
  EXPECT_NE(index_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeBuffer);
}

TEST_F(BufQueAllocatorUT, ShortenVecoutLifetimeInsertsUb2ubBeforeStore) {
  auto graph = MakeStaticLoadStoreGraph("shorten_vecout", 32);
  ASSERT_EQ(ScheduleUtils::TopologicalSorting(graph), af::GRAPH_SUCCESS);

  ASSERT_EQ(BufQueAllocator::ShortenVecoutLifetime(graph, 0), af::SUCCESS);

  const auto load = graph.FindNode("load");
  const auto ub2ub = graph.FindNode("ub_cpy_load_0");
  const auto store = graph.FindNode("store");
  ASSERT_NE(load, nullptr);
  ASSERT_NE(ub2ub, nullptr);
  ASSERT_NE(store, nullptr);
  EXPECT_EQ(ub2ub->GetInDataAnchor(0)->GetPeerOutAnchor(), load->GetOutDataAnchor(0));
  EXPECT_EQ(store->GetInDataAnchor(0)->GetPeerOutAnchor(), ub2ub->GetOutDataAnchor(0));
  EXPECT_EQ(ub2ub->attr.sched.axis, load->attr.sched.axis);
  EXPECT_EQ(ub2ub->attr.sched.loop_axis, load->attr.sched.loop_axis);
  EXPECT_EQ(ub2ub->outputs[0].attr.axis, load->outputs[0].attr.axis);
  EXPECT_EQ(ub2ub->outputs[0].attr.repeats, load->outputs[0].attr.repeats);
  EXPECT_EQ(ub2ub->outputs[0].attr.strides, load->outputs[0].attr.strides);
}

static af::AscGraph MakeSimtInlineTransformGraph() {
  af::AscGraph graph("simt_inline_transform");
  const auto size = graph.CreateSizeVar(8);
  const auto axis = graph.CreateAxis("axis", size);
  const std::vector<af::AxisId> axes = {axis.id};
  const std::vector<af::Expression> repeats = {size};
  const std::vector<af::Expression> strides = {af::ops::One};

  af::ascir_op::Data input("input", graph);
  input.ir_attr.SetIndex(0);
  input.y.dtype = ge::DT_FLOAT16;
  input.attr.api.type = af::ApiType::kAPITypeBuffer;
  *input.y.axis = axes;
  *input.y.repeats = repeats;
  *input.y.strides = strides;

  af::ascir_op::Load input_boundary("input_boundary");
  input_boundary.x = input.y;
  input_boundary.y.dtype = ge::DT_FLOAT16;
  input_boundary.attr.api.compute_type = af::ComputeType::kComputeLoad;
  input_boundary.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *input_boundary.y.axis = axes;
  *input_boundary.y.repeats = repeats;
  *input_boundary.y.strides = strides;

  af::ascir_op::Pow inline_transform("inline_transform");
  inline_transform.x1 = input_boundary.y;
  inline_transform.x2 = input_boundary.y;
  inline_transform.y.dtype = ge::DT_FLOAT16;
  inline_transform.attr.api.compute_type = af::ComputeType::kComputeElewise;
  inline_transform.attr.api.type = af::ApiType::kAPITypeCompute;
  inline_transform.attr.api.unit = af::ComputeUnit::kUnitVector;
  *inline_transform.y.axis = axes;
  *inline_transform.y.repeats = repeats;
  *inline_transform.y.strides = strides;

  af::ascir_op::Store store("store");
  store.x = inline_transform.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store.y.dtype = ge::DT_FLOAT16;
  *store.y.axis = axes;
  *store.y.repeats = repeats;
  *store.y.strides = strides;

  af::ascir_op::Output output("output");
  output.x = store.y;
  output.ir_attr.SetIndex(0);

  return graph;
}

static af::AscGraph MakeDirectGmLoadGraph() {
  af::AscGraph graph("direct_gm_load");
  const auto size = graph.CreateSizeVar(8);
  const auto axis = graph.CreateAxis("axis", size);
  const std::vector<af::AxisId> axes = {axis.id};
  const std::vector<af::Expression> repeats = {size};
  const std::vector<af::Expression> strides = {af::ops::One};

  af::ascir_op::Data input("input", graph);
  input.ir_attr.SetIndex(0);
  input.y.dtype = ge::DT_FLOAT16;
  input.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load direct_gm_load("direct_gm_load");
  direct_gm_load.x = input.y;
  direct_gm_load.y.dtype = ge::DT_FLOAT16;
  direct_gm_load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  direct_gm_load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *direct_gm_load.y.axis = axes;
  *direct_gm_load.y.repeats = repeats;
  *direct_gm_load.y.strides = strides;

  af::ascir_op::Abs supported_op("supported_op");
  supported_op.x = direct_gm_load.y;
  supported_op.y.dtype = ge::DT_FLOAT16;
  supported_op.attr.api.compute_type = af::ComputeType::kComputeElewise;
  supported_op.attr.api.unit = af::ComputeUnit::kUnitVector;
  *supported_op.y.axis = axes;
  *supported_op.y.repeats = repeats;
  *supported_op.y.strides = strides;

  af::ascir_op::Store store("store");
  store.x = supported_op.y;
  store.y.dtype = ge::DT_FLOAT16;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  *store.y.axis = axes;
  *store.y.repeats = repeats;
  *store.y.strides = strides;

  af::ascir_op::Output output("output");
  output.x = store.y;
  output.ir_attr.SetIndex(0);
  return graph;
}

TEST_F(BufQueAllocatorUT, GetAndSetNodeTempBufferSkipsSimtInlineTransform) {
  auto graph = MakeSimtInlineTransformGraph();
  auto input_boundary = graph.FindNode("input_boundary");
  auto inline_transform = graph.FindNode("inline_transform");
  ASSERT_NE(input_boundary, nullptr);
  ASSERT_NE(inline_transform, nullptr);

  ASSERT_EQ(ascgen_utils::indirect_load::GetTemplateRole(inline_transform),
            ascgen_utils::indirect_load::TemplateRole::kNone);
  ASSERT_EQ(BufQueAllocator().GetAndSetNodeTempBuffer(inline_transform), af::SUCCESS);
  ASSERT_FALSE(inline_transform->attr.tmp_buffers.empty());

  ASSERT_EQ(ascgen_utils::indirect_load::SetTemplateRole(
                inline_transform, ascgen_utils::indirect_load::TemplateRole::kSimtInlineTransform),
            af::SUCCESS);
  ASSERT_EQ(BufQueAllocator().GetAndSetNodeTempBuffer(inline_transform), af::SUCCESS);

  EXPECT_TRUE(inline_transform->attr.tmp_buffers.empty());
  EXPECT_EQ(ascgen_utils::indirect_load::GetTemplateRole(inline_transform),
            ascgen_utils::indirect_load::TemplateRole::kSimtInlineTransform);
  EXPECT_EQ(ascgen_utils::indirect_load::GetInputProducer(inline_transform, 0UL), input_boundary);
  EXPECT_EQ(ascgen_utils::indirect_load::GetInputProducer(inline_transform, 1UL), input_boundary);
  const auto consumer = ascgen_utils::indirect_load::GetOnlyOutputConsumer(inline_transform);
  ASSERT_NE(consumer, nullptr);
  EXPECT_EQ(consumer->GetName(), "store");
}

TEST_F(BufQueAllocatorUT, AllocBufQueKeepsSimtDirectGmLoadAsNormalQueue) {
  auto graph = MakeDirectGmLoadGraph();
  auto direct_gm_load = graph.FindNode("direct_gm_load");
  ASSERT_NE(direct_gm_load, nullptr);
  ASSERT_EQ(ascgen_utils::indirect_load::SetTemplateRole(
                direct_gm_load, ascgen_utils::indirect_load::TemplateRole::kSimtDirectGmBoundary),
            af::SUCCESS);

  ASSERT_EQ(BufQueAllocator().AllocBufQueForSingleImplGraph(graph, 4UL), af::SUCCESS);

  ASSERT_EQ(direct_gm_load->GetOutDataNodesPtr().size(), 1UL);
  ASSERT_NE(direct_gm_load->GetOutDataNodesPtr()[0], nullptr);
  EXPECT_EQ(direct_gm_load->GetOutDataNodesPtr()[0]->GetName(), "supported_op");
  ASSERT_EQ(direct_gm_load->outputs().size(), 1UL);
  ASSERT_NE(direct_gm_load->outputs()[0], nullptr);
  EXPECT_EQ(direct_gm_load->outputs()[0]->attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
  EXPECT_EQ(direct_gm_load->outputs()[0]->attr.mem.position, af::Position::kPositionVecIn);
  EXPECT_NE(direct_gm_load->outputs()[0]->attr.que.id, af::kIdNone);
  EXPECT_EQ(ascgen_utils::indirect_load::GetTemplateRole(direct_gm_load),
            ascgen_utils::indirect_load::TemplateRole::kSimtDirectGmBoundary);
}

TEST_F(BufQueAllocatorUT, QueueOverflowFallsBackToSingleBuffer) {
  auto graph = MakeStaticLoadStoreGraph("queue_overflow_single_buffer", 16);

  ASSERT_EQ(BufQueAllocator().AllocBufQueForSingleImplGraph(graph, 0UL), af::SUCCESS);

  size_t queue_num = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    for (const auto &output : node->outputs()) {
      if (output->attr.mem.alloc_type == af::AllocType::kAllocTypeQueue) {
        ++queue_num;
        EXPECT_EQ(output->attr.que.buf_num, 1);
      }
    }
  }
  EXPECT_GT(queue_num, 0UL);
}

TEST_F(BufQueAllocatorUT, QueueWithinLimitKeepsDoubleBuffer) {
  auto graph = MakeStaticLoadStoreGraph("queue_within_limit_double_buffer", 16);

  ASSERT_EQ(BufQueAllocator().AllocBufQueForSingleImplGraph(graph, 4UL), af::SUCCESS);

  bool has_double_buffer = false;
  for (const auto &node : graph.GetAllNodes()) {
    for (const auto &output : node->outputs()) {
      if (output->attr.mem.alloc_type == af::AllocType::kAllocTypeQueue) {
        has_double_buffer = has_double_buffer || output->attr.que.buf_num == kDbBufNum;
      }
    }
  }
  EXPECT_TRUE(has_double_buffer);
}

static ascir::FusedScheduledResult MakeAllLoadReduceResult(bool dynamic_shape = true) {
  af::testing::AscGraphBuilder builder("all_load_reduce");
  const auto rows = dynamic_shape ? builder.SizeVar("rows") : af::Symbol(8);
  auto graph = builder.Loops({rows, af::Symbol(16)})
                   .Data("input", 0)
                   .Load("load", "input")
                   .Sum("sum", "load", {1})
                   .Store("store", "sum")
                   .Output("out", "store", 0)
                   .Build();
  EXPECT_EQ(AscGraphInfoComplete::CompleteApiInfo(graph), af::SUCCESS);
  auto result = MakeFusedScheduledResultWithGraphs({graph});
  EXPECT_EQ(AscGraphInfoComplete::CollectFrontendShapeVars(graph, result.frontend_shape_vars), af::SUCCESS);
  result.frontend_shape_vars_collected = true;
  result.node_idx_to_scheduled_results[0][0].is_reduce_mem_reuse = true;
  return result;
}

TEST_F(BufQueAllocatorUT, AdaptiveQueueBuffersOnlyForDynamicAllLoadReduce) {
  for (const bool dynamic_shape : {false, true}) {
    for (const bool all_load : {false, true}) {
      for (const bool cv : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "dynamic=" << dynamic_shape << " all_load=" << all_load << " cv=" << cv);
        auto result = MakeAllLoadReduceResult(dynamic_shape);
        auto &scheduled = result.node_idx_to_scheduled_results[0][0];
        scheduled.is_reduce_mem_reuse = all_load;
        scheduled.cube_type = cv ? ascir::CubeTemplateType::kCommon : ascir::CubeTemplateType::kDefault;
        auto &groups = scheduled.schedule_groups;
        groups.emplace_back().impl_graphs.push_back(MakeDirectGmLoadGraph());
        ASSERT_EQ(BufQueAllocator().PrepareImplGraphMemoryPlan(result), af::SUCCESS);
        const auto &graph = groups[0].impl_graphs[0];
        EXPECT_EQ(ascgen_utils::UsesAdaptiveQueueBuffers(graph), dynamic_shape && all_load && !cv);
        EXPECT_FALSE(ascgen_utils::UsesAdaptiveQueueBuffers(groups[1].impl_graphs[0]));
        ASSERT_NE(graph.FindNode("load"), nullptr);
        EXPECT_EQ(graph.FindNode("load")->outputs[0].attr.que.buf_num, kDbBufNum);
      }
    }
  }
}

TEST_F(BufQueAllocatorUT, AdaptiveQueueBuffersPreserveCachedSingleBuffers) {
  for (const bool cache_sum : {false, true}) {
    auto result = MakeAllLoadReduceResult();
    const auto &graph = result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
    const auto load = graph.FindNode("load");
    const auto sum = graph.FindNode("sum");
    ASSERT_NE(load, nullptr);
    ASSERT_NE(sum, nullptr);
    load->attr.sched.exec_condition = af::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis;
    if (cache_sum) {
      sum->attr.sched.exec_condition = load->attr.sched.exec_condition;
    }
    ASSERT_EQ(BufQueAllocator().PrepareImplGraphMemoryPlan(result), af::SUCCESS);
    EXPECT_EQ(load->outputs[0].attr.que.buf_num, 1);
    EXPECT_EQ(sum->outputs[0].attr.que.buf_num, cache_sum ? 1 : kDbBufNum);
    EXPECT_EQ(ascgen_utils::UsesAdaptiveQueueBuffers(graph), !cache_sum);
  }
}

TEST_F(BufQueAllocatorUT, AdaptiveQueueBuffersSkipScalarAndDirectGmPipelines) {
  for (const bool scalar : {false, true}) {
    auto result = MakeAllLoadReduceResult();
    const auto &graph = result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
    const auto load = graph.FindNode("load");
    ASSERT_NE(load, nullptr);
    if (scalar) {
      load->outputs[0].attr.repeats = {af::ops::One, af::ops::One};
    } else {
      ASSERT_EQ(ascgen_utils::indirect_load::SetTemplateRole(
                    load, ascgen_utils::indirect_load::TemplateRole::kSimtDirectGmBoundary),
                af::SUCCESS);
    }
    ASSERT_EQ(BufQueAllocator().PrepareImplGraphMemoryPlan(result), af::SUCCESS);
    EXPECT_FALSE(ascgen_utils::UsesAdaptiveQueueBuffers(graph));
  }
}

TEST_F(BufQueAllocatorUT, AdaptiveQueueBuffersRequireLegacyAxesReorder) {
  auto &config = att::AutoFuseConfig::MutableAttStrategyConfig();
  const auto original_config = config;
  const auto *flags = std::getenv("AUTOFUSE_DFX_FLAGS");
  const bool had_flags = flags != nullptr;
  const std::string original_flags = had_flags ? flags : "";
  const auto check = [&](const char *options, bool expected) {
    SCOPED_TRACE(options);
    auto result = MakeAllLoadReduceResult();
    config.Reset();
    setenv("AUTOFUSE_DFX_FLAGS", options, 1);
    EXPECT_EQ(BufQueAllocator().PrepareImplGraphMemoryPlan(result), af::SUCCESS);
    const auto &graph = result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
    EXPECT_EQ(ascgen_utils::UsesAdaptiveQueueBuffers(graph), expected);
  };
  check("--autofuse_att_algorithm=HighPerf", false);
  EXPECT_EQ(config.tiling_algorithm, "HighPerf");
  check("--mlir_codegen_config=mlir", false);
  check("--mlir_codegen_config=fallback", false);
  check("--mlir_codegen_config=none", true);
  config = original_config;
  if (had_flags) {
    setenv("AUTOFUSE_DFX_FLAGS", original_flags.c_str(), 1);
  } else {
    unsetenv("AUTOFUSE_DFX_FLAGS");
  }
}

TEST_F(BufQueAllocatorUT, PrepareImplGraphMemoryPlanDoesNotPopulateFusedIoNodes) {
  auto fused_result = MakeFusedScheduledResultWithGraphs({MakeStaticLoadStoreGraph("prepared", 16)});

  BufQueAllocator allocator;
  ASSERT_EQ(allocator.PrepareImplGraphMemoryPlan(fused_result), af::SUCCESS);

  EXPECT_TRUE(fused_result.input_nodes.empty());
  EXPECT_TRUE(fused_result.output_nodes.empty());
  EXPECT_TRUE(fused_result.workspace_nodes.empty());
  auto &impl_graph = fused_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  auto load = impl_graph.FindNode("load");
  ASSERT_NE(load, nullptr);
  EXPECT_EQ(load->outputs[0].attr.mem.hardware, af::MemHardware::kMemHardwareUB);
}

TEST_F(BufQueAllocatorUT, CollectFusedIoNodesOnlyUsesRetainedImplGraphs) {
  auto fused_result = MakeFusedScheduledResultWithGraphs(
      {MakeStaticLoadStoreGraph("dropped", 16, 0), MakeStaticLoadStoreGraph("kept", 16, 1)});

  BufQueAllocator allocator;
  ASSERT_EQ(allocator.PrepareImplGraphMemoryPlan(fused_result), af::SUCCESS);
  auto &impl_graphs = fused_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs;
  impl_graphs.erase(impl_graphs.begin());
  ASSERT_EQ(allocator.CollectFusedIoNodes(fused_result), af::SUCCESS);

  ASSERT_EQ(fused_result.input_nodes.size(), 1UL);
  ASSERT_EQ(fused_result.output_nodes.size(), 1UL);
  EXPECT_EQ(fused_result.input_nodes[0]->GetName(), "data1");
  EXPECT_EQ(fused_result.output_nodes[0]->GetName(), "output1");
}

TEST_F(BufQueAllocatorUT, AllocBufQueKeepsOldOneShotBehavior) {
  auto fused_result = MakeFusedScheduledResultWithGraphs({MakeStaticLoadStoreGraph("one_shot", 16)});

  ASSERT_EQ(BufQueAllocator().AllocBufQue(fused_result), af::SUCCESS);
  ASSERT_EQ(fused_result.input_nodes.size(), 1UL);
  ASSERT_EQ(fused_result.output_nodes.size(), 1UL);
}

static af::AscGraph MakePartitionReadyArangeGraph(const std::string &name) {
  af::AscGraph graph(name.c_str());
  const af::Expression size = graph.CreateSizeVar(64);
  auto axis = graph.CreateAxis("z0", size);

  af::ascir_op::Arange arange("arange", graph);
  arange.ir_attr.SetBase(af::Symbol(0));
  arange.ir_attr.SetStep(af::Symbol(1));
  arange.y.dtype = ge::DT_INT32;
  *arange.y.axis = {axis.id};
  *arange.y.repeats = {size};
  *arange.y.strides = {af::ops::One};
  *arange.y.vectorized_axis = {axis.id};
  *arange.y.vectorized_strides = {af::ops::One};

  af::ascir_op::Store store("store");
  store.x = arange.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  store.y.dtype = ge::DT_INT32;
  *store.y.axis = {axis.id};
  *store.y.repeats = {size};
  *store.y.strides = {af::ops::One};

  af::ascir_op::Output output("output");
  output.x = store.y;
  output.ir_attr.SetIndex(0);
  output.y.dtype = ge::DT_INT32;

  for (const auto &node : graph.GetAllNodes()) {
    node->attr.sched.axis = {axis.id};
  }
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  return graph;
}

TEST_F(BufQueAllocatorUT, UBFuseContextKeepsArangeInRootGraph) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  auto fused_result = MakeFusedScheduledResultWithGraphs({MakePartitionReadyArangeGraph("ubfuse_arange")});
  fused_result.node_idx_to_scheduled_results[0][0].cube_type = ascir::CubeTemplateType::kUBFuse;

  BufQueAllocator allocator;
  ASSERT_EQ(allocator.PrepareImplGraphMemoryPlan(fused_result), af::SUCCESS);

  auto &impl_graph = fused_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  // UBFuse 上下文下 Arange 不参与 VF 分区, 保留在根图走普通 ArangeApiCall。
  EXPECT_NE(impl_graph.FindNode("arange"), nullptr);
  EXPECT_EQ(impl_graph.FindNode("ubfuse_arange_VfNode_0"), nullptr);
  std::vector<af::AscGraph> subgraphs;
  ASSERT_EQ(impl_graph.GetAllSubGraphs(subgraphs), af::SUCCESS);
  EXPECT_TRUE(subgraphs.empty());
}

TEST_F(BufQueAllocatorUT, DefaultContextStillPartitionsArangeIntoVf) {
  ge::PlatformContext::GetInstance().SetPlatform("3510");
  auto fused_result = MakeFusedScheduledResultWithGraphs({MakePartitionReadyArangeGraph("default_arange")});

  BufQueAllocator allocator;
  ASSERT_EQ(allocator.PrepareImplGraphMemoryPlan(fused_result), af::SUCCESS);

  auto &impl_graph = fused_result.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs[0];
  // 非 UBFuse 上下文行为不变: Arange 仍按既有行为分区进 VF 子图。
  EXPECT_EQ(impl_graph.FindNode("arange"), nullptr);
  EXPECT_NE(impl_graph.FindNode("default_arange_VfNode_0"), nullptr);
  std::vector<af::AscGraph> subgraphs;
  ASSERT_EQ(impl_graph.GetAllSubGraphs(subgraphs), af::SUCCESS);
  ASSERT_EQ(subgraphs.size(), 1UL);
  EXPECT_NE(subgraphs[0].FindNode("arange"), nullptr);
}

TEST_F(BufQueAllocatorUT, test_reuse_id_vecacc) {
  af::AscGraph graph("test_reuse_id_vecacc");
  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data x("x", graph);
  x.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = x.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, One};

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs0.y.axis = {z0.id, z1.id};
  *abs0.y.repeats = {s0, s1};
  *abs0.y.strides = {s1, One};

  af::ascir_op::Abs abs1("abs1");
  abs1.x = abs0.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs1.y.axis = {z0.id, z1.id};
  *abs1.y.repeats = {s0, s1};
  *abs1.y.strides = {s1, One};

  af::ascir_op::Abs abs2("abs2");
  abs2.x = abs1.y;
  abs2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs2.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs2.y.axis = {z0.id, z1.id};
  *abs2.y.repeats = {s0, s1};
  *abs2.y.strides = {s1, One};

  af::ascir_op::Abs abs3("abs3");
  abs3.x = abs2.y;
  abs3.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs3.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs3.y.axis = {z0.id, z1.id};
  *abs3.y.repeats = {s0, s1};
  *abs3.y.strides = {s1, One};

  af::ascir_op::Store store("store");
  store.x = abs3.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;
  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);

  auto load_result = graph.FindNode(load.GetName().c_str());  // vec in
  EXPECT_EQ(load_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load_result->outputs[0].attr.mem.reuse_id, 0);
  auto abs0_result = graph.FindNode(abs0.GetName().c_str());  // vecout
  EXPECT_EQ(abs0_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(abs0_result->outputs[0].attr.mem.reuse_id, 1);
  auto abs1_result = graph.FindNode(abs1.GetName().c_str());  // vecout
  EXPECT_EQ(abs1_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(abs1_result->outputs[0].attr.mem.reuse_id, 2);
  auto abs2_result = graph.FindNode(abs2.GetName().c_str());  // vecout
  EXPECT_EQ(abs2_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(abs2_result->outputs[0].attr.mem.reuse_id, 3);
  auto abs3_result = graph.FindNode(abs3.GetName().c_str());  // vecout
  EXPECT_EQ(abs3_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(abs3_result->outputs[0].attr.mem.reuse_id, 4);
}

TEST_F(BufQueAllocatorUT, test_reuse_id_no_reuse_input) {
  af::AscGraph graph("LoadAbsStore");
  af::ascir_op::Data x("x", graph);
  x.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = x.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs1("abs1");
  abs1.x = abs0.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Store store("store");
  store.x = abs1.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);

  auto load_result = graph.FindNode(load.GetName().c_str());
  EXPECT_EQ(load_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load_result->outputs[0].attr.mem.reuse_id, 0);
  auto abs0_result = graph.FindNode(abs0.GetName().c_str());
  EXPECT_EQ(abs0_result->outputs[0].attr.buf.id, 1);
  EXPECT_EQ(abs0_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto abs1_result = graph.FindNode(abs1.GetName().c_str());
  EXPECT_EQ(abs1_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(abs1_result->outputs[0].attr.mem.reuse_id, 2);  // vecout should not reuse vecin
}

TEST_F(BufQueAllocatorUT, test_reuse_id_no_reduce_to_broadcast) {
  af::AscGraph graph("test_reuse_id_no_reduce_to_broadcast");
  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data x("x", graph);
  x.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = x.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, One};

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs0.y.axis = {z0.id, z1.id};
  *abs0.y.repeats = {s0, s1};
  *abs0.y.strides = {s1, One};

  af::ascir_op::Max reduce0("reduce0");
  reduce0.x = abs0.y;
  reduce0.attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduce0.attr.api.unit = af::ComputeUnit::kUnitVector;
  *reduce0.y.axis = {z0.id, z1.id};
  *reduce0.y.repeats = {One, s1};
  *reduce0.y.strides = {One, One};

  af::ascir_op::Abs abs1("abs1");
  abs1.x = reduce0.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs1.y.axis = {z0.id, z1.id};
  *abs1.y.repeats = {One, s1};
  *abs1.y.strides = {One, One};

  af::ascir_op::Abs abs2("abs2");
  abs2.x = abs1.y;
  abs2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs2.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs2.y.axis = {z0.id, z1.id};
  *abs2.y.repeats = {One, s1};
  *abs2.y.strides = {One, One};

  af::ascir_op::Abs abs3("abs3");
  abs3.x = abs2.y;
  abs3.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs3.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs3.y.axis = {z0.id, z1.id};
  *abs3.y.repeats = {One, s1};
  *abs3.y.strides = {One, One};

  af::ascir_op::Broadcast brc("brc");
  brc.x = abs3.y;
  brc.attr.api.compute_type = af::ComputeType::kComputeBroadcast;
  brc.attr.api.unit = af::ComputeUnit::kUnitVector;
  *brc.y.axis = {z0.id, z1.id};
  *brc.y.repeats = {One, s1};
  *brc.y.strides = {One, One};

  af::ascir_op::Abs abs4("abs4");
  abs4.x = brc.y;
  abs4.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs4.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs4.y.axis = {z0.id, z1.id};
  *abs4.y.repeats = {One, s1};
  *abs4.y.strides = {One, One};

  af::ascir_op::Store store("store");
  store.x = abs4.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {One, s1};
  *store.y.strides = {One, One};

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);

  auto load_result = graph.FindNode(load.GetName().c_str());
  EXPECT_EQ(load_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load_result->outputs[0].attr.mem.reuse_id, 0);
  auto abs0_result = graph.FindNode(abs0.GetName().c_str());
  EXPECT_EQ(abs0_result->outputs[0].attr.buf.id, 1);
  EXPECT_EQ(abs0_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto abs1_result = graph.FindNode(abs1.GetName().c_str());
  auto abs3_result = graph.FindNode(abs3.GetName().c_str());
  EXPECT_NE(abs1_result->outputs[0].attr.buf.id, abs3_result->outputs[0].attr.buf.id);  // not reuse after reduce
}

TEST_F(BufQueAllocatorUT, test_vecout_reduce_not_reuse_other) {
  af::AscGraph graph("test_vecout_reduce_not_reuse_other");
  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data x("x", graph);
  x.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = x.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *load.y.axis = {z0.id, z1.id};
  *load.y.repeats = {s0, s1};
  *load.y.strides = {s1, One};

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs0.y.axis = {z0.id, z1.id};
  *abs0.y.repeats = {s0, s1};
  *abs0.y.strides = {s1, One};

  af::ascir_op::Store store("store");
  store.x = abs0.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, One};

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Abs abs1("abs1");
  abs1.x = abs0.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.unit = af::ComputeUnit::kUnitVector;
  *abs1.y.axis = {z0.id, z1.id};
  *abs1.y.repeats = {s0, s1};
  *abs1.y.strides = {s1, One};

  af::ascir_op::Add add0("add0");
  add0.x1 = abs1.y;
  add0.x2 = abs0.y;
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.attr.api.unit = af::ComputeUnit::kUnitVector;
  *add0.y.axis = {z0.id, z1.id};
  *add0.y.repeats = {s0, s1};
  *add0.y.strides = {s1, One};

  af::ascir_op::Max reduce0("reduce0");
  reduce0.x = add0.y;
  reduce0.attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduce0.attr.api.unit = af::ComputeUnit::kUnitVector;
  *reduce0.y.axis = {z0.id, z1.id};
  *reduce0.y.repeats = {One, s1};
  *reduce0.y.strides = {One, One};

  af::ascir_op::Store store1("store1");
  store1.x = reduce0.y;
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *store1.y.axis = {z0.id, z1.id};
  *store1.y.repeats = {One, s1};
  *store1.y.strides = {One, One};

  af::ascir_op::Output y1("y1");
  y1.x = store1.y;
  y1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y1.attr.api.type = af::ApiType::kAPITypeBuffer;

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);

  auto load_result = graph.FindNode(load.GetName().c_str());  // vec in
  EXPECT_EQ(load_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load_result->outputs[0].attr.mem.reuse_id, 0);
  auto abs0_result = graph.FindNode(abs0.GetName().c_str());  // vec out
  EXPECT_EQ(abs0_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(abs0_result->outputs[0].attr.mem.reuse_id, 1);
  auto reduce_result = graph.FindNode(reduce0.GetName().c_str());  // vec out
  EXPECT_EQ(reduce_result->outputs[0].attr.que.id, 2);
  EXPECT_EQ(reduce_result->outputs[0].attr.mem.reuse_id, 4);
}

TEST_F(BufQueAllocatorUT, test_vecout_db_reuse) {
  af::AscGraph graph("LoadAbsStore");
  af::ascir_op::Data x("x", graph);
  x.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load("load");
  load.x = x.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Max reduce0("reduce0");
  reduce0.x = abs0.y;
  reduce0.attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduce0.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs1("abs1");
  abs1.x = reduce0.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Store store1("store1");
  store1.x = abs1.y;
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.attr.api.unit = af::ComputeUnit::kUnitMTE3;

  af::ascir_op::Abs abs2("abs2");
  abs2.x = reduce0.y;
  abs2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs2.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Store store2("store2");
  store2.x = abs2.y;
  store2.attr.api.compute_type = af::ComputeType::kComputeStore;
  store2.attr.api.unit = af::ComputeUnit::kUnitMTE3;

  af::ascir_op::Abs abs3("abs3");
  abs3.x = reduce0.y;
  abs3.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs3.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Store store3("store3");
  store3.x = abs3.y;
  store3.attr.api.compute_type = af::ComputeType::kComputeStore;
  store3.attr.api.unit = af::ComputeUnit::kUnitMTE3;

  af::ascir_op::Output y1("y1");
  y1.x = store1.y;
  y1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y1.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Output y2("y2");
  y2.x = store2.y;
  y2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y2.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Output y3("y3");
  y3.x = store3.y;
  y3.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y3.attr.api.type = af::ApiType::kAPITypeBuffer;

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);

  auto labs1_result = graph.FindNode(abs1.GetName().c_str());
  EXPECT_EQ(labs1_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(labs1_result->outputs[0].attr.mem.reuse_id, 3);
  auto abs2_result = graph.FindNode(abs2.GetName().c_str());
  EXPECT_EQ(abs2_result->outputs[0].attr.que.id, 2);
  EXPECT_EQ(abs2_result->outputs[0].attr.mem.reuse_id, 4);
  auto abs3_result = graph.FindNode(abs3.GetName().c_str());
  EXPECT_NE(abs3_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(abs3_result->outputs[0].attr.mem.reuse_id, 5);
}

TEST_F(BufQueAllocatorUT, test_shorten_load_lifetime) {
  af::AscGraph graph("shorten_load");
  auto ONE = af::Symbol(1);
  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", af::Axis::kAxisTypeTileInner, s1, {}, -1);

  af::ascir_op::Data x0("x0", graph);
  x0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x0.attr.api.type = af::ApiType::kAPITypeBuffer;
  af::ascir_op::Data x1("x1", graph);
  x1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x1.attr.api.type = af::ApiType::kAPITypeBuffer;
  af::ascir_op::Data x2("x2", graph);
  x2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x2.attr.api.type = af::ApiType::kAPITypeBuffer;
  af::ascir_op::Data x3("x3", graph);
  x3.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x3.attr.api.type = af::ApiType::kAPITypeBuffer;
  af::ascir_op::Data x4("x4", graph);
  x4.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x4.attr.api.type = af::ApiType::kAPITypeBuffer;
  af::ascir_op::Data x5("x5", graph);
  x5.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x5.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load0("load0");
  load0.x = x0.y;
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.attr.api.type = af::ApiType::kAPITypeCompute;
  load0.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, ONE};

  af::ascir_op::Load load1("load1");
  load1.x = x1.y;
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.attr.api.type = af::ApiType::kAPITypeCompute;
  load1.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, ONE};

  af::ascir_op::Add add0("add0");
  add0.x1 = load0.y;
  add0.x2 = load1.y;
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.attr.api.type = af::ApiType::kAPITypeCompute;
  add0.attr.api.unit = af::ComputeUnit::kUnitVector;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z0.id, z1.id};
  *add0.y.repeats = {s0, s1};
  *add0.y.strides = {s1, ONE};

  af::ascir_op::Load load2("load2");
  load2.x = x2.y;
  load2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load2.attr.api.type = af::ApiType::kAPITypeCompute;
  load2.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load2.attr.sched.axis = {z0.id, z1.id};
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.repeats = {s0, s1};
  *load2.y.strides = {s1, ONE};

  af::ascir_op::Add add1("add1");
  add1.x1 = add0.y;
  add1.x2 = load2.y;
  add1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add1.attr.api.type = af::ApiType::kAPITypeCompute;
  add1.attr.api.unit = af::ComputeUnit::kUnitVector;
  add1.attr.sched.axis = {z0.id, z1.id};
  *add1.y.axis = {z0.id, z1.id};
  *add1.y.repeats = {s0, s1};
  *add1.y.strides = {s1, ONE};

  af::ascir_op::Load load3("load3");
  load3.x = x3.y;
  load3.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load3.attr.api.type = af::ApiType::kAPITypeCompute;
  load3.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load3.attr.sched.axis = {z0.id, z1.id};
  *load3.y.axis = {z0.id, z1.id};
  *load3.y.repeats = {s0, s1};
  *load3.y.strides = {s1, ONE};

  af::ascir_op::Add add2("add2");
  add2.x1 = add1.y;
  add2.x2 = load3.y;
  add2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add2.attr.api.type = af::ApiType::kAPITypeCompute;
  add2.attr.api.unit = af::ComputeUnit::kUnitVector;
  add2.attr.sched.axis = {z0.id, z1.id};
  *add2.y.axis = {z0.id, z1.id};
  *add2.y.repeats = {s0, s1};
  *add2.y.strides = {s1, ONE};

  af::ascir_op::Load load4("load4");
  load4.x = x4.y;
  load4.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load4.attr.api.type = af::ApiType::kAPITypeCompute;
  load4.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load4.attr.sched.axis = {z0.id, z1.id};
  *load4.y.axis = {z0.id, z1.id};
  *load4.y.repeats = {s0, s1};
  *load4.y.strides = {s1, ONE};

  af::ascir_op::Add add3("add3");
  add3.x1 = add2.y;
  add3.x2 = load4.y;
  add3.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add3.attr.api.type = af::ApiType::kAPITypeCompute;
  add3.attr.api.unit = af::ComputeUnit::kUnitVector;
  add3.attr.sched.axis = {z0.id, z1.id};
  *add3.y.axis = {z0.id, z1.id};
  *add3.y.repeats = {s0, s1};
  *add3.y.strides = {s1, ONE};

  af::ascir_op::Load load5("load5");
  load5.x = x5.y;
  load5.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load5.attr.api.type = af::ApiType::kAPITypeCompute;
  load5.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load5.attr.sched.axis = {z0.id, z1.id};
  *load5.y.axis = {z0.id, z1.id};
  *load5.y.repeats = {s0, s1};
  *load5.y.strides = {s1, ONE};

  af::ascir_op::Add add4("add4");
  add4.x1 = add3.y;
  add4.x2 = load5.y;
  add4.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add4.attr.api.type = af::ApiType::kAPITypeCompute;
  add4.attr.api.unit = af::ComputeUnit::kUnitVector;
  add4.attr.sched.axis = {z0.id, z1.id};
  *add4.y.axis = {z0.id, z1.id};
  *add4.y.repeats = {s0, s1};
  *add4.y.strides = {s1, ONE};

  af::ascir_op::Add add5("add5");
  add5.x1 = add4.y;
  add5.x2 = load0.y;
  add5.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add5.attr.api.type = af::ApiType::kAPITypeCompute;
  add5.attr.api.unit = af::ComputeUnit::kUnitVector;
  add5.attr.sched.axis = {z0.id, z1.id};
  *add5.y.axis = {z0.id, z1.id};
  *add5.y.repeats = {s0, s1};
  *add5.y.strides = {s1, ONE};

  af::ascir_op::Add add6("add6");
  add6.x1 = add5.y;
  add6.x2 = load2.y;
  add6.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add6.attr.api.type = af::ApiType::kAPITypeCompute;
  add6.attr.api.unit = af::ComputeUnit::kUnitVector;
  add6.attr.sched.axis = {z0.id, z1.id};
  *add6.y.axis = {z0.id, z1.id};
  *add6.y.repeats = {s0, s1};
  *add6.y.strides = {s1, ONE};

  af::ascir_op::Add add7("add7");
  add7.x1 = add6.y;
  add7.x2 = load3.y;
  add7.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add7.attr.api.type = af::ApiType::kAPITypeCompute;
  add7.attr.api.unit = af::ComputeUnit::kUnitVector;
  add7.attr.sched.axis = {z0.id, z1.id};
  *add7.y.axis = {z0.id, z1.id};
  *add7.y.repeats = {s0, s1};
  *add7.y.strides = {s1, ONE};

  af::ascir_op::Add add8("add8");
  add8.x1 = add7.y;
  add8.x2 = load4.y;
  add8.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add8.attr.api.type = af::ApiType::kAPITypeCompute;
  add8.attr.api.unit = af::ComputeUnit::kUnitVector;
  add8.attr.sched.axis = {z0.id, z1.id};
  *add8.y.axis = {z0.id, z1.id};
  *add8.y.repeats = {s0, s1};
  *add8.y.strides = {s1, ONE};

  af::ascir_op::Add add9("add9");
  add9.x1 = add8.y;
  add9.x2 = load1.y;
  add9.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add9.attr.api.type = af::ApiType::kAPITypeCompute;
  add9.attr.api.unit = af::ComputeUnit::kUnitVector;
  add9.attr.sched.axis = {z0.id, z1.id};
  *add9.y.axis = {z0.id, z1.id};
  *add9.y.repeats = {s0, s1};
  *add9.y.strides = {s1, ONE};

  af::ascir_op::Store store("store");
  store.x = add9.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.type = af::ApiType::kAPITypeCompute;
  add0.attr.api.unit = af::ComputeUnit::kUnitVector;
  store.attr.sched.axis = {z0.id, z1.id};
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, ONE};

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;

  ScheduleUtils::TopologicalSorting(graph);
  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);
  BufQueAllocator().SetOutputTensorAttr(graph);
  EXPECT_EQ(total_vecin_nums, 6UL);
  EXPECT_EQ(BufQueAllocator().ShortenVecinLifetime(graph, 4), af::SUCCESS);

  ScheduleUtils::TopologicalSorting(graph);
  size_t new_vecin_nums = 0UL;
  size_t new_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, new_vecin_nums, new_vecout_nums);
  BufQueAllocator().SetOutputTensorAttr(graph);
  EXPECT_EQ(new_vecin_nums, 4UL);
}

TEST_F(BufQueAllocatorUT, test_shorten_vecin_lifecycle_with_sorting) {
  auto graph = af::testing::AscGraphBuilder("shorten_load")
                   .Loops({af::testing::Sym(32), af::testing::Sym(16)})
                   .Data("data0", 0)
                   .Load("load00", "data0")
                   .Load("load01", "data0")
                   .Data("data1", 1)
                   .Load("load10", "data1")
                   .Load("load11", "data1")
                   .Data("data2", 2)
                   .Load("load20", "data2")
                   .Load("load21", "data2")
                   .Data("data3", 3)
                   .Load("load30", "data3")
                   .Load("load31", "data3")
                   .Data("data4", 4)
                   .Load("load40", "data4")
                   .Load("load41", "data4")
                   .Data("data5", 5)
                   .Load("load50", "data5")
                   .Load("load51", "data5")
                   .Data("data6", 6)
                   .Load("load60", "data6")
                   .Load("load61", "data6")
                   .Data("data7", 7)
                   .Load("load70", "data7")
                   .Load("load71", "data7")
                   .Data("data8", 8)
                   .Load("load80", "data8")
                   .Load("load81", "data8")
                   .Data("data9", 9)
                   .Load("load90", "data9")
                   .Load("load91", "data9")
                   .Mul("mul0", "load00", "load01")
                   .Mul("mul1", "load01", "load10")
                   .Mul("mul2", "load10", "load11")
                   .Mul("mul3", "load11", "load20")
                   .Mul("mul4", "load20", "load21")
                   .Mul("mul5", "load21", "load30")
                   .Mul("mul6", "load30", "load31")
                   .Mul("mul7", "load31", "load40")
                   .Mul("mul8", "load40", "load41")
                   .Mul("mul9", "load41", "load50")
                   .Mul("mul10", "load50", "load51")
                   .Mul("mul11", "load51", "load60")
                   .Mul("mul12", "load60", "load61")
                   .Mul("mul13", "load61", "load70")
                   .Mul("mul14", "load70", "load71")
                   .Mul("mul15", "load71", "load80")
                   .Mul("mul16", "load80", "load81")
                   .Mul("mul17", "load81", "load90")
                   .Mul("mul18", "load90", "load91")
                   .Concat("cat", {"mul1", "mul2", "mul3", "mul4", "mul5", "mul6", "mul7", "mul8", "mul9", "mul10",
                                   "mul11", "mul12", "mul13", "mul14", "mul15", "mul16", "mul17", "mul18"})
                   .Store("store", "cat")
                   .Output("out", "store", 0)
                   .Build();
  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);

  ScheduleUtils::TopologicalSorting(graph);
  EXPECT_EQ(BufQueAllocator().AllocBufQueForSingleImplGraph(graph, 4), af::SUCCESS);

  std::set<uint32_t> vecin_ids;
  std::set<uint32_t> vecout_ids;
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (auto &tensor : node->outputs()) {
      if (tensor->attr.mem.position == af::Position::kPositionVecIn) {
        vecin_ids.emplace(tensor->attr.que.id);
      } else if (tensor->attr.mem.position == af::Position::kPositionVecOut) {
        vecout_ids.emplace(tensor->attr.que.id);
      }
    }
  }
  ASSERT_TRUE(vecin_ids.size() <= 4UL);
  ASSERT_TRUE(vecout_ids.size() <= 4UL);
}

TEST_F(BufQueAllocatorUT, test_shorten_vecout_lifetime) {
  af::AscGraph graph("shorten_load");
  auto ONE = af::Symbol(1);
  const af::Expression s0 = graph.CreateSizeVar("s0");
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data data0("x0", graph);
  data0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  data0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load0("load0");
  load0.x = data0.y;
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.attr.api.type = af::ApiType::kAPITypeCompute;
  load0.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load0.attr.sched.axis = {z0.id};
  *load0.y.axis = {z0.id};
  *load0.y.repeats = {s0};
  *load0.y.strides = {ONE};

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load0.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.type = af::ApiType::kAPITypeCompute;
  abs0.attr.api.unit = af::ComputeUnit::kUnitVector;
  abs0.attr.sched.axis = {z0.id};
  *abs0.y.axis = {z0.id};
  *abs0.y.repeats = {s0};
  *abs0.y.strides = {ONE};

  af::ascir_op::Store store0("store0");
  store0.x = abs0.y;
  store0.attr.api.compute_type = af::ComputeType::kComputeStore;
  store0.attr.api.type = af::ApiType::kAPITypeCompute;
  store0.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store0.attr.sched.axis = {z0.id};
  *store0.y.axis = {z0.id};
  *store0.y.repeats = {s0};
  *store0.y.strides = {ONE};

  af::ascir_op::Output output0("output0");
  output0.x = store0.y;
  output0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load1("load1");
  load1.x = data0.y;
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.attr.api.type = af::ApiType::kAPITypeCompute;
  load1.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load1.attr.sched.axis = {z0.id};
  *load1.y.axis = {z0.id};
  *load1.y.repeats = {s0};
  *load1.y.strides = {ONE};

  af::ascir_op::Abs abs1("abs1");
  abs1.x = load1.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.type = af::ApiType::kAPITypeCompute;
  abs1.attr.api.unit = af::ComputeUnit::kUnitVector;
  abs1.attr.sched.axis = {z0.id};
  *abs1.y.axis = {z0.id};
  *abs1.y.repeats = {s0};
  *abs1.y.strides = {ONE};

  af::ascir_op::Store store1("store1");
  store1.x = abs1.y;
  store1.attr.api.compute_type = af::ComputeType::kComputeStore;
  store1.attr.api.type = af::ApiType::kAPITypeCompute;
  store1.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store1.attr.sched.axis = {z0.id};
  *store1.y.axis = {z0.id};
  *store1.y.repeats = {s0};
  *store1.y.strides = {ONE};

  af::ascir_op::Output output1("output1");
  output1.x = store1.y;
  output1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output1.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load2("load2");
  load2.x = data0.y;
  load2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load2.attr.api.type = af::ApiType::kAPITypeCompute;
  load2.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load2.attr.sched.axis = {z0.id};
  *load2.y.axis = {z0.id};
  *load2.y.repeats = {s0};
  *load2.y.strides = {ONE};

  af::ascir_op::Abs abs2("abs2");
  abs2.x = load2.y;
  abs2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs2.attr.api.type = af::ApiType::kAPITypeCompute;
  abs2.attr.api.unit = af::ComputeUnit::kUnitVector;
  abs2.attr.sched.axis = {z0.id};
  *abs2.y.axis = {z0.id};
  *abs2.y.repeats = {s0};
  *abs2.y.strides = {ONE};

  af::ascir_op::Store store2("store2");
  store2.x = abs2.y;
  store2.attr.api.compute_type = af::ComputeType::kComputeStore;
  store2.attr.api.type = af::ApiType::kAPITypeCompute;
  store2.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store2.attr.sched.axis = {z0.id};
  *store2.y.axis = {z0.id};
  *store2.y.repeats = {s0};
  *store2.y.strides = {ONE};

  af::ascir_op::Output output2("output2");
  output2.x = store2.y;
  output2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output2.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load3("load3");
  load3.x = data0.y;
  load3.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load3.attr.api.type = af::ApiType::kAPITypeCompute;
  load3.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load3.attr.sched.axis = {z0.id};
  *load3.y.axis = {z0.id};
  *load3.y.repeats = {s0};
  *load3.y.strides = {ONE};

  af::ascir_op::Abs abs3("abs3");
  abs3.x = load3.y;
  abs3.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs3.attr.api.type = af::ApiType::kAPITypeCompute;
  abs3.attr.api.unit = af::ComputeUnit::kUnitVector;
  abs3.attr.sched.axis = {z0.id};
  *abs3.y.axis = {z0.id};
  *abs3.y.repeats = {s0};
  *abs3.y.strides = {ONE};

  af::ascir_op::Store store3("store3");
  store3.x = abs3.y;
  store3.attr.api.compute_type = af::ComputeType::kComputeStore;
  store3.attr.api.type = af::ApiType::kAPITypeCompute;
  store3.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store3.attr.sched.axis = {z0.id};
  *store3.y.axis = {z0.id};
  *store3.y.repeats = {s0};
  *store3.y.strides = {ONE};

  af::ascir_op::Output output3("output3");
  output3.x = store3.y;
  output3.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output3.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load4("load4");
  load4.x = data0.y;
  load4.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load4.attr.api.type = af::ApiType::kAPITypeCompute;
  load4.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load4.attr.sched.axis = {z0.id};
  *load4.y.axis = {z0.id};
  *load4.y.repeats = {s0};
  *load4.y.strides = {ONE};

  af::ascir_op::Abs abs4("abs4");
  abs4.x = load4.y;
  abs4.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs4.attr.api.type = af::ApiType::kAPITypeCompute;
  abs4.attr.api.unit = af::ComputeUnit::kUnitVector;
  abs4.attr.sched.axis = {z0.id};
  *abs4.y.axis = {z0.id};
  *abs4.y.repeats = {s0};
  *abs4.y.strides = {ONE};

  af::ascir_op::Store store4("store4");
  store4.x = abs4.y;
  store4.attr.api.compute_type = af::ComputeType::kComputeStore;
  store4.attr.api.type = af::ApiType::kAPITypeCompute;
  store4.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store4.attr.sched.axis = {z0.id};
  *store4.y.axis = {z0.id};
  *store4.y.repeats = {s0};
  *store4.y.strides = {ONE};

  af::ascir_op::Output output4("output4");
  output4.x = store4.y;
  output4.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output4.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Concat concat("concat");
  concat.x = {abs0.y, abs1.y, abs2.y, abs3.y, abs4.y};
  concat.attr.api.compute_type = af::ComputeType::kComputeConcat;
  concat.attr.api.type = af::ApiType::kAPITypeCompute;
  concat.attr.api.unit = af::ComputeUnit::kUnitVector;
  concat.attr.sched.axis = {z0.id};
  *concat.y.axis = {z0.id};
  *concat.y.repeats = {s0};
  *concat.y.strides = {ONE};

  af::ascir_op::Store store("store5");
  store.x = concat.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.type = af::ApiType::kAPITypeCompute;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store.attr.sched.axis = {z0.id};
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {ONE};

  af::ascir_op::Output output5("output5");
  output5.x = store.y;
  output5.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output5.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Store store6("store6");
  store6.x = load0.y;
  store6.attr.api.compute_type = af::ComputeType::kComputeStore;
  store6.attr.api.type = af::ApiType::kAPITypeCompute;
  store6.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store6.attr.sched.axis = {z0.id};
  *store6.y.axis = {z0.id};
  *store6.y.repeats = {s0};
  *store6.y.strides = {ONE};

  af::ascir_op::Output output6("output6");
  output6.x = store6.y;
  output6.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output6.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Store store7("store7");
  store7.x = load1.y;
  store7.attr.api.compute_type = af::ComputeType::kComputeStore;
  store7.attr.api.type = af::ApiType::kAPITypeCompute;
  store7.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store7.attr.sched.axis = {z0.id};
  *store7.y.axis = {z0.id};
  *store7.y.repeats = {s0};
  *store7.y.strides = {ONE};

  af::ascir_op::Output output7("output7");
  output7.x = store7.y;
  output7.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output7.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Store store8("store8");
  store8.x = load2.y;
  store8.attr.api.compute_type = af::ComputeType::kComputeStore;
  store8.attr.api.type = af::ApiType::kAPITypeCompute;
  store8.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store8.attr.sched.axis = {z0.id};
  *store8.y.axis = {z0.id};
  *store8.y.repeats = {s0};
  *store8.y.strides = {ONE};

  af::ascir_op::Output output8("output8");
  output8.x = store8.y;
  output8.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output8.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Store store9("store9");
  store9.x = load3.y;
  store9.attr.api.compute_type = af::ComputeType::kComputeStore;
  store9.attr.api.type = af::ApiType::kAPITypeCompute;
  store9.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store9.attr.sched.axis = {z0.id};
  *store9.y.axis = {z0.id};
  *store9.y.repeats = {s0};
  *store9.y.strides = {ONE};

  af::ascir_op::Output output9("output9");
  output9.x = store9.y;
  output9.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output9.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Store store10("store10");
  store10.x = load4.y;
  store10.attr.api.compute_type = af::ComputeType::kComputeStore;
  store10.attr.api.type = af::ApiType::kAPITypeCompute;
  store10.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store10.attr.sched.axis = {z0.id};
  *store10.y.axis = {z0.id};
  *store10.y.repeats = {s0};
  *store10.y.strides = {ONE};

  af::ascir_op::Output output10("output10");
  output10.x = store10.y;
  output10.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  output10.attr.api.type = af::ApiType::kAPITypeBuffer;

  ScheduleUtils::TopologicalSorting(graph);
  EXPECT_EQ(BufQueAllocator().AllocBufQueForSingleImplGraph(graph, 4), af::SUCCESS);

  std::set<uint32_t> vecin_ids;
  std::set<uint32_t> vecout_ids;
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (auto &tensor : node->outputs()) {
      if (tensor->attr.mem.position == af::Position::kPositionVecIn) {
        vecin_ids.emplace(tensor->attr.que.id);
      } else if (tensor->attr.mem.position == af::Position::kPositionVecOut) {
        vecout_ids.emplace(tensor->attr.que.id);
      }
    }
  }
  EXPECT_LE(vecin_ids.size(), 4UL);
  EXPECT_LE(vecout_ids.size(), 4UL);
}

TEST_F(BufQueAllocatorUT, test_reuse_id_shared_and_db_reuse) {
  af::AscGraph graph("LoadAbsStore");
  auto ONE = af::Symbol(1);
  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", af::Axis::kAxisTypeTileInner, s1, {}, -1);

  af::ascir_op::Data x0("x", graph);
  x0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load0("load0");
  load0.x = x0.y;
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.attr.api.type = af::ApiType::kAPITypeCompute;
  load0.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, ONE};

  af::ascir_op::Data x1("x1", graph);
  x1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x1.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load1("load1");
  load1.x = x1.y;
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.attr.api.type = af::ApiType::kAPITypeCompute;
  load1.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, ONE};

  af::ascir_op::Add add0("add0");
  add0.x1 = load0.y;
  add0.x2 = load1.y;
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.attr.api.type = af::ApiType::kAPITypeCompute;
  add0.attr.api.unit = af::ComputeUnit::kUnitVector;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z0.id, z1.id};
  *add0.y.repeats = {s0, s1};
  *add0.y.strides = {s1, ONE};

  af::ascir_op::Data x2("x2", graph);
  x2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x2.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load2("load2");
  load2.x = x2.y;
  load2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load2.attr.api.type = af::ApiType::kAPITypeCompute;
  load2.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load2.attr.sched.axis = {z0.id, z1.id};
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.repeats = {s0, s1};
  *load2.y.strides = {s1, ONE};

  af::ascir_op::Add add1("add1");
  add1.x1 = add0.y;
  add1.x2 = load2.y;
  add1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add1.attr.api.type = af::ApiType::kAPITypeCompute;
  add1.attr.api.unit = af::ComputeUnit::kUnitVector;
  add1.attr.sched.axis = {z0.id, z1.id};
  *add1.y.axis = {z0.id, z1.id};
  *add1.y.repeats = {s0, s1};
  *add1.y.strides = {s1, ONE};

  af::ascir_op::Data x3("x3", graph);
  x3.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x3.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load3("load3");
  load3.x = x3.y;
  load3.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load3.attr.api.type = af::ApiType::kAPITypeCompute;
  load3.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load3.attr.sched.axis = {z0.id, z1.id};
  *load3.y.axis = {z0.id, z1.id};
  *load3.y.repeats = {s0, s1};
  *load3.y.strides = {s1, ONE};

  af::ascir_op::Add add2("add2");
  add2.x1 = add1.y;
  add2.x2 = load3.y;
  add2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add2.attr.api.type = af::ApiType::kAPITypeCompute;
  add2.attr.api.unit = af::ComputeUnit::kUnitVector;
  add2.attr.sched.axis = {z0.id, z1.id};
  *add2.y.axis = {z0.id, z1.id};
  *add2.y.repeats = {s0, s1};
  *add2.y.strides = {s1, ONE};

  af::ascir_op::Store store("store");
  store.x = add1.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.type = af::ApiType::kAPITypeCompute;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store.attr.sched.axis = {z0.id, z1.id};
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, ONE};

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);
  // load0 load1 共用, load2 load3 间隔复用, 效果是load2 不复用 load3 复用
  auto load0_result = graph.FindNode(load0.GetName().c_str());
  EXPECT_EQ(load0_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load0_result->outputs[0].attr.mem.reuse_id, 0);
  auto load1_result = graph.FindNode(load1.GetName().c_str());
  EXPECT_EQ(load1_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load1_result->outputs[0].attr.mem.reuse_id, 0);
  auto load2_result = graph.FindNode(load2.GetName().c_str());
  EXPECT_EQ(load2_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(load2_result->outputs[0].attr.mem.reuse_id, 2);
  auto load3_result = graph.FindNode(load3.GetName().c_str());
  EXPECT_EQ(load3_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load3_result->outputs[0].attr.mem.reuse_id, 4);
}

TEST_F(BufQueAllocatorUT, test_broadcast_id_mem_unique) {
  af::AscGraph graph("LoadAbsStore");
  auto ZERO = af::Symbol(0);
  auto ONE = af::Symbol(1);
  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", af::Axis::kAxisTypeTileInner, s1, {}, -1);

  af::ascir_op::Data x0("x", graph);
  x0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load0("load0");
  load0.x = x0.y;
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.attr.api.type = af::ApiType::kAPITypeCompute;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, ONE};
  load0.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Data x1("x1", graph);
  x1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x1.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load1("load1");
  load1.x = x1.y;
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.attr.api.type = af::ApiType::kAPITypeCompute;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {ZERO, ZERO};
  load1.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Broadcast broadcast1("broadcast1");
  broadcast1.x = load1.y;
  broadcast1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  broadcast1.attr.api.type = af::ApiType::kAPITypeCompute;
  broadcast1.attr.sched.axis = {z0.id, z1.id};
  *broadcast1.y.axis = {z0.id, z1.id};
  *broadcast1.y.repeats = {One, s1};
  *broadcast1.y.strides = {ZERO, ONE};
  broadcast1.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Broadcast broadcast2("broadcast2");
  broadcast2.x = broadcast1.y;
  broadcast2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  broadcast2.attr.api.type = af::ApiType::kAPITypeCompute;
  broadcast2.attr.sched.axis = {z0.id, z1.id};
  *broadcast2.y.axis = {z0.id, z1.id};
  *broadcast2.y.repeats = {s0, s1};
  *broadcast2.y.strides = {s1, ONE};
  broadcast2.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Add add0("add0");
  add0.x1 = load0.y;
  add0.x2 = broadcast2.y;
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.attr.api.type = af::ApiType::kAPITypeCompute;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z0.id, z1.id};
  *add0.y.repeats = {s0, s1};
  *add0.y.strides = {s1, ONE};
  add0.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Data x2("x2", graph);
  x2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x2.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load2("load2");
  load2.x = x2.y;
  load2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load2.attr.api.type = af::ApiType::kAPITypeCompute;
  load2.attr.sched.axis = {z0.id, z1.id};
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.repeats = {s0, s1};
  *load2.y.strides = {s1, ONE};
  load2.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Add add1("add1");
  add1.x1 = add0.y;
  add1.x2 = load2.y;
  add1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add1.attr.api.type = af::ApiType::kAPITypeCompute;
  add1.attr.sched.axis = {z0.id, z1.id};
  *add1.y.axis = {z0.id, z1.id};
  *add1.y.repeats = {s0, s1};
  *add1.y.strides = {s1, ONE};
  add1.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Data x3("x3", graph);
  x3.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x3.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load3("load3");
  load3.x = x3.y;
  load3.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load3.attr.api.type = af::ApiType::kAPITypeCompute;
  load3.attr.sched.axis = {z0.id, z1.id};
  *load3.y.axis = {z0.id, z1.id};
  *load3.y.repeats = {s0, s1};
  *load3.y.strides = {s1, ONE};
  load3.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Add add2("add2");
  add2.x1 = add1.y;
  add2.x2 = load3.y;
  add2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add2.attr.api.type = af::ApiType::kAPITypeCompute;
  add2.attr.sched.axis = {z0.id, z1.id};
  *add2.y.axis = {z0.id, z1.id};
  *add2.y.repeats = {s0, s1};
  *add2.y.strides = {s1, ONE};
  add2.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Store store("store");
  store.x = add2.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.type = af::ApiType::kAPITypeCompute;
  store.attr.sched.axis = {z0.id, z1.id};
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, ONE};
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);
  auto load0_result = graph.FindNode(load0.GetName().c_str());
  EXPECT_EQ(load0_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load0_result->outputs[0].attr.mem.reuse_id, 0);
  auto load1_result = graph.FindNode(load1.GetName().c_str());
  EXPECT_EQ(load1_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(load1_result->outputs[0].attr.mem.reuse_id, 1);
  auto load2_result = graph.FindNode(load2.GetName().c_str());
  // Broadcast 输入保留复用他人 buffer 的能力后，load2 共享 load0 的队列（load0 生命周期已结束）
  EXPECT_EQ(load2_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load2_result->outputs[0].attr.mem.reuse_id, 5);
  auto load3_result = graph.FindNode(load3.GetName().c_str());
  // load3 分配到新队列
  EXPECT_EQ(load3_result->outputs[0].attr.que.id, 2);
  EXPECT_EQ(load3_result->outputs[0].attr.mem.reuse_id, 7);
}

TEST_F(BufQueAllocatorUT, test_brc_inline_id_mem_unique) {
  af::AscGraph graph("test_brc_inline_id_mem_unique");
  auto ZERO = af::Symbol(0);
  auto ONE = af::Symbol(1);
  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data x0("x", graph);
  x0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load0("load0");
  load0.x = x0.y;
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.attr.api.type = af::ApiType::kAPITypeCompute;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, ONE};
  load0.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load0.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.type = af::ApiType::kAPITypeCompute;
  abs0.attr.sched.axis = {z0.id, z1.id};
  *abs0.y.axis = {z0.id, z1.id};
  *abs0.y.repeats = {s0, s1};
  *abs0.y.strides = {s1, ONE};
  *abs0.y.vectorized_axis = {z0.id, z1.id};
  abs0.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Data x1("x1", graph);
  x1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x1.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load1("load1");
  load1.x = x1.y;
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.attr.api.type = af::ApiType::kAPITypeCompute;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {One, s1};
  *load1.y.strides = {ZERO, ONE};
  load1.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Abs abs1("abs1");
  abs1.x = load1.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.type = af::ApiType::kAPITypeCompute;
  abs1.attr.sched.axis = {z0.id, z1.id};
  *abs1.y.axis = {z0.id, z1.id};
  *abs1.y.repeats = {One, s1};
  *abs1.y.strides = {ZERO, ONE};
  *abs1.y.vectorized_axis = {z0.id, z1.id};
  abs1.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Add add0("add0");
  add0.x1 = abs0.y;
  add0.x2 = abs1.y;
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.attr.api.type = af::ApiType::kAPITypeCompute;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z0.id, z1.id};
  *add0.y.repeats = {s0, s1};
  *add0.y.strides = {s1, ONE};
  *add0.y.vectorized_axis = {z0.id, z1.id};
  add0.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs3("abs3");
  abs3.x = add0.y;
  abs3.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs3.attr.api.type = af::ApiType::kAPITypeCompute;
  abs3.attr.sched.axis = {z0.id, z1.id};
  *abs3.y.axis = {z0.id, z1.id};
  *abs3.y.repeats = {s0, s1};
  *abs3.y.strides = {s1, ONE};
  abs3.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs4("abs4");
  abs4.x = abs3.y;
  abs4.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs4.attr.api.type = af::ApiType::kAPITypeCompute;
  abs4.attr.sched.axis = {z0.id, z1.id};
  *abs4.y.axis = {z0.id, z1.id};
  *abs4.y.repeats = {s0, s1};
  *abs4.y.strides = {s1, ONE};
  abs4.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Store store("store");
  store.x = abs4.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.type = af::ApiType::kAPITypeCompute;
  store.attr.sched.axis = {z0.id, z1.id};
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, ONE};
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;

  auto abs0_node = graph.FindNode("abs0");  // vec
  abs0_node->outputs[0].attr.vectorized_strides = {s1, ONE};
  auto abs1_node = graph.FindNode("abs1");  // vec
  abs1_node->outputs[0].attr.vectorized_strides = {ZERO, ONE};

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);
  auto abs4_result = graph.FindNode("abs4");  // vecout
  auto add0_result = graph.FindNode("add0");  // vecout
  EXPECT_EQ(add0_result->outputs[0].attr.que.id, abs4_result->outputs[0].attr.que.id);
  EXPECT_EQ(add0_result->outputs[0].attr.mem.reuse_id, 4);
  auto abs3_result = graph.FindNode("abs3");  // vecout
  EXPECT_EQ(abs3_result->outputs[0].attr.que.id, abs4_result->outputs[0].attr.que.id);
  EXPECT_EQ(abs3_result->outputs[0].attr.mem.reuse_id, 5);
}

/**
 *                          store
 *                            |
 *                          abs9
 *                           |
 *                          add2
 *                         /   \
 *                       /      \
 *                     /         \
 *                 abs7(half)   load2
 *                    |
 *                  abs3
 *                   |
 *                  add1
 *                  /  \
 *                /    add0
 *                \     / \
 *                 \  /    \
 *                 abs2   abs5
 *                  |      |
 *                abs1   abs4
 *                 |      |
 *               abs0   load1
 *                |
 *              load0
 */
TEST_F(BufQueAllocatorUT, test_inplace_resue_multi_input_output) {
  af::AscGraph graph("test_inplace_resue_multi_input_output");
  af::ascir_op::Data x0("x0", graph);
  x0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load0("load0");
  load0.x = x0.y;
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Abs abs0("abs0");
  abs0.x = load0.y;
  abs0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs0.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs1("abs1");
  abs1.x = abs0.y;
  abs1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs1.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs2("abs2");
  abs2.x = abs1.y;
  abs2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs2.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Data x1("x1", graph);
  x1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x1.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load1("load1");
  load1.x = x1.y;
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Abs abs4("abs4");
  abs4.x = load1.y;
  abs4.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs4.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs5("abs5");
  abs5.x = abs4.y;
  abs5.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs5.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Add add0("add0");
  add0.x1 = abs2.y;
  add0.x2 = abs5.y;
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Add add1("add1");
  add1.x1 = abs2.y;
  add1.x2 = add0.y;
  add1.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add1.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs3("abs3");
  abs3.x = add1.y;
  abs3.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs3.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs7("abs7");
  abs7.x = abs3.y;
  abs7.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs7.attr.api.unit = af::ComputeUnit::kUnitVector;
  abs7.y.dtype = DataType::DT_FLOAT16;

  af::ascir_op::Data x2("x2", graph);
  x2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x2.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load2("load2");
  load2.x = x2.y;
  load2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load2.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Add add2("add2");
  add2.x1 = abs7.y;
  add2.x2 = load2.y;
  add2.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add2.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Abs abs9("abs9");
  abs9.x = add2.y;
  abs9.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs9.attr.api.unit = af::ComputeUnit::kUnitVector;

  af::ascir_op::Store store("store");
  store.x = abs9.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;
  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);

  auto load_result = graph.FindNode("load0");  // vec in
  EXPECT_EQ(load_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load_result->outputs[0].attr.mem.reuse_id, 0);
  auto load1_result = graph.FindNode("load1");  // vec in
  EXPECT_EQ(load1_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(load1_result->outputs[0].attr.mem.reuse_id, 4);
  auto load2_result = graph.FindNode("load2");  // vec in
  EXPECT_EQ(load2_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load2_result->outputs[0].attr.mem.reuse_id, 11);

  auto abs0_result = graph.FindNode("abs0");  // vec calc
  EXPECT_EQ(abs0_result->outputs[0].attr.buf.id, 1);
  EXPECT_EQ(abs0_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto abs1_result = graph.FindNode("abs1");  // vec calc
  EXPECT_EQ(abs1_result->outputs[0].attr.buf.id, 2);
  EXPECT_EQ(abs1_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto abs2_result = graph.FindNode("abs2");  // vec calc
  EXPECT_EQ(abs2_result->outputs[0].attr.buf.id, 3);
  EXPECT_EQ(abs2_result->outputs[0].attr.mem.reuse_id, af::kIdNone);

  auto abs4_result = graph.FindNode("abs4");  // vec calc
  EXPECT_EQ(abs4_result->outputs[0].attr.buf.id, 4);
  EXPECT_EQ(abs4_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto abs5_result = graph.FindNode("abs5");  // vec calc reuse que
  EXPECT_EQ(abs5_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(abs5_result->outputs[0].attr.mem.reuse_id, 6);

  auto add0_result = graph.FindNode("add0");  // vec calc
  EXPECT_EQ(add0_result->outputs[0].attr.buf.id, 5);
  EXPECT_EQ(add0_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto add1_result = graph.FindNode("add1");  // vec calc
  EXPECT_EQ(add1_result->outputs[0].attr.buf.id, 6);
  EXPECT_EQ(add1_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto abs3_result = graph.FindNode("abs3");  // vec calc
  EXPECT_EQ(abs3_result->outputs[0].attr.buf.id, 7);
  EXPECT_EQ(abs3_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto abs7_result = graph.FindNode("abs7");  // vec calc
  EXPECT_EQ(abs7_result->outputs[0].attr.buf.id, 8);
  EXPECT_EQ(abs7_result->outputs[0].attr.mem.reuse_id, af::kIdNone);
  auto add2_result = graph.FindNode("add2");  // vec calc
  EXPECT_EQ(add2_result->outputs[0].attr.buf.id, 9);
  EXPECT_EQ(add2_result->outputs[0].attr.mem.reuse_id, af::kIdNone);

  auto abs9_result = graph.FindNode("abs9");  // vecout
  EXPECT_EQ(abs9_result->outputs[0].attr.que.id, 2);
  EXPECT_EQ(abs9_result->outputs[0].attr.mem.reuse_id, 13);
}

TEST_F(BufQueAllocatorUT, test_scalar_data_input_allocation) {
  // 测试场景：图中包含 ScalarData 输入节点，验证 IO 分配正确处理
  // 图结构：
  //   data0 -> load0 ----\
  //                       add0 -> store -> output
  //   scalar_data0 ------/
  // 预期：ScalarData 被正确识别为 IO 节点，buffer 分配成功

  auto graph = af::testing::AscGraphBuilder("scalar_data_alloc")
                   .Loops({af::testing::Sym(32), af::testing::Sym(16)})
                   .Data("data0", 0)
                   .Load("load0", "data0")
                   .ScalarData("scalar_data0", 1)
                   .Add("add0", "load0", "scalar_data0")
                   .Store("store", "add0")
                   .Output("out", "store", 0)
                   .Build();

  optimize::AscGraphInfoComplete::CompleteApiInfo(graph);
  ScheduleUtils::TopologicalSorting(graph);

  // 验证 ScalarData 节点存在
  auto scalar_data_node = graph.FindNode("scalar_data0");
  ASSERT_NE(scalar_data_node, nullptr);
  EXPECT_EQ(std::string(scalar_data_node->GetTypePtr()), "ScalarData");

  // 验证 buffer 分配成功
  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  EXPECT_EQ(BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums), af::SUCCESS);

  // 验证 load 节点的 buffer 分配正常（不受 ScalarData 影响）
  auto load_result = graph.FindNode("load0");
  ASSERT_NE(load_result, nullptr);
  EXPECT_EQ(load_result->outputs[0].attr.que.id, 0);
}

TEST_F(BufQueAllocatorUT, TestTensorInfoToStr) {
  TensorInfo info;
  info.group_id = 2;
  info.life_start = 10;
  info.life_end = 20;
  info.mem_position = af::Position::kPositionVecIn;
  info.loop_axes = {1, 2};
  std::string res = info.ToString();
  ASSERT_FALSE(res.empty());
}

static af::AscGraph MakeSiblingConsumerReuseGraph(bool outer_consumer, bool index_consumed) {
  af::AscGraph graph("multi_output_queue_reuse");
  af::ascir_op::Data data("data", graph);
  data.attr.api.type = af::ApiType::kAPITypeBuffer;
  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.type = af::ApiType::kAPITypeCompute;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load.attr.sched.loop_axis = 1;
  load.y.mem->position = af::Position::kPositionVecIn;
  af::ascir_op::Cast input_cast("input_cast");
  input_cast.x = load.y;
  input_cast.attr.api.type = af::ApiType::kAPITypeCompute;
  input_cast.attr.sched.loop_axis = 1;
  input_cast.y.mem->position = af::Position::kPositionVecCalc;
  af::ascir_op::ArgminWithValue reduce("reduce");
  reduce.x = input_cast.y;
  reduce.attr.api.type = af::ApiType::kAPITypeCompute;
  reduce.attr.api.compute_type = af::ComputeType::kComputeReduce;
  reduce.attr.api.unit = af::ComputeUnit::kUnitVector;
  reduce.attr.sched.loop_axis = 1;
  reduce.value.mem->position = af::Position::kPositionVecCalc;
  reduce.index.mem->position = af::Position::kPositionVecCalc;
  af::ascir_op::Cast value_consumer("value_consumer");
  value_consumer.x = reduce.value;
  value_consumer.attr.api.type = af::ApiType::kAPITypeCompute;
  value_consumer.y.mem->position = af::Position::kPositionVecCalc;
  value_consumer.attr.sched.loop_axis = outer_consumer ? 2 : 1;
  if (index_consumed) {
    af::ascir_op::Cast index_consumer("index_consumer");
    index_consumer.x = reduce.index;
    index_consumer.attr.api.type = af::ApiType::kAPITypeCompute;
    index_consumer.y.mem->position = af::Position::kPositionVecCalc;
    index_consumer.attr.sched.loop_axis = 1;
  }
  return graph;
}

TEST_F(BufQueAllocatorUT, MultiOutputQueueReuseAccountsForSiblingConsumerLoops) {
  // Both outputs are allocated together by codegen. Even an unused index must
  // not alias the input queue when the value is consumed outside the R loop.
  for (const bool outer_consumer : {false, true}) {
    for (const bool index_consumed : {false, true}) {
      SCOPED_TRACE(outer_consumer);
      SCOPED_TRACE(index_consumed);
      af::AscGraph graph = MakeSiblingConsumerReuseGraph(outer_consumer, index_consumed);
      ASSERT_EQ(ScheduleUtils::TopologicalSorting(graph), af::SUCCESS);
      TensorInfoMap tensor_infos;
      BufQueAllocator allocator;
      ASSERT_EQ(allocator.InitTensorInfo(graph, tensor_infos, true), af::SUCCESS);
      const auto reduce_node = graph.FindNode("reduce");
      ASSERT_NE(reduce_node, nullptr);
      const auto &value_info = tensor_infos.at(&reduce_node->outputs[0].attr);
      const auto &index_info = tensor_infos.at(&reduce_node->outputs[1].attr);
      const std::set<int64_t> expected = outer_consumer ? std::set<int64_t>{1, 2} : std::set<int64_t>{1};
      EXPECT_EQ(value_info.loop_axes, expected);
      EXPECT_EQ(index_info.loop_axes, expected);
      allocator.AllocateReuseId(graph, tensor_infos);
      allocator.InitGroupId(graph, tensor_infos);
      TmpBuffInfoMap tmp_buffer_infos;
      MemReuseManager manager(tensor_infos, tmp_buffer_infos);
      manager.AllocMemBlocks();
      if (outer_consumer) {
        EXPECT_EQ(reduce_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeBuffer);
        EXPECT_EQ(reduce_node->outputs[1].attr.mem.alloc_type, af::AllocType::kAllocTypeBuffer);
      } else {
        // Same-loop reuse remains legal.
        EXPECT_TRUE(reduce_node->outputs[0].attr.mem.alloc_type == af::AllocType::kAllocTypeQueue ||
                    reduce_node->outputs[1].attr.mem.alloc_type == af::AllocType::kAllocTypeQueue);
      }
    }
  }
}

TEST_F(BufQueAllocatorUT, tmp_buffer_allocation_follows_lifetime_instead_of_pointer_order) {
  std::array<af::TmpBuffer, 2> tmp_buffers;
  TmpBuffInfoMap tmp_buffer_infos;
  tmp_buffer_infos[&tmp_buffers[0]].life_start = 2;
  tmp_buffer_infos[&tmp_buffers[0]].life_end = std::numeric_limits<int64_t>::max();
  tmp_buffer_infos[&tmp_buffers[1]].life_start = 1;
  tmp_buffer_infos[&tmp_buffers[1]].life_end = std::numeric_limits<int64_t>::max();
  TensorInfoMap tensor_infos;

  MemReuseManager manager(tensor_infos, tmp_buffer_infos);
  manager.AllocMemBlocks();

  EXPECT_EQ(tmp_buffers[1].id, 0);
  EXPECT_EQ(tmp_buffers[0].id, 1);
}

TEST_F(BufQueAllocatorUT, test_tmp_buff_reuse) {
  af::AscGraph graph("LoadAbsStore");
  auto ONE = af::Symbol(1);
  const af::Expression s0 = graph.CreateSizeVar("s0");
  const af::Expression s1 = graph.CreateSizeVar("s1");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);

  af::ascir_op::Data x0("x", graph);
  x0.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x0.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load0("load0");
  load0.x = x0.y;
  load0.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load0.attr.api.type = af::ApiType::kAPITypeCompute;
  load0.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load0.attr.sched.axis = {z0.id, z1.id};
  *load0.y.axis = {z0.id, z1.id};
  *load0.y.repeats = {s0, s1};
  *load0.y.strides = {s1, ONE};

  af::ascir_op::Data x1("x1", graph);
  x1.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x1.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load1("load1");
  load1.x = x1.y;
  load1.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load1.attr.api.type = af::ApiType::kAPITypeCompute;
  load1.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load1.attr.sched.axis = {z0.id, z1.id};
  *load1.y.axis = {z0.id, z1.id};
  *load1.y.repeats = {s0, s1};
  *load1.y.strides = {s1, ONE};

  af::ascir_op::Data x2("x2", graph);
  x2.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x2.attr.api.type = af::ApiType::kAPITypeBuffer;

  af::ascir_op::Load load2("load2");
  load2.x = x2.y;
  load2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load2.attr.api.type = af::ApiType::kAPITypeCompute;
  load2.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load2.attr.sched.axis = {z0.id, z1.id};
  *load2.y.axis = {z0.id, z1.id};
  *load2.y.repeats = {s0, s1};
  *load2.y.strides = {s1, ONE};

  af::ascir_op::Pow pow0("pow0");
  pow0.x1 = load0.y;
  pow0.x2 = load1.y;
  pow0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  pow0.attr.api.type = af::ApiType::kAPITypeCompute;
  pow0.attr.api.unit = af::ComputeUnit::kUnitVector;
  pow0.attr.sched.axis = {z0.id, z1.id};
  *pow0.y.axis = {z0.id, z1.id};
  *pow0.y.repeats = {s0, s1};
  *pow0.y.strides = {s1, ONE};

  af::ascir_op::Abs abs("abs");
  abs.x = load2.y;
  abs.attr.api.compute_type = af::ComputeType::kComputeElewise;
  abs.attr.api.type = af::ApiType::kAPITypeCompute;
  abs.attr.api.unit = af::ComputeUnit::kUnitVector;
  abs.attr.sched.axis = {z0.id, z1.id};
  *abs.y.axis = {z0.id, z1.id};
  *abs.y.repeats = {s0, s1};
  *abs.y.strides = {s1, ONE};

  af::ascir_op::Add add0("add0");
  add0.x1 = pow0.y;
  add0.x2 = abs.y;
  add0.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add0.attr.api.type = af::ApiType::kAPITypeCompute;
  add0.attr.api.unit = af::ComputeUnit::kUnitVector;
  add0.attr.sched.axis = {z0.id, z1.id};
  *add0.y.axis = {z0.id, z1.id};
  *add0.y.repeats = {s0, s1};
  *add0.y.strides = {s1, ONE};

  af::ascir_op::Sigmoid Sigmoid("Sigmoid");
  Sigmoid.x = add0.y;
  Sigmoid.attr.api.compute_type = af::ComputeType::kComputeElewise;
  Sigmoid.attr.api.type = af::ApiType::kAPITypeCompute;
  Sigmoid.attr.api.unit = af::ComputeUnit::kUnitVector;
  Sigmoid.attr.sched.axis = {z0.id, z1.id};
  *Sigmoid.y.axis = {z0.id, z1.id};
  *Sigmoid.y.repeats = {s0, s1};
  *Sigmoid.y.strides = {s1, ONE};

  af::ascir_op::Store store("store");
  store.x = Sigmoid.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.type = af::ApiType::kAPITypeCompute;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store.attr.sched.axis = {z0.id, z1.id};
  *store.y.axis = {z0.id, z1.id};
  *store.y.repeats = {s0, s1};
  *store.y.strides = {s1, ONE};

  af::ascir_op::Output y("y");
  y.x = store.y;
  y.attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y.attr.api.type = af::ApiType::kAPITypeBuffer;

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums);
  auto load0_result = graph.FindNode(load0.GetName().c_str());
  EXPECT_EQ(load0_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load0_result->outputs[0].attr.buf.id, -1);
  EXPECT_EQ(load0_result->outputs[0].attr.mem.reuse_id, 0);
  auto load1_result = graph.FindNode(load1.GetName().c_str());
  EXPECT_EQ(load1_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(load1_result->outputs[0].attr.buf.id, -1);
  EXPECT_EQ(load1_result->outputs[0].attr.mem.reuse_id, 0);
  auto load2_result = graph.FindNode(load2.GetName().c_str());
  EXPECT_EQ(load2_result->outputs[0].attr.que.id, 1);
  EXPECT_EQ(load2_result->outputs[0].attr.buf.id, -1);
  EXPECT_EQ(load2_result->outputs[0].attr.mem.reuse_id, 1);
  auto pow0_result = graph.FindNode(pow0.GetName().c_str());
  EXPECT_EQ(pow0_result->attr.tmp_buffers[0].id, 0);
  EXPECT_EQ(pow0_result->outputs[0].attr.que.id, -1);
  EXPECT_EQ(pow0_result->outputs[0].attr.buf.id, 1);
  EXPECT_EQ(pow0_result->outputs[0].attr.mem.reuse_id, -1);
  auto abs_result = graph.FindNode(abs.GetName().c_str());
  EXPECT_EQ(abs_result->outputs[0].attr.que.id, 0);
  EXPECT_EQ(abs_result->outputs[0].attr.buf.id, -1);
  EXPECT_EQ(abs_result->outputs[0].attr.mem.reuse_id, 3);
  auto add0_result = graph.FindNode(add0.GetName().c_str());
  EXPECT_EQ(add0_result->outputs[0].attr.que.id, -1);
  EXPECT_EQ(add0_result->outputs[0].attr.buf.id, 1);
  EXPECT_EQ(add0_result->outputs[0].attr.mem.reuse_id, -1);
  auto Sigmoid_result = graph.FindNode(Sigmoid.GetName().c_str());
  EXPECT_EQ(Sigmoid_result->attr.tmp_buffers[0].id, 0);
  EXPECT_EQ(Sigmoid_result->outputs[0].attr.que.id, 2);
  EXPECT_EQ(Sigmoid_result->outputs[0].attr.buf.id, -1);
  EXPECT_EQ(Sigmoid_result->outputs[0].attr.mem.reuse_id, 5);
}

namespace {
// 构造 brc 缓存 Load 图：data -> load -> consumer -> store -> output，
// 并模拟 BufQueAlloc 完成后的 mem/que 属性状态
af::AscGraph MakeBrcCacheLoadGraph(const std::string &name, bool store_consumer, bool is_cache, int64_t buf_num,
                                   bool use_tile_split_axis) {
  af::AscGraph graph(name.c_str());
  const auto s0 = graph.CreateSizeVar("s0");
  const auto z0 = graph.CreateAxis("z0", s0);
  // 模拟调度后形态：外层轴经BlockSplit产生BlockOuter/BlockInner，外提标记取BlockOuter轴
  const auto block_split_pair = graph.BlockSplit(z0.id);
  const auto z0_block_outer = std::get<0>(block_split_pair);

  af::ascir_op::Data data("data", graph);
  data.y.dtype = ge::DT_FLOAT16;
  *data.y.axis = {z0.id};
  *data.y.repeats = {s0};
  *data.y.strides = {af::ops::One};

  af::ascir_op::Load load("load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load.attr.sched.exec_condition =
      is_cache ? af::ExecuteCondition::kCacheBlockSplitOriginBroadcastAxis : af::ExecuteCondition::kNoCache;
  load.y.dtype = ge::DT_FLOAT16;
  if (use_tile_split_axis) {
    const auto split_pair = graph.TileSplit(z0.id);
    const auto z0t = std::get<1>(split_pair);
    *load.y.axis = {z0t->id};
    *load.y.repeats = {s0};
    *load.y.strides = {af::ops::One};
  } else {
    *load.y.axis = {z0.id};
    // 多元素（>1）行数据：单元素load不再外提（CanHoist元素个数>1条件）
    *load.y.repeats = {s0};
    *load.y.strides = {af::sym::kSymbolZero};
  }
  load.attr.sched.axis = {z0_block_outer->id, z0.id};
  load.y.mem->tensor_id = 1;
  load.y.mem->alloc_type = af::AllocType::kAllocTypeQueue;
  load.y.mem->hardware = af::MemHardware::kMemHardwareUB;
  load.y.mem->position = af::Position::kPositionVecIn;
  load.y.mem->reuse_id = 0;
  load.y.buf->id = af::kIdNone;
  load.y.que->id = 0;
  load.y.que->depth = 2;
  load.y.que->buf_num = buf_num;

  af::ascir_op::Cast cast("cast");
  af::ascir_op::Store store("store");
  if (store_consumer) {
    store.x = load.y;
  } else {
    cast.x = load.y;
    cast.y.dtype = ge::DT_FLOAT;
    *cast.y.axis = *load.y.axis;
    *cast.y.repeats = *load.y.repeats;
    *cast.y.strides = *load.y.strides;
    store.x = cast.y;
  }
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  store.y.dtype = ge::DT_FLOAT16;
  *store.y.axis = {z0.id};
  *store.y.repeats = {af::ops::One};
  *store.y.strides = {af::sym::kSymbolZero};

  af::ascir_op::Output output("output");
  output.x = store.y;
  output.ir_attr.SetIndex(0);
  return graph;
}
}  // namespace

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_ConvertsCacheLoadWithoutStoreConsumer) {
  auto graph = MakeBrcCacheLoadGraph("brc_load_convert", false, true, 1, false);
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(load_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeBuffer);
  EXPECT_EQ(load_node->outputs[0].attr.mem.position, af::Position::kPositionVecCalc);
  EXPECT_EQ(load_node->outputs[0].attr.mem.reuse_id, af::kIdNone);
  EXPECT_EQ(load_node->outputs[0].attr.buf.id, 0);
  EXPECT_EQ(load_node->outputs[0].attr.que.id, af::kIdNone);
  EXPECT_EQ(load_node->outputs[0].attr.que.buf_num, af::kIdNone);
  // 外提标记：loop_axis 被置为该节点最外层 BlockOuter 轴（z0B）
  const auto z0_block_outer = graph.FindAxis(load_node->attr.sched.loop_axis);
  ASSERT_NE(z0_block_outer, nullptr);
  EXPECT_EQ(z0_block_outer->type, af::Axis::kAxisTypeBlockOuter);
  EXPECT_EQ(load_node->attr.sched.exec_condition, af::ExecuteCondition::kNoCache);
}

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_AssignsIncrementalBufId) {
  auto graph = MakeBrcCacheLoadGraph("brc_load_convert_multi", false, true, 1, false);
  const auto z0_id = graph.GetAllAxis()[0]->id;
  int64_t z0_block_outer_id = af::kIdNone;
  for (const auto &axis : graph.GetAllAxis()) {
    if (axis->type == af::Axis::kAxisTypeBlockOuter) {
      z0_block_outer_id = axis->id;
      break;
    }
  }
  af::ascir_op::Data data2("data2", graph);
  data2.y.dtype = ge::DT_FLOAT16;
  af::ascir_op::Load load2("load2");
  load2.x = data2.y;
  load2.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load2.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load2.attr.sched.exec_condition = af::ExecuteCondition::kCacheBlockSplitOriginBroadcastAxis;
  load2.attr.sched.axis = {z0_block_outer_id, z0_id};
  load2.y.dtype = ge::DT_FLOAT16;
  *load2.y.axis = {z0_id};
  // 多元素（>1）行数据：单元素load不再外提（CanHoist元素个数>1条件）
  *load2.y.repeats = {af::Symbol(4)};
  *load2.y.strides = {af::sym::kSymbolZero};
  load2.y.mem->tensor_id = 101;
  load2.y.mem->alloc_type = af::AllocType::kAllocTypeQueue;
  load2.y.mem->position = af::Position::kPositionVecIn;
  load2.y.mem->reuse_id = 1;
  load2.y.buf->id = af::kIdNone;
  load2.y.que->id = 1;
  load2.y.que->depth = 2;
  load2.y.que->buf_num = 1;
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  EXPECT_EQ(graph.FindNode("load")->outputs[0].attr.buf.id, 0);
  EXPECT_EQ(graph.FindNode("load2")->outputs[0].attr.buf.id, 1);
}

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsStoreConsumer) {
  auto graph = MakeBrcCacheLoadGraph("brc_load_store", true, true, 1, false);
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(load_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
  EXPECT_EQ(load_node->outputs[0].attr.buf.id, af::kIdNone);
  EXPECT_EQ(load_node->outputs[0].attr.que.id, 0);
}

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsNonCacheLoad) {
  auto graph = MakeBrcCacheLoadGraph("brc_load_non_cache", false, false, 1, false);
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(load_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
}

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsLoopVaryingAddress) {
  auto graph = MakeBrcCacheLoadGraph("brc_load_loop_vary", false, true, 1, true);
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(load_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
}

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsNonVectorizedLoopVaryingAxis) {
  // 线上问题回归：非向量化Original轴（z0）stride非0（如z0*8），其变量仅在循环体内计算，
  // 外提点（kernel入口）不可见，即使轴类型为ORIGINAL也必须拒绝转换。
  auto graph = MakeBrcCacheLoadGraph("brc_load_orig_axis", false, true, 1, false);
  graph.FindNode("load")->outputs[0].attr.strides = {af::Symbol(8)};
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(load_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
  EXPECT_EQ(load_node->outputs[0].attr.que.id, 0);
}

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsGraphContainingIndirectLoad) {
  // 图级门控：图中包含 IndirectLoad 节点（GM地址数据相关）时，整图不做外提。
  auto graph = MakeBrcCacheLoadGraph("brc_graph_indirect_load", false, true, 1, false);
  af::ascir_op::Data data2("data2", graph);
  data2.y.dtype = ge::DT_FLOAT16;
  af::ascir_op::IndirectLoad indirect_load("indirect_load");
  indirect_load.x1 = data2.y;
  indirect_load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  indirect_load.attr.api.unit = af::ComputeUnit::kUnitVector;
  indirect_load.y.dtype = ge::DT_FLOAT16;
  *indirect_load.y.axis = {graph.GetAllAxis()[0]->id};
  *indirect_load.y.repeats = {af::ops::One};
  *indirect_load.y.strides = {af::sym::kSymbolZero};
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(load_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
}

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsGraphContainingCubeNode) {
  // 图级门控：图中包含 kComputeCube 节点（CV/Cube 管线）时，整图不做外提。
  auto graph = MakeBrcCacheLoadGraph("brc_graph_cube_node", false, true, 1, false);
  af::ascir_op::MatMul matmul("matmul");
  matmul.attr.api.compute_type = af::ComputeType::kComputeCube;
  matmul.attr.api.unit = af::ComputeUnit::kUnitCube;
  ASSERT_NE(graph.AddNode(matmul), nullptr);
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(load_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
}

TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsMultiBufferQue) {
  auto graph = MakeBrcCacheLoadGraph("brc_load_db", false, true, 2, false);
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  const auto load_node = graph.FindNode("load");
  ASSERT_NE(load_node, nullptr);
  EXPECT_EQ(load_node->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
}

// 在图中追加一个与load同que的Queue类型tensor（模拟que的复用/共用成员）
static void AppendQueMemberLoad(af::AscGraph &graph, const std::string &name, int64_t tensor_id, int64_t reuse_id) {
  const auto z0_id = graph.GetAllAxis()[0]->id;
  af::ascir_op::Data data(("data_" + name).c_str(), graph);
  data.y.dtype = ge::DT_FLOAT16;
  af::ascir_op::Load load(name.c_str());
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load.y.dtype = ge::DT_FLOAT16;
  *load.y.axis = {z0_id};
  *load.y.repeats = {af::ops::One};
  *load.y.strides = {af::sym::kSymbolZero};
  load.y.mem->tensor_id = tensor_id;
  load.y.mem->alloc_type = af::AllocType::kAllocTypeQueue;
  load.y.mem->position = af::Position::kPositionVecIn;
  load.y.mem->reuse_id = reuse_id;
  load.y.buf->id = af::kIdNone;
  load.y.que->id = 0;
  load.y.que->depth = 2;
  load.y.que->buf_num = 1;
}

// 条件5：que被其它tensor共用（同que同reuse_id）时不转换
TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsSharedQue) {
  auto graph = MakeBrcCacheLoadGraph("brc_load_shared_que", false, true, 1, false);
  AppendQueMemberLoad(graph, "load_share", 101, 0);
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  EXPECT_EQ(graph.FindNode("load")->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
  EXPECT_EQ(graph.FindNode("load_share")->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
}

// 条件5：que被其它tensor复用（同que异reuse_id）时不转换
TEST_F(BufQueAllocatorUT, HoistInvariantLoads_SkipsReusedQue) {
  auto graph = MakeBrcCacheLoadGraph("brc_load_reused_que", false, true, 1, false);
  AppendQueMemberLoad(graph, "load_reuse", 101, 1);
  ASSERT_EQ(BufQueAllocator().HoistInvariantLoads(graph), af::SUCCESS);
  EXPECT_EQ(graph.FindNode("load")->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
  EXPECT_EQ(graph.FindNode("load_reuse")->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeQueue);
}

// ===== workspace 的 GM 身份 =====
static af::AscGraph MakeWorkspaceWriterGraph(const std::string &graph_name, const std::string &ws_name) {
  af::AscGraph graph(graph_name.c_str());
  const af::Expression s0 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Data data("data0", graph);
  data.ir_attr.SetIndex(0);
  data.y.dtype = ge::DT_FLOAT;

  af::ascir_op::Load load("w_load");
  load.x = data.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load.y.dtype = ge::DT_FLOAT;
  *load.y.axis = {z0.id};
  *load.y.repeats = {s0};
  *load.y.strides = {af::ops::One};

  af::ascir_op::Store store("w_store");
  store.x = load.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {af::ops::One};

  af::ascir_op::Workspace workspace(ws_name.c_str());
  workspace.x = store.y;
  workspace.y.dtype = ge::DT_FLOAT;
  (void)graph.AddNode(workspace);
  return graph;
}

static af::AscGraph MakeWorkspaceReaderGraph(const std::string &graph_name, const std::string &ws_name) {
  af::AscGraph graph(graph_name.c_str());
  const af::Expression s0 = graph.CreateSizeVar(16);
  auto z0 = graph.CreateAxis("z0", s0);

  af::ascir_op::Workspace workspace(ws_name.c_str());
  workspace.y.dtype = ge::DT_FLOAT;
  (void)graph.AddNode(workspace);

  af::ascir_op::Load load("r_load");
  load.x = workspace.y;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  load.y.dtype = ge::DT_FLOAT;
  *load.y.axis = {z0.id};
  *load.y.repeats = {s0};
  *load.y.strides = {af::ops::One};

  af::ascir_op::Store store("r_store");
  store.x = load.y;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  store.y.dtype = ge::DT_FLOAT;
  *store.y.axis = {z0.id};
  *store.y.repeats = {s0};
  *store.y.strides = {af::ops::One};

  af::ascir_op::Output output("output0");
  output.x = store.y;
  output.ir_attr.SetIndex(0);
  return graph;
}

static int64_t WorkspaceTensorId(const af::AscGraph &graph, const std::string &name) {
  const auto node = graph.FindNode(name.c_str());
  if (node == nullptr) {
    return af::kIdNone;
  }
  return node->outputs[0].attr.mem.tensor_id;
}

// workspace 的 GM 身份就是节点名: 跨 impl_graph 同名即同一块, 拿到同一个 tensor_id;
// 改个名字就是另一块 GM(tiling 按 tensor_id 给每个 id 一段互不相交的偏移)。
// 多引用切分复制 workspace 时必须沿用源名字, 否则读者读到的是谁也没写过的那一段。
TEST_F(BufQueAllocatorUT, WorkspaceIdentityIsNodeName) {
  auto same_name = MakeFusedScheduledResultWithGraphs(
      {MakeWorkspaceWriterGraph("ws_writer", "max_Workspace"), MakeWorkspaceReaderGraph("ws_reader", "max_Workspace")});
  BufQueAllocator same_name_allocator;
  ASSERT_EQ(same_name_allocator.AllocateForIoNodes(same_name), ge::GRAPH_SUCCESS);
  const auto &same_name_graphs = same_name.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs;
  const int64_t writer_id = WorkspaceTensorId(same_name_graphs[0], "max_Workspace");
  EXPECT_NE(writer_id, af::kIdNone);
  EXPECT_EQ(WorkspaceTensorId(same_name_graphs[1], "max_Workspace"), writer_id);

  auto renamed = MakeFusedScheduledResultWithGraphs({MakeWorkspaceWriterGraph("ws_writer2", "max_Workspace"),
                                                     MakeWorkspaceReaderGraph("ws_reader2", "copy_of_max_Workspace")});
  BufQueAllocator renamed_allocator;
  ASSERT_EQ(renamed_allocator.AllocateForIoNodes(renamed), ge::GRAPH_SUCCESS);
  const auto &renamed_graphs = renamed.node_idx_to_scheduled_results[0][0].schedule_groups[0].impl_graphs;
  EXPECT_NE(WorkspaceTensorId(renamed_graphs[1], "copy_of_max_Workspace"),
            WorkspaceTensorId(renamed_graphs[0], "max_Workspace"));
}

// ---- seq-V1 融合组成员生命周期锚定（动态 shape 8 路 gather 精度 Fail 回归）----
// 形态：gather0(primary) / gather1 → add0；add0 + gather2(成员，拓扑序在 add0 之后) → add1 → 尾轴
// Sum → Store，三路 IL 输出均为 VecCalc TBuf。gather2 若按自身 op id 起算，区间 [gather2, add1] 与
// primary 的 [gather0, add0] 不相交，会被判可复用 primary 的 UB block；而融合发射下 gather2 的值
// 实际由 primary 的单次 IndirectLoadSimtFused 调用在 gather0 位置写入，复用即 val 相互覆盖。
struct FusedMemberGraphDims {
  std::vector<af::AxisId> axes;
  std::vector<af::Expression> out;
  std::vector<af::Expression> out_strides;
  std::vector<af::Expression> table_repeats;
  std::vector<af::Expression> table_strides;
  af::Expression table_cols;
};

// 共享 index 表：Data(4) → Load(MTE2, VecIn)，视图同输出 [rows, cols]
static void AppendIndexLoad(af::AscGraph &graph, const FusedMemberGraphDims &d) {
  af::ascir_op::Data indices("indices", graph);
  indices.ir_attr.SetIndex(4);
  indices.attr.api.type = af::ApiType::kAPITypeBuffer;
  indices.y.dtype = ge::DT_INT32;
  *indices.y.axis = d.axes;
  *indices.y.repeats = d.out;
  *indices.y.strides = d.out_strides;
  af::ascir_op::Load index_load("index_load");
  graph.AddNode(index_load);
  index_load.x = indices.y;
  index_load.y.dtype = ge::DT_INT32;
  index_load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  index_load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *index_load.y.axis = d.axes;
  *index_load.y.repeats = d.out;
  *index_load.y.strides = d.out_strides;
}

// 值表：Data(data_index) → Load(MTE2, VecIn)，视图 [rows, table_cols]
static void AppendTableLoad(af::AscGraph &graph, const std::string &name, int64_t data_index, ge::DataType dtype,
                            const FusedMemberGraphDims &d) {
  af::ascir_op::Data data(("data_" + name).c_str(), graph);
  data.ir_attr.SetIndex(data_index);
  data.attr.api.type = af::ApiType::kAPITypeBuffer;
  data.y.dtype = dtype;
  *data.y.axis = d.axes;
  *data.y.repeats = d.table_repeats;
  *data.y.strides = d.table_strides;
  af::ascir_op::Load load(("load_" + name).c_str());
  graph.AddNode(load);
  load.x = data.y;
  load.y.dtype = dtype;
  load.attr.api.compute_type = af::ComputeType::kComputeLoad;
  load.attr.api.unit = af::ComputeUnit::kUnitMTE2;
  *load.y.axis = d.axes;
  *load.y.repeats = d.table_repeats;
  *load.y.strides = d.table_strides;
}

// 一路共 index gather：值表 Load → IndirectLoad(Vector, VecCalc)；按节点名重建 Operator 句柄连线
// （LinkByIrIndex 即时建边，局部 Operator 可析构）
static void AppendSharedIndexGather(af::AscGraph &graph, const std::string &name, int64_t data_index,
                                    const af::AscOpOutput &index, const FusedMemberGraphDims &d) {
  AppendTableLoad(graph, name, data_index, ge::DT_FLOAT16, d);
  af::Operator table_op = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(("load_" + name).c_str()));
  af::ascir_op::IndirectLoad gather(name.c_str());
  const auto gather_node = graph.AddNode(gather);
  // UT 平台为 v1 注册表，无 IndirectLoad codegen impl（生产 v2 平台由 V2 注册表提供）；标
  // skips_api_emit 角色使 GetAndSetNodeTempBuffer 跳过 impl 查询，不影响分配器的类型/单元判定。
  ASSERT_NE(gather_node, nullptr);
  ASSERT_EQ(ascgen_utils::indirect_load::SetTemplateRole(gather_node,
                                                         ascgen_utils::indirect_load::TemplateRole::kSimtFanoutBranch),
            af::SUCCESS);
  gather.x1 = af::AscOpOutput(&table_op, 0U);
  gather.x2 = index;
  gather.ir_attr.SetAxis(1);
  gather.ir_attr.SetNeed_check_bound(true);
  gather.ir_attr.SetMax(d.table_cols);
  gather.y.dtype = ge::DT_FLOAT16;
  gather.attr.api.compute_type = af::ComputeType::kComputeElewise;
  gather.attr.api.unit = af::ComputeUnit::kUnitVector;
  *gather.y.axis = d.axes;
  *gather.y.repeats = d.out;
  *gather.y.strides = d.out_strides;
}

// Vector 单元的 Add，输入按图中已有节点名解析
static void AppendVectorAdd(af::AscGraph &graph, const std::string &name, const std::string &lhs,
                            const std::string &rhs, const FusedMemberGraphDims &d) {
  af::Operator lhs_op = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(lhs.c_str()));
  af::Operator rhs_op = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(rhs.c_str()));
  af::ascir_op::Add add(name.c_str());
  graph.AddNode(add);
  add.x1 = af::AscOpOutput(&lhs_op, 0U);
  add.x2 = af::AscOpOutput(&rhs_op, 0U);
  add.y.dtype = ge::DT_FLOAT16;
  add.attr.api.compute_type = af::ComputeType::kComputeElewise;
  add.attr.api.unit = af::ComputeUnit::kUnitVector;
  *add.y.axis = d.axes;
  *add.y.repeats = d.out;
  *add.y.strides = d.out_strides;
}

static af::AscGraph MakeFusedMemberAfterConsumerGraph() {
  af::AscGraph graph("fused_member_after_consumer");
  const af::Expression rows = graph.CreateSizeVar(8L);
  const af::Expression cols = graph.CreateSizeVar(16L);
  FusedMemberGraphDims d;
  d.axes = {graph.CreateAxis("z0", rows).id, graph.CreateAxis("z1", cols).id};
  d.out = {rows, cols};
  d.out_strides = {cols, af::ops::One};
  d.table_cols = graph.CreateSizeVar(64L);
  d.table_repeats = {rows, d.table_cols};
  d.table_strides = {d.table_cols, af::ops::One};

  AppendIndexLoad(graph, d);
  af::Operator index_op = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode("index_load"));
  AppendSharedIndexGather(graph, "gather0", 0L, af::AscOpOutput(&index_op, 0U), d);
  AppendSharedIndexGather(graph, "gather1", 1L, af::AscOpOutput(&index_op, 0U), d);
  AppendVectorAdd(graph, "add0", "gather0", "gather1", d);
  // 末路成员：建图序在消费前两路的 add0 之后（对应线上 add 树被 VF 分区切分后的 op-id 关系）
  AppendSharedIndexGather(graph, "gather2", 2L, af::AscOpOutput(&index_op, 0U), d);
  AppendVectorAdd(graph, "add1", "add0", "gather2", d);

  // 尾轴 Sum：对齐真实 post-Reduce 形态（gather → add → sum）。若 add1 直连 Store，Add 的 inplace 链会把
  // IL/add 的 VecCalc 张量并进 copy-out 队列块（alloc_type 变 Queue、无独立 buf.id），与产品形态不符。
  af::Operator add1_op = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode("add1"));
  af::ascir_op::Sum sum("sum");
  graph.AddNode(sum);
  sum.x = af::AscOpOutput(&add1_op, 0U);
  sum.y.dtype = ge::DT_FLOAT16;
  sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
  sum.attr.api.unit = af::ComputeUnit::kUnitVector;
  *sum.y.axis = {d.axes[0]};
  *sum.y.repeats = {d.out[0]};
  *sum.y.strides = {af::ops::One};

  af::Operator sum_op = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode("sum"));
  af::ascir_op::Store store("store");
  graph.AddNode(store);
  store.x = af::AscOpOutput(&sum_op, 0U);
  store.y.dtype = ge::DT_FLOAT16;
  store.attr.api.compute_type = af::ComputeType::kComputeStore;
  store.attr.api.unit = af::ComputeUnit::kUnitMTE3;
  *store.y.axis = {d.axes[0]};
  *store.y.repeats = {d.out[0]};
  *store.y.strides = {af::ops::One};

  af::ascir_op::Output output("output");
  graph.AddNode(output);
  output.ir_attr.SetIndex(0);
  output.attr.api.type = af::ApiType::kAPITypeBuffer;
  output.x = store.y;
  return graph;
}

// 诊断辅助：把张量的分配属性拼进断言消息（CI 只回传失败块，便于远程定位）
static std::string TensorAllocDiag(const af::AscNodePtr &node) {
  const auto &mem = node->outputs[0].attr.mem;
  std::ostringstream oss;
  oss << " [node=" << node->GetName() << " type=" << node->GetType() << " id=" << node->GetOpDescBarePtr()->GetId()
      << " alloc_type=" << static_cast<int32_t>(mem.alloc_type) << " position=" << static_cast<int32_t>(mem.position)
      << " reuse_id=" << mem.reuse_id << " buf.id=" << node->outputs[0].attr.buf.id
      << " que.id=" << node->outputs[0].attr.que.id << " api.type=" << static_cast<int32_t>(node->attr.api.type)
      << " is_buffer=" << ScheduleUtils::IsBuffer(node) << " out_users=" << node->GetOutDataNodesSize() << "]";
  return oss.str();
}

// 张量实际占用的存储块 (是否队列, id)：队列型取 que.id（含 VecCalc 张量复用已死队列的情况），其余取
// buf.id；两类 id 由各自计数器分配，必须带类型比较
static std::pair<bool, int64_t> TensorStorageKey(const af::AscTensorAttr &attr) {
  const bool is_queue = attr.mem.alloc_type == af::AllocType::kAllocTypeQueue;
  return {is_queue, is_queue ? attr.que.id : attr.buf.id};
}

// 与 node 的输出共用同一存储块、且生产者 op id 更早的输出张量个数
static size_t CountEarlierTensorsSharingStorage(const af::AscGraph &graph, const af::AscNodePtr &node) {
  const auto storage = TensorStorageKey(node->outputs[0].attr);
  const int64_t node_id = node->GetOpDescBarePtr()->GetId();
  size_t count = 0U;
  for (const auto &other : graph.GetAllNodes()) {
    if (other->GetOpDescBarePtr() == nullptr || other->GetOpDescBarePtr()->GetId() >= node_id) {
      continue;
    }
    for (const auto &out : other->outputs()) {
      count += (storage.second != af::kIdNone && TensorStorageKey(out->attr) == storage) ? 1UL : 0UL;
    }
  }
  return count;
}

TEST_F(BufQueAllocatorUT, SimtFusedMemberAfterConsumerGetsDistinctUbBlock) {
  auto graph = MakeFusedMemberAfterConsumerGraph();
  const auto primary = graph.FindNode("gather0");
  const auto member1 = graph.FindNode("gather1");
  const auto member2 = graph.FindNode("gather2");
  const auto add0 = graph.FindNode("add0");
  ASSERT_NE(primary, nullptr);
  ASSERT_NE(member1, nullptr);
  ASSERT_NE(member2, nullptr);
  ASSERT_NE(add0, nullptr);
  // 前提：末路成员的 op id 排在消费前两路的 add0 之后（否则不会触发区间不相交误判）
  ASSERT_GT(member2->GetOpDescBarePtr()->GetId(), add0->GetOpDescBarePtr()->GetId());

  ASSERT_EQ(ascgen_utils::indirect_load::SetSimtFusedPrimary(primary, {"gather0", "gather1", "gather2"}), af::SUCCESS);
  ASSERT_EQ(ascgen_utils::indirect_load::SetSimtFusedMemberEmitted(member1), af::SUCCESS);
  ASSERT_EQ(ascgen_utils::indirect_load::SetSimtFusedMemberEmitted(member2), af::SUCCESS);

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  ASSERT_EQ(BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums), af::SUCCESS);

  for (const auto &il : {primary, member1, member2}) {
    EXPECT_EQ(il->outputs[0].attr.mem.alloc_type, af::AllocType::kAllocTypeBuffer) << TensorAllocDiag(il);
    EXPECT_EQ(il->outputs[0].attr.mem.position, af::Position::kPositionVecCalc) << TensorAllocDiag(il);
    EXPECT_NE(il->outputs[0].attr.buf.id, af::kIdNone) << TensorAllocDiag(il) << TensorAllocDiag(add0);
  }
  // 修复前 member2 复用 primary 的 block（区间 [gather2,add1] 与 [gather0,add0] 判为不相交）
  EXPECT_NE(member2->outputs[0].attr.buf.id, primary->outputs[0].attr.buf.id);
  EXPECT_NE(member2->outputs[0].attr.buf.id, member1->outputs[0].attr.buf.id);
  EXPECT_NE(member2->outputs[0].attr.buf.id, add0->outputs[0].attr.buf.id);
  EXPECT_NE(primary->outputs[0].attr.buf.id, member1->outputs[0].attr.buf.id);
  // 存储层面：成员输出不得复用任何更早张量（含已死队列）的块——修复前它复用 primary 的块
  EXPECT_EQ(CountEarlierTensorsSharingStorage(graph, member2), 0U) << TensorAllocDiag(member2);
}

TEST_F(BufQueAllocatorUT, NonFusedIndirectLoadAfterConsumerStillReusesDeadBlock) {
  // 对照：未标融合发射时 gather2 确在自身位置诞生，复用已死的前序 block 是正确行为，修复不应改变。
  auto graph = MakeFusedMemberAfterConsumerGraph();
  const auto primary = graph.FindNode("gather0");
  const auto member1 = graph.FindNode("gather1");
  const auto member2 = graph.FindNode("gather2");
  ASSERT_NE(primary, nullptr);
  ASSERT_NE(member1, nullptr);
  ASSERT_NE(member2, nullptr);

  size_t total_vecin_nums = 0UL;
  size_t total_vecout_nums = 0UL;
  ASSERT_EQ(BufQueAllocator().AllocateWithinGroup(graph, total_vecin_nums, total_vecout_nums), af::SUCCESS);

  // 未标融合发射时 gather2 在自身 op id 诞生，允许复用更早已死张量的存储（VecCalc 块或已死的 VecIn 队列）
  EXPECT_NE(TensorStorageKey(member2->outputs[0].attr).second, af::kIdNone) << TensorAllocDiag(member2);
  EXPECT_GE(CountEarlierTensorsSharingStorage(graph, member2), 1UL)
      << "non-fused IL born at its own op id should reuse storage of an earlier dead tensor" << TensorAllocDiag(member2)
      << TensorAllocDiag(primary) << TensorAllocDiag(member1);
}

TEST_F(BufQueAllocatorUT, SimtFusedMemberLifeStartAnchorsToPrimaryElseGraphEntry) {
  auto graph = MakeFusedMemberAfterConsumerGraph();
  const auto primary = graph.FindNode("gather0");
  const auto member2 = graph.FindNode("gather2");
  ASSERT_NE(primary, nullptr);
  ASSERT_NE(member2, nullptr);
  ASSERT_EQ(ascgen_utils::indirect_load::SetSimtFusedPrimary(primary, {"gather0", "gather1", "gather2"}), af::SUCCESS);
  ASSERT_EQ(ascgen_utils::indirect_load::SetSimtFusedMemberEmitted(member2), af::SUCCESS);

  const auto context = BufQueAllocator::CollectSimtFusedMemberContext(graph);
  EXPECT_TRUE(context.has_member);
  EXPECT_EQ(context.graph_entry_id, graph.FindNode("indices")->GetOpDescBarePtr()->GetId());
  ASSERT_EQ(context.member_to_primary.size(), 3UL);
  EXPECT_EQ(context.member_to_primary.at("gather2"), primary->GetOpDescBarePtr()->GetId());

  TensorInfo info;
  info.life_start = member2->GetOpDescBarePtr()->GetId();
  BufQueAllocator::ReanchorSimtFusedMemberLifeStart(member2, info, context);
  EXPECT_EQ(info.life_start, primary->GetOpDescBarePtr()->GetId());

  // primary 不在本图（提升到祖先循环）：锚到图入口
  info.life_start = member2->GetOpDescBarePtr()->GetId();
  BufQueAllocator::SimtFusedMemberContext cross_loop;
  cross_loop.has_member = true;
  cross_loop.graph_entry_id = 42L;
  BufQueAllocator::ReanchorSimtFusedMemberLifeStart(member2, info, cross_loop);
  EXPECT_EQ(info.life_start, 42L);

  // 名表内但无发射标记的 primary：不改动
  info.life_start = 7L;
  BufQueAllocator::ReanchorSimtFusedMemberLifeStart(primary, info, context);
  EXPECT_EQ(info.life_start, 7L);

  // 与融合组无关的节点：不改动（曾因缺少逐节点判断被误锚到图入口）
  for (const char *unrelated : {"add0", "indices"}) {
    const auto node = graph.FindNode(unrelated);
    ASSERT_NE(node, nullptr) << unrelated;
    info.life_start = 7L;
    BufQueAllocator::ReanchorSimtFusedMemberLifeStart(node, info, context);
    EXPECT_EQ(info.life_start, 7L) << unrelated;
  }

  // 图中无融合成员：has_member 为假、名表为空；图入口 id 仍在单趟遍历中累计
  const auto none = BufQueAllocator::CollectSimtFusedMemberContext(MakeStaticLoadStoreGraph("no_member", 8));
  EXPECT_FALSE(none.has_member);
  EXPECT_TRUE(none.member_to_primary.empty());
  EXPECT_NE(none.graph_entry_id, BufQueAllocator::SimtFusedMemberContext{}.graph_entry_id);
}
