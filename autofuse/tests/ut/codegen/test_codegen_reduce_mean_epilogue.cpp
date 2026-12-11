/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// double-tile Mean 收尾归一化（GenerateLoop 的 Muls）增量覆盖率 UT：
// - reduce 输出本身跨循环时直接缩放 reduce 输出；
// - 插入 Ub2ub 把 reduce 结果搬到循环外时，缩放 Ub2ub 的输出并补 PipeBarrier<PIPE_V>。

#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "common_utils.h"

using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;

namespace {
// 构造 Data/Load/Mean/(Ub2ub)/Store/Output 节点及其 tensor 属性；with_ub2ub 时在 Mean 与 Store 间插入透明拷贝。
void AddDoubleTileMeanNodes(af::AscGraph &graph, bool with_ub2ub) {
  auto s0 = graph.CreateSizeVar("s0");
  auto s1 = graph.CreateSizeVar("s1");
  auto s2 = graph.CreateSizeVar("s2");
  auto z0 = graph.CreateAxis("z0", s0);
  auto z1 = graph.CreateAxis("z1", s1);
  auto z2 = graph.CreateAxis("z2", s2);

  Data x_("x");
  graph.AddNode(x_);
  x_.y.dtype = ge::DT_FLOAT;

  Load load_("load");
  graph.AddNode(load_);
  load_.x = x_.y;
  load_.attr.sched.axis = {z0.id, z1.id, z2.id};
  *load_.y.axis = {z0.id, z1.id, z2.id};
  *load_.y.repeats = {s0, s1, s2};
  *load_.y.strides = {s1 * s2, s2, One};

  Mean rmean_("rmean");
  graph.AddNode(rmean_);
  rmean_.attr.tmp_buffers = {{{af::Symbol(8192), -1}, af::MemAttr(), 0}, {{af::Symbol(8192), 0}, af::MemAttr(), 1}};
  rmean_.x = load_.y;
  rmean_.attr.sched.axis = {z0.id, z1.id, z2.id};
  *rmean_.y.axis = {z0.id, z1.id, z2.id};
  *rmean_.y.repeats = {One, One, s2};
  *rmean_.y.strides = {Zero, Zero, One};

  Ub2ub ub2ub_("ub2ub");
  if (with_ub2ub) {
    graph.AddNode(ub2ub_);
    ub2ub_.x = rmean_.y;
    ub2ub_.attr.sched.axis = {z0.id, z1.id, z2.id};
    *ub2ub_.y.axis = {z0.id, z1.id, z2.id};
    *ub2ub_.y.repeats = {One, One, s2};
    *ub2ub_.y.strides = {Zero, Zero, One};
  }

  Store store_("store");
  graph.AddNode(store_);
  if (with_ub2ub) {
    store_.x = ub2ub_.y;
  } else {
    store_.x = rmean_.y;
  }
  store_.attr.sched.axis = {z0.id, z1.id, z2.id};
  *store_.y.axis = {z0.id, z1.id, z2.id};
  *store_.y.repeats = {One, One, s2};
  *store_.y.strides = {Zero, Zero, One};

  Output y_("y");
  graph.AddNode(y_);
  y_.x = store_.y;
  y_.y.dtype = ge::DT_FLOAT;
}

void SetNodeApiAttrs(af::AscGraph &graph, bool with_ub2ub) {
  auto x = graph.FindNode("x");
  x->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  x->attr.api.type = af::ApiType::kAPITypeBuffer;
  x->attr.api.unit = af::ComputeUnit::kUnitNone;

  auto load = graph.FindNode("load");
  load->outputs[0].attr.dtype = ge::DT_FLOAT;
  load->attr.api.compute_type = af::ComputeType::kComputeLoad;
  load->attr.api.type = af::ApiType::kAPITypeCompute;
  load->attr.api.unit = af::ComputeUnit::kUnitMTE2;

  auto rmean = graph.FindNode("rmean");
  rmean->attr.api.compute_type = af::ComputeType::kComputeReduce;
  rmean->outputs[0].attr.dtype = ge::DT_FLOAT;
  rmean->attr.api.type = af::ApiType::kAPITypeCompute;
  rmean->attr.api.unit = af::ComputeUnit::kUnitVector;

  if (with_ub2ub) {
    auto ub2ub = graph.FindNode("ub2ub");
    ub2ub->attr.api.compute_type = af::ComputeType::kComputeElewise;
    ub2ub->outputs[0].attr.dtype = ge::DT_FLOAT;
    ub2ub->attr.api.type = af::ApiType::kAPITypeCompute;
    ub2ub->attr.api.unit = af::ComputeUnit::kUnitVector;
  }

  auto store = graph.FindNode("store");
  store->attr.api.compute_type = af::ComputeType::kComputeStore;
  store->outputs[0].attr.dtype = ge::DT_FLOAT;
  store->attr.api.type = af::ApiType::kAPITypeCompute;
  store->attr.api.unit = af::ComputeUnit::kUnitMTE2;

  auto y = graph.FindNode("y");
  y->attr.api.compute_type = af::ComputeType::kComputeInvalid;
  y->attr.api.type = af::ApiType::kAPITypeBuffer;
  y->attr.api.unit = af::ComputeUnit::kUnitNone;
}

// 双 tile 切分并把 vectorized_axis 设为 {z1t, z2t}（两个 TileInner），满足 IsReduceDoubleTile。
void ScheduleAndVectorize(af::AscGraph &graph, bool with_ub2ub) {
  auto load = graph.FindNode("load");
  auto rmean = graph.FindNode("rmean");
  auto store = graph.FindNode("store");
  auto z0_id = load->attr.sched.axis[0];
  auto z1_id = load->attr.sched.axis[1];
  auto z2_id = load->attr.sched.axis[2];

  auto [z2T, z2t] = graph.TileSplit(z2_id);
  auto [z2TB, z2Tb] = graph.BlockSplit(z2T->id);
  auto [z1T, z1t] = graph.TileSplit(z1_id);
  auto z0z1T = graph.MergeAxis({z0_id, z1T->id});

  for (auto node : graph.GetAllNodes()) {
    if (IsOps<Data>(node) || IsOps<Output>(node)) {
      continue;
    }
    graph.ApplySplit(node, z2T->id, z2t->id);
    graph.ApplySplit(node, z2TB->id, z2Tb->id);
    graph.ApplySplit(node, z1T->id, z1t->id);
    graph.ApplyMerge(node, z0z1T->id);
    graph.ApplyReorder(node, {z2TB->id, z2Tb->id, z0z1T->id, z1t->id, z2t->id});
  }

  std::vector<af::Expression> vectorized_strides{One, One};
  load->attr.sched.loop_axis = z0z1T->id;
  load->outputs[0].attr.vectorized_axis = {z1t->id, z2t->id};
  const auto size = ge::GetSizeByDataType(ge::DT_FLOAT);
  if (size == 0) {  // 静态检查G.EXP.22：除法前显式保证被除数非零
    FAIL() << "DT_FLOAT dtype size should not be 0";
    return;
  }
  vectorized_strides[0] = af::sym::Align(graph.FindAxis(z2t->id)->size, 32 / size);
  load->outputs[0].attr.vectorized_strides = vectorized_strides;

  rmean->attr.sched.loop_axis = z0z1T->id;
  rmean->outputs[0].attr.vectorized_axis = {z1t->id, z2t->id};
  rmean->outputs[0].attr.vectorized_strides = {Zero, One};

  if (with_ub2ub) {
    auto ub2ub = graph.FindNode("ub2ub");
    ub2ub->attr.sched.loop_axis = z0z1T->id;
    ub2ub->outputs[0].attr.vectorized_axis = {z1t->id, z2t->id};
    ub2ub->outputs[0].attr.vectorized_strides = {Zero, One};
  }

  store->attr.sched.loop_axis = z2Tb->id;
  store->outputs[0].attr.vectorized_axis = {z1t->id, z2t->id};
  store->outputs[0].attr.vectorized_strides = {Zero, One};
}

void SetGlobalTensorMem(const af::AscNodePtr &node, int64_t tensor_id) {
  node->outputs[0].attr.mem.tensor_id = tensor_id;
  node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  node->outputs[0].attr.mem.position = af::Position::kPositionGM;
  node->outputs[0].attr.buf.id = af::kIdNone;
  node->outputs[0].attr.que.id = af::kIdNone;
  node->outputs[0].attr.opt.ref_tensor = af::kIdNone;
  node->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

void SetUbQueueTensorMem(const af::AscNodePtr &node, int64_t tensor_id, int64_t que_id, int64_t reuse_id,
                         af::Position position) {
  node->outputs[0].attr.mem.tensor_id = tensor_id;
  node->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  node->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  node->outputs[0].attr.mem.position = position;
  node->outputs[0].attr.buf.id = af::kIdNone;
  node->outputs[0].attr.que.id = que_id;
  node->outputs[0].attr.mem.reuse_id = reuse_id;
  node->outputs[0].attr.que.depth = 2;
  node->outputs[0].attr.que.buf_num = 2;
  node->outputs[0].attr.opt.ref_tensor = af::kIdNone;
  node->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

void SetTensorMemAttrs(af::AscGraph &graph, bool with_ub2ub) {
  SetGlobalTensorMem(graph.FindNode("x"), 0);
  SetUbQueueTensorMem(graph.FindNode("load"), 1, 0, 0, af::Position::kPositionVecIn);
  SetUbQueueTensorMem(graph.FindNode("rmean"), 2, 1, 1, af::Position::kPositionVecOut);
  if (with_ub2ub) {
    SetUbQueueTensorMem(graph.FindNode("ub2ub"), 4, 2, 2, af::Position::kPositionVecOut);
  }
  SetGlobalTensorMem(graph.FindNode("store"), 3);
}

void AttachMeanTmpBuffers(af::AscGraph &graph) {
  auto rmean = graph.FindNode("rmean");
  auto impl = ascgen_utils::GetAscIrCodegenImpl(rmean->GetType());
  std::vector<std::unique_ptr<af::TmpBufDesc>> buffers = impl->CalcTmpBufSize(*rmean);
  for (auto &buf_desc : buffers) {
    if (buf_desc != nullptr) {
      af::TmpBuffer temp_buffer;
      temp_buffer.buf_desc = std::move(*buf_desc);
      rmean->attr.tmp_buffers.emplace_back(temp_buffer);
    }
  }
}

::ascir::FusedScheduledResult BuildFusedScheduleResult(af::AscGraph &graph) {
  ::ascir::ScheduleGroup schedule_result0_group0 = {{af::AscGraph("reduce_mean_epilogue_ut_kernel_0_nil_0_nil")}};
  ::ascir::ScheduledResult schedule_result0;
  schedule_result0.schedule_groups.push_back(schedule_result0_group0);

  std::vector<::ascir::ScheduledResult> schedule_results;
  schedule_results.push_back(schedule_result0);

  ::ascir::FusedScheduledResult fused_schedule_result;
  fused_schedule_result.fused_graph_name = af::AscendString(graph.GetName().c_str());
  fused_schedule_result.node_idx_to_scheduled_results.push_back(schedule_results);

  for (auto impl_graph : schedule_result0_group0.impl_graphs) {
    impl_graph.CopyFrom(graph);
    for (auto node : impl_graph.GetAllNodes()) {
      if (node->GetType() == "Data") {
        int64_t index = -1;
        if (node->attr.ir_attr->GetAttrValue("index", index) == ge::GRAPH_FAILED) {
          auto &attr = reinterpret_cast<af::AscDataIrAttrDef &>(*node->attr.ir_attr);
          attr.SetIndex(static_cast<int64_t>(fused_schedule_result.input_nodes.size()));
        }
        fused_schedule_result.input_nodes.emplace_back(node);
      } else if (node->GetType() == "Output") {
        int64_t index = -1;
        if (node->attr.ir_attr->GetAttrValue("index", index) == ge::GRAPH_FAILED) {
          auto &attr = reinterpret_cast<af::AscDataIrAttrDef &>(*node->attr.ir_attr);
          attr.SetIndex(static_cast<int64_t>(fused_schedule_result.output_nodes.size()));
        }
        fused_schedule_result.output_nodes.emplace_back(node);
      }
    }
  }
  return fused_schedule_result;
}

Status BuildAndGenerate(af::AscGraph &graph, bool with_ub2ub, std::string &kernel_code) {
  AddDoubleTileMeanNodes(graph, with_ub2ub);
  SetNodeApiAttrs(graph, with_ub2ub);
  ScheduleAndVectorize(graph, with_ub2ub);
  SetTensorMemAttrs(graph, with_ub2ub);
  AttachMeanTmpBuffers(graph);
  const auto fused_schedule_result = BuildFusedScheduleResult(graph);
  std::stringstream ss;
  const Status status = codegen::Kernel::GenKernelFuncByTilingKey(fused_schedule_result, ss);
  kernel_code = ss.str();
  return status;
}
}  // namespace

// reduce 输出自身跨循环可见：收尾 Muls 直接缩放 reduce 输出（保持原行为）。
TEST(CodegenReduceMeanEpilogue, ScaleUsesCrossLoopReduceOutput) {
  af::AscGraph graph("reduce_mean_epilogue_cross_loop");
  std::string kernel_code;
  ASSERT_EQ(BuildAndGenerate(graph, false, kernel_code), af::SUCCESS);
  EXPECT_NE(kernel_code.find("Muls("), std::string::npos);
}

// 插入 Ub2ub 把 reduce 结果搬出循环：收尾 Muls 缩放 Ub2ub 输出，并在 Muls 前补 PIPE_V 屏障。
TEST(CodegenReduceMeanEpilogue, ScaleUsesUb2ubCarrierWhenCopiedOut) {
  af::AscGraph graph("reduce_mean_epilogue_copied_out");
  std::string kernel_code;
  ASSERT_EQ(BuildAndGenerate(graph, true, kernel_code), af::SUCCESS);
  EXPECT_NE(kernel_code.find("Muls("), std::string::npos);
  EXPECT_NE(kernel_code.find("AscendC::PipeBarrier<PIPE_V>();"), std::string::npos);
}
