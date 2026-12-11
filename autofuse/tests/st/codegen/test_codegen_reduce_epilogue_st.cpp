/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"

#include "ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "codegen_kernel.h"
#include "common_utils.h"

#define private public
#define protected public
#include "codegen_tiling.h"
#undef private
#undef protected

#include "platform_context.h"
#include "../../common/att/soc_perf_test_config.h"

using namespace ge;
using namespace af::ops;
using namespace af::ascir_op;
using namespace codegen;

// 构造Data/Load/Mean/(Ub2ub)/Store/Output节点及其tensor属性（轴、repeats、strides、dtype）
static void AddDoubleTileMeanNodes(af::AscGraph &graph, bool with_ub2ub) {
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

  af::ascir_op::Mean rmean_("rmean");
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

// 设置各节点的api属性（compute_type/api.type/unit）
static void SetDoubleTileMeanNodeApiAttrs(af::AscGraph &graph, bool with_ub2ub) {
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

// 双tile切分（z2/z1各TileSplit，z2T再BlockSplit，z0与z1T归并）并设置vectorized_axis
// （z1t/z2t两个TileInner轴）与loop_axis
static void ScheduleAndVectorizeDoubleTileMean(af::AscGraph &graph, bool with_ub2ub) {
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

// 设置GM侧tensor（Data输出与Store输出）的内存/位置属性
static void SetGlobalTensorMemAttrs(af::AscGraph &graph) {
  auto x = graph.FindNode("x");
  x->outputs[0].attr.mem.tensor_id = 0;
  x->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  x->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  x->outputs[0].attr.mem.position = af::Position::kPositionGM;
  x->outputs[0].attr.buf.id = af::kIdNone;
  x->outputs[0].attr.que.id = af::kIdNone;
  x->outputs[0].attr.opt.ref_tensor = af::kIdNone;
  x->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto store = graph.FindNode("store");
  store->outputs[0].attr.mem.tensor_id = 3;
  store->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeGlobal;
  store->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareGM;
  store->outputs[0].attr.mem.position = af::Position::kPositionGM;
  store->outputs[0].attr.buf.id = af::kIdNone;
  store->outputs[0].attr.que.id = af::kIdNone;
  store->outputs[0].attr.opt.ref_tensor = af::kIdNone;
  store->outputs[0].attr.opt.merge_scope = af::kIdNone;
}

// 设置UB队列侧tensor（Load输出、Mean输出与可选Ub2ub输出）的内存/队列/复用属性
static void SetQueueTensorMemAttrs(af::AscGraph &graph, bool with_ub2ub) {
  auto load = graph.FindNode("load");
  load->outputs[0].attr.mem.tensor_id = 1;
  load->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  load->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  load->outputs[0].attr.mem.position = af::Position::kPositionVecIn;
  load->outputs[0].attr.buf.id = af::kIdNone;
  load->outputs[0].attr.que.id = 0;
  load->outputs[0].attr.mem.reuse_id = 0;
  load->outputs[0].attr.que.depth = 2;
  load->outputs[0].attr.que.buf_num = 2;
  load->outputs[0].attr.opt.ref_tensor = af::kIdNone;
  load->outputs[0].attr.opt.merge_scope = af::kIdNone;

  auto rmean = graph.FindNode("rmean");
  rmean->outputs[0].attr.mem.tensor_id = 2;
  rmean->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
  rmean->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
  rmean->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
  rmean->outputs[0].attr.buf.id = af::kIdNone;
  rmean->outputs[0].attr.que.id = 1;
  rmean->outputs[0].attr.mem.reuse_id = 1;
  rmean->outputs[0].attr.que.depth = 2;
  rmean->outputs[0].attr.que.buf_num = 2;
  rmean->outputs[0].attr.opt.ref_tensor = af::kIdNone;
  rmean->outputs[0].attr.opt.merge_scope = af::kIdNone;

  if (with_ub2ub) {
    auto ub2ub = graph.FindNode("ub2ub");
    ub2ub->outputs[0].attr.mem.tensor_id = 4;
    ub2ub->outputs[0].attr.mem.alloc_type = af::AllocType::kAllocTypeQueue;
    ub2ub->outputs[0].attr.mem.hardware = af::MemHardware::kMemHardwareUB;
    ub2ub->outputs[0].attr.mem.position = af::Position::kPositionVecOut;
    ub2ub->outputs[0].attr.buf.id = af::kIdNone;
    ub2ub->outputs[0].attr.que.id = 2;
    ub2ub->outputs[0].attr.mem.reuse_id = 2;
    ub2ub->outputs[0].attr.que.depth = 2;
    ub2ub->outputs[0].attr.que.buf_num = 2;
    ub2ub->outputs[0].attr.opt.ref_tensor = af::kIdNone;
    ub2ub->outputs[0].attr.opt.merge_scope = af::kIdNone;
  }
}

// 经Mean的codegen impl计算并追加tmp_buffers
static void AttachMeanTmpBuffers(af::AscGraph &graph) {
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

// 组装FusedScheduledResult：调度分组 + 图拷贝 + 输入输出节点收集
static ::ascir::FusedScheduledResult BuildDoubleTileMeanFusedScheduleResult(af::AscGraph &graph) {
  ::ascir::ScheduleGroup schedule_result0_group0 = {{af::AscGraph("double_tile_mean_epilogue_st_kernel_0_nil_0_nil")}};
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

// Mean double-tile收尾codegen ST：vectorized_axis含两个TileInner轴（z1t/z2t）满足IsReduceDoubleTile，
// GenKernelFuncByTilingKey走GenerateLoop的Mean收尾分支（dimr_recip计算+Muls归一化发射），
// 覆盖GetReduceInputTensor/GetReduceOutputTensor按reduce_type定位reduce调用的增量路径，
// 场景与ut/test_codegen_kernel.cpp的DichotomyReduceApiTest_RAPatternReduceMean同构。
TEST(CodegenReduceEpilogueSt, DoubleTileMeanEmitsDimRecipAndMuls) {
  af::AscGraph graph("double_tile_mean_epilogue_st");
  AddDoubleTileMeanNodes(graph, false);
  SetDoubleTileMeanNodeApiAttrs(graph, false);
  ScheduleAndVectorizeDoubleTileMean(graph, false);
  SetGlobalTensorMemAttrs(graph);
  SetQueueTensorMemAttrs(graph, false);
  AttachMeanTmpBuffers(graph);
  const auto fused_schedule_result = BuildDoubleTileMeanFusedScheduleResult(graph);

  std::stringstream ss;
  ASSERT_EQ(codegen::Kernel::GenKernelFuncByTilingKey(fused_schedule_result, ss), af::SUCCESS);

  // Mean double-tile收尾必须发射：dimr_recip计算与Muls归一化（GetReduceInput/OutputTensor按
  // reduce_type定位到Mean调用并取回有效tensor，生成代码含两段收尾标记）
  const std::string kernel_code = ss.str();
  EXPECT_NE(kernel_code.find("dimr_recip"), std::string::npos);
  EXPECT_NE(kernel_code.find("Muls("), std::string::npos);
}

// Mean→Store 间插入 Ub2ub：reduce 输出只在本循环内消费，收尾 Muls 必须缩放 Ub2ub 搬出的
// 跨循环张量，并在 Muls 前补 PIPE_V 屏障（覆盖 ResolveMeanScaleTensors 的拷贝带出分支）。
TEST(CodegenReduceEpilogueSt, DoubleTileMeanCopiedOutEmitsBarrier) {
  af::AscGraph graph("double_tile_mean_copied_out_st");
  AddDoubleTileMeanNodes(graph, true);
  SetDoubleTileMeanNodeApiAttrs(graph, true);
  ScheduleAndVectorizeDoubleTileMean(graph, true);
  SetGlobalTensorMemAttrs(graph);
  SetQueueTensorMemAttrs(graph, true);
  AttachMeanTmpBuffers(graph);
  const auto fused_schedule_result = BuildDoubleTileMeanFusedScheduleResult(graph);

  std::stringstream ss;
  ASSERT_EQ(codegen::Kernel::GenKernelFuncByTilingKey(fused_schedule_result, ss), af::SUCCESS);

  const std::string kernel_code = ss.str();
  EXPECT_NE(kernel_code.find("Muls("), std::string::npos);
  EXPECT_NE(kernel_code.find("AscendC::PipeBarrier<PIPE_V>();"), std::string::npos);
}

namespace {
class TilingKeyDispatchSt : public testing::Test, public codegen::TilingLib {
 public:
  TilingKeyDispatchSt() : codegen::TilingLib("", "") {}

  void SetUp() override {
    ge::PlatformContext::GetInstance().Reset();
    ASSERT_EQ(
        att::soc_perf_test::SetSocPerfTestPlatform(att::soc_perf_test::kV35NpuArch, att::soc_perf_test::kSocEmpty),
        af::SUCCESS);
  }

  void TearDown() override {
    ge::PlatformContext::GetInstance().Reset();
  }

  using codegen::TilingLib::GenNonCubeFusionTilingBody;

  static ascir::FusedScheduledResult MakeOverLimitResult(const std::vector<af::Expression> &origin_vars) {
    af::AscGraph graph("st_tiling_key_graph");
    ascir::ScheduleGroup schedule_group;
    schedule_group.impl_graphs.assign(5U, graph);

    ascir::ScheduledResult scheduled_result;
    for (int32_t i = 0; i < 4; ++i) {
      scheduled_result.schedule_groups.push_back(schedule_group);
    }

    ascir::FusedScheduledResult fused_schedule_result;
    fused_schedule_result.fused_graph_name = af::AscendString("st_tiling_key_graph");
    fused_schedule_result.node_idx_to_scheduled_results.push_back({scheduled_result});
    fused_schedule_result.origin_vars = origin_vars;
    return fused_schedule_result;
  }
};
}  // namespace

TEST_F(TilingKeyDispatchSt, DynamicOverLimitUsesDefaultLaunchTilingKey) {
  const auto fused_schedule_result = MakeOverLimitResult({af::Symbol("dyn0")});
  ASSERT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(fused_schedule_result));
  ASSERT_FALSE(ascgen_utils::IsFrontendStaticSchedResult(fused_schedule_result));

  const auto body = GenNonCubeFusionTilingBody(fused_schedule_result, "AutofuseTilingData", "");
  EXPECT_EQ(body.find("context->SetTilingKey(static_cast<uint64_t>(tiling_key))"), std::string::npos);
  EXPECT_NE(body.find("context->SetTilingKey(0U)"), std::string::npos);
}

TEST_F(TilingKeyDispatchSt, StaticOverLimitUsesComputedLaunchTilingKey) {
  const auto fused_schedule_result = MakeOverLimitResult(std::vector<af::Expression>{});
  ASSERT_FALSE(ascgen_utils::IsTilingKeyCountWithinLimit(fused_schedule_result));
  ASSERT_TRUE(ascgen_utils::IsFrontendStaticSchedResult(fused_schedule_result));

  const auto body = GenNonCubeFusionTilingBody(fused_schedule_result, "AutofuseTilingData", "");
  EXPECT_NE(body.find("context->SetTilingKey(static_cast<uint64_t>(tiling_key))"), std::string::npos);
  EXPECT_EQ(body.find("context->SetTilingKey(0U)"), std::string::npos);
}
