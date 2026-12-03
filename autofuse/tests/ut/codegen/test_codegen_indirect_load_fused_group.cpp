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

#include <memory>
#include <string>
#include <vector>

#include "ascir_ops.h"
#include "codegen.h"
#include "common/platform_context.h"
#include "fusion/autofuse_attrs.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "indirect_load_utils.h"
#include "optimize.h"
#include "platform_context.h"

using namespace af::ops;
using namespace af::ascir_op;

namespace {

class PlatformContextReset {
 public:
  ~PlatformContextReset() {
    ge::PlatformContext::GetInstance().Reset();
  }
};

// kFusedAscBackend 管线的宿主图包装：Data 输入 + AscBackend 节点 + Output，子图经
// AutoFuseAttrs::SetAscGraph 挂载（同 backend_e2e_v2 的 VariadicBackendGraph）。
class AscBackendGraph {
 public:
  AscBackendGraph(const char *graph_name, const std::vector<af::DataType> &input_dtypes,
                  const std::vector<af::DataType> &output_dtypes)
      : fused_graph_(graph_name), input_dtypes_(input_dtypes), output_dtypes_(output_dtypes) {
    for (size_t index = 0UL; index < input_dtypes_.size(); ++index) {
      const std::string name = "input" + std::to_string(index);
      af::ascir_op::Data input(name.c_str(), fused_graph_);
      input.ir_attr.SetIndex(static_cast<int32_t>(index));
      input.y.dtype = input_dtypes_[index];
    }
    compute_graph_ = af::AscGraphUtils::GetComputeGraph(fused_graph_);
    if (compute_graph_ == nullptr) {
      return;
    }
    auto backend_desc = std::make_shared<af::OpDesc>("asc_backend", "AscBackend");
    for (const auto dtype : input_dtypes_) {
      af::GeTensorDesc desc;
      desc.SetDataType(dtype);
      backend_desc->AddInputDesc(desc);
    }
    for (const auto dtype : output_dtypes_) {
      af::GeTensorDesc desc;
      desc.SetDataType(dtype);
      backend_desc->AddOutputDesc(desc);
    }
    backend_ = compute_graph_->AddNode(backend_desc);
  }

  af::ComputeGraphPtr Finalize(const std::shared_ptr<af::AscGraph> &sub_graph) {
    if (compute_graph_ == nullptr || backend_ == nullptr) {
      return nullptr;
    }
    const auto attrs = backend_->GetOpDesc()->GetOrCreateAttrsGroup<af::AutoFuseAttrs>();
    if (attrs == nullptr) {
      return nullptr;
    }
    attrs->SetAscGraph(sub_graph);
    bool ok = true;
    for (size_t index = 0UL; index < input_dtypes_.size(); ++index) {
      const std::string name = "input" + std::to_string(index);
      const auto input = fused_graph_.FindNode(name.c_str());
      ok = ok && input != nullptr &&
           af::GraphUtils::AddEdge(input->GetOutDataAnchor(0),
                                   backend_->GetInDataAnchor(static_cast<int32_t>(index))) == ge::GRAPH_SUCCESS;
    }
    for (size_t index = 0UL; index < output_dtypes_.size(); ++index) {
      const std::string name = "output" + std::to_string(index);
      af::ascir_op::Output output(name.c_str());
      output.ir_attr.SetIndex(static_cast<int32_t>(index));
      const auto output_node = compute_graph_->AddNode(af::OpDescUtils::GetOpDescFromOperator(output));
      ok = ok && output_node != nullptr &&
           af::GraphUtils::AddEdge(backend_->GetOutDataAnchor(static_cast<int32_t>(index)),
                                   output_node->GetInDataAnchor(0)) == ge::GRAPH_SUCCESS;
    }
    return ok && compute_graph_->TopologicalSorting() == ge::GRAPH_SUCCESS ? compute_graph_ : nullptr;
  }

 private:
  af::AscGraph fused_graph_;
  af::ComputeGraphPtr compute_graph_;
  af::NodePtr backend_;
  std::vector<af::DataType> input_dtypes_;
  std::vector<af::DataType> output_dtypes_;
};

// 双 gather 共享 index 形态：两路独立值表 + 共享 index Load，IL_0/IL_1 → Add → Store。
// 静态 shape + int32 index → uint32 offset → fused 发射档位。with_post_reduce 时归并后
// 接尾轴 Sum 共享 AR 后置 Reduce（L3 UB 归并 + 逐 tile 调用形态）。
std::shared_ptr<af::AscGraph> BuildSharedIndexDualGatherGraph(const bool with_post_reduce = false,
                                                              const bool single_node_chain = false,
                                                              const bool long_broadcast_chain = false,
                                                              const bool reverse_member_creation = false,
                                                              const bool mixed_negative_support = false) {
  auto graph = std::make_shared<af::AscGraph>("fused_group_codegen_ut_graph");
  const af::Expression rows = graph->CreateSizeVar(8L);
  const af::Expression width = graph->CreateSizeVar(16L);
  const af::Expression input_width = graph->CreateSizeVar(64L);
  const auto z0 = graph->CreateAxis("z0", rows);
  const auto z1 = graph->CreateAxis("z1", width);
  const std::vector<af::AxisId> axes = {z0.id, z1.id};
  const std::vector<af::Expression> output = {rows, width};
  const std::vector<af::Expression> output_strides = {width, af::ops::One};
  const std::vector<af::Expression> table_repeats = {rows, input_width};
  const std::vector<af::Expression> table_strides = {input_width, af::ops::One};

  af::ascir_op::Data indices("indices", *graph);
  indices.ir_attr.SetIndex(2);
  indices.y.dtype = ge::DT_INT32;
  indices.attr.sched.axis = axes;
  *indices.y.axis = axes;
  *indices.y.repeats = output;
  *indices.y.strides = output_strides;

  af::ascir_op::Load index_load("index_load");
  graph->AddNode(index_load);
  index_load.x = indices.y;
  index_load.y.dtype = ge::DT_INT32;
  index_load.attr.sched.axis = axes;
  *index_load.y.axis = axes;
  *index_load.y.repeats = output;
  *index_load.y.strides = output_strides;

  const auto build_member0 = [&]() {
    af::ascir_op::Data input0("input0", *graph);
    input0.ir_attr.SetIndex(0);
    input0.y.dtype = ge::DT_FLOAT16;
    input0.attr.sched.axis = axes;
    *input0.y.axis = axes;
    *input0.y.repeats = table_repeats;
    *input0.y.strides = table_strides;

    af::ascir_op::Load input0_load("input0_load");
    graph->AddNode(input0_load);
    input0_load.x = input0.y;
    input0_load.y.dtype = ge::DT_FLOAT16;
    input0_load.attr.sched.axis = axes;
    *input0_load.y.axis = axes;
    *input0_load.y.repeats = table_repeats;
    *input0_load.y.strides = table_strides;

    af::ascir_op::IndirectLoad indirect_load0("indirect_load0");
    graph->AddNode(indirect_load0);
    indirect_load0.x1 = input0_load.y;
    indirect_load0.x2 = index_load.y;
    indirect_load0.ir_attr.SetAxis(1);
    indirect_load0.ir_attr.SetNegative_index_support(true);
    indirect_load0.ir_attr.SetNeed_check_bound(true);
    indirect_load0.ir_attr.SetMax(input_width);
    indirect_load0.y.dtype = ge::DT_FLOAT16;
    indirect_load0.attr.sched.axis = axes;
    *indirect_load0.y.axis = axes;
    *indirect_load0.y.repeats = output;
    *indirect_load0.y.strides = output_strides;
  };
  const auto build_member1 = [&]() {
    af::ascir_op::Data input1("input1", *graph);
    input1.ir_attr.SetIndex(1);
    input1.y.dtype = ge::DT_FLOAT16;
    input1.attr.sched.axis = axes;
    *input1.y.axis = axes;
    *input1.y.repeats = table_repeats;
    *input1.y.strides = table_strides;

    af::ascir_op::Load input1_load("input1_load");
    graph->AddNode(input1_load);
    input1_load.x = input1.y;
    input1_load.y.dtype = ge::DT_FLOAT16;
    input1_load.attr.sched.axis = axes;
    *input1_load.y.axis = axes;
    *input1_load.y.repeats = table_repeats;
    *input1_load.y.strides = table_strides;

    af::ascir_op::IndirectLoad indirect_load1("indirect_load1");
    graph->AddNode(indirect_load1);
    indirect_load1.x1 = input1_load.y;
    indirect_load1.x2 = index_load.y;
    indirect_load1.ir_attr.SetAxis(1);
    // [负索引支持] 成员开关独立：mixed 形态下成员 1 关闭（false），成员 0 保持 true。
    indirect_load1.ir_attr.SetNegative_index_support(!mixed_negative_support);
    indirect_load1.ir_attr.SetNeed_check_bound(true);
    indirect_load1.ir_attr.SetMax(input_width);
    indirect_load1.y.dtype = ge::DT_FLOAT16;
    indirect_load1.attr.sched.axis = axes;
    *indirect_load1.y.axis = axes;
    *indirect_load1.y.repeats = output;
    *indirect_load1.y.strides = output_strides;
  };
  // [成员建图序] 默认成员 0 先建（GetAllNodes 序决定组 primary=IL_0）；反转时成员 1
  // 先建（primary=IL_1）——供 hoist 点 primary 选择的正向覆盖用例复用同一构造器。
  if (reverse_member_creation) {
    build_member1();
    build_member0();
  } else {
    build_member0();
    build_member1();
  }

  af::ascir_op::Scalar scale("scale", *graph);
  scale.ir_attr.SetValue("0.5");
  scale.y.dtype = ge::DT_FLOAT16;

  af::ascir_op::Broadcast scale_broadcast("scale_broadcast");
  af::ascir_op::Mul scale_mul("scale_mul");
  if (long_broadcast_chain) {
    // [形态 1·全管线用例] 38 节点 Broadcast 链：完整优化栈下 RedundantBroadcast
    // EliminatePass 会折叠视图一致的 Broadcast(Broadcast)（仅标量头受保护存活），
    // E 收缩 → L2 峰值可行 → 候选保持寄存器归并（全管线真实归宿，见 Form1 用例
    // 注释）。L2→L3 压力降级的产物级覆盖在生成侧直测（不经优化栈）。
    graph->AddNode(scale_broadcast);
    scale_broadcast.x = scale.y;
    scale_broadcast.y.dtype = ge::DT_FLOAT16;
    scale_broadcast.attr.sched.axis = axes;
    *scale_broadcast.y.axis = axes;
    *scale_broadcast.y.repeats = output;
    *scale_broadcast.y.strides = output_strides;
    af::AscNodePtr chain_tail = graph->FindNode("scale_broadcast");
    for (size_t index = 1UL; index < 38UL; ++index) {
      const std::string name = "scale_brc" + std::to_string(index);
      af::ascir_op::Broadcast chain_broadcast(name.c_str());
      af::Operator tail_op = af::OpDescUtils::CreateOperatorFromNode(chain_tail);
      chain_broadcast.x = af::AscOpOutput(&tail_op, 0U);
      chain_broadcast.y.dtype = ge::DT_FLOAT16;
      chain_broadcast.attr.sched.axis = axes;
      *chain_broadcast.y.axis = axes;
      *chain_broadcast.y.repeats = output;
      *chain_broadcast.y.strides = output_strides;
      chain_tail = graph->FindNode(name.c_str());
    }
    graph->AddNode(scale_mul);
    af::Operator member0_long_op = af::OpDescUtils::CreateOperatorFromNode(graph->FindNode("indirect_load0"));
    scale_mul.x1 = af::AscOpOutput(&member0_long_op, 0U);
    af::Operator tail_op = af::OpDescUtils::CreateOperatorFromNode(chain_tail);
    scale_mul.x2 = af::AscOpOutput(&tail_op, 0U);
    scale_mul.y.dtype = ge::DT_FLOAT16;
    scale_mul.attr.sched.axis = axes;
    *scale_mul.y.axis = axes;
    *scale_mul.y.repeats = output;
    *scale_mul.y.strides = output_strides;
  } else if (!single_node_chain) {
    graph->AddNode(scale_broadcast);
    scale_broadcast.x = scale.y;
    scale_broadcast.y.dtype = ge::DT_FLOAT16;
    scale_broadcast.attr.sched.axis = axes;
    *scale_broadcast.y.axis = axes;
    *scale_broadcast.y.repeats = output;
    *scale_broadcast.y.strides = output_strides;

    graph->AddNode(scale_mul);
    af::Operator member0_op = af::OpDescUtils::CreateOperatorFromNode(graph->FindNode("indirect_load0"));
    scale_mul.x1 = af::AscOpOutput(&member0_op, 0U);
    scale_mul.x2 = scale_broadcast.y;
    scale_mul.y.dtype = ge::DT_FLOAT16;
    scale_mul.attr.sched.axis = axes;
    *scale_mul.y.axis = axes;
    *scale_mul.y.repeats = output;
    *scale_mul.y.strides = output_strides;
  }

  af::ascir_op::Add add("add");
  graph->AddNode(add);
  af::Operator member0_add_op = af::OpDescUtils::CreateOperatorFromNode(graph->FindNode("indirect_load0"));
  add.x1 = (single_node_chain && !long_broadcast_chain) ? af::AscOpOutput(&member0_add_op, 0U) : scale_mul.y;
  af::Operator member1_op = af::OpDescUtils::CreateOperatorFromNode(graph->FindNode("indirect_load1"));
  add.x2 = af::AscOpOutput(&member1_op, 0U);
  add.y.dtype = ge::DT_FLOAT16;
  add.attr.sched.axis = axes;
  *add.y.axis = axes;
  *add.y.repeats = output;
  *add.y.strides = output_strides;

  af::ascir_op::Store store("store");
  graph->AddNode(store);
  store.y.dtype = ge::DT_FLOAT16;
  store.attr.sched.axis = axes;
  *store.y.axis = axes;
  if (with_post_reduce) {
    // 共享 AR 后置 Reduce（尾轴）：归约视图与生成器侧组图的约定一致（重复数坍缩尾轴、
    // 步长 1/0）。
    af::ascir_op::Sum sum("sum");
    graph->AddNode(sum);
    sum.x = add.y;
    sum.y.dtype = ge::DT_FLOAT16;
    sum.attr.sched.axis = axes;
    *sum.y.axis = axes;
    *sum.y.repeats = {rows, One};
    *sum.y.strides = {One, Zero};
    sum.attr.api.compute_type = af::ComputeType::kComputeReduce;
    store.x = sum.y;
    *store.y.repeats = {rows, One};
    *store.y.strides = {One, Zero};
  } else {
    store.x = add.y;
    *store.y.repeats = output;
    *store.y.strides = output_strides;
  }

  af::ascir_op::Output output_node("output");
  graph->AddNode(output_node);
  output_node.ir_attr.SetIndex(0);
  output_node.x = store.y;
  output_node.y.dtype = ge::DT_FLOAT16;
  return graph;
}

TEST(IndirectLoadCodegenFusedGroupTest, GeneratesFusedSimtGroupKernel) {
  // fused 组 SIMT 的 codegen 级端到端（生产同款管线）：Optimizer::Optimize（候选
  // 生成 → 调度 → 内存计划/张量 id 分配 → IO 收集）→ Codegen::Generate。该链路此前
  // 无任何测试覆盖，fused 路径的成员输入解析与 UB 局部目标采集问题均由此暴露。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("fused_group_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32},
                          {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexDualGatherGraph());
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  bool has_simt = false;
  for (const auto &candidates : scheduled_result.node_idx_to_scheduled_results) {
    for (const auto &candidate : candidates) {
      for (const auto &group : candidate.schedule_groups) {
        for (const auto &impl_graph : group.impl_graphs) {
          const auto indirect_load = ascgen_utils::indirect_load::FindIndirectLoadNode(impl_graph);
          if (indirect_load != nullptr &&
              ascir::GetTemplateIdOrDefault(*indirect_load) == ascir::TemplateId::kIndirectLoadSimt) {
            has_simt = true;
          }
        }
      }
    }
  }
  ASSERT_TRUE(has_simt) << "Dual gather with shared index should keep the SIMT group candidate";

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  EXPECT_NE(result.kernel.find("// IndirectLoad SIMT Fused"), std::string::npos);
}

// [负索引支持] fused 组成员开关独立：两成员开关不同时，仅开启成员发射 FusedCtx 回绕尺寸
// 字段。fused 发射的成员编号由调度决定（本图节点 indirect_load0 → k=1、indirect_load1 →
// k=0，与节点名反序），故断言取语义而非编号：全开形态两字段都在场；混合形态恰一个在场。
// 混合断言同时排除组级共享开关的两类错误实现（any-true 两字段全出、all-true 全无）。
TEST(IndirectLoadCodegenFusedGroupTest, MixedNegativeSupportEmitsPerMemberSizeFields) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  const auto generate = [](const bool mixed, std::string &kernel) -> bool {
    AscBackendGraph backend(mixed ? "fused_group_negative_mixed_ut_host" : "fused_group_negative_both_ut_host",
                            {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32}, {ge::DT_FLOAT16});
    const auto graph = backend.Finalize(BuildSharedIndexDualGatherGraph(false, false, false, false, mixed));
    if (graph == nullptr) {
      return false;
    }
    optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
    ascir::FusedScheduledResult scheduled_result;
    if (optimizer.Optimize(graph, scheduled_result) != af::SUCCESS) {
      return false;
    }
    codegen::Codegen codegen(codegen::CodegenOptions{});
    codegen::CodegenResult result;
    if (codegen.Generate({}, scheduled_result, result) != af::SUCCESS) {
      return false;
    }
    kernel = result.kernel;
    return true;
  };

  std::string both_on_kernel;
  ASSERT_TRUE(generate(false, both_on_kernel));
  ASSERT_NE(both_on_kernel.find("// IndirectLoad SIMT Fused"), std::string::npos) << both_on_kernel;
  EXPECT_NE(both_on_kernel.find("input_axis_size0"), std::string::npos) << both_on_kernel;
  EXPECT_NE(both_on_kernel.find("input_axis_size1"), std::string::npos) << both_on_kernel;

  std::string mixed_kernel;
  ASSERT_TRUE(generate(true, mixed_kernel));
  ASSERT_NE(mixed_kernel.find("// IndirectLoad SIMT Fused"), std::string::npos) << mixed_kernel;
  const bool mixed_has_size0 = mixed_kernel.find("input_axis_size0") != std::string::npos;
  const bool mixed_has_size1 = mixed_kernel.find("input_axis_size1") != std::string::npos;
  EXPECT_NE(mixed_has_size0, mixed_has_size1)
      << "member switches differ, so exactly one wrap-around size field must be emitted:\n"
      << mixed_kernel;
}

TEST(IndirectLoadCodegenFusedGroupTest, PostReduceFusedSimtGroupUsesPerTileInvocation) {
  // [组员调用形态] 共享 AR 后置 Reduce 的 fused 组（L3 UB 归并、boundary=first_reduce、
  // outer=G/inner=R）：fused 调用不整核提升——actual_size 为 tile 元素计数（k 行 × R 内
  // 元素），offset 为行单位 (block_dim_offset + Tb) × tile 元素数；整核形态的
  // <Tb>_loop_size 实参不得出现。锁 GetPostReduceConsumer 唯一判据的形态选择。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("fused_group_post_reduce_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32},
                          {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexDualGatherGraph(true));
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  ASSERT_NE(result.kernel.find("// IndirectLoad SIMT Fused"), std::string::npos);
  EXPECT_NE(result.kernel.find("UB merge"), std::string::npos);
  const auto call_pos = result.kernel.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx");
  ASSERT_NE(call_pos, std::string::npos);
  const auto call_end = result.kernel.find(");", call_pos);
  ASSERT_NE(call_end, std::string::npos);
  const std::string call_text = result.kernel.substr(call_pos, call_end - call_pos);
  EXPECT_EQ(call_text.find("_loop_size"), std::string::npos)
      << "post-reduce fused group must use per-tile element count, not whole-core loop size.";
  EXPECT_NE(call_text.find(")) * "), std::string::npos)
      << "per-tile offset must be (block_dim_offset + Tb) * tile element count.";
}

TEST(IndirectLoadCodegenFusedGroupTest, PostReduceSingleChainNodeStaysRolelessThroughFullPipeline) {
  // [链发射者·无角色·全管线] 共享 post-Reduce 的单节点归并链（Add 直连两路 IL，无
  // scale 链）：链不注解任何 IndirectLoad 角色（恢复 tpipe/BufQue/主循环发射全套机制），
  // 发射者由分区器按簇形态裁决——单节点链可与相邻 vector 节点同簇成 VF 子图（簇节点数
  // ≥ kMinVfNodesNum 即建子图），亦可 normal 兜底，不预测具体形态（铁律：不依赖预测；
  // 原断言"单节点链必不成 VF 子图"即属错误预测——Add 与 sum/store 同簇成 VF 合法）。
  // 回归锚点：codegen 全程 SUCCESS（不出现调度期元数据幽灵 id / Codegen tensor[N] not
  // found 族失败）、fused SIMT 发射与逐 tile 形态保持、register_merge=false（链不在
  // fused evaluator 内折叠）。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("fused_group_single_chain_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32},
                          {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexDualGatherGraph(true, true));
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  const af::AscNodePtr fused_primary = [](ascir::FusedScheduledResult &result) {
    for (const auto &candidates : result.node_idx_to_scheduled_results) {
      for (const auto &candidate : candidates) {
        for (const auto &group : candidate.schedule_groups) {
          for (const auto &impl_graph : group.impl_graphs) {
            const auto indirect_load = ascgen_utils::indirect_load::FindIndirectLoadNode(impl_graph);
            if (indirect_load != nullptr && ascgen_utils::indirect_load::IsSimtFusedPrimary(indirect_load)) {
              return indirect_load;
            }
          }
        }
      }
    }
    return static_cast<af::AscNodePtr>(nullptr);
  }(scheduled_result);
  ASSERT_NE(fused_primary, nullptr) << "post-reduce single-chain candidate should stay fused (L3).";
  const auto merge_info = ascgen_utils::indirect_load::GetSimtFusedMergeInfo(fused_primary);
  EXPECT_FALSE(merge_info.register_merge) << "post-Reduce form-2 candidate is a native L3 (UB merge).";

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  ASSERT_NE(result.kernel.find("// IndirectLoad SIMT Fused"), std::string::npos);
  const auto call_pos = result.kernel.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx");
  ASSERT_NE(call_pos, std::string::npos);
  const auto call_end = result.kernel.find(");", call_pos);
  ASSERT_NE(call_end, std::string::npos);
  const std::string call_text = result.kernel.substr(call_pos, call_end - call_pos);
  EXPECT_EQ(call_text.find("_loop_size"), std::string::npos)
      << "post-reduce fused group must use per-tile element count, not whole-core loop size.";
  EXPECT_NE(call_text.find(")) * "), std::string::npos)
      << "per-tile offset must be (block_dim_offset + Tb) * tile element count.";
}

TEST(IndirectLoadCodegenFusedGroupTest, FusedThreadTierComesFromSingleSourcePlan) {
  // [单一真值源·线程档] 生成代码的 kMaxThreadTier 与 schedule 侧发射计划写入的
  // merge_info.max_thread_tier 完全一致（== SimtFusedThreadTier(merge_info.demand)，
  // demand 为选定形态的峰值模型结果）——codegen 只做平台上限裁剪、不重算（旧 sum
  // 公式重算会把峰值模型提升的档位静默压回，见 TierNotClampedByLegacyModel）。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("fused_group_tier_source_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32},
                          {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexDualGatherGraph());
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  const af::AscNodePtr fused_primary = [](ascir::FusedScheduledResult &result) {
    for (const auto &candidates : result.node_idx_to_scheduled_results) {
      for (const auto &candidate : candidates) {
        for (const auto &group : candidate.schedule_groups) {
          for (const auto &impl_graph : group.impl_graphs) {
            const auto indirect_load = ascgen_utils::indirect_load::FindIndirectLoadNode(impl_graph);
            if (indirect_load != nullptr && ascgen_utils::indirect_load::IsSimtFusedPrimary(indirect_load)) {
              return indirect_load;
            }
          }
        }
      }
    }
    return static_cast<af::AscNodePtr>(nullptr);
  }(scheduled_result);
  ASSERT_NE(fused_primary, nullptr) << "bare dual gather should keep the fused SIMT candidate.";
  const auto merge_info = ascgen_utils::indirect_load::GetSimtFusedMergeInfo(fused_primary);
  EXPECT_TRUE(merge_info.peak_model);
  EXPECT_EQ(merge_info.max_thread_tier, ascgen_utils::indirect_load::SimtFusedThreadTier(merge_info.demand));

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  ASSERT_NE(result.kernel.find("// IndirectLoad SIMT Fused"), std::string::npos);
  const std::string tier_text = "kMaxThreadTier = " + std::to_string(merge_info.max_thread_tier) + "U";
  EXPECT_NE(result.kernel.find(tier_text), std::string::npos)
      << "generated kMaxThreadTier must equal the schedule-side plan (single source of truth).";
}

TEST(IndirectLoadCodegenFusedGroupTest, Form1LongBroadcastChainFoldsToRegisterMergeThroughFullPipeline) {
  // [形态 1·全管线真实归宿] 无 Reduce + 38 节点 Broadcast 长链经完整优化栈：
  // RedundantBroadcastEliminatePass 折叠视图一致的 Broadcast(Broadcast)（标量头受
  // IsScalarLikeProducer 保护存活），E 收缩 → L2 峰值可行 → 候选保持寄存器归并
  // （register_merge=true，链在 fused evaluator 内以标量表达式折叠发射），全管线
  // Optimizer::Optimize → Codegen::Generate SUCCESS。L2→L3 压力降级（E=38 → L2=147
  // 超配额）的产物级覆盖在生成侧直测（DualGatherL2DegradesToL3AndResetsChainRoles /
  // SimtSeedingAfterPlanMatchesRoleFinalState，不经优化栈）——全管线下无法用合成链
  // 稳定驱动降级：冗余 Broadcast 链被 pass 折叠，不可折叠的真实计算长链（Abs/Neg
  // 交替，E=38）进入调度后融合候选被静默淘汰（无告警无错误，由 SK/SIMD 兜底承接），
  // 两者均为管线对合成图的合法行为；生产降级由真实长链触发。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("fused_group_form1_full_pipeline_codegen_ut_host",
                          {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32}, {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexDualGatherGraph(false, false, true));
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  const af::AscNodePtr fused_primary = [](ascir::FusedScheduledResult &result) {
    for (const auto &candidates : result.node_idx_to_scheduled_results) {
      for (const auto &candidate : candidates) {
        for (const auto &group : candidate.schedule_groups) {
          for (const auto &impl_graph : group.impl_graphs) {
            const auto indirect_load = ascgen_utils::indirect_load::FindIndirectLoadNode(impl_graph);
            if (indirect_load != nullptr && ascgen_utils::indirect_load::IsSimtFusedPrimary(indirect_load)) {
              return indirect_load;
            }
          }
        }
      }
    }
    return static_cast<af::AscNodePtr>(nullptr);
  }(scheduled_result);
  ASSERT_NE(fused_primary, nullptr) << "form-1 fused candidate should survive the full optimize stack.";
  const auto merge_info = ascgen_utils::indirect_load::GetSimtFusedMergeInfo(fused_primary);
  EXPECT_TRUE(merge_info.l2_structural);
  EXPECT_TRUE(merge_info.register_merge) << "folded chain (E=1) keeps L2 register merge feasible.";

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  ASSERT_NE(result.kernel.find("// IndirectLoad SIMT Fused"), std::string::npos);
  EXPECT_NE(result.kernel.find("register merge"), std::string::npos)
      << "L2 candidate must emit the register-merge fused kernel marker.";
}

}  // namespace

TEST(IndirectLoadCodegenFusedGroupTest, HoistPrefersFusedPrimaryWhenMemberPrecedesPrimary) {
  // [hoist 点 primary 优先] 多 gather 水平融合的循环树 DFS 序中非 primary 成员可先于
  // primary 出现（baize gather_fusion_095/096/026/132 实测形态）：通用查找选中成员时其
  // Generate 仅输出注释，evaluator_owns_output 判“非 primary”为 true 触发提前 return，
  // primary 的 fused 调用与输出链全部丢失（空内核）。本用例构造成员建图序反转
  // （primary 为后建的 IL_1）、add 左操作数挂在先建成员 IL_0 链上：正向锁“成员建图/组
  // 标记顺序不影响融合发射（fused 调用 + 寄存器归并形态不变）”，并覆盖提升选择
  // 新增的可提升谓词与同组名表归属校验不误伤正常路径；DFS 序成员先于 primary 的
  // 问题本身由板级 baize 回归（gather_fusion_095/096/026/132）锁定。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("fused_group_member_first_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32},
                          {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexDualGatherGraph(false, false, false, true));
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  EXPECT_NE(result.kernel.find("// IndirectLoad SIMT Fused"), std::string::npos)
      << "member-before-primary order must still hoist the fused primary invocation.";
  EXPECT_NE(result.kernel.find("register merge"), std::string::npos);
  const auto call_pos = result.kernel.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx");
  ASSERT_NE(call_pos, std::string::npos);
}
