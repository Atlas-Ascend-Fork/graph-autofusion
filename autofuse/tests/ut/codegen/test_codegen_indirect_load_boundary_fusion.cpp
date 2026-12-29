/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// [单 gather 边界化融合·全管线] 输出链含不可标量发射算子（Pow 无 V2 标量实现，
// tc_af_inductor_rand_fuzz_{0002,0014,0030} 的失败算子族）的单 gather 图：SIMT 候选
// 不再因发射期断言失败而回落 SIMD 全量驻留（大表 UB 超限 → afError），而是降级为
// 边界化形态——SIMT 只做 gather（value 逐 tile 写 UB 局部目标），Pow 链以普通 VF
// 代码在同一循环迭代内消费。复刻 fuzz 用例的 SIMT 让位形态：行少列宽表（lookup
// extent 4 < 32）使 SIMD 判据不满足，静态大表（4×47360×2B ≈ 370KB > 256KB UB）
// 使 SIMD 全量驻留不可行，SIMT 候选胜出。
#include <gtest/gtest.h>

#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "ascir_ops.h"
#include "codegen.h"
#include "common/platform_context.h"
#include "fusion/autofuse_attrs.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_simt_group.h"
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

// kFusedAscBackend 管线的宿主图包装（同 test_codegen_indirect_load_fused_group）：
// Data 输入 + AscBackend 节点 + Output，子图经 AutoFuseAttrs::SetAscGraph 挂载。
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

// 单 gather 边界化形态图：value 表 [4, 47360]（行少列宽，lookup extent 4 < 32 → SIMD
// 判据不满足；4×47360×2B ≈ 370KB > 256KB UB → SIMD 全量驻留不可行）、index/output
// [8, 64]、IL(axis=0) → Pow（标量指数 2 经 Broadcast 物化）→ Store。
// 统一设置节点的 schedule 轴与输出视图（axis / repeats / strides），避免逐节点重复四行。
template <typename OpT>
void SetView(OpT &op, const std::vector<af::AxisId> &axes, const std::vector<af::Expression> &repeats,
             const std::vector<af::Expression> &strides) {
  op.attr.sched.axis = axes;
  *op.y.axis = axes;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
}

// 输出链：IL(axis=0) → Pow（标量指数 2 经 Broadcast 物化）→ Store → Output。
void AddBoundaryFusionPowChain(af::AscGraph &graph, const af::Expression &table_rows, const af::AscOpOutput &value,
                               const af::AscOpOutput &index, const std::vector<af::AxisId> &out_axes,
                               const std::vector<af::Expression> &out_repeats,
                               const std::vector<af::Expression> &out_strides) {
  af::ascir_op::IndirectLoad indirect_load("indirect_load");
  graph.AddNode(indirect_load);
  indirect_load.x1 = value;
  indirect_load.x2 = index;
  indirect_load.ir_attr.SetAxis(0L);
  indirect_load.ir_attr.SetNegative_index_support(true);
  indirect_load.ir_attr.SetNeed_check_bound(true);
  indirect_load.ir_attr.SetMax(table_rows);
  indirect_load.y.dtype = ge::DT_FLOAT16;
  SetView(indirect_load, out_axes, out_repeats, out_strides);

  af::ascir_op::Scalar pow_exp("pow_exp", graph);
  // 指数取 5：PowEquivSubstitutionPass 仅替换 0/±0.5/±1/±2/3/4 次幂（替换后为可标量
  // 折叠的 Mul 等，判定不触发）；5 次幂存活到调度期，复刻 fuzz 的 pow 输出链形态。
  pow_exp.ir_attr.SetValue("5");
  pow_exp.y.dtype = ge::DT_FLOAT16;
  af::ascir_op::Broadcast pow_exp_brc("pow_exp_brc");
  graph.AddNode(pow_exp_brc);
  pow_exp_brc.x = pow_exp.y;
  pow_exp_brc.y.dtype = ge::DT_FLOAT16;
  SetView(pow_exp_brc, out_axes, out_repeats, out_strides);

  af::ascir_op::Pow pow("pow");
  graph.AddNode(pow);
  pow.x1 = indirect_load.y;
  pow.x2 = pow_exp_brc.y;
  pow.y.dtype = ge::DT_FLOAT16;
  SetView(pow, out_axes, out_repeats, out_strides);

  af::ascir_op::Store store("store");
  graph.AddNode(store);
  store.x = pow.y;
  store.y.dtype = ge::DT_FLOAT16;
  SetView(store, out_axes, out_repeats, out_strides);

  af::ascir_op::Output output_node("output");
  graph.AddNode(output_node);
  output_node.ir_attr.SetIndex(0);
  output_node.x = store.y;
  output_node.y.dtype = ge::DT_FLOAT16;
}

std::shared_ptr<af::AscGraph> BuildBoundaryFusionGraph() {
  auto graph = std::make_shared<af::AscGraph>("boundary_fusion_codegen_ut_graph");
  const af::Expression table_rows = graph->CreateSizeVar(4L);
  const af::Expression table_width = graph->CreateSizeVar(47360L);
  const af::Expression out_rows = graph->CreateSizeVar(8L);
  const af::Expression out_width = graph->CreateSizeVar(64L);
  const auto table_axis0 = graph->CreateAxis("table0", table_rows);
  const auto table_axis1 = graph->CreateAxis("table1", table_width);
  const auto out_axis0 = graph->CreateAxis("out0", out_rows);
  const auto out_axis1 = graph->CreateAxis("out1", out_width);
  const std::vector<af::AxisId> table_axes = {table_axis0.id, table_axis1.id};
  const std::vector<af::AxisId> out_axes = {out_axis0.id, out_axis1.id};
  const std::vector<af::Expression> table_repeats = {table_rows, table_width};
  const std::vector<af::Expression> table_strides = {table_width, af::ops::One};
  const std::vector<af::Expression> out_repeats = {out_rows, out_width};
  const std::vector<af::Expression> out_strides = {out_width, af::ops::One};

  af::ascir_op::Data x("x", *graph);
  x.ir_attr.SetIndex(0);
  x.y.dtype = ge::DT_FLOAT16;
  SetView(x, table_axes, table_repeats, table_strides);
  af::ascir_op::Load input_load("input_load");
  graph->AddNode(input_load);
  input_load.x = x.y;
  input_load.y.dtype = ge::DT_FLOAT16;
  SetView(input_load, table_axes, table_repeats, table_strides);

  af::ascir_op::Data index("index", *graph);
  index.ir_attr.SetIndex(1);
  index.y.dtype = ge::DT_INT32;
  SetView(index, out_axes, out_repeats, out_strides);
  af::ascir_op::Load index_load("index_load");
  graph->AddNode(index_load);
  index_load.x = index.y;
  index_load.y.dtype = ge::DT_INT32;
  SetView(index_load, out_axes, out_repeats, out_strides);

  AddBoundaryFusionPowChain(*graph, table_rows, input_load.y, index_load.y, out_axes, out_repeats, out_strides);
  return graph;
}

// [fuzz 0002 精确复刻] 依据 fuzz graph code dump 逐节点重建：
// data(int64, idx=0) → load([4,1]/strides[1,0]) → broadcast([4,47360]) ─┐
// data1(f32, idx=1) → load1([4,47360]) ────────────────────────────────┴→ indirectload
// (axis=0, neg, bound, max=4, f32 [4,47360]) → reciprocal → fmod ← broadcast2 ← broadcast1
// ← scalar('1.71') → store → output(f32)。全链 fp32、index data-dependent（GM load 后
// broadcast）、fmod 右操作数双级 Broadcast——三条形态均与简化 UT 图不同。
// 输出链：IL → Reciprocal → Fmod（右操作数 scalar → 双级 Broadcast）→ Store → Output。
// fmod 右操作数：scalar('1.71') → broadcast1([4,1]) → broadcast2([4,47360])，末端接到 fmod.x2。
// 注意不能返回 AscOpOutput（局部 op 析构后即悬空），必须在算子存活的作用域内完成接线。
void AddBoundaryFusionFmodRhs(af::AscGraph &graph, const std::vector<af::AxisId> &axes,
                              const std::vector<af::Expression> &full_repeats,
                              const std::vector<af::Expression> &full_strides,
                              const std::vector<af::Expression> &row_repeats,
                              const std::vector<af::Expression> &row_strides, af::ascir_op::Fmod &fmod) {
  af::ascir_op::Scalar fmod_rhs("fmod_rhs", graph);
  fmod_rhs.ir_attr.SetValue("1.71");
  fmod_rhs.y.dtype = ge::DT_FLOAT;
  af::ascir_op::Broadcast fmod_rhs_brc1("fmod_rhs_brc1");
  graph.AddNode(fmod_rhs_brc1);
  fmod_rhs_brc1.x = fmod_rhs.y;
  fmod_rhs_brc1.y.dtype = ge::DT_FLOAT;
  SetView(fmod_rhs_brc1, axes, row_repeats, row_strides);
  af::ascir_op::Broadcast fmod_rhs_brc2("fmod_rhs_brc2");
  graph.AddNode(fmod_rhs_brc2);
  fmod_rhs_brc2.x = fmod_rhs_brc1.y;
  fmod_rhs_brc2.y.dtype = ge::DT_FLOAT;
  SetView(fmod_rhs_brc2, axes, full_repeats, full_strides);
  fmod.x2 = fmod_rhs_brc2.y;
}

void AddBoundaryFusionFmodOutputChain(af::AscGraph &graph, const af::Expression &out_rows, const af::AscOpOutput &table,
                                      const af::AscOpOutput &index, const std::vector<af::AxisId> &axes,
                                      const std::vector<af::Expression> &full_repeats,
                                      const std::vector<af::Expression> &full_strides,
                                      const std::vector<af::Expression> &row_repeats,
                                      const std::vector<af::Expression> &row_strides) {
  af::ascir_op::IndirectLoad indirect_load("indirect_load");
  graph.AddNode(indirect_load);
  indirect_load.x1 = table;
  indirect_load.x2 = index;
  indirect_load.ir_attr.SetAxis(0L);
  indirect_load.ir_attr.SetNegative_index_support(true);
  indirect_load.ir_attr.SetNeed_check_bound(true);
  indirect_load.ir_attr.SetMax(out_rows);
  indirect_load.y.dtype = ge::DT_FLOAT;
  SetView(indirect_load, axes, full_repeats, full_strides);

  af::ascir_op::Reciprocal reciprocal("reciprocal");
  graph.AddNode(reciprocal);
  reciprocal.x = indirect_load.y;
  reciprocal.y.dtype = ge::DT_FLOAT;
  SetView(reciprocal, axes, full_repeats, full_strides);

  af::ascir_op::Fmod fmod("fmod");
  graph.AddNode(fmod);
  fmod.x1 = reciprocal.y;
  AddBoundaryFusionFmodRhs(graph, axes, full_repeats, full_strides, row_repeats, row_strides, fmod);
  fmod.y.dtype = ge::DT_FLOAT;
  SetView(fmod, axes, full_repeats, full_strides);

  af::ascir_op::Store store("store");
  graph.AddNode(store);
  store.x = fmod.y;
  store.y.dtype = ge::DT_FLOAT;
  SetView(store, axes, full_repeats, full_strides);

  af::ascir_op::Output output_node("output");
  graph.AddNode(output_node);
  output_node.ir_attr.SetIndex(0);
  output_node.x = store.y;
  output_node.y.dtype = ge::DT_FLOAT;
}

std::shared_ptr<af::AscGraph> BuildBoundaryFusionFmodGraph() {
  auto graph = std::make_shared<af::AscGraph>("boundary_fusion_fmod_ut_graph");
  const af::Expression out_rows = graph->CreateSizeVar(4L);
  const af::Expression out_cols = graph->CreateSizeVar(47360L);
  const auto axis0 = graph->CreateAxis("a0", out_rows);
  const auto axis1 = graph->CreateAxis("a1", out_cols);
  const std::vector<af::AxisId> axes = {axis0.id, axis1.id};
  const std::vector<af::Expression> full_repeats = {out_rows, out_cols};
  const std::vector<af::Expression> full_strides = {out_cols, af::ops::One};
  const std::vector<af::Expression> row_repeats = {out_rows, af::ops::One};
  const std::vector<af::Expression> row_strides = {af::ops::One, af::ops::Zero};

  // index 链：int64 GM load（[4,1]，a1 轴 stride 0）后 broadcast 成 [4,47360]。
  af::ascir_op::Data index_data("index_data", *graph);
  index_data.ir_attr.SetIndex(0);
  index_data.y.dtype = ge::DT_INT64;
  SetView(index_data, axes, row_repeats, row_strides);
  af::ascir_op::Load index_load("index_load");
  graph->AddNode(index_load);
  index_load.x = index_data.y;
  index_load.y.dtype = ge::DT_INT64;
  SetView(index_load, axes, row_repeats, row_strides);
  af::ascir_op::Broadcast index_brc("index_brc");
  graph->AddNode(index_brc);
  index_brc.x = index_load.y;
  index_brc.y.dtype = ge::DT_INT64;
  SetView(index_brc, axes, full_repeats, full_strides);

  // value 表：f32 [4,47360]。
  af::ascir_op::Data table_data("table_data", *graph);
  table_data.ir_attr.SetIndex(1);
  table_data.y.dtype = ge::DT_FLOAT;
  SetView(table_data, axes, full_repeats, full_strides);
  af::ascir_op::Load table_load("table_load");
  graph->AddNode(table_load);
  table_load.x = table_data.y;
  table_load.y.dtype = ge::DT_FLOAT;
  SetView(table_load, axes, full_repeats, full_strides);

  AddBoundaryFusionFmodOutputChain(*graph, out_rows, table_load.y, index_brc.y, axes, full_repeats, full_strides,
                                   row_repeats, row_strides);
  return graph;
}

// 调度结果中是否存在携带边界化标记的 SIMT 候选（逐层展开以避免深嵌套扫描）。
template <typename GroupT>
bool HasBoundaryFusionSimtInGroup(const GroupT &group) {
  for (const auto &impl_graph : group.impl_graphs) {
    const auto indirect_load = ascgen_utils::indirect_load::FindIndirectLoadNode(impl_graph);
    if (indirect_load != nullptr &&
        ascir::GetTemplateIdOrDefault(*indirect_load) == ascir::TemplateId::kIndirectLoadSimt &&
        ascgen_utils::indirect_load::IsSimtBoundaryFusion(indirect_load)) {
      return true;
    }
  }
  return false;
}

template <typename CandidateT>
bool HasBoundaryFusionSimtInCandidate(const CandidateT &candidate) {
  for (const auto &group : candidate.schedule_groups) {
    if (HasBoundaryFusionSimtInGroup(group)) {
      return true;
    }
  }
  return false;
}

template <typename ResultT>
bool HasBoundaryFusionSimtCandidate(const ResultT &scheduled_result) {
  for (const auto &candidates : scheduled_result.node_idx_to_scheduled_results) {
    for (const auto &candidate : candidates) {
      if (HasBoundaryFusionSimtInCandidate(candidate)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

// [边界化·全管线] 修复前该图在 SIMT 候选的标量求值器发射处断言失败（Pow 无 V2 标量
// 实现）回落 SIMD 全量驻留（370KB > 256KB UB）后 afError；修复后 SIMT 候选携带
// 边界化标记（gather-only），Pow 链以普通 VF 代码发射，整条 Optimize → Codegen
// 管线 SUCCESS。形态断言：SIMT 调用逐 tile（不含整核 loop_size 实参）、value 写
// UB 局部目标（__ubuf__ 目标）、Pow 走向量发射（power API 头被收集）。
TEST(IndirectLoadCodegenBoundaryFusionTest, GeneratesBoundaryFusedSimtKernelWithVfPowChain) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("boundary_fusion_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_INT32}, {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildBoundaryFusionGraph());
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  // SIMT 候选存在且携带边界化标记（gather-only：输出链交普通 VF）。
  ASSERT_TRUE(HasBoundaryFusionSimtCandidate(scheduled_result))
      << "SIMT candidate with boundary fusion marker must survive scheduling.";

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);

  // SIMT gather 调用存在（单 gather 非 fused）。
  const auto call_pos = result.kernel.find("AscendC::IndirectLoadSimt<");
  ASSERT_NE(call_pos, std::string::npos) << "boundary fusion must keep the SIMT gather invocation.";
  const auto call_end = result.kernel.find(");", call_pos);
  ASSERT_NE(call_end, std::string::npos);
  const std::string call_text = result.kernel.substr(call_pos, call_end - call_pos);
  // 逐 tile 形态：整核 <Tb>_loop_size 实参不得出现（loop_size 是 local target 缺席时
  // 裸 gather/提升形态的专属实参）。
  EXPECT_EQ(call_text.find("_loop_size"), std::string::npos)
      << "boundary fusion must use per-tile element count, not whole-core loop size.";
  // value 写 UB 局部目标（区别于 GM 直写目标）。
  EXPECT_NE(call_text.find("(__ubuf__ "), std::string::npos)
      << "boundary fusion must write the value tensor to a UB local target.";
  // Pow 链以普通 VF 代码发射：power API 头被收集（SIMT 折叠路径不会收集 VF 算子头）。
  EXPECT_NE(result.kernel.find("power.h"), std::string::npos)
      << "the pow chain must be emitted as ordinary vector code.";
}

// [fuzz 0002 复刻·全管线] IL → Reciprocal → Fmod ← Broadcast(Scalar) → Store。fuzz 0002
// 在该形态上报 "Optimize fail"（Autofuser::schedule 内 Optimize 返回非零，第二候选
// 的图重建在 Fmod 节点处静默失败）。本测试先锁定 Optimize SUCCESS，再验证边界化
// SIMT 存活与 Fmod 链的普通 VF 发射。
TEST(IndirectLoadCodegenBoundaryFusionTest, GeneratesBoundaryFusedSimtKernelWithVfFmodChain) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("boundary_fusion_fmod_ut_host", {ge::DT_INT64, ge::DT_FLOAT}, {ge::DT_FLOAT});
  const auto graph = backend.Finalize(BuildBoundaryFusionFmodGraph());
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS)
      << "repro of fuzz 0002: Optimize must succeed for the reciprocal+fmod output chain.";

  ASSERT_TRUE(HasBoundaryFusionSimtCandidate(scheduled_result))
      << "SIMT candidate with boundary fusion marker must survive scheduling.";

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);

  EXPECT_NE(result.kernel.find("AscendC::IndirectLoadSimt<"), std::string::npos)
      << "boundary fusion must keep the SIMT gather invocation.";
  // Fmod 链以普通 VF 代码发射（SIMT 折叠路径不发射 VF 算子调用）。
  EXPECT_NE(result.kernel.find("Fmod"), std::string::npos) << "the fmod chain must be emitted as ordinary vector code.";
}

// [post-Reduce 尾链直接消费 IL value·全管线] T5 RMSNorm 片段复刻（fp32/int64，表
// [32128,4096]、输出 [11,4096]、权重 [4096]）：IL → Store(输出0)；IL → Mul(IL,IL) →
// Sum(尾轴) → /4096 → +eps → Rsqrt → Mul1(IL, rsqrt) → Mul2(权重广播) → Store1(输出1)。
// 修复前：经典 post-Reduce 把 IL 输出 id 重定向到 square 输出 buffer，尾链读到
// value²（且该 buffer 被原地 AR 归约踩写）——T5 精度回归。修复后：边界化形态，
// SIMT 只写 value，square/归约/尾链全部为普通向量代码。
struct ValueTailViews {
  std::vector<af::AxisId> table_axes;
  std::vector<af::AxisId> out_axes;
  std::vector<af::Expression> table_repeats;
  std::vector<af::Expression> table_strides;
  std::vector<af::Expression> out_repeats;
  std::vector<af::Expression> out_strides;
  std::vector<af::Expression> row_repeats;
  std::vector<af::Expression> row_strides;
  std::vector<af::Expression> weight_repeats;
  std::vector<af::Expression> weight_strides;
  af::Expression table_rows;
};

ValueTailViews CreateValueTailViews(af::AscGraph &graph) {
  ValueTailViews views;
  views.table_rows = graph.CreateSizeVar(32128L);
  const af::Expression table_width = graph.CreateSizeVar(4096L);
  const af::Expression out_rows = graph.CreateSizeVar(11L);
  const af::Expression out_width = graph.CreateSizeVar(4096L);
  const af::Expression weight_width = graph.CreateSizeVar(4096L);
  const auto t0 = graph.CreateAxis("t0", views.table_rows);
  const auto t1 = graph.CreateAxis("t1", table_width);
  const auto o0 = graph.CreateAxis("o0", out_rows);
  const auto o1 = graph.CreateAxis("o1", out_width);
  (void)graph.CreateAxis("w1", weight_width);
  views.table_axes = {t0.id, t1.id};
  views.out_axes = {o0.id, o1.id};
  views.table_repeats = {views.table_rows, table_width};
  views.table_strides = {table_width, af::ops::One};
  views.out_repeats = {out_rows, out_width};
  views.out_strides = {out_width, af::ops::One};
  views.row_repeats = {out_rows, af::ops::One};
  views.row_strides = {af::ops::One, af::ops::Zero};
  views.weight_repeats = {af::ops::One, weight_width};
  views.weight_strides = {af::ops::Zero, af::ops::One};
  return views;
}

// 索引链与 gather 主体。indirect_load 由调用方声明保活（AscOpOutput 不可跨作用域返回）。
void AddValueTailGather(af::AscGraph &graph, const ValueTailViews &views, af::ascir_op::IndirectLoad &indirect_load) {
  af::ascir_op::Data x("x", graph);
  x.ir_attr.SetIndex(0);
  x.y.dtype = ge::DT_FLOAT;
  SetView(x, views.table_axes, views.table_repeats, views.table_strides);
  af::ascir_op::Load input_load("input_load");
  graph.AddNode(input_load);
  input_load.x = x.y;
  input_load.y.dtype = ge::DT_FLOAT;
  SetView(input_load, views.table_axes, views.table_repeats, views.table_strides);
  af::ascir_op::Data index("index", graph);
  index.ir_attr.SetIndex(1);
  index.y.dtype = ge::DT_INT64;
  SetView(index, views.out_axes, views.row_repeats, views.row_strides);
  af::ascir_op::Load index_load("index_load");
  graph.AddNode(index_load);
  index_load.x = index.y;
  index_load.y.dtype = ge::DT_INT64;
  SetView(index_load, views.out_axes, views.row_repeats, views.row_strides);
  af::ascir_op::Broadcast index_brc("index_brc");
  graph.AddNode(index_brc);
  index_brc.x = index_load.y;
  index_brc.y.dtype = ge::DT_INT64;
  SetView(index_brc, views.out_axes, views.out_repeats, views.out_strides);
  graph.AddNode(indirect_load);
  indirect_load.x1 = input_load.y;
  indirect_load.x2 = index_brc.y;
  indirect_load.ir_attr.SetAxis(0L);
  indirect_load.ir_attr.SetNegative_index_support(true);
  indirect_load.ir_attr.SetNeed_check_bound(true);
  indirect_load.ir_attr.SetMax(views.table_rows);
  indirect_load.y.dtype = ge::DT_FLOAT;
  SetView(indirect_load, views.out_axes, views.out_repeats, views.out_strides);
}

// IL value 的直接物化输出：Store(输出0)。
void AddValueTailValueStore(af::AscGraph &graph, const ValueTailViews &views,
                            af::ascir_op::IndirectLoad &indirect_load) {
  af::ascir_op::Store il_store("il_store");
  graph.AddNode(il_store);
  il_store.x = indirect_load.y;
  il_store.y.dtype = ge::DT_FLOAT;
  SetView(il_store, views.out_axes, views.out_repeats, views.out_strides);
  af::ascir_op::Output il_output("output0");
  graph.AddNode(il_output);
  il_output.x = il_store.y;
  il_output.ir_attr.SetIndex(0);
  il_output.y.dtype = ge::DT_FLOAT;
}

// 常量标量沿行/满秩两级广播展开（复刻前端物化形态）。
void AddValueTailScalarBroadcast(af::AscGraph &graph, const ValueTailViews &views, const char *name, const char *value,
                                 af::ascir_op::Broadcast &full) {
  af::ascir_op::Scalar scalar(name, graph);
  scalar.ir_attr.SetValue(value);
  scalar.y.dtype = ge::DT_FLOAT;
  const std::string row_name = std::string(name) + "_row";
  af::ascir_op::Broadcast row(row_name.c_str());
  graph.AddNode(row);
  row.x = scalar.y;
  row.y.dtype = ge::DT_FLOAT;
  SetView(row, views.out_axes, views.row_repeats, views.row_strides);
  graph.AddNode(full);
  full.x = row.y;
  full.y.dtype = ge::DT_FLOAT;
  SetView(full, views.out_axes, views.out_repeats, views.out_strides);
}

// 归约统计与归一化 scale：Mul(IL,IL) → Sum(尾轴) → /4096 → +eps → Rsqrt。
void AddValueTailReduceScale(af::AscGraph &graph, const ValueTailViews &views,
                             af::ascir_op::IndirectLoad &indirect_load, af::ascir_op::Rsqrt &scale_rsqrt) {
  af::ascir_op::Mul square("square");
  graph.AddNode(square);
  square.x1 = indirect_load.y;
  square.x2 = indirect_load.y;
  square.y.dtype = ge::DT_FLOAT;
  SetView(square, views.out_axes, views.out_repeats, views.out_strides);
  af::ascir_op::Sum sum("sum");
  graph.AddNode(sum);
  sum.x = square.y;
  sum.y.dtype = ge::DT_FLOAT;
  SetView(sum, views.out_axes, views.row_repeats, views.row_strides);
  af::ascir_op::Broadcast sum_brc("sum_brc");
  graph.AddNode(sum_brc);
  sum_brc.x = sum.y;
  sum_brc.y.dtype = ge::DT_FLOAT;
  SetView(sum_brc, views.out_axes, views.out_repeats, views.out_strides);
  af::ascir_op::Broadcast width_brc("width_brc");
  AddValueTailScalarBroadcast(graph, views, "mean_width", "4096.0", width_brc);
  af::ascir_op::TrueDiv mean_div("mean_div");
  graph.AddNode(mean_div);
  mean_div.x1 = sum_brc.y;
  mean_div.x2 = width_brc.y;
  mean_div.y.dtype = ge::DT_FLOAT;
  SetView(mean_div, views.out_axes, views.out_repeats, views.out_strides);
  af::ascir_op::Broadcast eps_brc("eps_brc");
  AddValueTailScalarBroadcast(graph, views, "eps", "1e-06", eps_brc);
  af::ascir_op::Add mean_add("mean_add");
  graph.AddNode(mean_add);
  mean_add.x1 = mean_div.y;
  mean_add.x2 = eps_brc.y;
  mean_add.y.dtype = ge::DT_FLOAT;
  SetView(mean_add, views.out_axes, views.out_repeats, views.out_strides);
  graph.AddNode(scale_rsqrt);
  scale_rsqrt.x = mean_add.y;
  scale_rsqrt.y.dtype = ge::DT_FLOAT;
  SetView(scale_rsqrt, views.out_axes, views.out_repeats, views.out_strides);
}

// 归一化尾链：Mul1(IL value, scale) → Mul2(权重广播) → Store(输出1)。
void AddValueTailWeightedOutput(af::AscGraph &graph, const ValueTailViews &views,
                                af::ascir_op::IndirectLoad &indirect_load, af::ascir_op::Rsqrt &scale_rsqrt) {
  af::ascir_op::Data weight("weight", graph);
  weight.ir_attr.SetIndex(2);
  weight.y.dtype = ge::DT_FLOAT;
  SetView(weight, views.out_axes, views.weight_repeats, views.weight_strides);
  af::ascir_op::Load weight_load("weight_load");
  graph.AddNode(weight_load);
  weight_load.x = weight.y;
  weight_load.y.dtype = ge::DT_FLOAT;
  SetView(weight_load, views.out_axes, views.weight_repeats, views.weight_strides);
  af::ascir_op::Broadcast weight_brc("weight_brc");
  graph.AddNode(weight_brc);
  weight_brc.x = weight_load.y;
  weight_brc.y.dtype = ge::DT_FLOAT;
  SetView(weight_brc, views.out_axes, views.out_repeats, views.out_strides);
  af::ascir_op::Mul tail_mul("tail_mul");
  graph.AddNode(tail_mul);
  tail_mul.x1 = indirect_load.y;
  tail_mul.x2 = scale_rsqrt.y;
  tail_mul.y.dtype = ge::DT_FLOAT;
  SetView(tail_mul, views.out_axes, views.out_repeats, views.out_strides);
  af::ascir_op::Mul weighted("weighted");
  graph.AddNode(weighted);
  weighted.x1 = weight_brc.y;
  weighted.x2 = tail_mul.y;
  weighted.y.dtype = ge::DT_FLOAT;
  SetView(weighted, views.out_axes, views.out_repeats, views.out_strides);
  af::ascir_op::Store store1("store1");
  graph.AddNode(store1);
  store1.x = weighted.y;
  store1.y.dtype = ge::DT_FLOAT;
  SetView(store1, views.out_axes, views.out_repeats, views.out_strides);
  af::ascir_op::Output tail_output("output1");
  graph.AddNode(tail_output);
  tail_output.x = store1.y;
  tail_output.ir_attr.SetIndex(1);
  tail_output.y.dtype = ge::DT_FLOAT;
}

std::shared_ptr<af::AscGraph> BuildPostReduceValueTailGraph() {
  auto graph = std::make_shared<af::AscGraph>("boundary_fusion_value_tail_ut_graph");
  const auto views = CreateValueTailViews(*graph);
  // 跨链连接的算子由本函数声明并保活（AscOpOutput 不可跨作用域返回）。
  af::ascir_op::IndirectLoad indirect_load("indirect_load");
  af::ascir_op::Rsqrt scale_rsqrt("scale_rsqrt");
  AddValueTailGather(*graph, views, indirect_load);
  AddValueTailValueStore(*graph, views, indirect_load);
  AddValueTailReduceScale(*graph, views, indirect_load, scale_rsqrt);
  AddValueTailWeightedOutput(*graph, views, indirect_load, scale_rsqrt);
  return graph;
}

TEST(IndirectLoadCodegenBoundaryFusionTest, GeneratesBoundaryFusedSimtKernelForPostReduceValueTail) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  AscBackendGraph backend("boundary_fusion_value_tail_host", {ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT},
                          {ge::DT_FLOAT, ge::DT_FLOAT});
  const auto graph = backend.Finalize(BuildPostReduceValueTailGraph());
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);
  ASSERT_TRUE(HasBoundaryFusionSimtCandidate(scheduled_result))
      << "post-Reduce value-tail graphs must demote to boundary fusion.";

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);

  // SIMT body 只写 value（局部目标），不再折叠 value*value。
  EXPECT_NE(result.kernel.find("outputs.output0 = value;"), std::string::npos)
      << "the SIMT evaluator must write the raw value to the UB local target.";
  EXPECT_EQ(result.kernel.find("value * value"), std::string::npos)
      << "the square must not be folded into the SIMT evaluator.";
  // 归约输入由普通向量代码产出：square 以同一 UB buffer 为双源的向量调用发射。
  const std::regex square_call(R"(\w+\((local_\d+)\[[0-9]+\], (local_\d+)\[[0-9]+\], \2\[[0-9]+\])");
  EXPECT_TRUE(std::regex_search(result.kernel, square_call))
      << "the square must be emitted as a vector op reading the value buffer twice.";
  EXPECT_NE(result.kernel.find("ReduceSum"), std::string::npos) << "the reduce must stay in the kernel.";
  // SIMT 调用目标为 UB 局部目标（value tensor），无 GM 直写目标。
  const auto call_pos = result.kernel.find("AscendC::IndirectLoadSimt<");
  ASSERT_NE(call_pos, std::string::npos);
  const auto call_end = result.kernel.find(");", call_pos);
  const std::string call_text = result.kernel.substr(call_pos, call_end - call_pos);
  EXPECT_NE(call_text.find("(__ubuf__ "), std::string::npos);
  EXPECT_EQ(call_text.find("(__gm__ "), std::string::npos);
}

struct PostBroadcastViews {
  std::vector<af::AxisId> axes;
  std::vector<af::Expression> compact_repeats;
  std::vector<af::Expression> compact_strides;
  std::vector<af::Expression> full_repeats;
  std::vector<af::Expression> full_strides;
  std::vector<af::Expression> red_repeats;
  std::vector<af::Expression> red_strides;
};

PostBroadcastViews CreatePostBroadcastViews(af::AscGraph &graph) {
  const af::Expression c128 = graph.CreateSizeVar(128L);
  const af::Expression c4 = graph.CreateSizeVar(4L);
  const af::Expression c8 = graph.CreateSizeVar(8L);
  const auto a0 = graph.CreateAxis("a0", c128);
  const auto a1 = graph.CreateAxis("a1", c4);
  const auto a2 = graph.CreateAxis("a2", c8);
  const af::Expression c32 = graph.CreateSizeVar(32L);
  return {{a0.id, a1.id, a2.id},   {c128, af::ops::One, c8}, {c8, af::ops::Zero, af::ops::One}, {c128, c4, c8},
          {c32, c8, af::ops::One}, {c128, c4, af::ops::One}, {c4, af::ops::One, af::ops::Zero}};
}

void AddCompactBoolGatherAndBroadcast(af::AscGraph &graph, const PostBroadcastViews &v,
                                      af::ascir_op::Broadcast &mask_brc) {
  const af::Expression c50 = graph.CreateSizeVar(50L);
  af::ascir_op::Data idx_data("idx_data", graph);
  idx_data.ir_attr.SetIndex(0);
  idx_data.y.dtype = ge::DT_INT64;
  af::ascir_op::Load idx_load("idx_load");
  graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT64;
  SetView(idx_load, v.axes, v.compact_repeats, v.compact_strides);
  af::ascir_op::Data mask_data("mask_data", graph);
  mask_data.ir_attr.SetIndex(1);
  mask_data.y.dtype = ge::DT_BOOL;
  af::ascir_op::Load mask_load("mask_load");
  graph.AddNode(mask_load);
  mask_load.x = mask_data.y;
  mask_load.y.dtype = ge::DT_BOOL;
  SetView(mask_load, v.axes, {graph.CreateSizeVar(128L), af::ops::One, c50}, {c50, af::ops::Zero, af::ops::One});
  af::ascir_op::IndirectLoad il("indirectload");
  graph.AddNode(il);
  il.x1 = mask_load.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(2L);
  il.ir_attr.SetMax(c50);
  il.y.dtype = ge::DT_BOOL;
  SetView(il, v.axes, v.compact_repeats, v.compact_strides);
  graph.AddNode(mask_brc);
  mask_brc.x = il.y;
  mask_brc.y.dtype = ge::DT_BOOL;
  SetView(mask_brc, v.axes, v.full_repeats, v.full_strides);
}

std::shared_ptr<af::AscGraph> BuildPostBroadcastStoreGraph() {
  auto graph = std::make_shared<af::AscGraph>("post_brc_store_ut_graph");
  const auto v = CreatePostBroadcastViews(*graph);
  af::ascir_op::Broadcast mask_brc("mask_brc");
  AddCompactBoolGatherAndBroadcast(*graph, v, mask_brc);
  af::ascir_op::Store store("store");
  graph->AddNode(store);
  store.x = mask_brc.y;
  store.y.dtype = ge::DT_BOOL;
  SetView(store, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Output out("output");
  graph->AddNode(out);
  out.ir_attr.SetIndex(0);
  out.x = store.y;
  out.y.dtype = ge::DT_BOOL;
  return graph;
}

void AddPostBroadcastSoftmaxTail(af::AscGraph &graph, const PostBroadcastViews &v, af::ascir_op::Where &where_op) {
  af::ascir_op::Max max_op("max_op");
  graph.AddNode(max_op);
  max_op.x = where_op.y;
  max_op.y.dtype = ge::DT_FLOAT;
  SetView(max_op, v.axes, v.red_repeats, v.red_strides);
  af::ascir_op::Broadcast max_brc("max_brc");
  graph.AddNode(max_brc);
  max_brc.x = max_op.y;
  max_brc.y.dtype = ge::DT_FLOAT;
  SetView(max_brc, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Sub sub_op("sub_op");
  graph.AddNode(sub_op);
  sub_op.x1 = where_op.y;
  sub_op.x2 = max_brc.y;
  sub_op.y.dtype = ge::DT_FLOAT;
  SetView(sub_op, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Exp exp_op("exp_op");
  graph.AddNode(exp_op);
  exp_op.x = sub_op.y;
  exp_op.y.dtype = ge::DT_FLOAT;
  SetView(exp_op, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Sum sum_op("sum_op");
  graph.AddNode(sum_op);
  sum_op.x = exp_op.y;
  sum_op.y.dtype = ge::DT_FLOAT;
  SetView(sum_op, v.axes, v.red_repeats, v.red_strides);
  af::ascir_op::Broadcast sum_brc("sum_brc");
  graph.AddNode(sum_brc);
  sum_brc.x = sum_op.y;
  sum_brc.y.dtype = ge::DT_FLOAT;
  SetView(sum_brc, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::TrueDiv div_op("div_op");
  graph.AddNode(div_op);
  div_op.x1 = exp_op.y;
  div_op.x2 = sum_brc.y;
  div_op.y.dtype = ge::DT_FLOAT;
  SetView(div_op, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Store store("store");
  graph.AddNode(store);
  store.x = div_op.y;
  store.y.dtype = ge::DT_FLOAT;
  SetView(store, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Output out("output");
  graph.AddNode(out);
  out.ir_attr.SetIndex(0);
  out.x = store.y;
  out.y.dtype = ge::DT_FLOAT;
}

std::shared_ptr<af::AscGraph> BuildPostBroadcastSoftmaxGraph() {
  auto graph = std::make_shared<af::AscGraph>("post_brc_softmax_ut_graph");
  const auto v = CreatePostBroadcastViews(*graph);
  af::ascir_op::Broadcast mask_brc("mask_brc");
  AddCompactBoolGatherAndBroadcast(*graph, v, mask_brc);
  af::ascir_op::Data scores_data("scores_data", *graph);
  scores_data.ir_attr.SetIndex(2);
  scores_data.y.dtype = ge::DT_FLOAT;
  af::ascir_op::Load scores_load("scores_load");
  graph->AddNode(scores_load);
  scores_load.x = scores_data.y;
  scores_load.y.dtype = ge::DT_FLOAT;
  SetView(scores_load, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Scalar pad_scalar("pad_scalar", *graph);
  pad_scalar.ir_attr.SetValue("-4294967296.0");
  pad_scalar.y.dtype = ge::DT_FLOAT;
  af::ascir_op::Broadcast pad_brc("pad_brc");
  graph->AddNode(pad_brc);
  pad_brc.x = pad_scalar.y;
  pad_brc.y.dtype = ge::DT_FLOAT;
  SetView(pad_brc, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Where where_op("where_op");
  graph->AddNode(where_op);
  where_op.x1 = mask_brc.y;
  where_op.x2 = scores_load.y;
  where_op.x3 = pad_brc.y;
  where_op.y.dtype = ge::DT_FLOAT;
  SetView(where_op, v.axes, v.full_repeats, v.full_strides);
  AddPostBroadcastSoftmaxTail(*graph, v, where_op);
  return graph;
}

TEST(IndirectLoadCodegenBoundaryFusionTest, GeneratesBoundaryFusedSimtKernelForPostBroadcastStore) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  AscBackendGraph backend("post_brc_store_host", {ge::DT_INT64, ge::DT_BOOL}, {ge::DT_BOOL});
  const auto graph = backend.Finalize(BuildPostBroadcastStoreGraph());
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);
  ASSERT_TRUE(HasBoundaryFusionSimtCandidate(scheduled_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  const auto call_pos = result.kernel.find("AscendC::IndirectLoadSimt<");
  ASSERT_NE(call_pos, std::string::npos);
  const auto call_end = result.kernel.find(");", call_pos);
  const std::string call_text = result.kernel.substr(call_pos, call_end - call_pos);
  EXPECT_NE(call_text.find("(__ubuf__ "), std::string::npos);
  EXPECT_EQ(call_text.find("(__gm__ "), std::string::npos);
}

TEST(IndirectLoadCodegenBoundaryFusionTest, GeneratesBoundaryFusedSimtKernelForPostBroadcastSoftmax) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  AscBackendGraph backend("post_brc_softmax_host", {ge::DT_INT64, ge::DT_BOOL, ge::DT_FLOAT}, {ge::DT_FLOAT});
  const auto graph = backend.Finalize(BuildPostBroadcastSoftmaxGraph());
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);
  ASSERT_TRUE(HasBoundaryFusionSimtCandidate(scheduled_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  EXPECT_NE(result.kernel.find("outputs.output0 = value;"), std::string::npos);
  EXPECT_EQ(result.kernel.find("* (0)"), std::string::npos);
  const std::regex nonzero_row_write(R"(targets\.output0\[\(local_index / \(8\)\) \* \([1-9][0-9]*\))");
  EXPECT_TRUE(std::regex_search(result.kernel, nonzero_row_write));
  const auto call_pos = result.kernel.find("AscendC::IndirectLoadSimt<");
  ASSERT_NE(call_pos, std::string::npos);
  const auto call_end = result.kernel.find(");", call_pos);
  const std::string call_text = result.kernel.substr(call_pos, call_end - call_pos);
  EXPECT_NE(call_text.find("(__ubuf__ "), std::string::npos);
  EXPECT_EQ(call_text.find("(__gm__ "), std::string::npos);
}

void AddDenseBoolGather(af::AscGraph &graph, const PostBroadcastViews &v, af::ascir_op::IndirectLoad &il) {
  const af::Expression c50 = graph.CreateSizeVar(50L);
  const af::Expression c200 = graph.CreateSizeVar(200L);
  af::ascir_op::Data idx_data("idx_data", graph);
  idx_data.ir_attr.SetIndex(0);
  idx_data.y.dtype = ge::DT_INT64;
  af::ascir_op::Load idx_load("idx_load");
  graph.AddNode(idx_load);
  idx_load.x = idx_data.y;
  idx_load.y.dtype = ge::DT_INT64;
  SetView(idx_load, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Data mask_data("mask_data", graph);
  mask_data.ir_attr.SetIndex(1);
  mask_data.y.dtype = ge::DT_BOOL;
  af::ascir_op::Load mask_load("mask_load");
  graph.AddNode(mask_load);
  mask_load.x = mask_data.y;
  mask_load.y.dtype = ge::DT_BOOL;
  SetView(mask_load, v.axes, {graph.CreateSizeVar(128L), graph.CreateSizeVar(4L), c50}, {c200, c50, af::ops::One});
  graph.AddNode(il);
  il.x1 = mask_load.y;
  il.x2 = idx_load.y;
  il.ir_attr.SetAxis(2L);
  il.ir_attr.SetMax(c50);
  il.y.dtype = ge::DT_BOOL;
  SetView(il, v.axes, v.full_repeats, v.full_strides);
}

std::shared_ptr<af::AscGraph> BuildDenseGatherScalarBroadcastSoftmaxGraph() {
  auto graph = std::make_shared<af::AscGraph>("dense_gather_scalar_brc_softmax_ut");
  const auto v = CreatePostBroadcastViews(*graph);
  af::ascir_op::IndirectLoad il("indirectload");
  AddDenseBoolGather(*graph, v, il);
  af::ascir_op::Data scores_data("scores_data", *graph);
  scores_data.ir_attr.SetIndex(2);
  scores_data.y.dtype = ge::DT_FLOAT;
  af::ascir_op::Load scores_load("scores_load");
  graph->AddNode(scores_load);
  scores_load.x = scores_data.y;
  scores_load.y.dtype = ge::DT_FLOAT;
  SetView(scores_load, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Scalar pad_scalar("pad_scalar", *graph);
  pad_scalar.ir_attr.SetValue("-4294967296.0");
  pad_scalar.y.dtype = ge::DT_FLOAT;
  af::ascir_op::Broadcast pad_brc("pad_brc");
  graph->AddNode(pad_brc);
  pad_brc.x = pad_scalar.y;
  pad_brc.y.dtype = ge::DT_FLOAT;
  SetView(pad_brc, v.axes, v.full_repeats, v.full_strides);
  af::ascir_op::Where where_op("where_op");
  graph->AddNode(where_op);
  where_op.x1 = il.y;
  where_op.x2 = scores_load.y;
  where_op.x3 = pad_brc.y;
  where_op.y.dtype = ge::DT_FLOAT;
  SetView(where_op, v.axes, v.full_repeats, v.full_strides);
  AddPostBroadcastSoftmaxTail(*graph, v, where_op);
  return graph;
}

TEST(IndirectLoadCodegenBoundaryFusionTest, KeepsFusedSimtKernelForDenseGatherWithScalarBroadcastSoftmax) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  AscBackendGraph backend("dense_gather_scalar_brc_host", {ge::DT_INT64, ge::DT_BOOL, ge::DT_FLOAT}, {ge::DT_FLOAT});
  const auto graph = backend.Finalize(BuildDenseGatherScalarBroadcastSoftmaxGraph());
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);
  EXPECT_FALSE(HasBoundaryFusionSimtCandidate(scheduled_result));
  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
}
