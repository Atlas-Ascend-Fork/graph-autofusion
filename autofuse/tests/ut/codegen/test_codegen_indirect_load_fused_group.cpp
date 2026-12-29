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

#include <algorithm>
#include <cstdint>
#include <cstring>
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
#include "indirect_load/indirect_load_graph_query.h"
#include "indirect_load/indirect_load_simt_group.h"
#include "indirect_load/indirect_load_simt_resource_model.h"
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
  indices.y.dtype = ge::DT_INT64;
  indices.attr.sched.axis = axes;
  *indices.y.axis = axes;
  *indices.y.repeats = output;
  *indices.y.strides = output_strides;

  af::ascir_op::Load index_load("index_load");
  graph->AddNode(index_load);
  index_load.x = indices.y;
  index_load.y.dtype = ge::DT_INT64;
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
    // Mirror the frontend: each member enables wrapping and bounds checking together.
    indirect_load1.ir_attr.SetNegative_index_support(!mixed_negative_support);
    indirect_load1.ir_attr.SetNeed_check_bound(!mixed_negative_support);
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

// [UB 中转] N 路共享 index 动态 gather（rank-2、成员全 kStrided 动态视图）：
// 成员 0 与成员 1..N-1 顺序 Add 挂接。融合组一律 UB 中转发射（policy 落 TBuf、ctx 携带
// __ubuf__ 指针、热循环走三步分层解码）。
// mixed_input_strides：成员 3.. 改用异 input strides（4×行距，非轴维差异）——同
// output/index 视图、异 input 视图的 mixed 几何组（层1/2 共享、层3/全组拆分）。
// mixed_axis_stride：成员 3.. 轴步长改 2（常量表达式 → case 标签静态携带
// InputAxisStride=2 vs 基础 1，标签不同但坐标可共享——键收窄回归场景）。
// with_post_reduce：归并后接尾轴 Sum 共享 AR 后置 Reduce（生产 dy_097 形态）——fused 调用
// 不整核提升，调用体连同 tile 相关发射落在 tile 循环体内（逐 tile 调用形态）。
std::shared_ptr<af::AscGraph> BuildSharedIndexMultiGatherGraph(const size_t member_count,
                                                               const bool mixed_input_strides = false,
                                                               const bool mixed_axis_stride = false,
                                                               const bool with_post_reduce = false) {
  auto graph = std::make_shared<af::AscGraph>("fused_group_ub_ut_graph");
  const af::Expression rows = graph->CreateSizeVar(8L);
  const af::Expression width = graph->CreateSizeVar(16L);
  // [case 构造] 超大 input_width（2^33）强制偏移体 u64；table 行距取 2×input_width
  // （非稠密视图）驱动策略选 kStrided（三步分层解码的启用前提）。
  const af::Expression input_width = graph->CreateSizeVar(1LL << 33);
  const auto z0 = graph->CreateAxis("z0", rows);
  const auto z1 = graph->CreateAxis("z1", width);
  const std::vector<af::AxisId> axes = {z0.id, z1.id};
  const std::vector<af::Expression> output = {rows, width};
  const std::vector<af::Expression> output_strides = {width, af::ops::One};
  const std::vector<af::Expression> table_repeats = {rows, input_width};
  const std::vector<af::Expression> table_strides = {af::sym::Mul(input_width, af::Symbol(2)), af::ops::One};
  // [mixed 变体] 异 input 视图：仅差非轴维行距（2× → 4×，轴步长恒 1）。差异必须落在
  // stride[0]：case 标签静态携带 InputAxisStride（= stride[Axis]），轴步长不同会使标签
  // 不同 → 层1 键分裂（坐标分解本可共享）；非轴维行距不进标签静态量 → 标签相同，
  // 层1/层2 键相等仍共享，仅层3/全组按 input strides 切片拆分。
  const std::vector<af::Expression> table_strides_alt = {af::sym::Mul(input_width, af::Symbol(4)), af::ops::One};
  // [轴步长 mixed 变体] 轴步长 Symbol(2) 为常量表达式 → 标签 InputAxisStride=2（基础
  // 形态 One → 1）。层1 键收窄（rank+axis+dims，不含标签静态量）后坐标仍共享——
  // 本变体即"标签不同但层1 共享"的回归场景（收窄前会分裂出 coords1）。
  const std::vector<af::Expression> table_strides_axis_alt = {af::sym::Mul(input_width, af::Symbol(2)), af::Symbol(2)};

  af::ascir_op::Data indices("indices", *graph);
  indices.ir_attr.SetIndex(static_cast<int32_t>(member_count));
  // [C3 修正] int64 索引 → 确定性 uint64 偏移体（避免 int32→u32 使估算减半、
  // 超阈值前提不成立）
  indices.y.dtype = ge::DT_INT64;
  indices.attr.sched.axis = axes;
  *indices.y.axis = axes;
  *indices.y.repeats = output;
  *indices.y.strides = output_strides;

  af::ascir_op::Load index_load("index_load");
  graph->AddNode(index_load);
  index_load.x = indices.y;
  index_load.y.dtype = ge::DT_INT64;
  index_load.attr.sched.axis = axes;
  *index_load.y.axis = axes;
  *index_load.y.repeats = output;
  *index_load.y.strides = output_strides;

  for (size_t k = 0UL; k < member_count; ++k) {
    const std::string input_name = "input" + std::to_string(k);
    const std::string load_name = "input" + std::to_string(k) + "_load";
    const std::string il_name = "indirect_load" + std::to_string(k);
    // [mixed 变体] 成员 3.. 用异 input strides（同 output/index 视图）；轴步长变体优先
    const std::vector<af::Expression> &member_table_strides = (mixed_axis_stride && k >= 3UL) ? table_strides_axis_alt
                                                              : (mixed_input_strides && k >= 3UL) ? table_strides_alt
                                                                                                  : table_strides;
    af::ascir_op::Data input(input_name.c_str(), *graph);
    input.ir_attr.SetIndex(static_cast<int32_t>(k));
    input.y.dtype = ge::DT_FLOAT16;
    input.attr.sched.axis = axes;
    *input.y.axis = axes;
    *input.y.repeats = table_repeats;
    *input.y.strides = member_table_strides;

    af::ascir_op::Load input_load(load_name.c_str());
    graph->AddNode(input_load);
    input_load.x = input.y;
    input_load.y.dtype = ge::DT_FLOAT16;
    input_load.attr.sched.axis = axes;
    *input_load.y.axis = axes;
    *input_load.y.repeats = table_repeats;
    *input_load.y.strides = member_table_strides;

    af::ascir_op::IndirectLoad indirect_load(il_name.c_str());
    graph->AddNode(indirect_load);
    indirect_load.x1 = input_load.y;
    indirect_load.x2 = index_load.y;
    indirect_load.ir_attr.SetAxis(1);
    indirect_load.ir_attr.SetNegative_index_support(true);
    indirect_load.ir_attr.SetNeed_check_bound(true);
    indirect_load.ir_attr.SetMax(input_width);
    indirect_load.y.dtype = ge::DT_FLOAT16;
    indirect_load.attr.sched.axis = axes;
    *indirect_load.y.axis = axes;
    *indirect_load.y.repeats = output;
    *indirect_load.y.strides = output_strides;
  }

  af::Operator acc = af::OpDescUtils::CreateOperatorFromNode(graph->FindNode("indirect_load0"));
  for (size_t k = 1UL; k < member_count; ++k) {
    const std::string add_name = "add" + std::to_string(k);
    af::ascir_op::Add add(add_name.c_str());
    graph->AddNode(add);
    add.x1 = af::AscOpOutput(&acc, 0U);
    af::Operator member_op =
        af::OpDescUtils::CreateOperatorFromNode(graph->FindNode(("indirect_load" + std::to_string(k)).c_str()));
    add.x2 = af::AscOpOutput(&member_op, 0U);
    add.y.dtype = ge::DT_FLOAT16;
    add.attr.sched.axis = axes;
    *add.y.axis = axes;
    *add.y.repeats = output;
    *add.y.strides = output_strides;
    acc = af::OpDescUtils::CreateOperatorFromNode(graph->FindNode(add_name.c_str()));
  }

  af::ascir_op::Store store("store");
  graph->AddNode(store);
  store.y.dtype = ge::DT_FLOAT16;
  store.attr.sched.axis = axes;
  *store.y.axis = axes;
  if (with_post_reduce) {
    // 与 BuildSharedIndexDualGatherGraph 的后置 Reduce 同构：归约视图重复数坍缩尾轴、步长 1/0。
    af::ascir_op::Sum sum("sum");
    graph->AddNode(sum);
    sum.x = af::AscOpOutput(&acc, 0U);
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
    store.x = af::AscOpOutput(&acc, 0U);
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

// ───────── L3 UB 归并（无共享 Reduce）多行 tile 构图 ─────────
// 归并链含 Pow（无 V2 标量实现）→ 归并树不可标量折叠 → 候选为原生 L3（UB 归并），与 baize
// rand_fuzz 的不可标量输出链同构。指数取 1.26：PowEquivSubstitutionPass 会把 0.5/±1/±2/3/4 折成
// Sqrt/Mul 等可标量发射算子（实测 0.5 → Sqrt → 退回 L2 整核形态）。行数可配：行数远多于核数时
// tile 行数 k > 1 不可回避。
struct L3GatherGraphCtx {
  af::AxisId row_axis;
  af::AxisId col_axis;
  af::Expression rows;
  af::Expression width;
  af::Expression input_width;
};

template <typename T>
void SetL3GatherView(T &op, const std::vector<af::AxisId> &axes, const std::vector<af::Expression> &repeats,
                     const std::vector<af::Expression> &strides, const ge::DataType dtype) {
  op.y.dtype = dtype;
  op.attr.sched.axis = axes;
  *op.y.axis = axes;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
}

// 一路 gather 成员：Data → Load → IndirectLoad（沿列轴 gather，消费共享 index）。
void AddL3GatherMember(const std::shared_ptr<af::AscGraph> &graph, const char *suffix, const int32_t input_index,
                       const af::AscOpOutput &index, const L3GatherGraphCtx &ctx) {
  const std::vector<af::AxisId> axes = {ctx.row_axis, ctx.col_axis};
  const std::vector<af::Expression> table_repeats = {ctx.rows, ctx.input_width};
  const std::vector<af::Expression> table_strides = {ctx.input_width, af::ops::One};
  const std::vector<af::Expression> output = {ctx.rows, ctx.width};
  const std::vector<af::Expression> output_strides = {ctx.width, af::ops::One};
  const std::string input_name = std::string("l3_input") + suffix;
  const std::string load_name = std::string("l3_input_load") + suffix;
  const std::string il_name = std::string("l3_indirect_load") + suffix;
  af::ascir_op::Data input(input_name.c_str(), *graph);
  input.ir_attr.SetIndex(input_index);
  SetL3GatherView(input, axes, table_repeats, table_strides, ge::DT_FLOAT16);
  af::ascir_op::Load input_load(load_name.c_str());
  graph->AddNode(input_load);
  input_load.x = input.y;
  SetL3GatherView(input_load, axes, table_repeats, table_strides, ge::DT_FLOAT16);
  af::ascir_op::IndirectLoad indirect_load(il_name.c_str());
  graph->AddNode(indirect_load);
  indirect_load.x1 = input_load.y;
  indirect_load.x2 = index;
  indirect_load.ir_attr.SetAxis(1);
  indirect_load.ir_attr.SetNeed_check_bound(true);
  indirect_load.ir_attr.SetMax(ctx.input_width);
  SetL3GatherView(indirect_load, axes, output, output_strides, ge::DT_FLOAT16);
}

// 归并尾链：Add → Pow(广播标量) → Store → Output。
void AddL3MergeTail(const std::shared_ptr<af::AscGraph> &graph, af::Operator &member0, af::Operator &member1,
                    const L3GatherGraphCtx &ctx) {
  const std::vector<af::AxisId> axes = {ctx.row_axis, ctx.col_axis};
  const std::vector<af::Expression> output = {ctx.rows, ctx.width};
  const std::vector<af::Expression> output_strides = {ctx.width, af::ops::One};
  af::ascir_op::Add add("l3_add");
  graph->AddNode(add);
  add.x1 = af::AscOpOutput(&member0, 0U);
  add.x2 = af::AscOpOutput(&member1, 0U);
  SetL3GatherView(add, axes, output, output_strides, ge::DT_FLOAT16);
  af::ascir_op::Scalar scale("l3_scale", *graph);
  scale.ir_attr.SetValue("1.26");
  scale.y.dtype = ge::DT_FLOAT16;
  af::ascir_op::Broadcast scale_broadcast("l3_scale_broadcast");
  graph->AddNode(scale_broadcast);
  scale_broadcast.x = scale.y;
  SetL3GatherView(scale_broadcast, axes, output, output_strides, ge::DT_FLOAT16);
  af::ascir_op::Pow merge_pow("l3_merge_pow");
  graph->AddNode(merge_pow);
  merge_pow.x1 = add.y;
  merge_pow.x2 = scale_broadcast.y;
  SetL3GatherView(merge_pow, axes, output, output_strides, ge::DT_FLOAT16);
  af::ascir_op::Store store("l3_store");
  graph->AddNode(store);
  store.x = merge_pow.y;
  SetL3GatherView(store, axes, output, output_strides, ge::DT_FLOAT16);
  af::ascir_op::Output output_node("l3_output");
  graph->AddNode(output_node);
  output_node.ir_attr.SetIndex(0);
  output_node.x = store.y;
  output_node.y.dtype = ge::DT_FLOAT16;
}

std::shared_ptr<af::AscGraph> BuildUbMergeNoReduceDualGatherGraph(const int64_t row_count) {
  auto graph = std::make_shared<af::AscGraph>("fused_group_l3_multi_row_ut_graph");
  const af::Expression rows = graph->CreateSizeVar(row_count);
  const af::Expression width = graph->CreateSizeVar(16L);
  const af::Expression input_width = graph->CreateSizeVar(64L);
  const L3GatherGraphCtx ctx{graph->CreateAxis("l3_z0", rows).id, graph->CreateAxis("l3_z1", width).id, rows, width,
                             input_width};
  const std::vector<af::AxisId> axes = {ctx.row_axis, ctx.col_axis};
  const std::vector<af::Expression> output = {ctx.rows, ctx.width};
  const std::vector<af::Expression> output_strides = {ctx.width, af::ops::One};
  af::ascir_op::Data indices("l3_indices", *graph);
  indices.ir_attr.SetIndex(2);
  SetL3GatherView(indices, axes, output, output_strides, ge::DT_INT64);
  af::ascir_op::Load index_load("l3_index_load");
  graph->AddNode(index_load);
  index_load.x = indices.y;
  SetL3GatherView(index_load, axes, output, output_strides, ge::DT_INT64);
  AddL3GatherMember(graph, "0", 0, index_load.y, ctx);
  AddL3GatherMember(graph, "1", 1, index_load.y, ctx);
  const af::AscNodePtr il0_node = graph->FindNode("l3_indirect_load0");
  const af::AscNodePtr il1_node = graph->FindNode("l3_indirect_load1");
  if (il0_node == nullptr || il1_node == nullptr) {
    return nullptr;
  }
  af::Operator member0 = af::OpDescUtils::CreateOperatorFromNode(il0_node);
  af::Operator member1 = af::OpDescUtils::CreateOperatorFromNode(il1_node);
  AddL3MergeTail(graph, member0, member1, ctx);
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

  AscBackendGraph backend("fused_group_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT64},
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
  // [UB 中转统一 + 分层共享] 2 路静态小 Policy（kStaticPowerOfTwo）同几何组不再走按值 FusedCtx：
  // policy 落 TBuf、ctx 只携带 __ubuf__ 指针，热循环内走分层共享解码（structured 三档只有层1 外层商/
  // 内层余与层3 input_base，没有 index 步长层）；同组成员复用组首 input_offset。按值形态的特征文本
  // （成员版 GetAddress 调用、值字段读）不得出现。判"无按值"必须用发射特有形态：中转函数定义随
  // 公共头内嵌进每个生成内核，用函数名判 absence 必然误报。
  EXPECT_NE(result.kernel.find("fused_pol_ub"), std::string::npos);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtDecomposeOuterInnerUb(context.policy0, output_index)"),
            std::string::npos);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtInputBaseFromOuterInnerUb(context.policy0, coords0)"),
            std::string::npos);
  EXPECT_NE(result.kernel.find("value1 = context.in1[input_offset0];"), std::string::npos);
  EXPECT_EQ(result.kernel.find("context.policy0.GetAddress(output_index)"), std::string::npos);
  EXPECT_EQ(result.kernel.find("context.policy0.input_axis_stride"), std::string::npos);
  EXPECT_EQ(result.kernel.find("kMaxThreadTier = 256U"), std::string::npos)
      << "fused group must keep the schedule-side tier.";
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
                            {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT64}, {ge::DT_FLOAT16});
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
  const std::string check = "IndirectLoadSimtCheckBound<true>(raw_idx";
  EXPECT_EQ(mixed_kernel.find(check + "0,") != std::string::npos, mixed_has_size0);
  EXPECT_EQ(mixed_kernel.find(check + "1,") != std::string::npos, mixed_has_size1);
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

  AscBackendGraph backend("fused_group_post_reduce_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT64},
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

  AscBackendGraph backend("fused_group_single_chain_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT64},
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

  AscBackendGraph backend("fused_group_tier_source_codegen_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT64},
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
                          {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT64}, {ge::DT_FLOAT16});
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

// ===== [policy TBuf 预算契约] 生成产物解析辅助：kernel 与 tiling 两个生成产物互相核对 =====
namespace {
constexpr char kPolicyTbufDecl[] = "TBuf<AscendC::TPosition::VECCALC> fused_pol_tbuf";

// kFusedAscBackend 管线端到端（生产同款）：Optimizer::Optimize → Codegen 生成，kernel 与 tiling
// 同批产出。for_inductor=true 走 torch（inductor）入口 GenerateForInductor；否则走 GE 入口
// Codegen::Generate（TilingFunc 形态）。
bool GenerateFusedKernel(const char *host_name, const std::vector<af::DataType> &input_dtypes,
                         const std::shared_ptr<af::AscGraph> &graph, codegen::CodegenResult &result,
                         const bool for_inductor = false) {
  AscBackendGraph backend(host_name, input_dtypes, {ge::DT_FLOAT16});
  const auto finalized = backend.Finalize(graph);
  if (finalized == nullptr) {
    return false;
  }
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  if (optimizer.Optimize(finalized, scheduled_result) != af::SUCCESS) {
    return false;
  }
  codegen::Codegen codegen(codegen::CodegenOptions{});
  if (for_inductor) {
    return codegen.GenerateForInductor(scheduled_result, result) == af::SUCCESS;
  }
  return codegen.Generate({}, scheduled_result, result) == af::SUCCESS;
}

// 返回 pos 处最近的未闭合 `for (...)` 循环头；空串表示不在任何循环体内。按行扫描：先剥离 //
// 注释，再按大括号计数维护块深度；循环头与其 `{` 同行发射（生成代码的 for 恒带大括号）。
std::string EnclosingForHeader(const std::string &text, const size_t pos) {
  std::vector<std::pair<size_t, std::string>> open_fors;  // (开括号后的块深度, 循环头)
  size_t depth = 0UL;
  size_t line_begin = 0UL;
  while (line_begin <= pos && line_begin < text.size()) {
    const size_t line_end = std::min(text.find('\n', line_begin), pos);
    std::string line = text.substr(line_begin, line_end - line_begin);
    line = line.substr(0UL, line.find("//"));
    std::string for_header;
    const size_t for_pos = line.find("for (");
    if (for_pos != std::string::npos) {
      for_header = line.substr(for_pos, line.rfind(')', line.find('{', for_pos)) - for_pos + 1UL);
    }
    for (const char ch : line) {
      if (ch == '{') {
        ++depth;
        if (!for_header.empty()) {
          open_fors.emplace_back(depth, for_header);
          for_header.clear();
        }
      } else if (ch == '}') {
        while (!open_fors.empty() && open_fors.back().first >= depth) {
          open_fors.pop_back();
        }
        --depth;
      }
    }
    line_begin = line_end + 1UL;
  }
  return open_fors.empty() ? std::string() : open_fors.back().second;
}

// marker 之后第一个十进制无符号整数（如 tiling 预留行 `limit.ub_size = limit.ub_size - 864U;`）。
uint64_t ParseU64After(const std::string &text, const std::string &marker) {
  const size_t marker_pos = text.find(marker);
  if (marker_pos == std::string::npos) {
    return 0UL;
  }
  const size_t begin = text.find_first_not_of(" =", marker_pos + marker.size());
  const size_t end = text.find_first_not_of("0123456789", begin);
  return end == begin ? 0UL : std::stoull(text.substr(begin, end - begin));
}

// 内核中全部 policy TBuf 声明的位置（份数 = 共享组数 × 发射的偏移位宽变体数）。
std::vector<size_t> PolicyTbufDeclPositions(const std::string &kernel) {
  std::vector<size_t> positions;
  for (size_t pos = kernel.find(kPolicyTbufDecl); pos != std::string::npos;
       pos = kernel.find(kPolicyTbufDecl, pos + std::strlen(kPolicyTbufDecl))) {
    positions.emplace_back(pos);
  }
  return positions;
}

// 逐 TBuf 的 sizeof(Policy)：取公式漂移兜底断言
// `static_assert(sizeof(...::Policy) == NUL, "policy size drifted ...")` 中的 N。
uint64_t ParsePolicyBytes(const std::string &kernel) {
  const size_t message = kernel.find("\"policy size drifted from the seq-V2 estimate model\"");
  const size_t eq = kernel.rfind("== ", message);
  return eq == std::string::npos ? 0UL : ParseU64After(kernel.substr(eq), "== ");
}

// 节点输出视图统一设置（Data / Load / elementwise 共用同一 Operator 输出接口）。
template <typename Op>
void SetOpView(Op &op, const ge::DataType dtype, const std::vector<af::AxisId> &axes,
               const std::vector<af::Expression> &repeats, const std::vector<af::Expression> &strides) {
  op.y.dtype = dtype;
  op.attr.sched.axis = axes;
  *op.y.axis = axes;
  *op.y.repeats = repeats;
  *op.y.strides = strides;
}

// 行主序稠密步长。
std::vector<af::Expression> RowMajorStrides(const std::vector<af::Expression> &sizes) {
  std::vector<af::Expression> strides(sizes.size(), af::ops::One);
  for (size_t i = sizes.size() - 1UL; i > 0UL; --i) {
    strides[i - 1UL] = af::sym::Mul(strides[i], sizes[i]);
  }
  return strides;
}

constexpr size_t kRankFive = 5UL;

// rank-5 形态的共享 index 输入（int64，与输出同视图）。
void AddRankFiveIndexInput(af::AscGraph &graph, const std::vector<af::AxisId> &axes,
                           const std::vector<af::Expression> &sizes, const std::vector<af::Expression> &strides,
                           const size_t input_index) {
  af::ascir_op::Data indices("p_indices", graph);
  indices.ir_attr.SetIndex(static_cast<int32_t>(input_index));
  SetOpView(indices, ge::DT_INT64, axes, sizes, strides);
  af::ascir_op::Load index_load("p_index_load");
  graph.AddNode(index_load);
  index_load.x = indices.y;
  SetOpView(index_load, ge::DT_INT64, axes, sizes, strides);
}

// rank-5 形态的 gather 成员 k：值表视图取 table_sizes/table_strides，gather 轴 = 4。
void AddRankFiveGatherMember(af::AscGraph &graph, const std::vector<af::AxisId> &axes, const size_t k,
                             const std::vector<af::Expression> &table_sizes,
                             const std::vector<af::Expression> &table_strides, const std::vector<af::Expression> &sizes,
                             const std::vector<af::Expression> &output_strides) {
  const std::string suffix = std::to_string(k);
  af::ascir_op::Data input(("p_input" + suffix).c_str(), graph);
  input.ir_attr.SetIndex(static_cast<int32_t>(k));
  SetOpView(input, ge::DT_FLOAT16, axes, table_sizes, table_strides);
  af::ascir_op::Load input_load(("p_input" + suffix + "_load").c_str());
  graph.AddNode(input_load);
  input_load.x = input.y;
  SetOpView(input_load, ge::DT_FLOAT16, axes, table_sizes, table_strides);
  af::Operator index_load = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode("p_index_load"));
  af::ascir_op::IndirectLoad indirect_load(("p_indirect_load" + suffix).c_str());
  graph.AddNode(indirect_load);
  indirect_load.x1 = input_load.y;
  indirect_load.x2 = af::AscOpOutput(&index_load, 0U);
  indirect_load.ir_attr.SetAxis(static_cast<int64_t>(kRankFive - 1UL));
  indirect_load.ir_attr.SetNegative_index_support(true);
  indirect_load.ir_attr.SetNeed_check_bound(true);
  indirect_load.ir_attr.SetMax(table_sizes.back());
  SetOpView(indirect_load, ge::DT_FLOAT16, axes, sizes, output_strides);
}

// 成员 0 与成员 1..N-1 顺序 Add 挂接后 Store / Output。
void AddChainStoreOutput(af::AscGraph &graph, const std::vector<af::AxisId> &axes,
                         const std::vector<af::Expression> &sizes, const std::vector<af::Expression> &strides,
                         const size_t member_count) {
  af::Operator acc = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode("p_indirect_load0"));
  for (size_t k = 1UL; k < member_count; ++k) {
    const std::string add_name = "p_add" + std::to_string(k);
    af::ascir_op::Add add(add_name.c_str());
    graph.AddNode(add);
    add.x1 = af::AscOpOutput(&acc, 0U);
    af::Operator member =
        af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(("p_indirect_load" + std::to_string(k)).c_str()));
    add.x2 = af::AscOpOutput(&member, 0U);
    SetOpView(add, ge::DT_FLOAT16, axes, sizes, strides);
    acc = af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(add_name.c_str()));
  }
  af::ascir_op::Store store("p_store");
  graph.AddNode(store);
  store.x = af::AscOpOutput(&acc, 0U);
  SetOpView(store, ge::DT_FLOAT16, axes, sizes, strides);
  af::ascir_op::Output output_node("p_output");
  graph.AddNode(output_node);
  output_node.ir_attr.SetIndex(0);
  output_node.x = store.y;
  output_node.y.dtype = ge::DT_FLOAT16;
}

// ===== [嵌套发射·多 index 几何] 构图与生成辅助 =====
// N 路 rank-2 动态 gather：偶数成员读 index A（稠密 [rows, width]），奇数成员读 index B（行距 2×width 的
// padded 视图，形状同 A）——同 output 视图、异 index 视图 → 两个 index 共享组；值表行距逐成员互异 →
// 每成员各自一个完全共享组。index 输入序：先 N 张值表，再 index A、index B（Data index = k / N / N+1）。
constexpr size_t kNestedOrderMemberCount = 6UL;

// 设置平台信息后经 kFusedAscBackend 管线生成（GE 入口）。
bool GenerateWithPlatform(const char *host_name, const std::vector<af::DataType> &input_dtypes,
                          const std::shared_ptr<af::AscGraph> &graph, codegen::CodegenResult &result) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  return GenerateFusedKernel(host_name, input_dtypes, graph, result);
}

// 子串出现次数（如层2 变量的声明条数）。
size_t CountOccurrences(const std::string &text, const std::string &needle) {
  size_t occurrences = 0UL;
  for (size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + needle.size())) {
    ++occurrences;
  }
  return occurrences;
}

// index 输入：Data + Load，形状同 output，strides 取稠密（A）或行距 2×width（B）。
void AddNestedOrderIndexInput(af::AscGraph &graph, const std::vector<af::AxisId> &axes,
                              const std::vector<af::Expression> &output,
                              const std::vector<af::Expression> &index_strides, const size_t input_index,
                              const std::string &suffix) {
  af::ascir_op::Data indices(("p_indices_" + suffix).c_str(), graph);
  indices.ir_attr.SetIndex(static_cast<int32_t>(input_index));
  SetOpView(indices, ge::DT_INT64, axes, output, index_strides);
  af::ascir_op::Load index_load(("p_index_load_" + suffix).c_str());
  graph.AddNode(index_load);
  index_load.x = indices.y;
  SetOpView(index_load, ge::DT_INT64, axes, output, index_strides);
}

// 成员 k：值表 [rows, input_width]、行距 2×(k+1)×input_width（逐成员互异），index 取第 k % 2 个。
void AddNestedOrderGatherMember(af::AscGraph &graph, const std::vector<af::AxisId> &axes,
                                const std::vector<af::Expression> &output,
                                const std::vector<af::Expression> &output_strides, const af::Expression &input_width,
                                const size_t k) {
  const std::string suffix = std::to_string(k);
  const std::vector<af::Expression> table_sizes = {output[0], input_width};
  const std::vector<af::Expression> table_strides = {
      af::sym::Mul(input_width, af::Symbol(static_cast<int64_t>(2UL * (k + 1UL)))), af::ops::One};
  af::ascir_op::Data input(("p_input" + suffix).c_str(), graph);
  input.ir_attr.SetIndex(static_cast<int32_t>(k));
  SetOpView(input, ge::DT_FLOAT16, axes, table_sizes, table_strides);
  af::ascir_op::Load input_load(("p_input" + suffix + "_load").c_str());
  graph.AddNode(input_load);
  input_load.x = input.y;
  SetOpView(input_load, ge::DT_FLOAT16, axes, table_sizes, table_strides);
  af::Operator index_load = af::OpDescUtils::CreateOperatorFromNode(
      graph.FindNode(("p_index_load_" + std::string(k % 2UL == 0UL ? "a" : "b")).c_str()));
  af::ascir_op::IndirectLoad indirect_load(("p_indirect_load" + suffix).c_str());
  graph.AddNode(indirect_load);
  indirect_load.x1 = input_load.y;
  indirect_load.x2 = af::AscOpOutput(&index_load, 0U);
  indirect_load.ir_attr.SetAxis(1);
  indirect_load.ir_attr.SetNegative_index_support(true);
  indirect_load.ir_attr.SetNeed_check_bound(true);
  indirect_load.ir_attr.SetMax(input_width);
  SetOpView(indirect_load, ge::DT_FLOAT16, axes, output, output_strides);
}

// 多 index 几何融合组：kNestedOrderMemberCount 路成员顺序 Add 挂接后 Store / Output。
std::shared_ptr<af::AscGraph> BuildNestedOrderMultiGatherGraph() {
  auto graph = std::make_shared<af::AscGraph>("fused_group_nested_order_ut_graph");
  const af::Expression rows = graph->CreateSizeVar(8L);
  const af::Expression width = graph->CreateSizeVar(16L);
  // 值表宽度 2^33 强制 u64 偏移体；行距非稠密驱动 kStrided 策略。
  const af::Expression input_width = graph->CreateSizeVar(1LL << 33);
  const auto z0 = graph->CreateAxis("q0", rows);
  const auto z1 = graph->CreateAxis("q1", width);
  const std::vector<af::AxisId> axes = {z0.id, z1.id};
  const std::vector<af::Expression> output = {rows, width};
  const std::vector<af::Expression> output_strides = {width, af::ops::One};
  const std::vector<af::Expression> padded_strides = {af::sym::Mul(width, af::Symbol(2)), af::ops::One};
  AddNestedOrderIndexInput(*graph, axes, output, output_strides, kNestedOrderMemberCount, "a");
  AddNestedOrderIndexInput(*graph, axes, output, padded_strides, kNestedOrderMemberCount + 1UL, "b");
  for (size_t k = 0UL; k < kNestedOrderMemberCount; ++k) {
    AddNestedOrderGatherMember(*graph, axes, output, output_strides, input_width, k);
  }
  AddChainStoreOutput(*graph, axes, output, output_strides, kNestedOrderMemberCount);
  return graph;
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

  AscBackendGraph backend("fused_group_member_first_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT64},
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

TEST(IndirectLoadCodegenFusedGroupTest, OverBudgetStridedGroupEmitsUbTransit) {
  // [UB 中转] 6 路 kStrided（R=2）动态共享 index 组：policy 走 TBuf（fused_pol_tbuf，
  // 逐 TBuf 恒 sizeof(Policy)；tiling 侧以内联常量预留预算、不落 tiling data 字段）+
  // GetPhyAddr 转 __ubuf__ 指针、ctx 携带 __ubuf__ 指针字段（params 不进 ctx，MakePolicy
  // 用临时聚合初始化）、FusedEval 走分层三件套（层1 坐标分解/层2 index_offset/层3
  // input_base，按视图依赖分层去重）+ 裸字段读（->input_axis_stride，__ubuf__ 指针上
  // 成员调用被编译器禁止）。8 路动态板级形态的帧 1272B > 1152B 栈击穿（errcode 354）
  // 由共享解码从构造上规避——分层共享使解码驻留集从 ~19x成员数 塌缩为 ~19x组数 个 u64
  // （板级实测帧 8B），且天然覆盖 mixed 几何组（共 index 异表：层1/2 共享，liveness 48 上界）。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  const size_t member_count = 6UL;
  std::vector<af::DataType> input_dtypes(member_count, ge::DT_FLOAT16);
  // int64 索引 → u64 偏移体（2^33 跨度 + 2x 行距强制非稠密驱动 kStrided）
  input_dtypes.push_back(ge::DT_INT64);
  AscBackendGraph backend("fused_group_ub_ut_host", input_dtypes, {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexMultiGatherGraph(member_count));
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
  ASSERT_TRUE(has_simt) << "Multi gather with shared index should keep the SIMT group candidate";

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  // UB 中转发射特征：__ubuf__ 指针字段、policy 数组 + 整体落 UB、分层三件套（层1
  // 坐标分解 / 层2 index_offset / 层3 input_base）、裸字段读、公式漂移兜底断言。
  EXPECT_NE(result.kernel.find("__ubuf__ const AscendC::Internal::IndirectLoadSimtCaseSelector<FusedCase0>::Policy "
                               "*policy0;"),
            std::string::npos);
  // [TBuf 形态] policy 落 TBuf（VECCALC），经 GetPhyAddr 转 __ubuf__ 指针——函数内
  // 裸 __ubuf__ 数组已废弃（EE1017 拒绝发射）。[P1-1] policy 区恒在循环嵌套之外
  // （每 kernel 一次 InitBuffer，tiling 只扣一份）。
  const auto policy_tbufs = PolicyTbufDeclPositions(result.kernel);
  ASSERT_FALSE(policy_tbufs.empty());
  for (const size_t pos : policy_tbufs) {
    EXPECT_TRUE(EnclosingForHeader(result.kernel, pos).empty())
        << "policy TBuf must be declared outside any loop: " << EnclosingForHeader(result.kernel, pos);
  }
  EXPECT_NE(result.kernel.find("IndirectLoadSimtStorePolicyUb"), std::string::npos);
  // [params 剥离] transit 时 FusedCtx 不含 params 字段，MakePolicy 用临时聚合初始化
  // （fctx.paramsK 引用不应出现）。
  EXPECT_EQ(result.kernel.find("fctx0.params"), std::string::npos);
  EXPECT_NE(result.kernel.find("::MakePolicy({"), std::string::npos);
  // [分层共享] kStrided 全员中转组走三级分解（层1/层2 变量函数域声明、层3 块内）：
  // 层1 DecomposeCoordsUb（FastDiv 链只走一次）、层2 IndexOffsetFromCoordsUb、
  // 层3 InputBaseFromCoordsUb——整链 GetAddressUb 不再出现在分层形态。
  EXPECT_NE(result.kernel.find("IndirectLoadSimtDecomposeCoordsUb(context.policy0, output_index)"), std::string::npos);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtIndexOffsetFromCoordsUb(context.policy0, coords0)"), std::string::npos);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtInputBaseFromCoordsUb(context.policy0, coords0)"), std::string::npos);
  EXPECT_NE(result.kernel.find("context.policy0->input_axis_stride"), std::string::npos);
  EXPECT_NE(result.kernel.find("policy size drifted from the seq-V2 estimate model"), std::string::npos);
  // [transit 档位] 档位纯 schedule 侧单一真值源（PlanSimtEmission 的 demand 模型
  // 决定），codegen 不做任何封顶改写：6 路合成组 demand 56 ≤ 64 → 512 档。
  EXPECT_NE(result.kernel.find("kMaxThreadTier = 512U"), std::string::npos);
  EXPECT_EQ(result.kernel.find("kMaxThreadTier = 256U"), std::string::npos)
      << "transit group tier must come from the schedule-side plan (single source of truth).";
  // [共享解码] 6 路视图几何相同（同 shape/strides + 共享 index 张量）→ 单组：一份
  // TBuf（无 tbuf1）、一次分层三件套（coords/index_offset/input_base 均仅 policy0）、
  // 一次 stride 读（成员 1..5 拷贝组首值）、同 index 张量成员仅按各自 in 基址复用
  // 组首 input_offset。分层键 = 视图几何（层1 tag+输出 dims；层2 +index strides；
  // 层3/全组 +input strides+负索引），天然覆盖 mixed 几何组（共 index 异表：层1/2
  // 共享、层3 逐组——liveness 12+4+8x4=48，不再回退 152 整链驻留）。
  // SASS 消融：逐成员独立解码 8 路 = 152 个提升字段驻留（帧 1264B）；共享后 19 个
  // + floor（mini 实测帧 128B）。
  EXPECT_EQ(policy_tbufs.size(), 1UL) << "members with identical policy params must share one policy TBuf.";
  EXPECT_EQ(result.kernel.find("coords1"), std::string::npos)
      << "identical output views must share one layer-1 coordinate decomposition.";
  EXPECT_EQ(result.kernel.find("index_offset1"), std::string::npos)
      << "identical index views must share one layer-2 index_offset.";
  EXPECT_EQ(result.kernel.find("GetAddressUb(context.policy"), std::string::npos)
      << "staged (kStrided) transit must not emit whole-chain GetAddressUb calls.";
  EXPECT_NE(result.kernel.find("h.input_axis_stride1 = h.input_axis_stride0;"), std::string::npos)
      << "followers must copy the leader's hoisted stride instead of re-reading UB.";
  EXPECT_NE(result.kernel.find("value1 = context.in1[input_offset0];"), std::string::npos)
      << "followers must reuse the leader's input_offset (identical geometry).";
  EXPECT_NE(result.kernel.find("value5 = context.in5[input_offset0];"), std::string::npos);
  // 调用入口不变：仍走 IndirectLoadSimtFused（ctx 已缩小到指针/标量级，按值安全）。
  EXPECT_NE(result.kernel.find("AscendC::IndirectLoadSimtFused<FusedBody"), std::string::npos);
}

TEST(IndirectLoadCodegenFusedGroupTest, OverBudgetMixedInputStridesKeepsLayer12Sharing) {
  // [分层共享·mixed 几何组] 6 路：成员 0-2 基础 input 视图（2× 行距），成员 3-5 异
  // input 视图（4× 行距 + 轴步长 2）——同 output/index 视图、异 input 视图。预期：
  // 层1（坐标分解）单份（coords 仅 0）、层2（index_offset）单份（仅 index_offset0）、
  // 层3/全组拆两组（tbuf0/tbuf1 各一、input_base0/input_base3 各一、组内 follower
  // 复用各自组首 input_offset/hoisted stride）。TBuf 预算契约：实分配 = 2×
  // sizeof(Policy) ≤ tiling 预留（Σ member_count×232）。liveness 期望 12+4+2×4=24
  // 个提升字段（全共享 20、整链 152）——mixed 组从"拆单成员组回 152"降为 24。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  const size_t member_count = 6UL;
  std::vector<af::DataType> input_dtypes(member_count, ge::DT_FLOAT16);
  input_dtypes.push_back(ge::DT_INT64);
  AscBackendGraph backend("fused_group_mixed_ut_host", input_dtypes, {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexMultiGatherGraph(member_count, true));
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  // 分层三件套与组结构。
  EXPECT_NE(result.kernel.find("IndirectLoadSimtDecomposeCoordsUb(context.policy0, output_index)"), std::string::npos);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtIndexOffsetFromCoordsUb(context.policy0, coords0)"), std::string::npos);
  // 层1/层2 仍单份（同 output/index 视图）：无 coords1 / index_offset1。
  EXPECT_EQ(result.kernel.find("coords1"), std::string::npos)
      << "mixed group must still share one layer-1 coordinate decomposition.";
  EXPECT_EQ(result.kernel.find("index_offset1"), std::string::npos)
      << "mixed group must still share one layer-2 index_offset.";
  // 层3/全组拆两组：恰两个 TBuf（tbuf0/tbuf1，无 tbuf2），input_base 逐组首。
  EXPECT_EQ(PolicyTbufDeclPositions(result.kernel).size(), 2UL)
      << "two distinct input views must produce exactly two full groups.";
  EXPECT_NE(result.kernel.find("IndirectLoadSimtInputBaseFromCoordsUb(context.policy0, coords0)"), std::string::npos);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtInputBaseFromCoordsUb(context.policy3, coords0)"), std::string::npos)
      << "the second full group must emit its own layer-3 input_base (leader = member 3).";
  // 组内 follower 复用各自组首：组 0（成员 1/2），组 1（成员 4/5）。
  EXPECT_NE(result.kernel.find("value1 = context.in1[input_offset0];"), std::string::npos);
  EXPECT_NE(result.kernel.find("value4 = context.in4[input_offset3];"), std::string::npos)
      << "followers of the second group must reuse their own leader's input_offset.";
  EXPECT_NE(result.kernel.find("h.input_axis_stride1 = h.input_axis_stride0;"), std::string::npos);
  EXPECT_NE(result.kernel.find("h.input_axis_stride4 = h.input_axis_stride3;"), std::string::npos);
  // TBuf 预算契约：逐 TBuf 恒 sizeof(Policy)（不放大到组总量）。
  EXPECT_EQ(result.kernel.find("fused_pol_sz"), std::string::npos)
      << "per-TBuf size must be the exact sizeof(Policy), not the whole-group total.";
}

TEST(IndirectLoadCodegenFusedGroupTest, OverBudgetAxisStrideDiffStillSharesLayer12) {
  // [层1 键收窄回归] 轴步长静态 1 vs 2（常量表达式 → case 标签 InputAxisStride
  // 1ULL/2ULL 不同、全组键必然拆分），但坐标分解只用输出 dims——键收窄后层1/层2
  // 仍共享（coords/index_offset 各单份），层3/全组按 input 拆两组。收窄前该形态
  // 层1 会随标签分裂出 coords1（本用例第一版失败现场）。
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  const size_t member_count = 6UL;
  std::vector<af::DataType> input_dtypes(member_count, ge::DT_FLOAT16);
  input_dtypes.push_back(ge::DT_INT64);
  AscBackendGraph backend("fused_group_axisstride_ut_host", input_dtypes, {ge::DT_FLOAT16});
  const auto graph = backend.Finalize(BuildSharedIndexMultiGatherGraph(member_count, false, true));
  ASSERT_NE(graph, nullptr);
  optimize::Optimizer optimizer(optimize::OptimizerOptions{.graph_type = optimize::GraphType::kFusedAscBackend});
  ascir::FusedScheduledResult scheduled_result;
  ASSERT_EQ(optimizer.Optimize(graph, scheduled_result), af::SUCCESS);

  codegen::Codegen codegen(codegen::CodegenOptions{});
  codegen::CodegenResult result;
  ASSERT_EQ(codegen.Generate({}, scheduled_result, result), af::SUCCESS);
  // 层1/层2 仍共享：无 coords1 / index_offset1（标签 InputAxisStride 1 vs 2 不再
  // 参与层1 键）。
  EXPECT_EQ(result.kernel.find("coords1"), std::string::npos)
      << "axis-stride difference (static tag field) must not split layer-1 coords sharing.";
  EXPECT_EQ(result.kernel.find("index_offset1"), std::string::npos)
      << "axis-stride difference must not split layer-2 index_offset sharing.";
  EXPECT_NE(result.kernel.find("IndirectLoadSimtDecomposeCoordsUb(context.policy0, output_index)"), std::string::npos);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtIndexOffsetFromCoordsUb(context.policy0, coords0)"), std::string::npos);
  // 层3/全组按 input 拆两组：tbuf0/tbuf1 各一、无 tbuf2，input_base 逐组首。
  EXPECT_EQ(PolicyTbufDeclPositions(result.kernel).size(), 2UL);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtInputBaseFromCoordsUb(context.policy0, coords0)"), std::string::npos);
  EXPECT_NE(result.kernel.find("IndirectLoadSimtInputBaseFromCoordsUb(context.policy3, coords0)"), std::string::npos);
  // 组内 follower 复用各自组首的 input_offset 与 hoisted stride。
  EXPECT_NE(result.kernel.find("value1 = context.in1[input_offset0];"), std::string::npos);
  EXPECT_NE(result.kernel.find("value4 = context.in4[input_offset3];"), std::string::npos);
  EXPECT_NE(result.kernel.find("h.input_axis_stride1 = h.input_axis_stride0;"), std::string::npos);
  EXPECT_NE(result.kernel.find("h.input_axis_stride4 = h.input_axis_stride3;"), std::string::npos);
}

// [嵌套发射·多个 index 共享组] 偶数成员读稠密 index A、奇数成员读行距 2×width 的 index B，值表行距逐成员
// 互异：层1/层2 变量在首次进入所属子树时声明，成员块按嵌套序发射——index_offset1（index B）位于 index A
// 子树最后一个成员块之后、index B 子树首个成员块之前。全部前置形态会把所有层2 变量提到首个成员块之前
// （同时存活到求值末）；嵌套后同时存活的层2 变量只有当前子树的一份。计算量不变：各声明恰一次。
TEST(IndirectLoadCodegenFusedGroupTest, StagedDecodeEmitsMemberBlocksInNestedLayerOrder) {
  codegen::CodegenResult result;
  std::vector<af::DataType> input_dtypes(kNestedOrderMemberCount, ge::DT_FLOAT16);
  input_dtypes.push_back(ge::DT_INT64);
  input_dtypes.push_back(ge::DT_INT64);
  ASSERT_TRUE(GenerateWithPlatform("fused_group_nested_order_ut_host", input_dtypes, BuildNestedOrderMultiGatherGraph(),
                                   result));
  const std::string &kernel = result.kernel;
  const auto find = [&kernel](const std::string &text) { return kernel.find(text); };
  const auto input_base = [&find](const size_t k) {
    return find("IndirectLoadSimtInputBaseFromCoordsUb(context.policy" + std::to_string(k) + ", coords0)");
  };
  // 形态锚点：UB 中转 + 三步分层；坐标共享组 1 个、index 共享组 2 个（组首成员 0 / 1）、完全共享组 6 个。
  const std::string coords0 = "IndirectLoadSimtDecomposeCoordsUb(context.policy0, output_index)";
  const std::string index_offset0 = "IndirectLoadSimtIndexOffsetFromCoordsUb(context.policy0, coords0)";
  const std::string index_offset1 = "IndirectLoadSimtIndexOffsetFromCoordsUb(context.policy1, coords0)";
  ASSERT_NE(find(coords0), std::string::npos) << kernel;
  ASSERT_NE(find(index_offset0), std::string::npos) << kernel;
  ASSERT_NE(find(index_offset1), std::string::npos) << kernel;
  for (size_t k = 0UL; k < kNestedOrderMemberCount; ++k) {
    ASSERT_NE(input_base(k), std::string::npos) << "member " << k << '\n' << kernel;
  }
  EXPECT_EQ(find("coords1"), std::string::npos) << kernel;
  EXPECT_EQ(find("GetAddressUb(context.policy"), std::string::npos) << kernel;
  EXPECT_EQ(PolicyTbufDeclPositions(kernel).size(), kNestedOrderMemberCount) << kernel;
  // 嵌套序：coords0 → index_offset0 → index A 子树（成员 0/2/4）→ index_offset1 → index B 子树（成员 1/3/5）。
  EXPECT_LT(find(coords0), find(index_offset0));
  EXPECT_LT(find(index_offset0), input_base(0));
  EXPECT_LT(input_base(0), input_base(2));
  EXPECT_LT(input_base(2), input_base(4));
  EXPECT_LT(input_base(4), find(index_offset1));
  EXPECT_LT(find(index_offset1), input_base(1));
  EXPECT_LT(input_base(1), input_base(3));
  EXPECT_LT(input_base(3), input_base(5));
  EXPECT_EQ(CountOccurrences(kernel, "const uint64_t index_offset0 = "), 1UL) << kernel;
  EXPECT_EQ(CountOccurrences(kernel, "const uint64_t index_offset1 = "), 1UL) << kernel;
}

// [嵌套发射·单个 index 共享组] 共 index 形态（层1/层2 各一组）嵌套序即全组号升序：coords0 / index_offset0
// 仍先于首个成员块声明、各恰一次，位于各完全共享组的层3 input_base 之前——生成文本不因嵌套发射而变化。
TEST(IndirectLoadCodegenFusedGroupTest, StagedDecodeKeepsLayer12UpfrontForSingleIndexGroup) {
  codegen::CodegenResult result;
  std::vector<af::DataType> input_dtypes(6UL, ge::DT_FLOAT16);
  input_dtypes.push_back(ge::DT_INT64);
  ASSERT_TRUE(GenerateWithPlatform("fused_group_nested_shared_ut_host", input_dtypes,
                                   BuildSharedIndexMultiGatherGraph(6UL, true), result));
  const std::string &kernel = result.kernel;
  const auto find = [&kernel](const std::string &text) { return kernel.find(text); };
  const std::string coords0 = "IndirectLoadSimtDecomposeCoordsUb(context.policy0, output_index)";
  const std::string index_offset0 = "IndirectLoadSimtIndexOffsetFromCoordsUb(context.policy0, coords0)";
  const std::string input_base0 = "IndirectLoadSimtInputBaseFromCoordsUb(context.policy0, coords0)";
  const std::string input_base3 = "IndirectLoadSimtInputBaseFromCoordsUb(context.policy3, coords0)";
  ASSERT_NE(find(input_base3), std::string::npos) << kernel;
  EXPECT_LT(find(coords0), find(index_offset0));
  EXPECT_LT(find(index_offset0), find(input_base0));
  EXPECT_LT(find(input_base0), find(input_base3));
  EXPECT_EQ(CountOccurrences(kernel, "const uint64_t index_offset0 = "), 1UL) << kernel;
}

namespace {
// [P1-2 回归] rank-5（sizes [2,2,2,2,16]、gather 轴 4）、成员值表视图互异的多路 gather：输出/索引
// 视图稠密；值表尾维放宽到 2^33（强制 u64 偏移体），成员 k 的最外层 stride 乘 2×(k+1)——padding +
// 逐成员不同几何，使每个成员各自成一个共享组（每组一份 Policy）。
std::shared_ptr<af::AscGraph> BuildRankFiveDistinctGeometryGraph(const size_t member_count) {
  auto graph = std::make_shared<af::AscGraph>("fused_group_policy_reserve_ut_graph");
  std::vector<af::Expression> sizes;
  std::vector<af::AxisId> axes;
  for (size_t i = 0UL; i < kRankFive; ++i) {
    sizes.push_back(graph->CreateSizeVar(i + 1UL == kRankFive ? 16L : 2L));
    axes.push_back(graph->CreateAxis("p" + std::to_string(i), sizes.back()).id);
  }
  const std::vector<af::Expression> output_strides = RowMajorStrides(sizes);
  std::vector<af::Expression> table_sizes = sizes;
  table_sizes.back() = graph->CreateSizeVar(1LL << 33);
  const std::vector<af::Expression> table_strides = RowMajorStrides(table_sizes);
  AddRankFiveIndexInput(*graph, axes, sizes, output_strides, member_count);
  for (size_t k = 0UL; k < member_count; ++k) {
    std::vector<af::Expression> member_strides = table_strides;
    member_strides.front() = af::sym::Mul(table_strides.front(), af::Symbol(static_cast<int64_t>(2UL * (k + 1UL))));
    AddRankFiveGatherMember(*graph, axes, k, table_sizes, member_strides, sizes, output_strides);
  }
  AddChainStoreOutput(*graph, axes, sizes, output_strides, member_count);
  return graph;
}

}  // namespace

// [P1-1 回归] policy TBuf（连同 InitBuffer）必须位于循环嵌套之外、每 kernel 声明一次：逐 tile
// 调用形态（共享尾轴 Sum 后置 Reduce 的 6 路 gather）下 fused 调用体落在 tile 循环体内，而
// TPipe::InitBuffer 从单调游标切分 UB、逐迭代重复消耗预算，tiling 只预留一份——多 tile 时自第二个
// 迭代起即可能 InitBuffer 失败、policy 写到错误位置。判定用块深度扫描，不依赖循环变量名。
// 走 torch（inductor）入口生成：水平融合只属于 torch 后端，设备代码生成各后端共用。
TEST(IndirectLoadCodegenFusedGroupTest, UbMergeNoReduceFusedSimtGroupCoversMultiRowTile) {
  // [L3 UB 归并无共享 Reduce·多行 tile] fused 调用逐 tile 发射，actual_size 必须是 tile 元素计数
  // （k × R，含调度期求解的 TileInner），不能退化为仅尾轴宽 R 的常量——否则单行 tile 下每核按行
  // 循环（baize rand_fuzz_0017：每核 1299 次 3 元素的 SIMT VF_CALL，ratio 0.2）。行数取 4096 使
  // tile 行数 k > 1 不可回避
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  const auto graph = BuildUbMergeNoReduceDualGatherGraph(4096L);
  ASSERT_NE(graph, nullptr);
  codegen::CodegenResult result;
  ASSERT_TRUE(GenerateFusedKernel("fused_group_l3_multi_row_ut_host", {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT64},
                                  graph, result));
  ASSERT_NE(result.kernel.find("// IndirectLoad SIMT Fused"), std::string::npos) << result.kernel;
  EXPECT_NE(result.kernel.find("UB merge"), std::string::npos) << result.kernel;
  const auto call_pos = result.kernel.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx");
  ASSERT_NE(call_pos, std::string::npos) << result.kernel;
  const auto call_end = result.kernel.find(");", call_pos);
  ASSERT_NE(call_end, std::string::npos) << result.kernel;
  const std::string call_text = result.kernel.substr(call_pos, call_end - call_pos);
  EXPECT_EQ(call_text.find("_loop_size"), std::string::npos)
      << "L3 UB merge must use per-tile element count, not whole-core loop size.";
  EXPECT_FALSE(EnclosingForHeader(result.kernel, call_pos).empty())
      << "L3 UB merge fused call must stay inside the tile loop.\n"
      << result.kernel;
  // 第 3 实参 actual_size = k × R：尾轴宽 R=16，单行 tile 的产物是该裸常量
  const std::string size_prefix = "fctx, static_cast<uint32_t>(";
  const auto size_begin = call_text.find(size_prefix);
  ASSERT_NE(size_begin, std::string::npos) << call_text;
  const auto size_end = call_text.find("), (static_cast<", size_begin);
  ASSERT_NE(size_end, std::string::npos) << call_text;
  const std::string actual_size =
      call_text.substr(size_begin + size_prefix.size(), size_end - size_begin - size_prefix.size());
  EXPECT_NE(actual_size, "16") << "actual_size must cover the solved tile rows (k × R), got [" << actual_size << "]";
}

TEST(IndirectLoadCodegenFusedGroupTest, PolicyTbufStaysOutsideTileLoopForPerTileInvocation) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  const size_t member_count = 6UL;
  std::vector<af::DataType> input_dtypes(member_count, ge::DT_FLOAT16);
  input_dtypes.push_back(ge::DT_INT64);
  codegen::CodegenResult result;
  ASSERT_TRUE(GenerateFusedKernel("fused_group_policy_loop_ut_host", input_dtypes,
                                  BuildSharedIndexMultiGatherGraph(member_count, false, false, true), result, true));
  // 形态锚点：逐 tile 调用（fused 调用体在 tile 循环内）+ UB 中转（6 路同几何共享一份 policy TBuf）。
  const size_t call_pos = result.kernel.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx");
  ASSERT_NE(call_pos, std::string::npos) << result.kernel;
  EXPECT_FALSE(EnclosingForHeader(result.kernel, call_pos).empty())
      << "post-reduce fused group must keep the per-tile invocation form.\n"
      << result.kernel;
  const auto decl_positions = PolicyTbufDeclPositions(result.kernel);
  ASSERT_EQ(decl_positions.size(), 1UL) << result.kernel;
  for (const size_t pos : decl_positions) {
    EXPECT_TRUE(EnclosingForHeader(result.kernel, pos).empty())
        << "policy TBuf InitBuffer is emitted inside tile loop [" << EnclosingForHeader(result.kernel, pos)
        << "]: UB is consumed once per tile iteration while tiling reserves a single copy.\n"
        << result.kernel;
  }
}

// [P1-2 回归] torch（inductor）路径的 tiling 必须在 UB 上限上扣掉 policy 区：Σ变体 Σ组
// sizeof(Policy)。#3388 的 tiling 预留按 member_count × 232B（仅 kStrided R4 u64 成立）且只扣在
// GE 的 TilingFunc 上，inductor 入口一分未扣；rank=5 时逐 TBuf (7×5+1)×8 = 288B——3 个几何互异
// 成员 3 组实配 864B。tiling 会把预算用满，缺口足以让最后一个 InitBuffer 失败。GE 路径不扣
// （水平融合只属于 torch 后端），同图经 Codegen::Generate 产出的 TilingFunc 不含扣减。
TEST(IndirectLoadCodegenFusedGroupTest, PolicyTbufReserveCoversRankFivePolicyBytes) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);

  std::vector<af::DataType> input_dtypes(3UL, ge::DT_FLOAT16);
  input_dtypes.push_back(ge::DT_INT64);
  codegen::CodegenResult inductor;
  ASSERT_TRUE(GenerateFusedKernel("fused_group_policy_reserve_ut_host", input_dtypes,
                                  BuildRankFiveDistinctGeometryGraph(3UL), inductor, true));
  // 形态锚点：3 个几何互异成员 → 3 个共享组，逐 TBuf sizeof(Policy) = 288B（kStrided R5 u64）。
  ASSERT_EQ(PolicyTbufDeclPositions(inductor.kernel).size(), 3UL) << inductor.kernel;
  const uint64_t policy_bytes = ParsePolicyBytes(inductor.kernel);
  ASSERT_EQ(policy_bytes, 288UL) << inductor.kernel;
  const uint64_t reserve = ParseU64After(inductor.tiling, "effective_res_limit.ub_size -= ");
  ASSERT_GT(reserve, 0UL) << "fused policy reserve is missing from the torch (inductor) tiling:\n" << inductor.tiling;
  EXPECT_GE(reserve, 3UL * policy_bytes) << "inductor tiling reserve(" << reserve << ")B < kernel policy region("
                                         << 3UL * policy_bytes
                                         << "B): the policy region overruns the planned UB budget.";
  // GE 路径产物不变：TilingFunc 不含 policy 扣减。
  codegen::CodegenResult ge_result;
  ASSERT_TRUE(GenerateFusedKernel("fused_group_policy_reserve_ut_host", input_dtypes,
                                  BuildRankFiveDistinctGeometryGraph(3UL), ge_result));
  // 精确匹配扣减形态：GE 产物含既有平台预留语句 `ub_size -= (...) ? 256 : 0`，不能宽匹配。
  EXPECT_EQ(ge_result.tiling.find("effective_res_limit.ub_size -= "), std::string::npos) << ge_result.tiling;
  EXPECT_EQ(ge_result.tiling.find("limit.ub_size = limit.ub_size - "), std::string::npos) << ge_result.tiling;
}

// [P1-2] policy UB 预留上界（调度侧 SimtFusedPolicyUbReserveBytes）按成员策略布局求和，须覆盖
// 内核实配的全部偏移位宽变体：单宽度 u64 主体（8B）/ 全员 u32（4B）/ 双发（u64 + u32 两套 body）。
TEST(IndirectLoadCodegenFusedGroupTest, PolicyUbReserveUpperBoundCoversOffsetWidthVariants) {
  namespace il = ascgen_utils::indirect_load;
  const auto reserve = [](const il::SimtAddressPolicy policy_case, const std::vector<il::SimtOffsetWidth> &offsets) {
    std::vector<il::SimtFusedMemberPolicy> members;
    for (const il::SimtOffsetWidth offset_width : offsets) {
      const bool embedding = policy_case == il::SimtAddressPolicy::kEmbedding;
      members.push_back({policy_case, offset_width, embedding ? 2U : 5U, embedding ? 0L : 4L});
    }
    return il::SimtFusedPolicyUbReserveBytes(members);
  };
  using Width = il::SimtOffsetWidth;
  using Policy = il::SimtAddressPolicy;
  // kStrided R5：u64 主体每成员 (7×5+1)×8 = 288B；全员 u32 为 144B；混入一个 u64 成员即回 u64 主体。
  EXPECT_EQ(reserve(Policy::kStrided, {Width::kUint64, Width::kUint64, Width::kUint64}), 3UL * 288UL);
  EXPECT_EQ(reserve(Policy::kStrided, {Width::kUint32, Width::kUint32, Width::kUint32}), 3UL * 144UL);
  EXPECT_EQ(reserve(Policy::kStrided, {Width::kUint32, Width::kUint32, Width::kUint64}), 3UL * 288UL);
  // kEmbedding R2/A0 双发（u64 + u32 两套 body）：每成员 (5×2+1)×8 + (5×2+1)×4 = 88 + 44B；
  // 全员 u32 只有单套 u32 body。
  EXPECT_EQ(reserve(Policy::kEmbedding, {Width::kUint64, Width::kUint32}), 2UL * 132UL);
  EXPECT_EQ(reserve(Policy::kEmbedding, {Width::kUint32, Width::kUint32}), 2UL * 44UL);
}

// [ST 增量覆盖率] SimtFusedPolicyBytes/SimtFusedParamsBytes 的逐 case 布局是 fused policy
// UB 预留与 codegen static_assert 的共同真值源，六个 SimtAddressPolicy 变体都须被
// codegen_st 实际执行（本文件经 tests/st/codegen/CMakeLists.txt 复用进 ST 二进制）。
// 同时覆盖 SimtFusedEmitsDualOffsetBody 的非 kEmbedding / R!=2 / A!=0 早退分支。
TEST(IndirectLoadCodegenFusedGroupTest, PolicyByteLayoutCoversAllAddressPolicyCases) {
  namespace il = ascgen_utils::indirect_load;
  using Policy = il::SimtAddressPolicy;
  using Width = il::SimtOffsetWidth;
  constexpr size_t kRank = 5UL;
  constexpr size_t kOffsetSize = 8UL;
  // Policy 布局：kStaticPowerOfTwo=1；kStaticInner=2×S；kStructuredMagic=7×S；
  // kEmbedding=(5R+1)×S；kRecursive=(4R+1)×S；kStrided=(7R+1)×S。
  EXPECT_EQ(il::SimtFusedPolicyBytes(Policy::kStaticPowerOfTwo, kRank, kOffsetSize), 1UL);
  EXPECT_EQ(il::SimtFusedPolicyBytes(Policy::kStaticInner, kRank, kOffsetSize), 2UL * kOffsetSize);
  EXPECT_EQ(il::SimtFusedPolicyBytes(Policy::kStructuredMagic, kRank, kOffsetSize), 7UL * kOffsetSize);
  EXPECT_EQ(il::SimtFusedPolicyBytes(Policy::kEmbedding, kRank, kOffsetSize), (5UL * kRank + 1UL) * kOffsetSize);
  EXPECT_EQ(il::SimtFusedPolicyBytes(Policy::kRecursive, kRank, kOffsetSize), (4UL * kRank + 1UL) * kOffsetSize);
  EXPECT_EQ(il::SimtFusedPolicyBytes(Policy::kStrided, kRank, kOffsetSize), (7UL * kRank + 1UL) * kOffsetSize);
  // Params 布局：kStaticPowerOfTwo=1；kStaticInner=S；kStructuredMagic=4×S；
  // kRecursive=2R×S；kEmbedding/kStrided 共用 default = 3R×S。
  EXPECT_EQ(il::SimtFusedParamsBytes(Policy::kStaticPowerOfTwo, kRank, kOffsetSize), 1UL);
  EXPECT_EQ(il::SimtFusedParamsBytes(Policy::kStaticInner, kRank, kOffsetSize), kOffsetSize);
  EXPECT_EQ(il::SimtFusedParamsBytes(Policy::kStructuredMagic, kRank, kOffsetSize), 4UL * kOffsetSize);
  EXPECT_EQ(il::SimtFusedParamsBytes(Policy::kEmbedding, kRank, kOffsetSize), 3UL * kRank * kOffsetSize);
  EXPECT_EQ(il::SimtFusedParamsBytes(Policy::kRecursive, kRank, kOffsetSize), 2UL * kRank * kOffsetSize);
  EXPECT_EQ(il::SimtFusedParamsBytes(Policy::kStrided, kRank, kOffsetSize), 3UL * kRank * kOffsetSize);
  // 双发资格判据：仅全员 kEmbedding R2/A0 且存在 u64 偏移成员时为 true（全 u32 单发），其余早退 false。
  const auto dual = [](Policy policy_case, Width offset_width, uint32_t rank, int64_t axis) {
    return il::SimtFusedEmitsDualOffsetBody({{policy_case, offset_width, rank, axis}});
  };
  EXPECT_FALSE(dual(Policy::kStrided, Width::kUint64, 5U, 4L));
  EXPECT_FALSE(dual(Policy::kEmbedding, Width::kUint64, 3U, 0L));
  EXPECT_FALSE(dual(Policy::kEmbedding, Width::kUint64, 2U, 1L));
  EXPECT_TRUE(dual(Policy::kEmbedding, Width::kUint64, 2U, 0L));
  EXPECT_FALSE(dual(Policy::kEmbedding, Width::kUint32, 2U, 0L));
}

namespace {
// rank-5 形态（sizes [2,2,2,2,16]、gather 轴 4）的公共视图几何。
struct RankFiveGeometry {
  std::vector<af::AxisId> axes;
  std::vector<af::Expression> sizes;
  std::vector<af::Expression> output_strides;
  std::vector<af::Expression> table_sizes;
  std::vector<af::Expression> table_strides;
};

RankFiveGeometry MakeRankFiveGeometry(af::AscGraph &graph) {
  RankFiveGeometry geometry;
  for (size_t i = 0UL; i < kRankFive; ++i) {
    geometry.sizes.push_back(graph.CreateSizeVar(i + 1UL == kRankFive ? 16L : 2L));
    geometry.axes.push_back(graph.CreateAxis("q" + std::to_string(i), geometry.sizes.back()).id);
  }
  geometry.output_strides = RowMajorStrides(geometry.sizes);
  geometry.table_sizes = geometry.sizes;
  geometry.table_sizes.back() = graph.CreateSizeVar(1LL << 33);
  geometry.table_strides = RowMajorStrides(geometry.table_sizes);
  return geometry;
}

// [policy 读 volatile 阈值] 自带一张 index 张量的成员 k（index 首维步长乘 k+1，值表首维步长乘
// 2×(k+1)）：每个成员 index 互异（D 类），最坏几何。成员节点名沿用 p_ 前缀，归并链与输出复用
// AddChainStoreOutput。
void AddRankFiveOwnIndexMember(af::AscGraph &graph, const RankFiveGeometry &geometry, const size_t k,
                               const size_t member_count) {
  const std::string suffix = std::to_string(k);
  std::vector<af::Expression> index_strides = geometry.output_strides;
  index_strides.front() = af::sym::Mul(geometry.output_strides.front(), af::Symbol(static_cast<int64_t>(k + 1UL)));
  af::ascir_op::Data indices(("p_own_indices" + suffix).c_str(), graph);
  indices.ir_attr.SetIndex(static_cast<int32_t>(member_count + k));
  SetOpView(indices, ge::DT_INT64, geometry.axes, geometry.sizes, index_strides);
  af::ascir_op::Load index_load(("p_own_index_load" + suffix).c_str());
  graph.AddNode(index_load);
  index_load.x = indices.y;
  SetOpView(index_load, ge::DT_INT64, geometry.axes, geometry.sizes, index_strides);
  std::vector<af::Expression> member_strides = geometry.table_strides;
  member_strides.front() =
      af::sym::Mul(geometry.table_strides.front(), af::Symbol(static_cast<int64_t>(2UL * (k + 1UL))));
  af::ascir_op::Data input(("p_own_input" + suffix).c_str(), graph);
  input.ir_attr.SetIndex(static_cast<int32_t>(k));
  SetOpView(input, ge::DT_FLOAT16, geometry.axes, geometry.table_sizes, member_strides);
  af::ascir_op::Load input_load(("p_own_input_load" + suffix).c_str());
  graph.AddNode(input_load);
  input_load.x = input.y;
  SetOpView(input_load, ge::DT_FLOAT16, geometry.axes, geometry.table_sizes, member_strides);
  af::Operator index_op =
      af::OpDescUtils::CreateOperatorFromNode(graph.FindNode(("p_own_index_load" + suffix).c_str()));
  af::ascir_op::IndirectLoad indirect_load(("p_indirect_load" + suffix).c_str());
  graph.AddNode(indirect_load);
  indirect_load.x1 = input_load.y;
  indirect_load.x2 = af::AscOpOutput(&index_op, 0U);
  indirect_load.ir_attr.SetAxis(static_cast<int64_t>(kRankFive - 1UL));
  indirect_load.ir_attr.SetNegative_index_support(true);
  indirect_load.ir_attr.SetNeed_check_bound(true);
  indirect_load.ir_attr.SetMax(geometry.table_sizes.back());
  SetOpView(indirect_load, ge::DT_FLOAT16, geometry.axes, geometry.sizes, geometry.output_strides);
}

std::shared_ptr<af::AscGraph> BuildRankFiveDistinctIndexGraph(const size_t member_count) {
  auto graph = std::make_shared<af::AscGraph>("fused_group_policy_volatile_ut_graph");
  const RankFiveGeometry geometry = MakeRankFiveGeometry(*graph);
  for (size_t k = 0UL; k < member_count; ++k) {
    AddRankFiveOwnIndexMember(*graph, geometry, k, member_count);
  }
  AddChainStoreOutput(*graph, geometry.axes, geometry.sizes, geometry.output_strides, member_count);
  return graph;
}

// 生成内核里是否出现单次 fused 调用、线程档、policy 指针字段的出现次数（字段声明 + 回填强转各一次）。
codegen::CodegenResult GenerateDistinctIndexKernel(const size_t members, const uint32_t tier,
                                                   const size_t policy_fields) {
  std::vector<af::DataType> input_dtypes(members, ge::DT_FLOAT16);
  input_dtypes.insert(input_dtypes.end(), members, ge::DT_INT64);
  codegen::CodegenResult result;
  EXPECT_TRUE(GenerateFusedKernel("fused_group_policy_volatile_ut_host", input_dtypes,
                                  BuildRankFiveDistinctIndexGraph(members), result));
  EXPECT_NE(result.kernel.find("AscendC::IndirectLoadSimtFused<FusedBody>(ftgt, fctx"), std::string::npos)
      << result.kernel;
  EXPECT_NE(result.kernel.find("kMaxThreadTier = " + std::to_string(tier) + "U"), std::string::npos) << result.kernel;
  EXPECT_NE(result.kernel.find("IndirectLoadSimtDecomposeCoordsUb(context.policy0, output_index)"), std::string::npos)
      << result.kernel;
  const std::string field = "__ubuf__ const AscendC::Internal::IndirectLoadSimtCaseSelector<FusedCase";
  EXPECT_EQ(CountOccurrences(result.kernel, field), policy_fields) << result.kernel;
  return result;
}
}  // namespace

// [policy 读 volatile 阈值] 同一最坏几何（rank 5、index 互异；链形归并使线程档为 256，该档 T_d = 10）下，
// 成员数跨过阈值即切换发射形态：9 路不开——与 develop 的内核逐字节相同（热字段手动提升到循环外、ctx
// 指针字段不带 volatile）；10 路开——不做手动提升、ctx 指针字段带 volatile（policy 读不得被外提）。
TEST(IndirectLoadCodegenFusedGroupTest, PolicyVolatileFollowsStackFrameThreshold) {
  PlatformContextReset platform_reset;
  ge::PlatformContext::GetInstance().Reset();
  ge::PlatformInfo platform_info;
  platform_info.soc_ver = "3510";
  platform_info.ub_size = 256 * 1024;
  platform_info.aiv_num = 48;
  ge::PlatformContext::GetInstance().SetPlatformInfo(platform_info);
  const std::string volatile_prefix = "volatile __ubuf__ const AscendC::Internal::IndirectLoadSimtCaseSelector<";

  const codegen::CodegenResult small = GenerateDistinctIndexKernel(9UL, 256U, 18UL);
  EXPECT_NE(small.kernel.find("// simt fused policy volatile: 0"), std::string::npos) << small.kernel;
  EXPECT_NE(small.kernel.find("enum : bool { kHasHoistedPolicy = true }"), std::string::npos) << small.kernel;
  EXPECT_NE(small.kernel.find("struct HoistedPolicy {"), std::string::npos) << small.kernel;
  EXPECT_NE(small.kernel.find("static_cast<OffsetType>(hoisted.input_axis_stride0)"), std::string::npos);
  EXPECT_EQ(CountOccurrences(small.kernel, volatile_prefix), 0UL) << small.kernel;

  const codegen::CodegenResult large = GenerateDistinctIndexKernel(10UL, 256U, 20UL);
  EXPECT_NE(large.kernel.find("// simt fused policy volatile: 1"), std::string::npos) << large.kernel;
  EXPECT_NE(large.kernel.find("enum : bool { kHasHoistedPolicy = false }"), std::string::npos) << large.kernel;
  EXPECT_EQ(large.kernel.find("struct HoistedPolicy {"), std::string::npos) << large.kernel;
  EXPECT_NE(large.kernel.find("static_cast<OffsetType>(context.policy0->input_axis_stride)"), std::string::npos);
  EXPECT_EQ(CountOccurrences(large.kernel, volatile_prefix), 20UL) << large.kernel;
}
