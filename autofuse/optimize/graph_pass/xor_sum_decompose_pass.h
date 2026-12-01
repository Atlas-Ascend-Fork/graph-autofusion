/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_GRAPH_PASS_XOR_SUM_DECOMPOSE_PASS_H
#define OPTIMIZE_GRAPH_PASS_XOR_SUM_DECOMPOSE_PASS_H

#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "graph_utils.h"
#include "optimize/graph_pass/base_graph_pass.h"
#include "optimize/graph_pass/pass_utils.h"
#include "optimize/schedule_utils.h"

namespace optimize {
// 将 XorSum(x1, x2) 分解为 Sum(Xor(x1, x2))。
// XorSum 的设备 API ReduceXorSumExtend 是单次调用的二分归约实现，无法直接复用
// reduce 调度器的多轮分块累加框架；分解后由已支持的 Xor（elementwise）和
// Sum（多轮 reduce）承接，语义等价且可复用既有调度/codegen/tiling。
class XorSumDecomposePass final : public BaseGraphPass {
 public:
  XorSumDecomposePass() = default;
  ~XorSumDecomposePass() override = default;

  af::Status RunPass(af::AscGraph &graph) override {
    std::vector<af::AscNodePtr> xor_sum_nodes;
    for (const auto &node : graph.GetAllNodes()) {
      GE_ASSERT_NOTNULL(node);
      if (af::ops::IsOps<af::ascir_op::XorSum>(node)) {
        xor_sum_nodes.emplace_back(node);
      }
    }
    if (xor_sum_nodes.empty()) {
      GELOGD("No XorSum nodes found in graph, skip decompose");
      return af::SUCCESS;
    }

    for (const auto &xor_sum_node : xor_sum_nodes) {
      GE_CHK_STATUS_RET(DecomposeNode(graph, xor_sum_node), "Failed to decompose XorSum node [%s]",
                        xor_sum_node->GetName().c_str());
    }
    GE_ASSERT_SUCCESS(PassUtils::PruneGraph(graph));
    GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(graph));
    return af::SUCCESS;
  }

 private:
  static af::Status DecomposeNode(af::AscGraph &graph, const af::AscNodePtr &xor_sum_node) {
    constexpr size_t kXorSumInputCount = 2UL;
    auto inputs = xor_sum_node->GetInDataNodes();
    GE_ASSERT_TRUE(inputs.size() == kXorSumInputCount, "XorSum node [%s] should have 2 inputs, but got %zu",
                   xor_sum_node->GetName().c_str(), inputs.size());

    const auto &output_attr = xor_sum_node->outputs[0].attr;

    // Xor 输出与 XorSum 输入同形状：从输入 0 的生产者输出 anchor 获取张量属性，
    // 避免在张量信息补全前访问 XorSum inputs 的属性容器。
    auto first_in_anchor = xor_sum_node->GetInDataAnchor(0);
    GE_ASSERT_NOTNULL(first_in_anchor);
    auto first_src_out_anchor = first_in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(first_src_out_anchor);
    auto first_src_node = std::dynamic_pointer_cast<af::AscNode>(first_src_out_anchor->GetOwnerNode());
    GE_ASSERT_NOTNULL(first_src_node);
    const auto &input0_attr = first_src_node->outputs[first_src_out_anchor->GetIdx()].attr;

    // 1) Xor(x1, x2)：elementwise，输出形状与输入一致
    af::ascir_op::Xor xor_op((xor_sum_node->GetName() + "_Xor").c_str());
    auto xor_node = graph.AddNode(xor_op);
    GE_ASSERT_NOTNULL(xor_node);
    xor_node->attr.sched = xor_sum_node->attr.sched;
    xor_node->attr.api.compute_type = af::ComputeType::kComputeElewise;
    xor_node->attr.api.type = af::ApiType::kAPITypeCompute;
    xor_node->attr.api.unit = af::ComputeUnit::kUnitVector;
    xor_node->outputs[0].attr = input0_attr;

    // 2) Sum(xor)：沿用既有 reduce 调度/codegen，输出形状与 XorSum 一致
    af::ascir_op::Sum sum_op((xor_sum_node->GetName() + "_Sum").c_str());
    auto sum_node = graph.AddNode(sum_op);
    GE_ASSERT_NOTNULL(sum_node);
    sum_node->attr.sched = xor_sum_node->attr.sched;
    sum_node->attr.api.compute_type = af::ComputeType::kComputeReduce;
    sum_node->attr.api.type = af::ApiType::kAPITypeCompute;
    sum_node->attr.api.unit = af::ComputeUnit::kUnitVector;
    sum_node->outputs[0].attr = output_attr;

    // 3) 重连两个输入到 Xor
    for (size_t i = 0UL; i < kXorSumInputCount; ++i) {
      auto xor_sum_in_anchor = xor_sum_node->GetInDataAnchor(static_cast<int32_t>(i));
      GE_ASSERT_NOTNULL(xor_sum_in_anchor);
      auto src_out_anchor = xor_sum_in_anchor->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(src_out_anchor);
      GE_ASSERT_SUCCESS(af::GraphUtils::RemoveEdge(src_out_anchor, xor_sum_in_anchor));
      GE_ASSERT_SUCCESS(af::GraphUtils::AddEdge(src_out_anchor, xor_node->GetInDataAnchor(static_cast<int32_t>(i))));
    }
    GE_ASSERT_SUCCESS(af::GraphUtils::AddEdge(xor_node->GetOutDataAnchor(0), sum_node->GetInDataAnchor(0)));

    // 4) 重连输出到 Sum，并删除原 XorSum 节点
    GE_ASSERT_SUCCESS(
        PassUtils::RelinkAllOutNodeToSrc(xor_sum_node->GetOutDataAnchor(0), sum_node->GetOutDataAnchor(0)));
    auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
    GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::RemoveNodeWithoutRelink(compute_graph, xor_sum_node));

    GELOGD("Decomposed XorSum node [%s] into Xor [%s] + Sum [%s]", xor_sum_node->GetNamePtr(), xor_node->GetNamePtr(),
           sum_node->GetNamePtr());
    return af::SUCCESS;
  }
};
}  // namespace optimize

#endif  // OPTIMIZE_GRAPH_PASS_XOR_SUM_DECOMPOSE_PASS_H
