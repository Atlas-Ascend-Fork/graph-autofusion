/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SCALAR_BROADCAST_OPTIMIZATION_H
#define OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SCALAR_BROADCAST_OPTIMIZATION_H
#include "base_graph_pass.h"

namespace optimize {
class ScalarBroadcastOptimizationPass final : public BaseGraphPass {
 public:
  ScalarBroadcastOptimizationPass() = default;
  ~ScalarBroadcastOptimizationPass() override = default;
  Status RunPass(af::AscGraph &graph) override;
  static Status IsNextNodeSupportScalarInput(const ascir::NodeView &brc_node, bool &is_supported,
                                             const af::AscNodePtr &first_brc_node);
  static Status GetNodeScalarInputList(const af::NodePtr &node, std::vector<bool> &is_scalar_list);

 private:
  // 是否为标量广播候选（Broadcast 且输入 repeats 全 1、非 CV 广播）
  static bool IsScalarBroadcastCandidate(const af::NodePtr &node, af::AscNodePtr &asc_node);
  // 处理一个标量广播：out-degree==1 走原有整体折叠；out-degree>1 只给 RandInt 克隆专属标量
  static Status OptimizeScalarBroadcast(const af::AscNodePtr &head_brc_node, af::AscGraph &graph);
  // 单输出（out-degree==1，含连续广播链）的整体折叠：保持原有行为
  static Status FullFoldSingleOutScalarBroadcast(const af::AscNodePtr &head_brc_node);
  // 整体折叠：把所有消费者改接标量源
  static Status RelinkAllConsumers(const af::AscNodePtr &head_brc_node, const af::AscNodePtr &tail_brc_node);
  // 待改接的 RandInt 输入项
  struct RerouteItem {
    af::OutDataAnchorPtr out_anchor;
    af::InDataAnchorPtr in_anchor;
    size_t input_index;
  };
  // 收集广播上"支持标量的 RandInt 消费者"
  static Status CollectRandIntReroutes(const af::AscNodePtr &tail_brc_node, std::vector<RerouteItem> &items);
  // 创建源 Scalar 的专属克隆，返回克隆的输出锚点
  static Status CreateScalarClone(const af::AscNodePtr &source, const std::string &clone_name, af::AscGraph &graph,
                                  af::OutDataAnchorPtr &clone_out);
  // 把收集到的 RandInt 输入改接到克隆标量
  static Status ApplyRandIntReroutes(const af::AscNodePtr &head_brc_node, const std::vector<RerouteItem> &items,
                                     const af::OutDataAnchorPtr &clone_out, bool &rerouted_any);
  // 处理共享广播的 RandInt 消费者：消费者全是 RandInt 时复用原 Scalar 并删除广播，
  // 否则给 RandInt 克隆专属 Scalar（避免 RandInt 与保留广播共用同一个 Scalar 导致下游非法）
  static Status CloneScalarForRandIntConsumers(const af::AscNodePtr &head_brc_node, const af::AscNodePtr &tail_brc_node,
                                               af::AscGraph &graph, bool &rerouted_any);
  // 删除一条（连续）广播链
  static Status RemoveBroadcastChain(const std::vector<af::AscNodePtr> &brc_chain);
};
}  // namespace optimize

#endif  // OPTIMIZE_PLATFORM_COMMON_GRAPH_PASS_SCALAR_BROADCAST_OPTIMIZATION_H
