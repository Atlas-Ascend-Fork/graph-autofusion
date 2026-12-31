/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __AUTOFUSE_REDUCE_REUSE_UTILS_H__
#define __AUTOFUSE_REDUCE_REUSE_UTILS_H__

#include <algorithm>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ascir.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace af {
namespace ascir {

const std::string kNodeBroadcast = "Broadcast";

inline AscNodePtr GetReduceInputNode(const AscNode &node) {
  AscNodePtr input_node = nullptr;
  auto node_in_anchor = node.GetInDataAnchor(0);
  auto peer_out_anchor = node_in_anchor == nullptr ? nullptr : node_in_anchor->GetPeerOutAnchor();
  input_node =
      peer_out_anchor == nullptr ? nullptr : std::dynamic_pointer_cast<AscNode>(peer_out_anchor->GetOwnerNode());
  return input_node;
}

inline AscNodePtr GetReduceInputNode(const AscNodePtr &node) {
  return node == nullptr ? nullptr : GetReduceInputNode(*node);
}

inline bool HasSingleOutNode(const AscNodePtr &node) {
  return node == nullptr ? false : node->GetOutAllNodes().size() == 1UL;
}

inline bool IsBroadcastReduceAxis(const AscNode &broadcast, const AscNode &reduce) {
  AscNodeInputs broadcast_inputs = broadcast.inputs;
  AscNodeOutputs broadcast_outputs = broadcast.outputs;
  AscNodeInputs reduce_inputs = reduce.inputs;
  AscNodeOutputs reduce_outputs = reduce.outputs;
  const auto &broadcast_input = broadcast_inputs[0].attr;
  const auto &broadcast_output = broadcast_outputs[0].attr;
  const auto &reduce_input = reduce_inputs[0].attr;
  const auto &reduce_output = reduce_outputs[0].attr;
  for (size_t broadcast_pos = 0UL; broadcast_pos < broadcast_output.vectorized_axis.size(); ++broadcast_pos) {
    if (broadcast_pos >= broadcast_input.vectorized_strides.size() ||
        broadcast_pos >= broadcast_output.vectorized_strides.size()) {
      continue;
    }
    const bool is_broadcast_axis = SymbolicUtils::StaticCheckEq(broadcast_input.vectorized_strides[broadcast_pos],
                                                                sym::kSymbolZero) == TriBool::kTrue &&
                                   SymbolicUtils::StaticCheckEq(broadcast_output.vectorized_strides[broadcast_pos],
                                                                sym::kSymbolZero) != TriBool::kTrue;
    if (!is_broadcast_axis) {
      continue;
    }
    for (size_t reduce_pos = 0UL; reduce_pos < reduce_input.vectorized_axis.size(); ++reduce_pos) {
      if (reduce_pos >= reduce_input.vectorized_strides.size() ||
          reduce_pos >= reduce_output.vectorized_strides.size() ||
          broadcast_output.vectorized_axis[broadcast_pos] != reduce_input.vectorized_axis[reduce_pos]) {
        continue;
      }
      const bool is_reduce_axis = SymbolicUtils::StaticCheckEq(reduce_input.vectorized_strides[reduce_pos],
                                                               sym::kSymbolZero) != TriBool::kTrue &&
                                  SymbolicUtils::StaticCheckEq(reduce_output.vectorized_strides[reduce_pos],
                                                               sym::kSymbolZero) == TriBool::kTrue;
      if (is_reduce_axis) {
        return true;
      }
    }
  }
  return false;
}

constexpr int64_t kBinaryAccMaxSlots = 20;

inline bool IsAccumulationReduce(const AscNode &node) {
  const std::string type = node.GetType();
  return type == "Sum" || type == "Mean" || type == "Prod";
}

inline bool IsAxisValid(const AscGraphAttr &attr, int64_t axis_id) {
  return axis_id >= 0 && static_cast<size_t>(axis_id) < attr.axis.size() && attr.axis[axis_id] != nullptr;
}

inline bool IsReduceAxisInOutput(const AscTensorAttr &input, const AscTensorAttr &output, int64_t axis_id,
                                 int64_t &total_count, int64_t &valid_count) {
  const auto pos = std::find(output.axis.begin(), output.axis.end(), axis_id);
  if (pos == output.axis.end()) {
    return false;
  }
  const size_t index = static_cast<size_t>(std::distance(output.axis.begin(), pos));
  ++total_count;
  if (index >= input.strides.size() || index >= input.repeats.size() || index >= output.strides.size()) {
    return true;
  }
  const bool is_reduced = SymbolicUtils::StaticCheckEq(output.strides[index], sym::kSymbolZero) == TriBool::kTrue &&
                          (SymbolicUtils::StaticCheckEq(input.strides[index], sym::kSymbolZero) != TriBool::kTrue ||
                           SymbolicUtils::StaticCheckEq(input.repeats[index], sym::kSymbolOne) != TriBool::kTrue);
  valid_count += is_reduced ? 1 : 0;
  return true;
}

inline bool IsNeedMultiReduceInSchedule(const AscNode &node, int64_t loop_axis_id) {
  const auto graph = node.GetOwnerComputeGraph();
  if (graph == nullptr) {
    return false;
  }
  AscNodeInputs node_inputs = node.inputs;
  AscNodeOutputs node_outputs = node.outputs;
  if (node_inputs.Size() <= 0 || node_outputs().empty()) {
    return false;
  }
  const auto attr = graph->GetOrCreateAttrsGroup<AscGraphAttr>();
  if (attr == nullptr || !IsAxisValid(*attr, loop_axis_id)) {
    return false;
  }
  const AscTensorAttr &input = node_inputs[0].attr;
  const AscTensorAttr &output = node_outputs[0].attr;
  int64_t total_count = 0;
  int64_t valid_count = 0;
  std::function<void(int64_t)> visit = [&](int64_t axis_id) {
    if (!IsAxisValid(*attr, axis_id)) {
      return;
    }
    if (IsReduceAxisInOutput(input, output, axis_id, total_count, valid_count)) {
      return;
    }
    for (const int64_t from_id : attr->axis[axis_id]->from) {
      if (!IsAxisValid(*attr, from_id)) {
        continue;
      }
      if (IsReduceAxisInOutput(input, output, from_id, total_count, valid_count)) {
        return;
      }
      if (attr->axis[from_id]->type == Axis::Type::kAxisTypeOriginal) {
        continue;
      }
      for (const int64_t origin_id : attr->axis[from_id]->from) {
        visit(origin_id);
      }
    }
  };
  visit(loop_axis_id);
  return total_count == valid_count;
}

inline bool IsBinaryAccumEnabled(const AscNode &node) {
  const int64_t loop_axis_id = node.attr.sched.loop_axis;
  return IsAccumulationReduce(node) && IsNeedMultiReduceInSchedule(node, loop_axis_id);
}

inline bool HasUpstreamBroadcastOnReduceAxisImpl(const AscNode &current, const AscNode &reduce,
                                                 std::unordered_map<const AscNode *, bool> &cache,
                                                 std::unordered_set<const AscNode *> &visiting) {
  const auto cached = cache.find(&current);
  if (cached != cache.end()) {
    return cached->second;
  }

  if (!visiting.insert(&current).second) {
    return false;
  }

  if (current.GetType() == kNodeBroadcast && IsBroadcastReduceAxis(current, reduce)) {
    visiting.erase(&current);
    cache.emplace(&current, true);
    return true;
  }

  bool has_upstream = false;
  bool all_upstream_match = true;
  for (const auto &in_node : current.GetInDataNodes()) {
    auto asc_in_node = std::dynamic_pointer_cast<AscNode>(in_node);
    if (asc_in_node == nullptr) {
      continue;
    }
    has_upstream = true;
    if (!HasUpstreamBroadcastOnReduceAxisImpl(*asc_in_node, reduce, cache, visiting)) {
      all_upstream_match = false;
      break;
    }
  }

  visiting.erase(&current);
  const bool result = has_upstream && all_upstream_match;
  cache.emplace(&current, result);
  return result;
}

// 用于检查 Reduce 上游是否存在在 Reduce 轴上的 Broadcast, 避免复用输入source被改写导致精度失败。
inline bool HasUpstreamBroadcastOnReduceAxis(const AscNode &reduce) {
  std::vector<AscNodePtr> pending;
  std::unordered_map<const AscNode *, bool> cache;
  std::unordered_set<const AscNode *> visiting;
  for (const auto &in_node : reduce.GetInDataNodes()) {
    auto asc_in_node = std::dynamic_pointer_cast<AscNode>(in_node);
    if (asc_in_node != nullptr) {
      pending.emplace_back(asc_in_node);
    }
  }
  if (pending.empty()) {
    return false;
  }
  while (!pending.empty()) {
    auto current = pending.back();
    pending.pop_back();
    if (current == nullptr) {
      continue;
    }
    if (!HasUpstreamBroadcastOnReduceAxisImpl(*current, reduce, cache, visiting)) {
      return false;
    }
  }
  return true;
}

}  // namespace ascir
}  // namespace af

#endif  // __AUTOFUSE_REDUCE_REUSE_UTILS_H__
