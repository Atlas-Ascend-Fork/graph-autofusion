/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "schedule_utils.h"
#include <unordered_map>
#include <stack>
#include <queue>
#include <optional>
#include "common/ge_common/scope_guard.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/compute_graph.h"
#include "util/mem_utils.h"
#include "graph_utils.h"
#include "node_utils.h"
#include "ascir_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "ascir_ops_utils.h"
#include "common_utils.h"

namespace optimize {
namespace {
bool IsMulConsumerStruct(const af::NodePtr &node) {
  std::unordered_set<af::NodePtr> visited;
  std::stack<af::NodePtr> stack;
  stack.push(node);

  while (!stack.empty()) {
    auto current = stack.top();
    stack.pop();
    for (const auto &current_parent : current->GetInDataNodes()) {
      if (visited.find(current_parent) == visited.end()) {
        visited.insert(current_parent);
        stack.push(current_parent);
        if (current_parent->GetOutDataNodesSize() > 1UL) {
          return true;
        }
      }
    }
  }
  return false;
}

Status CollectPostReduceNodes(af::Node *start_node, std::unordered_set<af::Node *> &post_reduce_nodes) {
  GE_ASSERT_NOTNULL(start_node);
  if (post_reduce_nodes.count(start_node) > 0UL) {
    return af::SUCCESS;
  }
  std::queue<af::Node *> node_queue;
  node_queue.emplace(start_node);
  post_reduce_nodes.emplace(start_node);
  while (!node_queue.empty()) {
    auto node = node_queue.front();
    node_queue.pop();
    for (auto &out_node : node->GetOutDataNodes()) {
      GE_ASSERT_NOTNULL(out_node);
      if (post_reduce_nodes.count(out_node.get()) == 0UL) {
        post_reduce_nodes.emplace(out_node.get());
        node_queue.emplace(out_node.get());
      }
    }
  }

  return af::SUCCESS;
}

// 判断axis_id是否为BlockOuter轴：block级（codegen不生成for循环），不计为有效循环轴；
// 外提Load的loop_axis标记即指向该类轴，不应参与loop_axis种类统计
bool IsBlockOuterAxis(const af::AscGraph &graph, const int64_t axis_id) {
  if (axis_id == af::kIdNone) {
    return false;
  }
  // AscGraph::FindAxis 未声明 const（impl 层为 const 纯查询），此处仅做轴查询，const_cast 安全。
  const auto *axis = const_cast<af::AscGraph &>(graph).FindAxis(axis_id);
  return axis != nullptr && axis->type == af::Axis::kAxisTypeBlockOuter;
}

bool IsNeedFixTopo(const af::AscGraph &graph, bool use_rdfs_v2) {
  if (use_rdfs_v2) {
    const size_t unique_loop_axis_cnt = ScheduleUtils::GetUniqueLoopAxisCnt(graph);
    if (unique_loop_axis_cnt <= 1U) {
      GELOGD("Skip fix topo: only %zu unique loop_axis in graph[%s].", unique_loop_axis_cnt, graph.GetName().c_str());
      return false;
    }
  }
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node) && IsMulConsumerStruct(node)) {
      GELOGD("Need fix topo: reduce node[%s] with multi-consumer found in graph[%s].", node->GetNamePtr(),
             graph.GetName().c_str());
      return true;
    }
  }
  GELOGD("Skip fix topo: no reduce multi-consumer found in graph[%s].", graph.GetName().c_str());
  return false;
}

// BuildLoopGroups的扩散种子：记录节点与loop_axis
struct LoopGroupSeed {
  af::AscNode *node;
  int64_t loop_axis;
};

// 按当前拓扑序返回图中第一个reduce节点，不存在时返回nullptr
af::AscNode *FindFirstReduce(const af::AscGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node)) {
      return node.get();
    }
  }
  return nullptr;
}

// 将一组邻接节点编入group_id分组：loop_axis与组轴相同或为-1的节点入组并入fill_queue继续扩散
// （-1节点按当前组的loop_axis参与排序），不同轴有效节点作为新种子入seed_queue
template <typename NodeContainer>
Status SpreadLoopGroupNeighbors(const NodeContainer &neighbors, const int64_t group_axis, const size_t group_id,
                                std::vector<LoopGroup> &loop_groups,
                                std::unordered_map<af::Node *, size_t> &node_to_group,
                                std::queue<af::AscNode *> &fill_queue, std::queue<LoopGroupSeed> &seed_queue) {
  for (const auto &next_node : neighbors) {
    auto next_asc_node = std::dynamic_pointer_cast<af::AscNode>(next_node);
    GE_ASSERT_NOTNULL(next_asc_node);
    if (node_to_group.count(next_asc_node.get()) > 0UL) {
      continue;  // 已编组的节点不再处理
    }
    const int64_t next_axis = next_asc_node->attr.sched.loop_axis;
    if ((next_axis == group_axis) || (next_axis == af::kIdNone)) {
      node_to_group.emplace(next_asc_node.get(), group_id);
      loop_groups[group_id].nodes.emplace_back(next_asc_node.get());
      fill_queue.emplace(next_asc_node.get());
    } else {
      seed_queue.emplace(LoopGroupSeed{next_asc_node.get(), next_axis});  // 不同轴边界节点作为新组种子
    }
  }
  return af::SUCCESS;
}

// 从种子沿输入/输出方向BFS填充group_id分组，直至无新的同轴或-1邻接节点可吸收
Status FillLoopGroupFromSeed(const LoopGroupSeed &seed, const size_t group_id, std::vector<LoopGroup> &loop_groups,
                             std::unordered_map<af::Node *, size_t> &node_to_group,
                             std::queue<LoopGroupSeed> &seed_queue) {
  std::queue<af::AscNode *> fill_queue{{seed.node}};  // 当前组内待向输入/输出方向扩散的节点
  while (!fill_queue.empty()) {
    af::AscNode *cur = fill_queue.front();
    fill_queue.pop();
    // 向输出方向扩散
    GE_ASSERT_SUCCESS(SpreadLoopGroupNeighbors(cur->GetOutDataNodes(), seed.loop_axis, group_id, loop_groups,
                                               node_to_group, fill_queue, seed_queue));
    // 向输入方向扩散
    GE_ASSERT_SUCCESS(SpreadLoopGroupNeighbors(cur->GetInDataNodes(), seed.loop_axis, group_id, loop_groups,
                                               node_to_group, fill_queue, seed_queue));
  }
  return af::SUCCESS;
}

// 外提Load判定：Load节点的loop_axis指向BlockOuter轴（HoistInvariantLoads的标记）
bool IsHoistedLoad(const af::AscGraph &graph, const af::AscNodePtr &node) {
  return af::ops::IsOps<af::ascir_op::Load>(node) && IsBlockOuterAxis(graph, node->attr.sched.loop_axis);
}

// 判断图是否已经过buf_que_alloc：AllocateWithinGroup会为计算节点的输出tensor分配que.id/buf.id
// （分配前均为kIdNone）。Data/Output（kAPITypeBuffer）节点的GM tensor不参与UB分配，
// 找到第一个非Buffer节点判断即可，无需遍历整图。
// 分配发生在ProcessSingleImplGraph末段，故其中的排序调用不受影响；
// 分配后的重排（如ChangeStartingOutputToWorkspace）据此强制使用RDFSV2，与内存规划的V2序保持一致。
bool IsAfterBufQueAlloc(const af::AscGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    if (node->attr.api.type == af::ApiType::kAPITypeBuffer || node->outputs().empty()) {
      continue;
    }
    const auto &output = node->outputs[0];
    return output.attr.que.id != af::kIdNone || output.attr.buf.id != af::kIdNone;
  }
  return false;
}
}  // namespace

std::vector<af::AxisId> ScheduleUtils::CalcReduceAxes(const std::vector<af::Expression> &src_strides,
                                                      const std::vector<af::Expression> &dst_strides,
                                                      const std::vector<ascir::AxisId> &axes) {
  GE_ASSERT_TRUE(src_strides.size() == dst_strides.size(),
                 "The output dim cnt [%zu] of reduce mismatch with input dim cnt [%zu].", dst_strides.size(),
                 src_strides.size());
  GE_ASSERT_TRUE(src_strides.size() == axes.size(),
                 "The input dim cnt [%zu] of reduce mismatch with axis dim cnt [%zu].", src_strides.size(),
                 axes.size());
  std::vector<af::AxisId> reduce_axes;
  for (size_t i = 0UL; i < src_strides.size(); ++i) {
    if (af::SymbolicUtils::StaticCheckEq(src_strides[i], dst_strides[i]) != af::TriBool::kTrue &&
        af::SymbolicUtils::StaticCheckEq(dst_strides[i], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      reduce_axes.emplace_back(axes[i]);
    }
  }
  return reduce_axes;
}

bool ScheduleUtils::IsNextNodeRemovePad(const ascir::NodeView &node) {
  // 如果当前节点是单输出多引用，则后继节点中只会有1个RemovePad，不会每个引用都单独去Pad。
  const auto &out_nodes = node->GetOutDataNodes();
  return out_nodes.size() == 1UL && IsRemovePad(out_nodes.at(0));
}

bool ScheduleUtils::IsContinuesBroadcast(const std::vector<af::Expression> &in_repeats,
                                         const std::vector<af::Expression> &out_repeats) {
  // 输入和输出size不同，认为不是连续的广播轴
  if (in_repeats.size() != out_repeats.size()) {
    return false;
  }

  std::optional<size_t> last_one_index;
  for (size_t i = 0UL; i < in_repeats.size(); ++i) {
    // 连续广播轴是只有一处repeat不同，其余全部相同，比如：(1,1,1,3) -> (1,4,2,3)，
    // 则是将中间的两个轴(1,1)->(4,2)，则是连续的。
    if (af::SymbolicUtils::StaticCheckEq(in_repeats[i], out_repeats[i]) != af::TriBool::kTrue) {
      if (last_one_index.has_value() && i != *last_one_index + 1) {
        return false;
      }
      last_one_index = i;
    }
  }
  return true;
}

bool ScheduleUtils::IsContinuesStrides(const std::vector<af::Expression> &repeats,
                                       const std::vector<af::Expression> &strides) {
  GE_ASSERT_EQ(repeats.size(), strides.size());
  af::Expression size_product = af::sym::kSymbolOne;
  bool is_first_non_zero = true;
  for (int64_t i = static_cast<int64_t>(strides.size()) - 1; i >= 0; i--) {
    // stride为0，则直接跳过
    if (af::SymbolicUtils::StaticCheckEq(strides[i], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    // inductor场景，右侧第一个不是0的stride，如果也不是1，则一定不连续。因为连续场景时，右侧第1个非0的stride一定是1开始。
    if (is_first_non_zero && af::SymbolicUtils::StaticCheckEq(strides[i], af::sym::kSymbolOne) != af::TriBool::kTrue) {
      return false;
    }
    is_first_non_zero = false;
    // 非0时，应该等于累积
    if (af::SymbolicUtils::StaticCheckEq(strides[i], size_product) != af::TriBool::kTrue) {
      return false;
    }
    size_product = size_product * repeats[i];
  }
  return true;
}

bool ScheduleUtils::IsContinuesVecStrides(const ascir::NodeView &node) {
  std::vector<af::Expression> vec_repeats;
  GE_WARN_ASSERT(GetNodeOutVectorRepeats(node, vec_repeats) == af::SUCCESS);
  return IsContinuesStrides(vec_repeats, node->outputs[0].attr.vectorized_strides);
}

bool ScheduleUtils::IsVectorizedAxisContinuousInGM(const af::AscTensorAttr &output_tensor) {
  auto &axis = output_tensor.axis;
  auto &repeats = output_tensor.repeats;
  auto &strides = output_tensor.strides;
  GE_ASSERT_TRUE(axis.size() == repeats.size(), "axis size:[%zu] mismatch with repeat size:[%zu].", axis.size(),
                 repeats.size());
  GE_ASSERT_TRUE(axis.size() == strides.size(), "axis size:[%zu] mismatch with repeat size:[%zu].", axis.size(),
                 strides.size());
  std::map<int64_t, af::Expression> id_2_repeat_map;
  std::map<int64_t, af::Expression> id_2_stride_map;
  for (size_t i = 0UL; i < axis.size(); ++i) {
    id_2_repeat_map[axis[i]] = repeats[i];
    id_2_stride_map[axis[i]] = strides[i];
  }

  std::vector<af::Expression> vectorized_axis_repeats;
  std::vector<af::Expression> vectorized_axis_strides;
  for (const auto &axis_id : output_tensor.vectorized_axis) {
    GE_ASSERT_TRUE(id_2_repeat_map.find(axis_id) != id_2_repeat_map.end(), "Not found axis=%ld", axis_id);
    vectorized_axis_repeats.push_back(id_2_repeat_map[axis_id]);
    vectorized_axis_strides.push_back(id_2_stride_map[axis_id]);
  }
  return IsContinuesStrides(vectorized_axis_repeats, vectorized_axis_strides);
}

bool ScheduleUtils::IsTailAxisContinuousInGM(const af::AscTensorAttr &output_tensor) {
  const auto &strides = output_tensor.strides;
  // 从尾轴向前跳过stride为0的广播轴, 第一个非零stride为1则尾轴连续
  for (int64_t i = static_cast<int64_t>(strides.size()) - 1; i >= 0; --i) {
    if (af::SymbolicUtils::StaticCheckEq(strides[i], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    return af::SymbolicUtils::StaticCheckEq(strides[i], af::sym::kSymbolOne) == af::TriBool::kTrue;
  }
  return false;
}

bool ScheduleUtils::IsLastAxisSliceLoad(const af::AscNodePtr &node) {
  if (!af::ops::IsOps<af::ascir_op::Load>(node)) {
    return false;
  }

  auto strides = node->outputs[0U].attr.strides;
  for (int64_t i = static_cast<int64_t>(strides.size() - 1); i >= 0; --i) {
    if (af::SymbolicUtils::StaticCheckEq(strides[i], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    return af::SymbolicUtils::StaticCheckNe(strides[i], af::sym::kSymbolOne) == af::TriBool::kTrue;
  }
  return false;
}

/**
 * 支持对Elementwise、Broadcast、等效成Load、Reduce的节点做不对齐，其中Data、Output节点没有VectorStride。
 * Reduce 节点本身不参与紧凑化，仅允许出现在图中，由 UnalignedTemplate 保证其不被 Store 连通域触及。
 */
bool ScheduleUtils::NotNeedAlignVectorStride(const af::AscGraph &graph) {
  using func_type = std::function<bool(af::AscNodePtr)>;
  // Reduce 允许出现在图中，是否可生成非对齐模板由 UnalignedTemplate 的 Store 连通域判定决定
  static std::vector<func_type> support_list{IsElewise, IsBroadcast, IsLoad, IsStore, IsConcat, IsReduce};
  bool exist_concat_node = false;
  for (const auto &node : graph.GetAllNodes()) {
    if (IsIOBuffer(node)) {
      continue;
    }
    if (!std::any_of(support_list.begin(), support_list.end(), [&node](const auto &func) { return func(node); })) {
      GELOGD("Graph[%s], %s[%s] does not support unaligned vector stride.", graph.GetName().c_str(), node->GetTypePtr(),
             node->GetNamePtr());
      return false;
    }
    GE_WARN_ASSERT(!node->outputs().empty(), "Node %s[%s] output is empty.", node->GetTypePtr(), node->GetNamePtr());
    GE_WARN_ASSERT(!node->inputs().empty(), "Node %s[%s] input is empty.", node->GetTypePtr(), node->GetNamePtr());
    // 若原图有Concat节点，会在GenerateTask阶段将Concat转成Store节点，因此要根据Store是否是连续的判断是否由Concat节点转换而来。
    // 存在Concat节点时以Concat的判断为准
    if (IsStore(node) && (!exist_concat_node)) {
      if (!IsContinuesStrides(node->outputs[0].attr.repeats, node->outputs[0].attr.strides)) {
        GELOGD("Graph[%s], %s[%s] is not continuous Store, skip it.", graph.GetName().c_str(), node->GetTypePtr(),
               node->GetNamePtr());
        return false;
      }
    } else if (IsConcat(node)) {
      bool output_need_align = false;
      bool need_align = (!ascir::utils::IsConcatAllInputsAligned(*node)) &&
                        (!ascir::utils::UseSmallTailConcatApi(*node, &output_need_align));
      GE_CHK_BOOL_RET_SPECIAL_STATUS((need_align || output_need_align), false, "Node %s[%s] need align vector stride",
                                     node->GetTypePtr(), node->GetNamePtr());
      exist_concat_node = true;
    } else {
      // do nothing
    }
  }
  return true;
}

/**
 * 判断两个级联的broadcast节点，是否是ABAB或BABA这种场景
 */
bool ScheduleUtils::IsIntervalBroadcast(const std::vector<af::Expression> &in_repeats,
                                        const std::vector<af::Expression> &out_repeats) {
  if (in_repeats.size() != out_repeats.size()) {
    return false;
  }
  constexpr int64_t api_support_brc_axes_cnt = 2L;  // 目前api只支持同时广播两根轴
  constexpr int64_t api_support_vec_axes_cnt = 4L;  // 目前api只支持ABAB、BABA、BAB 三种场景，最多支持4根向量化轴
  int64_t brc_cnt = 0L;
  int64_t pre_brc_index = -1L;

  for (size_t i = 0UL; i < in_repeats.size(); ++i) {
    if (af::SymbolicUtils::StaticCheckEq(in_repeats[i], out_repeats[i]) == af::TriBool::kTrue) {
      continue;
    }
    brc_cnt++;
    if (brc_cnt == 1L) {
      pre_brc_index = static_cast<int64_t>(i);
    } else if (brc_cnt == api_support_brc_axes_cnt) {
      if (static_cast<int64_t>(i) - pre_brc_index != api_support_brc_axes_cnt) {
        return false;
      }
    } else {
      return false;
    }
  }

  return brc_cnt == api_support_brc_axes_cnt && in_repeats.size() <= api_support_vec_axes_cnt;
}

/**
 * 判断节点是否是静态Shape，要求其输出repeats不为空，因为不适合判断Scalar、Output等特殊节点
 */
bool ScheduleUtils::IsStaticShape(const ascir::NodeView &node) {
  GE_WARN_ASSERT(node != nullptr);
  GE_WARN_ASSERT(!node->outputs().empty());
  for (const auto &node_out : node->outputs()) {
    GE_WARN_ASSERT(!node_out->attr.repeats.empty());
    for (const auto &repeat : node_out->attr.repeats) {
      GE_WARN_ASSERT(repeat.IsConstExpr());
    }
  }
  return true;
}

bool ScheduleUtils::IsStaticGraph(const af::AscGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    if (!af::ops::IsOps<af::ascir_op::Load>(node)) {
      continue;
    }
    if (!IsStaticShape(node)) {
      return false;
    }
  }
  GELOGD("Graph[%s] is static", graph.GetName().c_str());
  return true;
}

Status ScheduleUtils::GetNonBrcInputTensor(const ascir::NodeView &node, const size_t index,
                                           std::unique_ptr<af::AscTensor> &tensor) {
  GE_WARN_ASSERT(node != nullptr);
  GE_ASSERT_TRUE(index < node->inputs().size());
  GE_WARN_ASSERT(node->GetInDataNodes().at(index) != nullptr);
  const auto &in_node = std::dynamic_pointer_cast<af::AscNode>(node->GetInDataNodes().at(index));
  GE_WARN_ASSERT(in_node != nullptr);
  const auto &input = af::ops::IsOps<af::ascir_op::Broadcast>(in_node) ? in_node->inputs[0] : node->inputs[index];
  tensor = af::ComGraphMakeUnique<af::AscTensor>(input);
  return af::SUCCESS;
}

bool ScheduleUtils::GetTailAxisDataSize(const af::AscNodePtr &node, uint32_t &size) {
  GE_WARN_ASSERT(node != nullptr);
  GE_WARN_ASSERT(!node->outputs().empty());
  GE_WARN_ASSERT(!node->outputs[0].attr.repeats.empty());
  const auto &tail_axis_size = node->outputs[0].attr.repeats.back();
  if (!tail_axis_size.IsConstExpr()) {
    return false;
  }
  uint32_t last_dim = 0;
  GE_WARN_ASSERT(tail_axis_size.GetConstValue(last_dim));
  const auto dsize = static_cast<uint32_t>(ge::GetSizeByDataType(node->outputs[0].attr.dtype));
  size = last_dim * dsize;
  return true;
}

bool ScheduleUtils::GetOriginTailDimExpr(const af::AscGraph &graph, const af::AscNodePtr &node,
                                         af::Expression &tail_dim_expr) {
  if (node == nullptr || node->outputs().empty()) {
    GELOGD("Node is null or has no output, cannot get origin tail dim expr.");
    return false;
  }
  const auto &axis_ids = node->outputs[0].attr.axis;
  if (axis_ids.empty()) {
    GELOGD("Node [%s] has no output axis, cannot get origin tail dim expr.", node->GetNamePtr());
    return false;
  }
  const auto is_split_axis = [](const af::Axis *axis) {
    return (axis->type == af::Axis::kAxisTypeTileInner) || (axis->type == af::Axis::kAxisTypeTileOuter) ||
           (axis->type == af::Axis::kAxisTypeBlockInner) || (axis->type == af::Axis::kAxisTypeBlockOuter);
  };
  // AscGraph::FindAxis 未声明 const（impl 层为 const 纯查询），此处仅做轴查询，const_cast 安全。
  const auto find_axis = [&graph](const int64_t axis_id) {
    return const_cast<af::AscGraph &>(graph).FindAxis(axis_id);
  };
  const af::Axis *tail_axis = find_axis(axis_ids.back());
  while ((tail_axis != nullptr) && is_split_axis(tail_axis) && !tail_axis->from.empty()) {
    const auto parent_axis = find_axis(tail_axis->from[0]);
    if (parent_axis == nullptr) {
      break;
    }
    tail_axis = parent_axis;
  }
  if (tail_axis == nullptr) {
    GELOGD("Cannot find tail axis [%ld] of node [%s], fallback to repeats.", axis_ids.back(), node->GetNamePtr());
    return false;
  }
  tail_dim_expr = tail_axis->size;
  return true;
}

bool ScheduleUtils::IsTailAxisLessThan(const af::AscNodePtr &node, const uint32_t value) {
  uint32_t size = 0;
  return GetTailAxisDataSize(node, size) && size < value;
}

bool ScheduleUtils::IsTailAxisAlignedBy(const af::AscNodePtr &node, const uint32_t align_bytes) {
  GE_ASSERT_TRUE(align_bytes > 0U, "Align bytes should not be 0.");
  uint32_t size = 0;
  return GetTailAxisDataSize(node, size) && size % align_bytes == 0;
}

// 判断图是否满足按循环轴分组的前置条件，成立条件：
// 1. 所有reduce节点的loop_axis均已赋值（存在未赋值说明尚未经过AutoScheduler，直接不成立）；
// 2. 全图有效loop_axis种类数 > 1（-1与外提Load的BlockOuter标记轴不计入，单一循环轴无需分组）。
// 其中reduce节点数量 > 1 的检查不是必须条件，与条件2重复，保留只是为了控制影响范围。
bool ScheduleUtils::IsNeedLoopGrouping(const af::AscGraph &graph) {
  size_t reduce_cnt = 0U;
  for (const auto &node : graph.GetAllNodes()) {
    if (!IsReduce(node)) {
      continue;
    }
    ++reduce_cnt;
    if (node->attr.sched.loop_axis == af::kIdNone) {
      // 存在loop_axis未赋值的reduce节点，说明尚未经过AutoScheduler，不进入该方案
      return false;
    }
  }
  // reduce节点数量>1，且全图有效loop_axis种类数>1（-1与外提Load标记轴不计入），才需要按循环轴分组
  return (reduce_cnt > 1U) && (GetUniqueLoopAxisCnt(graph) > 1U);
}

// 手工注释：取消同一轮发现的同轴不同节点的seed自动合并，因为这样可能会增加预期之外的连通性，比如：
// sum->brc->sum，如果从brc开始扩散，那么两个sum会被合并到同一个seed里，导致成环。即使都是输出/输入方向，
// 也可能存在这个问题，所以干脆BFS扩散到的每个边界节点都作为单独的seed，不再合并。这样的代价是失去了A->B,A->C, A->B1（其
// 中B和B1是一套loopaxis，其它的都是独立的loopaxis）结构的for(B,B1)循环合并，考虑目前应该仅支持两个循环轴，评估无影响。
// 两级BFS编组：外层seed_queue按发现顺序处理边界种子，每个未编组种子独立开创一个新分组
// （编号即loop_groups下标），不并入已有同轴分组——合并会把经其他组相连的两个同轴区域焊成
// 一组，在组级依赖上成环（如reduce->brc->reduce且brc所在组先被填充时，两侧reduce同轮同key
// 被错误并入一组）；内层FillLoopGroupFromSeed从种子沿输入/输出方向扩散，
// 吸收loop_axis与本组相同或为-1的邻接节点（-1节点并入当前组并继续扩散，不再阻断）。
// 每个节点至多编组一次、每条边至多访问两次，整体复杂度O(V+E)。
Status ScheduleUtils::BuildLoopGroups(const af::AscGraph &graph, std::vector<LoopGroup> &loop_groups,
                                      std::unordered_map<af::Node *, size_t> &node_to_group) {
  loop_groups.clear();
  node_to_group.clear();
  af::AscNode *first_reduce = FindFirstReduce(graph);
  GE_ASSERT_NOTNULL(first_reduce);
  GE_ASSERT_TRUE(first_reduce->attr.sched.loop_axis != af::kIdNone, "The loop_axis of reduce node[%s] is not assigned.",
                 first_reduce->GetNamePtr());

  std::queue<LoopGroupSeed> seed_queue{{LoopGroupSeed{first_reduce, first_reduce->attr.sched.loop_axis}}};
  while (!seed_queue.empty()) {
    const LoopGroupSeed seed = seed_queue.front();
    seed_queue.pop();
    if (node_to_group.count(seed.node) > 0UL) {
      continue;  // 已编组的节点不再处理
    }
    const size_t group_id = loop_groups.size();  // 每个未编组种子独立成组，不与已有分组合并
    loop_groups.emplace_back(LoopGroup{seed.loop_axis, {seed.node}});
    node_to_group.emplace(seed.node, group_id);
    GE_ASSERT_SUCCESS(FillLoopGroupFromSeed(seed, group_id, loop_groups, node_to_group, seed_queue));
    std::string group_members;
    for (const auto &member : loop_groups[group_id].nodes) {
      group_members += " " + member->GetName();
    }
    GELOGD("Build loop group[%zu]: loop_axis[%ld], node cnt[%zu], nodes:%s", group_id, seed.loop_axis,
           loop_groups[group_id].nodes.size(), group_members.c_str());
  }
  GELOGD("Build %zu loop groups in graph[%s].", loop_groups.size(), graph.GetName().c_str());
  return af::SUCCESS;
}

// 依组间数据边构建组级DAG: 生产组->消费组邻接表(集合去重防重复计度)与入度表;
// 未入组节点不与任何组有数据边、同组内的数据边均不构成组间依赖(BuildLoopGroups吸附式扩散保证)
static void BuildGroupDependencyDag(const af::AscGraph &graph,
                                    const std::unordered_map<af::Node *, size_t> &node_to_group,
                                    std::vector<std::unordered_set<size_t>> &group_succ,
                                    std::vector<size_t> &in_degree) {
  for (const auto &node : graph.GetAllNodes()) {
    const auto producer_it = node_to_group.find(node.get());
    if (producer_it == node_to_group.cend()) {
      continue;  // 未入组节点与组内节点无数据边，不构成组间依赖
    }
    for (const auto &out_node : node->GetOutDataNodes()) {
      if (out_node == nullptr) {
        continue;
      }
      const auto consumer_it = node_to_group.find(out_node.get());
      if (consumer_it == node_to_group.cend() || consumer_it->second == producer_it->second) {
        continue;  // 消费者未入组或同组的数据边不构成组间依赖
      }
      if (group_succ[producer_it->second].emplace(consumer_it->second).second) {
        ++in_degree[consumer_it->second];
      }
    }
  }
}

// 组级DAG的Kahn拓扑排序: 就绪组同层按原组号升序消费保证结果确定性;
// 组级成环时Kahn无法消费全部组, 返回false(topo_order仅含已排组, 调用方不应使用)
static bool KahnSortGroupDag(const std::vector<std::unordered_set<size_t>> &group_succ, std::vector<size_t> &in_degree,
                             std::vector<size_t> &topo_order) {
  std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready_groups;  // 同层按原组号升序
  for (size_t group_id = 0UL; group_id < in_degree.size(); ++group_id) {
    if (in_degree[group_id] == 0UL) {
      ready_groups.push(group_id);
    }
  }
  while (!ready_groups.empty()) {
    const size_t group_id = ready_groups.top();
    ready_groups.pop();
    topo_order.emplace_back(group_id);
    for (const size_t succ_group : group_succ[group_id]) {
      if (--in_degree[succ_group] == 0UL) {
        ready_groups.push(succ_group);
      }
    }
  }
  return topo_order.size() == group_succ.size();
}

// 按组间数据依赖对BuildLoopGroups结果重编号（典型场景与规则约束见schedule_utils.h声明处注释）：
// 组级DAG构建 + Kahn拓扑排序得到组间执行序；组级成环时返回false且不修改任何输出，
// 由调用方保持既有拓扑序。
bool ScheduleUtils::RenumberLoopGroupsByDependency(const af::AscGraph &graph, std::vector<LoopGroup> &loop_groups,
                                                   std::unordered_map<af::Node *, size_t> &node_to_group) {
  const size_t group_cnt = loop_groups.size();
  std::vector<std::unordered_set<size_t>> group_succ(group_cnt);  // 组级DAG邻接表，去重防重复计度
  std::vector<size_t> in_degree(group_cnt, 0UL);
  BuildGroupDependencyDag(graph, node_to_group, group_succ, in_degree);

  std::vector<size_t> topo_order;
  topo_order.reserve(group_cnt);
  if (!KahnSortGroupDag(group_succ, in_degree, topo_order)) {
    GELOGW("Loop group dependency cycle in graph[%s]: only [%zu/%zu] groups sorted, keep original group order.",
           graph.GetName().c_str(), topo_order.size(), group_cnt);
    return false;
  }

  std::vector<size_t> old_to_new(group_cnt);
  for (size_t new_id = 0UL; new_id < group_cnt; ++new_id) {
    old_to_new[topo_order[new_id]] = new_id;
  }
  std::vector<LoopGroup> sorted_groups;
  sorted_groups.reserve(group_cnt);
  for (size_t new_id = 0UL; new_id < group_cnt; ++new_id) {
    sorted_groups.emplace_back(std::move(loop_groups[topo_order[new_id]]));
  }
  loop_groups.swap(sorted_groups);
  for (auto &node_group : node_to_group) {
    node_group.second = old_to_new[node_group.second];
  }
  return true;
}

size_t ScheduleUtils::GetUniqueLoopAxisCnt(const af::AscGraph &graph) {
  std::unordered_set<int64_t> unique_loop_axes;
  for (const auto &node : graph.GetAllNodes()) {
    // 仅外提Load标记的BlockOuter轴（block级无for循环）不计入loop_axis种类；
    // 非Load节点的BlockOuter轴为真实执行层级，仍计入
    if (node->attr.sched.loop_axis != af::kIdNone && !IsHoistedLoad(graph, node)) {
      unique_loop_axes.insert(node->attr.sched.loop_axis);
    }
  }
  return unique_loop_axes.size();
}

bool ScheduleUtils::SortHoistedLoadsFirst(af::AscGraph &graph) {
  std::unordered_map<af::Node *, int64_t> rank;
  std::unordered_set<af::Node *> front_set;
  std::vector<af::NodePtr> pending;
  bool has_hoisted = false;
  int64_t index = 0;
  for (const auto &node : graph.GetAllNodes()) {
    rank.emplace(node.get(), index++);
    if (IsHoistedLoad(graph, node)) {
      has_hoisted = true;
      if (front_set.emplace(node.get()).second) {
        pending.emplace_back(node);
      }
    }
  }
  if (!has_hoisted) {
    return false;
  }
  // 前驱闭包：外提Load的前驱节点（Data等）一并前置，保证排序后仍为合法拓扑序
  while (!pending.empty()) {
    const auto node = pending.back();
    pending.pop_back();
    for (const auto &pred : node->GetInDataNodes()) {
      if (pred == nullptr) {
        continue;
      }
      if (front_set.emplace(pred.get()).second) {
        pending.emplace_back(pred);
      }
    }
  }
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  const auto comp = [&front_set, &rank](const af::NodePtr &node1, const af::NodePtr &node2) -> bool {
    const bool node1_front = front_set.count(node1.get()) > 0UL;
    const bool node2_front = front_set.count(node2.get()) > 0UL;
    if (node1_front != node2_front) {
      return node1_front;
    }
    return rank.at(node1.get()) < rank.at(node2.get());
  };
  compute_graph->TopologicalSorting(comp);
  GELOGI("Graph [%s] hoisted loads sorted to front, front node cnt = %zu.", graph.GetName().c_str(), front_set.size());
  return true;
}

// 手工注释：此校验是agent加的兜底校验，如果碍事可以删掉
// loop group comparator排序后的违例兜底: 扫描全图数据边, 生产者id大于消费者id即为违例;
// 重编号后理论上无违例, 仍扫出说明存在未建模的组间约束, 回退基础RDFS序保证正确性
static Status FallbackLoopGroupSortOnViolation(af::AscGraph &graph, bool use_rdfs_v2) {
  size_t violation_cnt = 0UL;
  for (const auto &node : graph.GetAllNodes()) {
    for (const auto &out_node : node->GetOutDataNodes()) {
      if (out_node == nullptr) {
        continue;
      }
      if (node->GetOpDescBarePtr()->GetId() > out_node->GetOpDescBarePtr()->GetId()) {
        GELOGW("Topo violation after loop group sort in graph[%s]: producer[%s] -> consumer[%s].",
               graph.GetName().c_str(), node->GetNamePtr(), out_node->GetNamePtr());
        ++violation_cnt;
      }
    }
  }
  if (violation_cnt > 0UL) {
    GELOGW("Graph [%s] has [%zu] topo violation after loop group sort, fallback to baseline topological order.",
           graph.GetName().c_str(), violation_cnt);
    const auto mode = use_rdfs_v2 ? af::TopoSortingMode::kRDFSV2 : af::TopoSortingMode::kRDFS;
    const auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
    GE_ASSERT_GRAPH_SUCCESS(compute_graph->TopologicalSorting(mode), "TopologicalSorting failed, graph:[%s].",
                            compute_graph->GetName().c_str());
  }
  return af::SUCCESS;
}

// loop group形态的图排序: BuildLoopGroups分组 -> 组间依赖重编号(组号即comparator的组间执行序,
// 生产组编号先于消费组) -> comparator排序(组间按组号升序, 组内/未入组按既有topo序) -> 违例兜底回退;
// 组级成环时放弃组间强制排序, 保持基础RDFS拓扑序
static Status SortByLoopGroupRule(af::AscGraph &graph, bool use_rdfs_v2) {
  GELOGI("Graph [%s] will be sorted with loop group rule.", graph.GetName().c_str());
  std::vector<LoopGroup> loop_groups;
  std::unordered_map<af::Node *, size_t> node_to_group;
  GE_ASSERT_SUCCESS(ScheduleUtils::BuildLoopGroups(graph, loop_groups, node_to_group));
  const bool group_order_valid = ScheduleUtils::RenumberLoopGroupsByDependency(graph, loop_groups, node_to_group);
  if (!group_order_valid) {
    return af::SUCCESS;  // 组级依赖成环：放弃组间强制排序，保持基础RDFS拓扑序
  }
  const auto func = [&node_to_group](const af::NodePtr &node1, const af::NodePtr &node2) -> bool {
    auto it1 = node_to_group.find(node1.get());
    auto it2 = node_to_group.find(node2.get());
    const bool both_grouped = (it1 != node_to_group.cend()) && (it2 != node_to_group.cend());
    // 组间按for编号从小到大排（未入组节点不参与组序，退化为按topo序比较）
    if (both_grouped && it1->second != it2->second) {
      return it1->second < it2->second;
    }
    return node1->GetOpDescBarePtr()->GetId() < node2->GetOpDescBarePtr()->GetId();  // 其余按topo序
  };
  const auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  compute_graph->TopologicalSorting(func);
  // 兜底: 违例扫描与回退基础序(重编号后理论上无违例, 仍扫出说明存在未建模的组间约束)
  GE_ASSERT_SUCCESS(FallbackLoopGroupSortOnViolation(graph, use_rdfs_v2));
  return af::SUCCESS;
}

Status ScheduleUtils::TopologicalSorting(af::AscGraph &graph, bool use_rdfs_v2) {
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  // 防止在BufAlloc后又调用TopologicalSorting, 使用了不同算法导致排序变化, 这里强制设置为V2
  if ((!use_rdfs_v2) && IsAfterBufQueAlloc(graph)) {
    GELOGW("Graph [%s] has passed buf_que_alloc, force using RDFSV2 topological sorting.", graph.GetName().c_str());
    use_rdfs_v2 = true;
  }
  // guard保证任意分支退出（IsNeedFixTopo/loop-grouping/post_reduce各出口）前外提Load前置，
  // 对无外提Load的图为no-op，故无需在基础RDFS后显式调用
  GE_MAKE_GUARD(hoisted_sort_guard, [&graph]() { ScheduleUtils::SortHoistedLoadsFirst(graph); });
  const auto mode = use_rdfs_v2 ? af::TopoSortingMode::kRDFSV2 : af::TopoSortingMode::kRDFS;
  GE_ASSERT_GRAPH_SUCCESS(compute_graph->TopologicalSorting(mode), "TopologicalSorting failed, graph:[%s].",
                          compute_graph->GetName().c_str());

  // loop grouping 判定须先于 IsNeedFixTopo 早退: 重计算切分(PartitionNormByRecompute)会消除
  // reduce 上游的全部多输出结构, 使 IsNeedFixTopo 返回 false 而跳过组排序, 重计算链的 load
  // 与消费者将被基础拓扑序拆进不同循环巢(跨作用域引用/que 跨巢错配), 故先判 loop grouping
  if (IsNeedLoopGrouping(graph)) {
    return SortByLoopGroupRule(graph, use_rdfs_v2);
  }

  if (!IsNeedFixTopo(graph, use_rdfs_v2)) {
    return af::SUCCESS;
  }

  GELOGI("Graph [%s] will be sorted with a specific rule.", graph.GetName().c_str());
  std::unordered_set<af::Node *> post_reduce_nodes;
  for (const auto &node : graph.GetAllNodes()) {
    if (IsReduce(node)) {
      GE_ASSERT_SUCCESS(CollectPostReduceNodes(node.get(), post_reduce_nodes));
      break;
    }
  }
  const auto func = [&post_reduce_nodes](const af::NodePtr &node1, const af::NodePtr &node2) -> bool {
    bool is_node1_post_reduce = post_reduce_nodes.find(node1.get()) != post_reduce_nodes.end();
    bool is_node2_post_reduce = post_reduce_nodes.find(node2.get()) != post_reduce_nodes.end();
    if (is_node1_post_reduce && !is_node2_post_reduce) {
      return false;
    } else if (!is_node1_post_reduce && is_node2_post_reduce) {
      return true;
    } else {
      return node1->GetOpDescBarePtr()->GetId() < node2->GetOpDescBarePtr()->GetId();
    }
  };

  compute_graph->TopologicalSorting(func);

  return af::SUCCESS;
}

Status ScheduleUtils::RemoveUnusedAxes(af::AscGraph &graph) {
  GELOGD("RemoveUnusedAxes start, graph = %s", graph.GetName().c_str());
  const auto graph_attr = af::AscGraphUtils::GetComputeGraph(graph)->GetOrCreateAttrsGroup<af::AscGraphAttr>();
  auto src_axes = graph_attr->axis;  // copy
  std::map<af::AxisId, af::AxisId> prev_id_to_new_id;
  for (const auto &node : graph.GetAllNodes()) {
    for (auto &axis_id : node->attr.sched.axis) {
      if (prev_id_to_new_id.find(axis_id) == prev_id_to_new_id.cend()) {
        prev_id_to_new_id[axis_id] = static_cast<int64_t>(prev_id_to_new_id.size());
      }
      axis_id = prev_id_to_new_id[axis_id];
    }
    for (uint32_t i = 0U; i < node->GetAllOutDataAnchorsSize(); ++i) {
      for (auto &axis_id : node->outputs[i].attr.axis) {
        if (prev_id_to_new_id.find(axis_id) == prev_id_to_new_id.cend()) {
          prev_id_to_new_id[axis_id] = static_cast<int64_t>(prev_id_to_new_id.size());
        }
        axis_id = prev_id_to_new_id[axis_id];
      }
    }
  }
  // [from 成员保活] 仅 MERGED 轴（成分表仍有效）保活其 from 成员：切图（PartitionByConnectivity）后
  // 子图内成分轴不再被节点引用，若被当"未使用"删除，重建后 MERGED 轴 from 为空——调度断言失败
  // （ApplySchedAxisMerge 要求 from.size()>=2）、codegen 的 GenAxisSizeNew merged 分支按 from 连乘
  // 退化为 1。已降级 Original（MergeContinuousAxis 无 gather 路径 from.clear() 后）不保活，保持
  // 轴表收缩语义（TestOptimizer.MergeAxes* 断言）。不动点遍历：成员自身也可能是 MERGED 轴。
  for (bool changed = true; changed;) {
    changed = false;
    const auto try_keep = [&prev_id_to_new_id, &changed, &src_axes](af::AxisId axis_id) {
      if ((axis_id >= 0) && (static_cast<uint64_t>(axis_id) < src_axes.size()) &&
          (prev_id_to_new_id.find(axis_id) == prev_id_to_new_id.cend())) {
        prev_id_to_new_id[axis_id] = static_cast<int64_t>(prev_id_to_new_id.size());
        changed = true;
      }
    };
    for (const auto &src_axis : src_axes) {
      if (prev_id_to_new_id.find(src_axis->id) == prev_id_to_new_id.cend()) {
        continue;
      }
      if (src_axis->type == af::Axis::Type::kAxisTypeMerged) {
        for (const auto member : src_axis->from) {
          try_keep(member);
        }
      }
    }
  }
  std::vector<af::AxisPtr> new_axes(prev_id_to_new_id.size());
  for (const auto &prev_id_and_new_id : prev_id_to_new_id) {
    const auto &src_axis = src_axes[prev_id_and_new_id.first];
    std::shared_ptr<af::Axis> axis = af::MakeShared<af::Axis>();
    GE_CHECK_NOTNULL(axis, "create axis failed");
    axis->id = prev_id_and_new_id.second;
    axis->name = src_axis->name;
    axis->type = src_axis->type;
    axis->size = src_axis->size;
    // [重建补全] 原 4 字段拷贝丢失 bind_block/align/from/split_pair 等属性，MERGED 轴的成分表
    // （from）被清空即上列保活注释所述故障；此处补拷全字段并按新 id 重映射 from/split 配对。
    axis->bind_block = src_axis->bind_block;
    axis->align = src_axis->align;
    axis->allow_oversize_axis = src_axis->allow_oversize_axis;
    axis->allow_unaligned_tail = src_axis->allow_unaligned_tail;
    for (const auto member : src_axis->from) {
      const auto it = prev_id_to_new_id.find(member);
      if (it != prev_id_to_new_id.cend()) {
        axis->from.emplace_back(it->second);
      }
    }
    if (src_axis->split_pair_other_id != af::kIdNone) {
      const auto it = prev_id_to_new_id.find(src_axis->split_pair_other_id);
      if (it != prev_id_to_new_id.cend()) {
        axis->split_pair_other_id = it->second;
      }
    }
    new_axes[prev_id_and_new_id.second] = std::move(axis);
  }

  GELOGD("before: axes = %s", AxesToString(graph_attr->axis).c_str());
  graph_attr->axis = std::move(new_axes);
  GELOGD("after: axes = %s", AxesToString(graph_attr->axis).c_str());

  GELOGD("RemoveUnusedAxes success, graph = %s", graph.GetName().c_str());
  return af::SUCCESS;
}

static void ReplaceAxisId(const std::unordered_map<int64_t, int64_t> &old_id_to_new_id,
                          std::vector<int64_t> &axis_ids) {
  for (int64_t &axis_id : axis_ids) {
    auto it = old_id_to_new_id.find(axis_id);
    if (it != old_id_to_new_id.cend()) {
      axis_id = it->second;
    }
  }
}

Status ScheduleUtils::GetVectorRepeats(const std::vector<af::Expression> &repeats, const std::vector<int64_t> &axis,
                                       const std::vector<int64_t> &vector_axis,
                                       std::vector<af::Expression> &vector_repeats) {
  GE_WARN_ASSERT(repeats.size() == axis.size(), "Repeats size(%zu) != axis size(%zu)", repeats.size(), axis.size());
  GE_WARN_ASSERT(vector_axis.size() <= axis.size(), "Vector axis size(%zu) >= axis size(%zu)", vector_axis.size(),
                 axis.size());
  if (vector_axis.empty()) {
    return af::SUCCESS;
  }

  std::map<int64_t, af::Expression> id_2_repeat_map;
  for (size_t i = 0UL; i < repeats.size(); ++i) {
    id_2_repeat_map[axis[i]] = repeats[i];
  }
  vector_repeats.clear();
  for (const auto &v_axis : vector_axis) {
    GE_ASSERT_TRUE(id_2_repeat_map.find(v_axis) != id_2_repeat_map.end(), "Not found axis=%ld", v_axis);
    vector_repeats.push_back(id_2_repeat_map.at(v_axis));
  }
  return af::SUCCESS;
}

Status ScheduleUtils::GetNodeInputVectorRepeats(const ascir::NodeView &node,
                                                std::vector<af::Expression> &vector_repeats) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_TRUE(!node->inputs().empty());
  const auto &attr = node->inputs[0].attr;
  return GetVectorRepeats(attr.repeats, attr.axis, attr.vectorized_axis, vector_repeats);
}

Status ScheduleUtils::GetNodeOutVectorRepeats(const ascir::NodeView &node, std::vector<af::Expression> &vec_repeats) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_TRUE(!node->outputs().empty());
  const auto &attr = node->outputs[0].attr;
  return GetVectorRepeats(attr.repeats, attr.axis, attr.vectorized_axis, vec_repeats);
}

Status ScheduleUtils::GetVectorAxisStrides(const af::AscTensorAttr &attr, std::vector<af::Expression> &vec_strides) {
  return GetVectorRepeats(attr.strides, attr.axis, attr.vectorized_axis, vec_strides);
}

Status ScheduleUtils::GetConcatDim(const af::AscNodePtr &node, size_t &concat_dim) {
  const std::vector<ascir::SizeExpr> &input_repeats = node->inputs[0].attr.repeats;
  const std::vector<ascir::SizeExpr> &output_repeats = node->outputs[0].attr.repeats;
  GE_ASSERT_TRUE((input_repeats.size() == output_repeats.size()),
                 "The output dim cnt [%zu] of concat mismatch with input dim cnt [%zu].", output_repeats.size(),
                 input_repeats.size());
  for (size_t i = 0UL; i < input_repeats.size(); ++i) {
    if (af::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) != af::TriBool::kTrue) {
      concat_dim = i;
      break;
    }
  }
  for (size_t i = concat_dim + 1UL; i < input_repeats.size(); ++i) {
    GE_ASSERT_TRUE(af::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) == af::TriBool::kTrue,
                   "The [%zu]th sizes of the non-concat_dim do not match.", i);
  }
  return af::SUCCESS;
}

void ScheduleUtils::NormalizeAxisIds(const af::AscGraph &graph) {
  auto all_axis = graph.GetAllAxis();
  std::unordered_map<int64_t, int64_t> origin_id_to_new_id;
  for (int64_t i = 0; i < static_cast<int64_t>(all_axis.size()); ++i) {
    const auto &cur_axis = all_axis[static_cast<size_t>(i)];
    if (cur_axis->id != i) {
      origin_id_to_new_id[cur_axis->id] = i;
      cur_axis->id = i;
    }
  }
  if (origin_id_to_new_id.empty()) {
    return;
  }
  for (const auto &node : graph.GetAllNodes()) {
    ReplaceAxisId(origin_id_to_new_id, node->attr.sched.axis);
    for (auto &output : node->outputs()) {
      ReplaceAxisId(origin_id_to_new_id, output->attr.axis);
    }
  }

  const auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  if (compute_graph == nullptr) {
    return;
  }
  const auto graph_attr = compute_graph->GetAttrsGroup<af::AscGraphAttr>();
  if (graph_attr == nullptr) {
    return;
  }
  ReplaceAxisId(origin_id_to_new_id, graph_attr->sched.axis);
  if (graph_attr->sched.loop_axis == af::kIdNone) {
    return;
  }
  const auto iter = origin_id_to_new_id.find(graph_attr->sched.loop_axis);
  if (iter != origin_id_to_new_id.end()) {
    graph_attr->sched.loop_axis = iter->second;
  }
}

Status ScheduleUtils::ApplyGraphSchedAxisToNodes(const af::AscGraph &graph) {
  const auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  const auto graph_attr = compute_graph->GetAttrsGroup<af::AscGraphAttr>();
  if (graph_attr == nullptr) {
    return af::SUCCESS;
  }

  if (graph_attr->sched.loop_axis != af::kIdNone) {
    GELOGE(af::FAILED,
           "Graph sched.loop_axis[%ld] is a reserved field and is currently unsupported. "
           "The configured value will not take effect and will be reset to -1. graph[%s].",
           graph_attr->sched.loop_axis, graph.GetName().c_str());
    graph_attr->sched.loop_axis = af::kIdNone;
  }

  if (graph_attr->sched.axis.empty()) {
    return af::SUCCESS;
  }

  const auto all_axes = graph.GetAllAxis();
  for (const auto axis_id : graph_attr->sched.axis) {
    const auto iter = std::find_if(all_axes.begin(), all_axes.end(), [axis_id](const af::AxisPtr &axis) {
      return axis != nullptr && axis->id == axis_id;
    });
    GE_ASSERT_TRUE(iter != all_axes.end(), "Graph sched axis[%ld] is not found in graph[%s].", axis_id,
                   graph.GetName().c_str());
  }

  for (const auto &node : graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (IsBuffer(node)) {
      continue;
    }
    node->attr.sched.axis = graph_attr->sched.axis;
  }
  return af::SUCCESS;
}

std::string ScheduleUtils::AxesToString(const std::vector<af::AxisPtr> &axes) {
  std::vector<std::string> axes_strs;
  axes_strs.reserve(axes.size());
  for (const auto &axis : axes) {
    axes_strs.emplace_back(axis == nullptr ? "nullptr" : axis->name);
  }
  return af::ToString(axes_strs);
}

std::vector<af::AscNodePtr> GetParentNodes(const af::AscNodePtr &node) {
  std::vector<af::AscNodePtr> parentNodes;
  const auto &inNodes = node->GetInNodes();
  for (const auto &parentNode : inNodes) {
    af::AscNodePtr ascParentNode = std::dynamic_pointer_cast<af::AscNode>(parentNode);
    if (ascParentNode != nullptr) {
      parentNodes.push_back(ascParentNode);
    }
  }
  return parentNodes;
}

std::vector<af::AscNodePtr> GetChildNodes(const af::AscNodePtr &node) {
  std::vector<af::AscNodePtr> childNodes;
  const auto &outNodes = node->GetOutNodes();
  for (const auto &childNode : outNodes) {
    af::AscNodePtr ascChildNode = std::dynamic_pointer_cast<af::AscNode>(childNode);
    if (ascChildNode != nullptr) {
      childNodes.push_back(ascChildNode);
    }
  }
  return childNodes;
}

// 收集 node 沿输入方向可达的全部祖先节点(含 node 自身)。visited 去重保证每个节点
// 只展开一次, 即使存在汇聚菱形或环也不会重复遍历。
static std::unordered_set<af::AscNodePtr> CollectAncestorNodes(const af::AscNodePtr &node) {
  std::unordered_set<af::AscNodePtr> ancestors{node};
  std::vector<af::AscNodePtr> pending{node};
  while (!pending.empty()) {
    const auto current = pending.back();
    pending.pop_back();
    for (const auto &parent : GetParentNodes(current)) {
      if (ancestors.insert(parent).second) {
        pending.emplace_back(parent);
      }
    }
  }
  return ancestors;
}

bool HasReduceNodeOnPath(const af::AscNodePtr &b, const af::AscNodePtr &a) {
  // 功能: 判断是否存在一条 b->a 的路径(沿输入方向), 其上(含 b/a 自身)有 reduce 节点。
  // 原实现 DfsReduceNodeBetweenBA 无 visited 递归枚举 b->a 的全部路径, 在门控菱形等
  // 汇聚结构串联、且途中没有 reduce 可提前返回时, 路径数呈指数增长。
  // 节点 n 位于某条 b->a 路径上, 当且仅当:
  //   1. n 能从 b 沿输入方向到达, 即 n 是 b 的祖先;
  //   2. n 能沿输入方向到达 a, 即 n 是 a 的下游(从 a 沿出边可达)。
  // 分别求 b 的祖先集合与 a 的下游集合求交即可, 无需枚举路径。
  const auto b_ancestors = CollectAncestorNodes(b);
  if (b_ancestors.count(a) == 0UL) {
    return false;
  }
  std::unordered_set<af::AscNodePtr> a_descendants{a};
  std::vector<af::AscNodePtr> pending{a};
  while (!pending.empty()) {
    const auto current = pending.back();
    pending.pop_back();
    for (const auto &child : GetChildNodes(current)) {
      if (a_descendants.insert(child).second) {
        pending.emplace_back(child);
      }
    }
  }
  for (const auto &node : b_ancestors) {
    if ((a_descendants.count(node) != 0UL) && ScheduleUtils::IsReduce(node)) {
      return true;
    }
  }
  return false;
}

bool ScheduleUtils::IsLastAxisReduce(const ascir::ImplGraph &impl_graph) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node)) {
      if (node->GetType() == "Softmax") {
        return true;
      }
      std::vector<ascir::SizeExpr> src_strides;
      if (ScheduleUtils::GetReduceInputStrides(*node, src_strides) != af::SUCCESS) {
        return false;
      }
      const std::vector<ascir::SizeExpr> &dst_strides = node->outputs[0].attr.strides;
      if (src_strides.empty() || src_strides.size() != dst_strides.size()) {
        return false;
      }
      auto last_index = src_strides.size() - 1;
      return (af::SymbolicUtils::StaticCheckEq(src_strides[last_index], dst_strides[last_index]) !=
              af::TriBool::kTrue) &&
             (af::SymbolicUtils::StaticCheckEq(dst_strides[last_index], af::sym::kSymbolZero) == af::TriBool::kTrue);
    }
  }
  return false;
}

bool ScheduleUtils::IsReduceOnTailAxis(const af::AscNodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  const auto &input_repeats = node->inputs[0].attr.repeats;
  const auto &output_repeats = node->outputs[0].attr.repeats;
  if (input_repeats.empty() || input_repeats.size() != output_repeats.size()) {
    return false;
  }
  const auto tail_index = input_repeats.size() - 1UL;
  for (size_t i = 0UL; i < tail_index; ++i) {
    if (af::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) != af::TriBool::kTrue) {
      return false;
    }
  }
  return af::SymbolicUtils::StaticCheckEq(input_repeats[tail_index], output_repeats[tail_index]) != af::TriBool::kTrue;
}

bool ScheduleUtils::IsNormStruct(const ascir::ImplGraph &implGraph) {
  for (const auto &node : implGraph.GetAllNodes()) {
    auto parents = GetParentNodes(node);
    if (parents.size() <= 1) {
      continue;
    }
    std::unordered_set<af::AscNodePtr> allAncestors;
    std::vector<std::unordered_set<af::AscNodePtr>> parentAncestors(parents.size());
    std::unordered_map<af::AscNodePtr, int> ancestorDistances;
    for (size_t i = 0; i < parents.size(); ++i) {
      auto &ancestors = parentAncestors[i];
      std::stack<std::pair<af::AscNodePtr, int>> stack;
      stack.push({parents[i], 1});

      while (!stack.empty()) {
        auto [current, distance] = stack.top();
        stack.pop();

        if (ancestors.count(current) != 0) {
          continue;
        }
        ancestors.insert(current);

        if ((ancestorDistances.count(current) == 0) || distance < ancestorDistances[current]) {
          ancestorDistances[current] = distance;
        }

        const auto currentParents = GetParentNodes(current);
        for (const auto &currentParent : currentParents) {
          stack.push({currentParent, distance + 1});
        }
      }
      allAncestors.insert(ancestors.begin(), ancestors.end());
    }

    af::AscNodePtr nearestCommonAncestor = nullptr;
    int32_t minDistance = std::numeric_limits<int>::max();
    for (const auto &potentialAncestor : allAncestors) {
      bool isCommon = true;
      for (const auto &ancestors : parentAncestors) {
        if (ancestors.count(potentialAncestor) == 0) {
          isCommon = false;
          break;
        }
      }

      if (isCommon) {
        int distance = ancestorDistances[potentialAncestor];
        if (distance < minDistance) {
          minDistance = distance;
          nearestCommonAncestor = potentialAncestor;
        }
      }
    }

    if (nearestCommonAncestor != nullptr) {
      if (IsCompute(nearestCommonAncestor) && !IsStore(nearestCommonAncestor)) {
        if (HasReduceNodeOnPath(node, nearestCommonAncestor)) {
          GELOGD("The node %s is norm struct.", node->GetName().c_str());
          return true;
        }
      }
    }
  }

  return false;
}

bool HasBroadcastDescendantNode(const af::AscNodePtr &node) {
  const auto &outNodes = node->GetOutNodes();
  for (const auto &childNode : outNodes) {
    af::AscNodePtr ascChildNode = std::dynamic_pointer_cast<af::AscNode>(childNode);
    std::stack<af::AscNodePtr> stack;
    stack.push(ascChildNode);
    while (!stack.empty()) {
      auto current = stack.top();
      stack.pop();
      if (ScheduleUtils::IsBroadcast(current)) {
        return true;
      }

      const auto currentChilds = GetChildNodes(current);
      for (const auto &currentChild : currentChilds) {
        stack.push(currentChild);
      }
    }
  }
  return false;
}

bool ScheduleUtils::IsReduceArFullLoad(const ascir::ImplGraph &implGraph) {
  for (const auto &node : implGraph.GetAllNodes()) {
    if (!ScheduleUtils::IsReduce(node)) {
      continue;
    }

    if (node->GetType() == "Softmax") {
      GELOGD("Reduce node %s is Softmax, force all load.", node->GetName().c_str());
      return true;
    }

    if (HasBroadcastDescendantNode(node)) {
      GELOGD("There is a broadcast node behind the reduced node %s.", node->GetName().c_str());
      return true;
    }

    auto parents = GetParentNodes(node);
    std::unordered_set<af::AscNodePtr> allAncestors;
    std::vector<std::unordered_set<af::AscNodePtr>> parentAncestors(parents.size());
    for (size_t i = 0; i < parents.size(); ++i) {
      auto &ancestors = parentAncestors[i];
      std::stack<std::pair<af::AscNodePtr, int>> stack;
      stack.push({parents[i], 1});

      while (!stack.empty()) {
        auto [current, distance] = stack.top();
        stack.pop();

        if (ancestors.count(current) != 0) {
          continue;
        }
        ancestors.insert(current);

        const auto currentParents = GetParentNodes(current);
        for (const auto &currentParent : currentParents) {
          stack.push({currentParent, distance + 1});
        }
      }
      allAncestors.insert(ancestors.begin(), ancestors.end());
    }

    for (const auto &potentialAncestor : allAncestors) {
      if (GetChildNodes(potentialAncestor).size() > 1) {
        GELOGD("The reduce node %s is multiref struct.", node->GetName().c_str());
        return true;
      }
    }
  }
  return false;
}

bool ScheduleUtils::HasComputeType(const ascir::ImplGraph &impl_graph, const af::ComputeType compute_type) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (node->attr.api.compute_type == compute_type) {
      return true;
    }
  }
  return false;
}

// 该接口校验了brc单输出，并非针对sclar直连brc的通用接口
bool ScheduleUtils::IsScalarBroadcastNode(const ascir::NodeView &node) {
  GELOGD("%s[%s] output_size=%u, input_size=%u", node->GetTypePtr(), node->GetNamePtr(), node->GetOutDataNodesSize(),
         node->GetInDataNodesSize());
  if (!IsBroadcast(node)) {
    return false;
  }
  // 当前只支持输入输入输出节点数是1的Scalar广播场景
  if (node->GetOutDataNodesSize() != 1UL || node->GetInDataNodesSize() != 1UL) {
    return false;
  }
  return ascgen_utils::IsScalarInput(node->inputs[0].attr.repeats);
}

bool ScheduleUtils::IsScalarBrc(const af::AscNodePtr &node) {
  if (!IsBroadcast(node)) {
    return false;
  }
  const auto &repeats = node->inputs[0].attr.repeats;
  return std::all_of(repeats.begin(), repeats.end(),
                     [](const af::Expression &repeat) { return ascgen_utils::ExpressEq(repeat, af::sym::kSymbolOne); });
}

bool ScheduleUtils::HasSameInput(const af::AscNodePtr &node) {
  std::set<af::NodePtr> inputs;
  for (const auto &in_anchor : node->GetAllInDataAnchors()) {
    GE_ASSERT_NOTNULL(in_anchor);
    GE_ASSERT_NOTNULL(in_anchor->GetPeerOutAnchor());
    GE_ASSERT_NOTNULL(in_anchor->GetPeerOutAnchor()->GetOwnerNode());
    const af::NodePtr in_node = in_anchor->GetPeerOutAnchor()->GetOwnerNode();
    if (inputs.count(in_node) > 0) {
      return true;
    }
    inputs.emplace(in_node);
  }
  return false;
}

Status ScheduleUtils::SwapInputIndex(const ascir::NodeView &node, const int32_t idx1, const int32_t idx2) {
  GELOGD("Swap input %d and %d for node %s[%s].", idx1, idx2, node->GetTypePtr(), node->GetNamePtr());
  GE_ASSERT_TRUE(static_cast<uint32_t>(std::max(idx1, idx2)) < node->GetAllInDataAnchorsSize());
  const auto &first_in_anchor = node->GetInDataAnchor(idx1);
  const auto &second_in_anchor = node->GetInDataAnchor(idx2);
  GE_ASSERT_NOTNULL(first_in_anchor);
  GE_ASSERT_NOTNULL(second_in_anchor);
  const auto &first_out_anchor = first_in_anchor->GetPeerOutAnchor();
  const auto &second_out_anchor = second_in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(first_out_anchor);
  GE_ASSERT_NOTNULL(second_out_anchor);

  GE_ASSERT_SUCCESS(af::GraphUtils::RemoveEdge(first_out_anchor, first_in_anchor));
  GE_ASSERT_SUCCESS(af::GraphUtils::RemoveEdge(second_out_anchor, second_in_anchor));
  GE_ASSERT_SUCCESS(af::GraphUtils::AddEdge(first_out_anchor, second_in_anchor));
  GE_ASSERT_SUCCESS(af::GraphUtils::AddEdge(second_out_anchor, first_in_anchor));
  return af::SUCCESS;
}

/**
 * @brief 获取 Transpose 输入端真实生产者输出 Tensor 的轴列表。
 *
 * 通过 input[0] 数据锚点定位生产者和输出端口，并校验类型及端口范围，避免误用其他父节点输出。
 */
Status ScheduleUtils::GetInputForTranspose(af::AscNode &node, std::vector<ascir::AxisId> &input_axis) {
  const auto input_anchor = node.GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(input_anchor, "The node %s has no input[0] anchor.", node.GetNamePtr());
  const auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(peer_out_anchor, "The node %s input[0] has no producer.", node.GetNamePtr());
  const auto producer = std::dynamic_pointer_cast<af::AscNode>(peer_out_anchor->GetOwnerNode());
  GE_ASSERT_NOTNULL(producer, "The node %s input[0] producer is null.", node.GetNamePtr());
  const auto output_index = peer_out_anchor->GetIdx();
  GE_ASSERT_TRUE(output_index >= 0 && static_cast<size_t>(output_index) < producer->outputs().size(),
                 "The node %s input[0] producer output index[%d] is out of range.", node.GetNamePtr(), output_index);
  input_axis = producer->outputs[static_cast<size_t>(output_index)].attr.axis;
  GELOGD("Found transpose input from %s output[%d], the axis is %s.", producer->GetNamePtr(), output_index,
         af::ViewMemberToString(input_axis).c_str());
  return af::SUCCESS;
}

bool ScheduleUtils::IsNeedDiscontinuousAligned(const af::AscTensorAttr &attr) {
  for (auto id = attr.vectorized_axis.rbegin(); id != attr.vectorized_axis.rend(); ++id) {
    auto iter = std::find(attr.axis.begin(), attr.axis.end(), *id);
    GE_ASSERT_TRUE(iter != attr.axis.end(), "Cannot find vectorized axis [%ld], axis attr may be invalid.", *id);
    const size_t index = std::distance(attr.axis.begin(), iter);
    // 考虑到通用模板要兼顾reduce的限制, 因此,尾轴为1的非连续load,不会当成DisContinuous处理
    if ((index == attr.repeats.size() - 1UL) &&
        (af::SymbolicUtils::StaticCheckEq(attr.repeats[index], af::sym::kSymbolOne) == af::TriBool::kTrue)) {
      return false;
    }
    if (af::SymbolicUtils::StaticCheckEq(attr.strides[index], af::sym::kSymbolZero) == af::TriBool::kTrue) {
      continue;
    }
    return af::SymbolicUtils::StaticCheckNe(attr.strides[index], af::sym::kSymbolOne) == af::TriBool::kTrue;
  }
  return false;
}

Status ScheduleUtils::RemoveNode(const ascir::ImplGraph &impl_graph, const af::AscNodePtr &node,
                                 const af::OutDataAnchorPtr &pre_out_anchor) {
  for (auto &out_anchor : node->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_anchor);
    for (auto &next_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      GE_CHECK_NOTNULL(next_in_anchor);
      GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::ReplaceEdgeSrc(out_anchor, next_in_anchor, pre_out_anchor));
    }
  }
  af::NodeUtils::UnlinkAll(*node);
  GE_CHECK_NOTNULL(af::AscGraphUtils::GetComputeGraph(impl_graph));
  af::GraphUtils::RemoveNodeWithoutRelink(af::AscGraphUtils::GetComputeGraph(impl_graph), node);
  return af::SUCCESS;
}

bool ScheduleUtils::FindContinuesBroadcastNode(const ascir::NodeView &node,
                                               std::vector<af::AscNodePtr> &continues_brc_nodes) {
  auto brc_node = node;
  continues_brc_nodes.push_back(node);
  while (brc_node != nullptr) {
    GE_ASSERT_TRUE(brc_node->GetInDataNodesSize() == 1UL, "Brc[%s] input size != 1", brc_node->GetNamePtr());
    GE_ASSERT_TRUE(brc_node->GetOutDataNodesSize() > 0UL, "Brc[%s] has not output.", brc_node->GetNamePtr());
    GE_ASSERT_NOTNULL(brc_node->GetOutDataNodes().at(0UL));
    af::AscNodePtr next_brc_node = std::dynamic_pointer_cast<af::AscNode>(brc_node->GetOutDataNodes().at(0UL));
    GE_ASSERT_NOTNULL(next_brc_node);
    // 如果下一个节点是brc，则本节点输出引用只能是1个；否则，本节点可以接多个引用。
    if (!af::ops::IsOps<af::ascir_op::Broadcast>(next_brc_node) || brc_node->GetOutDataNodesSize() != 1UL) {
      GELOGD("Next node of Broadcast is %s[%s], stop searching.", next_brc_node->GetTypePtr(),
             next_brc_node->GetNamePtr());
      break;
    }

    continues_brc_nodes.push_back(next_brc_node);
    brc_node = next_brc_node;
  }
  return true;
}

Status ScheduleUtils::AddRemovePadAfter(af::AscGraph &graph, const af::AscNodePtr &node,
                                        af::AscNodePtr &remove_pad_node, const int32_t idx) {
  GE_ASSERT_NOTNULL(node);
  const auto &dtype = node->outputs[idx].attr.dtype;
  GE_WARN_ASSERT(ScheduleUtils::IsNodeSupportDataType<af::ascir_op::RemovePad>(dtype));

  const std::string node_name = node->GetName() + "_remove_pad_" + std::to_string(idx);
  af::ascir_op::RemovePad remove_pad_op(node_name.c_str());
  remove_pad_node = graph.AddNode(remove_pad_op);
  GE_ASSERT_NOTNULL(remove_pad_node);
  remove_pad_node->attr = node->attr;
  remove_pad_node->outputs[0].attr = node->outputs[0].attr;
  remove_pad_node->attr.api.compute_type = af::ComputeType::kComputeElewise;
  remove_pad_node->attr.api.type = af::ApiType::kAPITypeCompute;
  remove_pad_node->attr.api.unit = af::ComputeUnit::kUnitVector;

  const auto out_anchor = node->GetOutDataAnchor(idx);
  GE_ASSERT_NOTNULL(out_anchor);
  for (auto &in_anchor : out_anchor->GetPeerInDataAnchors()) {
    GE_ASSERT_SUCCESS(af::GraphUtils::ReplaceEdgeSrc(out_anchor, in_anchor, remove_pad_node->GetOutDataAnchor(0)));
  }
  GE_ASSERT_SUCCESS(af::GraphUtils::AddEdge(out_anchor, remove_pad_node->GetInDataAnchor(0)));
  return af::SUCCESS;
}

Status ScheduleUtils::RemoveNodeDst(const ascir::ImplGraph &impl_graph, const af::AscNodePtr &node,
                                    const af::InDataAnchorPtr &next_in_anchor) {
  for (auto &in_anchor : node->GetAllInDataAnchors()) {
    GE_CHECK_NOTNULL(in_anchor);
    auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out_anchor);
    GE_ASSERT_GRAPH_SUCCESS(af::GraphUtils::ReplaceEdgeDst(peer_out_anchor, in_anchor, next_in_anchor));
  }
  af::NodeUtils::UnlinkAll(*node);
  GE_CHECK_NOTNULL(af::AscGraphUtils::GetComputeGraph(impl_graph));
  af::GraphUtils::RemoveNodeWithoutRelink(af::AscGraphUtils::GetComputeGraph(impl_graph), node);
  return af::SUCCESS;
}

bool ScheduleUtils::IsOutNodeWithMultiInputs(const af::AscNodePtr &node) {
  GE_CHECK_NOTNULL(node);
  for (const auto &out_node : node->GetOutAllNodes()) {
    GE_CHECK_NOTNULL(out_node);
    if (out_node->GetInDataNodes().size() != 1UL) {
      GELOGD("Node %s out node %s has multiple input nodes.", node->GetNamePtr(), out_node->GetNamePtr());
      return true;
    }
  }
  return false;
}

namespace {
// 按“输出维 = 各输入该维之和”解析 concat 维；命中返回 true 并写入 diff_dim / is_first_dim。
// 单独成函数以避免抬高 ResolveDiffDim 的嵌套深度（CodeCheck 超大深度函数门禁）。
bool ResolveConcatDimByOutputSum(const af::AscNodePtr &node, size_t &diff_dim, bool &is_first_dim) {
  if (node->inputs.Size() < 2U) {
    return false;
  }
  const auto &out_repeats = node->outputs[0].attr.repeats;
  for (size_t k = 1U; k < node->inputs.Size(); ++k) {
    if (node->inputs[static_cast<uint32_t>(k)].attr.repeats.size() != out_repeats.size()) {
      return false;
    }
  }
  for (size_t i = 0U; i < out_repeats.size(); ++i) {
    af::Expression sum = node->inputs[0].attr.repeats[i];
    for (size_t k = 1U; k < node->inputs.Size(); ++k) {
      sum = sum + node->inputs[static_cast<uint32_t>(k)].attr.repeats[i];
    }
    if (af::SymbolicUtils::StaticCheckEq(out_repeats[i], sum) != af::TriBool::kTrue) {
      continue;
    }
    size_t non_one_before = 0U;
    for (size_t j = 0U; j < i; ++j) {
      if (af::SymbolicUtils::StaticCheckEq(out_repeats[j], af::ops::One) != af::TriBool::kTrue) {
        ++non_one_before;
      }
    }
    diff_dim = i;
    is_first_dim = ((non_one_before == 0U) || (diff_dim == 0UL));
    return true;
  }
  return false;
}
}  // namespace

Status ScheduleUtils::ResolveDiffDim(const af::AscNodePtr &node, size_t &diff_dim, bool &is_first_dim) {
  const auto &input_repeats = node->inputs[0].attr.repeats;
  const auto &output_repeats = node->outputs[0].attr.repeats;
  GE_ASSERT_TRUE(input_repeats.size() == output_repeats.size(),
                 "input_repeats.size() = %zu, mismatches output_repeats.size() = %zu", input_repeats.size(),
                 output_repeats.size());
  // 优先按“输出维 = 各输入该维之和”解析真正的 concat 维。原实现把 input 与 output 的符号比较为 kUnknown
  // 的维直接当作“不同”，在输入含广播/合并维（符号维 vs 常量）时会选错 concat 维，使 split store 偏移沿
  // 错轴、运行期越界。此处用 sum 关系优先定位（抽成 helper 以控制函数嵌套深度），找不到再回退原有逻辑。
  size_t sum_dim = 0U;
  bool sum_is_first = false;
  if (ResolveConcatDimByOutputSum(node, sum_dim, sum_is_first)) {
    diff_dim = sum_dim;
    is_first_dim = sum_is_first;
    GELOGI("node:%s resolve concat dim by output-sum: diff_dim = %zu, is_first_dim = %d", node->GetName().c_str(),
           diff_dim, static_cast<int32_t>(is_first_dim));
    return af::SUCCESS;
  }
  diff_dim = 0UL;
  size_t non_one_count = 0U;
  for (size_t i = 0U; i < input_repeats.size(); ++i) {
    if (af::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) != af::TriBool::kTrue) {
      diff_dim = i;
      is_first_dim = (non_one_count == 0);
      break;
    }
    if (af::SymbolicUtils::StaticCheckEq(input_repeats[i], af::ops::One) != af::TriBool::kTrue) {
      ++non_one_count;
    }
  }
  is_first_dim = (is_first_dim || (diff_dim == 0UL));  // 单输入时，当成首轴转store处理
  GELOGI("node:%s input_shape = %s, output_shape = %s, is_first_dim = %d, diff_dim = %zu", node->GetName().c_str(),
         af::ToString(input_repeats).c_str(), af::ToString(output_repeats).c_str(), is_first_dim, diff_dim);
  return af::SUCCESS;
}

Status ScheduleUtils::RecalculateStridesFromRepeats(const std::vector<af::Expression> &repeats,
                                                    std::vector<af::Expression> &strides) {
  GE_ASSERT_TRUE(!repeats.empty(), "The repeats is empty.");
  strides.resize(repeats.size());
  af::Expression current_stride = af::sym::kSymbolOne;
  for (size_t i = repeats.size(); i > 0; --i) {
    size_t idx = i - 1;
    if (af::SymbolicUtils::StaticCheckEq(repeats[i - 1], af::sym::kSymbolOne) == af::TriBool::kTrue) {
      strides[idx] = af::sym::kSymbolZero;
    } else {
      strides[idx] = current_stride;
      current_stride = current_stride * repeats[idx];
    }
  }
  return af::SUCCESS;
}

Status ScheduleUtils::ClearAllSizeVar(const af::AscGraph &graph) {
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  const auto graph_attr = af::AscGraphUtils::GetComputeGraph(graph)->GetOrCreateAttrsGroup<af::AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  graph_attr->size_vars.clear();
  return af::SUCCESS;
}

// 判断节点的Micro API是否支持Scalar输入，用于scalar_broadcast优化
// 支持的算子：比较类(Ge/Eq/Ne/Le/Lt/Gt)和二元计算类(Add/Minimum/Maximum)
bool ScheduleUtils::IsMicroApiSupportsScalarInput(const af::AscNodePtr &node) {
  return af::ops::IsOps<af::ascir_op::Ge>(node) || af::ops::IsOps<af::ascir_op::Eq>(node) ||
         af::ops::IsOps<af::ascir_op::Ne>(node) || af::ops::IsOps<af::ascir_op::Le>(node) ||
         af::ops::IsOps<af::ascir_op::Lt>(node) || af::ops::IsOps<af::ascir_op::Gt>(node) ||
         af::ops::IsOps<af::ascir_op::Add>(node) || af::ops::IsOps<af::ascir_op::Minimum>(node) ||
         af::ops::IsOps<af::ascir_op::Maximum>(node);
}

void ScheduleUtils::GenerateStrides(const std::vector<ge::Expression> &repeats, std::vector<ge::Expression> &strides) {
  ge::Expression stride = af::sym::kSymbolOne;
  strides.resize(repeats.size());
  for (auto i = static_cast<int32_t>(repeats.size() - 1); i >= 0; --i) {
    if (ascgen_utils::ExpressEq(repeats[i], af::sym::kSymbolOne)) {
      strides[i] = af::sym::kSymbolZero;
    } else {
      strides[i] = stride;
    }
    stride = (stride * repeats[i]);
  }
}
}  // namespace optimize
