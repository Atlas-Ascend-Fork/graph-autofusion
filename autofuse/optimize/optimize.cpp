/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "optimize.h"
#include <utility>
#include <queue>
#include "attr_utils.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascir_utils.h"
#include "autoschedule/autoschedule.h"
#include "autoschedule/schedule.h"
#include "graph_properties_cache.h"
#include "fused_graph/fused_graph_unfolder.h"
#include "fused_graph/fused_graph_modifier.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/utils/graph_utils.h"
#include "task_generator/schedule_task_generator.h"
#include "task_generator/reduce_schedule_case_generator.h"
#include "fusion/autofuse_attrs.h"
#include "buffer_allocate/buf_que_allocator.h"
#include "ascgraph_info_complete.h"
#include "indirect_load/indirect_load_graph_query.h"
#include "schedule_utils.h"
#include "common_utils.h"
#include "arg_reduce_utils.h"
#include "v35/optimize/partition/vector_func_partitioner.h"
#include "node_utils.h"
#include "optimize/graph_pass/pass_runner_handler.h"
#include "optimize/graph_pass/cast_reorder_pass.h"
#include "optimize/graph_pass/split_combine_pass.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "optimize/graph_completeness/dtype_consistency.h"
#include "pre_process/pre_process.h"
#include "static_ub_template_filter.h"
#include "common/l2_cache_hint_manager.h"
#include "common/platform_context.h"
#include "backend/backend_spec.h"
#include "schedule_graph_validator.h"
#include "utils/extern_math_util.h"

using namespace ascir;
using namespace optimize;
using namespace af::ascir_op;
using namespace af::ops;

namespace {
const char *const kAttrAscGraph = "ascgraph";
constexpr int64_t kInvalidNodeId = -1;
constexpr size_t kMaxGraphNameLength = 60UL;  // 截断后的最大graph name长度

bool GetCopyGroupNodes(const af::AscGraph &graph, af::AscNodePtr &load_node, af::AscNodePtr &store_node) {
  af::AscNodePtr data_node;
  for (const auto &node : graph.GetAllNodes()) {
    if (af::ops::IsOps<Load>(node) && load_node == nullptr) {
      load_node = node;
    } else if (af::ops::IsOps<Data>(node) && data_node == nullptr) {
      data_node = node;
    } else if (af::ops::IsOps<Store>(node) && store_node == nullptr) {
      store_node = node;
    } else if (!af::ops::IsOps<Output>(node)) {
      return false;
    }
  }
  return load_node != nullptr && data_node != nullptr && store_node != nullptr && load_node->outputs().size() == 1U &&
         store_node->outputs().size() == 1U;
}
bool GetContiguousCopyExtent(const af::AscGraph &graph, int64_t &elements) {
  const auto axes = graph.GetAllAxis();
  // The offset-store copy template has one non-unit source axis before tiling.
  // Read that original extent, since the scheduled repeats include tile variables.
  elements = 1;
  for (const auto &axis : axes) {
    if (axis->type != af::Axis::kAxisTypeOriginal) {
      continue;
    }
    int64_t extent = 0;
    if (!axis->size.GetConstValue(extent) || extent <= 0 || (extent > 1 && elements > 1)) {
      return false;
    }
    elements *= extent;
  }
  return true;
}
bool EstimateCopyGroupMinCores(const ascir::ScheduleGroup &group, const ge::PlatformInfo &platform, int64_t &needed) {
  if (group.impl_graphs.size() != 1U || !group.runtime_shape_vars.empty()) {
    return false;
  }
  af::AscNodePtr load_node;
  af::AscNodePtr store_node;
  if (!GetCopyGroupNodes(group.impl_graphs[0], load_node, store_node)) {
    return false;
  }
  const auto &ub = load_node->outputs[0].attr;
  const auto &dst = store_node->outputs[0].attr;
  if (ub.vectorized_axis.size() != 1U || dst.vectorized_axis != ub.vectorized_axis ||
      !ScheduleUtils::IsVectorizedAxisContinuousInGM(ub) || !ScheduleUtils::IsVectorizedAxisContinuousInGM(dst) ||
      ub.que.buf_num <= 0 || ub.dtype != dst.dtype) {
    return false;
  }
  int64_t elements = 0;
  if (!GetContiguousCopyExtent(group.impl_graphs[0], elements)) {
    return false;
  }
  const int64_t element_bytes = ge::GetSizeByDataType(ub.dtype);
  const int64_t capacity = platform.ub_size / ub.que.buf_num;
  int64_t total = 0;
  if (capacity <= 0 || element_bytes <= 0 || ge::MulOverflow(elements, element_bytes, total)) {
    return false;
  }
  needed = std::min((total - 1) / capacity, static_cast<int64_t>(platform.aiv_num)) + 1;
  return true;
}

// Two static contiguous copy groups can oversubscribe the vector cores even
// at their largest one-tile UB allocation. Give each group the full core
// budget when they would already need to share cores.
bool CopyGroupsExceedParallelBudget(const ascir::ScheduledResult &result) {
  if (result.semantic_name != ascgen_utils::template_semantic::kConcatOffsetStore ||
      result.schedule_groups.size() != 2U) {
    return false;
  }
  const auto spec = optimize::BackendSpec::GetInstance();
  if (spec == nullptr ||
      spec->transpose_mode != static_cast<uint32_t>(optimize::TransposeMode::TRANSPOSE_MODE_UNNORMAL)) {
    return false;
  }
  ge::PlatformInfo platform;
  if (ge::PlatformContext::GetInstance().GetPlatformInfo(platform) != af::SUCCESS || platform.aiv_num <= 0 ||
      platform.ub_size <= 0) {
    return false;
  }
  int64_t needed = 0;
  for (const auto &group : result.schedule_groups) {
    int64_t group_cores = 0;
    if (!EstimateCopyGroupMinCores(group, platform, group_cores)) {
      return false;
    }
    needed += group_cores;
  }
  return needed > platform.aiv_num;
}

bool CanAlignRCoreWorkspace(const ScheduleTask &schedule_task) {
  if (schedule_task.reduce_type != ReduceTemplateType::kRCore) {
    return false;
  }
  const auto spec = BackendSpec::GetInstance();
  const bool supports_workspace_alignment =
      spec != nullptr && spec->transpose_mode == static_cast<uint32_t>(TransposeMode::TRANSPOSE_MODE_UNNORMAL);
  for (const auto &grouped_graph : schedule_task.grouped_graphs) {
    for (const auto &node : grouped_graph.GetAllNodes()) {
      if (node == nullptr) {
        continue;
      }
      if (ascgen_utils::IsArgReduceType(node->GetType())) {
        return true;
      }
      if (!supports_workspace_alignment || !IsOps<Sum>(node) || node->outputs().size() != 1U ||
          node->outputs[0].attr.dtype != ge::DT_FLOAT) {
        continue;
      }
      // One FP32 partial per core fits into a shared cache line without alignment.
      const auto &shape = node->outputs[0].attr.repeats;
      if (!std::all_of(shape.begin(), shape.end(), [](const af::Expression &extent) {
            return af::SymbolicUtils::StaticCheckEq(extent, af::sym::kSymbolOne) == af::TriBool::kTrue;
          })) {
        continue;
      }
      const auto producers = node->GetInDataNodes();
      if (std::any_of(producers.begin(), producers.end(), [](const af::NodePtr &producer) {
            const auto asc_producer = std::dynamic_pointer_cast<af::AscNode>(producer);
            return asc_producer != nullptr && ScheduleUtils::IsElewise(asc_producer);
          })) {
        return true;
      }
    }
  }
  return false;
}

// 截断 graph name，保留前 kMaxGraphNameLength 个字符
std::string TruncateGraphName(const std::string &name) {
  if (name.length() <= kMaxGraphNameLength) {
    return name;
  }
  return name.substr(0, kMaxGraphNameLength);
}

// graph_name添加索引格式为: original_name_S{result_idx}G{group_idx}C{impl_idx}
std::string GenerateIndexedGraphName(const std::string &original_name, size_t result_idx, size_t group_idx,
                                     size_t impl_idx) {
  std::ostringstream oss;
  oss << original_name << "_S" << result_idx << "G" << group_idx << "C" << impl_idx;
  return oss.str();
}

Status FinalizeIndexedGraphs(std::vector<ascir::ScheduledResult> &scheduled_results) {
  for (size_t result_idx = 0UL; result_idx < scheduled_results.size(); ++result_idx) {
    auto &scheduled_result = scheduled_results[result_idx];
    for (size_t group_idx = 0UL; group_idx < scheduled_result.schedule_groups.size(); ++group_idx) {
      auto &schedule_group = scheduled_result.schedule_groups[group_idx];
      for (size_t impl_idx = 0UL; impl_idx < schedule_group.impl_graphs.size(); ++impl_idx) {
        auto &impl_graph = schedule_group.impl_graphs[impl_idx];
        std::string old_name = impl_graph.GetName();
        std::string new_name = GenerateIndexedGraphName(old_name, result_idx, group_idx, impl_idx);
        // 修改 impl_graph 的 name
        auto compute_graph = af::AscGraphUtils::GetComputeGraph(impl_graph);
        GE_ASSERT_NOTNULL(compute_graph);
        compute_graph->SetName(new_name);
        GELOGD("Rename graph: [%s] -> [%s]", old_name.c_str(), new_name.c_str());

        // 如果有 score func，直接在 map 中更新 key（只查找一次）
        auto node = schedule_group.graph_name_to_score_funcs.extract(old_name);
        if (!node.empty()) {
          node.key() = std::move(new_name);
          const auto inserted = schedule_group.graph_name_to_score_funcs.insert(std::move(node));
          GELOGD("Update score func key: [%s] -> [%s]", old_name.c_str(), inserted.position->first.c_str());
        }
      }
    }
  }
  return af::SUCCESS;
}

bool IsAxisContinuous(const af::AscGraph &graph, const int64_t pre_id_idx, const int64_t post_id_idx) {
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    if ((pre_id_idx < 0) || (post_id_idx < 0) || (static_cast<size_t>(pre_id_idx) >= node->attr.sched.axis.size()) ||
        (static_cast<size_t>(post_id_idx) >= node->attr.sched.axis.size())) {
      return false;
    }
    auto pre_id = node->attr.sched.axis[pre_id_idx];
    auto post_id = node->attr.sched.axis[post_id_idx];
    for (auto &out_tensor : node->outputs()) {
      auto pre_iter = std::find(out_tensor->attr.axis.begin(), out_tensor->attr.axis.end(), pre_id);
      auto post_iter = std::find(out_tensor->attr.axis.begin(), out_tensor->attr.axis.end(), post_id);
      if ((pre_iter == out_tensor->attr.axis.end()) || (post_iter == out_tensor->attr.axis.end())) {
        return false;
      }
      auto pre_idx = std::distance(out_tensor->attr.axis.begin(), pre_iter);
      auto post_idx = std::distance(out_tensor->attr.axis.begin(), post_iter);
      if ((pre_idx < 0) || (post_idx < 0) || (static_cast<size_t>(pre_idx) >= out_tensor->attr.strides.size()) ||
          (static_cast<size_t>(post_idx) >= out_tensor->attr.strides.size()) ||
          (static_cast<size_t>(post_idx) >= out_tensor->attr.repeats.size())) {
        return false;
      }
      auto post_stride = out_tensor->attr.strides[post_idx] * out_tensor->attr.repeats[post_idx];
      if ((pre_idx + 1 != post_idx) ||
          (af::SymbolicUtils::StaticCheckEq(out_tensor->attr.strides[pre_idx], post_stride) != af::TriBool::kTrue)) {
        return false;
      }
    }
  }
  return true;
}

std::vector<std::vector<int64_t>> MergeContinuousPairs(const std::vector<std::pair<int64_t, int64_t>> &potential_axis) {
  std::vector<std::vector<int64_t>> continuous_ids;
  if (potential_axis.empty()) {
    return continuous_ids;
  }

  std::vector<int64_t> current_chain;
  current_chain.push_back(potential_axis[0].first);
  current_chain.push_back(potential_axis[0].second);

  for (size_t i = 1UL; i < potential_axis.size(); ++i) {
    const auto &cur_pair = potential_axis[i];
    if (current_chain.back() == cur_pair.first) {
      current_chain.push_back(cur_pair.second);
    } else {
      continuous_ids.push_back(current_chain);
      current_chain.clear();
      current_chain.push_back(cur_pair.first);
      current_chain.push_back(cur_pair.second);
    }
  }
  continuous_ids.push_back(current_chain);

  return continuous_ids;
}

// gather 图合轴约束：向量化点落在 tile 内轴（TILE_IN）上，而 host 侧 tiling data 生成
// 要求 inner 轴只能追溯到唯一原始轴（tiling_data_generator.cpp 的
// AddAxesTailSizeAndLoopNum）。因此 MERGED 轴（from 含多个原始轴）不能作为 tile 切分
// 对象，否则 GenTilingData 断言失败、融合算子编译失败（afError）。
// gather 特殊分支（attr_axis/params_size 判定见 AutoSchedule::GenTilingCase）只为
// y_group 中「首个轴之外」的轴生成 tiling case，所以允许最外层连续组参与合轴——它对应
// y_group 首轴并被跳过；其余连续组保持原始轴，保证候选 tile 轴都是 ORIGINAL。若唯一的
// 连续组覆盖全部循环轴，则保留该组最内层原始轴作为 tile 候选（整组合并会使 y_group
// 只剩被跳过的 MERGED 首轴）；最外层组未从首轴开始时整体不合轴。
std::vector<std::vector<int64_t>> LimitContinuousGroupsForGather(
    const std::vector<std::vector<int64_t>> &merged_axis_indexes, const int64_t axis_count) {
  if (merged_axis_indexes.empty() || merged_axis_indexes.front().front() != 0) {
    return {};
  }
  std::vector<int64_t> outermost_group = merged_axis_indexes.front();
  if (merged_axis_indexes.size() == 1UL && axis_count > 0 && outermost_group.back() == axis_count - 1) {
    if (outermost_group.size() <= 2UL) {
      return {};
    }
    outermost_group.pop_back();
  }
  return {outermost_group};
}

struct GatherParams {
  bool has_gather = false;
  int64_t attr_axis = -1;
  int64_t param_size = -1;
};

GatherParams GetGatherParamsForMerge(ascir::ImplGraph &impl_graph) {
  GatherParams info;
  info.has_gather = ScheduleUtils::GetGatherParams(impl_graph, info.attr_axis, info.param_size);
  return info;
}

std::vector<std::vector<int64_t>> MergedGroups(ascir::ImplGraph &impl_graph,
                                               const std::vector<std::pair<int64_t, int64_t>> &potential_axis_idx,
                                               const GatherParams &gather_info) {
  auto merged_groups = MergeContinuousPairs(potential_axis_idx);
  if (!gather_info.has_gather) {
    return merged_groups;
  }
  // GenTilingCase 仅在 gather 特殊分支跳过 y_group 首轴；1 维 params 且 axis==0 时走
  // 通用分支并遍历全部 y 轴，任何 MERGED 轴都可能被切为 TILE_IN，因此不合轴。
  if (gather_info.attr_axis == gather_info.param_size - 1 && gather_info.attr_axis == 0) {
    return {};
  }
  int64_t loop_axis_count = 0;
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node)) {
      loop_axis_count = static_cast<int64_t>(node->attr.sched.axis.size());
      break;
    }
  }
  return LimitContinuousGroupsForGather(merged_groups, loop_axis_count);
}

bool HasCvBroadcastWithFixedAxes(const ascir::ImplGraph &impl_graph) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ascir::IsCvMBroadcast(*node) || !ascir::GetCvBroadcastBatchAxes(*node).empty()) {
      return true;
    }
  }
  return false;
}

af::Status GetPotentialAxisPairs(ascir::ImplGraph &impl_graph,
                                 const std::set<std::pair<int64_t, int64_t>> &non_continuous_pair,
                                 std::vector<std::pair<int64_t, int64_t>> &potential_axis_idx) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node)) {
      auto axis_ids = node->attr.sched.axis;
      if (axis_ids.empty()) {
        break;
      }
      potential_axis_idx.reserve(axis_ids.size() - 1);
      for (size_t i = 0UL; i < axis_ids.size() - 1; ++i) {
        potential_axis_idx.emplace_back(i, i + 1);
      }
      break;
    }
  }
  // 剔除根据规则产生的不连续轴(后续reduce和brc考虑放规则里, 减少全局判断耗时
  potential_axis_idx.erase(
      std::remove_if(potential_axis_idx.begin(), potential_axis_idx.end(),
                     [&non_continuous_pair](const auto &pair) { return non_continuous_pair.count(pair) > 0; }),
      potential_axis_idx.end());
  // 剩下的根据全图repeat/stride判断是否连续
  for (auto it = potential_axis_idx.rbegin(); it != potential_axis_idx.rend();) {
    if (!IsAxisContinuous(impl_graph, it->first, it->second)) {
      auto normal_it = it.base();
      ++it;
      potential_axis_idx.erase(normal_it - 1);
    } else {
      ++it;
    }
  }
  return af::SUCCESS;
}

af::Status ApplyMergedAxisGroups(ascir::ImplGraph &impl_graph,
                                 const std::vector<std::vector<int64_t>> &merged_axis_indexes,
                                 std::vector<af::AxisPtr> &new_merged_axes) {
  std::map<std::vector<af::AxisId>, af::AxisId> from_id_to_merged_id;
  for (auto node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    std::vector<af::AxisId> node_merged_id;
    for (const auto &from_idx : merged_axis_indexes) {
      std::vector<af::AxisId> from_ids;
      for (const int64_t index : from_idx) {
        GE_ASSERT_TRUE(index >= 0 && static_cast<size_t>(index) < node->attr.sched.axis.size(),
                       "merged axis index %ld is out of range for node [%s].", index, node->GetNamePtr());
        from_ids.emplace_back(node->attr.sched.axis[index]);
      }
      auto iter = from_id_to_merged_id.find(from_ids);
      if (iter == from_id_to_merged_id.end()) {
        auto merged_axis = impl_graph.MergeAxis(from_ids);
        new_merged_axes.push_back(merged_axis);
        node_merged_id.push_back(merged_axis->id);
        from_id_to_merged_id[from_ids] = merged_axis->id;
      } else {
        node_merged_id.push_back(iter->second);
      }
    }
    for (auto axis_id : node_merged_id) {
      GELOGD("Apply merged axis id [%ld] to node:[%s].", axis_id, node->GetNamePtr());
      GE_ASSERT_TRUE(impl_graph.ApplyMerge(node, axis_id), "Failed to apply merged axis id %ld to node:[%s].", axis_id,
                     node->GetNamePtr());
    }
  }
  return af::SUCCESS;
}

std::unordered_set<size_t> IdentifyZeroStrideAxisIndices(const ascir::ImplGraph &owner_graph) {
  std::vector<bool> is_zero_stride_axis;
  bool include_reduce = false;
  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (!ScheduleUtils::IsBuffer(node) && is_zero_stride_axis.empty()) {
      is_zero_stride_axis.resize(node->attr.sched.axis.size(), true);
    }
    if (ScheduleUtils::IsReduce(node)) {
      include_reduce = true;
    }
  }

  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }

    // 当前节点包含_keep_first_axis属性且为true，或者图上包含reduce节点时，需要保留首轴
    bool keep_first_axis = false;
    (void)af::AttrUtils::GetBool(node->GetOpDesc(), "_keep_first_axis", keep_first_axis);
    keep_first_axis = keep_first_axis || include_reduce;

    const auto &loop_axes = node->attr.sched.axis;
    for (size_t loop_idx = 0UL; loop_idx < loop_axes.size(); ++loop_idx) {
      bool has_non_zero_stride = false;
      for (const auto &output : node->outputs()) {
        auto iter = std::find(output->attr.axis.begin(), output->attr.axis.end(), loop_axes[loop_idx]);
        GE_ASSERT_TRUE(iter != output->attr.axis.end());

        auto axis_index = static_cast<size_t>(std::distance(output->attr.axis.begin(), iter));
        GE_ASSERT_TRUE(axis_index < output->attr.strides.size(), "axis index [%zu] is out of range, max_size:[%zu].",
                       axis_index, output->attr.strides.size());

        if (af::SymbolicUtils::StaticCheckEq(output->attr.strides[axis_index], af::sym::kSymbolZero) !=
                af::TriBool::kTrue ||
            (keep_first_axis && (axis_index == 0))) {
          has_non_zero_stride = true;
          break;
        }
      }

      if (has_non_zero_stride && loop_idx < is_zero_stride_axis.size()) {
        is_zero_stride_axis[loop_idx] = false;
      }
    }
  }

  std::unordered_set<size_t> zero_stride_axis_indices;
  for (size_t i = 0UL; i < is_zero_stride_axis.size(); ++i) {
    if (is_zero_stride_axis[i]) {
      zero_stride_axis_indices.emplace(i);
    }
  }
  // 全0场景,不需要删除
  if (zero_stride_axis_indices.size() == is_zero_stride_axis.size()) {
    return {};
  }

  return zero_stride_axis_indices;
}

Status GetDirectFatherNode(const af::AscGraph &impl_graph, std::map<int64_t, int64_t> &dir_father_nodes) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    for (const auto &out_node : node->GetOutAllNodes()) {
      GE_CHECK_NOTNULL(out_node);
      GE_CHECK_NOTNULL(out_node->GetOpDesc());
      // 若输出节点为store或output，则认为其父节点即自己，否则所有节点的公共父节点都会搜索到store->output节点，保证并查集能够搜索到两个节点的公共计算节点。
      if (af::ops::IsOps<Store>(out_node) || af::ops::IsOps<Output>(out_node)) {
        dir_father_nodes.insert(std::make_pair(node->GetOpDesc()->GetId(), node->GetOpDesc()->GetId()));
        continue;
      }
      dir_father_nodes.insert(std::make_pair(node->GetOpDesc()->GetId(), out_node->GetOpDesc()->GetId()));
    }
  }
  return af::SUCCESS;
}

bool FindRoot(std::map<int64_t, int64_t> &dir_father_nodes, const int64_t node_id, int64_t &root) {
  std::vector<int64_t> path;
  int64_t cur = node_id;
  bool found_root = false;
  while (!found_root) {
    auto it = dir_father_nodes.find(cur);
    // 与 operator[] 语义保持一致：缺失键视为父节点 0，并补入映射
    int64_t parent = 0;
    if (it == dir_father_nodes.end()) {
      dir_father_nodes.emplace(cur, parent);
    } else {
      parent = it->second;
    }
    if (parent == cur) {
      root = cur;
      found_root = true;
    } else if (std::find(path.begin(), path.end(), cur) != path.end()) {
      // 父映射成环时父子关系无定义，无法确定公共计算节点
      return false;
    } else {
      path.push_back(cur);
      cur = parent;
    }
  }
  // 路径压缩（仅在无环时进行，根不变）
  for (int64_t n : path) {
    dir_father_nodes[n] = root;
  }
  return true;
}

bool HasSameComputeNode(std::map<int64_t, int64_t> &dir_father_nodes, int64_t node0_id, int64_t node1_id) {
  int64_t root0 = 0;
  int64_t root1 = 0;
  if (!FindRoot(dir_father_nodes, node0_id, root0) || !FindRoot(dir_father_nodes, node1_id, root1)) {
    return false;
  }
  return root0 == root1;
}

// 统计各队列上的节点：Load 一律按其输出的 que.id 计入；其余节点（如 Gather）的输出若为队列张量同样计入。
// 只统计 Load 会漏掉与 Load 共用队列的间接加载类张量：这类 Load 被前移后，两者在同一 TQue 上的入队区间重叠
Status GetMapFromQueId2NodeId(const af::AscGraph &impl_graph,
                              std::map<int64_t, vector<int64_t>> &nodes_with_same_queid) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    if (af::ops::IsOps<Load>(node)) {
      nodes_with_same_queid[node->outputs[0].attr.que.id].emplace_back(node->GetOpDesc()->GetId());
      continue;
    }
    for (const auto &output : node->outputs()) {
      if (output->attr.mem.alloc_type == af::AllocType::kAllocTypeQueue) {
        nodes_with_same_queid[output->attr.que.id].emplace_back(node->GetOpDesc()->GetId());
      }
    }
  }
  return af::SUCCESS;
}

Status SearchNodesNeedForward(const af::AscGraph &impl_graph, std::map<int64_t, int64_t> &need_forward_nodes_id,
                              int64_t &first_load_id) {
  std::map<int64_t, int64_t> dir_father_nodes;  // 以节点id形式存储所有节点的直接父节点
  GE_ASSERT_SUCCESS(GetDirectFatherNode(impl_graph, dir_father_nodes));
  constexpr size_t load_thresh = 2UL;    // 能够参与调序的load节点个数阈值
  size_t num_of_load_need_adjust = 0UL;  // 用于记录需要调序的load节点个数，判断是否达到阈值
  size_t index_data_and_load = 0UL;
  std::map<int64_t, vector<int64_t>> nodes_with_same_queid;  // 获取TQue的共复用情况（含非Load节点的队列张量）
  GE_ASSERT_SUCCESS(GetMapFromQueId2NodeId(impl_graph, nodes_with_same_queid));
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    if (num_of_load_need_adjust >= load_thresh) {
      GELOGD("The number of loads that need to be brought forward is %zu, which reaches threshold %zu.",
             num_of_load_need_adjust, load_thresh);
      break;
    }
    if (first_load_id == kInvalidNodeId && af::ops::IsOps<Load>(node)) {
      first_load_id = node->GetOpDesc()->GetId();
      num_of_load_need_adjust++;
      continue;
    }
    // 记录需要调序的input(data/workspace)和load节点：1. 非首load 2. 所在队列未被共复用（队列上没有其它节点的
    // 张量，含Gather等非Load节点的队列张量） 3. 和首load有公共计算节点 4. 输出节点为非多输入节点
    if (first_load_id != kInvalidNodeId && af::ops::IsOps<Load>(node) && node->GetOpDesc()->GetId() > first_load_id &&
        nodes_with_same_queid[node->outputs[0].attr.que.id].size() == 1UL &&
        HasSameComputeNode(dir_father_nodes, node->GetOpDesc()->GetId(), first_load_id)) {
      for (const auto &in_node : node->GetInAllNodes()) {
        GE_CHECK_NOTNULL(in_node);
        GE_CHECK_NOTNULL(in_node->GetOpDesc());
        if (ScheduleUtils::IsBuffer(std::dynamic_pointer_cast<af::AscNode>(in_node)) &&
            in_node->GetOpDesc()->GetId() > first_load_id) {
          GELOGD("Input node %s is after first load, needs to be advanced.", in_node->GetNamePtr());
          need_forward_nodes_id.insert(std::make_pair(in_node->GetOpDesc()->GetId(), index_data_and_load++));
        }
      }
      if (ScheduleUtils::IsOutNodeWithMultiInputs(node)) {
        continue;
      }
      GELOGD("Node %s needs to be advanced.", node->GetNamePtr());
      need_forward_nodes_id.insert(std::make_pair(node->GetOpDesc()->GetId(), index_data_and_load++));
      num_of_load_need_adjust++;
    }
  }
  return af::SUCCESS;
}

Status DoSeqAdjustment(const af::AscGraph &impl_graph, const std::map<int64_t, int64_t> &need_forward_nodes_id,
                       const int64_t &first_load_id) {
  const size_t need_forward_nodes_num = need_forward_nodes_id.size();
  if (need_forward_nodes_num <= 0UL || first_load_id == kInvalidNodeId) {
    return af::SUCCESS;
  }
  int64_t start_index_other_nodes = first_load_id + static_cast<int64_t>(need_forward_nodes_num) + 1;
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    if (node->GetOpDesc()->GetId() <= first_load_id) {
      continue;
    }
    if (node->GetOpDesc()->GetId() > need_forward_nodes_id.rbegin()->first) {
      GELOGD("No need to adjust node after node %" PRId64 ".", need_forward_nodes_id.rbegin()->first);
      break;
    }
    if (need_forward_nodes_id.find(node->GetOpDesc()->GetId()) != need_forward_nodes_id.end()) {
      GELOGD("Move node with id %" PRId64 " and name %s forward.", node->GetOpDesc()->GetId(), node->GetNamePtr());
      node->GetOpDesc()->SetId(first_load_id + need_forward_nodes_id.at(node->GetOpDesc()->GetId()) + 1);
      continue;
    }
    node->GetOpDesc()->SetId(start_index_other_nodes++);
  }
  return af::SUCCESS;
}

// [候选图级打分函数兜底] AutoSchedule 不回填 AutoScheduleOutput::score_func，
// 任务生成侧给出的打分函数只落到 schedule_result.score_func（结果级）；
// 候选图级注册因此因空串被跳过 → model_info.score_func 为空 → 每个
// TilingCaseXxxImpl 继承基类 CalcScore{return 0;} → 所有候选 0 分、平票按发射序，
// 运行期/静态打分整体静默失效（PR#2884 的收益无法落地）。
// 兜底只在含 IndirectLoad 的图上启用（其它模板的打分注册语义保持不变）。
bool GraphContainsIndirectLoad(const af::AscGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    if (node != nullptr && node->GetType() == ascgen_utils::template_semantic::kIndirectLoad) {
      return true;
    }
  }
  return false;
}

std::string RegisterScoreFuncInScheduleGroup(const autoschedule::AutoScheduleOutput &schedule_output,
                                             ScheduleGroup &schedule_group, const bool should_skip_registry = true,
                                             const std::string &fallback_score_func = "") {
  const std::string score_func = schedule_output.score_func.empty() ? fallback_score_func : schedule_output.score_func;
  if (score_func.empty()) {
    return "";
  }

  const std::string graph_name = schedule_output.scheduled_graph.GetName();

  if (should_skip_registry) {
    GELOGD("Not a valid case, skip register template score func of graph [%s].", graph_name.c_str());
    return "";
  }

  schedule_group.graph_name_to_score_funcs[graph_name] = score_func;
  return graph_name;
}

af::Status CopyImplGraphs(const std::vector<autoschedule::AutoScheduleOutput> &schedule_outputs,
                          std::vector<ascir::ScheduledResult> &scheduled_results_cur) {
  for (size_t i = 0UL; i < scheduled_results_cur.size(); ++i) {
    auto &cur_result = scheduled_results_cur[i];
    ScheduleGroup cur_group;
    cur_group.impl_graphs.reserve(schedule_outputs.size());
    for (const auto &result : schedule_outputs) {
      ascir::ImplGraph copied_graph(result.scheduled_graph.GetName().c_str());
      GE_ASSERT_TRUE(copied_graph.CopyFrom(result.scheduled_graph));
      cur_group.impl_graphs.push_back(std::move(copied_graph));
      RegisterScoreFuncInScheduleGroup(result, cur_group);
    }
    cur_result.schedule_groups.emplace_back(std::move(cur_group));
  }
  return af::SUCCESS;
}

bool CanDoReMergeAxis(const af::AscGraph &impl_graph, ReduceTemplateType reduce_type) {
  GraphPropertiesCache cache(impl_graph);
  // 如果包含Gather、Cube类型节点，则不能重新合并轴
  // RCore类型中包含Reduce的图依赖固定的二维调度轴，不能重新合并轴
  const bool is_rcore_reduce = (reduce_type == ReduceTemplateType::kRCore) && cache.HasReduce();
  return !is_rcore_reduce && !cache.HasGather() && !cache.HasCube();
}

void FilterComplexTilingDataScoreFuncs(std::vector<::ascir::ScheduledResult> &scheduled_results,
                                       const std::set<std::string> &scored_graph_names) {
  // 如果没有需要清理的图名，直接返回
  if (scored_graph_names.empty()) {
    return;
  }
  // 只为单result单group场景注册打分函数
  if (scheduled_results.size() == 1UL && scheduled_results[0].schedule_groups.size() == 1UL) {
    GELOGD("Autoschedule score func for graph simple tiling data: %zu results, %zu groups", scheduled_results.size(),
           scheduled_results[0].schedule_groups.size());
    return;
  }

  // [IL 运行期打分保留] 本过滤的语义是"复杂 tilingdata 不开放 nddma 模板打分"，
  // 但 IndirectLoad 候选的打分函数走同一张 graph_name_to_score_funcs：若一并删掉，
  // 复杂结果（多 result / 多 group）下 model_info.score_func 为空，候选竞标静默退化到
  // 基类 CalcScore{return 0;}——动态 shape 的运行期打分整体失效且无日志。
  // 因此按"图内是否含 IndirectLoad 节点"区分，IL 图一律保留。
  std::set<std::string> indirect_load_graph_names;
  for (const auto &result : scheduled_results) {
    for (const auto &group : result.schedule_groups) {
      for (const auto &impl_graph : group.impl_graphs) {
        for (const auto &node : impl_graph.GetAllNodes()) {
          if (node != nullptr && node->GetType() == ascgen_utils::template_semantic::kIndirectLoad) {
            indirect_load_graph_names.insert(impl_graph.GetName());
            break;
          }
        }
      }
    }
  }
  for (auto &result : scheduled_results) {
    for (auto &group : result.schedule_groups) {
      // 遍历 score_funcs，判断是否在 scored_graph_names 中
      auto it = group.graph_name_to_score_funcs.begin();
      while (it != group.graph_name_to_score_funcs.end()) {
        if (indirect_load_graph_names.count(it->first) != 0UL) {
          GELOGI(
              "Keep autoschedule score func for IndirectLoad graph [%s] in complex tiling data: %zu results, "
              "%zu groups",
              it->first.c_str(), scheduled_results.size(), result.schedule_groups.size());
          ++it;
          continue;
        }
        if (scored_graph_names.count(it->first) == 0) {
          ++it;
          continue;
        }
        // 只删除在 scored_graph_names 中的打分函数
        GELOGD("Clear autoschedule score func for graph [%s] in complex tiling data: %zu results, %zu groups",
               it->first.c_str(), scheduled_results.size(), result.schedule_groups.size());
        it = group.graph_name_to_score_funcs.erase(it);
      }
    }
  }
}

/**
 * @brief 执行 Schedule 阶段的图契约校验及既有输出元数据检查。
 *
 * 新增校验必须在后续图重写、轴索引和 Codegen 前执行，失败状态沿原有 Optimize 链路返回。
 */
Status CheckGraphValidity(const af::AscGraph &graph) {
  GE_CHK_STATUS_RET(ValidateScheduleGraph(graph), "%s", GetScheduleValidationError().c_str());
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (size_t i = 0UL; i < node->outputs().size(); ++i) {
      const auto &tensor = node->outputs[i];
      const auto &axis = tensor.attr.axis;
      const auto &repeats = tensor.attr.repeats;
      const auto &strides = tensor.attr.strides;
      GE_ASSERT_TRUE(axis.size() == repeats.size() && repeats.size() == strides.size(),
                     "Output tensor[%zu] of node [%s] has mismatched sizes: axis=%zu, repeat=%zu, stride=%zu.", i,
                     node->GetNamePtr(), axis.size(), repeats.size(), strides.size());
    }
  }
  return af::SUCCESS;
}

bool IsRemovableDanglingNode(const af::NodePtr &node) {
  if (node == nullptr) {
    return false;
  }
  // 参照PassUtils::PruneGraph中的实现，保留输入输出节点
  if (IsOps<Data>(node) || IsOps<ScalarData>(node) || IsOps<Output>(node) || IsOps<Workspace>(node)) {
    return false;
  }
  return node->GetOutDataNodesSize() == 0U && node->GetOutControlNodesSize() == 0U;
}

bool IsDanglingInputNode(const af::NodePtr &node) {
  if (node == nullptr || (!IsOps<Data>(node) && !IsOps<ScalarData>(node))) {
    return false;
  }
  return node->GetOutDataNodesSize() == 0U && node->GetOutControlNodesSize() == 0U;
}

Status GetOutputNodes(const af::ComputeGraphPtr &graph, std::vector<af::NodePtr> &output_nodes) {
  GE_ASSERT_NOTNULL(graph);
  output_nodes.clear();
  for (const auto &node : graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    if (IsOps<Output>(node) || (IsOps<Workspace>(node) && node->GetOutDataNodesSize() == 0U)) {
      output_nodes.push_back(node);
    }
  }
  return af::SUCCESS;
}

Status LinkDanglingInputNodesToOutput(const af::ComputeGraphPtr &graph) {
  GE_ASSERT_NOTNULL(graph);
  std::vector<af::NodePtr> output_nodes;
  GE_CHK_STATUS_RET(GetOutputNodes(graph, output_nodes), "Get output nodes failed, graph:[%s].",
                    graph->GetName().c_str());
  if (output_nodes.empty()) {
    GELOGW("Graph [%s] does not contain valid output nodes, skip linking dangling input nodes.",
           graph->GetName().c_str());
    return af::SUCCESS;
  }
  const auto &first_output_node = output_nodes.front();
  for (const auto &node : graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    if (!IsDanglingInputNode(node)) {
      continue;
    }
    // Data/ScalarData保留输入签名，通过控制边挂到输出节点避免完全悬空
    GE_ASSERT_GRAPH_SUCCESS(
        af::GraphUtils::AddEdge(node->GetOutControlAnchor(), first_output_node->GetInControlAnchor()));
    GELOGD("Add extra control edge between input node[%s] and output node[%s] in graph[%s].", node->GetNamePtr(),
           first_output_node->GetNamePtr(), graph->GetName().c_str());
  }
  return af::SUCCESS;
}

Status RemoveDanglingNodes(const af::ComputeGraphPtr &graph) {
  GE_ASSERT_NOTNULL(graph);
  size_t total_removed = 0UL;
  bool has_removed = false;
  do {
    has_removed = false;
    std::vector<af::NodePtr> nodes_to_remove;
    // 先收集再删除，避免遍历过程中修改图节点容器
    for (const auto &node : graph->GetDirectNode()) {
      GE_ASSERT_NOTNULL(node);
      if (IsRemovableDanglingNode(node)) {
        nodes_to_remove.push_back(node);
      }
    }
    for (const auto &node : nodes_to_remove) {
      GELOGW("Remove dangling node [%s], type [%s], graph [%s].", node->GetNamePtr(), node->GetTypePtr(),
             graph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(graph->RemoveNode(node));
      ++total_removed;
      has_removed = true;
    }
    // 删除末端节点后，上游节点可能变成新的无消费者节点
  } while (has_removed);
  GELOGI("Remove dangling nodes end, graph [%s], removed node num [%zu].", graph->GetName().c_str(), total_removed);
  return af::SUCCESS;
}

Status RemoveDanglingNodes(af::AscGraph &graph) {
  auto compute_graph = af::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  GE_CHK_STATUS_RET(RemoveDanglingNodes(compute_graph), "Remove dangling nodes failed, graph:[%s].",
                    graph.GetName().c_str());
  for (const auto &node : compute_graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    if (node->GetType() == "Unsupported") {
      const auto *error_msg = af::AttrUtils::GetStr(node->GetOpDescBarePtr(), "error_msg");
      GELOGE(af::FAILED, "Graph [%s] contains Unsupported node [%s]: %s", graph.GetName().c_str(), node->GetNamePtr(),
             error_msg != nullptr ? error_msg->c_str() : "unknown reason");
      return af::FAILED;
    }
  }
  GE_CHK_STATUS_RET(LinkDanglingInputNodesToOutput(compute_graph), "Link dangling input nodes failed, graph:[%s].",
                    graph.GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(graph));
  return af::SUCCESS;
}

// 判定 R 轴分核 phase-1 各 tiling case 的 var relation 表达式是否跨 case 一致: relation 表达式以
// src group tiling data 字段求值, 运行时读到的是胜出 impl 写入的求解值, 一致(各 case 切分结构
// 相同, 如 r_group 单轴或全规约退化空 relation)时单一表达式可覆盖全部 impl; 不一致(单 reduce
// 多 R 轴, 各 case 切分结构不同)时单一表达式会算错 workspace 尺寸, 调用方不可做多 impl 打包
bool IsVarRelationsConsistent(const std::vector<autoschedule::AutoScheduleOutput> &schedule_outputs) {
  const auto &base_relations = schedule_outputs.front().var_relations_;
  for (const auto &schedule_output : schedule_outputs) {
    const auto &cur_relations = schedule_output.var_relations_;
    if (cur_relations.size() != base_relations.size()) {
      return false;
    }
    for (const auto &relation : cur_relations) {
      const auto base_it = base_relations.find(relation.first);
      if (base_it == base_relations.end() ||
          af::SymbolicUtils::ToString(base_it->second) != af::SymbolicUtils::ToString(relation.second)) {
        return false;
      }
    }
  }
  return true;
}
}  // namespace

Status Optimizer::AppendReduceFirstStageGroup(std::vector<autoschedule::AutoScheduleOutput> &schedule_outputs,
                                              std::vector<ascir::ScheduledResult> &scheduled_results_cur, size_t index,
                                              ScheduleTask &schedule_task) const {
  GE_ASSERT_TRUE(!schedule_outputs.empty(), "No phase-1 tiling case for reduce first stage.");
  // 单 reduce 多 R 轴非 norm 图 (ReducePartitionCaseGenerator 仅对多 reduce / norm 类多 R 轴图跳过
  // R-core 模板生成) 会进入此处且 relation 不一致, 回退 ExpandReduceFirstStageResults 走逐 case
  // 展开的既有流程; 一致时走下方多 impl 打包路径
  if (!IsVarRelationsConsistent(schedule_outputs)) {
    return ExpandReduceFirstStageResults(schedule_outputs, scheduled_results_cur, index, schedule_task);
  }
  // phase_1 各 tiling case 装进同一 group 作为多 impl(与 CopyImplGraphs 的 phase_2 模式一致), 由
  // kernel 侧 GenMulGroupKernelWithRegTilingKey 生成 TILING_KEY_IS 组合分支, 结果数不随 case 数相乘
  const auto &base_relations = schedule_outputs.front().var_relations_;
  for (auto &d : scheduled_results_cur) {
    ScheduleGroup schedule_group;
    schedule_group.impl_graphs.reserve(schedule_outputs.size());
    for (const auto &schedule_output : schedule_outputs) {
      ascir::ImplGraph copied_graph(schedule_output.scheduled_graph.GetName().c_str());
      GE_ASSERT_TRUE(copied_graph.CopyFrom(schedule_output.scheduled_graph));
      schedule_group.impl_graphs.push_back(std::move(copied_graph));
      RegisterScoreFuncInScheduleGroup(schedule_output, schedule_group);
    }
    d.schedule_groups.emplace_back(std::move(schedule_group));
    RefreshGroupRelation(index, base_relations, schedule_task, d);
  }
  return af::SUCCESS;
}

Status Optimizer::ExpandReduceFirstStageResults(std::vector<autoschedule::AutoScheduleOutput> &schedule_outputs,
                                                std::vector<ascir::ScheduledResult> &scheduled_results_cur,
                                                size_t index, ScheduleTask &schedule_task) const {
  std::vector<ascir::ScheduledResult> scheduled_results_tmp;
  for (auto &schedule_output : schedule_outputs) {
    ScheduleGroup schedule_group = {{schedule_output.scheduled_graph}, {}};
    for (auto &d : scheduled_results_cur) {
      for (auto &existing_group : d.schedule_groups) {
        ScheduleGroup copied_group;
        copied_group.impl_graphs.reserve(existing_group.impl_graphs.size());
        for (const auto &impl_graph : existing_group.impl_graphs) {
          ascir::ImplGraph copied(impl_graph.GetName().c_str());
          GE_ASSERT_TRUE(copied.CopyFrom(impl_graph));
          copied_group.impl_graphs.push_back(std::move(copied));
        }
        copied_group.graph_name_to_score_funcs = existing_group.graph_name_to_score_funcs;
        existing_group = std::move(copied_group);
      }
      d.schedule_groups.emplace_back(schedule_group);
      RefreshGroupRelation(index, schedule_output.var_relations_, schedule_task, d);
      scheduled_results_tmp.emplace_back(d);
      d.schedule_groups.pop_back();
    }
    RegisterScoreFuncInScheduleGroup(schedule_output, schedule_group);
  }
  scheduled_results_tmp.swap(scheduled_results_cur);
  return af::SUCCESS;
}

Optimizer::Optimizer(const OptimizerOptions &options) : options_(options) {}

Status Optimizer::DeserializeAscGraphNodes(const af::ComputeGraphPtr &fused_graph,
                                           std::map<af::Node *, af::AscGraph> &asc_backend_to_ascgraph,
                                           SizeVarSet &original_var_set,
                                           std::vector<af::Expression> &frontend_shape_vars) {
  for (auto &node : fused_graph->GetDirectNodePtr()) {
    GE_ASSERT_NOTNULL(node);
    if (node->GetType() == kAscGraphNodeType) {
      const std::string *serialized_ascgraph = af::AttrUtils::GetStr(node->GetOpDescBarePtr(), kAttrAscGraph);
      GE_ASSERT_NOTNULL(serialized_ascgraph, "Failed to get serialized ascgraph attr from node:[%s].",
                        node->GetNamePtr());
      std::string graph_name = node->GetName() + "_ascgraph";
      af::AscGraph ascgraph(graph_name.c_str());
      GE_CHK_STATUS_RET(af::AscGraphUtils::DeserializeFromReadable(*serialized_ascgraph, ascgraph),
                        "DeserializeFromReadable failed, graph:[%s].", fused_graph->GetName().c_str());
      std::vector<af::Expression> graph_shape_vars;
      GE_CHK_STATUS_RET(AscGraphInfoComplete::CollectFrontendShapeVars(ascgraph, graph_shape_vars),
                        "Collect frontend shape vars failed, graph:[%s].", ascgraph.GetName().c_str());
      frontend_shape_vars.insert(frontend_shape_vars.end(), graph_shape_vars.begin(), graph_shape_vars.end());
      ascgraph.SetGraphType(af::AscGraphType::kImplGraph);
      GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(ascgraph), "CompleteApiInfo failed");
      AscGraphInfoComplete::AppendOriginalSizeVar(ascgraph, original_var_set);
      ascir::utils::DumpGraph(ascgraph, "AfterDeserialize");
      asc_backend_to_ascgraph.emplace(node, ascgraph);
    }
  }
  GE_ASSERT_TRUE(!asc_backend_to_ascgraph.empty(), "The fused graph [%s] is invalid, which has none AscBackend node.",
                 fused_graph->GetName().c_str());
  return af::SUCCESS;
}

Status Optimizer::Optimize(const af::ComputeGraphPtr &fused_graph,
                           ascir::FusedScheduledResult &fused_scheduled_result) {
  GELOGI("Fused graph optimize in, graph_name:[%s].", fused_graph->GetName().c_str());
  // RAII Guard，函数结束时自动清空 fused_graph_name
  ascir::utils::FusedGraphNameGuard guard(fused_graph->GetName());
  ascir::utils::DumpComputeGraph(fused_graph, "BaseFusedGraph");
  if (options_.graph_type == GraphType::kFusedAscBackend) {
    return OptimizeFusedAscBackend(fused_graph, fused_scheduled_result);
  }
  std::map<af::Node *, af::AscGraph> asc_backend_to_ascgraph;
  SizeVarSet original_var_set;
  std::vector<af::Expression> frontend_shape_vars;
  GE_CHK_STATUS_RET(
      DeserializeAscGraphNodes(fused_graph, asc_backend_to_ascgraph, original_var_set, frontend_shape_vars),
      "Deserialize ascgraph nodes failed, graph:[%s].", fused_graph->GetName().c_str());
  // If there is more than one Ascend backend on the fused graph, it is necessary to determine whether partial sub -
  // graphs can be merged based on the supported scenarios. If there are still more than one Ascend nodes after the
  // merging, it should be converted into multiple schedule groups.
  af::AscGraph hint_graph(fused_graph->GetName().c_str());
  if (asc_backend_to_ascgraph.size() > 1UL) {
    GE_CHK_STATUS_RET(FusedGraphUnfolder::UnfoldFusedGraph(fused_graph, asc_backend_to_ascgraph, hint_graph),
                      "Failed to unfold graph[%s].", fused_graph->GetName().c_str());
  } else {
    hint_graph = asc_backend_to_ascgraph.begin()->second;
  }
  auto owner_graph = af::AscGraphUtils::GetComputeGraph(hint_graph);
  GE_ASSERT_NOTNULL(owner_graph);
  owner_graph->SetName(ascgen_utils::GenValidName(fused_graph->GetName()));
  GE_ASSERT_SUCCESS(Optimize(hint_graph, fused_scheduled_result), "optimize failed, graph:[%s].",
                    hint_graph.GetName().c_str());
  GE_CHK_STATUS_RET(AscGraphInfoComplete::NormalizeFrontendShapeVars(frontend_shape_vars),
                    "Normalize frontend shape vars failed, graph:[%s].", fused_graph->GetName().c_str());
  fused_scheduled_result.frontend_shape_vars = std::move(frontend_shape_vars);
  fused_scheduled_result.frontend_shape_vars_collected = true;
  // modify origin var and fused_graph
  fused_scheduled_result.fused_graph_name = fused_graph->GetName().c_str();
  fused_scheduled_result.origin_vars.assign(original_var_set.begin(), original_var_set.end());
  return af::SUCCESS;
}

Status Optimizer::CollectAscBackendNodes(const af::ComputeGraphPtr &fused_graph,
                                         std::map<af::Node *, af::AscGraph> &asc_backend_to_ascgraph,
                                         SizeVarSet &original_var_set,
                                         std::vector<af::Expression> &frontend_shape_vars) const {
  for (auto &node : fused_graph->GetDirectNodePtr()) {
    GE_ASSERT_NOTNULL(node);
    if (node->GetType() == kAscBackendType) {
      const auto fuse_attr = node->GetOpDesc()->GetAttrsGroup<af::AutoFuseAttrs>();
      GE_ASSERT_NOTNULL(fuse_attr, "Node %s has no AutoFuseAttrs", node->GetName().c_str());
      auto fuse_asc_graph = fuse_attr->GetAscGraph();
      GE_ASSERT_NOTNULL(fuse_asc_graph, "Cannot get ascgraph from ascbc node:[%s].", node->GetNamePtr());
      GE_CHK_STATUS_RET(ScheduleUtils::ApplyGraphSchedAxisToNodes(*fuse_asc_graph),
                        "Failed to apply graph sched axis to graph:[%s].", fuse_asc_graph->GetName().c_str());
      ascir::utils::DumpGraph(*fuse_asc_graph, "AutoFuseBeforeRemoveDanglingNodes");
      std::vector<af::Expression> graph_shape_vars;
      GE_CHK_STATUS_RET(AscGraphInfoComplete::CollectFrontendShapeVars(*fuse_asc_graph, graph_shape_vars),
                        "Collect frontend shape vars failed, graph:[%s].", fuse_asc_graph->GetName().c_str());
      frontend_shape_vars.insert(frontend_shape_vars.end(), graph_shape_vars.begin(), graph_shape_vars.end());
      GE_CHK_STATUS_RET(RemoveDanglingNodes(*fuse_asc_graph), "Remove dangling nodes failed, graph:[%s].",
                        fuse_asc_graph->GetName().c_str());
      ::ascir::utils::DumpGraph(*fuse_asc_graph, "AutoFuseBeforeOptimize");
      AscGraphInfoComplete::AppendOriginalSizeVar(*fuse_asc_graph, original_var_set);
      asc_backend_to_ascgraph.emplace(node, *fuse_asc_graph);
    }
  }
  GE_ASSERT_TRUE(!asc_backend_to_ascgraph.empty(), "The fused graph [%s] is invalid, which has none AscBackend node.",
                 fused_graph->GetName().c_str());
  GE_CHK_STATUS_RET(AscGraphInfoComplete::NormalizeFrontendShapeVars(frontend_shape_vars),
                    "Normalize frontend shape vars failed, graph:[%s].", fused_graph->GetName().c_str());
  return af::SUCCESS;
}

Status Optimizer::OptimizeFusedAscBackend(const af::ComputeGraphPtr &fused_graph,
                                          ascir::FusedScheduledResult &fused_scheduled_result) const {
  std::map<af::Node *, af::AscGraph> asc_backend_to_ascgraph;
  SizeVarSet original_var_set;
  std::vector<af::Expression> frontend_shape_vars;
  GE_CHK_STATUS_RET(CollectAscBackendNodes(fused_graph, asc_backend_to_ascgraph, original_var_set, frontend_shape_vars),
                    "Collect ascbackend nodes failed, graph:[%s].", fused_graph->GetName().c_str());
  fused_scheduled_result.frontend_shape_vars = std::move(frontend_shape_vars);
  fused_scheduled_result.frontend_shape_vars_collected = true;

  GE_ASSERT_SUCCESS(FusedGraphModifier::SubgraphConnectionsToWorkspace(fused_graph, asc_backend_to_ascgraph),
                    "Failed to add workspace between ascgraphs.");
  fused_scheduled_result.fused_graph_name = fused_graph->GetName().c_str();

  for (auto &node : fused_graph->GetDirectNodePtr()) {
    if (node->GetType() == kAscBackendType) {
      auto it = asc_backend_to_ascgraph.find(node);
      GE_ASSERT_TRUE(it != asc_backend_to_ascgraph.end());
      std::vector<::ascir::ScheduledResult> sub_results;
      GE_ASSERT_SUCCESS(OptimizeForHintGraph(it->second, sub_results), "optimize failed, graph:[%s].",
                        it->second.GetName().c_str());
      fused_scheduled_result.node_idx_to_scheduled_results.emplace_back(std::move(sub_results));
    }
  }
  fused_scheduled_result.origin_vars.assign(original_var_set.begin(), original_var_set.end());
  BufQueAllocator allocator;
  GE_CHK_STATUS_RET(allocator.PrepareImplGraphMemoryPlan(fused_scheduled_result));
  GE_CHK_STATUS_RET(StaticUbTemplateFilter().Filter(fused_scheduled_result));
  GE_CHK_STATUS_RET(ReducePartitionCaseGenerator::PreferAllLoadForOrderedLayerNorm(fused_scheduled_result));
  GE_CHK_STATUS_RET(allocator.CollectFusedIoNodes(fused_scheduled_result));
  GE_CHK_STATUS_RET(optimize::L2CacheHintManager::ParseGraph(*fused_graph, fused_scheduled_result));
  GELOGI("AllocBufQue end, graph:[%s].", fused_graph->GetName().c_str());
  TryEnableGroupParallel(fused_scheduled_result);
  for (auto &scheduled_results : fused_scheduled_result.node_idx_to_scheduled_results) {
    for (auto &result : scheduled_results) {
      GE_ASSERT_SUCCESS(FusedGraphModifier::ChangeStartingOutputToWorkspace(result.schedule_groups),
                        "Change starting output to workspace failed.");
    }
  }
  ascir::utils::DumpScheduleResult(fused_scheduled_result, "AutoFuseAfterOptimize");
  return af::SUCCESS;
}

Status Optimizer::BufQueAlloc(const ascir::HintGraph &graph, ascir::ImplGraph &impl_graph) const {
  (void)graph;
  FusedScheduledResult fused_scheduled_result;
  fused_scheduled_result.node_idx_to_scheduled_results.resize(1UL);
  fused_scheduled_result.node_idx_to_scheduled_results[0UL].resize(1UL);
  fused_scheduled_result.node_idx_to_scheduled_results[0UL][0UL].schedule_groups.resize(1UL);
  fused_scheduled_result.node_idx_to_scheduled_results[0UL][0UL].schedule_groups[0].impl_graphs.emplace_back(
      impl_graph);
  GE_CHK_STATUS_RET(BufQueAllocator().AllocBufQue(fused_scheduled_result), "AllocBufQue failed");
  return af::SUCCESS;
}

Status Optimizer::BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) const {
  for (auto &impl_graph : impl_graphs) {
    GE_CHK_STATUS_RET(this->BufQueAlloc(graph, impl_graph), "AllocBufQue failed");
  }
  return af::SUCCESS;
}

Status Optimizer::GraphPass(ascir::ImplGraph &impl_graph) const {
  return autoschedule::PassRunnerHandler::RunPasses(impl_graph);
}

Status Optimizer::GetNonContinuousAxisPairBySpecialRule(ascir::ImplGraph &impl_graph,
                                                        std::set<std::pair<int64_t, int64_t>> &non_continuous_pair) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsConcat(node) || (ScheduleUtils::IsSplit(node))) {
      const std::vector<af::Expression> &input_repeats = node->inputs[0].attr.repeats;
      const std::vector<af::Expression> &output_repeats = node->outputs[0].attr.repeats;
      GE_ASSERT_TRUE((input_repeats.size() == output_repeats.size()),
                     "The output dim cnt [%zu] of concat mismatch with input dim cnt [%zu].", output_repeats.size(),
                     input_repeats.size());

      af::Expression pre_size = af::sym::kSymbolOne;
      uint32_t concat_dim{0U};
      for (uint32_t i = 0U; i < input_repeats.size(); ++i) {
        if (af::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) != af::TriBool::kTrue) {
          concat_dim = i;
          break;
        }
        pre_size = pre_size * input_repeats[i];
      }

      if ((concat_dim > 0U) &&
          (af::SymbolicUtils::StaticCheckEq(pre_size, af::sym::kSymbolOne) != af::TriBool::kTrue)) {
        non_continuous_pair.emplace(concat_dim - 1, concat_dim);
      }
      bool no_merge_first_axis = false;
      (void)af::AttrUtils::GetBool(node->GetOpDesc(), "_keep_first_axis", no_merge_first_axis);
      if (no_merge_first_axis) {
        non_continuous_pair.emplace(0, 1);
      }
    }

    if (ScheduleUtils::IsLoad(node)) {
      auto strides = node->outputs[0U].attr.strides;
      for (int64_t i = static_cast<int64_t>(strides.size() - 1); i >= 0; --i) {
        if (af::SymbolicUtils::StaticCheckEq(strides[i], af::sym::kSymbolZero) == af::TriBool::kTrue) {
          continue;
        }
        if (af::SymbolicUtils::StaticCheckEq(strides[i], af::sym::kSymbolOne) == af::TriBool::kTrue) {
          break;
        } else {
          GELOGD("Node [%s] is last axis load, axis:[%ld].", node->GetNamePtr(), i);
          non_continuous_pair.emplace(i - 1, i);
          break;
        }
      }
      continue;
    }

    if (ScheduleUtils::IsGather(node)) {
      int64_t attr_axis = -1;
      ScheduleUtils::GetNodeIrAttrValue(node, "axis", attr_axis);
      // scalar == input[0].repeat.size() - 1 --> gather尾轴场景
      if (static_cast<size_t>(attr_axis) == node->inputs[0].attr.repeats.size() - 1 && attr_axis != 0) {
        non_continuous_pair.emplace(attr_axis - 1, attr_axis);
      }
      // scalar != input[0].repeat.size() - 1 --> gather非尾轴场景
      if (static_cast<size_t>(attr_axis) != node->inputs[0].attr.repeats.size() - 1) {
        auto indices = node->inputs[1].attr.repeats;
        attr_axis = attr_axis + indices.size() - 1;
        non_continuous_pair.emplace(attr_axis, attr_axis + 1);
      }
    }

    if (node->GetType() == "Softmax") {
      auto axis_size = static_cast<int64_t>(node->inputs[0].attr.repeats.size());
      if (axis_size > 1) {
        non_continuous_pair.emplace(
            axis_size - 2, axis_size - 1);  // Softmax沿最后一个轴做归约，最后两个轴(axis - 2、axis - 1)不能合并
      }
    }
  }
  return af::SUCCESS;
}

// ===== [删轴后退化全归约补偿] =====
// 独立于 GraphPass 期的 ExpandDimsForAllReducePass（该 pass 保持原样，本处不改动）：
// pass 在删轴前判定，广播轴（src == dst == 0）不计入归约轴，覆盖不了"删轴后才退化为纯 R"
// 的图；本组函数在 RemoveAllZeroStrideLoopAxis 删轴完成后就地复检补轴。判定口径与 pass 的
// IsAllReduce 一致，但建轴与同步方式按删轴后场景独立设计（见各函数注释）。

// 判定 reduce 节点的全部 sched 轴是否均为归约轴（src != dst && dst == 0）。
static bool IsDegeneratedAllReduce(af::AscNode &node) {
  std::vector<ascir::AxisId> axes;
  if (ScheduleUtils::GetLoopAxis(node, axes) != af::SUCCESS) {
    GELOGW("Get loop axis failed, node:[%s].", node.GetNamePtr());
    return false;
  }
  std::vector<ascir::SizeExpr> src_strides;
  std::vector<ascir::SizeExpr> dst_strides = node.outputs[0].attr.strides;
  if (ScheduleUtils::GetReduceInputStrides(node, src_strides) != af::SUCCESS) {
    GELOGW("Get reduce input strides failed, node:[%s].", node.GetNamePtr());
    return false;
  }
  GE_ASSERT_TRUE((src_strides.size() == dst_strides.size()),
                 "The output dim cnt [%zu] of reduce mismatch with input dim cnt [%zu].", dst_strides.size(),
                 src_strides.size());
  GE_ASSERT_TRUE((src_strides.size() == axes.size()),
                 "The input dim cnt [%zu] of reduce mismatch with reduce axes cnt [%zu].", src_strides.size(),
                 axes.size());
  std::vector<ascir::AxisId> reduce_axes;
  for (size_t i = 0UL; i < src_strides.size(); ++i) {
    if (src_strides[i] != dst_strides[i] && dst_strides[i] == 0) {
      reduce_axes.push_back(axes[i]);
    }
  }
  return reduce_axes.size() == axes.size();
}

// 计算节点（非 buffer）的 sched 轴是否与 Reduce 节点完全一致。比对范围与删轴循环的更新
// 范围对齐：删轴只更新非 buffer 节点，Workspace/Constant 等 buffer 节点的 sched 轴不被
// 删轴更新（保持原样或为空），不参与一致性判定；计算节点 sched 轴真分歧（多轴空间图，
// 如 concat）时返回 false。
static bool ComputeNodesShareSchedAxis(const af::AscGraph &graph, const std::vector<ascir::AxisId> &ref_axis_ids) {
  for (const auto &node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    if (node->attr.sched.axis != ref_axis_ids) {
      return false;
    }
  }
  return true;
}

// 将计算节点（非 buffer）的 sched 轴与输出视图同步到补轴后的轴空间：sched 轴与视图
// axis 整体替换为补轴列表，strides/repeats 头插（repeat=1，stride 按原首轴推算）。
// 仅同步非 buffer 节点——与删轴循环的更新范围一致，buffer 节点视图保持原样且旧 id
// 因追加建轴仍有效。
static Status SyncViewsAfterExpandDims(ascir::ImplGraph &owner_graph, const std::vector<ascir::AxisId> &old_axis_ids,
                                       const std::vector<ascir::AxisId> &new_axis_ids) {
  for (const auto &node : owner_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    auto cur_axis_ids = node->attr.sched.axis;
    GE_ASSERT_TRUE(!cur_axis_ids.empty() && cur_axis_ids == old_axis_ids,
                   "Expand dims for degenerated all reduce failed node:%s, Axis id mismatches with reduce.",
                   node->GetNamePtr());
    node->attr.sched.axis = new_axis_ids;
    for (const auto output_attr : node->outputs()) {
      output_attr->attr.axis = new_axis_ids;
      GE_ASSERT_TRUE(output_attr->attr.strides.size() == old_axis_ids.size(),
                     "Expand dims for degenerated all reduce failed node:%s, Strides mismatch with reduce.",
                     node->GetNamePtr());
      GE_ASSERT_TRUE(output_attr->attr.repeats.size() == old_axis_ids.size(),
                     "Expand dims for degenerated all reduce failed node:%s, Repeats mismatch with reduce.",
                     node->GetNamePtr());
      if (output_attr->attr.strides[0UL] == 0) {
        output_attr->attr.strides.insert(output_attr->attr.strides.begin(), One);
      } else {
        output_attr->attr.strides.insert(output_attr->attr.strides.begin(),
                                         af::sym::Mul(output_attr->attr.repeats[0UL], output_attr->attr.strides[0UL]));
      }
      output_attr->attr.repeats.insert(output_attr->attr.repeats.begin(), One);
    }
  }
  return af::SUCCESS;
}

// 删轴后退化全归约补偿：命中全归约 reduce 时在 sched 轴最前补 size=1 的 axis_1d 并同步
// 计算节点，保证下游 GenTilingGroup 的 y_group 非空，否则 GenTilingCase 枚举空集导致
// "No valid tiling cases"。与 pass 的差异（按删轴后场景独立设计）：
// 1. 追加建轴（id 取轴池尾，不重排既有轴 id）：buffer 节点视图仍引用旧 id 且不被本次
//    同步改写，重排会使这些引用悬空；
// 2. 同步范围与删轴循环一致，仅非 buffer 节点。
static Status ExpandDimsForDegeneratedAllReduce(ascir::ImplGraph &owner_graph) {
  std::vector<ascir::AxisId> old_axis_ids;
  std::vector<ascir::AxisId> new_axis_ids;
  for (const auto &node : owner_graph.GetAllNodes()) {
    if (node->attr.api.compute_type != af::ComputeType::kComputeReduce) {
      continue;
    }
    if (!IsDegeneratedAllReduce(*node)) {
      GELOGD("[ExpandDimsAllReduce] Graph[%s] reduce node[%s] is not degenerated all-reduce, skip.",
             owner_graph.GetName().c_str(), node->GetNamePtr());
      continue;
    }
    old_axis_ids = node->attr.sched.axis;
    if (!ComputeNodesShareSchedAxis(owner_graph, old_axis_ids)) {
      GELOGW(
          "[ExpandDimsAllReduce] Graph[%s] degenerated to all reduce but compute nodes have different sched "
          "axes, skip expand dims.",
          owner_graph.GetName().c_str());
      return af::SUCCESS;
    }
    auto &expand_axis = owner_graph.CreateAxis("axis_1d", One);
    GELOGI(
        "[ExpandDimsAllReduce] Graph[%s] reduce node[%s] is degenerated all-reduce, sched axis[%s], "
        "expand size-1 axis[axis_1d](id:%ld) at first.",
        owner_graph.GetName().c_str(), node->GetNamePtr(), af::ViewMemberToString(old_axis_ids).c_str(),
        expand_axis.id);
    new_axis_ids.push_back(expand_axis.id);
    new_axis_ids.insert(new_axis_ids.end(), old_axis_ids.begin(), old_axis_ids.end());
    break;
  }
  if (new_axis_ids.empty()) {
    GELOGD("[ExpandDimsAllReduce] Graph[%s] has no degenerated all-reduce reduce node, nothing to expand.",
           owner_graph.GetName().c_str());
    return af::SUCCESS;
  }
  GE_CHK_STATUS_RET(SyncViewsAfterExpandDims(owner_graph, old_axis_ids, new_axis_ids),
                    "Sync views after expand dims failed, graph:[%s].", owner_graph.GetName().c_str());
  GELOGI("[ExpandDimsAllReduce] Graph[%s] expand axis[axis_1d] done, new sched axis[%s].",
         owner_graph.GetName().c_str(), af::ViewMemberToString(new_axis_ids).c_str());
  return af::SUCCESS;
}

Status Optimizer::RemoveAllZeroStrideLoopAxis(ascir::ImplGraph &owner_graph) {
  if (ScheduleUtils::HasComputeType(owner_graph, af::ComputeType::kComputeGather)) {
    GELOGD("[RemoveZeroStride] Graph[%s] contains gather node, skip removing zero-stride loop axis.",
           owner_graph.GetName().c_str());
    return af::SUCCESS;
  }
  std::unordered_set<size_t> zero_stride_axis_indices = IdentifyZeroStrideAxisIndices(owner_graph);
  if (zero_stride_axis_indices.empty()) {
    GELOGD("[RemoveZeroStride] Graph[%s] has no all-graph zero-stride loop axis, nothing to remove.",
           owner_graph.GetName().c_str());
    return af::SUCCESS;
  }

  for (const auto &node : owner_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }

    std::vector<int64_t> valid_axis_ids;
    const auto &original_axis_ids = node->attr.sched.axis;
    for (size_t i = 0UL; i < original_axis_ids.size(); ++i) {
      if (zero_stride_axis_indices.count(i) == 0UL) {
        valid_axis_ids.push_back(original_axis_ids[i]);
      }
    }
    node->attr.sched.axis = valid_axis_ids;

    for (const auto &output : node->outputs()) {
      std::vector<int64_t> new_axis_ids;
      std::vector<af::Expression> new_repeats;
      std::vector<af::Expression> new_strides;

      for (size_t i = 0UL; i < output->attr.axis.size(); ++i) {
        auto axis_id = output->attr.axis[i];
        if (std::find(valid_axis_ids.begin(), valid_axis_ids.end(), axis_id) != valid_axis_ids.end()) {
          new_axis_ids.push_back(axis_id);
          GE_ASSERT_TRUE(i < output->attr.strides.size());
          GE_ASSERT_TRUE(i < output->attr.repeats.size());
          new_strides.push_back(output->attr.strides[i]);
          new_repeats.push_back(output->attr.repeats[i]);
        }
      }

      output->attr.axis = new_axis_ids;
      output->attr.strides = new_strides;
      output->attr.repeats = new_repeats;
    }
  }

  // [删轴后退化全归约补偿] 删除全图零 stride 广播轴后，剩余 sched 轴可能全部是 Reduce 的
  // 归约轴（纯 R 图）。GraphPass 期的 ExpandDimsForAllReducePass 在删轴前判定，广播轴
  // （src == dst == 0）不计入归约轴，无法覆盖删轴后才退化为纯 R 的图；此处删除完成后
  // 就地复检并补 axis_1d（追加建轴，不重排既有轴 id），保证下游 GenTilingGroup 的
  // y_group 非空，否则 GenTilingCase 枚举空集导致 "No valid tiling cases"。复检仅在本次
  // 确实删除过轴（删除集合非空）时到达，且非全归约/无 Reduce 图内为 no-op；比对与同步
  // 范围与删轴循环一致（跳过全部 buffer 节点），计算节点 sched 轴真分歧（多轴空间图）时
  // 跳过补偿，保持既有调度行为。
  GE_ASSERT_SUCCESS(ExpandDimsForDegeneratedAllReduce(owner_graph),
                    "Expand dims for degenerated all reduce failed, graph:[%s].", owner_graph.GetName().c_str());
  return af::SUCCESS;
}

Status Optimizer::MergeContinuousAxis(ascir::ImplGraph &impl_graph, ascir::CubeTemplateType cube_type) {
  if (HasCvBroadcastWithFixedAxes(impl_graph)) {
    return af::SUCCESS;
  }
  auto all_axis = impl_graph.GetAllAxis();
  if (all_axis.size() <= 1UL || ascgen_utils::indirect_load::FindIndirectLoadNode(impl_graph) != nullptr) {
    return af::SUCCESS;
  }
  const GatherParams gather_info = GetGatherParamsForMerge(impl_graph);
  std::set<std::pair<int64_t, int64_t>> non_continuous_pair;
  GE_ASSERT_SUCCESS(GetNonContinuousAxisPairBySpecialRule(impl_graph, non_continuous_pair));
  std::vector<std::pair<int64_t, int64_t>> potential_axis_idx;
  GE_ASSERT_SUCCESS(GetPotentialAxisPairs(impl_graph, non_continuous_pair, potential_axis_idx));
  auto merged_axis_indexes = MergedGroups(impl_graph, potential_axis_idx, gather_info);
  std::vector<af::AxisPtr> new_merged_axes;
  GE_ASSERT_SUCCESS(ApplyMergedAxisGroups(impl_graph, merged_axis_indexes, new_merged_axes));

  // TTODO 需要考虑删轴等操作,后续优化
  if ((!gather_info.has_gather) && (cube_type != ascir::CubeTemplateType::kUBFuse)) {
    // 此处合轴后的轴可以认为是original的
    for (const auto &axis : new_merged_axes) {
      axis->type = af::Axis::Type::kAxisTypeOriginal;
      axis->from.clear();
    }
    if (cube_type == ascir::CubeTemplateType::kUBFuse) {
      return af::GRAPH_SUCCESS;
    }
    GE_ASSERT_SUCCESS(ScheduleUtils::RemoveUnusedAxes(impl_graph), "Failed to remove unused axes");
  }
  return af::SUCCESS;
}

Status Optimizer::OptimizeAfterPass(af::AscGraph &graph) const {
  // 对齐 GE AscBackendSchedulerAdapter::DoAfterPass：所有图优化 pass 跑完之后的「后端适配」。
  // 1) 后端只认「一个 Load 挂一个多输出 Split」，前端 lowering 给出的多个单输出 Split 必须合并
  GE_ASSERT_SUCCESS(optimize::SplitCombineForBackend(graph), "Split combine for backend failed.");
  // 后续 GE DoAfterPass 的其它适配（CompleteIndexAttr 等）若迁移，在此追加
  return af::SUCCESS;
}

Status Optimizer::OptimizeForHintGraph(af::AscGraph &hint_graph,
                                       std::vector<ascir::ScheduledResult> &scheduled_results) const {
  ScheduleUtils::NormalizeAxisIds(hint_graph);
  hint_graph.SetGraphType(af::AscGraphType::kImplGraph);
  ascir::utils::DumpPyCode(hint_graph);
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(hint_graph), "CompleteApiInfo failed");
  GE_ASSERT_SUCCESS(CheckGraphValidity(hint_graph), "Check graph validity failed, graph:[%s].",
                    hint_graph.GetName().c_str());
  // 预处理：当前仅针对kFusedAscBackend流程生效，后续会全部放开
  if (options_.graph_type == GraphType::kFusedAscBackend) {
    GE_CHK_STATUS_RET(af::pre_process::PreProcess::Run(hint_graph), "Pre process failed");
    ascir::utils::DumpGraph(hint_graph, "AfterPreProcess");
  }
  // 截断 graph name
  std::string base_graph_name = TruncateGraphName(hint_graph.GetName());
  ascir::ImplGraph optimize_graph(base_graph_name.c_str());
  GE_ASSERT_TRUE(optimize_graph.CopyFrom(hint_graph));

  // dtype 兜底处理：针对算子实际支持的 dtype 与注册不一致的情况，插入必要的 Cast
  GE_CHK_STATUS_RET(DtypeConsistency::EnsureDtypeConsistency(optimize_graph), "Failed to ensure dtype consistency");
  ascir::utils::DumpGraph(optimize_graph, "AfterDtypeConsistency");

  // 重排 Cast 和 Transpose,
  // 针对GE前端的临时处理，后续如果和Inductor的升精度流程归一，统一放在schedule流程中，该pass可以删除
  GE_CHK_STATUS_RET(SwapCastWithPrecisionAgnosticOpsPass::Run(optimize_graph), "Failed to reorder Cast and Transpose");
  ascir::utils::DumpGraph(optimize_graph, "AfterSwapCastWithPrecisionAgnosticOps");

  GE_CHK_STATUS_RET(GraphPass(optimize_graph), "Run graph passes failed");

  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(optimize_graph), "CompleteApiInfo failed");
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(optimize_graph));
  utils::DumpGraph(optimize_graph, "AfterGraphPass");
  GE_CHK_STATUS_RET(OptimizeAfterPass(optimize_graph), "Run after-pass adaptation failed");
  utils::DumpGraph(optimize_graph, "AfterAfterPass");
  // cube拆分后再做合轴
  if (!ScheduleUtils::HasComputeType(optimize_graph, af::ComputeType::kComputeCube)) {
    // 前端显式 1D Arange -> Broadcast: 合轴前补齐退化前缀轴, 保持输入输出同轴数
    GE_ASSERT_SUCCESS(optimize::NormalizeArangeBroadcastViews(optimize_graph),
                      "Normalize explicit Arange Broadcast views failed.");
    // 这里concat已经打破了一套轴的约束
    GE_ASSERT_SUCCESS(RemoveAllZeroStrideLoopAxis(optimize_graph), "Remove All zero stride axis failed.");
    GE_ASSERT_SUCCESS(MergeContinuousAxis(optimize_graph), "Merge continuous axes failed.");
  }
  ascir::utils::DumpGraph(optimize_graph, "AfterMergeAxis");

  std::vector<ScheduleTask> schedule_tasks;
  GE_CHK_STATUS_RET(ScheduleTaskGenerator::GenerateTasks(optimize_graph, schedule_tasks, options_),
                    "Generate tasks failed");
  for (size_t i = 0U; i < schedule_tasks.size(); ++i) {
    // 模板形态不支持时返回 UNSUPPORTED，跳过该候选继续尝试后续 task
    const auto task_status = AutoScheduler(hint_graph, schedule_tasks[i], scheduled_results);
    if (task_status == af::UNSUPPORTED) {
      GELOGW("AutoScheduler task[%zu] is unsupported, skip it.", i);
      continue;
    }
    GE_CHK_STATUS_RET(task_status, "AutoScheduler task[%zu] failed", i);
    GELOGI("AutoScheduler task[%zu] end", i);
  }

  // 最终处理：添加 SizeVar 和索引后缀
  GE_ASSERT_SUCCESS(FinalizeIndexedGraphs(scheduled_results));

  return af::SUCCESS;
}

/**
 * 用于调整load执行顺序，具体步骤如下：
 * 1. 获取节点之间的连边关系
 * 2. 按序遍历所有节点，从第二个load开始，先判断其是否存在内存共复用，若存在则跳过；
 *    若不存在则采用并查集判定其与首load是否具有公共计算节点，若有则前移；若无则不作处理；
 *    直到达到最大可调序load个数或遍历结束即退出
 * 3. 对load前移后的图进行reorder
 * @param impl_graph
 * @return
 */
Status Optimizer::LoadOpSeqAdjust(af::AscGraph &impl_graph) {
  // [多循环轴不调序] DoSeqAdjustment 的 id 前移 + ReorderByNodeId 隐含单轴节点连续排列假设
  // (前移段紧缩、其余节点顺延), 多循环轴下节点 id 按轴交错, 重排后生产者可能落到消费者
  // 之后, 下游 TopologicalSorting 检出违例报错; 本调序仅是单轴多 load 流水的性能启发式,
  // 多循环轴图直接跳过(外提 Load 的 BlockOuter 标记轴不计入轴数, 不影响外提场景)
  if (ScheduleUtils::GetUniqueLoopAxisCnt(impl_graph) > 1U) {
    GELOGI("Graph[%s] has multiple loop axes, skip LoadOpSeqAdjust.", impl_graph.GetName().c_str());
    return af::SUCCESS;
  }
  std::map<int64_t, int64_t> need_forward_nodes_id;
  int64_t first_load_id = kInvalidNodeId;
  GE_ASSERT_SUCCESS(SearchNodesNeedForward(impl_graph, need_forward_nodes_id, first_load_id));
  GE_ASSERT_SUCCESS(DoSeqAdjustment(impl_graph, need_forward_nodes_id, first_load_id));
  const auto &compute_graph = af::AscGraphUtils::GetComputeGraph(impl_graph);
  GE_ASSERT_NOTNULL(compute_graph);
  compute_graph->ReorderByNodeId();
  // [外提 Load 保序] 本函数会改写 node id 并按 id 重排，可能把被前移的非外提 Load 插到
  // 两个外提 Load（HoistInvariantLoads 标记 loop_axis=BlockOuter 的 Load）之间。codegen
  // 按节点序构建循环树，外提 call 一旦落在一个同层循环之后，会在同一层重复下降、拆出
  // 两个同轴循环：表现为 block_dim_offset 重复定义、循环 A 内声明的 q_buf/local_N 在
  // 循环 B 中使用（未声明），生成 kernel 编译不过（如 ..._inline_S*G*C* 候选）。
  // 因此按 id 重排后需恢复"外提 Load 及其前驱全部前置"的不变式；图中无外提 Load 时该
  // 调用为 no-op，不影响原有 load 前移收益。
  (void)ScheduleUtils::SortHoistedLoadsFirst(impl_graph);
  return af::SUCCESS;
}

Status Optimizer::Optimize(af::AscGraph &hint_graph, FusedScheduledResult &fused_scheduled_result) {
  ascir::utils::DumpGraph(hint_graph, "AutoFuseBeforeRemoveDanglingNodes");
  GE_CHK_STATUS_RET(
      AscGraphInfoComplete::CollectFrontendShapeVars(hint_graph, fused_scheduled_result.frontend_shape_vars),
      "Collect frontend shape vars failed, graph:[%s].", hint_graph.GetName().c_str());
  fused_scheduled_result.frontend_shape_vars_collected = true;
  GE_CHK_STATUS_RET(AscGraphInfoComplete::NormalizeFrontendShapeVars(fused_scheduled_result.frontend_shape_vars),
                    "Normalize frontend shape vars failed, graph:[%s].", hint_graph.GetName().c_str());
  GE_CHK_STATUS_RET(RemoveDanglingNodes(hint_graph), "Remove dangling nodes failed, graph:[%s].",
                    hint_graph.GetName().c_str());
  ascir::utils::DumpGraph(hint_graph, "AutoFuseBeforeOptimize");
  fused_scheduled_result.node_idx_to_scheduled_results.resize(1UL);
  SizeVarSet original_var_set;
  AscGraphInfoComplete::AppendOriginalSizeVar(hint_graph, original_var_set);
  GE_ASSERT_SUCCESS(OptimizeForHintGraph(hint_graph, fused_scheduled_result.node_idx_to_scheduled_results[0UL]),
                    "Failed to optimize for graph:[%s].", hint_graph.GetName().c_str());
  // 内存分配
  BufQueAllocator allocator;
  GE_CHK_STATUS_RET(allocator.PrepareImplGraphMemoryPlan(fused_scheduled_result),
                    "Prepare impl graph memory plan failed, graph:[%s].", hint_graph.GetName().c_str());
  if (options_.graph_type == GraphType::kAscGraph) {
    fused_scheduled_result.fused_graph_name = hint_graph.GetName().c_str();
    fused_scheduled_result.origin_vars.assign(original_var_set.begin(), original_var_set.end());
  }
  GE_CHK_STATUS_RET(StaticUbTemplateFilter().Filter(fused_scheduled_result),
                    "Filter static ub templates failed, graph:[%s].", hint_graph.GetName().c_str());
  GE_CHK_STATUS_RET(ReducePartitionCaseGenerator::PreferAllLoadForOrderedLayerNorm(fused_scheduled_result),
                    "Prefer AllLoad for ordered LayerNorm failed, graph:[%s].", hint_graph.GetName().c_str());
  GE_CHK_STATUS_RET(allocator.CollectFusedIoNodes(fused_scheduled_result), "Collect fused io nodes failed, graph:[%s].",
                    hint_graph.GetName().c_str());
  const auto compute_graph = af::AscGraphUtils::GetComputeGraph(hint_graph);
  GE_ASSERT_NOTNULL(compute_graph);
  GE_CHK_STATUS_RET(optimize::L2CacheHintManager::ParseGraph(*compute_graph, fused_scheduled_result),
                    "Parse L2 cache hint failed, graph:[%s].", hint_graph.GetName().c_str());
  GELOGI("AllocBufQue end, graph:[%s].", hint_graph.GetName().c_str());
  TryEnableGroupParallel(fused_scheduled_result);
  ExecSeqAdvancedOfLoad(fused_scheduled_result);
  ascir::utils::DumpScheduleResult(fused_scheduled_result, "AutoFuseAfterOptimize");
  return af::SUCCESS;
}

// Reduce 多核切R轴场景，是否第一阶段
bool Optimizer::IsReduceFirstStage(size_t index, ScheduleTask &schedule_task) {
  if (schedule_task.reduce_type != ReduceTemplateType::kRCore) {
    return false;
  }
  auto iter = schedule_task.groups_relations_in.find(index);
  if (iter != schedule_task.groups_relations_in.end()) {
    return true;
  }
  return false;
}

void Optimizer::RefreshGroupRelation(size_t index, const std::map<std::string, af::Expression> &var_relations,
                                     ScheduleTask &schedule_task, ScheduledResult &schedule_result) const {
  auto iter = schedule_task.groups_relations_in.find(index);
  if (iter == schedule_task.groups_relations_in.end()) {
    return;
  }
  for (auto dst : iter->second) {
    schedule_result.var_relations[dst][index] = var_relations;
  }
}

static Status ProcessCubeSchedules(std::vector<ascir::ScheduledResult> &scheduled_results_cur,
                                   ascir::ImplGraph &grouped_graph) {
  ascir::Graph optimize_graph(ascgen_utils::GenValidName(grouped_graph.GetName()).c_str());
  GE_ASSERT_TRUE(optimize_graph.CopyFrom(grouped_graph));
  ScheduleGroup schedule_group{{optimize_graph}, {}};
  std::for_each(scheduled_results_cur.begin(), scheduled_results_cur.end(),
                [&schedule_group](ascir::ScheduledResult &res) { res.schedule_groups.emplace_back(schedule_group); });
  return af::SUCCESS;
}

static Status ProcessNonReduceSchedules(const std::vector<autoschedule::AutoScheduleOutput> &schedule_outputs,
                                        std::vector<ascir::ScheduledResult> &scheduled_results_cur,
                                        ScheduleTask &schedule_task, std::set<std::string> &scored_graph_names) {
  ScheduleGroup schedule_group;
  schedule_group.impl_graphs.reserve(schedule_outputs.size());
  for (const auto &schedule_output : schedule_outputs) {
    schedule_group.impl_graphs.emplace_back(schedule_output.scheduled_graph);
    // 目前仅对elewise+brc/单group/单result开放nddma模板打分，单result单group场景过滤放在FilterComplexTilingDataScoreFuncs
    // transpose/split/concat有场景触发转为Load/Store
    std::string autoschedule_graph_name = RegisterScoreFuncInScheduleGroup(
        schedule_output, schedule_group, schedule_task.has_load_store_conversion,
        GraphContainsIndirectLoad(schedule_output.scheduled_graph) ? schedule_task.score_func : std::string());
    scored_graph_names.insert(autoschedule_graph_name);
  }
  for (auto &res : scheduled_results_cur) {
    res.schedule_groups.emplace_back(schedule_group);
  }
  return af::SUCCESS;
}

Status Optimizer::InitializeScheduledResults(std::vector<ascir::ScheduledResult> &scheduled_results_cur,
                                             const ScheduleTask &schedule_task) {
  ::ascir::ScheduledResult schedule_result;
  // [双通道打分] 结果级 score_func 是"跨 schedule result 打分"的入口（GenGetScoreFuncs →
  // scores[] → max_index），必须保留；其中的组绑定占位符由 GenGetScoreFuncs 在发射时替换，
  // 不能在这里清空，否则跨 result 打分退化为全 0、max_index 恒为 0。
  schedule_result.score_func = schedule_task.score_func.c_str();
  schedule_result.is_reduce_mem_reuse = schedule_task.reduce_type == ReduceTemplateType::kAllLoad;
  schedule_result.cube_type = schedule_task.cube_type;
  schedule_result.semantic_name = schedule_task.semantic_name.empty()
                                      ? ascgen_utils::GetTemplateSemanticName(schedule_task.optimize_graph)
                                      : schedule_task.semantic_name;
  schedule_result.enable_workspace_alignment = schedule_task.enable_workspace_alignment;
  schedule_result.matmul_m_common_group_ids = schedule_task.matmul_m_common_group_ids;
  scheduled_results_cur.emplace_back(schedule_result);
  return af::SUCCESS;
}

Status Optimizer::ScheduleGroupedGraphs(ScheduleTask &schedule_task,
                                        std::vector<ascir::ScheduledResult> &scheduled_results_cur,
                                        std::set<std::string> &scored_graph_names) const {
  size_t index = 0UL;
  for (auto &grouped_graph : schedule_task.grouped_graphs) {
    GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(grouped_graph), "CompleteApiInfo failed");
    if (CanDoReMergeAxis(grouped_graph, schedule_task.reduce_type)) {
      GE_ASSERT_SUCCESS(RemoveAllZeroStrideLoopAxis(grouped_graph), "Remove All zero stride axis failed.");
      GE_ASSERT_SUCCESS(MergeContinuousAxis(grouped_graph, schedule_task.cube_type), "Merge continuous axes failed.");
    }
    // 图上全部原子符号加到size var上用于生成tiling data
    GE_ASSERT_SUCCESS(ScheduleUtils::ClearAllSizeVar(grouped_graph));
    SizeVarSet original_var_set;
    AscGraphInfoComplete::AppendOriginalSizeVar(grouped_graph, original_var_set);
    for (const auto &exp : original_var_set) {
      GE_ASSERT_GRAPH_SUCCESS(grouped_graph.CreateSizeVar(exp));
    }
    ascir::utils::DumpGraph(grouped_graph, "BeforeAutoSchedule");
    GELOGI("AutoScheduler start: %s", grouped_graph.GetName().c_str());
    if (ScheduleUtils::HasComputeType(grouped_graph, af::ComputeType::kComputeCube)) {
      GE_ASSERT_SUCCESS(ProcessCubeSchedules(scheduled_results_cur, grouped_graph));
      index++;
      continue;
    }
    bool is_reduce_first_stage = IsReduceFirstStage(index, schedule_task);
    std::vector<autoschedule::AutoScheduleOutput> schedule_outputs;
    auto scheduler =
        autoschedule::AutoSchedule(grouped_graph, schedule_outputs, is_reduce_first_stage, schedule_task.reduce_type,
                                   schedule_task.cube_type, schedule_task.enable_workspace_alignment);
    const auto auto_schedule_status = scheduler.DoAutoSchedule();
    if (auto_schedule_status == af::UNSUPPORTED) {
      return af::UNSUPPORTED;
    }
    GE_CHK_STATUS_RET(auto_schedule_status, "Failed to do schedule, graph:[%s].", grouped_graph.GetName().c_str());
    // 全部 tiling case 均不可行（UNSUPPORTED 被跳过）时该图无可用候选，跳过该 task
    if (schedule_outputs.empty()) {
      GELOGW("Graph[%s] has no feasible tiling case, the schedule is unsupported.", grouped_graph.GetName().c_str());
      return af::UNSUPPORTED;
    }
    GELOGI("AutoScheduler end: %s, number of tiling cases = %zu", grouped_graph.GetName().c_str(),
           schedule_outputs.size());
    if (is_reduce_first_stage) {
      GE_ASSERT_SUCCESS(AppendReduceFirstStageGroup(schedule_outputs, scheduled_results_cur, index, schedule_task));
    } else if (schedule_task.reduce_type == ReduceTemplateType::kRCore) {
      GE_ASSERT_SUCCESS(CopyImplGraphs(schedule_outputs, scheduled_results_cur));
    } else {
      GE_ASSERT_SUCCESS(
          ProcessNonReduceSchedules(schedule_outputs, scheduled_results_cur, schedule_task, scored_graph_names));
    }
    index++;
  }
  return af::SUCCESS;
}

Status Optimizer::AutoScheduler([[maybe_unused]] const HintGraph &hint_graph, ScheduleTask &schedule_task,
                                std::vector<ascir::ScheduledResult> &scheduled_results) const {
  schedule_task.enable_workspace_alignment = CanAlignRCoreWorkspace(schedule_task);
  std::vector<ascir::ScheduledResult> scheduled_results_cur;
  GE_ASSERT_SUCCESS(InitializeScheduledResults(scheduled_results_cur, schedule_task));

  // 记录注册打分函数的nddma模板名
  std::set<std::string> scored_graph_names;

  // UNSUPPORTED时不打错误日志, 由上层按警告跳过该task
  GE_CHK_STATUS_RET_NOLOG(ScheduleGroupedGraphs(schedule_task, scheduled_results_cur, scored_graph_names));
  // [动态打分字段保活] score_func 按调度前 group 归属硬编码 tiling data 子结构字段引用, 调度期
  // 图改写(零步长轴删除/合轴)使符号失去表达式引用后, 上方 size var 重建会裁剪对应字段, host tiling
  // 侧编译报 no member; 将绑定符号并入对应组 runtime_shape_vars(ProcessMultiGroup 结构体字段发射
  // 与 IsVarUsedInScheduleGroup 运行期值填充均消费该通道), 保证引用恒有效
  for (auto &schedule_result : scheduled_results_cur) {
    const auto &keep_vars = schedule_task.score_group_shape_vars;
    for (size_t g = 0UL; (g < keep_vars.size()) && (g < schedule_result.schedule_groups.size()); ++g) {
      auto &runtime_shape_vars = schedule_result.schedule_groups[g].runtime_shape_vars;
      runtime_shape_vars.insert(runtime_shape_vars.end(), keep_vars[g].begin(), keep_vars[g].end());
    }
  }
  scheduled_results.insert(scheduled_results.end(), scheduled_results_cur.begin(), scheduled_results_cur.end());

  // 过滤复杂tilingdata的nddma打分函数
  FilterComplexTilingDataScoreFuncs(scheduled_results, scored_graph_names);

  return af::SUCCESS;
}

void Optimizer::TryEnableGroupParallel(FusedScheduledResult &fused_scheduled_result) {
  if (fused_scheduled_result.node_idx_to_scheduled_results.size() == 1UL &&
      fused_scheduled_result.workspace_nodes.empty()) {  // 有workspace表示有依赖，不能使能enable_group_parallel
    for (auto &schedule_result : fused_scheduled_result.node_idx_to_scheduled_results.front()) {
      if (schedule_result.cube_type == CubeTemplateType::kCommon) {
        schedule_result.enable_group_parallel = false;
        return;
      }
      schedule_result.enable_group_parallel = schedule_result.schedule_groups.size() > 1UL &&
                                              schedule_result.var_relations.empty() &&
                                              !CopyGroupsExceedParallelBudget(schedule_result);
    }
  }
}

void Optimizer::ExecSeqAdvancedOfLoad(FusedScheduledResult &fused_scheduled_result) {
  for (auto &scheduled_results : fused_scheduled_result.node_idx_to_scheduled_results) {
    for (auto &schedule_result : scheduled_results) {
      if (schedule_result.cube_type == ascir::CubeTemplateType::kUBFuse) {
        continue;
      }
      for (auto &schedule_group : schedule_result.schedule_groups) {
        for (auto &impl_graph : schedule_group.impl_graphs) {
          LoadOpSeqAdjust(impl_graph);
        }
      }
    }
  }
}
