/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef METADEF_CXX_INC_GRAPH_UTILS_AXIS_UTILS_H_
#define METADEF_CXX_INC_GRAPH_UTILS_AXIS_UTILS_H_
#include <set>
#include <tuple>
#include "graph/symbolizer/symbolic.h"
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"

namespace af {
class AxisUtils {
 public:
  static View ReduceView(const View &src_view, int64_t reduce_axis);
  static View ReorderView(const View &src_view, const std::vector<int64_t> &my_api_sched_axes);

  static View SplitView(const View &src_view, const Expression &split_size, const int64_t outter_id,
                        const int64_t inner_id, const int64_t original_id);
  static View MergeView(const View &src_view, const int64_t merged_axis_id, const std::vector<int64_t> &original);
  // 合并轴组 original 在 src_view 内物理连续时返回 true。unit_axes 为 original 中调度轴尺寸静态为 1 的轴
  // （见 CollectUnitSizeAxes）：这类轴上视图 repeat 恒为 1、索引恒 0、不贡献物理位置，不参与判定；其余为
  // 有效轴（含轴尺寸大于 1 的广播轴——视图 repeat==1 但 stride==0，merged 线性寻址装不下其读取模式），
  // 仅要求相邻有效轴满足 stride_i == repeat_j * stride_j，与 MergeView 取组内最后一个非退化轴 stride 的
  // 口径一致；有效轴不足两个视为连续。
  static bool IsContinuousForMerge(const View &src_view, const std::vector<int64_t> &original,
                                   const std::set<int64_t> &unit_axes);
  // axes 中调度轴尺寸静态为 1 的轴集合（退化轴，索引恒 0）。all_axes 为按轴 id 索引的轴表，越界/空指针
  // 的轴不计入（唯一判定实现，AscGraph 重载与 graph 层轴表调用方共用）。
  static std::set<int64_t> CollectUnitSizeAxes(const std::vector<AxisPtr> &all_axes, const std::vector<int64_t> &axes);
  static std::set<int64_t> CollectUnitSizeAxes(AscGraph &graph, const std::vector<int64_t> &axes);
  static std::pair<bool, View> UpdateViewIfCrossLoop(const TransInfoRoadOfGraph &trans_info_road_of_graph,
                                                     const std::vector<int64_t> &input_api_sched_axes,
                                                     const std::vector<int64_t> &my_api_sched_axes,
                                                     View &&tensor_view_to_update);
  static std::vector<int64_t> GetDefaultVectorizedAxis(const std::vector<int64_t> &tensor_axis, int64_t loop_axis);
};
}  // namespace af
#endif  // METADEF_CXX_INC_GRAPH_UTILS_AXIS_UTILS_H_
