/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_METADATA_H
#define AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_METADATA_H

#include <cstdint>
#include <string>
#include <vector>
#include "ascir.h"
#include "ascir_ops_utils.h"
#include "indirect_load_layout.h"
#include "indirect_load_simt_resource_model.h"

namespace ascgen_utils::indirect_load {
enum class SimtLoadAddressSource : int64_t {
  kZeroOffset,
  kOutputOffset,
  kIndexOffset,
};

struct SimtPolicyMetadata {
  SimtAddressPolicy policy = SimtAddressPolicy::kRecursive;
  SimtOffsetWidth offset_width = SimtOffsetWidth::kUint64;
  uint64_t inner_span = 0U;
  uint64_t output_axis_span = 0U;
  uint64_t input_axis_stride = 0U;
  uint64_t input_axis_span = 0U;
  uint64_t input_stride_mask = 0U;
  uint64_t index_stride_mask = 0U;
  std::vector<af::Expression> runtime_params;
};

struct SimtGmTensorMetadata {
  ascir::TensorId value_tensor_id = af::kIdNone;
  ascir::TensorId gm_tensor_id = af::kIdNone;
  af::DataType dtype = af::DT_UNDEFINED;
  bool is_scalar = false;
};

struct SimtLoadMetadata {
  std::string node_name;
  SimtLoadAddressSource address_source = SimtLoadAddressSource::kOutputOffset;
  bool use_logical_offset = false;
  LogicalTensorView physical_view;
  // [行级广播 side-input] 尾轴 stride==0 且 size==1 的广播 side-input（每行读一个
  // 标量，如生产 gather+softmax 图的 load3 [8,2048,1]/strides=[2048,1,0]）：调度期
  // SIMT 边界的轴 split/merge 会把其视图改写为 rank 不匹配且尾段尺寸符号化的形态，
  // codegen 的兜底（稠密尾段取模）要求编译期常量而失效。此处保留改写前的原始
  // 视图，兜底时按原始语义重建坐标（行号定位，与 split 无关）。
  LogicalTensorView original_view;
  bool is_row_broadcast = false;
};

struct SimtOutputChainMetadata {
  std::vector<std::string> node_names;
  ascir::TensorId result_tensor_id = af::kIdNone;
  ascir::TensorId target_tensor_id = af::kIdNone;
  af::DataType dtype = af::DT_UNDEFINED;
  bool local_target = false;
  std::vector<af::Expression> target_sizes;
  std::vector<af::Expression> target_strides;
  af::Expression target_offset{af::ops::Zero};
};

struct SimtLoweringMetadata {
  bool has_post_reduce = false;
  std::vector<std::string> index_node_names;
  std::vector<std::string> output_node_names;
  std::vector<SimtLoadMetadata> index_loads;
  std::vector<SimtLoadMetadata> output_loads;
  std::vector<SimtOutputChainMetadata> output_chains;
  std::vector<SimtGmTensorMetadata> gm_tensors;
  SimtPolicyMetadata policy;
  ascir::TensorId index_result_tensor_id = af::kIdNone;
  ascir::TensorId value_tensor_id = af::kIdNone;
  ascir::TensorId output_result_tensor_id = af::kIdNone;
  af::DataType index_dtype = af::DT_UNDEFINED;
  af::DataType output_dtype = af::DT_UNDEFINED;
};

// 归并树 side GM load 的判定与寻址元数据构建（调用方在各自当前图上执行——调度期门控与
// codegen 期重建各调一次，分类/视图取自当前节点，防两份图副本间的视图漂移）。
// IsSimtDirectGmLoadNode：Load 或 direct-gm Nddma（evaluator 可直读的 GM 边界节点）。
// BuildSimtMergeSideLoadMetadata：与单 gather 输出侧 load 同构——kZeroOffset/kOutputOffset
// 分类 + use_logical_offset 坐标折叠（物理 view 承载 strided/行广播/视图匹配成员 index
// load 的 ② 形态寻址——按自身物理视图从 output_index 分解，与单 gather 输出侧 load 行为
// 一致，无 N 路 index_offset 歧义）+ 行广播标记（改写前写入的节点 attr，跨漂移稳定）。
bool IsSimtDirectGmLoadNode(const af::AscNodePtr &node);
af::Status BuildSimtMergeSideLoadMetadata(const af::AscNodePtr &load, SimtLoadMetadata &metadata);
}  // namespace ascgen_utils::indirect_load

#endif  // AUTOFUSE_COMMON_INDIRECT_LOAD_SIMT_METADATA_H
